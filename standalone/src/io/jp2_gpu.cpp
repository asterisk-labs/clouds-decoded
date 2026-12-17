#include "jp2_gpu.hpp"

#include <dlfcn.h>
#include <link.h>
#include <nvimgcodec.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace cd::io {

namespace {

void check(nvimgcodecStatus_t s, const std::string& what) {
  if (s != NVIMGCODEC_STATUS_SUCCESS)
    throw std::runtime_error("jp2: nvImageCodec " + what + " failed (status " +
                             std::to_string(static_cast<int>(s)) + ")");
}

std::string processing_status_text(nvimgcodecProcessingStatus_t st) {
  switch (st) {
    case NVIMGCODEC_PROCESSING_STATUS_SUCCESS: return "success";
    case NVIMGCODEC_PROCESSING_STATUS_SATURATED: return "saturated";
    case NVIMGCODEC_PROCESSING_STATUS_FAIL: return "failed";
    case NVIMGCODEC_PROCESSING_STATUS_IMAGE_CORRUPTED: return "image corrupted";
    case NVIMGCODEC_PROCESSING_STATUS_CODEC_UNSUPPORTED: return "codec unsupported";
    case NVIMGCODEC_PROCESSING_STATUS_BACKEND_UNSUPPORTED: return "no allowed backend (GPU only) can decode it";
    case NVIMGCODEC_PROCESSING_STATUS_RESOLUTION_UNSUPPORTED: return "resolution unsupported";
    case NVIMGCODEC_PROCESSING_STATUS_CODESTREAM_UNSUPPORTED: return "code stream feature unsupported";
    case NVIMGCODEC_PROCESSING_STATUS_COLOR_SPEC_UNSUPPORTED: return "color spec unsupported";
    case NVIMGCODEC_PROCESSING_STATUS_SAMPLE_TYPE_UNSUPPORTED: return "sample type unsupported";
    case NVIMGCODEC_PROCESSING_STATUS_SAMPLE_FORMAT_UNSUPPORTED: return "sample format unsupported";
    default: {
      char b[32];
      std::snprintf(b, sizeof b, "status 0x%x", static_cast<unsigned>(st));
      return b;
    }
  }
}

// Path of libnvjpeg2k_ext.so: $NVIMGCODEC_EXTENSIONS_PATH (':'-separated)
// first, then the "extensions" folder next to the loaded libnvimgcodec.so.0.
std::string find_nvjpeg2k_extension() {
  namespace fs = std::filesystem;
  std::vector<fs::path> dirs;
  if (const char* env = std::getenv("NVIMGCODEC_EXTENSIONS_PATH")) {
    std::string s = env;
    size_t b = 0;
    while (b <= s.size()) {
      size_t e = s.find(':', b);
      if (e == std::string::npos) e = s.size();
      if (e > b) dirs.emplace_back(s.substr(b, e - b));
      b = e + 1;
    }
  }
  if (void* h = dlopen("libnvimgcodec.so.0", RTLD_NOW | RTLD_NOLOAD)) {
    link_map* lm = nullptr;
    if (dlinfo(h, RTLD_DI_LINKMAP, &lm) == 0 && lm && lm->l_name && *lm->l_name)
      dirs.push_back(fs::path(lm->l_name).parent_path() / "extensions");
    dlclose(h);  // drops the reference taken by RTLD_NOLOAD only
  }
  std::string searched;
  for (const fs::path& d : dirs) {
    searched += " " + d.string();
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(d, ec)) {
      std::string name = e.path().filename().string();
      if (name.rfind("libnvjpeg2k_ext.so", 0) == 0) return e.path().string();
    }
  }
  throw std::runtime_error("jp2: libnvjpeg2k_ext.so not found (searched:" + searched +
                           "); set NVIMGCODEC_EXTENSIONS_PATH");
}

// nvJPEG2000 allocates work buffers per image. A private stream-ordered pool
// avoids device-wide waits; pinned blocks are reused after a stream event.
// A synchronous pool free must wait for queued work first. Callback failures
// clear the CUDA error so a later launch check reports the right stage.
class Allocators {
 public:
  Allocators() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) throw std::runtime_error("jp2: no CUDA device");
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = dev;
    if (cudaMemPoolCreate(&pool_, &props) != cudaSuccess)
      throw std::runtime_error("jp2: cannot create a CUDA memory pool");
    uint64_t keep = UINT64_MAX;  // never trim the pool while it lives
    if (cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &keep) != cudaSuccess) {
      cudaMemPoolDestroy(pool_);
      throw std::runtime_error("jp2: cannot set CUDA memory pool release threshold");
    }
  }
  ~Allocators() {
    for (PinnedBlock& b : pinned_free_) {
      cudaEventSynchronize(b.ready);
      cudaEventDestroy(b.ready);
      cudaFreeHost(b.ptr);
    }
    for (const auto& [p, n] : pinned_live_) cudaFreeHost(p);  // not released by nvImageCodec
    cudaMemPoolDestroy(pool_);  // CUDA releases it once the queued frees have run
  }
  Allocators(const Allocators&) = delete;
  Allocators& operator=(const Allocators&) = delete;

  static int device_malloc(void* ctx, void** ptr, size_t size, cudaStream_t s) {
    auto* a = static_cast<Allocators*>(ctx);
    *ptr = nullptr;
    if (size == 0) return 0;
    if (cudaMallocFromPoolAsync(ptr, size, a->pool_, s) != cudaSuccess) {
      cudaGetLastError();
      *ptr = nullptr;
      return 1;
    }
    return 0;
  }
  static int device_free(void*, void* ptr, size_t, cudaStream_t s) {
    if (!ptr) return 0;
    if (s != nullptr && cudaFreeAsync(ptr, s) == cudaSuccess) return 0;
    cudaGetLastError();
    // cudaFree does not wait for work using a pool allocation.
    const cudaError_t sync = s ? cudaStreamSynchronize(s) : cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
      cudaGetLastError();
      return 1;
    }
    if (cudaFree(ptr) == cudaSuccess) return 0;
    cudaGetLastError();
    return 1;
  }
  static int pinned_malloc(void* ctx, void** ptr, size_t size, cudaStream_t) {
    auto* a = static_cast<Allocators*>(ctx);
    *ptr = nullptr;
    if (size == 0) return 0;
    std::lock_guard<std::mutex> lock(a->m_);
    size_t best = a->pinned_free_.size();
    for (size_t i = 0; i < a->pinned_free_.size(); ++i) {
      const PinnedBlock& b = a->pinned_free_[i];
      if (b.size >= size && (best == a->pinned_free_.size() || b.size < a->pinned_free_[best].size) &&
          cudaEventQuery(b.ready) == cudaSuccess)
        best = i;
    }
    if (best < a->pinned_free_.size()) {
      PinnedBlock b = a->pinned_free_[best];
      a->pinned_free_.erase(a->pinned_free_.begin() + static_cast<std::ptrdiff_t>(best));
      cudaEventDestroy(b.ready);
      a->pinned_live_.emplace(b.ptr, b.size);
      *ptr = b.ptr;
      return 0;
    }
    if (cudaMallocHost(ptr, size) != cudaSuccess) {
      cudaGetLastError();
      *ptr = nullptr;
      return 1;
    }
    a->pinned_live_.emplace(*ptr, size);
    return 0;
  }
  static int pinned_free(void* ctx, void* ptr, size_t, cudaStream_t s) {
    auto* a = static_cast<Allocators*>(ctx);
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lock(a->m_);
    auto it = a->pinned_live_.find(ptr);
    if (it == a->pinned_live_.end()) return 1;
    PinnedBlock b{ptr, it->second, nullptr};
    a->pinned_live_.erase(it);
    if (s != nullptr && cudaEventCreateWithFlags(&b.ready, cudaEventDisableTiming) == cudaSuccess) {
      if (cudaEventRecord(b.ready, s) == cudaSuccess) {
        a->pinned_free_.push_back(b);
        return 0;
      }
      cudaEventDestroy(b.ready);
    }
    cudaGetLastError();
    if (cudaFreeHost(ptr) == cudaSuccess) return 0;
    cudaGetLastError();
    return 1;
  }

 private:
  struct PinnedBlock {
    void* ptr;
    size_t size;
    cudaEvent_t ready;  // recorded on the releasing stream
  };
  cudaMemPool_t pool_ = nullptr;
  std::mutex m_;
  std::vector<PinnedBlock> pinned_free_;
  std::unordered_map<void*, size_t> pinned_live_;
};

struct CodeStreamDeleter {
  void operator()(nvimgcodecCodeStream_t p) const noexcept { nvimgcodecCodeStreamDestroy(p); }
};
struct ImageDeleter {
  void operator()(nvimgcodecImage_t p) const noexcept { nvimgcodecImageDestroy(p); }
};
struct FutureDeleter {
  void operator()(nvimgcodecFuture_t p) const noexcept { nvimgcodecFutureDestroy(p); }
};
using CodeStreamPtr = std::unique_ptr<std::remove_pointer_t<nvimgcodecCodeStream_t>, CodeStreamDeleter>;
using ImagePtr = std::unique_ptr<std::remove_pointer_t<nvimgcodecImage_t>, ImageDeleter>;
using FuturePtr = std::unique_ptr<std::remove_pointer_t<nvimgcodecFuture_t>, FutureDeleter>;

}  // namespace

struct Jp2Decoder::Impl {
  nvimgcodecInstance_t instance = nullptr;
  nvimgcodecExtensionDesc_t ext_desc{};
  nvimgcodecExtension_t extension = nullptr;
  nvimgcodecDecoder_t decoder = nullptr;
  std::vector<std::string> paths;
  std::vector<CodeStreamPtr> streams;
  std::vector<nvimgcodecImageInfo_t> infos;
  std::vector<uintmax_t> sizes;  // file sizes, for the submission order
  bool largest_first = true;
  Allocators allocators;  // outlives the decoder (members die after ~Impl's body)
  nvimgcodecDeviceAllocator_t device_allocator{};
  nvimgcodecPinnedAllocator_t pinned_allocator{};

  ~Impl() {
    streams.clear();
    if (decoder) nvimgcodecDecoderDestroy(decoder);
    if (extension) nvimgcodecExtensionDestroy(extension);
    if (instance) nvimgcodecInstanceDestroy(instance);
  }
};

Jp2Decoder::Jp2Decoder(const Jp2Options& opt) : impl_(std::make_unique<Impl>()) {
  nvimgcodecInstanceCreateInfo_t ci{};
  ci.struct_type = NVIMGCODEC_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ci.struct_size = sizeof(ci);
  ci.load_builtin_modules = 1;    // code stream parsers
  ci.load_extension_modules = 0;  // only nvJPEG2000, loaded below
  ci.create_debug_messenger = 1;
  ci.message_severity = NVIMGCODEC_DEBUG_MESSAGE_SEVERITY_ERROR | NVIMGCODEC_DEBUG_MESSAGE_SEVERITY_FATAL;
  ci.message_category = NVIMGCODEC_DEBUG_MESSAGE_CATEGORY_ALL;
  check(nvimgcodecInstanceCreate(&impl_->instance, &ci), "instance creation");

  const std::string ext_path = find_nvjpeg2k_extension();
  // Loaded once and never dlclose'd: libnvjpeg2k cannot be unloaded safely once CUDA is initialized.
  static void* const library = dlopen(ext_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    const char* err = dlerror();
    throw std::runtime_error("jp2: cannot load " + ext_path + ": " + (err ? err : "unknown error"));
  }
  auto entry =
      reinterpret_cast<nvimgcodecExtensionModuleEntryFunc_t>(dlsym(library, "nvimgcodecExtensionModuleEntry"));
  if (!entry) throw std::runtime_error("jp2: no nvimgcodecExtensionModuleEntry in " + ext_path);
  impl_->ext_desc.struct_type = NVIMGCODEC_STRUCTURE_TYPE_EXTENSION_DESC;
  impl_->ext_desc.struct_size = sizeof(impl_->ext_desc);
  check(entry(&impl_->ext_desc), "nvJPEG2000 extension entry");
  check(nvimgcodecExtensionCreate(impl_->instance, &impl_->extension, &impl_->ext_desc),
        "nvJPEG2000 extension creation (is libnvjpeg2k.so.0 on LD_LIBRARY_PATH?)");

  nvimgcodecBackend_t backend{};
  backend.struct_type = NVIMGCODEC_STRUCTURE_TYPE_BACKEND;
  backend.struct_size = sizeof(backend);
  backend.kind = NVIMGCODEC_BACKEND_KIND_GPU_ONLY;
  backend.params.struct_type = NVIMGCODEC_STRUCTURE_TYPE_BACKEND_PARAMS;
  backend.params.struct_size = sizeof(backend.params);
  backend.params.load_hint = 1.0f;
  backend.params.load_hint_policy = NVIMGCODEC_LOAD_HINT_POLICY_FIXED;

  nvimgcodecExecutionParams_t ep{};
  ep.struct_type = NVIMGCODEC_STRUCTURE_TYPE_EXECUTION_PARAMS;
  ep.struct_size = sizeof(ep);
  ep.device_id = NVIMGCODEC_DEVICE_CURRENT;
  impl_->device_allocator.struct_type = NVIMGCODEC_STRUCTURE_TYPE_DEVICE_ALLOCATOR;
  impl_->device_allocator.struct_size = sizeof(impl_->device_allocator);
  impl_->device_allocator.device_malloc = Allocators::device_malloc;
  impl_->device_allocator.device_free = Allocators::device_free;
  impl_->device_allocator.device_ctx = &impl_->allocators;
  impl_->pinned_allocator.struct_type = NVIMGCODEC_STRUCTURE_TYPE_PINNED_ALLOCATOR;
  impl_->pinned_allocator.struct_size = sizeof(impl_->pinned_allocator);
  impl_->pinned_allocator.pinned_malloc = Allocators::pinned_malloc;
  impl_->pinned_allocator.pinned_free = Allocators::pinned_free;
  impl_->pinned_allocator.pinned_ctx = &impl_->allocators;
  if (opt.pooled_memory) {
    ep.device_allocator = &impl_->device_allocator;
    ep.pinned_allocator = &impl_->pinned_allocator;
  }
  ep.max_num_cpu_threads = opt.cpu_threads;
  ep.num_backends = 1;
  ep.backends = &backend;
  std::string options;
  if (opt.parallel_tiles > 0) options = "nvjpeg2k_cuda_decoder:num_parallel_tiles=" + std::to_string(opt.parallel_tiles);
  if (opt.cuda_streams > 0)
    options += (options.empty() ? ":num_cuda_streams=" : " :num_cuda_streams=") + std::to_string(opt.cuda_streams);
  impl_->largest_first = opt.largest_first;
  check(nvimgcodecDecoderCreate(impl_->instance, &impl_->decoder, &ep, options.empty() ? nullptr : options.c_str()),
        "decoder creation");
}

Jp2Decoder::~Jp2Decoder() = default;

std::vector<Jp2Info> Jp2Decoder::open(const std::vector<std::string>& paths) {
  // Built aside and committed at the end, so a failure leaves no opened set.
  impl_->streams.clear();
  impl_->infos.clear();
  impl_->paths.clear();
  std::vector<CodeStreamPtr> streams;
  std::vector<nvimgcodecImageInfo_t> infos;
  std::vector<uintmax_t> sizes;
  std::vector<Jp2Info> out;
  out.reserve(paths.size());
  for (const std::string& path : paths) {
    nvimgcodecCodeStream_t raw = nullptr;
    check(nvimgcodecCodeStreamCreateFromFile(impl_->instance, &raw, path.c_str(), nullptr), "opening " + path);
    CodeStreamPtr cs(raw);
    nvimgcodecImageInfo_t info{};
    info.struct_type = NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO;
    info.struct_size = sizeof(info);
    check(nvimgcodecCodeStreamGetImageInfo(cs.get(), &info), "reading the header of " + path);
    if (std::strcmp(info.codec_name, "jpeg2k") != 0)
      throw std::runtime_error("jp2: " + path + " is not a JPEG2000 file (codec '" + info.codec_name + "')");
    const nvimgcodecImagePlaneInfo_t& pl = info.plane_info[0];
    if (info.num_planes != 1 || pl.num_channels != 1)
      throw std::runtime_error("jp2: expected one component in " + path + ", got " + std::to_string(info.num_planes) +
                               " planes x " + std::to_string(pl.num_channels) + " channels");
    Jp2Info ji;
    ji.height = static_cast<int>(pl.height);
    ji.width = static_cast<int>(pl.width);
    if (pl.sample_type == NVIMGCODEC_SAMPLE_DATA_TYPE_UINT8) ji.bytes_per_sample = 1;
    else if (pl.sample_type == NVIMGCODEC_SAMPLE_DATA_TYPE_UINT16) ji.bytes_per_sample = 2;
    else throw std::runtime_error("jp2: unsupported sample type " +
                                  std::to_string(static_cast<int>(pl.sample_type)) + " in " + path);
    ji.precision = pl.precision ? pl.precision : 8 * ji.bytes_per_sample;
    if (ji.height <= 0 || ji.width <= 0) throw std::runtime_error("jp2: empty image in " + path);
    out.push_back(ji);
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(path, ec);
    sizes.push_back(ec ? 0 : size);  // unknown size affects submission order only
    streams.push_back(std::move(cs));
    infos.push_back(info);
  }
  impl_->streams = std::move(streams);
  impl_->infos = std::move(infos);
  impl_->sizes = std::move(sizes);
  impl_->paths = paths;
  return out;
}

void Jp2Decoder::decode(const std::vector<void*>& dst, cudaStream_t stream) {
  const size_t n = impl_->streams.size();
  if (dst.size() != n) throw std::runtime_error("jp2: " + std::to_string(dst.size()) +
                                                " buffers for " + std::to_string(n) + " files");
  if (n == 0) return;
  // The executor hands the samples to its threads in order: starting with
  // the largest files keeps the long decodes from ending up last.
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  if (impl_->largest_first)
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return impl_->sizes[a] > impl_->sizes[b]; });
  std::vector<ImagePtr> images;
  std::vector<nvimgcodecImage_t> image_handles;
  std::vector<nvimgcodecCodeStream_t> stream_handles;
  for (size_t i : order) {
    // Output = the code stream layout (same sample type and precision, so
    // no scaling), planar, unchanged color, written to the destination buffer.
    nvimgcodecImageInfo_t out = impl_->infos[i];
    out.struct_next = nullptr;
    out.color_spec = NVIMGCODEC_COLORSPEC_UNCHANGED;
    out.sample_format = NVIMGCODEC_SAMPLEFORMAT_P_UNCHANGED;
    out.num_planes = 1;
    nvimgcodecImagePlaneInfo_t& pl = out.plane_info[0];
    pl.row_stride = static_cast<size_t>(pl.width) * (pl.sample_type == NVIMGCODEC_SAMPLE_DATA_TYPE_UINT16 ? 2 : 1);
    out.buffer = dst[i];
    out.buffer_kind = NVIMGCODEC_IMAGE_BUFFER_KIND_STRIDED_DEVICE;
    out.cuda_stream = stream;
    nvimgcodecImage_t img = nullptr;
    check(nvimgcodecImageCreate(impl_->instance, &img, &out), "creating the output image for " + impl_->paths[i]);
    images.emplace_back(img);
    image_handles.push_back(img);
    stream_handles.push_back(impl_->streams[i].get());
  }

  nvimgcodecDecodeParams_t dp{};
  dp.struct_type = NVIMGCODEC_STRUCTURE_TYPE_DECODE_PARAMS;
  dp.struct_size = sizeof(dp);
  dp.apply_exif_orientation = 0;
  nvimgcodecFuture_t fut_raw = nullptr;
  const nvimgcodecStatus_t submitted =
      nvimgcodecDecoderDecode(impl_->decoder, stream_handles.data(), image_handles.data(), static_cast<int>(n), &dp,
                              &fut_raw);
  if (submitted != NVIMGCODEC_STATUS_SUCCESS) {
    // The decoder may have queued work on its own streams before reporting failure.
    cudaDeviceSynchronize();
    check(submitted, "decode");
  }
  FuturePtr future(fut_raw);
  try {
    check(nvimgcodecFutureWaitForAll(future.get()), "waiting for the decode");
    std::vector<nvimgcodecProcessingStatus_t> status(n, NVIMGCODEC_PROCESSING_STATUS_UNKNOWN);
    size_t got = n;
    check(nvimgcodecFutureGetProcessingStatus(future.get(), status.data(), &got), "reading the decode status");
    std::string errors;
    for (size_t k = 0; k < n; ++k)
      if (k >= got || status[k] != NVIMGCODEC_PROCESSING_STATUS_SUCCESS)
        errors += "\n  " + impl_->paths[order[k]] + ": " + (k >= got ? "no status" : processing_status_text(status[k]));
    if (!errors.empty()) throw std::runtime_error("jp2: GPU JPEG2000 decode failed:" + errors);
  } catch (...) {
    // FutureWaitForAll does not guarantee device completion.
    cudaDeviceSynchronize();
    throw;
  }
}

}  // namespace cd::io
