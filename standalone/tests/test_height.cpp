// Compare cloud height and optional resampling intermediates with Python.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/gaussian_kernel.hpp"
#include "cd/golden.hpp"
#include "cd/npy.hpp"
#include "cd/scene.hpp"
#include "cd/stages.hpp"
#include "cd/trt.hpp"
#include "height_internal.hpp"

namespace {

void save_window(const std::string& path, const float* device, size_t n, const std::vector<size_t>& shape,
                 cudaStream_t stream) {
  std::vector<float> host(n);
  CD_CUDA_CHECK(cudaMemcpyAsync(host.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  cd::save_npy(path, host.data(), shape);
}

// numpy float64 hex of scipy's Gaussian kernel for sigma 2.5, radius 10
// (centre first), used to check gaussian_half_kernel.
const char* kNumpyGauss[] = {"0x1.46d23c3645548p-3", "0x1.2db1ab5af48bbp-3", "0x1.daa44ff00cffdp-4",
                             "0x1.3e29751c76d89p-4", "0x1.6b795631f5881p-5", "0x1.61d7f2f8c51c2p-6",
                             "0x1.2589592bde2b1p-7", "0x1.9f01e699060cep-9", "0x1.f3fdc844de712p-11",
                             "0x1.00a8053ff8116p-12", "0x1.c11200a02c7e8p-15"};

bool check_gaussian() {
  std::vector<double> w = cd::gaussian_half_kernel(2.5, 10);
  bool ok = true;
  for (int k = 0; k <= 10; ++k) ok = ok && w[k] == std::strtod(kNumpyGauss[k], nullptr);
  std::printf("gaussian kernel (sigma 2.5) identical to numpy: %s\n", ok ? "yes" : "NO");
  return ok;
}

std::vector<std::pair<int, int>> parse_windows(const std::string& s) {
  std::vector<std::pair<int, int>> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ';')) {
    int i, j;
    if (std::sscanf(item.c_str(), "%d,%d", &i, &j) == 2) out.emplace_back(i, j);
  }
  return out;
}

// The resampling step on Python's own 10 m height must reproduce Python's
// 60 m output bit for bit (NaN included).
bool check_resample(const std::string& dir, cudaStream_t stream) {
  cd::NpyArray h10 = cd::load_npy(dir + "/height10.npy");
  cd::NpyArray ref = cd::load_npy(dir + "/cloud_height.npy");
  if (h10.dtype != "<f4" || ref.dtype != "<f4" || h10.shape.size() != 2) {
    std::fprintf(stderr, "resample check: unexpected npy files in %s\n", dir.c_str());
    return false;
  }
  cd::DeviceRaster<float> work;
  work.allocate(1, static_cast<int>(h10.shape[0]), static_cast<int>(h10.shape[1]), 10.0);
  work.data.upload(h10.as<float>(), h10.count(), stream);
  cd::HostRaster<float> got = cd::to_host(cd::height::resample_height(work, 60.0, stream), stream);
  if (got.data.size() != ref.count()) {
    std::fprintf(stderr, "resample check: shape mismatch\n");
    return false;
  }
  size_t differ = 0;
  for (size_t i = 0; i < ref.count(); ++i) {
    uint32_t a, b;
    std::memcpy(&a, &got.data[i], 4);
    std::memcpy(&b, ref.as<float>() + i, 4);
    const bool both_nan = got.data[i] != got.data[i] && ref.as<float>()[i] != ref.as<float>()[i];
    differ += (a != b && !both_nan);
  }
  std::printf("resample check (Python height10 -> 60 m): %zu of %zu pixels differ from Python\n", differ,
              ref.count());
  return differ == 0;
}

bool same_bits(const cd::HostRaster<float>& a, const cd::HostRaster<float>& b) {
  return a.data.size() == b.data.size() &&
         std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(float)) == 0;
}

void stats(const std::vector<float>& h) {
  size_t nan = 0, n = 0;
  double sum = 0.0;
  for (float v : h) {
    if (v != v) {
      ++nan;
    } else {
      ++n;
      sum += v;
    }
  }
  std::printf("output: NaN %.2f%%, mean height %.1f m\n", 100.0 * nan / h.size(), n ? sum / n : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s GOLDEN_DIR ENGINE_PLAN OUT_DIR [--debug \"i,j;i,j\"]\n", argv[0]);
    return 2;
  }
  const std::string golden = argv[1], plan = argv[2], out_dir = argv[3];
  std::string debug_windows, resample_dir;
  bool debug = false;
  for (int a = 4; a < argc; ++a) {
    if (std::strcmp(argv[a], "--debug") == 0) {
      debug = true;
      if (a + 1 < argc) debug_windows = argv[++a];
    } else if (std::strcmp(argv[a], "--resample-check") == 0 && a + 1 < argc) {
      resample_dir = argv[++a];
    }
  }
  std::filesystem::create_directories(out_dir);
  bool ok = check_gaussian();

  cd::CudaStream stream_owner;
  cudaStream_t stream = stream_owner.get();
  cd::Scene scene;
  cd::DeviceRaster<uint8_t> mask;
  {
    cd::StageTimer t("load golden scene + mask");
    scene = cd::load_golden_scene(golden, stream);
    cd::NpyArray m = cd::load_npy(golden + "/outputs/cloud_mask.npy");
    if (m.dtype != "|u1" || m.shape.size() != 2) {
      std::fprintf(stderr, "test_height: unexpected cloud_mask.npy\n");
      return 1;
    }
    mask.bands = 1;
    mask.height = static_cast<int>(m.shape[0]);
    mask.width = static_cast<int>(m.shape[1]);
    mask.res_m = 15.0;
    mask.data.upload(m.as<uint8_t>(), m.count(), stream);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  std::unique_ptr<cd::TrtEngine> engine;
  {
    cd::StageTimer t("load engine");
    engine = std::make_unique<cd::TrtEngine>(plan);
  }

  std::vector<cd::HostRaster<float>> runs;
  for (const char* label : {"height (cold)", "height (warm)", "height (third run)"}) {
    cd::DeviceRaster<float> height;
    {
      cd::StageTimer t(label);
      height = cd::run_cloud_height(scene, mask, *engine, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    runs.push_back(cd::to_host(height, stream));
  }
  const cd::HostRaster<float>& h = runs.front();
  const bool repeatable = same_bits(h, runs[1]) && same_bits(h, runs[2]);
  std::printf("repeat runs bitwise identical: %s\n", repeatable ? "yes" : "NO");
  ok = repeatable && ok;
  std::printf("output %d x %d at %.0f m\n", h.height, h.width, h.res_m);
  stats(h.data);
  cd::save_npy(out_dir + "/cloud_height.npy", h.data.data(),
               {static_cast<size_t>(h.height), static_cast<size_t>(h.width)});

  if (debug) {
    cd::height::Debug dbg;
    cd::DeviceRaster<float> h10;
    dbg.height_work = &h10;
    dbg.dump_windows = parse_windows(debug_windows);
    dbg.dump_dir = out_dir + "/debug";
    dbg.save_window = save_window;
    std::filesystem::create_directories(dbg.dump_dir);
    cd::DeviceRaster<float> again = cd::height::run(scene, mask, *engine, stream, &dbg);
    const bool same = same_bits(h, cd::to_host(again, stream));
    std::printf("debug run bitwise identical: %s\n", same ? "yes" : "NO");
    ok = same && ok;
    cd::HostRaster<float> hh = cd::to_host(h10, stream);
    cd::save_npy(out_dir + "/height10.npy", hh.data.data(),
                 {static_cast<size_t>(hh.height), static_cast<size_t>(hh.width)});
    std::vector<int32_t> wl;
    for (auto [i, j] : dbg.windows_run) {
      wl.push_back(i);
      wl.push_back(j);
    }
    cd::save_npy(out_dir + "/windows.npy", wl.data(), {dbg.windows_run.size(), 2});
    std::printf("debug: %zu windows run, height10 and %zu window dumps written\n", dbg.windows_run.size(),
                dbg.dump_windows.size());
  }
  if (!resample_dir.empty()) ok = check_resample(resample_dir, stream) && ok;
  std::printf("%s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
