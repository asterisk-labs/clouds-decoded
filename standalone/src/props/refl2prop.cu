// Build refl2prop features and invert pixels with positive cloud height.
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/stages.hpp"
#include "props.hpp"

namespace cd::props {
namespace {

constexpr double kWorkingRes = 60.0;        // Refl2PropConfig.working_resolution
constexpr float kNormHeightOffset = 0.0f;   // Refl2PropConfig.norm_height_offset
constexpr float kNormHeightScale = 1000.0f; // Refl2PropConfig.norm_height_scale
constexpr float kShadingRatio = 0.5f;       // Refl2PropConfig.default_shading_ratio
constexpr int kNumOutputs = 5;              // properties.tif bands

int albedo_band_index(const std::string& b) {
  for (size_t i = 0; i < kAlbedoBandNames.size(); ++i)
    if (b == kAlbedoBandNames[i]) return static_cast<int>(i);
  throw std::runtime_error("refl2prop: no albedo band " + b);
}

inline int div_up(long long a, int b) { return static_cast<int>((a + b - 1) / b); }

// ndimage.zoom order 0, grid_mode, mode mirror: source index of output k.
__device__ __forceinline__ int zoom0_index(int k, double zoom, int n) {
  double cc = (static_cast<double>(k) + 0.5) * zoom - 0.5;
  if (cc < 0.0) cc = -cc;  // mirror, |cc| < 1 here
  int i = static_cast<int>(floor(cc + 0.5));
  return i > n - 1 ? n - 1 : i;
}

__device__ __forceinline__ float nan_to_num(float v) {
  if (isnan(v)) return 0.0f;
  if (isinf(v)) return v > 0.0f ? FLT_MAX : -FLT_MAX;
  return v;
}

__global__ void valid_flags_kernel(const float* height, int n, int* flags) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = height[i] > 0.0f ? 1 : 0;  // ~(height > 0) is masked, NaN included
}

__global__ void any_positive_kernel(const float* height, int n, int* any) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && height[i] > 0.0f) atomicExch(any, 1);
}

__global__ void compact_kernel(const int* flags, const int* pos, int n, int* index, int* count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (flags[i]) index[pos[i]] = i;
  if (i == n - 1) *count = pos[i] + flags[i];
}

struct FeatureParams {
  const uint16_t* dn;  // 11 x H x W refocused DN
  int h, w;
  float offset[11];
  float quant;
  const float* albedo;  // 13 x AH x AW
  int ah, aw;
  int albedo_band[11];
  const float* height;
  float sza, mu, phi;
  const int* index;
  int n;
  float* x;  // n x 27
};

__global__ void features_kernel(FeatureParams p) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= p.n) return;
  const int pix = p.index[k];
  const int r = pix / p.w, c = pix % p.w;
  const size_t plane = static_cast<size_t>(p.h) * p.w;
  float* row = p.x + static_cast<size_t>(k) * kNumFeatures;
  for (int b = 0; b < 11; ++b) {
    const float dn = static_cast<float>(p.dn[b * plane + pix]);
    row[b] = nan_to_num(__fdiv_rn(__fadd_rn(dn, p.offset[b]), p.quant));
  }
  const int ar = zoom0_index(r, static_cast<double>(p.ah) / p.h, p.ah);
  const int ac = zoom0_index(c, static_cast<double>(p.aw) / p.w, p.aw);
  const size_t aplane = static_cast<size_t>(p.ah) * p.aw;
  for (int b = 0; b < 11; ++b)
    row[11 + b] = nan_to_num(p.albedo[p.albedo_band[b] * aplane + static_cast<size_t>(ar) * p.aw + ac]);
  row[22] = nan_to_num(p.sza);
  row[23] = kShadingRatio;
  row[24] = nan_to_num(__fdiv_rn(__fsub_rn(p.height[pix], kNormHeightOffset), kNormHeightScale));
  row[25] = nan_to_num(p.mu);
  row[26] = nan_to_num(p.phi);
}

__global__ void fill_kernel(float* a, size_t n, float v) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    a[i] = v;
}

__global__ void scatter_kernel(const float* out0, const float* out1, const int* index, int n, size_t plane,
                               float* props) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const size_t pix = index[k];
  for (int b = 0; b < 4; ++b) props[b * plane + pix] = out0[static_cast<size_t>(k) * 4 + b];
  props[4 * plane + pix] = out1[k];
}

}  // namespace

static void validate_inputs(const DeviceRaster<float>& height, const DeviceRaster<float>& albedo) {
  if (height.bands < 1 || height.res_m <= 0.0) throw std::runtime_error("refl2prop: bad height raster");
  if (std::abs(height.res_m - kWorkingRes) > 0.5)
    throw std::runtime_error("refl2prop: the height must be at 60 m");
  if (albedo.bands != 13) throw std::runtime_error("refl2prop: expected 13 albedo bands");
}

static bool has_positive_height(const DeviceRaster<float>& height, cudaStream_t stream) {
  const int n = height.height * height.width;
  if (n <= 0) return false;
  DeviceBuffer<int> any(1);
  any.fill_zero(stream);
  any_positive_kernel<<<div_up(n, 256), 256, 0, stream>>>(height.data.data(), n, any.data());
  CD_CUDA_CHECK_LAUNCH();
  int found = 0;
  CD_CUDA_CHECK(cudaMemcpyAsync(&found, any.data(), sizeof(found), cudaMemcpyDeviceToHost, stream));
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  return found != 0;
}

Features build_features(const Scene& scene, const DeviceRaster<uint16_t>& refocused,
                        const DeviceRaster<float>& height, const DeviceRaster<float>& albedo,
                        cudaStream_t stream) {
  validate_inputs(height, albedo);
  if (refocused.bands != static_cast<int>(kPropBands.size()) || refocused.height != height.height ||
      refocused.width != height.width)
    throw std::runtime_error("refl2prop: refocused bands and height grids differ");

  const int n = height.height * height.width;
  Features f;
  DeviceBuffer<int> flags(n), pos(n), count(1);
  f.index.resize(n);
  valid_flags_kernel<<<div_up(n, 256), 256, 0, stream>>>(height.data.data(), n, flags.data());
  CD_CUDA_CHECK_LAUNCH();
  size_t temp_bytes = 0;
  CD_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, flags.data(), pos.data(), n, stream));
  DeviceBuffer<uint8_t> temp(temp_bytes);
  CD_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.data(), temp_bytes, flags.data(), pos.data(), n, stream));
  compact_kernel<<<div_up(n, 256), 256, 0, stream>>>(flags.data(), pos.data(), n, f.index.data(), count.data());
  CD_CUDA_CHECK_LAUNCH();
  CD_CUDA_CHECK(cudaMemcpyAsync(&f.n, count.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (f.n == 0) return f;

  FeatureParams p{};
  p.dn = refocused.data.data();
  p.h = height.height;
  p.w = height.width;
  for (size_t b = 0; b < kPropBands.size(); ++b) {
    p.offset[b] = scene.band(kPropBands[b]).add_offset;
    p.albedo_band[b] = albedo_band_index(kPropBands[b]);
  }
  p.quant = scene.quantification;
  p.albedo = albedo.data.data();
  p.ah = albedo.height;
  p.aw = albedo.width;
  p.height = height.data.data();
  // to_grid(): float32 of the float64 scene values.
  constexpr double kPi = 3.141592653589793238462643383279502884;
  p.sza = static_cast<float>(scene.sun_zenith);
  p.mu = static_cast<float>(std::cos(scene.view_zenith * (kPi / 180.0)));
  p.phi = static_cast<float>(std::abs(scene.sun_azimuth - scene.view_azimuth) * (kPi / 180.0));
  p.index = f.index.data();
  p.n = f.n;
  f.x.resize(static_cast<size_t>(f.n) * kNumFeatures);
  p.x = f.x.data();
  features_kernel<<<div_up(f.n, 256), 256, 0, stream>>>(p);
  CD_CUDA_CHECK_LAUNCH();
  // The stream must finish using the scan buffers before they are destroyed.
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  return f;
}

DeviceRaster<float> invert(const Features& f, int height, int width, double res_m, TrtEngine& engine,
                           cudaStream_t stream) {
  DeviceRaster<float> props;
  props.allocate(kNumOutputs, height, width, res_m);
  const size_t plane = props.plane();
  fill_kernel<<<1024, 256, 0, stream>>>(props.data.data(), props.data.size(), NAN);
  CD_CUDA_CHECK_LAUNCH();
  if (f.n == 0) return props;

  DeviceBuffer<float> out0(static_cast<size_t>(f.n) * 4), out1(f.n);
  const int64_t max_batch = engine.max_dim("x", 0);
  if (max_batch < 1) throw std::runtime_error("refl2prop: engine max batch < 1");
  const int64_t chunks = (f.n + max_batch - 1) / max_batch;
  // Equal chunks, multiples of 256 rows so every bound address stays aligned.
  int64_t chunk = ((f.n + chunks - 1) / chunks + 255) / 256 * 256;
  chunk = std::min(chunk, max_batch);
  for (int64_t off = 0; off < f.n; off += chunk) {
    const int64_t m = std::min<int64_t>(chunk, f.n - off);
    engine.set_input_shape("x", {m, kNumFeatures});
    const std::vector<int64_t> s0 = engine.shape("out0"), s1 = engine.shape("out1");
    if (s0.size() != 2 || s0[0] != m || s0[1] != 4 || s1.size() != 1 || s1[0] != m)
      throw std::runtime_error("refl2prop: unexpected engine output shapes");
    engine.set_tensor("x", const_cast<float*>(f.x.data()) + off * kNumFeatures);
    engine.set_tensor("out0", out0.data() + off * 4);
    engine.set_tensor("out1", out1.data() + off);
    engine.enqueue(stream);
  }
  scatter_kernel<<<div_up(f.n, 256), 256, 0, stream>>>(out0.data(), out1.data(), f.index.data(), f.n, plane,
                                                       props.data.data());
  CD_CUDA_CHECK_LAUNCH();
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  return props;
}

}  // namespace cd::props

namespace cd {

DeviceRaster<float> run_cloud_properties(const Scene& scene, const DeviceRaster<float>& height,
                                         const DeviceRaster<float>& albedo, TrtEngine& engine,
                                         cudaStream_t stream) {
  props::validate_inputs(height, albedo);
  if (!props::has_positive_height(height, stream))
    return props::invert(props::Features{}, height.height, height.width, height.res_m, engine, stream);
  DeviceRaster<uint16_t> refocused = props::refocus(scene, height, stream);
  props::Features f = props::build_features(scene, refocused, height, albedo, stream);
  return props::invert(f, height.height, height.width, height.res_m, engine, stream);
}

}  // namespace cd
