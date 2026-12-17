// Python's data-driven albedo fallback: per-pixel MLP on geometry features,
// then one scene-wide mean per band over the valid pixels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "albedo_detail.hpp"
#include "cd/stages.hpp"

namespace cd::albedo_detail {
namespace {

constexpr int kNumFeatures = 15;  // INPUT_FEATURE_NAMES
constexpr int kNumBands = 13;
constexpr double kGridStep = 5000.0;  // get_angles_at_pixels assumes 5 km between angle grid nodes
constexpr double kDeg2Rad = 3.141592653589793238462643383279502884 / 180.0;  // np.radians, float64
constexpr float kDeg2RadF = 3.14159265358979323846f / 180.0f;               // np.radians, float32

// NumPy's float32 sin and cos (simd_sincos_f32 with FMA): Cody-Waite
// reduction to [-pi/4, pi/4], then minimax polynomials; libm beyond.
float numpy_sincosf(float x, bool cosine) {
  if (!(std::fabs(x) <= (cosine ? 71476.0625f : 117435.992f))) return cosine ? std::cos(x) : std::sin(x);
  float q = x * 0x1.45f306p-1f;
  q = (q + 0x1.800000p+23f) - 0x1.800000p+23f;  // rint
  float r = std::fma(q, -0x1.921fb0p+00f, x);
  r = std::fma(q, -0x1.5110b4p-22f, r);
  r = std::fma(q, -0x1.846988p-48f, r);
  const float r2 = r * r;
  float c = std::fma(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
  c = std::fma(c, r2, 0x1.55553cp-05f);
  c = std::fma(c, r2, -0x1.000000p-01f);
  c = std::fma(c, r2, 0x1.000000p+00f);
  float s = std::fma(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
  s = std::fma(s, r2, 0x1.11119ap-07f);
  s = std::fma(s, r2, -0x1.555556p-03f);
  s = std::fma(s, r2, 0.0f);
  s = std::fma(s, r, r);
  const uint32_t quadrant = static_cast<uint32_t>(static_cast<int32_t>(q)) + (cosine ? 1u : 0u);
  const float v = (quadrant & 1u) == 0 ? s : c;
  return (quadrant & 2u) ? 0.0f - v : v;
}

// RegularGridInterpolator(method="linear", fill_value=None) on nodes k * 5 km:
// the interval of find_interval_ascending (extrapolating at both ends) and
// evaluate_linear_2d's operation order.
int grid_interval(double v, int n) {
  int i = 0;
  while (i < n - 2 && (i + 1) * kGridStep <= v) ++i;
  return i;
}

double interp_linear(const std::vector<double>& g, int rows, int cols, double y, double x) {
  const int i0 = grid_interval(y, rows), i1 = grid_interval(x, cols);
  const double y0 = (y - i0 * kGridStep) / kGridStep;
  const double y1 = (x - i1 * kGridStep) / kGridStep;
  const size_t a = static_cast<size_t>(i0) * cols + i1, b = a + cols;
  double r = 0.0;
  r = r + g[a] * (1 - y0) * (1 - y1);
  r = r + g[a + 1] * (1 - y0) * y1;
  r = r + g[b] * y0 * (1 - y1);
  r = r + g[b + 1] * y0 * y1;
  return r;
}

float nan_to_num(float v) {
  if (std::isnan(v)) return 0.0f;
  if (std::isinf(v)) return v > 0 ? 3.40282347e38f : -3.40282347e38f;
  return v;
}

// NumPy's float32 pairwise sum (FLOAT_pairwise_sum).
float pairwise_sum_f32(const float* a, size_t n) {
  if (n < 8) {
    float res = -0.0f;
    for (size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    float r[8];
    for (int k = 0; k < 8; ++k) r[k] = a[k];
    size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int k = 0; k < 8; ++k) r[k] += a[i + k];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise_sum_f32(a, n2) + pairwise_sum_f32(a + n2, n - n2);
}

__global__ void k_gather(const uint8_t* __restrict__ src, const int64_t* __restrict__ idx, int n,
                         uint8_t* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[idx[i]];
}

struct BandValues {
  float v[kNumBands];
};
__global__ void k_fill_valid(BandValues values, size_t plane, float* __restrict__ out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < plane * kNumBands && !isnan(out[i])) out[i] = values.v[i / plane];
}

int blocks_for(size_t n, int threads) { return static_cast<int>((n + threads - 1) / threads); }

}  // namespace

void run_datadriven(const Scene& scene, TrtEngine& engine, DeviceRaster<float>& out, cudaStream_t stream,
                    Debug* dbg) {
  const Band& b02 = scene.band("B02");
  const size_t plane = out.plane();
  std::vector<float> first(plane);
  CD_CUDA_CHECK(
      cudaMemcpyAsync(first.data(), out.data.data(), plane * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  // Only pixels outside the B02 nodata mask enter the band means, in row-major order.
  std::vector<int> pixels;
  for (size_t p = 0; p < plane; ++p)
    if (!std::isnan(first[p])) pixels.push_back(static_cast<int>(p));
  const size_t n = pixels.size();
  if (dbg) dbg->dd_pixels = pixels;
  if (n == 0) return;

  // _build_feature_grid: output pixel centres in map coordinates and on the B02 grid.
  const double scene_res = b02.res_m, out_res = out.res_m;
  const double scale = out_res / scene_res;
  std::vector<double> x(n), y(n), lat(n), lon(n);
  std::vector<int64_t> det_idx(n);
  std::vector<double> ref_row(n), ref_col(n);
  for (size_t k = 0; k < n; ++k) {
    const double r = pixels[k] / out.width, c = pixels[k] % out.width;
    x[k] = scene.geo.x0 + (c + 0.5) * out_res;
    y[k] = scene.geo.y0 + (r + 0.5) * -out_res;
    ref_row[k] = r * scale + scale / 2;
    ref_col[k] = c * scale + scale / 2;
    const int64_t fr = std::clamp<int64_t>(static_cast<int64_t>(ref_row[k]), 0, b02.height - 1);
    const int64_t fc = std::clamp<int64_t>(static_cast<int64_t>(ref_col[k]), 0, b02.width - 1);
    det_idx[k] = fr * b02.width + fc;
  }
  utm_to_lat_lon(scene.geo.epsg, x.data(), y.data(), n, lat.data(), lon.data());

  DeviceBuffer<int64_t> d_idx;
  d_idx.upload(det_idx.data(), n, stream);
  DeviceBuffer<uint8_t> d_det(n);
  k_gather<<<blocks_for(n, 256), 256, 0, stream>>>(b02.detector.data(), d_idx.data(), static_cast<int>(n),
                                                    d_det.data());
  CD_CUDA_CHECK_LAUNCH();
  const std::vector<uint8_t> detector = d_det.download(stream);

  const AngleGrids grids = read_angle_grids(scene.safe_dir);
  const int doy = day_of_year(scene.sensing_time);
  const double doy_rad = 2.0 * 3.141592653589793238462643383279502884 * doy / 365.25;
  const float sin_doy = static_cast<float>(std::sin(doy_rad)), cos_doy = static_cast<float>(std::cos(doy_rad));

  // engineer_features, column order of INPUT_FEATURE_NAMES.
  std::vector<float> features(n * kNumFeatures);
  std::vector<float> angles(dbg ? n * 4 : 0);
  for (size_t k = 0; k < n; ++k) {
    const double py = ref_row[k] * scene_res, px = ref_col[k] * scene_res;
    const float sz = static_cast<float>(interp_linear(grids.sun_zenith, grids.rows, grids.cols, py, px));
    const float sa = static_cast<float>(interp_linear(grids.sun_azimuth, grids.rows, grids.cols, py, px));
    const float vz = static_cast<float>(interp_linear(grids.view_zenith, grids.rows, grids.cols, py, px));
    const float va = static_cast<float>(interp_linear(grids.view_azimuth, grids.rows, grids.cols, py, px));
    const float rel = (sa - va) * kDeg2RadF;
    float* f = features.data() + k * kNumFeatures;
    f[0] = static_cast<float>(std::sin(lat[k] * kDeg2Rad));
    f[1] = static_cast<float>(std::cos(lat[k] * kDeg2Rad));
    f[2] = static_cast<float>(std::sin(lon[k] * kDeg2Rad));
    f[3] = static_cast<float>(std::cos(lon[k] * kDeg2Rad));
    f[4] = numpy_sincosf(sz * kDeg2RadF, true);
    f[5] = numpy_sincosf(vz * kDeg2RadF, true);
    f[6] = numpy_sincosf(rel, false);
    f[7] = numpy_sincosf(rel, true);
    // Python without cfgrib: wind 0 m/s from 0 degrees; no bathymetry: depth term log10(1).
    f[8] = 0.0f;
    f[9] = 0.0f;
    f[10] = 1.0f;
    f[11] = 0.0f;
    f[12] = sin_doy;
    f[13] = cos_doy;
    f[14] = std::fmod(static_cast<float>(detector[k]), 2.0f);
    for (int j = 0; j < kNumFeatures; ++j) f[j] = nan_to_num(f[j]);
    if (dbg) {
      angles[k * 4 + 0] = sz;
      angles[k * 4 + 1] = sa;
      angles[k * 4 + 2] = vz;
      angles[k * 4 + 3] = va;
    }
  }

  DeviceBuffer<float> d_x, d_y(n * kNumBands);
  d_x.upload(features.data(), features.size(), stream);
  const int64_t max_batch = engine.max_dim("x", 0);
  const int64_t chunks = (static_cast<int64_t>(n) + max_batch - 1) / max_batch;
  // Equal chunks, multiples of 256 rows so every bound address stays aligned.
  int64_t chunk = ((static_cast<int64_t>(n) + chunks - 1) / chunks + 255) / 256 * 256;
  chunk = std::min(chunk, max_batch);
  for (int64_t off = 0; off < static_cast<int64_t>(n); off += chunk) {
    const int64_t m = std::min<int64_t>(chunk, static_cast<int64_t>(n) - off);
    engine.set_input_shape("x", {m, kNumFeatures});
    const std::vector<int64_t> s = engine.shape("out0");
    if (s.size() != 2 || s[0] != m || s[1] != kNumBands)
      throw std::runtime_error("albedo: unexpected data-driven engine output shape");
    engine.set_tensor("x", d_x.data() + off * kNumFeatures);
    engine.set_tensor("out0", d_y.data() + off * kNumBands);
    engine.enqueue(stream);
  }
  const std::vector<float> pred = d_y.download(stream);

  // np.clip(pred, 0, None), then each band's float32 np.mean over the valid
  // pixels: a pairwise sum divided as float64 by the count.
  std::array<float, kNumBands> means{};
  std::vector<float> v(n);
  for (int b = 0; b < kNumBands; ++b) {
    for (size_t k = 0; k < n; ++k) {
      const float p = pred[k * kNumBands + b];
      v[k] = p < 0.0f ? 0.0f : p;
    }
    const float sum = 0.0f + pairwise_sum_f32(v.data(), n);
    means[b] = static_cast<float>(static_cast<double>(sum) / static_cast<double>(n));
  }

  // The model outputs kBandNames order; out has the albedo stage's order.
  BandValues bv;
  for (int j = 0; j < kNumBands; ++j)
    for (int b = 0; b < kNumBands; ++b)
      if (std::string(kAlbedoBandNames[j]) == kBandNames[b]) bv.v[j] = means[b];
  k_fill_valid<<<blocks_for(plane * kNumBands, 256), 256, 0, stream>>>(bv, plane, out.data.data());
  CD_CUDA_CHECK_LAUNCH();
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (dbg) {
    dbg->dd_lat_lon.resize(2 * n);
    for (size_t k = 0; k < n; ++k) {
      dbg->dd_lat_lon[2 * k] = lat[k];
      dbg->dd_lat_lon[2 * k + 1] = lon[k];
    }
    dbg->dd_angles = std::move(angles);
    dbg->dd_features = std::move(features);
    dbg->dd_pred = pred;
    dbg->dd_means.assign(means.begin(), means.end());
    dbg->grids = grids;
  }
}

}  // namespace cd::albedo_detail
