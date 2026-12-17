// Parallax correction with scipy-compatible interpolation and resampling.
#include <algorithm>
#include <cmath>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>

#include "props.hpp"

namespace cd::props {
namespace {

// clouds_decoded.constants.ORBITAL_VELOCITY as numpy computes it
// (sqrt(G * M / (altitude + R))), and SPACECRAFT_ALTITUDE.
constexpr double kOrbitalVelocity = 0x1.d24a323080393p+12;
constexpr double kSpacecraftAltitude = 790000.0;
constexpr double kOutputRes = 60.0;  // RefocusConfig.output_resolution

double time_delay(const std::string& band) {
  static const std::map<std::string, double> d = {
      {"B02", 0.0},   {"B03", 0.527}, {"B04", 1.005}, {"B08", 0.263}, {"B05", 1.269},
      {"B06", 1.525}, {"B07", 1.790}, {"B8A", 2.055}, {"B11", 1.468}, {"B12", 2.085},
      {"B01", 2.314}, {"B09", 2.586}, {"B10", 0.851}};
  return d.at(band);
}

// scipy.ndimage _gaussian_kernel1d(sigma, 0, int(4 * sigma + 0.5)), bit-exact
// values; w[0] is the outermost tap, w[radius] the centre.
struct GaussKernel {
  int radius;
  double w[11];
};
constexpr GaussKernel kGaussSigma25 = {
    10,
    {0x1.c11200a02c7e8p-15, 0x1.00a8053ff8116p-12, 0x1.f3fdc844de712p-11, 0x1.9f01e699060cep-9,
     0x1.2589592bde2b1p-7, 0x1.61d7f2f8c51c2p-6, 0x1.6b795631f5881p-5, 0x1.3e29751c76d89p-4,
     0x1.daa44ff00cffdp-4, 0x1.2db1ab5af48bbp-3, 0x1.46d23c3645548p-3}};
constexpr GaussKernel kGaussSigma10 = {
    4,
    {0x1.18a9c4fd536c6p-13, 0x1.22724cb7eb269p-8, 0x1.ba4b99d1799abp-5, 0x1.ef8eb9ad499bap-3,
     0x1.9884a307594fbp-2}};

// Pole of the cubic B-spline prefilter, the literal scipy uses.
constexpr double kSplinePole = -0.267949192431122706472553658494127633;

inline int div_up(long long a, int b) { return static_cast<int>((a + b - 1) / b); }

// ndimage mode "mirror" (numpy pad "reflect"): -1 -> 1, n -> n - 2.
__device__ __forceinline__ int mirror_index(int i, int n) {
  if (n == 1) return 0;
  const int period = 2 * n - 2;
  if (i < 0) i = -i;
  i %= period;
  return i < n ? i : period - i;
}

__device__ __forceinline__ int clamp_index(long long i, int n) {
  return i < 0 ? 0 : (i >= n ? n - 1 : static_cast<int>(i));
}

// np.interp(i * bres + bres / 2, arange(hn) * hres + hres / 2, arange(hn)):
// position of band pixel centre i in height-grid pixel units.
__device__ double height_coord(int i, int bres, double hres, int hn) {
  const double x = static_cast<double>(static_cast<long long>(i) * bres) + bres / 2.0;
  const double x0 = hres / 2.0;
  const double xlast = static_cast<double>(hn - 1) * hres + x0;
  if (x < x0) return 0.0;
  if (x >= xlast) return static_cast<double>(hn - 1);
  int j = static_cast<int>(floor((x - x0) / hres));
  double xj = static_cast<double>(j) * hres + x0;
  while (xj > x) xj = static_cast<double>(--j) * hres + x0;
  double xj1 = static_cast<double>(j + 1) * hres + x0;
  while (xj1 <= x) {
    ++j;
    xj = xj1;
    xj1 = static_cast<double>(j + 1) * hres + x0;
  }
  if (x == xj) return static_cast<double>(j);
  const double slope = (static_cast<double>(j + 1) - static_cast<double>(j)) / (xj1 - xj);
  return slope * (x - xj) + static_cast<double>(j);
}

// ndimage.map_coordinates(a, [[r], [c]], order=1, mode='nearest') for one
// point: weights (1 - x, 1 - (1 - x)), out-of-range taps clamped to the edge,
// sum over the 2 x 2 footprint in row-major order. NaN taps propagate even
// with zero weight, as in scipy.
template <class T>
__device__ double bilinear_nearest(const T* a, int h, int w, double r, double c) {
  const double fr = floor(r), fc = floor(c);
  const double xr = r - fr, xc = c - fc;
  const double wr0 = 1.0 - xr, wr1 = 1.0 - wr0;
  const double wc0 = 1.0 - xc, wc1 = 1.0 - wc0;
  const long long sr = static_cast<long long>(fr), sc = static_cast<long long>(fc);
  const int r0 = clamp_index(sr, h), r1 = clamp_index(sr + 1, h);
  const int c0 = clamp_index(sc, w), c1 = clamp_index(sc + 1, w);
  const size_t W = static_cast<size_t>(w);
  double t = 0.0;
  t += (static_cast<double>(a[r0 * W + c0]) * wr0) * wc0;
  t += (static_cast<double>(a[r0 * W + c1]) * wr0) * wc1;
  t += (static_cast<double>(a[r1 * W + c0]) * wr1) * wc0;
  t += (static_cast<double>(a[r1 * W + c1]) * wr1) * wc1;
  return t;
}

struct WarpParams {
  const uint16_t* dn;
  const uint8_t* detector;
  int h, w, res;
  const float* height;  // 60 m grid
  int hh, hw;
  double hres;
  bool same_grid;          // height grid == band grid: no interpolation
  const double* hrow;      // height_coord of every band row (unless same_grid)
  const double* hcol;      // height_coord of every band column (unless same_grid)
  double motion_in_space;  // ORBITAL_VELOCITY * time delay
  double cos_az, sin_az;   // of image_azimuth (radians)
  uint16_t* out;
  unsigned* mm;            // min/max of out, or nullptr
};

// Height-grid coordinates of the band rows (out[0, h)) and columns (out[h, h + w)).
__global__ void height_coords_kernel(int h, int w, int res, double hres, int hh, int hw, double* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < h) out[i] = height_coord(i, res, hres, hh);
  else if (i < h + w) out[i] = height_coord(i - h, res, hres, hw);
}

// Warp-level min/max of the values each thread holds, folded into
// mm[0] (min) and mm[1] (max) with atomics. Every thread of the warp must call it.
__device__ __forceinline__ void reduce_minmax(unsigned lo, unsigned hi, unsigned* mm) {
  for (int o = 16; o > 0; o >>= 1) {
    lo = min(lo, __shfl_down_sync(0xFFFFFFFFu, lo, o));
    hi = max(hi, __shfl_down_sync(0xFFFFFFFFu, hi, o));
  }
  if ((threadIdx.x & 31) == 0 && lo <= hi) {
    atomicMin(&mm[0], lo);
    atomicMax(&mm[1], hi);
  }
}

// One band pixel per thread; blocks of 32 x k threads so a warp is one row
// segment. Also accumulates the min/max of the warped band into p.mm.
__global__ void warp_kernel(WarpParams p) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  unsigned lo = 0xFFFFFFFFu, hi = 0;
  if (r < p.h && c < p.w) {
    const size_t idx = static_cast<size_t>(r) * p.w + c;
    float hb;
    if (p.same_grid) {
      hb = p.height[idx];
    } else {
      hb = static_cast<float>(bilinear_nearest(p.height, p.hh, p.hw, p.hrow[r], p.hcol[c]));
    }
    // heightsToOffsets: heights * motion_in_space / SPACECRAFT_ALTITUDE / pixel_size
    double off = (static_cast<double>(hb) * p.motion_in_space) / kSpacecraftAltitude;
    off = off / static_cast<double>(p.res);
    off = off * ((p.detector[idx] % 2 == 0) ? 1.0 : -1.0);
    double ro = off * p.cos_az;
    double co = off * p.sin_az;
    if (!isfinite(ro)) ro = 0.0;
    if (!isfinite(co)) co = 0.0;
    const double t = bilinear_nearest(p.dn, p.h, p.w, static_cast<double>(r) + ro,
                                      static_cast<double>(c) + co);
    const uint16_t v = static_cast<uint16_t>(t);  // astype(uint16): truncation, t >= 0
    p.out[idx] = v;
    lo = hi = v;
  }
  if (p.mm) reduce_minmax(lo, hi, p.mm);
}

// mm[0] = min, mm[1] = max of a uint16 array (mm preset to {~0u, 0}).
__global__ void minmax_kernel(const uint16_t* a, size_t n, unsigned* mm) {
  unsigned lo = 0xFFFFFFFFu, hi = 0;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const unsigned v = a[i];
    lo = v < lo ? v : lo;
    hi = v > hi ? v : hi;
  }
  reduce_minmax(lo, hi, mm);
}

// Row of the input feeding output row `o` of a Gaussian pass along axis 0.
// pair_zoom == 0: all rows (o itself). Otherwise only the two rows that the
// order-1 zoom of factor `pair_zoom` reads: o = 2 * i + t -> floor(cc_i) + t.
__device__ __forceinline__ int axis0_source_row(int o, double pair_zoom, int rows) {
  if (pair_zoom == 0.0) return o;
  const int i = o >> 1;
  const double cc = (static_cast<double>(i) + 0.5) * pair_zoom - 0.5;
  return mirror_index(static_cast<int>(floor(cc)) + (o & 1), rows);
}

// ndimage.correlate1d with a symmetric kernel, mode mirror, along axis 0:
// out = in[i] * w_c + sum_{k=R..1} (in[i-k] + in[i+k]) * w_k.
template <class T>
__global__ void gauss_axis0_kernel(const T* in, int rows, int cols, GaussKernel k,
                                   double pair_zoom, double* out, int out_rows) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int o = blockIdx.y * blockDim.y + threadIdx.y;
  if (o >= out_rows || c >= cols) return;
  const int i = axis0_source_row(o, pair_zoom, rows);
  const size_t C = static_cast<size_t>(cols);
  double acc = static_cast<double>(in[i * C + c]) * k.w[k.radius];
  for (int j = k.radius; j >= 1; --j) {
    const int a = mirror_index(i - j, rows), b = mirror_index(i + j, rows);
    acc += (static_cast<double>(in[a * C + c]) + static_cast<double>(in[b * C + c])) * k.w[k.radius - j];
  }
  out[o * C + c] = acc;
}

__device__ __forceinline__ double gauss_axis1_at(const double* row, int cols, int c, const GaussKernel& k) {
  double acc = row[c] * k.w[k.radius];
  for (int j = k.radius; j >= 1; --j)
    acc += (row[mirror_index(c - j, cols)] + row[mirror_index(c + j, cols)]) * k.w[k.radius - j];
  return acc;
}

__global__ void gauss_axis1_kernel(const double* in, int rows, int cols, GaussKernel k, double* out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= rows || c >= cols) return;
  const size_t C = static_cast<size_t>(cols);
  out[r * C + c] = gauss_axis1_at(in + r * C, cols, c, k);
}

// Gaussian along axis 1 at the columns the order-1 zoom reads, the zoom
// itself (grid_mode, factor `zoom`), clip to [mm[0], mm[1]] and truncation.
// `rows2` holds the two axis-0-filtered rows of each output row (see
// axis0_source_row).
__global__ void gauss_axis1_zoom1_kernel(const double* rows2, int cols, GaussKernel k, double zoom,
                                         const unsigned* mm, uint16_t* out, int out_h, int out_w) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= out_h || j >= out_w) return;
  const double ccr = (static_cast<double>(i) + 0.5) * zoom - 0.5;
  const double xr = ccr - floor(ccr);
  const double wr0 = 1.0 - xr, wr1 = 1.0 - wr0;
  const double ccc = (static_cast<double>(j) + 0.5) * zoom - 0.5;
  const double fc = floor(ccc);
  const double xc = ccc - fc;
  const double wc0 = 1.0 - xc, wc1 = 1.0 - wc0;
  const int c0 = mirror_index(static_cast<int>(fc), cols), c1 = mirror_index(static_cast<int>(fc) + 1, cols);
  const double* row0 = rows2 + static_cast<size_t>(2 * i) * cols;
  const double* row1 = row0 + cols;
  double t = 0.0;
  t += (gauss_axis1_at(row0, cols, c0, k) * wr0) * wc0;
  t += (gauss_axis1_at(row0, cols, c1, k) * wr0) * wc1;
  t += (gauss_axis1_at(row1, cols, c0, k) * wr1) * wc0;
  t += (gauss_axis1_at(row1, cols, c1, k) * wr1) * wc1;
  t = fmin(fmax(t, static_cast<double>(mm[0])), static_cast<double>(mm[1]));
  out[static_cast<size_t>(i) * out_w + j] = static_cast<uint16_t>(t);
}

// Keep each column's spline recursion in scipy order; neighbouring threads process neighbouring columns.
constexpr int kUnroll = 16;

__global__ void spline_cols_kernel(double* a, int rows, int cols, double z, double gain, double z_n_1) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = rows;
  if (c >= cols || n < 2) return;
  const size_t S = static_cast<size_t>(cols);
  double* col = a + c;
  // _init_causal_mirror on the gained line.
  double c0 = col[0] * gain + z_n_1 * (col[(n - 1) * S] * gain);
  double z_i = z;
  if (z_n_1 != 0.0) {
    for (int i = 1; i < n - 1; ++i) {
      c0 += z_i * (col[i * S] * gain + z_n_1 * (col[(n - 1 - i) * S] * gain));
      z_i *= z;
    }
  } else {
    // z_n_1 * x == 0 exactly for finite x; once z_i underflows to 0 the
    // remaining terms add 0.
    for (int i = 1; i < n - 1 && z_i != 0.0; i += kUnroll) {
      double v[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) v[u] = i + u < n - 1 ? col[(i + u) * S] : 0.0;
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        if (i + u < n - 1) {
          c0 += z_i * (v[u] * gain);
          z_i *= z;
        }
      }
    }
  }
  c0 /= 1 - z_n_1 * z_n_1;
  // Causal pass: c[i] = gain * c[i] + z * c[i-1].
  col[0] = c0;
  double prev = c0, prev2 = c0;
  int i = 1;
  for (; i + kUnroll <= n; i += kUnroll) {
    double v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) v[u] = col[(i + u) * S];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      prev2 = prev;
      prev = v[u] * gain + z * prev;
      col[(i + u) * S] = prev;
    }
  }
  for (; i < n; ++i) {
    prev2 = prev;
    prev = col[i * S] * gain + z * prev;
    col[i * S] = prev;
  }
  // _init_anticausal_mirror, then c[i] = z * (c[i+1] - c[i]).
  double next = (z * prev2 + prev) * z / (z * z - 1);
  col[(n - 1) * S] = next;
  i = n - 2;
  for (; i - kUnroll + 1 >= 0; i -= kUnroll) {
    double v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) v[u] = col[(i - u) * S];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      next = z * (next - v[u]);
      col[(i - u) * S] = next;
    }
  }
  for (; i >= 0; --i) {
    next = z * (next - col[i * S]);
    col[i * S] = next;
  }
}

__global__ void transpose_kernel(const double* in, int rows, int cols, double* out) {
  __shared__ double tile[32][33];
  const int bx = blockIdx.x * 32, by = blockIdx.y * 32;
  for (int y = threadIdx.y; y < 32; y += blockDim.y) {
    const int r = by + y, c = bx + threadIdx.x;
    if (r < rows && c < cols) tile[y][threadIdx.x] = in[static_cast<size_t>(r) * cols + c];
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += blockDim.y) {
    const int c = bx + y, r = by + threadIdx.x;
    if (r < rows && c < cols) out[static_cast<size_t>(c) * rows + r] = tile[threadIdx.x][y];
  }
}

// scipy get_spline_interpolation_weights for order 3.
__device__ __forceinline__ void spline3_weights(double x, double w[4]) {
  x -= floor(x);
  const double y = x, z = 1.0 - x;
  w[1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
  w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
  w[0] = z * z * z / 6.0;
  w[3] = 1.0;
  for (int i = 0; i < 3; ++i) w[3] -= w[i];
}

// ndimage.zoom order 3 (grid_mode, mode mirror) on spline coefficients,
// clip to [mm[0], mm[1]] and truncation to uint16. The coefficients of the
// rows x cols image are stored transposed (coefT[c * rows + r]).
__global__ void zoom3_kernel(const double* coefT, int rows, int cols, double zoom, const unsigned* mm,
                             uint16_t* out, int out_h, int out_w) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= out_h || j >= out_w) return;
  const double ccr = (static_cast<double>(i) + 0.5) * zoom - 0.5;
  const double ccc = (static_cast<double>(j) + 0.5) * zoom - 0.5;
  double wr[4], wc[4];
  spline3_weights(ccr, wr);
  spline3_weights(ccc, wc);
  const int rs = static_cast<int>(floor(ccr)) - 1, cs = static_cast<int>(floor(ccc)) - 1;
  int ridx[4];
  const double* colp[4];
  for (int p = 0; p < 4; ++p) ridx[p] = mirror_index(rs + p, rows);
  for (int q = 0; q < 4; ++q) colp[q] = coefT + static_cast<size_t>(mirror_index(cs + q, cols)) * rows;
  double t = 0.0;
  for (int p = 0; p < 4; ++p)
    for (int q = 0; q < 4; ++q) t += (colp[q][ridx[p]] * wr[p]) * wc[q];
  t = fmin(fmax(t, static_cast<double>(mm[0])), static_cast<double>(mm[1]));
  out[static_cast<size_t>(i) * out_w + j] = static_cast<uint16_t>(t);
}

void reset_minmax(unsigned* mm, cudaStream_t s) {
  CD_CUDA_CHECK(cudaMemsetAsync(mm, 0xFF, sizeof(unsigned), s));
  CD_CUDA_CHECK(cudaMemsetAsync(mm + 1, 0, sizeof(unsigned), s));
}

const GaussKernel& gauss_for_factor(double factor) {
  // skimage: sigma = (factor - 1) / 2, radius int(4 sigma + 0.5).
  if (factor == 6.0) return kGaussSigma25;
  if (factor == 3.0) return kGaussSigma10;
  throw std::runtime_error("refocus: unsupported resampling factor " + std::to_string(factor));
}

// Sentinel2Band.to_resolution(60) of the raw DN of the reference band (B02):
// resize order 3 with anti-aliasing, then astype(uint16).
struct CubicWorkspace {
  DeviceBuffer<double> a, b;
  DeviceBuffer<unsigned> mm;
};

void resample_cubic(const Band& band, CubicWorkspace& ws, uint16_t* out, int out_h, int out_w, cudaStream_t s) {
  const int h = band.height, w = band.width;
  const double factor_r = static_cast<double>(h) / out_h, factor_c = static_cast<double>(w) / out_w;
  if (factor_r != factor_c) throw std::runtime_error("refocus: anisotropic resampling of " + band.name);
  const GaussKernel& k = gauss_for_factor(factor_r);
  const size_t n = static_cast<size_t>(h) * w;
  ws.a.resize(n);
  ws.b.resize(n);
  ws.mm.resize(2);
  double* a = ws.a.data();
  double* b = ws.b.data();
  unsigned* mm = ws.mm.data();
  reset_minmax(mm, s);
  minmax_kernel<<<432, 256, 0, s>>>(band.dn.data(), n, mm);
  CD_CUDA_CHECK_LAUNCH();
  const dim3 blk(32, 8);
  gauss_axis0_kernel<<<dim3(div_up(w, 32), div_up(h, 8)), blk, 0, s>>>(band.dn.data(), h, w, k, 0.0, a, h);
  CD_CUDA_CHECK_LAUNCH();
  gauss_axis1_kernel<<<dim3(div_up(w, 32), div_up(h, 8)), blk, 0, s>>>(a, h, w, k, b);
  CD_CUDA_CHECK_LAUNCH();
  const double z = kSplinePole;
  double gain = 1.0;
  gain *= (1.0 - z) * (1.0 - 1.0 / z);
  spline_cols_kernel<<<div_up(w, 32), 32, 0, s>>>(b, h, w, z, gain, std::pow(z, h - 1));
  CD_CUDA_CHECK_LAUNCH();
  transpose_kernel<<<dim3(div_up(w, 32), div_up(h, 32)), dim3(32, 8), 0, s>>>(b, h, w, a);
  CD_CUDA_CHECK_LAUNCH();
  spline_cols_kernel<<<div_up(h, 32), 32, 0, s>>>(a, w, h, z, gain, std::pow(z, w - 1));
  CD_CUDA_CHECK_LAUNCH();
  zoom3_kernel<<<dim3(div_up(out_w, 32), div_up(out_h, 8)), blk, 0, s>>>(a, h, w, factor_r, mm, out,
                                                                          out_h, out_w);
  CD_CUDA_CHECK_LAUNCH();
}

// Warp of one band at native resolution and, unless the band is already at
// 60 m, skimage resize(order=1, preserve_range=True) to 60 m then
// astype(uint16).
struct WarpWorkspace {
  DeviceBuffer<uint16_t> warped;
  DeviceBuffer<double> rows2;  // the two axis-0-filtered rows of each output row
  DeviceBuffer<unsigned> mm;
  DeviceBuffer<double> coords;  // height_coords_kernel output
};

void warp_band(const Band& b, const DeviceRaster<float>& height, double cos_az, double sin_az, bool resample,
               WarpWorkspace& ws, uint16_t* out, int out_h, int out_w, cudaStream_t s) {
  WarpParams p{};
  p.dn = b.dn.data();
  p.detector = b.detector.data();
  p.h = b.height;
  p.w = b.width;
  p.res = b.res_m;
  p.height = height.data.data();
  p.hh = height.height;
  p.hw = height.width;
  p.hres = height.res_m;
  p.same_grid = height.height == b.height && height.width == b.width;
  if (!p.same_grid) {
    height_coords_kernel<<<div_up(b.height + b.width, 256), 256, 0, s>>>(
        b.height, b.width, b.res_m, height.res_m, height.height, height.width, ws.coords.data());
    CD_CUDA_CHECK_LAUNCH();
    p.hrow = ws.coords.data();
    p.hcol = ws.coords.data() + b.height;
  }
  p.motion_in_space = kOrbitalVelocity * time_delay(b.name);
  p.cos_az = cos_az;
  p.sin_az = sin_az;
  p.out = resample ? ws.warped.data() : out;
  p.mm = resample ? ws.mm.data() : nullptr;
  if (resample) reset_minmax(ws.mm.data(), s);
  warp_kernel<<<dim3(div_up(b.width, 32), div_up(b.height, 8)), dim3(32, 8), 0, s>>>(p);
  CD_CUDA_CHECK_LAUNCH();
  if (!resample) return;
  const double factor_r = static_cast<double>(b.height) / out_h, factor_c = static_cast<double>(b.width) / out_w;
  if (factor_r != factor_c) throw std::runtime_error("refocus: anisotropic resampling of " + b.name);
  const GaussKernel& k = gauss_for_factor(factor_r);
  const dim3 blk(32, 8);
  gauss_axis0_kernel<<<dim3(div_up(b.width, 32), div_up(2 * out_h, 8)), blk, 0, s>>>(
      ws.warped.data(), b.height, b.width, k, factor_r, ws.rows2.data(), 2 * out_h);
  CD_CUDA_CHECK_LAUNCH();
  gauss_axis1_zoom1_kernel<<<dim3(div_up(out_w, 32), div_up(out_h, 8)), blk, 0, s>>>(
      ws.rows2.data(), b.width, k, factor_c, ws.mm.data(), out, out_h, out_w);
  CD_CUDA_CHECK_LAUNCH();
}

}  // namespace

DeviceRaster<uint16_t> refocus(const Scene& scene, const DeviceRaster<float>& height, cudaStream_t stream) {
  if (height.bands < 1 || height.res_m <= 0.0) throw std::runtime_error("refocus: bad height raster");
  const double cos_az = std::cos(scene.image_azimuth), sin_az = std::sin(scene.image_azimuth);

  // Output grid: int(shape * res / 60), as Python computes warp_target.
  const Band& b01 = scene.band("B01");
  const int out_h = static_cast<int>(b01.height * (b01.res_m / kOutputRes));
  const int out_w = static_cast<int>(b01.width * (b01.res_m / kOutputRes));
  DeviceRaster<uint16_t> out;
  out.allocate(static_cast<int>(kPropBands.size()), out_h, out_w, kOutputRes);

  size_t max_pixels = 0, max_width = 0, max_coords = 0;
  for (const char* name : kPropBands) {
    const Band& b = scene.band(name);
    const double scale = b.res_m / kOutputRes;
    if (time_delay(b.name) == 0.0) {
      // get_band(resolution=60): round(shape * scale)
      if (std::lround(b.height * scale) != out_h || std::lround(b.width * scale) != out_w)
        throw std::runtime_error("refocus: unexpected grid for " + b.name);
      continue;
    }
    const bool resample = b.res_m != static_cast<int>(kOutputRes);
    const int th = resample ? static_cast<int>(b.height * scale) : b.height;
    const int tw = resample ? static_cast<int>(b.width * scale) : b.width;
    if (th != out_h || tw != out_w) throw std::runtime_error("refocus: unexpected grid for " + b.name);
    max_pixels = std::max(max_pixels, static_cast<size_t>(b.height) * b.width);
    max_width = std::max(max_width, static_cast<size_t>(b.width));
    max_coords = std::max(max_coords, static_cast<size_t>(b.height) + b.width);
  }
  CubicWorkspace cws;
  WarpWorkspace ws;
  ws.warped.resize(max_pixels);
  ws.rows2.resize(2 * static_cast<size_t>(out_h) * max_width);
  ws.mm.resize(2);
  ws.coords.resize(max_coords);

  // The reference band (cubic resampling, latency-bound spline recursions)
  // runs on a second stream, concurrently with the warped bands.
  CudaStream side_owner(cudaStreamNonBlocking);
  CudaEvent fork_owner(cudaEventDisableTiming);
  CudaEvent join_owner(cudaEventDisableTiming);
  const cudaStream_t side = side_owner.get();
  try {
    CD_CUDA_CHECK(cudaEventRecord(fork_owner.get(), stream));
    CD_CUDA_CHECK(cudaStreamWaitEvent(side, fork_owner.get(), 0));
    for (size_t bi = 0; bi < kPropBands.size(); ++bi) {
      const Band& b = scene.band(kPropBands[bi]);
      if (time_delay(b.name) != 0.0) continue;
      uint16_t* dst = out.data.data() + bi * out.plane();
      if (b.height == out_h && b.width == out_w)
        CD_CUDA_CHECK(cudaMemcpyAsync(dst, b.dn.data(), out.plane() * sizeof(uint16_t), cudaMemcpyDeviceToDevice, side));
      else
        resample_cubic(b, cws, dst, out_h, out_w, side);
    }
    CD_CUDA_CHECK(cudaEventRecord(join_owner.get(), side));
    for (size_t bi = 0; bi < kPropBands.size(); ++bi) {
      const Band& b = scene.band(kPropBands[bi]);
      if (time_delay(b.name) == 0.0) continue;
      warp_band(b, height, cos_az, sin_az, b.res_m != static_cast<int>(kOutputRes), ws,
                out.data.data() + bi * out.plane(), out_h, out_w, stream);
    }
    CD_CUDA_CHECK(cudaStreamWaitEvent(stream, join_owner.get(), 0));
    // The workspace is freed on return; wait for the kernels that use it.
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (...) {
    std::exception_ptr failure = std::current_exception();
    try {
      CD_CUDA_CHECK(cudaStreamSynchronize(side));
    } catch (...) {
      failure = std::current_exception();
    }
    std::rethrow_exception(failure);
  }
  return out;
}

}  // namespace cd::props
