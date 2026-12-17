// SegFormer cloud mask with scipy-compatible resizing and deterministic window merging.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/gaussian_kernel.hpp"
#include "cd/reflectance.cuh"
#include "cd/stages.hpp"
#include "mask_internal.hpp"

namespace cd {
namespace mask {
namespace {

constexpr int kBands = 13;
constexpr int kMaxGaussRadius = 8;
constexpr int kLogitPlane = kLogitSize * kLogitSize;
constexpr int kWindowLogits = kClasses * kLogitPlane;

inline unsigned int div_up(size_t a, size_t b) { return static_cast<unsigned int>((a + b - 1) / b); }

struct DnSource {
  const uint16_t* dn;
  float offset;
  float quant;
  __device__ __forceinline__ float operator()(size_t i) const { return reflectance(dn[i], offset, quant); }
};

struct FloatSource {
  const float* p;
  __device__ __forceinline__ float operator()(size_t i) const { return p[i]; }
};

__global__ void k_init_minmax(unsigned int* mm, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    mm[2 * i] = 0xffffffffu;
    mm[2 * i + 1] = 0u;
  }
}

// Min and max DN of a band. Reflectance is monotonic in the DN, so the clip
// range of skimage (min/max of the reflectance image) follows from these.
__global__ void k_minmax_u16(const uint16_t* __restrict__ v, size_t n, unsigned int* mm) {
  unsigned int lo = 0xffffffffu, hi = 0u;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    unsigned int x = v[i];
    lo = min(lo, x);
    hi = max(hi, x);
  }
  for (int o = 16; o > 0; o >>= 1) {
    lo = min(lo, __shfl_down_sync(0xffffffffu, lo, o));
    hi = max(hi, __shfl_down_sync(0xffffffffu, hi, o));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicMin(mm, lo);
    atomicMax(mm + 1, hi);
  }
}

// scipy.ndimage 'mirror' extension (d c b | a b c d | c b a) for overhangs
// shorter than the line.
__device__ __forceinline__ int mirror_index(int i, int n) {
  if (i < 0) return -i;
  if (i >= n) return 2 * n - 2 - i;
  return i;
}

// w[0] is the centre tap; w[k] is at distance k.
struct Gauss {
  int radius = 0;
  double w[kMaxGaussRadius + 1] = {};
};

// scipy.ndimage.gaussian_filter1d along `axis` (0 = rows, 1 = columns),
// mode 'mirror'. NI_Correlate1D for a symmetric kernel:
//   out = x[0] * w[0];  for k = r..1: out += (x[-k] + x[k]) * w[k]
// in double without fused multiply-add, rounded to float32 at the end.
template <class Src>
__global__ void k_gauss_axis(Src src, int h, int w, int axis, Gauss g, float* __restrict__ out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y;
  if (x >= w) return;
  const size_t row = static_cast<size_t>(y) * w;
  double acc = __dmul_rn(static_cast<double>(src(row + x)), g.w[0]);
  for (int k = g.radius; k >= 1; --k) {
    double a, b;
    if (axis == 0) {
      a = src(static_cast<size_t>(mirror_index(y - k, h)) * w + x);
      b = src(static_cast<size_t>(mirror_index(y + k, h)) * w + x);
    } else {
      a = src(row + mirror_index(x - k, w));
      b = src(row + mirror_index(x + k, w));
    }
    acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(a, b), g.w[k]));
  }
  out[row + x] = __double2float_rn(acc);
}

// One output coordinate of scipy.ndimage.zoom (order 1, grid_mode=True,
// mode 'mirror'): the two input taps and their weights.
struct Tap {
  int i0, i1;
  double w0, w1;
};

__device__ __forceinline__ int zoom_edge_index(long long idx, long long len) {
  // NI_ZoomShift edge offsets for NI_EXTEND_MIRROR.
  if (len <= 1) return 0;
  long long s2 = 2 * len - 2;
  if (idx < 0) {
    idx = s2 * (-idx / s2) + idx;
    idx = idx <= 1 - len ? idx + s2 : -idx;
  } else if (idx >= len) {
    idx -= s2 * (idx / s2);
    if (idx >= len) idx = s2 - idx;
  }
  return static_cast<int>(idx);
}

__global__ void k_zoom_taps(int nin, int nout, Tap* __restrict__ taps) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= nout) return;
  const double zoom = static_cast<double>(nin) / static_cast<double>(nout);
  // cc = ((o + 0.5) * zoom) - 0.5, each operation rounded (no FMA).
  double cc = __dadd_rn(__dmul_rn(__dadd_rn(static_cast<double>(o), 0.5), zoom), -0.5);
  // map_coordinate(cc, nin, NI_EXTEND_MIRROR)
  const double len = static_cast<double>(nin);
  if (cc < 0) {
    if (nin <= 1) {
      cc = 0;
    } else {
      long long sz2 = 2LL * nin - 2;
      cc = static_cast<double>(sz2 * static_cast<long long>(-cc / sz2)) + cc;
      cc = cc <= 1 - len ? cc + sz2 : -cc;
    }
  } else if (cc > len - 1) {
    if (nin <= 1) {
      cc = 0;
    } else {
      long long sz2 = 2LL * nin - 2;
      cc -= static_cast<double>(sz2 * static_cast<long long>(cc / sz2));
      if (cc >= len) cc = sz2 - cc;
    }
  }
  const double fl = floor(cc);
  const long long start = static_cast<long long>(fl);
  // get_spline_interpolation_weights, order 1.
  const double t = cc - fl;
  Tap tap;
  tap.w0 = 1.0 - t;
  tap.w1 = 1.0 - tap.w0;
  tap.i0 = zoom_edge_index(start, nin);
  tap.i1 = zoom_edge_index(start + 1, nin);
  taps[o] = tap;
}

// scipy.ndimage.zoom, order 1: sum over the 2 x 2 taps (row-major) of
// value * wy * wx in double, rounded to float32; then np.clip to the range
// of the input image (skimage _clip_warp_output).
template <class Src>
__global__ void k_zoom(Src src, int win, const Tap* __restrict__ ty, const Tap* __restrict__ tx, int wout,
                       const unsigned int* __restrict__ mm, float offset, float quant, float* __restrict__ out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y;
  if (x >= wout) return;
  const Tap a = ty[y], b = tx[x];
  const size_t r0 = static_cast<size_t>(a.i0) * win, r1 = static_cast<size_t>(a.i1) * win;
  double t = 0.0;
  t = __dadd_rn(t, __dmul_rn(__dmul_rn(static_cast<double>(src(r0 + b.i0)), a.w0), b.w0));
  t = __dadd_rn(t, __dmul_rn(__dmul_rn(static_cast<double>(src(r0 + b.i1)), a.w0), b.w1));
  t = __dadd_rn(t, __dmul_rn(__dmul_rn(static_cast<double>(src(r1 + b.i0)), a.w1), b.w0));
  t = __dadd_rn(t, __dmul_rn(__dmul_rn(static_cast<double>(src(r1 + b.i1)), a.w1), b.w1));
  float v = __double2float_rn(t);
  const float lo = reflectance(static_cast<uint16_t>(mm[0]), offset, quant);
  const float hi = reflectance(static_cast<uint16_t>(mm[1]), offset, quant);
  v = fminf(fmaxf(v, lo), hi);
  out[static_cast<size_t>(y) * wout + x] = v;
}

// Same shape as the target: get_band_at_shape only casts to float32.
__global__ void k_copy_reflectance(DnSource src, size_t n, float* __restrict__ out) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    out[i] = src(i);
}

// scipy.ndimage._filters._gaussian_kernel1d(sigma, 0, radius) with
// radius = int(truncate * sigma + 0.5), truncate = 4.
Gauss make_gauss(double sigma) {
  Gauss g;
  g.radius = static_cast<int>(4.0 * sigma + 0.5);
  if (g.radius > kMaxGaussRadius) throw std::runtime_error("cloud mask: anti-aliasing kernel too wide");
  const std::vector<double> half = gaussian_half_kernel(sigma, g.radius);
  // Mask parity is verified only for kernels under 8 taps, which numpy sums sequentially.
  if (2 * g.radius + 1 >= 8) throw std::runtime_error("cloud mask: anti-aliasing kernel sum order not reproduced");
  std::copy(half.begin(), half.end(), g.w);
  return g;
}

void resize_band(const Band& band, float quant, int H, int W, const unsigned int* mm, DeviceBuffer<float>& tmp_a,
                 DeviceBuffer<float>& tmp_b, DeviceBuffer<Tap>& taps, float* out, cudaStream_t stream) {
  const int h = band.height, w = band.width;
  const size_t n = static_cast<size_t>(h) * w;
  const DnSource dn{band.dn.data(), band.add_offset, quant};
  if (h == H && w == W) {
    k_copy_reflectance<<<std::min(div_up(n, 256), 65535u), 256, 0, stream>>>(dn, n, out);
    CD_CUDA_CHECK_LAUNCH();
    return;
  }
  const double fy = static_cast<double>(h) / H, fx = static_cast<double>(w) / W;
  const bool anti_alias = H < h || W < w;
  const double sy = std::max(0.0, (fy - 1.0) / 2.0), sx = std::max(0.0, (fx - 1.0) / 2.0);
  const dim3 blk(256);
  const dim3 grid_in(div_up(w, 256), h);

  Tap* ty = taps.data();
  Tap* tx = taps.data() + H;
  k_zoom_taps<<<div_up(H, 256), 256, 0, stream>>>(h, H, ty);
  CD_CUDA_CHECK_LAUNCH();
  k_zoom_taps<<<div_up(W, 256), 256, 0, stream>>>(w, W, tx);
  CD_CUDA_CHECK_LAUNCH();
  const dim3 grid_out(div_up(W, 256), H);

  if (anti_alias && (sy > 1e-15 || sx > 1e-15)) {
    const float* cur = nullptr;
    if (sy > 1e-15) {
      k_gauss_axis<<<grid_in, blk, 0, stream>>>(dn, h, w, 0, make_gauss(sy), tmp_a.data());
      CD_CUDA_CHECK_LAUNCH();
      cur = tmp_a.data();
    }
    if (sx > 1e-15) {
      if (cur) {
        k_gauss_axis<<<grid_in, blk, 0, stream>>>(FloatSource{cur}, h, w, 1, make_gauss(sx), tmp_b.data());
        cur = tmp_b.data();
      } else {
        k_gauss_axis<<<grid_in, blk, 0, stream>>>(dn, h, w, 1, make_gauss(sx), tmp_b.data());
        cur = tmp_b.data();
      }
      CD_CUDA_CHECK_LAUNCH();
    }
    k_zoom<<<grid_out, blk, 0, stream>>>(FloatSource{cur}, w, ty, tx, W, mm, band.add_offset, quant, out);
  } else {
    k_zoom<<<grid_out, blk, 0, stream>>>(dn, w, ty, tx, W, mm, band.add_offset, quant, out);
  }
  CD_CUDA_CHECK_LAUNCH();
}


// _WindowDataset.__getitem__ for windows [first, first + count): slice of the
// stack, padded at the bottom/right with torch 'reflect' if the slice is
// larger than every pad, else 'replicate'.
__global__ void k_extract_windows(const float* __restrict__ stack, int H, int W, int n_wj, int first,
                                  float* __restrict__ batch) {
  const int xx = blockIdx.x * blockDim.x + threadIdx.x;
  const int yy = blockIdx.y;
  const int kc = blockIdx.z;
  const int k = kc / kBands, c = kc % kBands;
  const int wid = first + k;
  const int y0 = (wid / n_wj) * kStride, x0 = (wid % n_wj) * kStride;
  const int h = min(H, y0 + kPatch) - y0, w = min(W, x0 + kPatch) - x0;
  const bool reflect = h > kPatch - h && w > kPatch - w;
  const int sy = yy < h ? yy : (reflect ? 2 * (h - 1) - yy : h - 1);
  const int sx = xx < w ? xx : (reflect ? 2 * (w - 1) - xx : w - 1);
  batch[(static_cast<size_t>(kc) * kPatch + yy) * kPatch + xx] =
      stack[(static_cast<size_t>(c) * H + y0 + sy) * W + x0 + sx];
}


// upsample_bilinear2d (align_corners=False) source index for a 128 -> 512
// resize, as PyTorch computes it in float.
struct Lerp {
  int i0, i1;
  float l0, l1;
};

__device__ __forceinline__ Lerp bilinear_source(int dst) {
  const float scale = static_cast<float>(kLogitSize) / static_cast<float>(kPatch);
  float src = scale * (static_cast<float>(dst) + 0.5f) - 0.5f;
  if (src < 0.f) src = 0.f;
  Lerp l;
  l.i0 = static_cast<int>(src);
  l.i1 = l.i0 + ((l.i0 < kLogitSize - 1) ? 1 : 0);
  l.l1 = src - static_cast<float>(l.i0);
  l.l0 = 1.f - l.l1;
  return l;
}

// One thread per output pixel. Windows covering the pixel are visited in
// the order Python accumulates them (i major, j minor); for each: bilinear
// upsampling of the logits, softmax, sum. Then divide by the window count,
// argmax (first maximum), and the binary threshold on classes 1 + 2.
__global__ void k_merge(const float* __restrict__ logits, int H, int W, int n_wi, int n_wj,
                        uint8_t* __restrict__ categorical, uint8_t* __restrict__ binary, float* __restrict__ probs) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y;
  if (x >= W) return;
  const int i_lo = y >= kPatch ? (y - kPatch) / kStride + 1 : 0;
  const int i_hi = min(y / kStride, n_wi - 1);
  const int j_lo = x >= kPatch ? (x - kPatch) / kStride + 1 : 0;
  const int j_hi = min(x / kStride, n_wj - 1);

  float acc[kClasses] = {0.f, 0.f, 0.f, 0.f};
  for (int i = i_lo; i <= i_hi; ++i) {
    const Lerp ly = bilinear_source(y - i * kStride);
    for (int j = j_lo; j <= j_hi; ++j) {
      const Lerp lx = bilinear_source(x - j * kStride);
      const float* L = logits + static_cast<size_t>(i * n_wj + j) * kWindowLogits;
      float v[kClasses];
#pragma unroll
      for (int c = 0; c < kClasses; ++c) {
        const float* p = L + c * kLogitPlane;
        const float* r0 = p + ly.i0 * kLogitSize;
        const float* r1 = p + ly.i1 * kLogitSize;
        v[c] = ly.l0 * (lx.l0 * r0[lx.i0] + lx.l1 * r0[lx.i1]) + ly.l1 * (lx.l0 * r1[lx.i0] + lx.l1 * r1[lx.i1]);
      }
      // F.softmax(dim=1): max, sum of exp(x - max) in class order, exp / sum.
      float m = v[0];
#pragma unroll
      for (int c = 1; c < kClasses; ++c) m = fmaxf(m, v[c]);
      float e[kClasses];
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < kClasses; ++c) {
        e[c] = expf(v[c] - m);
        s += e[c];
      }
#pragma unroll
      for (int c = 0; c < kClasses; ++c) acc[c] += __fdiv_rn(e[c], s);
    }
  }
  const float count = static_cast<float>((i_hi - i_lo + 1) * (j_hi - j_lo + 1));
  float p[kClasses];
#pragma unroll
  for (int c = 0; c < kClasses; ++c) p[c] = __fdiv_rn(acc[c], count);

  int best = 0;
#pragma unroll
  for (int c = 1; c < kClasses; ++c)
    if (p[c] > p[best]) best = c;
  const size_t o = static_cast<size_t>(y) * W + x;
  categorical[o] = static_cast<uint8_t>(best);
  binary[o] = __fadd_rn(p[1], p[2]) > kCloudThreshold ? 1 : 0;
  if (probs) {
    const size_t plane = static_cast<size_t>(H) * W;
#pragma unroll
    for (int c = 0; c < kClasses; ++c) probs[c * plane + o] = p[c];
  }
}

// scipy.ndimage 'reflect' extension (c b a | a b c | c b a) for overhangs
// shorter than the line.
__device__ __forceinline__ int reflect_index(int i, int n) {
  if (i < 0) return -i - 1;
  if (i >= n) return 2 * n - 1 - i;
  return i;
}

// First pass of uniform_filter (axis 0): counts of cloud (classes 1, 2) and
// clear (class 0) pixels over the 101 rows around each pixel. scipy keeps an
// unnormalised running sum and divides each output by 101; the counts are
// exact, so the float32 output is float32(count / 101.0). Stored as counts:
// low byte cloud, high byte clear. One thread per column and row chunk.
__global__ void k_box_rows(const uint8_t* __restrict__ cat, int H, int W, int chunk, uint16_t* __restrict__ counts) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y0 = blockIdx.y * chunk;
  if (x >= W || y0 >= H) return;
  const int y1 = min(H, y0 + chunk);
  auto cloud = [](uint8_t v) { return (v == 1 || v == 2) ? 1 : 0; };
  int n_cloud = 0, n_clear = 0;
  for (int k = y0 - kShadowRadius; k <= y0 + kShadowRadius; ++k) {
    const uint8_t v = cat[static_cast<size_t>(reflect_index(k, H)) * W + x];
    n_cloud += cloud(v);
    n_clear += v == 0;
  }
  for (int y = y0; y < y1; ++y) {
    counts[static_cast<size_t>(y) * W + x] = static_cast<uint16_t>(n_cloud | (n_clear << 8));
    if (y + 1 < y1) {
      const uint8_t vin = cat[static_cast<size_t>(reflect_index(y + 1 + kShadowRadius, H)) * W + x];
      const uint8_t vout = cat[static_cast<size_t>(reflect_index(y - kShadowRadius, H)) * W + x];
      n_cloud += cloud(vin) - cloud(vout);
      n_clear += (vin == 0) - (vout == 0);
    }
  }
}

// Second pass (axis 1) and the reclassification. Each first-pass value is
// float32(k / 101), a multiple of 2^-30, so the running double sum over 101
// of them is exact and the output float32(sum / 101.0) equals scipy's.
// Shadow pixels whose cloud fraction exceeds the clear fraction become cloud
// in the binary mask. One thread per row and column chunk.
__global__ void k_box_cols_reclassify(const uint16_t* __restrict__ counts, const uint8_t* __restrict__ cat, int H,
                                      int W, int chunk, uint8_t* __restrict__ binary) {
  constexpr int kWin = 2 * kShadowRadius + 1;
  __shared__ double lut[kWin + 1];
  for (int k = threadIdx.x; k <= kWin; k += blockDim.x)
    lut[k] = static_cast<double>(__double2float_rn(static_cast<double>(k) / static_cast<double>(kWin)));
  __syncthreads();
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  const int x0 = blockIdx.y * chunk;
  if (y >= H || x0 >= W) return;
  const int x1 = min(W, x0 + chunk);
  const uint16_t* row = counts + static_cast<size_t>(y) * W;
  double s_cloud = 0.0, s_clear = 0.0;
  for (int k = x0 - kShadowRadius; k <= x0 + kShadowRadius; ++k) {
    const uint16_t v = row[reflect_index(k, W)];
    s_cloud += lut[v & 0xff];
    s_clear += lut[v >> 8];
  }
  for (int x = x0; x < x1; ++x) {
    const size_t o = static_cast<size_t>(y) * W + x;
    if (cat[o] == 3) {
      const float f_cloud = __double2float_rn(s_cloud / static_cast<double>(kWin));
      const float f_clear = __double2float_rn(s_clear / static_cast<double>(kWin));
      if (f_cloud > f_clear) binary[o] = 1;
    }
    if (x + 1 < x1) {
      const uint16_t vin = row[reflect_index(x + 1 + kShadowRadius, W)];
      const uint16_t vout = row[reflect_index(x - kShadowRadius, W)];
      s_cloud += lut[vin & 0xff] - lut[vout & 0xff];
      s_clear += lut[vin >> 8] - lut[vout >> 8];
    }
  }
}

}  // namespace

DeviceRaster<uint8_t> run_cloud_mask_ex(const Scene& scene, TrtEngine& engine, cudaStream_t stream, Debug* dbg) {
  // Working grid from B02: int(shape * native_res / working_res).
  const Band& ref = scene.band("B02");
  const double scale = static_cast<double>(ref.res_m) / kWorkingRes;
  const int H = static_cast<int>(ref.height * scale);
  const int W = static_cast<int>(ref.width * scale);
  if (H <= 0 || W <= 0) throw std::runtime_error("cloud mask: empty scene");
  for (const char* name : kBandNames) {
    const Band& band = scene.band(name);
    if (band.dn.size() != static_cast<size_t>(band.height) * band.width)
      throw std::runtime_error(std::string("cloud mask: ") + name + " does not hold height x width values");
  }
  const int n_wi = (H + kStride - 1) / kStride;
  const int n_wj = (W + kStride - 1) / kStride;
  const int n_win = n_wi * n_wj;
  if (dbg)
    for (int id : dbg->window_ids)
      if (id < 0 || id >= n_win) throw std::runtime_error("cloud mask: debug window ID outside the window grid");
  const size_t plane = static_cast<size_t>(H) * W;

  DeviceBuffer<float> stack(kBands * plane);
  {
    DeviceBuffer<unsigned int> minmax(2 * kBands);
    k_init_minmax<<<1, 32, 0, stream>>>(minmax.data(), kBands);
    CD_CUDA_CHECK_LAUNCH();
    for (int b = 0; b < kBands; ++b) {
      const Band& band = scene.band(kBandNames[b]);
      const size_t n = static_cast<size_t>(band.height) * band.width;
      k_minmax_u16<<<std::min(div_up(n, 256), 2048u), 256, 0, stream>>>(band.dn.data(), n, minmax.data() + 2 * b);
      CD_CUDA_CHECK_LAUNCH();
    }
    size_t max_pixels = 0;
    for (const char* name : kBandNames) {
      const Band& band = scene.band(name);
      max_pixels = std::max(max_pixels, static_cast<size_t>(band.height) * band.width);
    }
    DeviceBuffer<float> tmp_a(max_pixels), tmp_b(max_pixels);
    DeviceBuffer<Tap> taps(static_cast<size_t>(H) + W);
    for (int b = 0; b < kBands; ++b)
      resize_band(scene.band(kBandNames[b]), scene.quantification, H, W, minmax.data() + 2 * b, tmp_a, tmp_b, taps,
                  stack.data() + b * plane, stream);
  }
  const int bmax = static_cast<int>(engine.max_dim("x", 0));
  if (bmax < 1) throw std::runtime_error("cloud mask: engine max batch < 1");
  const size_t win_elems = static_cast<size_t>(kBands) * kPatch * kPatch;
  DeviceBuffer<float> xbuf(bmax * win_elems);
  DeviceBuffer<float> logits(static_cast<size_t>(n_win) * kWindowLogits);
  if (dbg && !dbg->window_ids.empty()) dbg->windows.resize(dbg->window_ids.size() * win_elems);
  engine.set_tensor("x", xbuf.data());
  int bound = -1;
  for (int first = 0; first < n_win; first += bmax) {
    const int nb = std::min(bmax, n_win - first);
    if (nb != bound) {
      engine.set_input_shape("x", {nb, kBands, kPatch, kPatch});
      const std::vector<int64_t> os = engine.shape("out0");
      if (os != std::vector<int64_t>{nb, kClasses, kLogitSize, kLogitSize})
        throw std::runtime_error("cloud mask: engine output out0 is not [B,4,128,128]");
      bound = nb;
    }
    k_extract_windows<<<dim3(kPatch / 128, kPatch, nb * kBands), 128, 0, stream>>>(stack.data(), H, W, n_wj, first,
                                                                                  xbuf.data());
    CD_CUDA_CHECK_LAUNCH();
    if (dbg) {
      for (size_t i = 0; i < dbg->window_ids.size(); ++i) {
        const int id = dbg->window_ids[i];
        if (id >= first && id < first + nb)
          CD_CUDA_CHECK(cudaMemcpyAsync(dbg->windows.data() + i * win_elems, xbuf.data() + (id - first) * win_elems,
                                        win_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
    }
    engine.set_tensor("out0", logits.data() + static_cast<size_t>(first) * kWindowLogits);
    engine.enqueue(stream);
  }
  DeviceRaster<uint8_t> out;
  out.allocate(1, H, W, kWorkingRes);
  DeviceBuffer<uint8_t> categorical(plane);
  DeviceBuffer<float> probs;
  if (dbg && dbg->keep_probs) probs.resize(kClasses * plane);
  k_merge<<<dim3(div_up(W, 128), H), 128, 0, stream>>>(logits.data(), H, W, n_wi, n_wj, categorical.data(),
                                                       out.data.data(), probs.empty() ? nullptr : probs.data());
  CD_CUDA_CHECK_LAUNCH();
  {
    constexpr int kChunk = 256;
    if (H <= kShadowRadius || W <= kShadowRadius)
      throw std::runtime_error("cloud mask: scene smaller than the shadow window");
    DeviceBuffer<uint16_t> counts(plane);
    k_box_rows<<<dim3(div_up(W, 128), div_up(H, kChunk)), 128, 0, stream>>>(categorical.data(), H, W, kChunk,
                                                                           counts.data());
    CD_CUDA_CHECK_LAUNCH();
    k_box_cols_reclassify<<<dim3(div_up(H, 64), div_up(W, kChunk)), 64, 0, stream>>>(
        counts.data(), categorical.data(), H, W, kChunk, out.data.data());
    CD_CUDA_CHECK_LAUNCH();
  }
  if (dbg) {
    dbg->height = H;
    dbg->width = W;
    dbg->n_windows = n_win;
    dbg->batch = bmax;
    if (dbg->keep_stack) dbg->stack = std::move(stack);
    if (dbg->keep_logits) dbg->logits = std::move(logits);
    if (dbg->keep_probs) dbg->probs = std::move(probs);
    dbg->categorical = std::move(categorical);
  }
  return out;
}

}  // namespace mask

DeviceRaster<uint8_t> run_cloud_mask(const Scene& scene, TrtEngine& engine, cudaStream_t stream) {
  return mask::run_cloud_mask_ex(scene, engine, stream, nullptr);
}

}  // namespace cd
