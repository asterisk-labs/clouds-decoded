#include "height_kernels.hpp"

#include <math_constants.h>

#include <cmath>

#include "cd/common.hpp"
#include "cd/reflectance.cuh"

namespace cd::height {

namespace {


// map_coordinate() of scipy/ndimage/src/ni_interpolation.c, mode NI_EXTEND_MIRROR.
__device__ double mirror_coordinate(double in, int len) {
  if (in < 0.0) {
    if (len <= 1) return 0.0;
    const double sz2 = 2.0 * len - 2.0;
    in = __dadd_rn(__dmul_rn(sz2, static_cast<double>(static_cast<long long>(-in / sz2))), in);
    in = in <= 1.0 - len ? __dadd_rn(in, sz2) : -in;
  } else if (in > len - 1.0) {
    if (len <= 1) return 0.0;
    const double sz2 = 2.0 * len - 2.0;
    in = __dadd_rn(in, -__dmul_rn(sz2, static_cast<double>(static_cast<long long>(in / sz2))));
    if (in >= len) in = __dadd_rn(sz2, -in);
  }
  return in;
}

// Index extension of the spline footprint (edge_offsets in NI_ZoomShift) and of
// correlate1d, mirror mode: d c b | a b c d | c b a.
__host__ __device__ inline int mirror_index(int idx, int len) {
  if (len <= 1) return 0;
  const int s2 = 2 * len - 2;
  if (idx < 0) {
    idx = s2 * (-idx / s2) + idx;
    idx = idx <= 1 - len ? idx + s2 : -idx;
  } else if (idx >= len) {
    idx -= s2 * (idx / s2);
    if (idx >= len) idx = s2 - idx;
  }
  return idx;
}

// Input coordinate of output index o (zoom_shift with grid_mode=True).
__device__ double zoom_coordinate(int o, int n_in, int n_out) {
  const double zoom = __ddiv_rn(static_cast<double>(n_in), static_cast<double>(n_out));
  return __dadd_rn(__dmul_rn(__dadd_rn(static_cast<double>(o), 0.5), zoom), -0.5);
}

// t + (v * wy) * wx, rounded at every step like scipy's interpolation loop.
__device__ __forceinline__ double lin_term(double t, float v, double wy, double wx) {
  return __dadd_rn(t, __dmul_rn(__dmul_rn(static_cast<double>(v), wy), wx));
}

// torch F.pad modes; "reflect" is only used when every pad is smaller than the slice.
__device__ __forceinline__ int reflect_index(int p, int n) {
  if (p < 0) p = -p;
  if (p >= n) p = 2 * (n - 1) - p;
  return p;
}
__device__ __forceinline__ int clamp_index(int p, int n) { return p < 0 ? 0 : (p >= n ? n - 1 : p); }

// Positive classes of the full-workflow mask: to_binary([1, 2, 3]) then to_binary() ([1, 2]).
__device__ __forceinline__ bool is_cloud(uint8_t v) { return v >= 1 && v <= 3; }


__global__ void linear_taps_kernel(LinTap* out, int n_in, int n_out) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= n_out) return;
  const double cc = mirror_coordinate(zoom_coordinate(o, n_in, n_out), n_in);
  const double start = floor(cc);
  // get_spline_interpolation_weights, order 1: w0 = 1 - x, w1 = 1 - w0.
  const double x = __dadd_rn(cc, -start);
  const double w0 = __dadd_rn(1.0, -x);
  const double w1 = __dadd_rn(1.0, -w0);
  const int s = static_cast<int>(start);
  out[o] = LinTap{mirror_index(s, n_in), mirror_index(s + 1, n_in), w0, w1};
}

__global__ void nearest_taps_kernel(int* out, int n_in, int n_out) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= n_out) return;
  const double cc = mirror_coordinate(zoom_coordinate(o, n_in, n_out), n_in);
  out[o] = mirror_index(static_cast<int>(floor(__dadd_rn(cc, 0.5))), n_in);
}

// Block of 32 x 8 threads scanning a 32 x 32 tile of the working grid.
__global__ void mark_cells_kernel(const uint8_t* mask, int mask_w, const int* mrow, const int* mcol, int H, int W,
                                  int cell, uint8_t* cells, int cells_w) {
  const int c = blockIdx.x * 32 + threadIdx.x;
  const int r0 = blockIdx.y * 32;
  int any = 0;
  if (c < W) {
    const int mc = mcol[c];
    for (int k = threadIdx.y; k < 32; k += 8) {
      const int r = r0 + k;
      if (r < H && is_cloud(mask[static_cast<size_t>(mrow[r]) * mask_w + mc])) any = 1;
    }
  }
  any = __syncthreads_or(any);
  if (any && threadIdx.x == 0 && threadIdx.y == 0)
    cells[static_cast<size_t>(r0 / cell) * cells_w + (blockIdx.x * 32) / cell] = 1;
}

__global__ void extract_kernel(BandSet bs, WindowSet ws, int H, int W, int win, float* x) {
  const int xc = blockIdx.x * blockDim.x + threadIdx.x;
  const int yr = blockIdx.y * blockDim.y + threadIdx.y;
  const int k = blockIdx.z;
  if (xc >= win || yr >= win) return;
  int r = ws.h_in[k] + yr;
  int c = ws.w_in[k] + xc;
  if (ws.replicate[k]) {
    r = clamp_index(r, H);
    c = clamp_index(c, W);
  } else {
    r = reflect_index(r, H);
    c = reflect_index(c, W);
  }
  const size_t plane = static_cast<size_t>(win) * win;
  float* out = x + static_cast<size_t>(k) * bs.n * plane + static_cast<size_t>(yr) * win + xc;
  for (int b = 0; b < bs.n; ++b) {
    const BandSrc& s = bs.band[b];
    float v;
    if (s.rows == nullptr) {
      v = reflectance(s.dn[static_cast<size_t>(r) * s.width + c], s.offset, s.quant);
    } else {
      const LinTap ty = s.rows[r];
      const LinTap tx = s.cols[c];
      const uint16_t* row0 = s.dn + static_cast<size_t>(ty.i0) * s.width;
      const uint16_t* row1 = s.dn + static_cast<size_t>(ty.i1) * s.width;
      double t = 0.0;
      t = lin_term(t, reflectance(row0[tx.i0], s.offset, s.quant), ty.w0, tx.w0);
      t = lin_term(t, reflectance(row0[tx.i1], s.offset, s.quant), ty.w0, tx.w1);
      t = lin_term(t, reflectance(row1[tx.i0], s.offset, s.quant), ty.w1, tx.w0);
      t = lin_term(t, reflectance(row1[tx.i1], s.offset, s.quant), ty.w1, tx.w1);
      v = __double2float_rn(t);
    }
    out[static_cast<size_t>(b) * plane] = v;
  }
}

__global__ void accumulate_kernel(const float* reg, const float* seg, int win, int ctx, int ws, int oy, int ox,
                                  int H, int W, float* acc) {
  const int xx = blockIdx.x * blockDim.x + threadIdx.x;
  const int yy = blockIdx.y * blockDim.y + threadIdx.y;
  if (xx >= ws || yy >= ws) return;
  const int r = oy + yy, c = ox + xx;
  if (r >= H || c >= W) return;  // outside the image: cropped by output[:, :H, :W]
  const size_t src = static_cast<size_t>(ctx + yy) * win + ctx + xx;
  // torch.sigmoid in float32, then preds[sigmoid < 0.5] = 0.
  const float p = 1.0f / (1.0f + expf(-seg[src]));
  const float v = p < 0.5f ? 0.0f : reg[src];
  float& a = acc[static_cast<size_t>(r) * W + c];
  a = __fadd_rn(a, v);
}

__global__ void finalize_kernel(float* acc, int H, int W, const uint8_t* valid, int h_steps, int w_steps,
                                int stride, int ws, const uint8_t* mask, int mask_w, const int* mrow,
                                const int* mcol) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (c >= W || r >= H) return;
  // Windows i with i * stride <= r < i * stride + ws.
  const int i_hi = min(r / stride, h_steps - 1);
  const int i_lo = r >= ws ? (r - ws) / stride + 1 : 0;
  const int j_hi = min(c / stride, w_steps - 1);
  const int j_lo = c >= ws ? (c - ws) / stride + 1 : 0;
  int count = 0;
  for (int i = i_lo; i <= i_hi; ++i)
    for (int j = j_lo; j <= j_hi; ++j) count += valid[i * w_steps + j];
  const size_t p = static_cast<size_t>(r) * W + c;
  float v = __fdiv_rn(acc[p], fmaxf(static_cast<float>(count), 1.0f));
  if (v <= 0.0f) v = CUDART_NAN_F;
  if (!is_cloud(mask[static_cast<size_t>(mrow[r]) * mask_w + mcol[c]])) v = CUDART_NAN_F;
  acc[p] = v;
}

__device__ __forceinline__ double nan_flag(float h) { return isnan(h) ? 1.0 : 0.0; }

// correlate1d with a symmetric kernel: t = x[0] * w[0]; t += (x[-k] + x[k]) * w[k], k = radius .. 1.
__global__ void nan_rows_kernel(const float* h10, int H, int W, const int* centre_rows, int n_rows, Gauss g,
                                float* tmp) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y;
  if (c >= W || s >= n_rows) return;
  const int r = centre_rows[s];
  auto m = [&](int rr) { return nan_flag(h10[static_cast<size_t>(mirror_index(rr, H)) * W + c]); };
  double t = __dmul_rn(m(r), g.w[0]);
  for (int k = g.radius; k >= 1; --k) t = __dadd_rn(t, __dmul_rn(__dadd_rn(m(r - k), m(r + k)), g.w[k]));
  tmp[static_cast<size_t>(s) * W + c] = __double2float_rn(t);
}

__global__ void downsample_kernel(const float* h10, int W, const float* tmp, const int* centre_cols,
                                  const LinTap* rows, const LinTap* cols, int newH, int newW, Gauss g,
                                  float* out) {
  const int t_col = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y * blockDim.y + threadIdx.y;
  if (t_col >= newW || s >= newH) return;
  const float* trow = tmp + static_cast<size_t>(s) * W;
  const int cc = centre_cols[t_col];
  double t = __dmul_rn(static_cast<double>(trow[cc]), g.w[0]);
  for (int k = g.radius; k >= 1; --k) {
    const double pair = __dadd_rn(static_cast<double>(trow[mirror_index(cc - k, W)]),
                                  static_cast<double>(trow[mirror_index(cc + k, W)]));
    t = __dadd_rn(t, __dmul_rn(pair, g.w[k]));
  }
  float v;
  if (__double2float_rn(t) > 0.5f) {
    v = CUDART_NAN_F;
  } else {
    const LinTap ty = rows[s];
    const LinTap tx = cols[t_col];
    auto f = [&](int r, int c) {
      const float h = h10[static_cast<size_t>(r) * W + c];
      return isnan(h) ? 0.0f : h;
    };
    double a = 0.0;
    a = lin_term(a, f(ty.i0, tx.i0), ty.w0, tx.w0);
    a = lin_term(a, f(ty.i0, tx.i1), ty.w0, tx.w1);
    a = lin_term(a, f(ty.i1, tx.i0), ty.w1, tx.w0);
    a = lin_term(a, f(ty.i1, tx.i1), ty.w1, tx.w1);
    v = __double2float_rn(a);
  }
  out[static_cast<size_t>(s) * newW + t_col] = v;
}

inline unsigned blocks(long long n, int per) { return static_cast<unsigned>((n + per - 1) / per); }

}  // namespace

void build_linear_taps(LinTap* out, int n_in, int n_out, cudaStream_t stream) {
  linear_taps_kernel<<<blocks(n_out, 256), 256, 0, stream>>>(out, n_in, n_out);
  CD_CUDA_CHECK_LAUNCH();
}

void build_nearest_taps(int* out, int n_in, int n_out, cudaStream_t stream) {
  nearest_taps_kernel<<<blocks(n_out, 256), 256, 0, stream>>>(out, n_in, n_out);
  CD_CUDA_CHECK_LAUNCH();
}

void mark_cloud_cells(const uint8_t* mask, int mask_w, const int* mrow, const int* mcol, int H, int W, int cell,
                      uint8_t* cells, int cells_w, cudaStream_t stream) {
  dim3 grid(blocks(W, 32), blocks(H, 32));
  mark_cells_kernel<<<grid, dim3(32, 8), 0, stream>>>(mask, mask_w, mrow, mcol, H, W, cell, cells, cells_w);
  CD_CUDA_CHECK_LAUNCH();
}

void extract_windows(const BandSet& bands, const WindowSet& ws, int H, int W, int win, float* x,
                     cudaStream_t stream) {
  dim3 grid(blocks(win, 64), blocks(win, 4), ws.n);
  extract_kernel<<<grid, dim3(64, 4), 0, stream>>>(bands, ws, H, W, win, x);
  CD_CUDA_CHECK_LAUNCH();
}

void accumulate_window(const float* reg, const float* seg, int win, int ctx, int ws, int oy, int ox, int H, int W,
                       float* acc, cudaStream_t stream) {
  dim3 grid(blocks(ws, 64), blocks(ws, 4));
  accumulate_kernel<<<grid, dim3(64, 4), 0, stream>>>(reg, seg, win, ctx, ws, oy, ox, H, W, acc);
  CD_CUDA_CHECK_LAUNCH();
}

void finalize_height(float* acc, int H, int W, const uint8_t* valid, int h_steps, int w_steps, int stride, int ws,
                     const uint8_t* mask, int mask_w, const int* mrow, const int* mcol, cudaStream_t stream) {
  dim3 grid(blocks(W, 64), blocks(H, 4));
  finalize_kernel<<<grid, dim3(64, 4), 0, stream>>>(acc, H, W, valid, h_steps, w_steps, stride, ws, mask, mask_w,
                                                     mrow, mcol);
  CD_CUDA_CHECK_LAUNCH();
}

void nan_mask_rows(const float* h10, int H, int W, const int* centre_rows, int n_rows, const Gauss& g, float* tmp,
                   cudaStream_t stream) {
  dim3 grid(blocks(W, 256), n_rows);
  nan_rows_kernel<<<grid, 256, 0, stream>>>(h10, H, W, centre_rows, n_rows, g, tmp);
  CD_CUDA_CHECK_LAUNCH();
}

void downsample_height(const float* h10, int W, const float* tmp, const int* centre_cols, const LinTap* rows,
                       const LinTap* cols, int newH, int newW, const Gauss& g, float* out, cudaStream_t stream) {
  dim3 grid(blocks(newW, 64), blocks(newH, 4));
  downsample_kernel<<<grid, dim3(64, 4), 0, stream>>>(h10, W, tmp, centre_cols, rows, cols, newH, newW, g, out);
  CD_CUDA_CHECK_LAUNCH();
}

}  // namespace cd::height
