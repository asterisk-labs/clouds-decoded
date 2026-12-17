// Clear-sky albedo sampling and inverse-distance interpolation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "albedo_detail.hpp"
#include "cd/numpy_sum.hpp"
#include "cd/stages.hpp"

namespace cd {
namespace albedo_detail {
namespace {

// AlbedoEstimatorConfig defaults.
constexpr double kOutputRes = 300.0;
constexpr int kMaxSamples = 1000;
constexpr double kWindowM = 180.0;
constexpr double kDilationM = 100.0;
constexpr int kK = 8;  // idw_k_neighbours
constexpr double kD0 = 2000.0;  // idw_smoothing_m
constexpr double kMinClearFraction = 0.05;
constexpr uint32_t kSeed = 42;
constexpr int kRefRes = 10;  // BAND_RESOLUTIONS["B02"]

constexpr int kNumBands = 13;

// The mask is already binary (to_binary in full_workflow); 255 is nodata.
__device__ __forceinline__ bool is_cloud_class(uint8_t v) { return v == 1; }

// Sum of two ints over a block; result valid in thread 0. blockDim.x is a
// multiple of 32 and at most 1024.
__device__ int2 block_sum2(int a, int b) {
  __shared__ int2 partial[32];
  for (int off = 16; off > 0; off >>= 1) {
    a += __shfl_down_sync(0xffffffffu, a, off);
    b += __shfl_down_sync(0xffffffffu, b, off);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) partial[warp] = make_int2(a, b);
  __syncthreads();
  int2 r = make_int2(0, 0);
  if (warp == 0) {
    const int nw = blockDim.x >> 5;
    r = lane < nw ? partial[lane] : make_int2(0, 0);
    for (int off = 16; off > 0; off >>= 1) {
      r.x += __shfl_down_sync(0xffffffffu, r.x, off);
      r.y += __shfl_down_sync(0xffffffffu, r.y, off);
    }
  }
  return r;
}

// Index of a sample `i` of a line of `len` values extended with ndimage
// mode "mirror" (d c b | a b c d | c b a).
__device__ __forceinline__ int mirror_index(int i, int len) {
  if (len == 1) return 0;
  const int period = 2 * len - 2;
  i %= period;
  if (i < 0) i += period;
  return i < len ? i : period - i;
}

// Bit set means non-clear; each block counts clear and nodata pixels in one row.
__global__ void k_cloud_bits(const uint8_t* __restrict__ mask, int mask_w, const int* __restrict__ row_map,
                             const int* __restrict__ col_map, const uint16_t* __restrict__ b02, int w, int wpr,
                             uint32_t* __restrict__ bits, int* __restrict__ row_clear,
                             int* __restrict__ row_nodata) {
  const int r = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
  const uint8_t* mrow = mask + static_cast<size_t>(row_map[r]) * mask_w;
  const uint16_t* brow = b02 + static_cast<size_t>(r) * w;
  int n_clear = 0, n_nodata = 0;
  for (int wd = warp; wd < wpr; wd += nwarps) {
    const int c = wd * 32 + lane;
    const bool inside = c < w;
    const bool nodata = inside && brow[c] == 0;
    const bool cloud = inside && (nodata || is_cloud_class(mrow[col_map[c]]));
    const uint32_t word = __ballot_sync(0xffffffffu, cloud);
    if (lane == 0) bits[static_cast<size_t>(r) * wpr + wd] = word;
    n_clear += (inside && !cloud) ? 1 : 0;
    n_nodata += nodata ? 1 : 0;
  }
  const int2 s = block_sum2(n_clear, n_nodata);
  if (threadIdx.x == 0) {
    row_clear[r] = s.x;
    row_nodata[r] = s.y;
  }
}

// Horizontal part of the square dilation (maximum_filter, size 2R+1; the
// "reflect" border gives the same result as a window clipped to the image).
__global__ void k_dilate_rows(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, size_t n_words, int wpr,
                              int radius) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_words) return;
  const int wd = static_cast<int>(i % wpr);
  const uint32_t cur = in[i];
  const uint32_t prev = wd > 0 ? in[i - 1] : 0u;
  const uint32_t next = wd + 1 < wpr ? in[i + 1] : 0u;
  const uint64_t hi = (static_cast<uint64_t>(next) << 32) | cur;   // pixel c + d at bit p + d
  const uint64_t lo = (static_cast<uint64_t>(cur) << 32) | prev;   // pixel c - d at bit 32 + p - d
  uint32_t acc = cur;
  for (int d = 1; d <= radius; ++d) {
    acc |= static_cast<uint32_t>(hi >> d);
    acc |= static_cast<uint32_t>(lo >> (32 - d));
  }
  out[i] = acc;
}

// Vertical part of the dilation, then candidates = not dilated and inside
// the edge margin. One row per block; counts candidates per row.
__global__ void k_candidates(const uint32_t* __restrict__ hbits, uint32_t* __restrict__ cand, int h, int w, int wpr,
                             int radius, int margin, int* __restrict__ row_cand) {
  const int r = blockIdx.x;
  const bool row_ok = r >= margin && r < h - margin;
  const int r0 = max(0, r - radius), r1 = min(h - 1, r + radius);
  int count = 0;
  for (int wd = threadIdx.x; wd < wpr; wd += blockDim.x) {
    uint32_t v = 0;
    if (row_ok) {
      uint32_t acc = 0;
      for (int rr = r0; rr <= r1; ++rr) acc |= hbits[static_cast<size_t>(rr) * wpr + wd];
      // columns [margin, w - margin) of this word
      const int lo = max(margin - wd * 32, 0);
      const int hi = min(w - margin - wd * 32, 32);
      uint32_t cols = 0;
      if (hi > lo) cols = (hi - lo == 32 ? 0xffffffffu : ((1u << (hi - lo)) - 1u)) << lo;
      v = ~acc & cols;
    }
    cand[static_cast<size_t>(r) * wpr + wd] = v;
    count += __popc(v);
  }
  const int2 s = block_sum2(count, 0);
  if (threadIdx.x == 0) row_cand[r] = s.x;
}

// Candidate rank (position in np.where order) -> packed pixel (row << 16 | col).
__global__ void k_rank_to_pixel(const int64_t* __restrict__ ranks, int n, const int64_t* __restrict__ row_start,
                                int h, const uint32_t* __restrict__ cand, int wpr, int* __restrict__ rc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t k = ranks[i];
  int lo = 0, hi = h;  // row_start[lo] <= k < row_start[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (row_start[mid] <= k) lo = mid; else hi = mid;
  }
  int64_t local = k - row_start[lo];
  const uint32_t* row = cand + static_cast<size_t>(lo) * wpr;
  for (int wd = 0; wd < wpr; ++wd) {
    uint32_t v = row[wd];
    const int pc = __popc(v);
    if (local < pc) {
      for (int64_t t = 0; t < local; ++t) v &= v - 1;
      rc[i] = (lo << 16) | (wd * 32 + __ffs(v) - 1);
      return;
    }
    local -= pc;
  }
  rc[i] = -1;  // not reached for a valid rank
}

// Integer distances and candidate indices make ties match np.argmax.
// Each key packs distance, inverse index and position within a 256 x 256 cell.
// Cells too far to change the current maximum need no update.
constexpr int kFpsThreads = 1024;
constexpr int kFpsCell = 256;
constexpr int kFpsMaxGrid = 45;  // cells per side: tiles up to 11520 pixels
constexpr int kFpsMaxCells = kFpsMaxGrid * kFpsMaxGrid;
constexpr int kFpsMaxCandidates = 0xffff;

using u64 = unsigned long long;

__device__ __forceinline__ void fps_warp_max(u64& key, int& tag) {
  for (int off = 16; off > 0; off >>= 1) {
    const u64 ok = __shfl_down_sync(0xffffffffu, key, off);
    const int ot = __shfl_down_sync(0xffffffffu, tag, off);
    if (ok > key) {
      key = ok;
      tag = ot;
    }
  }
}

// rc: candidates (row << 16 | col), n <= kFpsMaxCandidates of them; keys: n
// scratch values; selected: n_samples candidate indices.
__global__ void __launch_bounds__(kFpsThreads, 1)
    k_fps(const int* __restrict__ rc, int n, int first, int n_samples, int h, int w, u64* __restrict__ keys,
          int* __restrict__ selected) {
  __shared__ int s_start[kFpsMaxCells + 1];
  __shared__ int s_fill[kFpsMaxCells];
  __shared__ u64 s_cell[kFpsMaxCells];
  __shared__ u64 s_row[kFpsMaxGrid];
  __shared__ int s_row_cell[kFpsMaxGrid];
  __shared__ int s_scan[32];
  __shared__ int s_lr, s_lc;
  __shared__ unsigned s_max;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int gr = (h + kFpsCell - 1) / kFpsCell, gc = (w + kFpsCell - 1) / kFpsCell, nc = gr * gc;

  // Counting sort of the candidates by cell (the order inside a cell does
  // not matter: the keys carry the candidate index).
  for (int c = t; c < nc; c += kFpsThreads) s_fill[c] = 0;
  __syncthreads();
  for (int i = t; i < n; i += kFpsThreads) {
    const int v = rc[i];
    atomicAdd(&s_fill[((v >> 16) / kFpsCell) * gc + (v & 0xffff) / kFpsCell], 1);
  }
  __syncthreads();
  const int per = (nc + kFpsThreads - 1) / kFpsThreads;
  const int c0 = min(t * per, nc), c1 = min(c0 + per, nc);
  int local = 0;
  for (int c = c0; c < c1; ++c) local += s_fill[c];
  int incl = local;
  for (int off = 1; off < 32; off <<= 1) {
    const int o = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += o;
  }
  if (lane == 31) s_scan[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int x = s_scan[lane];
    for (int off = 1; off < 32; off <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, x, off);
      if (lane >= off) x += o;
    }
    s_scan[lane] = x;
  }
  __syncthreads();
  int run = incl - local + (warp > 0 ? s_scan[warp - 1] : 0);
  for (int c = c0; c < c1; ++c) {
    const int cnt = s_fill[c];
    s_start[c] = run;
    s_fill[c] = run;
    run += cnt;
  }
  if (t == 0) s_start[nc] = n;
  __syncthreads();
  for (int i = t; i < n; i += kFpsThreads) {
    const int v = rc[i];
    const int r = v >> 16, c = v & 0xffff;
    const int pos = atomicAdd(&s_fill[(r / kFpsCell) * gc + c / kFpsCell], 1);
    keys[pos] = (static_cast<u64>(0xffffffffu) << 32) | (static_cast<u64>(0xffff - i) << 16) |
                (static_cast<u64>(r % kFpsCell) << 8) | static_cast<u64>(c % kFpsCell);
  }
  if (t == 0) {
    s_lr = rc[first] >> 16;
    s_lc = rc[first] & 0xffff;
    s_max = 0xffffffffu;  // first step visits every cell
    selected[0] = first;
  }
  __syncthreads();

  for (int s = 1; s < n_samples; ++s) {
    const int lr = s_lr, lc = s_lc;
    const unsigned mx = s_max;  // max of min_dist over all candidates
    const bool all = mx == 0xffffffffu;
    int r0 = 0, r1 = gr - 1, q0 = 0, q1 = gc - 1;
    if (!all) {
      const int rad = static_cast<int>(sqrtf(static_cast<float>(mx))) + 2;
      r0 = max(lr - rad, 0) / kFpsCell;
      r1 = min((lr + rad) / kFpsCell, gr - 1);
      q0 = max(lc - rad, 0) / kFpsCell;
      q1 = min((lc + rad) / kFpsCell, gc - 1);
    }
    const int nq = q1 - q0 + 1, nrect = (r1 - r0 + 1) * nq;
    for (int k = warp; k < nrect; k += 32) {
      const int cr = r0 + k / nq, cq = q0 + k % nq, cid = cr * gc + cq;
      const int br = cr * kFpsCell, bc = cq * kFpsCell;
      const int dr = max(0, max(br - lr, lr - (br + kFpsCell - 1)));
      const int dq = max(0, max(bc - lc, lc - (bc + kFpsCell - 1)));
      if (!all && static_cast<unsigned>(dr * dr + dq * dq) >= mx) continue;  // nothing here can change
      u64 best = 0;
      const int j1 = s_start[cid + 1];
      for (int j0 = s_start[cid] + lane; j0 < j1; j0 += 128) {
        u64 kk[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kk[u] = j0 + 32 * u < j1 ? keys[j0 + 32 * u] : 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int j = j0 + 32 * u;
          if (j < j1) {
            u64 key = kk[u];
            const int ddr = br + static_cast<int>((key >> 8) & 0xff) - lr;
            const int ddq = bc + static_cast<int>(key & 0xff) - lc;
            const unsigned d = static_cast<unsigned>(ddr * ddr + ddq * ddq);
            if (d < static_cast<unsigned>(key >> 32)) {
              key = (static_cast<u64>(d) << 32) | (key & 0xffffffffull);
              keys[j] = key;
            }
            best = max(best, key);
          }
        }
      }
      int tag = 0;
      fps_warp_max(best, tag);
      if (lane == 0) s_cell[cid] = best;
    }
    __syncthreads();
    for (int k = warp; k <= r1 - r0; k += 32) {
      const int cr = r0 + k;
      u64 best = 0;
      int tag = cr * gc;
      for (int cq = lane; cq < gc; cq += 32) {
        const u64 key = s_cell[cr * gc + cq];
        if (key > best) {
          best = key;
          tag = cr * gc + cq;
        }
      }
      fps_warp_max(best, tag);
      if (lane == 0) {
        s_row[cr] = best;
        s_row_cell[cr] = tag;
      }
    }
    __syncthreads();
    if (warp == 0) {
      u64 best = 0;
      int tag = 0;
      for (int cr = lane; cr < gr; cr += 32)
        if (s_row[cr] > best) {
          best = s_row[cr];
          tag = s_row_cell[cr];
        }
      fps_warp_max(best, tag);
      if (lane == 0) {
        s_lr = (tag / gc) * kFpsCell + static_cast<int>((best >> 8) & 0xff);
        s_lc = (tag % gc) * kFpsCell + static_cast<int>(best & 0xff);
        s_max = static_cast<unsigned>(best >> 32);
        selected[s] = 0xffff - static_cast<int>((best >> 16) & 0xffff);
      }
    }
    __syncthreads();
  }
}

// _windowed_mean_at_points assigns one warp per sample and band.
struct BandParam {
  const uint16_t* dn;        // band DN at native resolution
  const uint16_t* first_dn;  // first band of this resolution in sorted order (nodata test of _res_cache)
  int h, w;
  int step;     // native pixel size / 10 m: clear mask subsampling (clear_mask[::step, ::step])
  int half_w;   // max(1, int(window_m / res)) // 2
  double scale; // 10 / res, for the sample row/col (rows * scale).astype(int)
  double offset;
};
struct BandParams {
  BandParam b[kNumBands];
};

__global__ void k_window_means(BandParams params, const int* __restrict__ rc, const int* __restrict__ selected,
                               const uint32_t* __restrict__ cloud_bits, int wpr, double quant,
                               double* __restrict__ values, int* __restrict__ sample_rc, int n) {
  const int s = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
  const BandParam p = params.b[b];
  const int v = rc[selected[s]];
  const int r10 = v >> 16, c10 = v & 0xffff;
  if (b == 0 && lane == 0) sample_rc[s] = v;
  int sr = r10, sc = c10;
  if (p.step != 1) {
    sr = min(max(static_cast<int>(__dmul_rn(static_cast<double>(r10), p.scale)), 0), p.h - 1);
    sc = min(max(static_cast<int>(__dmul_rn(static_cast<double>(c10), p.scale)), 0), p.w - 1);
  }
  const int r0 = max(sr - p.half_w, 0), r1 = min(sr + p.half_w + 1, p.h);
  const int c0 = max(sc - p.half_w, 0), c1 = min(sc + p.half_w + 1, p.w);
  const int cw = c1 - c0, npx = (r1 - r0) * cw;
  unsigned sum = 0;
  int cnt = 0;
  for (int k = lane; k < npx; k += 32) {
    const int rr = r0 + k / cw, cc = c0 + k % cw;
    const int r10p = rr * p.step, c10p = cc * p.step;
    const bool cloud = (cloud_bits[static_cast<size_t>(r10p) * wpr + (c10p >> 5)] >> (c10p & 31)) & 1u;
    const size_t idx = static_cast<size_t>(rr) * p.w + cc;
    if (!cloud && p.first_dn[idx] != 0) {
      sum += p.dn[idx];
      ++cnt;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, off);
    cnt += __shfl_down_sync(0xffffffffu, cnt, off);
  }
  if (lane == 0) {
    double val = nan("");
    if (cnt > 0) {
      const double mean = static_cast<double>(sum) / static_cast<double>(cnt);
      val = __ddiv_rn(__dadd_rn(mean, p.offset), quant);
    }
    values[static_cast<size_t>(b) * n + s] = val;
  }
}

__global__ void k_idw(const double* __restrict__ sx, const double* __restrict__ sy, const double* __restrict__ vals,
                      int n, int out_h, int out_w, double ext_h, double ext_w, double d0, float* __restrict__ out) {
  extern __shared__ double s_xy[];  // x[n], y[n]
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    s_xy[i] = sx[i];
    s_xy[n + i] = sy[i];
  }
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= out_h * out_w) return;
  const int i = p / out_w, j = p % out_w;
  // np.linspace(0, extent, num): i * (extent / (num - 1)), last value = extent.
  double gy = 0.0, gx = 0.0;
  if (out_h > 1) gy = (i == out_h - 1) ? ext_h : __dmul_rn(static_cast<double>(i), ext_h / (out_h - 1));
  if (out_w > 1) gx = (j == out_w - 1) ? ext_w : __dmul_rn(static_cast<double>(j), ext_w / (out_w - 1));

  double bd[kK];
  int bi[kK];
#pragma unroll
  for (int q = 0; q < kK; ++q) {
    bd[q] = INFINITY;
    bi[q] = 0;
  }
  for (int s = 0; s < n; ++s) {
    const double dx = __dsub_rn(gx, s_xy[s]), dy = __dsub_rn(gy, s_xy[n + s]);
    const double d2 = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
    if (d2 < bd[kK - 1]) {
      bd[kK - 1] = d2;
      bi[kK - 1] = s;
#pragma unroll
      for (int q = kK - 1; q > 0; --q) {
        if (bd[q] < bd[q - 1]) {
          const double td = bd[q]; bd[q] = bd[q - 1]; bd[q - 1] = td;
          const int ti = bi[q]; bi[q] = bi[q - 1]; bi[q - 1] = ti;
        }
      }
    }
  }
  double wgt[kK], wsum = 0.0;
#pragma unroll
  for (int q = 0; q < kK; ++q) {
    wgt[q] = __ddiv_rn(1.0, __dadd_rn(sqrt(bd[q]), d0));
    wsum = __dadd_rn(wsum, wgt[q]);
  }
  const size_t plane = static_cast<size_t>(out_h) * out_w;
  for (int b = 0; b < kNumBands; ++b) {
    const double* vb = vals + static_cast<size_t>(b) * n;
    double acc = 0.0;
#pragma unroll
    for (int q = 0; q < kK; ++q) acc = __dadd_rn(acc, __dmul_rn(wgt[q], vb[bi[q]]));
    double pred = __ddiv_rn(acc, wsum);
    if (pred < 0.0) pred = 0.0;  // np.clip(pred, 0, None)
    out[b * plane + p] = static_cast<float>(pred);
  }
}

// Nodata mask (_apply_nodata_mask): skimage resize(order=0) of the float32
// (B02 DN == 0) image with its default anti-aliasing, i.e. ndimage
// gaussian_filter (mode mirror, axis 0 then axis 1, float32 between the
// passes) sampled at the nearest-neighbour zoom positions, then > 0.5.
// Pass 1: axis 0 at the sampled rows, all columns.
__global__ void k_nodata_rows(const uint16_t* __restrict__ b02, int h, int w, const int* __restrict__ src_rows,
                              int out_h, const double* __restrict__ wr, int rr, float* __restrict__ tmp) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y;
  if (c >= w || i >= out_h) return;
  const int r = src_rows[i];
  auto x = [&](int row) { return b02[static_cast<size_t>(mirror_index(row, h)) * w + c] == 0 ? 1.0 : 0.0; };
  double acc = __dmul_rn(x(r), wr[rr]);
  for (int k = rr; k >= 1; --k) acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(x(r - k), x(r + k)), wr[rr - k]));
  tmp[static_cast<size_t>(i) * w + c] = static_cast<float>(acc);
}

__global__ void k_nodata_apply(const float* __restrict__ tmp, int w, const int* __restrict__ src_cols, int out_h,
                               int out_w, const double* __restrict__ wc, int rc, float* __restrict__ out) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= out_h * out_w) return;
  const int i = p / out_w, j = p % out_w;
  const float* line = tmp + static_cast<size_t>(i) * w;
  const int c = src_cols[j];
  auto x = [&](int col) { return static_cast<double>(line[mirror_index(col, w)]); };
  double acc = __dmul_rn(x(c), wc[rc]);
  for (int k = rc; k >= 1; --k) acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(x(c - k), x(c + k)), wc[rc - k]));
  if (static_cast<float>(acc) > 0.5f) {
    const size_t plane = static_cast<size_t>(out_h) * out_w;
    for (int b = 0; b < kNumBands; ++b) out[b * plane + p] = nanf("");
  }
}

int blocks_for(size_t n, int threads) { return static_cast<int>((n + threads - 1) / threads); }

// ndimage.zoom(order=0, grid_mode=True) source index of each output index,
// as NI_ZoomShift computes it (mode mirror for the out-of-range coordinate).
std::vector<int> zoom_nearest_indices(int in_len, int out_len) {
  const double zoom = static_cast<double>(in_len) / static_cast<double>(out_len);
  std::vector<int> idx(out_len);
  for (int k = 0; k < out_len; ++k) {
    double cc = static_cast<double>(k);
    cc += 0.5;
    cc *= zoom;
    cc -= 0.5;
    // map_coordinate, NI_EXTEND_MIRROR
    if (cc < 0) {
      if (in_len <= 1) {
        cc = 0;
      } else {
        const double sz2 = 2.0 * in_len - 2.0;
        cc = sz2 * static_cast<double>(static_cast<int64_t>(-cc / sz2)) + cc;
        cc = cc <= 1 - in_len ? cc + sz2 : -cc;
      }
    } else if (cc > in_len - 1) {
      if (in_len <= 1) {
        cc = 0;
      } else {
        const double sz2 = 2.0 * in_len - 2.0;
        cc -= sz2 * static_cast<double>(static_cast<int64_t>(cc / sz2));
        if (cc >= in_len) cc = sz2 - cc;
      }
    }
    int s = static_cast<int>(std::floor(cc + 0.5));
    idx[k] = std::min(std::max(s, 0), in_len - 1);
  }
  return idx;
}

// scipy.ndimage _gaussian_kernel1d(sigma, 0, radius) with radius
// int(4.0 * sigma + 0.5); returns the 2 * radius + 1 weights.
std::vector<double> gaussian_weights(double sigma) {
  const int radius = static_cast<int>(4.0 * sigma + 0.5);
  const double sigma2 = sigma * sigma;
  const double c = -0.5 / sigma2;
  std::vector<double> phi(2 * radius + 1);
  for (int x = -radius; x <= radius; ++x) phi[x + radius] = std::exp(c * static_cast<double>(x * x));
  const double sum = numpy_pairwise_sum(phi.data(), phi.size());
  for (double& v : phi) v = v / sum;
  return phi;
}

template <class T>
DeviceBuffer<T> upload_vec(const std::vector<T>& v, cudaStream_t s) {
  DeviceBuffer<T> d;
  d.upload(v.data(), v.size(), s);
  return d;
}

void apply_nodata_mask(const Band& b02, DeviceRaster<float>& out, cudaStream_t stream) {
  const int h = b02.height, w = b02.width;
  const int oh = out.height, ow = out.width;
  // skimage: sigma = max(0, (in / out - 1) / 2) per axis; anti-aliasing is on
  // because the image is float32 and smaller in at least one axis.
  const double sig_r = std::max(0.0, (static_cast<double>(h) / oh - 1.0) / 2.0);
  const double sig_c = std::max(0.0, (static_cast<double>(w) / ow - 1.0) / 2.0);
  std::vector<double> wr = sig_r > 1e-15 ? gaussian_weights(sig_r) : std::vector<double>{1.0};
  std::vector<double> wc = sig_c > 1e-15 ? gaussian_weights(sig_c) : std::vector<double>{1.0};
  const int rr = static_cast<int>(wr.size() / 2), rc = static_cast<int>(wc.size() / 2);
  std::vector<double> weights = wr;
  weights.insert(weights.end(), wc.begin(), wc.end());
  std::vector<int> src = zoom_nearest_indices(h, oh);
  const std::vector<int> src_cols = zoom_nearest_indices(w, ow);
  src.insert(src.end(), src_cols.begin(), src_cols.end());
  DeviceBuffer<double> d_w = upload_vec(weights, stream);
  DeviceBuffer<int> d_src = upload_vec(src, stream);
  DeviceBuffer<float> tmp(static_cast<size_t>(oh) * w);
  k_nodata_rows<<<dim3(blocks_for(w, 256), oh), 256, 0, stream>>>(b02.dn.data(), h, w, d_src.data(), oh, d_w.data(),
                                                                    rr, tmp.data());
  CD_CUDA_CHECK_LAUNCH();
  k_nodata_apply<<<blocks_for(static_cast<size_t>(oh) * ow, 256), 256, 0, stream>>>(
      tmp.data(), w, d_src.data() + oh, oh, ow, d_w.data() + wr.size(), rc, out.data.data());
  CD_CUDA_CHECK_LAUNCH();
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

DeviceRaster<float> run_albedo_impl(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                                    cudaStream_t stream, bool* datadriven, Debug* dbg) {
  const Band& b02 = scene.band("B02");
  const int h = b02.height, w = b02.width;
  const double scene_res = b02.res_m;  // abs(scene.transform.a)
  // Pixels are packed as row << 16 | col in an int.
  if (h <= 0 || w <= 0 || h >= 32768 || w >= 32768) throw std::runtime_error("albedo: unsupported B02 size");
  if (mask.bands != 1 || mask.height <= 0 || mask.width <= 0 || mask.data.size() != mask.plane())
    throw std::runtime_error("albedo: the cloud mask must be a single band raster");
  if (mask.height > h || mask.width > w)
    throw std::runtime_error("albedo: cloud mask finer than B02 is not supported (skimage would anti-alias it)");

  std::array<const Band*, kNumBands> bands{};
  for (int b = 0; b < kNumBands; ++b) bands[b] = &scene.band(kAlbedoBandNames[b]);

  // _compute_output_grid truncates the extent divided by output resolution.
  const double ext_h = h * scene_res, ext_w = w * scene_res;
  const int out_h = std::max(1, static_cast<int>(ext_h / kOutputRes));
  const int out_w = std::max(1, static_cast<int>(ext_w / kOutputRes));
  DeviceRaster<float> out;
  out.allocate(kNumBands, out_h, out_w, kOutputRes);
  if (dbg) *dbg = Debug{};
  if (datadriven) *datadriven = false;

  const int window_px_ref = std::max(1, static_cast<int>(kWindowM / scene_res));
  const int edge_margin = window_px_ref / 2;
  const int dilation_px = std::max(0, static_cast<int>(kDilationM / scene_res));
  if (dilation_px > 32) throw std::runtime_error("albedo: dilation above 32 pixels not supported");

  const int wpr = (w + 31) / 32;
  const size_t n_words = static_cast<size_t>(h) * wpr;
  DeviceBuffer<uint32_t> d_bits(3 * n_words);  // not clear | row dilation | candidates
  uint32_t* d_cloud = d_bits.data();
  uint32_t* d_tmp = d_cloud + n_words;
  uint32_t* d_cand = d_tmp + n_words;
  DeviceBuffer<int> d_ints(static_cast<size_t>(h) + w + 3 * static_cast<size_t>(h));
  int* d_row_map = d_ints.data();
  int* d_col_map = d_row_map + h;
  int* d_row_stats = d_col_map + w;
  int* d_row_clear = d_row_stats;
  int* d_row_nodata = d_row_clear + h;
  int* d_row_cand = d_row_nodata + h;
  {
    std::vector<int> maps = zoom_nearest_indices(mask.height, h);
    const std::vector<int> cols = zoom_nearest_indices(mask.width, w);
    maps.insert(maps.end(), cols.begin(), cols.end());
    CD_CUDA_CHECK(cudaMemcpyAsync(d_row_map, maps.data(), maps.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  }

  k_cloud_bits<<<h, 1024, 0, stream>>>(mask.data.data(), mask.width, d_row_map, d_col_map, b02.dn.data(), w, wpr,
                                       d_cloud, d_row_clear, d_row_nodata);
  CD_CUDA_CHECK_LAUNCH();
  k_dilate_rows<<<blocks_for(n_words, 256), 256, 0, stream>>>(d_cloud, d_tmp, n_words, wpr, dilation_px);
  CD_CUDA_CHECK_LAUNCH();
  k_candidates<<<h, 128, 0, stream>>>(d_tmp, d_cand, h, w, wpr, dilation_px, edge_margin, d_row_cand);
  CD_CUDA_CHECK_LAUNCH();
  std::vector<int> row_stats(static_cast<size_t>(3) * h);
  CD_CUDA_CHECK(cudaMemcpyAsync(row_stats.data(), d_row_stats, row_stats.size() * sizeof(int), cudaMemcpyDeviceToHost,
                                stream));
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));

  int64_t n_clear = 0, n_nodata = 0;
  std::vector<int64_t> row_start(static_cast<size_t>(h) + 1, 0);
  for (int r = 0; r < h; ++r) {
    n_clear += row_stats[r];
    n_nodata += row_stats[h + r];
    row_start[r + 1] = row_start[r] + row_stats[2 * h + r];
  }
  const int64_t n_available = row_start[h];
  const double clear_fraction = static_cast<double>(n_clear) / (static_cast<double>(h) * w);
  if (dbg) {
    dbg->n_clear = n_clear;
    dbg->n_nodata = n_nodata;
    dbg->clear_fraction = clear_fraction;
    dbg->n_available = n_available;
  }

  auto finish = [&]() {
    if (n_nodata > 0) apply_nodata_mask(b02, out, stream);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));  // the scratch buffers are freed on return
    return std::move(out);
  };
  // _run_fallback with the default fallback "datadriven"; its result already
  // carries the nodata mask that _process applies again.
  auto fallback = [&](const char* why) {
    std::fprintf(stderr, "[albedo] %s: data-driven fallback\n", why);
    out.data.fill_zero(stream);
    if (n_nodata > 0) apply_nodata_mask(b02, out, stream);
    run_datadriven(scene, engine, out, stream, dbg);
    if (datadriven) *datadriven = true;
    if (dbg) dbg->method = "datadriven";
    return std::move(out);
  };

  if (clear_fraction < kMinClearFraction) {
    char why[96];
    std::snprintf(why, sizeof why, "clear fraction %.4f < %.2f", clear_fraction, kMinClearFraction);
    return fallback(why);
  }

  std::vector<int64_t> ranks;
  int64_t first_idx = -1;
  bool run_fps = false;
  if (n_available > kMaxSamples) {
    NumpyRng rng(kSeed);
    const int64_t max_candidates = std::max<int64_t>(int64_t{kMaxSamples} * 50, 10000);
    if (n_available > max_candidates) {
      ranks = rng.choice_without_replacement(n_available, max_candidates);
    } else {
      ranks.resize(static_cast<size_t>(n_available));
      std::iota(ranks.begin(), ranks.end(), int64_t{0});
    }
    first_idx = rng.integers(static_cast<int64_t>(ranks.size()));
    run_fps = true;
  } else {
    ranks.resize(static_cast<size_t>(n_available));
    std::iota(ranks.begin(), ranks.end(), int64_t{0});
  }
  const int n_cand = static_cast<int>(ranks.size());
  const int n_train = run_fps ? kMaxSamples : n_cand;
  if (dbg) {
    dbg->ranks = ranks;
    dbg->first_idx = first_idx;
  }
  if (n_train < 10) {
    char why[96];
    std::snprintf(why, sizeof why, "only %d clear samples after filtering", n_train);
    return fallback(why);
  }

  DeviceBuffer<int64_t> d_i64(ranks.size() + row_start.size());
  CD_CUDA_CHECK(cudaMemcpyAsync(d_i64.data(), ranks.data(), ranks.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                                stream));
  CD_CUDA_CHECK(cudaMemcpyAsync(d_i64.data() + ranks.size(), row_start.data(), row_start.size() * sizeof(int64_t),
                                cudaMemcpyHostToDevice, stream));
  DeviceBuffer<int> d_small(static_cast<size_t>(n_cand) + 2 * static_cast<size_t>(n_train));
  int* d_rc = d_small.data();
  int* d_sel = d_rc + n_cand;
  int* d_sample_rc = d_sel + n_train;
  k_rank_to_pixel<<<blocks_for(n_cand, 256), 256, 0, stream>>>(d_i64.data(), n_cand, d_i64.data() + ranks.size(), h,
                                                                d_cand, wpr, d_rc);
  CD_CUDA_CHECK_LAUNCH();

  DeviceBuffer<u64> d_keys;
  if (run_fps) {
    if (n_cand > kFpsMaxCandidates || h > kFpsCell * kFpsMaxGrid || w > kFpsCell * kFpsMaxGrid)
      throw std::runtime_error("albedo: candidate pool or tile too large for the FPS kernel");
    d_keys.resize(static_cast<size_t>(n_cand));
    k_fps<<<1, kFpsThreads, 0, stream>>>(d_rc, n_cand, static_cast<int>(first_idx), n_train, h, w, d_keys.data(),
                                         d_sel);
    CD_CUDA_CHECK_LAUNCH();
  } else {
    std::vector<int> iota_sel(static_cast<size_t>(n_train));
    std::iota(iota_sel.begin(), iota_sel.end(), 0);
    CD_CUDA_CHECK(cudaMemcpyAsync(d_sel, iota_sel.data(), iota_sel.size() * sizeof(int), cudaMemcpyHostToDevice,
                                  stream));
  }

  // _fit_idw uses the first band's DN at each resolution to decide nodata.
  BandParams bp{};
  const Band* first_at_res[4] = {nullptr, nullptr, nullptr, nullptr};
  std::vector<int> res_seen;
  for (int b = 0; b < kNumBands; ++b) {
    const Band& band = *bands[b];
    const bool same_as_ref = band.height == h && band.width == w;
    const int actual_res = same_as_ref ? kRefRes : band.res_m;
    auto it = std::find(res_seen.begin(), res_seen.end(), actual_res);
    size_t slot = static_cast<size_t>(it - res_seen.begin());
    if (it == res_seen.end()) {
      if (res_seen.size() == 4) throw std::runtime_error("albedo: too many band resolutions");
      res_seen.push_back(actual_res);
      first_at_res[slot] = &band;
    }
    BandParam& p = bp.b[b];
    p.dn = band.dn.data();
    p.first_dn = first_at_res[slot]->dn.data();
    p.h = band.height;
    p.w = band.width;
    if (actual_res == kRefRes) {
      p.step = 1;
      p.scale = 1.0;
    } else {
      p.step = static_cast<int>(std::lround(static_cast<double>(actual_res) / kRefRes));
      p.scale = static_cast<double>(kRefRes) / static_cast<double>(actual_res);
      if (static_cast<int64_t>(p.h - 1) * p.step >= h || static_cast<int64_t>(p.w - 1) * p.step >= w)
        throw std::runtime_error("albedo: band grid does not fit the B02 grid: " + band.name);
    }
    p.half_w = std::max(1, static_cast<int>(kWindowM / actual_res)) / 2;
    p.offset = static_cast<double>(band.add_offset);
  }
  DeviceBuffer<double> d_values(static_cast<size_t>(kNumBands) * n_train);
  k_window_means<<<dim3(n_train, kNumBands), 32, 0, stream>>>(bp, d_rc, d_sel, d_cloud, wpr,
                                                              static_cast<double>(scene.quantification),
                                                              d_values.data(), d_sample_rc, n_train);
  CD_CUDA_CHECK_LAUNCH();
  std::vector<int> sample_rc(static_cast<size_t>(n_train));
  CD_CUDA_CHECK(cudaMemcpyAsync(sample_rc.data(), d_sample_rc, sample_rc.size() * sizeof(int), cudaMemcpyDeviceToHost,
                                stream));
  const std::vector<double> values = d_values.download(stream);  // synchronizes

  std::vector<int> valid_idx;
  for (int s = 0; s < n_train; ++s) {
    bool ok = true;
    for (int b = 0; b < kNumBands; ++b) ok = ok && std::isfinite(values[static_cast<size_t>(b) * n_train + s]);
    if (ok) valid_idx.push_back(s);
  }
  const int n_valid = static_cast<int>(valid_idx.size());
  if (dbg) {
    dbg->rows.resize(n_train);
    dbg->cols.resize(n_train);
    for (int s = 0; s < n_train; ++s) {
      dbg->rows[s] = sample_rc[s] >> 16;
      dbg->cols[s] = sample_rc[s] & 0xffff;
    }
    dbg->values = values;
    dbg->n_valid = n_valid;
  }
  if (n_valid < 10) {
    char why[96];
    std::snprintf(why, sizeof why, "only %d globally valid samples", n_valid);
    return fallback(why);
  }
  std::vector<double> idw_in(static_cast<size_t>(2 + kNumBands) * n_valid);
  for (int v = 0; v < n_valid; ++v) {
    const int s = valid_idx[v];
    idw_in[v] = static_cast<double>(sample_rc[s] & 0xffff) * scene_res;
    idw_in[n_valid + v] = static_cast<double>(sample_rc[s] >> 16) * scene_res;
    for (int b = 0; b < kNumBands; ++b)
      idw_in[static_cast<size_t>(2 + b) * n_valid + v] = values[static_cast<size_t>(b) * n_train + s];
  }

  DeviceBuffer<double> d_idw = upload_vec(idw_in, stream);
  const size_t smem_idw = 2 * static_cast<size_t>(n_valid) * sizeof(double);
  k_idw<<<blocks_for(static_cast<size_t>(out_h) * out_w, 256), 256, smem_idw, stream>>>(
      d_idw.data(), d_idw.data() + n_valid, d_idw.data() + 2 * static_cast<size_t>(n_valid), n_valid, out_h, out_w,
      ext_h, ext_w, kD0, out.data.data());
  CD_CUDA_CHECK_LAUNCH();
  if (dbg) dbg->method = "idw";
  return finish();
}

}  // namespace albedo_detail

DeviceRaster<float> run_albedo(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                               cudaStream_t stream, bool* datadriven) {
  return albedo_detail::run_albedo_impl(scene, mask, engine, stream, datadriven, nullptr);
}

HostRaster<float> albedo_tif_bands(const DeviceRaster<float>& albedo, bool datadriven,
                                   std::vector<std::string>& band_names, cudaStream_t stream) {
  HostRaster<float> h = to_host(albedo, stream);
  band_names.assign(kAlbedoBandNames.begin(), kAlbedoBandNames.end());
  if (!datadriven) return h;
  // DataDrivenAlbedoEstimator keeps the model's band order.
  const std::vector<float> src = h.data;
  const size_t plane = h.plane();
  for (size_t b = 0; b < kBandNames.size(); ++b) {
    const size_t j = std::find(band_names.begin(), band_names.end(), kBandNames[b]) - band_names.begin();
    std::copy(src.begin() + j * plane, src.begin() + (j + 1) * plane, h.data.begin() + b * plane);
  }
  band_names.assign(kBandNames.begin(), kBandNames.end());
  return h;
}

}  // namespace cd
