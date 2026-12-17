// Height kernels preserve scipy's double-precision operation order and rounding.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace cd::height {

inline constexpr int kMaxBands = 16;
inline constexpr int kMaxBatch = 8;
inline constexpr int kMaxGaussRadius = 63;

// Linear interpolation taps of one output index along one axis
// (scipy.ndimage.zoom, order 1, grid_mode=True, mode "mirror").
struct LinTap {
  int i0, i1;
  double w0, w1;
};

// One input channel of the network: raw DN on its native grid, converted to
// TOA reflectance (dn + offset) / quant in float32 and, when `rows` is set,
// bilinearly resampled to the working grid with the given taps.
struct BandSrc {
  const uint16_t* dn = nullptr;
  int width = 0;
  float offset = 0.0f;
  float quant = 10000.0f;
  const LinTap* rows = nullptr;  // nullptr: band already on the working grid
  const LinTap* cols = nullptr;
};

struct BandSet {
  BandSrc band[kMaxBands];
  int n = 0;
};

// Model-input windows of one batch: upper-left corner on the working grid
// (may be negative) and the border mode of SlidingWindowInference (torch
// F.pad "reflect", or "replicate" when the image slice is thinner than a pad).
struct WindowSet {
  int h_in[kMaxBatch];
  int w_in[kMaxBatch];
  int replicate[kMaxBatch];
  int n = 0;
};

// Half of a symmetric 1-D Gaussian kernel: w[0] centre, w[k] at distance k.
struct Gauss {
  double w[kMaxGaussRadius + 1];
  int radius = 0;
};

// out[o] for o < n_out: linear taps from an axis of n_in samples.
void build_linear_taps(LinTap* out, int n_in, int n_out, cudaStream_t stream);
// out[o] for o < n_out: nearest-neighbour source index (order 0).
void build_nearest_taps(int* out, int n_in, int n_out, cudaStream_t stream);

// cells[a * cells_w + b] = 1 when the cell (a, b) of size `cell` on the
// working grid holds a cloud pixel of the nearest-resampled mask. `cells`
// must be zeroed by the caller; `cell` must be a multiple of 32.
void mark_cloud_cells(const uint8_t* mask, int mask_w, const int* mrow, const int* mcol, int H, int W,
                      int cell, uint8_t* cells, int cells_w, cudaStream_t stream);

// x[k, b, y, x] for the windows of `ws` (B x C x win x win, float32).
void extract_windows(const BandSet& bands, const WindowSet& ws, int H, int W, int win, float* x,
                     cudaStream_t stream);

// acc[oy + yy, ox + xx] += (sigmoid(seg) < 0.5 ? 0 : reg) over the central
// ws x ws crop (offset ctx) of one network output of size win x win.
void accumulate_window(const float* reg, const float* seg, int win, int ctx, int ws, int oy, int ox, int H,
                       int W, float* acc, cudaStream_t stream);

// In place: acc / max(count, 1), NaN where <= 0 or where the mask is clear.
void finalize_height(float* acc, int H, int W, const uint8_t* valid, int h_steps, int w_steps, int stride,
                     int ws, const uint8_t* mask, int mask_w, const int* mrow, const int* mcol,
                     cudaStream_t stream);

// First (row) pass of the Gaussian filter of isnan(h10), only at the rows
// sampled by the nearest-neighbour resize: tmp[s, c] for s < n_rows.
void nan_mask_rows(const float* h10, int H, int W, const int* centre_rows, int n_rows, const Gauss& g,
                   float* tmp, cudaStream_t stream);

// Second (column) pass at the sampled columns, threshold > 0.5 and the
// bilinear resample of the NaN-filled height: out[s, t] (newH x newW).
void downsample_height(const float* h10, int W, const float* tmp, const int* centre_cols,
                       const LinTap* rows, const LinTap* cols, int newH, int newW, const Gauss& g, float* out,
                       cudaStream_t stream);

}  // namespace cd::height
