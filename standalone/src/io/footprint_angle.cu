// Compute the along-track angle from B02 detector transitions.
// Python's uint8 difference treats a 255-to-0 transition as +1.
#include <cmath>
#include <vector>

#include "cd/common.hpp"
#include "io_internal.hpp"

namespace cd::io {

namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerChunk = 512;
// cudaMemset byte pattern used as "not found" for int minima (0x7f7f7f7f).
constexpr int kNotFound = 0x7f7f7f7f;

__global__ void k_row_any(const uint8_t* fp, int w, unsigned* row_any) {
  const uint8_t* row = fp + static_cast<size_t>(blockIdx.x) * w;
  int any = 0;
  for (int c = threadIdx.x; c < w; c += blockDim.x) any |= row[c] != 0;
  any = __syncthreads_or(any);
  if (threadIdx.x == 0) row_any[blockIdx.x] = any ? 1u : 0u;
}

__global__ void k_col_any(const uint8_t* fp, int h, int w, unsigned* col_any) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= w) return;
  const int r1 = min(h, static_cast<int>(blockIdx.y + 1) * kRowsPerChunk);
  for (int r = blockIdx.y * kRowsPerChunk; r < r1; ++r)
    if (fp[static_cast<size_t>(r) * w + c] != 0) {
      atomicOr(&col_any[c], 1u);
      return;
    }
}

// first_y[j]: smallest kept-row index y with fp[rows[y+1], cols[j]] -
// fp[rows[y], cols[j]] == 1 (mod 256).
__global__ void k_first_step(const uint8_t* fp, int w, const int* rows, int nrows, const int* cols, int ncols,
                             int* first_y) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= ncols) return;
  const int c = cols[j];
  const int y0 = blockIdx.y * kRowsPerChunk;
  const int y1 = min(nrows - 1, y0 + kRowsPerChunk);
  if (y0 >= y1) return;
  uint8_t a = fp[static_cast<size_t>(rows[y0]) * w + c];
  for (int y = y0; y < y1; ++y) {
    const uint8_t b = fp[static_cast<size_t>(rows[y + 1]) * w + c];
    if (static_cast<uint8_t>(b - a) == 1) {
      atomicMin(&first_y[j], y);
      return;
    }
    a = b;
  }
}

// Per kept column: does it hold `lower` / `upper` (over kept rows), and the
// first kept row holding `lower`.
__global__ void k_column_ids(const uint8_t* fp, int w, const int* rows, int nrows, const int* cols, int ncols,
                             uint8_t lower, uint8_t upper, unsigned* has_lower, unsigned* has_upper,
                             int* first_lower) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= ncols) return;
  const int c = cols[j];
  const int y1 = min(nrows, static_cast<int>(blockIdx.y + 1) * kRowsPerChunk);
  bool hl = false, hu = false;
  for (int y = blockIdx.y * kRowsPerChunk; y < y1 && !(hl && hu); ++y) {
    const uint8_t v = fp[static_cast<size_t>(rows[y]) * w + c];
    if (v == lower && !hl) {
      hl = true;
      atomicMin(&first_lower[j], y);
    }
    if (v == upper) hu = true;
  }
  if (hl) atomicOr(&has_lower[j], 1u);
  if (hu) atomicOr(&has_upper[j], 1u);
}

unsigned grid_chunks(int n) { return static_cast<unsigned>((n + kRowsPerChunk - 1) / kRowsPerChunk); }
unsigned grid_threads(int n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

}  // namespace

double orbit_image_angle(const uint8_t* fp, int h, int w, cudaStream_t s) {
  if (h <= 0 || w <= 0) return 0.0;

  DeviceBuffer<unsigned> d_row_any(h), d_col_any(w);
  d_col_any.fill_zero(s);
  k_row_any<<<h, kThreads, 0, s>>>(fp, w, d_row_any.data());
  CD_CUDA_CHECK_LAUNCH();
  k_col_any<<<dim3(grid_threads(w), grid_chunks(h)), kThreads, 0, s>>>(fp, h, w, d_col_any.data());
  CD_CUDA_CHECK_LAUNCH();
  const std::vector<unsigned> row_any = d_row_any.download(s);
  const std::vector<unsigned> col_any = d_col_any.download(s);
  std::vector<int> rows, cols;
  for (int r = 0; r < h; ++r)
    if (row_any[r]) rows.push_back(r);
  for (int c = 0; c < w; ++c)
    if (col_any[c]) cols.push_back(c);
  const int nr = static_cast<int>(rows.size()), nc = static_cast<int>(cols.size());
  if (nr < 2 || nc == 0) return 0.0;  // no row pair, no transition
  DeviceBuffer<int> d_rows, d_cols;
  d_rows.upload(rows.data(), rows.size(), s);
  d_cols.upload(cols.data(), cols.size(), s);

  DeviceBuffer<int> d_first_y(nc);
  CD_CUDA_CHECK(cudaMemsetAsync(d_first_y.data(), 0x7f, d_first_y.bytes(), s));
  k_first_step<<<dim3(grid_threads(nc), grid_chunks(nr - 1)), kThreads, 0, s>>>(fp, w, d_rows.data(), nr,
                                                                                 d_cols.data(), nc, d_first_y.data());
  CD_CUDA_CHECK_LAUNCH();
  const std::vector<int> first_y = d_first_y.download(s);
  int j0 = -1;
  for (int j = 0; j < nc; ++j)
    if (first_y[j] != kNotFound) {
      j0 = j;
      break;
    }
  if (j0 < 0) return 0.0;
  const int lower_point_y = first_y[j0];
  uint8_t ids[2];
  CD_CUDA_CHECK(cudaMemcpyAsync(&ids[0], fp + static_cast<size_t>(rows[lower_point_y]) * w + cols[j0], 1,
                                cudaMemcpyDeviceToHost, s));
  CD_CUDA_CHECK(cudaMemcpyAsync(&ids[1], fp + static_cast<size_t>(rows[lower_point_y + 1]) * w + cols[j0], 1,
                                cudaMemcpyDeviceToHost, s));
  CD_CUDA_CHECK(cudaStreamSynchronize(s));
  const uint8_t lower_id = ids[0], upper_id = ids[1];

  DeviceBuffer<unsigned> d_has_lower(nc), d_has_upper(nc);
  DeviceBuffer<int> d_first_lower(nc);
  d_has_lower.fill_zero(s);
  d_has_upper.fill_zero(s);
  CD_CUDA_CHECK(cudaMemsetAsync(d_first_lower.data(), 0x7f, d_first_lower.bytes(), s));
  k_column_ids<<<dim3(grid_threads(nc), grid_chunks(nr)), kThreads, 0, s>>>(
      fp, w, d_rows.data(), nr, d_cols.data(), nc, lower_id, upper_id, d_has_lower.data(), d_has_upper.data(),
      d_first_lower.data());
  CD_CUDA_CHECK_LAUNCH();
  const std::vector<unsigned> has_lower = d_has_lower.download(s);
  const std::vector<unsigned> has_upper = d_has_upper.download(s);
  const std::vector<int> first_lower = d_first_lower.download(s);
  int last = j0;
  for (int j = j0 + 1; j < nc && has_lower[j] && has_upper[j]; ++j) last = j;

  const int horizontal = last - j0;
  if (horizontal == 0) return 0.0;
  const int upper_point_y = first_lower[last];  // np.argmax(column == lower_id); present by construction
  const int vertical = lower_point_y - upper_point_y;
  return -std::atan2(static_cast<double>(horizontal), static_cast<double>(vertical));
}

}  // namespace cd::io
