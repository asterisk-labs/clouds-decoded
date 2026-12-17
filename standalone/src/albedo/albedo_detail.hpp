// Internals of the albedo stage, shared with tests/test_albedo.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/scene.hpp"
#include "cd/trt.hpp"

namespace cd::albedo_detail {

// Match NumPy default_rng(seed): PCG64(SeedSequence(seed)), including
// Generator.choice(..., replace=False) draws.
class NumpyRng {
 public:
  explicit NumpyRng(uint32_t seed);

  uint64_t next_uint64();  // PCG64 random_raw
  uint32_t next_uint32();  // buffered: low half of a 64-bit draw, then high half
  // Uniform integer in [0, rng], numpy random_bounded_uint64(off=0, use_masked=false).
  uint64_t bounded(uint64_t rng);
  // Generator.choice(pop, size, replace=False) with shuffle=True.
  std::vector<int64_t> choice_without_replacement(int64_t pop, int64_t size);
  // Generator.integers(high), int64, endpoint=False.
  int64_t integers(int64_t high);

 private:
  void shuffle_int(int64_t n, int64_t first, int64_t* data);

  uint64_t state_hi_ = 0, state_lo_ = 0;
  uint64_t inc_hi_ = 0, inc_lo_ = 0;
  bool has_uint32_ = false;
  uint32_t uinteger_ = 0;
};

// Intermediate values of one run, for comparison with the Python reference.
struct Debug {
  int64_t n_clear = 0;      // clear 10 m pixels (cloud mask and B02 DN != 0)
  int64_t n_nodata = 0;     // B02 DN == 0
  double clear_fraction = 0.0;
  int64_t n_available = 0;  // sampling candidates after dilation and edge margin
  std::vector<int64_t> ranks;  // candidate pool (ranks in row-major order), choice order
  int64_t first_idx = -1;      // first farthest-point sample, index into `ranks`
  std::vector<int32_t> rows, cols;  // samples on the 10 m grid, in selection order
  std::vector<double> values;       // 13 x samples, albedo band order, NaN if no clear pixel
  int n_valid = 0;
  std::string method;  // "idw" or "datadriven"

  // Data-driven fallback, per 300 m pixel outside the B02 nodata mask.
  std::vector<int32_t> dd_pixels;  // row * width + col, row-major order
  std::vector<double> dd_lat_lon;  // pixels x 2
  std::vector<float> dd_angles;    // pixels x 4: sun zenith, sun azimuth, view zenith, view azimuth
  std::vector<float> dd_features;  // pixels x 15
  std::vector<float> dd_pred;      // pixels x 13 in kBandNames order, before the clip at 0
  std::vector<float> dd_means;     // 13 in kBandNames order
  AngleGrids grids;
};

DeviceRaster<float> run_albedo_impl(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                                    cudaStream_t stream, bool* datadriven, Debug* dbg);

// DataDrivenAlbedoEstimator.process after its nodata mask: `out` holds NaN at
// B02 nodata and 0 elsewhere; every other pixel gets its band's scene mean.
void run_datadriven(const Scene& scene, TrtEngine& engine, DeviceRaster<float>& out, cudaStream_t stream,
                    Debug* dbg);

}  // namespace cd::albedo_detail
