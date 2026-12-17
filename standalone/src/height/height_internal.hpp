// Height stage configuration and test diagnostics.
#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "cd/stages.hpp"

namespace cd::height {

// Defaults of clouds_decoded CloudHeightEmulatorConfig.
inline constexpr std::array<const char*, 8> kBands = {"B02", "B03", "B04", "B08", "B11", "B12", "B09", "B10"};
inline constexpr int kWindow = 1024;  // output window; the network sees kWindow + 2 * kWindow / 8
inline constexpr int kOverlap = 512;
inline constexpr int kBatch = 4;
inline constexpr double kWorkingRes = 10.0;
inline constexpr double kOutputRes = 60.0;

struct Debug {
  // Windows (i, j) whose network input and raw outputs are passed to save_window.
  std::vector<std::pair<int, int>> dump_windows;
  std::string dump_dir;
  void (*save_window)(const std::string&, const float*, size_t, const std::vector<size_t>&, cudaStream_t) = nullptr;
  // Receives the height on the working grid, after the NaN rules and before
  // the resampling to output_res.
  DeviceRaster<float>* height_work = nullptr;
  // Filled with the windows that were run, in order.
  std::vector<std::pair<int, int>> windows_run;
};

DeviceRaster<float> run(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                        cudaStream_t stream, Debug* debug = nullptr);

// The last step alone: GeoRasterData.resample of a height raster on the
// working grid (NaN = no height) to output_res.
DeviceRaster<float> resample_height(const DeviceRaster<float>& work, double output_res, cudaStream_t stream);

}  // namespace cd::height
