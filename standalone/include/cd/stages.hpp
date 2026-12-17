// Pipeline stage contracts.
#pragma once

#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/scene.hpp"
#include "cd/trt.hpp"

namespace cd {

// 13 bands and detector maps on their native 10/20/60 m grids.
// Python: shared_utils/data/sentinel.py
Scene read_safe(const std::string& safe_dir, cudaStream_t stream);

// Band-sequential GeoTIFF; shape, resolution and band order come from r.
// CRS and origin come from geo; nodata and optional band names are explicit.
// Python: shared_utils/data/base.py
void write_geotiff(const std::string& path, const HostRaster<float>& r, const GeoRef& geo,
                   float nodata, const std::vector<std::string>& band_names = {});
void write_geotiff(const std::string& path, const HostRaster<uint8_t>& r, const GeoRef& geo,
                   uint8_t nodata, const std::vector<std::string>& band_names = {});

// One band at 15 m (7320 x 7320 for a full tile): 0 clear, 1 cloud, also
// outside the swath, as in Python; 255 is only the GeoTIFF nodata tag.
// Python: modules/cloud_mask/processor.py
DeviceRaster<uint8_t> run_cloud_mask(const Scene& scene, TrtEngine& engine, cudaStream_t stream);

// One band at 60 m (1830 x 1830 for a full tile), NaN nodata; mask is at 15 m.
// Python: modules/cloud_height_emulator/processor.py
DeviceRaster<float> run_cloud_height(const Scene& scene, const DeviceRaster<uint8_t>& mask,
                                     TrtEngine& engine, cudaStream_t stream);

// 13 bands at 300 m (366 x 366 for a full tile), NaN nodata; order is
// B01..B08, B09, B10, B11, B12, B8A.
// Below 5 % clear sky the data-driven fallback runs `engine` (the
// albedo_datadriven plan) and sets *datadriven.
// Python: modules/albedo_estimator/processor.py, datadriven/processor.py
DeviceRaster<float> run_albedo(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                               cudaStream_t stream, bool* datadriven = nullptr);

// albedo.tif bands and names in Python's order: kBandNames after the
// data-driven fallback, otherwise the order of run_albedo.
HostRaster<float> albedo_tif_bands(const DeviceRaster<float>& albedo, bool datadriven,
                                   std::vector<std::string>& band_names, cudaStream_t stream);

// Five property bands at 60 m (1830 x 1830 for a full tile), NaN nodata;
// height is at 60 m and albedo has 13 bands at 300 m.
// Python: modules/refocus/processor.py, modules/refl2prop/processor.py
DeviceRaster<float> run_cloud_properties(const Scene& scene, const DeviceRaster<float>& height,
                                         const DeviceRaster<float>& albedo, TrtEngine& engine,
                                         cudaStream_t stream);

}  // namespace cd
