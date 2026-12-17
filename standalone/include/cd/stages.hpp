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

}  // namespace cd
