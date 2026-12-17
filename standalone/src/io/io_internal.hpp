// Pieces of the .SAFE reader shared between translation units of cd_io.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace cd::io {

// Python Sentinel2Scene._get_orbit_image_angle on a detector footprint
// raster (device memory, row-major h x w): drops all-zero rows and columns,
// finds the first detector transition and returns its along-track angle in
// radians (0.0 when there is none).
double orbit_image_angle(const uint8_t* d_footprint, int height, int width, cudaStream_t stream);

// Inverse of WGS 84 / UTM (EPSG 326zz north, 327zz south) with the
// Poder/Engsager series PROJ uses by default. Degrees out.
void utm_to_wgs84(int epsg, double x, double y, double& lat_deg, double& lon_deg);

}  // namespace cd::io
