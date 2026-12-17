// Sentinel-2 L1C bands and metadata in device memory.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "cd/common.hpp"

namespace cd {

// Band order of clouds_decoded.constants.BANDS.
inline constexpr std::array<const char*, 13> kBandNames = {
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12"};

// Python's sorted(scene.bands) order in albedo.tif.
inline constexpr std::array<const char*, 13> kAlbedoBandNames = {
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B09", "B10", "B11", "B12", "B8A"};

// Native pixel size in metres.
int band_resolution(const std::string& name);

struct Band {
  std::string name;
  int res_m = 0;
  int height = 0;
  int width = 0;
  DeviceBuffer<uint16_t> dn;        // raw digital numbers, row-major
  DeviceBuffer<uint8_t> detector;   // detector id per pixel (MSK_DETFOO), same grid as dn
  float add_offset = 0.0f;          // RADIO_ADD_OFFSET, e.g. -1000; 0 for old products
};

struct Scene {
  std::string safe_dir;
  std::string product_uri;
  std::string orbit_type;
  std::string sensing_time;
  GeoRef geo;                       // upper-left corner of the tile
  float quantification = 10000.0f;  // QUANTIFICATION_VALUE

  // Same definitions and units as the Python Sentinel2Scene attributes.
  double sun_zenith = 0.0;     // degrees
  double sun_azimuth = 0.0;    // degrees
  double view_zenith = 0.0;    // degrees, mean over bands
  double view_azimuth = 0.0;   // degrees, circular mean over bands
  double image_azimuth = 0.0;  // RADIANS, along-track direction from the B02 footprint
  double latitude = 0.0;
  double longitude = 0.0;

  std::vector<Band> bands;  // all 13, in kBandNames order

  const Band& band(const std::string& name) const;
};

// Sun and viewing angle grids of MTD_TL.xml in degrees, row-major. The view
// grids are the nanmean over every band and detector grid, with empty cells
// taken from the nearest cell as scipy's distance_transform_edt picks it.
// Python: Sentinel2Scene._get_sun_angle_grids, _get_view_angle_grids
struct AngleGrids {
  int rows = 0;
  int cols = 0;
  std::vector<double> sun_zenith, sun_azimuth, view_zenith, view_azimuth;
};
AngleGrids read_angle_grids(const std::string& safe_dir);

// datetime.timetuple().tm_yday of "YYYY-MM-DD..."; 0 when the text is not a
// valid date, as for Python's sensing time None.
int day_of_year(std::string_view iso);

// pyproj from WGS 84 / UTM (EPSG 326zz, 327zz) to latitude and longitude in degrees.
void utm_to_lat_lon(int epsg, const double* x, const double* y, size_t n, double* lat_deg, double* lon_deg);

}  // namespace cd
