// Read Sentinel-2 SAFE metadata and decode bands and detector maps on the GPU.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cd/numpy_sum.hpp"
#include "cd/stages.hpp"
#include "io_internal.hpp"
#include "jp2_gpu.hpp"
#include "xml.hpp"

namespace cd {

namespace {

namespace fs = std::filesystem;
using io::XmlNode;

fs::path granule_dir(const fs::path& safe) {
  const fs::path base = safe / "GRANULE";
  std::vector<fs::path> dirs;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(base, ec))
    if (e.is_directory() && e.path().filename().string().rfind('.', 0) != 0) dirs.push_back(e.path());
  if (ec) throw std::runtime_error("read_safe: cannot list " + base.string() + ": " + ec.message());
  if (dirs.size() != 1)
    throw std::runtime_error("read_safe: expected one granule directory in " + base.string() + ", found " +
                             std::to_string(dirs.size()));
  return dirs[0];
}

fs::path find_single(const fs::path& dir, const std::string& suffix) {
  std::vector<fs::path> hits;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const std::string name = e.path().filename().string();
    if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
      hits.push_back(e.path());
  }
  if (ec) throw std::runtime_error("read_safe: cannot list " + dir.string() + ": " + ec.message());
  if (hits.empty()) throw std::runtime_error("read_safe: no match for '*" + suffix + "' in " + dir.string());
  if (hits.size() > 1) throw std::runtime_error("read_safe: several matches for '*" + suffix + "' in " + dir.string());
  return hits[0];
}

fs::path find_footprint(const fs::path& qi_data, const std::string& band) {
  try {
    return find_single(qi_data, "DETFOO_" + band + ".jp2");
  } catch (const std::runtime_error&) {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(qi_data, ec)) {
      const std::string name = e.path().filename().string();
      if (name.find("DETFOO") != std::string::npos && e.path().extension() == ".gml")
        throw std::runtime_error("read_safe: " + qi_data.string() + " has GML detector footprints (" + name +
                                 "): products before processing baseline 04.00 are not supported");
    }
    throw;
  }
}

const XmlNode& need(const XmlNode* n, const char* tag, const std::string& file) {
  if (!n) throw std::runtime_error("read_safe: " + std::string(tag) + " not found in " + file);
  return *n;
}

const XmlNode& need_child(const XmlNode& parent, const char* tag, const std::string& file) {
  const XmlNode* c = parent.child(tag);
  if (!c) throw std::runtime_error("read_safe: " + parent.name + "/" + tag + " not found in " + file);
  return *c;
}

double child_number(const XmlNode& parent, const char* tag, const std::string& file) {
  return io::xml_to_double(need_child(parent, tag, file).text, file + " " + tag);
}

// The whole text as a decimal int, so "3.2644e4" and "1e300" are rejected.
std::optional<int> parse_int(std::string_view s) {
  constexpr std::string_view ws = " \t\r\n";
  s.remove_prefix(std::min(s.find_first_not_of(ws), s.size()));
  s.remove_suffix(s.size() - std::min(s.find_last_not_of(ws) + 1, s.size()));
  int v = 0;
  const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  if (r.ec != std::errc() || r.ptr != s.data() + s.size()) return std::nullopt;
  return v;
}

constexpr int kMaxGridSize = 100000;  // a 10 m tile is 10980 pixels

int child_size(const XmlNode& parent, const char* tag, const std::string& file) {
  const std::string& text = need_child(parent, tag, file).text;
  const std::optional<int> v = parse_int(text);
  if (!v || *v < 1 || *v > kMaxGridSize)
    throw std::runtime_error("read_safe: " + std::string(tag) + " '" + text + "' is not an integer in 1.." +
                             std::to_string(kMaxGridSize) + " in " + file);
  return *v;
}

// Python str(datetime.fromisoformat(text.rstrip('Z'))) for the
// "YYYY-MM-DDTHH:MM:SS[.f...]" values of the metadata; other forms are
// returned unchanged.
std::string python_datetime_str(std::string t) {
  while (!t.empty() && t.back() == 'Z') t.pop_back();
  if (t.size() < 19 || t[10] != 'T') return t;
  std::string out = t.substr(0, 10) + " " + t.substr(11, 8);
  if (t.size() > 19 && t[19] == '.') {
    std::string frac = t.substr(20);
    if (frac.empty() || frac.find_first_not_of("0123456789") != std::string::npos) return t;
    frac.resize(6, '0');
    if (frac != "000000") out += "." + frac;
  } else if (t.size() != 19) {
    return t;
  }
  return out;
}

}  // namespace

int day_of_year(std::string_view t) {
  int y = 0, m = 0, d = 0;
  const auto num = [&](size_t pos, size_t len, int& v) {
    return std::from_chars(t.data() + pos, t.data() + pos + len, v).ptr == t.data() + pos + len;
  };
  if (t.size() < 10 || t[4] != '-' || t[7] != '-' || !num(0, 4, y) || !num(5, 2, m) || !num(8, 2, d)) return 0;
  static constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
  if (y < 1 || m < 1 || m > 12 || d < 1 || d > kDays[m - 1] + (leap && m == 2)) return 0;
  int before = 0;
  for (int k = 0; k < m - 1; ++k) before += kDays[k];
  return before + d + (leap && m > 2);
}

namespace {

struct TileMeta {
  double sun_zenith = 0, sun_azimuth = 0, view_zenith = 0, view_azimuth = 0;
  int epsg = 0;
  double ulx = 0, uly = 0, xdim = 0, ydim = 0;
  int nrows10 = 0, ncols10 = 0;
  std::string sensing_time;
  bool has_sensing_time = false;
};

TileMeta read_tile_metadata(const fs::path& path) {
  const std::string file = path.string();
  const XmlNode root = io::read_xml_file(file);
  TileMeta m;

  const XmlNode& sun = need(root.find("Mean_Sun_Angle"), "Mean_Sun_Angle", file);
  m.sun_zenith = child_number(sun, "ZENITH_ANGLE", file);
  m.sun_azimuth = child_number(sun, "AZIMUTH_ANGLE", file);

  // Python _get_view_angle: mean zenith and circular mean azimuth over the
  // per-band means, with numpy's summation order.
  const XmlNode& lst = need(root.find("Mean_Viewing_Incidence_Angle_List"), "Mean_Viewing_Incidence_Angle_List", file);
  std::vector<double> zen, sin_az, cos_az;
  for (const XmlNode* a : lst.children_named("Mean_Viewing_Incidence_Angle")) {
    zen.push_back(child_number(*a, "ZENITH_ANGLE", file));
    const double az = child_number(*a, "AZIMUTH_ANGLE", file) * (std::numbers::pi / 180.0);  // np.deg2rad
    sin_az.push_back(std::sin(az));
    cos_az.push_back(std::cos(az));
  }
  if (!zen.empty()) {
    m.view_zenith = numpy_pairwise_sum(zen.data(), zen.size()) / static_cast<double>(zen.size());
    double az = std::atan2(numpy_pairwise_sum(sin_az.data(), sin_az.size()),
                           numpy_pairwise_sum(cos_az.data(), cos_az.size())) *
                (180.0 / std::numbers::pi);  // np.rad2deg
    m.view_azimuth = std::fmod(az + 360, 360.0);  // Python %, operands positive here
  }

  // CRS and the 10 m grid (Python takes them from the B02 file with rasterio).
  const XmlNode& geocoding = need(root.find("Tile_Geocoding"), "Tile_Geocoding", file);
  const std::string code = need(geocoding.child("HORIZONTAL_CS_CODE"), "HORIZONTAL_CS_CODE", file).text;
  const std::optional<int> epsg =
      code.starts_with("EPSG:") ? parse_int(std::string_view(code).substr(5)) : std::nullopt;
  if (!epsg) throw std::runtime_error("read_safe: unexpected HORIZONTAL_CS_CODE " + code + " in " + file);
  m.epsg = *epsg;
  bool found_geo = false, found_size = false;
  for (const XmlNode* g : geocoding.children_named("Geoposition")) {
    const std::string* res = g->attr("resolution");
    if (res && *res == "10") {
      m.ulx = child_number(*g, "ULX", file);
      m.uly = child_number(*g, "ULY", file);
      m.xdim = child_number(*g, "XDIM", file);
      m.ydim = child_number(*g, "YDIM", file);
      found_geo = true;
    }
  }
  for (const XmlNode* g : geocoding.children_named("Size")) {
    const std::string* res = g->attr("resolution");
    if (res && *res == "10") {
      m.nrows10 = child_size(*g, "NROWS", file);
      m.ncols10 = child_size(*g, "NCOLS", file);
      found_size = true;
    }
  }
  if (!found_geo || !found_size)
    throw std::runtime_error("read_safe: no 10 m Geoposition/Size in Tile_Geocoding of " + file);

  if (const XmlNode* st = root.find("SENSING_TIME")) {
    m.sensing_time = python_datetime_str(st->text);
    m.has_sensing_time = true;
  }
  return m;
}

struct ProductMeta {
  std::string product_uri, orbit_type, datatake_start;
  float quantification = 10000.0f;
  float offsets[kBandNames.size()] = {};
};

ProductMeta read_product_metadata(const fs::path& path) {
  const std::string file = path.string();
  const XmlNode root = io::read_xml_file(file);
  ProductMeta m;
  m.orbit_type = need(root.find("SENSING_ORBIT_DIRECTION"), "SENSING_ORBIT_DIRECTION", file).text;
  if (const XmlNode* n = root.find("PRODUCT_URI")) m.product_uri = n->text;
  // Python _get_radiometric_params: any error falls back to the defaults.
  try {
    float q = 10000.0f;
    if (const XmlNode* n = root.find("QUANTIFICATION_VALUE"))
      q = static_cast<float>(io::xml_to_double(n->text, file + " QUANTIFICATION_VALUE"));
    float off[kBandNames.size()] = {};
    for (const XmlNode* n : root.find_all("RADIO_ADD_OFFSET")) {
      const std::string* id = n->attr("band_id");
      if (!id) continue;
      const double idx = io::xml_to_double(*id, file + " band_id");
      if (idx != std::floor(idx))
        throw std::runtime_error("read_safe: band_id " + *id + " is not an integer in " + file);
      if (idx >= 0 && idx < static_cast<double>(kBandNames.size()))
        off[static_cast<size_t>(idx)] = static_cast<float>(io::xml_to_double(n->text, file + " RADIO_ADD_OFFSET"));
    }
    m.quantification = q;
    std::copy(std::begin(off), std::end(off), std::begin(m.offsets));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "read_safe: could not read radiometric parameters (%s), using defaults\n", e.what());
  }
  if (const XmlNode* n = root.find("DATATAKE_SENSING_START")) m.datatake_start = n->text;
  return m;
}

}  // namespace

Scene read_safe(const std::string& safe_dir, cudaStream_t stream) {
  const fs::path safe(safe_dir);
  if (!fs::is_directory(safe)) throw std::runtime_error("read_safe: not a directory: " + safe_dir);
  const fs::path granule = granule_dir(safe);
  const fs::path img_data = granule / "IMG_DATA";
  const fs::path qi_data = granule / "QI_DATA";

  // File lists first, so a malformed product fails before any GPU work.
  std::vector<std::string> paths;
  for (const char* b : kBandNames) paths.push_back(find_single(img_data, std::string(b) + ".jp2").string());
  for (const char* b : kBandNames) paths.push_back(find_footprint(qi_data, b).string());

  const TileMeta tile = read_tile_metadata(granule / "MTD_TL.xml");
  const ProductMeta prod = read_product_metadata(safe / "MTD_MSIL1C.xml");

  Scene s;
  s.safe_dir = safe_dir;
  s.product_uri = prod.product_uri;
  s.orbit_type = prod.orbit_type;
  // Python falls back to the product time when the tile time does not parse.
  const bool tile_time = tile.has_sensing_time && day_of_year(tile.sensing_time) != 0;
  s.sensing_time = tile_time ? tile.sensing_time : python_datetime_str(prod.datatake_start);
  s.geo.epsg = tile.epsg;
  s.geo.x0 = tile.ulx;
  s.geo.y0 = tile.uly;
  s.quantification = prod.quantification;
  s.sun_zenith = tile.sun_zenith;
  s.sun_azimuth = tile.sun_azimuth;
  s.view_zenith = tile.view_zenith;
  s.view_azimuth = tile.view_azimuth;

  // Python _calculate_center_coords: transform * (width / 2, height / 2) of
  // the B02 grid, then pyproj to EPSG:4326.
  const double cx = tile.ncols10 / 2.0, cy = tile.nrows10 / 2.0;
  const double px = cx * tile.xdim + cy * 0.0 + tile.ulx;
  const double py = cx * 0.0 + cy * tile.ydim + tile.uly;
  io::utm_to_wgs84(tile.epsg, px, py, s.latitude, s.longitude);

  io::Jp2Decoder decoder;
  const std::vector<io::Jp2Info> info = decoder.open(paths);
  const size_t nb = kBandNames.size();
  std::vector<void*> dst(paths.size());
  s.bands.resize(nb);
  for (size_t i = 0; i < nb; ++i) {
    Band& b = s.bands[i];
    b.name = kBandNames[i];
    b.res_m = band_resolution(b.name);
    b.add_offset = prod.offsets[i];
    const io::Jp2Info& bi = info[i];
    const io::Jp2Info& di = info[nb + i];
    if (bi.bytes_per_sample != 2) throw std::runtime_error("read_safe: expected 16-bit samples in " + paths[i]);
    if (di.bytes_per_sample != 1) throw std::runtime_error("read_safe: expected 8-bit samples in " + paths[nb + i]);
    if (di.height != bi.height || di.width != bi.width)
      throw std::runtime_error("read_safe: " + paths[nb + i] + " (" + std::to_string(di.height) + "x" +
                               std::to_string(di.width) + ") is not on the grid of " + paths[i]);
    const double expected_width = tile.ncols10 * tile.xdim / b.res_m;
    const double expected_height = tile.nrows10 * -tile.ydim / b.res_m;
    if (bi.width != static_cast<int>(std::lround(expected_width)) ||
        bi.height != static_cast<int>(std::lround(expected_height)))
      throw std::runtime_error("read_safe: " + paths[i] + " has a " + std::to_string(bi.height) + "x" +
                               std::to_string(bi.width) + " grid, expected the " + std::to_string(b.res_m) +
                               " m tile geocoding grid");
    b.height = bi.height;
    b.width = bi.width;
    b.dn.resize(static_cast<size_t>(b.height) * b.width);
    b.detector.resize(static_cast<size_t>(b.height) * b.width);
    dst[i] = b.dn.data();
    dst[nb + i] = b.detector.data();
  }
  decoder.decode(dst, stream);

  const Band& b02 = s.bands[1];
  s.image_azimuth = io::orbit_image_angle(b02.detector.data(), b02.height, b02.width, stream);
  return s;
}

}  // namespace cd
