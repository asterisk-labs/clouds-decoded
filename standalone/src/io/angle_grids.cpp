// Angle grids of MTD_TL.xml and UTM to WGS 84 for many points.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/scene.hpp"
#include "io_internal.hpp"
#include "xml.hpp"

namespace cd {

namespace {

namespace fs = std::filesystem;
using io::XmlNode;
using Feature = std::array<int, 2>;  // (row, col) of the nearest unmasked cell

// Sentinel2Scene._get_granule_directory.
std::string tile_metadata_path(const std::string& safe_dir) {
  const fs::path base = fs::path(safe_dir) / "GRANULE";
  std::vector<fs::path> dirs;
  for (const auto& e : fs::directory_iterator(base))
    if (e.is_directory() && e.path().filename().string().rfind('.', 0) != 0) dirs.push_back(e.path());
  if (dirs.size() != 1)
    throw std::runtime_error("angle grids: expected one granule directory in " + base.string() + ", found " +
                             std::to_string(dirs.size()));
  return (dirs[0] / "MTD_TL.xml").string();
}

// <tag>/Values_List/VALUES rows of whitespace separated numbers, "NaN" allowed.
std::vector<double> parse_grid(const XmlNode& parent, const char* tag, const std::string& file, int& rows,
                               int& cols) {
  const XmlNode* angle = parent.child(tag);
  const XmlNode* list = angle ? angle->child("Values_List") : nullptr;
  if (!list) throw std::runtime_error("angle grids: " + parent.name + "/" + tag + "/Values_List not found in " + file);
  std::vector<double> v;
  rows = 0;
  cols = -1;
  for (const XmlNode* row : list->children_named("VALUES")) {
    std::istringstream in(row->text);
    std::string tok;
    int n = 0;
    while (in >> tok) {
      v.push_back(tok == "NaN" ? std::numeric_limits<double>::quiet_NaN() : io::xml_to_double(tok, file + " VALUES"));
      ++n;
    }
    if (cols >= 0 && n != cols) throw std::runtime_error("angle grids: ragged " + parent.name + " grid in " + file);
    cols = n;
    ++rows;
  }
  return v;
}

// _VoronoiFT of scipy's ni_morphology.c on one line along axis d; coor holds
// the coordinate of the line on the other axis and f its current features.
void voronoi_line(std::vector<Feature>& f, int d, const Feature& coor, std::vector<int>& g) {
  const int n = static_cast<int>(f.size());
  const int o = 1 - d;
  auto off2 = [&](int i) {
    const double t = f[i][o] - coor[o];
    return t * t;
  };
  int l = -1;
  for (int i = 0; i < n; ++i) {
    if (f[i][0] < 0) continue;
    const double fd = f[i][d], wR = off2(i);
    while (l >= 1) {
      const int i1 = g[l], i2 = g[l - 1];
      const double f1 = f[i1][d];
      const double a = f1 - f[i2][d], b = fd - f1, c = a + b;
      if (c * off2(i1) - b * off2(i2) - a * wR - a * b * c <= 0.0) break;
      --l;
    }
    g[++l] = i;
  }
  if (l < 0) return;
  const int maxl = l;
  const std::vector<Feature> in = f;
  auto dist2 = [&](int k, int i) {
    double s = 0.0;
    for (int j = 0; j < 2; ++j) {
      const double t = j == d ? in[k][j] - i : in[k][j] - coor[j];
      s += t * t;
    }
    return s;
  };
  l = 0;
  for (int i = 0; i < n; ++i) {
    double d1 = dist2(g[l], i);
    while (l < maxl) {
      const double d2 = dist2(g[l + 1], i);
      if (d1 <= d2) break;
      d1 = d2;
      ++l;
    }
    f[i] = in[g[l]];
  }
}

// Sentinel2Scene._fill_nan_nearest: distance_transform_edt(isnan(grid),
// return_indices=True), i.e. NI_EuclideanFeatureTransform in two dimensions.
void fill_nan_nearest(std::vector<double>& grid, int rows, int cols) {
  bool any_nan = false;
  for (double v : grid) any_nan = any_nan || std::isnan(v);
  if (!any_nan) return;
  std::vector<Feature> ft(grid.size(), Feature{0, 0});
  std::vector<int> g(std::max(rows, cols));
  std::vector<Feature> line;
  for (int c = 0; c < cols; ++c) {
    line.resize(rows);
    for (int r = 0; r < rows; ++r)
      line[r] = std::isnan(grid[static_cast<size_t>(r) * cols + c]) ? Feature{-1, 0} : Feature{r, c};
    voronoi_line(line, 0, Feature{0, c}, g);
    for (int r = 0; r < rows; ++r) ft[static_cast<size_t>(r) * cols + c] = line[r];
  }
  for (int r = 0; r < rows; ++r) {
    line.assign(ft.begin() + static_cast<size_t>(r) * cols, ft.begin() + static_cast<size_t>(r + 1) * cols);
    voronoi_line(line, 1, Feature{r, 0}, g);
    std::copy(line.begin(), line.end(), ft.begin() + static_cast<size_t>(r) * cols);
  }
  const std::vector<double> src = grid;
  for (size_t i = 0; i < grid.size(); ++i) grid[i] = src[static_cast<size_t>(ft[i][0]) * cols + ft[i][1]];
}

}  // namespace

AngleGrids read_angle_grids(const std::string& safe_dir) {
  const std::string file = tile_metadata_path(safe_dir);
  const XmlNode root = io::read_xml_file(file);
  AngleGrids a;
  const XmlNode* sun = root.find("Sun_Angles_Grid");
  if (!sun) throw std::runtime_error("angle grids: Sun_Angles_Grid not found in " + file);
  int rows = 0, cols = 0;
  a.sun_zenith = parse_grid(*sun, "Zenith", file, a.rows, a.cols);
  a.sun_azimuth = parse_grid(*sun, "Azimuth", file, rows, cols);
  if (rows != a.rows || cols != a.cols || a.rows < 2 || a.cols < 2)
    throw std::runtime_error("angle grids: unexpected Sun_Angles_Grid shape in " + file);

  // np.nanmean over the stacked grids: sum of the non-NaN values, divided by their count.
  const size_t n = static_cast<size_t>(a.rows) * a.cols;
  std::vector<double> sum_z(n, 0.0), sum_a(n, 0.0);
  std::vector<int> cnt_z(n, 0), cnt_a(n, 0);
  const std::vector<const XmlNode*> views = root.find_all("Viewing_Incidence_Angles_Grids");
  if (views.empty()) throw std::runtime_error("angle grids: no Viewing_Incidence_Angles_Grids in " + file);
  for (const XmlNode* v : views) {
    const std::vector<double> z = parse_grid(*v, "Zenith", file, rows, cols);
    const std::vector<double> az = parse_grid(*v, "Azimuth", file, rows, cols);
    if (rows != a.rows || cols != a.cols || z.size() != n || az.size() != n)
      throw std::runtime_error("angle grids: viewing and sun grid shapes differ in " + file);
    for (size_t i = 0; i < n; ++i) {
      if (!std::isnan(z[i])) {
        sum_z[i] += z[i];
        ++cnt_z[i];
      }
      if (!std::isnan(az[i])) {
        sum_a[i] += az[i];
        ++cnt_a[i];
      }
    }
  }
  const auto none = [](const std::vector<int>& c) { return std::all_of(c.begin(), c.end(), [](int k) { return k == 0; }); };
  if (none(cnt_z) || none(cnt_a)) throw std::runtime_error("angle grids: every viewing angle is NaN in " + file);
  a.view_zenith.resize(n);
  a.view_azimuth.resize(n);
  for (size_t i = 0; i < n; ++i) {
    a.view_zenith[i] = sum_z[i] / static_cast<double>(cnt_z[i]);  // 0 / 0 is NaN, as nanmean of an empty slice
    a.view_azimuth[i] = sum_a[i] / static_cast<double>(cnt_a[i]);
  }
  fill_nan_nearest(a.view_zenith, a.rows, a.cols);
  fill_nan_nearest(a.view_azimuth, a.rows, a.cols);
  return a;
}

void utm_to_lat_lon(int epsg, const double* x, const double* y, size_t n, double* lat_deg, double* lon_deg) {
  for (size_t i = 0; i < n; ++i) io::utm_to_wgs84(epsg, x[i], y[i], lat_deg[i], lon_deg[i]);
}

}  // namespace cd
