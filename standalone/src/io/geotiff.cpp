// Parallel tile compression and classic TIFF output.
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "cd/stages.hpp"

namespace cd {

namespace {

static_assert(std::endian::native == std::endian::little, "the GeoTIFF writer assumes a little-endian host");

constexpr int kTile = 512;
constexpr int kDeflateLevel = 6;  // GDAL's default ZLEVEL
constexpr unsigned kMaxThreads = 16;

enum : uint16_t { kAscii = 2, kShort = 3, kLong = 4, kDouble = 12 };

size_t type_size(uint16_t t) {
  switch (t) {
    case kAscii: return 1;
    case kShort: return 2;
    case kLong: return 4;
    case kDouble: return 8;
  }
  throw std::logic_error("write_geotiff: unknown TIFF type");
}

struct Entry {
  uint16_t tag;
  uint16_t type;
  uint64_t count;
  std::vector<uint8_t> bytes;  // little-endian values
};

template <class T>
Entry entry(uint16_t tag, uint16_t type, const std::vector<T>& v) {
  Entry e{tag, type, v.size(), std::vector<uint8_t>(v.size() * sizeof(T))};
  if (!v.empty()) std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
  return e;
}

Entry ascii_entry(uint16_t tag, const std::string& s) {
  Entry e{tag, kAscii, s.size() + 1, std::vector<uint8_t>(s.begin(), s.end())};
  e.bytes.push_back(0);
  return e;
}

std::string xml_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    switch (c) {
      case '&': o += "&amp;"; break;
      case '<': o += "&lt;"; break;
      case '>': o += "&gt;"; break;
      case '"': o += "&quot;"; break;
      default: o += c;
    }
  }
  return o;
}

std::string nodata_text(double v) {
  if (std::isnan(v)) return "nan";
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof buf, v);  // shortest round-trip form
  return std::string(buf, r.ptr);
}

template <class T>
std::vector<std::vector<uint8_t>> compress_tiles(const HostRaster<T>& r) {
  const int tx = (r.width + kTile - 1) / kTile, ty = (r.height + kTile - 1) / kTile;
  const size_t per_band = static_cast<size_t>(tx) * ty;
  const size_t n = per_band * r.bands;
  std::vector<std::vector<uint8_t>> out(n);
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;

  auto work = [&] {
    try {
      std::vector<T> tile(static_cast<size_t>(kTile) * kTile);
      const uLong src_bytes = static_cast<uLong>(tile.size() * sizeof(T));
      const uLong bound = compressBound(src_bytes);
      for (size_t i = next++; i < n; i = next++) {
        const size_t b = i / per_band, t = i % per_band;
        const int y0 = static_cast<int>(t / tx) * kTile, x0 = static_cast<int>(t % tx) * kTile;
        const int rows = std::min(kTile, r.height - y0), cols = std::min(kTile, r.width - x0);
        if (rows < kTile || cols < kTile) std::fill(tile.begin(), tile.end(), T{});
        const T* src = r.data.data() + b * r.plane() + static_cast<size_t>(y0) * r.width + x0;
        for (int y = 0; y < rows; ++y)
          std::memcpy(tile.data() + static_cast<size_t>(y) * kTile, src + static_cast<size_t>(y) * r.width,
                      cols * sizeof(T));
        std::vector<uint8_t>& dst = out[i];
        dst.resize(bound);
        uLongf len = bound;
        int rc = compress2(dst.data(), &len, reinterpret_cast<const Bytef*>(tile.data()), src_bytes, kDeflateLevel);
        if (rc != Z_OK) throw std::runtime_error("write_geotiff: zlib compression failed (" + std::to_string(rc) + ")");
        dst.resize(len);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) error = std::current_exception();
      next = n;  // stop the other workers
    }
  };
  const unsigned threads =
      static_cast<unsigned>(std::min<size_t>({n, std::max(1u, std::thread::hardware_concurrency()), kMaxThreads}));
  std::vector<std::jthread> pool;
  for (unsigned k = 1; k < threads; ++k) pool.emplace_back(work);
  work();
  pool.clear();  // joins before inspecting worker errors
  if (error) std::rethrow_exception(error);
  return out;
}

// Written under a per-process temporary name and renamed by close(), so a
// killed run never leaves a truncated file under the final name.
class File {
 public:
  explicit File(const std::string& path)
      : path_(path), tmp_(path + "." + std::to_string(getpid()) + ".tmp"), f_(std::fopen(tmp_.c_str(), "wb")) {
    if (!f_) throw std::runtime_error("write_geotiff: cannot create " + tmp_);
  }
  ~File() {
    if (f_) {
      std::fclose(f_);
      std::remove(tmp_.c_str());
    }
  }
  void write(const void* p, size_t n) {
    if (n && std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("write_geotiff: write failed for " + tmp_);
  }
  void close() {
    const int rc = std::fclose(f_);
    f_ = nullptr;
    if (rc != 0) {
      std::remove(tmp_.c_str());
      throw std::runtime_error("write_geotiff: write failed for " + tmp_);
    }
    std::error_code ec;
    std::filesystem::rename(tmp_, path_, ec);
    if (ec) {
      std::remove(tmp_.c_str());
      throw std::runtime_error("write_geotiff: cannot rename " + tmp_ + " to " + path_ + ": " + ec.message());
    }
  }

 private:
  std::string path_;
  std::string tmp_;
  std::FILE* f_;
};

template <class T>
void write_tiff(const std::string& path, const HostRaster<T>& r, const GeoRef& geo, double nodata,
                const std::vector<std::string>& band_names, uint16_t sample_format) {
  if ((geo.epsg < 32601 || geo.epsg > 32660) && (geo.epsg < 32701 || geo.epsg > 32760))
    throw std::runtime_error("write_geotiff: EPSG:" + std::to_string(geo.epsg) + " is not a WGS 84 UTM zone");
  if (r.bands < 1 || r.bands > 65535 || r.height < 1 || r.width < 1)
    throw std::runtime_error("write_geotiff: bad raster size for " + path);
  if (r.data.size() != static_cast<size_t>(r.bands) * r.plane())
    throw std::runtime_error("write_geotiff: " + path + " holds " + std::to_string(r.data.size()) +
                             " values, expected bands x height x width");
  if (!(r.res_m > 0)) throw std::runtime_error("write_geotiff: res_m must be positive for " + path);
  if (!band_names.empty() && band_names.size() != static_cast<size_t>(r.bands))
    throw std::runtime_error("write_geotiff: " + path + " has " + std::to_string(band_names.size()) +
                             " band names for " + std::to_string(r.bands) + " bands");

  const std::vector<std::vector<uint8_t>> tiles = compress_tiles(r);
  uint64_t tile_bytes = 0;
  for (const auto& t : tiles) tile_bytes += t.size();
  // Classic TIFF only (one tile's outputs are under 70 MB), so every offset
  // must fit in 32 bits. The IFD and its arrays come after the tiles; 16
  // bytes per tile plus 1 MiB bounds them.
  if (tile_bytes + 16 * tiles.size() + (1u << 20) > 0xFFFFFFFFull)
    throw std::runtime_error("write_geotiff: " + path + " would exceed the 4 GiB a classic TIFF can address");

  const uint16_t spp = static_cast<uint16_t>(r.bands);
  const uint16_t bits = static_cast<uint16_t>(8 * sizeof(T));
  std::vector<uint32_t> offsets(tiles.size()), counts(tiles.size());
  uint64_t pos = 8;  // after the header
  for (size_t i = 0; i < tiles.size(); ++i) {
    offsets[i] = static_cast<uint32_t>(pos);
    counts[i] = static_cast<uint32_t>(tiles[i].size());
    pos += tiles[i].size();
  }

  // GeoKeyDirectory: projected CRS by EPSG code (outputs are on the UTM grid of the tile).
  const uint16_t code = static_cast<uint16_t>(geo.epsg);
  const std::vector<uint16_t> geokeys = {1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, code, 3076, 0, 1, 9001};

  std::vector<Entry> e;
  e.push_back(entry<uint32_t>(256, kLong, {static_cast<uint32_t>(r.width)}));
  e.push_back(entry<uint32_t>(257, kLong, {static_cast<uint32_t>(r.height)}));
  e.push_back(entry<uint16_t>(258, kShort, std::vector<uint16_t>(spp, bits)));
  e.push_back(entry<uint16_t>(259, kShort, {8}));                     // Adobe deflate
  e.push_back(entry<uint16_t>(262, kShort, {1}));                     // BlackIsZero
  e.push_back(entry<uint16_t>(277, kShort, {spp}));
  e.push_back(entry<uint16_t>(284, kShort, {uint16_t(spp > 1 ? 2 : 1)}));  // band-sequential
  e.push_back(entry<uint16_t>(322, kShort, {kTile}));
  e.push_back(entry<uint16_t>(323, kShort, {kTile}));
  e.push_back(entry<uint32_t>(324, kLong, offsets));
  e.push_back(entry<uint32_t>(325, kLong, counts));
  if (spp > 1) e.push_back(entry<uint16_t>(338, kShort, std::vector<uint16_t>(spp - 1, 0)));  // unspecified
  e.push_back(entry<uint16_t>(339, kShort, std::vector<uint16_t>(spp, sample_format)));
  e.push_back(entry<double>(33550, kDouble, {r.res_m, r.res_m, 0.0}));
  e.push_back(entry<double>(33922, kDouble, {0.0, 0.0, 0.0, geo.x0, geo.y0, 0.0}));
  e.push_back(entry<uint16_t>(34735, kShort, geokeys));
  if (!band_names.empty()) {
    std::string md = "<GDALMetadata>\n";
    for (size_t b = 0; b < band_names.size(); ++b)
      md += "  <Item name=\"DESCRIPTION\" sample=\"" + std::to_string(b) + "\" role=\"description\">" +
            xml_escape(band_names[b]) + "</Item>\n";
    md += "</GDALMetadata>";
    e.push_back(ascii_entry(42112, md));
  }
  e.push_back(ascii_entry(42113, nodata_text(nodata)));

  // IFD after the tile data, then the values that do not fit in an entry.
  const size_t entry_size = 12, inline_max = 4;
  const uint64_t ifd_offset = (pos + 7) & ~uint64_t{7};
  const uint64_t ifd_size = 2 + e.size() * entry_size + 4;
  std::vector<uint8_t> ifd;
  std::vector<uint8_t> extra;
  auto put = [](std::vector<uint8_t>& v, uint64_t x, int n) {
    for (int k = 0; k < n; ++k) v.push_back(static_cast<uint8_t>(x >> (8 * k)));
  };
  put(ifd, e.size(), 2);
  for (const Entry& en : e) {
    if (en.bytes.size() != en.count * type_size(en.type))
      throw std::logic_error("write_geotiff: TIFF entry size mismatch");
    put(ifd, en.tag, 2);
    put(ifd, en.type, 2);
    put(ifd, en.count, 4);
    if (en.bytes.size() <= inline_max) {
      std::vector<uint8_t> v = en.bytes;
      v.resize(inline_max, 0);
      ifd.insert(ifd.end(), v.begin(), v.end());
    } else {
      if (extra.size() % 2) extra.push_back(0);  // word alignment
      put(ifd, ifd_offset + ifd_size + extra.size(), 4);
      extra.insert(extra.end(), en.bytes.begin(), en.bytes.end());
    }
  }
  put(ifd, 0, 4);  // no next IFD

  std::vector<uint8_t> header = {'I', 'I', 42, 0};
  put(header, ifd_offset, 4);
  File f(path);
  f.write(header.data(), header.size());
  for (const auto& t : tiles) f.write(t.data(), t.size());
  static const uint8_t zeros[8] = {};
  f.write(zeros, ifd_offset - pos);
  f.write(ifd.data(), ifd.size());
  f.write(extra.data(), extra.size());
  f.close();
}

}  // namespace

void write_geotiff(const std::string& path, const HostRaster<float>& r, const GeoRef& geo, float nodata,
                   const std::vector<std::string>& band_names) {
  write_tiff(path, r, geo, nodata, band_names, 3);  // IEEE float
}

void write_geotiff(const std::string& path, const HostRaster<uint8_t>& r, const GeoRef& geo, uint8_t nodata,
                   const std::vector<std::string>& band_names) {
  write_tiff(path, r, geo, nodata, band_names, 1);  // unsigned integer
}

}  // namespace cd
