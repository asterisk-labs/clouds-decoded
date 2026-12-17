// Compare SAFE decoding with golden arrays and write reference GeoTIFFs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/npy.hpp"
#include "cd/scene.hpp"
#include "cd/stages.hpp"
#include "jp2_gpu.hpp"

namespace {

std::map<std::string, std::string> read_meta(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("test_io: cannot open " + path);
  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(f, line)) {
    auto sp = line.find(' ');
    if (sp != std::string::npos) kv[line.substr(0, sp)] = line.substr(sp + 1);
  }
  return kv;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int failures = 0;

template <class T>
void compare_raster(const char* what, const std::string& band, const cd::DeviceBuffer<T>& got, int h, int w,
                    const std::string& npy_path) {
  cd::NpyArray ref = cd::load_npy(npy_path);
  if (ref.shape.size() != 2 || ref.bytes.size() != ref.count() * sizeof(T)) {
    std::printf("  %s %s: unexpected reference %s\n", what, band.c_str(), npy_path.c_str());
    ++failures;
    return;
  }
  if (static_cast<int>(ref.shape[0]) != h || static_cast<int>(ref.shape[1]) != w) {
    std::printf("  %s %s: shape %dx%d, reference %zux%zu\n", what, band.c_str(), h, w, ref.shape[0], ref.shape[1]);
    ++failures;
    return;
  }
  std::vector<T> ours = got.download();
  size_t diff = 0;
  const T* r = ref.as<T>();
  for (size_t i = 0; i < ours.size(); ++i) diff += ours[i] != r[i];
  std::printf("  %-8s %s %5d x %5d  %s\n", what, band.c_str(), h, w,
              diff == 0 ? "bit-exact" : ("DIFFERENT pixels: " + std::to_string(diff)).c_str());
  if (diff) ++failures;
}

void compare_number(const char* field, double ours, const std::string& ref_text, double rel_tol) {
  const double ref = std::stod(ref_text);
  const double d = ours - ref;
  const bool ok = ours == ref || std::fabs(d) <= rel_tol * std::max(1.0, std::fabs(ref));
  std::printf("  %-22s %-24.17g %-24.17g diff %-10.3g %s\n", field, ours, ref, d, ours == ref ? "exact" : ok ? "ok" : "MISMATCH");
  if (!ok) ++failures;
}

void compare_text(const char* field, const std::string& ours, const std::string& ref) {
  std::printf("  %-22s %s | %s  %s\n", field, ours.c_str(), ref.c_str(), ours == ref ? "exact" : "MISMATCH");
  if (ours != ref) ++failures;
}

template <class T>
cd::HostRaster<T> host_raster(const cd::NpyArray& a, double res) {
  cd::HostRaster<T> r;
  if (a.bytes.size() != a.count() * sizeof(T)) throw std::runtime_error("test_io: unexpected dtype " + a.dtype);
  if (a.shape.size() == 2) {
    r.bands = 1;
    r.height = static_cast<int>(a.shape[0]);
    r.width = static_cast<int>(a.shape[1]);
  } else if (a.shape.size() == 3) {
    r.bands = static_cast<int>(a.shape[0]);
    r.height = static_cast<int>(a.shape[1]);
    r.width = static_cast<int>(a.shape[2]);
  } else {
    throw std::runtime_error("test_io: unexpected rank");
  }
  r.res_m = res;
  r.data.assign(a.as<T>(), a.as<T>() + a.count());
  return r;
}

// Decode-only timings for several nvImageCodec settings.
void bench(const cd::Scene& s, cudaStream_t stream, bool full) {
  namespace fs = std::filesystem;
  std::vector<std::string> bands, masks;
  for (const char* b : cd::kBandNames) {
    for (const auto& e : fs::recursive_directory_iterator(s.safe_dir + "/GRANULE")) {
      const std::string n = e.path().filename().string(), suffix = std::string(b) + ".jp2";
      if (n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
        if (n.rfind("MSK_DETFOO_", 0) == 0) masks.push_back(e.path().string());
        else if (n.rfind("MSK_", 0) != 0) bands.push_back(e.path().string());
      }
    }
  }
  std::vector<void*> band_dst, mask_dst;
  for (const cd::Band& b : s.bands) {
    band_dst.push_back(const_cast<uint16_t*>(b.dn.data()));
    mask_dst.push_back(const_cast<uint8_t*>(b.detector.data()));
  }
  std::vector<std::string> all = bands;
  all.insert(all.end(), masks.begin(), masks.end());
  std::vector<void*> all_dst = band_dst;
  all_dst.insert(all_dst.end(), mask_dst.begin(), mask_dst.end());

  {
    std::printf("\nfresh decoder, all 26 files, three batches (seconds)\n");
    auto t0 = std::chrono::steady_clock::now();
    cd::io::Jp2Decoder d;
    for (int r = 0; r < 3; ++r) {
      d.open(all);
      d.decode(all_dst, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      std::printf("  batch %d: %.3f s\n", r, seconds_since(t0));
      t0 = std::chrono::steady_clock::now();
    }
  }
  {
    std::printf("\nper-file decode, one at a time (seconds, best of 2)\n");
    cd::io::Jp2Decoder d({1, 0, 0, true});
    for (size_t i = 0; i < all.size(); ++i) {
      double best = 1e9;
      for (int rep = 0; rep < 2; ++rep) {
        d.open({all[i]});
        auto t0 = std::chrono::steady_clock::now();
        d.decode({all_dst[i]}, stream);
        CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        best = std::min(best, seconds_since(t0));
      }
      std::printf("  %-40s %9.1f KB  %6.3f\n", fs::path(all[i]).filename().c_str(),
                  static_cast<double>(fs::file_size(all[i])) / 1024, best);
    }
    std::fflush(stdout);
  }

  {
    // Pooled versus CUDA default allocations, fresh decoder each time as in
    // read_safe, interleaved because the GPU is shared.
    const int rounds = 5;
    std::vector<double> t[2];
    size_t free_before = 0, free_after = 0, total = 0;
    CD_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    for (int r = 0; r < rounds; ++r)
      for (int k = 0; k < 2; ++k) {
        cd::io::Jp2Options o;
        o.pooled_memory = k == 0;
        auto t0 = std::chrono::steady_clock::now();
        cd::io::Jp2Decoder dec(o);
        dec.open(all);
        dec.decode(all_dst, stream);
        CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        t[k].push_back(seconds_since(t0));
      }
    CD_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    std::printf("new decoder + 26 files, %d interleaved rounds (seconds); free device memory %+.1f MB after the %d "
                "decoders\n",
                rounds, (static_cast<double>(free_after) - static_cast<double>(free_before)) / 1e6, 2 * rounds);
    for (int k = 0; k < 2; ++k) {
      std::printf("  %-22s", k == 0 ? "pooled memory" : "CUDA default memory");
      for (double v : t[k]) std::printf(" %6.3f", v);
      std::printf("   min %.3f\n", *std::min_element(t[k].begin(), t[k].end()));
    }
    std::fflush(stdout);
  }

  if (!full) return;
  // Configurations are interleaved and repeated: the GPU is shared, so the
  // minimum over the rounds is the useful number.
  struct Config {
    int threads, tiles, streams;
    bool largest_first;
  };
  const std::vector<Config> configs = {{4, 0, 0, false}, {4, 0, 0, true},  {2, 0, 0, true},  {6, 0, 0, true},
                                       {8, 0, 0, true},  {12, 0, 0, true}, {4, 16, 0, true}, {8, 16, 0, true},
                                       {4, 0, 4, true}};
  // A fresh decoder each time, as read_safe does (creation included).
  const int rounds = 4;
  std::vector<std::vector<double>> t(configs.size());
  for (int r = 0; r < rounds; ++r)
    for (size_t k = 0; k < configs.size(); ++k) {
      const Config& c = configs[k];
      auto t0 = std::chrono::steady_clock::now();
      cd::io::Jp2Decoder dec(cd::io::Jp2Options{c.threads, c.tiles, c.streams, c.largest_first});
      dec.open(all);
      dec.decode(all_dst, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      t[k].push_back(seconds_since(t0));
    }
  std::printf("\nnew decoder + batched decode of the 26 files, %d interleaved rounds (seconds)\n", rounds);
  std::printf("  threads tiles streams order |  min    median\n");
  for (size_t k = 0; k < configs.size(); ++k) {
    std::vector<double> v = t[k];
    std::sort(v.begin(), v.end());
    const Config& c = configs[k];
    std::printf("  %7d %5d %7d %5s | %6.3f %6.3f\n", c.threads, c.tiles, c.streams, c.largest_first ? "size" : "band",
                v.front(), (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2);
  }

  // Bands only / masks only with the read_safe settings (default options),
  // reusing one decoder.
  cd::io::Jp2Decoder d;
  double best[3] = {1e9, 1e9, 1e9};
  for (int r = 0; r < rounds; ++r) {
    int k = 0;
    for (auto* set : {&bands, &masks, &all}) {
      const std::vector<void*>& dst = set == &bands ? band_dst : set == &masks ? mask_dst : all_dst;
      d.open(*set);
      auto t0 = std::chrono::steady_clock::now();
      d.decode(dst, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      best[k] = std::min(best[k], seconds_since(t0));
      ++k;
    }
  }
  std::printf("\ndefault options, best of %d: 13 bands %.3f s, 13 masks %.3f s, all 26 in one batch %.3f s\n", rounds,
              best[0], best[1], best[2]);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s SAFE_DIR GOLDEN_DIR OUT_DIR [--bench | --bench-full]\n", argv[0]);
    return 2;
  }
  const std::string safe = argv[1], golden = argv[2], out = argv[3];
  const bool do_bench = argc > 4 && std::strncmp(argv[4], "--bench", 7) == 0;
  const bool full_bench = argc > 4 && std::strcmp(argv[4], "--bench-full") == 0;
  std::filesystem::create_directories(out);
  cd::CudaStream stream_owner;
  cudaStream_t stream = stream_owner.get();
  {
    cd::StageTimer t("cuda init");
    CD_CUDA_CHECK(cudaFree(nullptr));
  }

  cd::Scene s;
  for (int run = 1; run <= 2; ++run) {
    cd::StageTimer t(run == 1 ? "read_safe (first run)" : "read_safe (second run)");
    s = cd::read_safe(safe, stream);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  std::printf("bands and detector maps vs %s\n", golden.c_str());
  for (const cd::Band& b : s.bands) {
    compare_raster("band", b.name, b.dn, b.height, b.width, golden + "/bands/" + b.name + ".npy");
    compare_raster("detector", b.name, b.detector, b.height, b.width, golden + "/footprints/" + b.name + ".npy");
  }

  const auto meta = read_meta(golden + "/meta.txt");
  auto ref = [&](const std::string& k) {
    auto it = meta.find(k);
    return it == meta.end() ? std::string("0") : it->second;
  };
  std::printf("\nmetadata: field, ours, Python (meta.txt)\n");
  compare_text("product_uri", s.product_uri, ref("product_uri"));
  compare_text("orbit_type", s.orbit_type, ref("orbit_type"));
  compare_text("sensing_time", s.sensing_time, ref("sensing_time"));
  compare_number("epsg", s.geo.epsg, ref("epsg"), 0);
  compare_number("x0", s.geo.x0, ref("x0"), 0);
  compare_number("y0", s.geo.y0, ref("y0"), 0);
  compare_number("quantification_value", s.quantification, ref("quantification_value"), 0);
  compare_number("sun_zenith", s.sun_zenith, ref("sun_zenith"), 0);
  compare_number("sun_azimuth", s.sun_azimuth, ref("sun_azimuth"), 0);
  compare_number("view_zenith", s.view_zenith, ref("view_zenith"), 1e-13);
  compare_number("view_azimuth", s.view_azimuth, ref("view_azimuth"), 1e-13);
  compare_number("image_azimuth", s.image_azimuth, ref("image_azimuth"), 1e-13);
  compare_number("latitude", s.latitude, ref("latitude"), 1e-12);
  compare_number("longitude", s.longitude, ref("longitude"), 1e-12);
  for (const cd::Band& b : s.bands)
    compare_number(("offset_" + b.name).c_str(), b.add_offset, ref("offset_" + b.name), 0);

  // GeoTIFFs of the reference outputs, on the grid of the reference scene.
  std::printf("\nGeoTIFF writes to %s\n", out.c_str());
  cd::GeoRef geo;
  geo.epsg = std::stoi(ref("epsg"));
  geo.x0 = std::stod(ref("x0"));
  geo.y0 = std::stod(ref("y0"));
  {
    auto r = host_raster<uint8_t>(cd::load_npy(golden + "/outputs/cloud_mask.npy"), 15.0);
    cd::StageTimer t("write cloud_mask.tif");
    cd::write_geotiff(out + "/cloud_mask.tif", r, geo, 255);
  }
  {
    auto r = host_raster<float>(cd::load_npy(golden + "/outputs/cloud_height.npy"), 60.0);
    cd::StageTimer t("write cloud_height.tif");
    cd::write_geotiff(out + "/cloud_height.tif", r, geo, NAN);
  }
  {
    auto r = host_raster<float>(cd::load_npy(golden + "/outputs/albedo.npy"), 300.0);
    const std::vector<std::string> names(cd::kAlbedoBandNames.begin(), cd::kAlbedoBandNames.end());
    cd::StageTimer t("write albedo.tif");
    cd::write_geotiff(out + "/albedo.tif", r, geo, NAN, names);
  }
  {
    auto r = host_raster<float>(cd::load_npy(golden + "/outputs/properties.npy"), 60.0);
    cd::StageTimer t("write properties.tif");
    cd::write_geotiff(out + "/properties.tif", r, geo, NAN);
  }

  if (do_bench) bench(s, stream, full_bench);

  std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ok", failures);
  return failures ? 1 : 0;
}
