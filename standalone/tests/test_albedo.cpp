// Compare albedo, sampling details and NumPy RNG draws with Python.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "albedo_detail.hpp"
#include "cd/common.hpp"
#include "cd/golden.hpp"
#include "cd/npy.hpp"
#include "cd/scene.hpp"
#include "cd/stages.hpp"
#include "cd/trt.hpp"

namespace {

using cd::albedo_detail::NumpyRng;

void print_list(const char* label, const std::vector<int64_t>& v) {
  std::printf("%s [", label);
  for (size_t i = 0; i < v.size(); ++i) std::printf("%s%lld", i ? ", " : "", static_cast<long long>(v[i]));
  std::printf("]");
}

int rng_check() {
  {
    NumpyRng g(42);
    std::printf("raw");
    for (int i = 0; i < 3; ++i) std::printf(" %llu", static_cast<unsigned long long>(g.next_uint64()));
    std::printf("\n");
  }
  for (int64_t pop : {60000LL, 2000000LL, 10000000LL, 37000000LL}) {
    NumpyRng g(42);
    std::vector<int64_t> idx = g.choice_without_replacement(pop, 50000);
    const int64_t first = g.integers(50000);
    long long sum = 0;
    for (int64_t v : idx) sum += v;
    std::printf("choice %lld: ", static_cast<long long>(pop));
    print_list("head", std::vector<int64_t>(idx.begin(), idx.begin() + 4));
    print_list(" tail", std::vector<int64_t>(idx.end() - 4, idx.end()));
    std::printf(" sum %lld first %lld\n", sum, static_cast<long long>(first));
  }
  {
    NumpyRng g(42);
    std::vector<int64_t> v;
    for (int64_t n : {1LL, 2LL, 3LL, 1000LL, (1LL << 31) - 1, (1LL << 32) - 1, 1LL << 32, 1LL << 40})
      v.push_back(g.integers(n));
    print_list("integers", v);
    std::printf("\n");
  }
  return 0;
}

// DN = 0 where 5 x < 25000 m + y (x, y: metres from the upper-left corner of
// the pixel), the same wedge as tools/albedo_ref.py --nodata-test.
void apply_nodata_wedge(cd::Scene& scene, cudaStream_t stream) {
  for (cd::Band& b : scene.bands) {
    std::vector<uint16_t> dn = b.dn.download(stream);
    for (int r = 0; r < b.height; ++r)
      for (int c = 0; c < b.width; ++c) {
        const long long x = static_cast<long long>(c) * b.res_m, y = static_cast<long long>(r) * b.res_m;
        if (5 * x < 25000 + y) dn[static_cast<size_t>(r) * b.width + c] = 0;
      }
    b.dn.upload(dn.data(), dn.size(), stream);
  }
}

void save_debug(const std::string& out, const cd::albedo_detail::Debug& d) {
  std::ofstream f(out + "/albedo_dbg_scalars.txt");
  f << "n_clear " << d.n_clear << "\n"
    << "n_nodata " << d.n_nodata << "\n";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", d.clear_fraction);
  f << "clear_fraction " << buf << "\n"
    << "n_available " << d.n_available << "\n"
    << "first_idx " << d.first_idx << "\n"
    << "n_valid " << d.n_valid << "\n"
    << "method " << d.method << "\n";
  if (!d.ranks.empty()) {
    // save_npy has no int64 variant; ranks are below the 10980 x 10980 pixel count.
    std::vector<int32_t> r(d.ranks.begin(), d.ranks.end());
    cd::save_npy(out + "/albedo_dbg_ranks.npy", r.data(), {r.size()});
  }
  if (!d.rows.empty()) {
    cd::save_npy(out + "/albedo_dbg_rows.npy", d.rows.data(), {d.rows.size()});
    cd::save_npy(out + "/albedo_dbg_cols.npy", d.cols.data(), {d.cols.size()});
    cd::save_npy(out + "/albedo_dbg_values.npy", d.values.data(), {13, d.rows.size()});
  }
  if (d.method == "datadriven") {
    const size_t n = d.dd_pixels.size(), gr = d.grids.rows, gc = d.grids.cols;
    cd::save_npy(out + "/albedo_dd_pixels.npy", d.dd_pixels.data(), {n});
    if (n > 0) {
      cd::save_npy(out + "/albedo_dd_lat_lon.npy", d.dd_lat_lon.data(), {n, 2});
      cd::save_npy(out + "/albedo_dd_angles.npy", d.dd_angles.data(), {n, 4});
      cd::save_npy(out + "/albedo_dd_features.npy", d.dd_features.data(), {n, 15});
      cd::save_npy(out + "/albedo_dd_pred.npy", d.dd_pred.data(), {n, 13});
      cd::save_npy(out + "/albedo_dd_means.npy", d.dd_means.data(), {13});
      std::vector<double> g;
      for (const auto* v : {&d.grids.sun_zenith, &d.grids.sun_azimuth, &d.grids.view_zenith, &d.grids.view_azimuth})
        g.insert(g.end(), v->begin(), v->end());
      cd::save_npy(out + "/albedo_dd_grids.npy", g.data(), {4, gr, gc});
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--rng") == 0) return rng_check();
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s GOLDEN_DIR OUT_DIR [--engine PLAN] [--nodata-test] [--all-cloud] [--repeat N]\n"
                 "       %s --rng\n"
                 "  --engine PLAN  data-driven fallback (default $CD_ENGINES/albedo_datadriven.plan)\n",
                 argv[0], argv[0]);
    return 2;
  }
  const std::string golden = argv[1], out = argv[2];
  const char* env_engines = std::getenv("CD_ENGINES");
  std::string plan = std::string(env_engines ? env_engines : "engines") + "/albedo_datadriven.plan";
  bool nodata_test = false, all_cloud = false;
  int repeat = 0;
  for (int i = 3; i < argc; ++i) {
    nodata_test = nodata_test || std::strcmp(argv[i], "--nodata-test") == 0;
    all_cloud = all_cloud || std::strcmp(argv[i], "--all-cloud") == 0;
    if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) repeat = std::atoi(argv[++i]);
    if (std::strcmp(argv[i], "--engine") == 0 && i + 1 < argc) plan = argv[++i];
  }
  std::filesystem::create_directories(out);
  cd::CudaStream stream_owner;
  cudaStream_t stream = stream_owner.get();
  cd::TrtEngine engine(plan);

  cd::Scene scene = cd::load_golden_scene(golden, stream);
  if (nodata_test) apply_nodata_wedge(scene, stream);
  cd::DeviceRaster<uint8_t> mask;
  {
    cd::NpyArray m = cd::load_npy(golden + "/outputs/cloud_mask.npy");
    if (m.dtype != "|u1" || m.shape.size() != 2)
      throw std::runtime_error("test_albedo: unexpected cloud_mask.npy");
    mask.allocate(1, static_cast<int>(m.shape[0]), static_cast<int>(m.shape[1]), 15.0);
    if (all_cloud) std::fill(m.bytes.begin(), m.bytes.end(), uint8_t{1});
    mask.data.upload(m.as<uint8_t>(), m.count(), stream);
  }

  cd::albedo_detail::Debug dbg;
  cd::DeviceRaster<float> a1;
  bool datadriven = false;
  {
    cd::StageTimer t("albedo (cold, with debug)");
    a1 = cd::albedo_detail::run_albedo_impl(scene, mask, engine, stream, &datadriven, &dbg);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  cd::DeviceRaster<float> a2;
  {
    cd::StageTimer t("albedo (warm)");
    a2 = cd::run_albedo(scene, mask, engine, stream);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  if (repeat > 0) {
    std::vector<double> ms;
    for (int i = 0; i < repeat; ++i) {
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto t0 = std::chrono::steady_clock::now();
      cd::DeviceRaster<float> a = cd::run_albedo(scene, mask, engine, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("warm runs %d: min %.2f ms  median %.2f ms\n", repeat, ms.front(), ms[ms.size() / 2]);
  }
  std::vector<std::string> names;
  cd::HostRaster<float> h1 = cd::to_host(a1, stream), h2 = cd::albedo_tif_bands(a2, datadriven, names, stream);
  if (datadriven) h1 = cd::albedo_tif_bands(a1, datadriven, names, stream);
  const bool same = h1.data.size() == h2.data.size() &&
                    std::memcmp(h1.data.data(), h2.data.data(), h1.data.size() * sizeof(float)) == 0;

  std::printf("method %s  clear fraction %.6f  clear %lld  B02 nodata %lld\n",
              dbg.method.c_str(), dbg.clear_fraction, static_cast<long long>(dbg.n_clear),
              static_cast<long long>(dbg.n_nodata));
  std::printf("candidates %lld  pool %zu  first %lld  samples %zu  valid %d\n",
              static_cast<long long>(dbg.n_available), dbg.ranks.size(), static_cast<long long>(dbg.first_idx),
              dbg.rows.size(), dbg.n_valid);
  std::printf("output %d x %d x %d at %.0f m, runs identical: %s\n", h2.bands, h2.height, h2.width, h2.res_m,
              same ? "yes" : "NO");
  size_t n_nan = 0;
  for (float v : h2.data) n_nan += std::isnan(v) ? 1 : 0;
  std::printf("NaN pixels %zu of %zu\n", n_nan, h2.data.size());
  if (datadriven) {
    std::printf("data-driven pixels %zu, band means", dbg.dd_pixels.size());
    for (float m : dbg.dd_means) std::printf(" %.9g", m);
    std::printf("\n");
  }

  cd::save_npy(out + "/albedo.npy", h2.data.data(),
               {static_cast<size_t>(h2.bands), static_cast<size_t>(h2.height), static_cast<size_t>(h2.width)});
  save_debug(out, dbg);
  return same ? 0 : 1;
}
