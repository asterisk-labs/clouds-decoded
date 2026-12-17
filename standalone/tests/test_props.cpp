// Compare refocused bands, features and properties with Python.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/golden.hpp"
#include "cd/npy.hpp"
#include "cd/scene.hpp"
#include "cd/stages.hpp"
#include "cd/trt.hpp"
#include "props.hpp"

namespace {

cd::DeviceRaster<float> load_raster(const std::string& path, double res_m, cudaStream_t s) {
  cd::NpyArray a = cd::load_npy(path);
  if (a.dtype != "<f4") throw std::runtime_error("test_props: expected float32 in " + path);
  cd::DeviceRaster<float> r;
  if (a.shape.size() == 2)
    r.allocate(1, static_cast<int>(a.shape[0]), static_cast<int>(a.shape[1]), res_m);
  else if (a.shape.size() == 3)
    r.allocate(static_cast<int>(a.shape[0]), static_cast<int>(a.shape[1]), static_cast<int>(a.shape[2]), res_m);
  else
    throw std::runtime_error("test_props: unexpected rank in " + path);
  r.data.upload(a.as<float>(), a.count(), s);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s GOLDEN_DIR ENGINE_PLAN OUT_DIR [--dump-features]\n", argv[0]);
    return 2;
  }
  const std::string golden = argv[1], plan = argv[2], out = argv[3];
  const bool dump = argc > 4 && std::strcmp(argv[4], "--dump-features") == 0;
  std::filesystem::create_directories(out);
  bool repeatable = false;
  try {
    cd::CudaStream stream_owner;
    cudaStream_t stream = stream_owner.get();
    cd::Scene scene = cd::load_golden_scene(golden, stream);
    cd::DeviceRaster<float> height = load_raster(golden + "/outputs/cloud_height.npy", 60.0, stream);
    cd::DeviceRaster<float> albedo = load_raster(golden + "/outputs/albedo.npy", 300.0, stream);
    cd::TrtEngine engine(plan);
    std::printf("height %d x %d, albedo %d x %d x %d, image_azimuth %.6f rad\n", height.height, height.width,
                albedo.bands, albedo.height, albedo.width, scene.image_azimuth);

    cd::DeviceRaster<uint16_t> refocused;
    cd::props::Features feats;
    cd::DeviceRaster<float> props;
    std::vector<cd::HostRaster<float>> runs;
    for (const char* label : {"cold", "warm"}) {
      cd::StageTimer total(std::string("props total, ") + label);
      {
        cd::StageTimer t(std::string("  refocus, ") + label);
        refocused = cd::props::refocus(scene, height, stream);
        CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      {
        cd::StageTimer t(std::string("  refl2prop, ") + label);
        feats = cd::props::build_features(scene, refocused, height, albedo, stream);
        props = cd::props::invert(feats, height.height, height.width, height.res_m, engine, stream);
        CD_CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      runs.push_back(cd::to_host(props, stream));
    }
    cd::DeviceRaster<float> again;
    {
      cd::StageTimer t("run_cloud_properties, warm");
      again = cd::run_cloud_properties(scene, height, albedo, engine, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::printf("inverted pixels: %d of %zu\n", feats.n, height.plane());

    runs.push_back(cd::to_host(again, stream));
    const cd::HostRaster<float>& p = runs.front();
    size_t differ = 0;
    for (size_t r = 1; r < runs.size(); ++r)
      for (size_t i = 0; i < p.data.size(); ++i)
        differ += std::memcmp(&p.data[i], &runs[r].data[i], sizeof(float)) != 0;
    std::printf("repeat runs: %zu of %zu values differ bitwise from the cold run\n", differ, p.data.size());
    repeatable = differ == 0;

    cd::DeviceRaster<float> no_height;
    no_height.allocate(1, height.height, height.width, height.res_m);
    no_height.data.fill_zero(stream);
    // An empty scene proves the no-cloud path does not read or refocus bands.
    cd::HostRaster<float> empty = cd::to_host(
        cd::run_cloud_properties(cd::Scene{}, no_height, albedo, engine, stream), stream);
    if (empty.data.size() != 5 * height.plane())
      throw std::runtime_error("test_props: no-cloud properties have the wrong shape");
    for (float value : empty.data)
      if (!std::isnan(value)) throw std::runtime_error("test_props: no-cloud properties must be all NaN");

    const auto P = static_cast<size_t>(p.bands), H = static_cast<size_t>(p.height), W = static_cast<size_t>(p.width);
    cd::save_npy(out + "/properties.npy", p.data.data(), {P, H, W});
    cd::HostRaster<uint16_t> r = cd::to_host(refocused, stream);
    cd::save_npy(out + "/refocused.npy", r.data.data(), {static_cast<size_t>(r.bands), H, W});
    if (dump && feats.n > 0) {
      std::vector<float> x = feats.x.download(stream);
      std::vector<int> idx = feats.index.download(stream);
      cd::save_npy(out + "/features.npy", x.data(), {static_cast<size_t>(feats.n), size_t{27}});
      cd::save_npy(out + "/feature_index.npy", idx.data(), {static_cast<size_t>(feats.n)});
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::printf("%s\n", repeatable ? "ok" : "FAILED");
  return repeatable ? 0 : 1;
}
