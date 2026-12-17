// Run the standalone pipeline on Sentinel-2 L1C scenes.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include "cd/common.hpp"
#include "cd/scene.hpp"
#include "cd/stages.hpp"
#include "cd/trt.hpp"

namespace fs = std::filesystem;

namespace {

constexpr std::array<const char*, 4> kOutputs = {"cloud_mask.tif", "cloud_height.tif", "albedo.tif", "properties.tif"};

void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s [--engines DIR] [--out DIR] [--skip-done] SCENE.SAFE [SCENE.SAFE ...]\n"
               "  --engines DIR  TensorRT plans (default $CD_ENGINES or ./engines)\n"
               "  --out DIR      each scene writes DIR/<scene>/ (default ./output)\n"
               "  --skip-done    skip scenes whose four outputs already exist\n",
               argv0);
}

std::string scene_name(const std::string& safe) {
  std::string name = fs::path(safe).filename().string();
  if (name.empty()) name = fs::path(safe).parent_path().filename().string();
  if (name.size() > 5 && name.ends_with(".SAFE")) name.resize(name.size() - 5);
  return name;
}

}  // namespace

int main(int argc, char** argv) {
  const char* env_engines = std::getenv("CD_ENGINES");
  std::string engines = env_engines ? env_engines : "engines";
  std::string out = "output";
  std::vector<std::string> scenes;
  bool skip_done = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "--engines" || a == "--out") && i + 1 < argc) {
      (a == "--engines" ? engines : out) = argv[++i];
    } else if (a == "--skip-done") {
      skip_done = true;
    } else if (a == "-h" || a == "--help") {
      usage(argv[0]);
      return 0;
    } else if (!a.empty() && a[0] == '-') {
      usage(argv[0]);
      return 2;
    } else {
      scenes.push_back(a);
    }
  }
  if (scenes.empty()) {
    usage(argv[0]);
    return 2;
  }

  try {
    std::unordered_map<std::string, std::string> scene_paths;
    for (const std::string& safe : scenes) {
      const std::string name = scene_name(safe);
      auto [it, inserted] = scene_paths.emplace(name, safe);
      if (!inserted)
        throw std::runtime_error("main: duplicate scene name '" + name + "' from '" + it->second + "' and '" + safe +
                                 "'; both would write to the same output directory");
    }

    cd::CudaStream stream_owner;
    cudaStream_t stream = stream_owner.get();

    cd::StageTimer total("total");
    std::unique_ptr<cd::TrtEngine> mask_engine, height_engine, props_engine, albedo_engine;
    {
      cd::StageTimer t("load engines");
      mask_engine = std::make_unique<cd::TrtEngine>(engines + "/cloud_mask.plan");
      height_engine = std::make_unique<cd::TrtEngine>(engines + "/height_emulator.plan");
      props_engine = std::make_unique<cd::TrtEngine>(engines + "/refl2prop.plan");
      albedo_engine = std::make_unique<cd::TrtEngine>(engines + "/albedo_datadriven.plan");
    }

    int failed = 0;
    for (const std::string& safe : scenes) {
      try {
        const std::string name = scene_name(safe);
        const fs::path dir = fs::path(out) / name;
        // Each output is renamed into place only when complete, and a failed
        // write removes all four, so a full set means a finished scene.
        if (skip_done && std::ranges::all_of(kOutputs, [&](const char* f) { return fs::exists(dir / f); })) {
          std::printf("[scene %s] skipped, outputs exist\n", name.c_str());
          continue;
        }
        cd::StageTimer scene_timer("scene " + name);

        cd::Scene scene;
        {
          cd::StageTimer t("read + decode");
          scene = cd::read_safe(safe, stream);
          CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cd::DeviceRaster<uint8_t> mask;
        {
          cd::StageTimer t("cloud mask");
          mask = cd::run_cloud_mask(scene, *mask_engine, stream);
          CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cd::DeviceRaster<float> height;
        {
          cd::StageTimer t("cloud height");
          height = cd::run_cloud_height(scene, mask, *height_engine, stream);
          CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cd::DeviceRaster<float> albedo;
        bool albedo_datadriven = false;
        {
          cd::StageTimer t("albedo");
          albedo = cd::run_albedo(scene, mask, *albedo_engine, stream, &albedo_datadriven);
          CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cd::DeviceRaster<float> props;
        {
          cd::StageTimer t("refocus + properties");
          props = cd::run_cloud_properties(scene, height, albedo, *props_engine, stream);
          CD_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        {
          cd::StageTimer t("write");
          fs::create_directories(dir);
          const float nan = std::numeric_limits<float>::quiet_NaN();
          try {
            cd::write_geotiff((dir / "cloud_mask.tif").string(), cd::to_host(mask, stream), scene.geo, 255);
            cd::write_geotiff((dir / "cloud_height.tif").string(), cd::to_host(height, stream), scene.geo, nan);
            std::vector<std::string> albedo_names;
            const cd::HostRaster<float> albedo_tif =
                cd::albedo_tif_bands(albedo, albedo_datadriven, albedo_names, stream);
            cd::write_geotiff((dir / "albedo.tif").string(), albedo_tif, scene.geo, nan, albedo_names);
            cd::write_geotiff((dir / "properties.tif").string(), cd::to_host(props, stream), scene.geo, nan);
          } catch (...) {
            // A rerun that fails here must not leave new and old outputs side by side.
            for (const char* f : kOutputs) {
              std::error_code ec;
              fs::remove(dir / f, ec);
            }
            throw;
          }
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "error in %s: %s\n", safe.c_str(), e.what());
        ++failed;
        // Clearing recovers from a non-sticky CUDA error; after a sticky one
        // every later scene would fail the same way.
        cudaGetLastError();
        if (const cudaError_t err = cudaDeviceSynchronize(); err != cudaSuccess) {
          std::fprintf(stderr, "error: the CUDA context is lost (%s); not processing the remaining scenes\n",
                       cudaGetErrorString(err));
          std::fflush(stdout);
          std::_Exit(1);  // TensorRT teardown on a lost context only prints hundreds of errors
        }
      }
    }
    return failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
