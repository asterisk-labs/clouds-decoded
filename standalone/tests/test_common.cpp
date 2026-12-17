// Smoke test golden scene loading and the three TensorRT engines.
#include <cstdio>
#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/golden.hpp"
#include "cd/scene.hpp"
#include "cd/trt.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s GOLDEN_DIR ENGINES_DIR\n", argv[0]);
    return 2;
  }
  const std::string golden = argv[1], engines = argv[2];
  cd::CudaStream stream_owner;
  cudaStream_t stream = stream_owner.get();

  {
    cd::StageTimer t("load golden scene");
    cd::Scene s = cd::load_golden_scene(golden, stream);
    std::printf("epsg %d  x0 %.1f y0 %.1f  sun %.3f/%.3f view %.3f/%.3f image_az %.3f q %.0f\n", s.geo.epsg,
                s.geo.x0, s.geo.y0, s.sun_zenith, s.sun_azimuth, s.view_zenith, s.view_azimuth,
                s.image_azimuth, s.quantification);
    std::fflush(stdout);
    for (const cd::Band& b : s.bands)
      std::printf("  %s %2d m  %5d x %5d  offset %.0f\n", b.name.c_str(), b.res_m, b.height, b.width, b.add_offset);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  struct Case {
    const char* name;
    std::vector<int64_t> shape;
    std::vector<const char*> outputs;
  };
  for (const Case& c : {Case{"cloud_mask", {8, 13, 512, 512}, {"out0"}},
                        Case{"height_emulator", {4, 8, 1280, 1280}, {"out0", "out1"}},
                        Case{"refl2prop", {65536, 27}, {"out0", "out1"}}}) {
    cd::TrtEngine e(engines + "/" + c.name + ".plan");
    e.set_input_shape("x", c.shape);
    size_t n = 1;
    for (int64_t d : c.shape) n *= static_cast<size_t>(d);
    cd::DeviceBuffer<float> x(n);
    x.fill_zero(stream);
    e.set_tensor("x", x.data());
    std::vector<cd::DeviceBuffer<float>> outs;
    for (const char* o : c.outputs) {
      std::vector<int64_t> sh = e.shape(o);
      size_t m = 1;
      for (int64_t d : sh) m *= static_cast<size_t>(d);
      outs.emplace_back(m);
      e.set_tensor(o, outs.back().data());
      std::printf("%s: %s shape", c.name, o);
      for (int64_t d : sh) std::printf(" %lld", static_cast<long long>(d));
      std::printf("\n");
    }
    e.enqueue(stream);
    CD_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("%s: ran batch %lld, max batch %lld\n", c.name, static_cast<long long>(c.shape[0]),
                static_cast<long long>(e.max_dim("x", 0)));
  }
  std::printf("ok\n");
  return 0;
}
