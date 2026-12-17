// Compare cloud masks and optional intermediates with the Python reference.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/golden.hpp"
#include "cd/npy.hpp"
#include "cd/scene.hpp"
#include "cd/stages.hpp"
#include "cd/trt.hpp"
#include "mask_internal.hpp"

namespace {

template <class T>
void save(const std::string& path, const cd::DeviceBuffer<T>& buf, const std::vector<size_t>& shape,
          cudaStream_t stream) {
  std::vector<T> h = buf.download(stream);
  cd::save_npy(path, h.data(), shape);
  std::printf("wrote %s\n", path.c_str());
}

// Engine throughput on zeros: ms per batch and per window.
void bench(cd::TrtEngine& engine, cudaStream_t stream) {
  const int bmax = static_cast<int>(engine.max_dim("x", 0));
  cd::DeviceBuffer<float> x(static_cast<size_t>(bmax) * 13 * 512 * 512), y(static_cast<size_t>(bmax) * 4 * 128 * 128);
  x.fill_zero(stream);
  engine.set_tensor("x", x.data());
  engine.set_tensor("out0", y.data());
  cd::CudaEvent start, end;
  for (int b : {1, 4, 8, 12, 16}) {
    if (b > bmax) continue;
    engine.set_input_shape("x", {b, 13, 512, 512});
    for (int k = 0; k < 3; ++k) engine.enqueue(stream);
    const int reps = 20;
    CD_CUDA_CHECK(cudaEventRecord(start.get(), stream));
    for (int k = 0; k < reps; ++k) engine.enqueue(stream);
    CD_CUDA_CHECK(cudaEventRecord(end.get(), stream));
    CD_CUDA_CHECK(cudaEventSynchronize(end.get()));
    float ms = 0.f;
    CD_CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), end.get()));
    std::printf("trt batch %2d: %.2f ms per batch, %.3f ms per window\n", b, ms / reps, ms / reps / b);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s GOLDEN_DIR ENGINE_PLAN OUT_DIR [--dump] [--bench]\n", argv[0]);
    return 2;
  }
  const std::string golden = argv[1], plan = argv[2], out_dir = argv[3];
  bool dump = false, do_bench = false;
  for (int i = 4; i < argc; ++i) {
    dump = dump || std::strcmp(argv[i], "--dump") == 0;
    do_bench = do_bench || std::strcmp(argv[i], "--bench") == 0;
  }

  bool ok = false;
  try {
    cd::CudaStream stream_owner;
    cudaStream_t stream = stream_owner.get();
    cd::Scene scene;
    {
      cd::StageTimer t("load golden scene");
      scene = cd::load_golden_scene(golden, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cd::TrtEngine engine(plan);

    cd::DeviceRaster<uint8_t> cold, warm;
    {
      cd::StageTimer t("cloud mask (cold)");
      cold = cd::run_cloud_mask(scene, engine, stream);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    cd::mask::Debug dbg;
    {
      cd::StageTimer t("cloud mask (warm)");
      warm = cd::mask::run_cloud_mask_ex(scene, engine, stream, &dbg);
      CD_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::printf("grid %d x %d, %d windows, batch %d\n", dbg.height, dbg.width, dbg.n_windows, dbg.batch);

    cd::HostRaster<uint8_t> a = cd::to_host(cold, stream), b = cd::to_host(warm, stream);
    size_t diff = 0, ones = 0, other = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
      diff += a.data[i] != b.data[i];
      ones += b.data[i] == 1;
      other += b.data[i] > 1;
    }
    std::printf("cold vs warm differing pixels: %zu | cloud fraction %.4f | values > 1: %zu\n", diff,
                static_cast<double>(ones) / b.data.size(), other);
    ok = diff == 0 && other == 0;
    cd::save_npy(out_dir + "/cloud_mask.npy", b.data.data(),
                 {static_cast<size_t>(b.height), static_cast<size_t>(b.width)});
    std::printf("wrote %s/cloud_mask.npy\n", out_dir.c_str());

    if (dump) {
      cd::mask::Debug d;
      d.keep_stack = d.keep_logits = d.keep_probs = true;
      // Interior windows and every kind of edge padding on the 44 x 44 grid
      // of a full tile: reflect at the bottom/right/corner (i or j = 41),
      // replicate (42, 43, and reflect rows next to replicate columns).
      d.window_ids = {0, 100, 41, 43, 1804, 1845, 1846, 1848, 1897, 1935};
      d.window_ids.erase(std::remove_if(d.window_ids.begin(), d.window_ids.end(),
                                        [&](int id) { return id >= dbg.n_windows; }),
                         d.window_ids.end());
      cd::DeviceRaster<uint8_t> m = cd::mask::run_cloud_mask_ex(scene, engine, stream, &d);
      const size_t H = m.height, W = m.width;
      save(out_dir + "/windows.npy", d.windows, {d.window_ids.size(), 13, 512, 512}, stream);
      std::vector<int32_t> ids(d.window_ids.begin(), d.window_ids.end());
      cd::save_npy(out_dir + "/window_ids.npy", ids.data(), {ids.size()});
      save(out_dir + "/stack.npy", d.stack, {13, H, W}, stream);
      save(out_dir + "/logits.npy", d.logits,
           {static_cast<size_t>(d.n_windows), static_cast<size_t>(cd::mask::kClasses),
            static_cast<size_t>(cd::mask::kLogitSize), static_cast<size_t>(cd::mask::kLogitSize)},
           stream);
      save(out_dir + "/probs.npy", d.probs, {static_cast<size_t>(cd::mask::kClasses), H, W}, stream);
      save(out_dir + "/categorical.npy", d.categorical, {H, W}, stream);
    }
    if (do_bench) bench(engine, stream);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::printf("%s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
