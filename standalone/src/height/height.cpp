// Cloud height inference and Python-compatible resampling to the output grid.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

#include "cd/gaussian_kernel.hpp"
#include "height_internal.hpp"
#include "height_kernels.hpp"

namespace cd {

namespace height {

namespace {

// Python round(): half to even (default rounding mode).
int py_round(double v) { return static_cast<int>(std::nearbyint(v)); }

size_t numel(const std::vector<int64_t>& shape) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  return n;
}

Gauss make_gauss(double sigma) {
  Gauss g;
  if (sigma <= 1e-15) {  // gaussian_filter skips axes with sigma 0
    g.radius = 0;
    g.w[0] = 1.0;
    return g;
  }
  const int radius = static_cast<int>(4.0 * sigma + 0.5);  // truncate = 4.0
  if (radius > kMaxGaussRadius) throw std::runtime_error("height: Gaussian radius too large");
  std::vector<double> half = gaussian_half_kernel(sigma, radius);
  g.radius = radius;
  for (int k = 0; k <= radius; ++k) g.w[k] = half[k];
  return g;
}

// GeoRasterData.resample (shared_utils/data/base.py) of a float raster with
// NaN: bilinear resize of the NaN-filled data (no anti-aliasing), NaN where
// the resized NaN mask (order 0 with skimage's default Gaussian
// anti-aliasing) is > 0.5.
DeviceRaster<float> resample_grid(const float* src, int H, int W, double src_res, double dst_res,
                                  cudaStream_t stream) {
  DeviceRaster<float> out;
  if (std::abs(src_res - dst_res) < 0.5) {
    out.allocate(1, H, W, src_res);
    CD_CUDA_CHECK(cudaMemcpyAsync(out.data.data(), src, out.data.bytes(), cudaMemcpyDeviceToDevice, stream));
    return out;
  }
  const double scale = src_res / dst_res;
  const int newH = std::max(1, py_round(H * scale));
  const int newW = std::max(1, py_round(W * scale));
  // sigma = max(0, (factor - 1) / 2) per axis.
  const Gauss gy = make_gauss(std::max(0.0, (static_cast<double>(H) / newH - 1.0) / 2.0));
  const Gauss gx = make_gauss(std::max(0.0, (static_cast<double>(W) / newW - 1.0) / 2.0));
  DeviceBuffer<int> nrow(newH), ncol(newW);
  build_nearest_taps(nrow.data(), H, newH, stream);
  build_nearest_taps(ncol.data(), W, newW, stream);
  DeviceBuffer<LinTap> lrow(newH), lcol(newW);
  build_linear_taps(lrow.data(), H, newH, stream);
  build_linear_taps(lcol.data(), W, newW, stream);
  DeviceBuffer<float> tmp(static_cast<size_t>(newH) * W);
  nan_mask_rows(src, H, W, nrow.data(), newH, gy, tmp.data(), stream);
  out.allocate(1, newH, newW, dst_res);
  downsample_height(src, W, tmp.data(), ncol.data(), lrow.data(), lcol.data(), newH, newW, gx, out.data.data(),
                    stream);
  return out;
}

}  // namespace

DeviceRaster<float> resample_height(const DeviceRaster<float>& work, double output_res, cudaStream_t stream) {
  return resample_grid(work.data.data(), work.height, work.width, work.res_m, output_res, stream);
}

DeviceRaster<float> run(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                        cudaStream_t stream, Debug* dbg) {
  // processor.py derives the working grid from the reference band B02.
  const Band& ref = scene.band("B02");
  const double scene_res = band_resolution("B02");  // abs(scene.transform.a)
  const double w_scale = scene_res / kWorkingRes;
  const int H = std::max(1, py_round(ref.height * w_scale));
  const int W = std::max(1, py_round(ref.width * w_scale));
  constexpr int C = static_cast<int>(kBands.size());
  static_assert(C <= kMaxBands, "BandSet holds at most kMaxBands bands");

  std::map<int, DeviceBuffer<LinTap>> row_taps, col_taps;
  auto taps = [&](std::map<int, DeviceBuffer<LinTap>>& cache, int n_in, int n_out) -> const LinTap* {
    auto it = cache.find(n_in);
    if (it == cache.end()) {
      it = cache.emplace(n_in, DeviceBuffer<LinTap>(n_out)).first;
      build_linear_taps(it->second.data(), n_in, n_out, stream);
    }
    return it->second.data();
  };
  BandSet bands;
  bands.n = C;
  for (int b = 0; b < C; ++b) {
    const Band& src = scene.band(kBands[b]);
    if (src.dn.size() != static_cast<size_t>(src.height) * src.width)
      throw std::runtime_error(std::string("height: ") + kBands[b] + " does not hold height x width values");
    BandSrc& s = bands.band[b];
    s.dn = src.dn.data();
    s.width = src.width;
    s.offset = src.add_offset;
    s.quant = scene.quantification;
    if (src.height != H || src.width != W) {  // get_band_at_shape resizes only when shapes differ
      s.rows = taps(row_taps, src.height, H);
      s.cols = taps(col_taps, src.width, W);
    }
  }

  if (mask.bands != 1 || mask.height <= 0 || mask.width <= 0 || mask.data.size() != mask.plane())
    throw std::runtime_error("height: the cloud mask must be a single band raster");
  DeviceBuffer<int> mrow(H), mcol(W);
  build_nearest_taps(mrow.data(), mask.height, H, stream);
  build_nearest_taps(mcol.data(), mask.width, W, stream);

  constexpr int ws = kWindow;
  constexpr int ctx = ws / 8;
  constexpr int stride = ws - kOverlap;
  constexpr int win = ws + 2 * ctx;
  static_assert(stride > 0, "the overlap must be smaller than the window");
  const int h_steps = (H + stride - 1) / stride;
  const int w_steps = (W + stride - 1) / stride;

  // Python skips windows whose output region has no cloud pixel.
  constexpr int cell = std::gcd(stride, ws);
  static_assert(cell % 32 == 0, "mark_cloud_cells scans 32 x 32 tiles");
  const int cells_h = (H + cell - 1) / cell, cells_w = (W + cell - 1) / cell;
  DeviceBuffer<uint8_t> cells(static_cast<size_t>(cells_h) * cells_w);
  cells.fill_zero(stream);
  mark_cloud_cells(mask.data.data(), mask.width, mrow.data(), mcol.data(), H, W, cell, cells.data(), cells_w, stream);
  const std::vector<uint8_t> hc = cells.download(stream);
  std::vector<uint8_t> valid(static_cast<size_t>(h_steps) * w_steps);
  for (int i = 0; i < h_steps; ++i)
    for (int j = 0; j < w_steps; ++j) {
      const int a0 = i * stride / cell, a1 = (std::min(i * stride + ws, H) - 1) / cell;
      const int b0 = j * stride / cell, b1 = (std::min(j * stride + ws, W) - 1) / cell;
      uint8_t any = 0;
      for (int a = a0; a <= a1; ++a)
        for (int b = b0; b <= b1; ++b) any |= hc[static_cast<size_t>(a) * cells_w + b];
      valid[static_cast<size_t>(i) * w_steps + j] = any;
    }
  std::vector<std::pair<int, int>> run_list;
  for (int i = 0; i < h_steps; ++i)
    for (int j = 0; j < w_steps; ++j)
      if (valid[static_cast<size_t>(i) * w_steps + j]) run_list.emplace_back(i, j);
  const int max_batch =
      static_cast<int>(std::min<int64_t>({kBatch, engine.max_dim("x", 0), static_cast<int64_t>(kMaxBatch)}));
  if (max_batch < 1) throw std::runtime_error("height: batch size must be positive");
  const size_t plane = static_cast<size_t>(win) * win;
  DeviceBuffer<float> x(static_cast<size_t>(max_batch) * C * plane);
  DeviceBuffer<float> reg(static_cast<size_t>(max_batch) * plane);
  DeviceBuffer<float> seg(static_cast<size_t>(max_batch) * plane);
  int cur_batch = -1;
  auto set_batch = [&](int nb) {
    if (nb == cur_batch) return;
    engine.set_input_shape("x", {nb, C, win, win});
    if (numel(engine.shape("out0")) != static_cast<size_t>(nb) * plane ||
        numel(engine.shape("out1")) != static_cast<size_t>(nb) * plane)
      throw std::runtime_error("height: unexpected output shape of the height engine");
    cur_batch = nb;
  };
  engine.set_tensor("x", x.data());
  engine.set_tensor("out0", reg.data());
  engine.set_tensor("out1", seg.data());

  DeviceBuffer<float> acc(static_cast<size_t>(H) * W);
  acc.fill_zero(stream);

  const bool dump = dbg && !dbg->dump_windows.empty();
  if (dump && !dbg->save_window) throw std::runtime_error("height: debug window writer is missing");
  for (size_t b0 = 0; b0 < run_list.size(); b0 += max_batch) {
    const int nb = static_cast<int>(std::min<size_t>(max_batch, run_list.size() - b0));
    WindowSet wset;
    wset.n = nb;
    for (int k = 0; k < nb; ++k) {
      const auto [i, j] = run_list[b0 + k];
      const int h_in = i * stride - ctx, w_in = j * stride - ctx;
      const int h_s = std::max(0, h_in), h_e = std::min(H, h_in + win);
      const int w_s = std::max(0, w_in), w_e = std::min(W, w_in + win);
      const int pt = h_s - h_in, pb = h_in + win - h_e, pl = w_s - w_in, pr = w_in + win - w_e;
      const int h = h_e - h_s, w = w_e - w_s;
      const bool can_reflect = h > pt && h > pb && w > pl && w > pr;
      wset.h_in[k] = h_in;
      wset.w_in[k] = w_in;
      wset.replicate[k] = can_reflect ? 0 : 1;
    }
    extract_windows(bands, wset, H, W, win, x.data(), stream);
    set_batch(nb);
    engine.enqueue(stream);
    for (int k = 0; k < nb; ++k) {
      const auto [i, j] = run_list[b0 + k];
      accumulate_window(reg.data() + k * plane, seg.data() + k * plane, win, ctx, ws, i * stride, j * stride, H, W,
                        acc.data(), stream);
      if (dump && std::find(dbg->dump_windows.begin(), dbg->dump_windows.end(), run_list[b0 + k]) !=
                      dbg->dump_windows.end()) {
        const std::string base = dbg->dump_dir + "/win_" + std::to_string(i) + "_" + std::to_string(j);
        dbg->save_window(base + "_x.npy", x.data() + k * C * plane, C * plane,
                         {static_cast<size_t>(C), static_cast<size_t>(win), static_cast<size_t>(win)}, stream);
        dbg->save_window(base + "_reg.npy", reg.data() + k * plane, plane,
                         {static_cast<size_t>(win), static_cast<size_t>(win)}, stream);
        dbg->save_window(base + "_seg.npy", seg.data() + k * plane, plane,
                         {static_cast<size_t>(win), static_cast<size_t>(win)}, stream);
      }
    }
  }
  DeviceBuffer<uint8_t> valid_d;
  valid_d.upload(valid.data(), valid.size(), stream);
  finalize_height(acc.data(), H, W, valid_d.data(), h_steps, w_steps, stride, ws, mask.data.data(), mask.width,
                  mrow.data(), mcol.data(), stream);
  if (dbg) dbg->windows_run = run_list;
  if (dbg && dbg->height_work) {
    dbg->height_work->allocate(1, H, W, kWorkingRes);
    CD_CUDA_CHECK(cudaMemcpyAsync(dbg->height_work->data.data(), acc.data(), acc.bytes(), cudaMemcpyDeviceToDevice,
                                  stream));
  }
  DeviceRaster<float> out = resample_grid(acc.data(), H, W, kWorkingRes, kOutputRes, stream);
  CD_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace height

DeviceRaster<float> run_cloud_height(const Scene& scene, const DeviceRaster<uint8_t>& mask, TrtEngine& engine,
                                     cudaStream_t stream) {
  return height::run(scene, mask, engine, stream);
}

}  // namespace cd
