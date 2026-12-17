// Props stage internals exposed for parity tests.
#pragma once

#include <array>

#include "cd/common.hpp"
#include "cd/scene.hpp"
#include "cd/trt.hpp"

namespace cd::props {

// refl2prop DEFAULT_BANDS, in the order of the network input. RefocusConfig
// refocuses exactly these bands (B09 and B10 are not used).
inline constexpr std::array<const char*, 11> kPropBands = {
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"};
inline constexpr int kNumFeatures = 2 * 11 + 5;

// RefocusProcessor(RefocusConfig()).process(scene, height): each band warped
// at its native resolution with the parallax offsets of `height`, then
// resampled to 60 m as skimage.transform.resize does (B02, the reference
// band, only resampled). Result: raw DN as uint16, 11 x H60 x W60 in
// kPropBands order, exactly the arrays Python keeps in the refocused scene.
DeviceRaster<uint16_t> refocus(const Scene& scene, const DeviceRaster<float>& height,
                               cudaStream_t stream);

// Network input of the pixels that are inverted (height > 0): row k of `x`
// (27 floats) belongs to pixel index[k] of the 60 m grid.
struct Features {
  DeviceBuffer<float> x;
  DeviceBuffer<int> index;
  int n = 0;
};

Features build_features(const Scene& scene, const DeviceRaster<uint16_t>& refocused,
                        const DeviceRaster<float>& height, const DeviceRaster<float>& albedo,
                        cudaStream_t stream);

// Runs the network on `f` and writes properties.tif: 5 x H x W float32
// (tau, ice_liq_ratio, r_eff_liq, r_eff_ice, uncertainty), NaN where the
// height is not > 0.
DeviceRaster<float> invert(const Features& f, int height, int width, double res_m,
                           TrtEngine& engine, cudaStream_t stream);

}  // namespace cd::props
