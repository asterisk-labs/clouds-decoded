// Cloud mask configuration and test diagnostics.
#pragma once

#include <cstdint>
#include <vector>

#include "cd/common.hpp"
#include "cd/scene.hpp"
#include "cd/trt.hpp"

namespace cd::mask {

// CloudMaskConfig defaults and model geometry.
inline constexpr int kPatch = 512;          // SegFormer window
inline constexpr int kStride = 170;         // CloudMaskConfig.stride
inline constexpr int kClasses = 4;          // clear, thick, thin, shadow
inline constexpr int kLogitSize = 128;      // SegFormer logits are 1/4 of the window
inline constexpr int kShadowRadius = 50;    // shadow_reclassify_radius
inline constexpr float kCloudThreshold = 0.2f;  // cloud_mask_threshold, classes [1, 2]
inline constexpr double kWorkingRes = 15.0;     // working_resolution (m)

// Optional intermediate products for tests.
struct Debug {
  bool keep_stack = false;   // 13 x H x W reflectance at the working resolution
  bool keep_logits = false;  // windows x 4 x 128 x 128 raw model outputs
  bool keep_probs = false;   // 4 x H x W averaged class probabilities
  // Model inputs (13 x 512 x 512) of these window indices (i * n_wj + j),
  // copied from the TensorRT batch buffer into `windows`.
  std::vector<int> window_ids;
  DeviceBuffer<float> windows;
  DeviceBuffer<float> stack;
  DeviceBuffer<float> logits;
  DeviceBuffer<float> probs;
  DeviceBuffer<uint8_t> categorical;  // argmax before the shadow reclassification
  int height = 0, width = 0, n_windows = 0, batch = 0;
};

// Same as cd::run_cloud_mask, with optional intermediates.
DeviceRaster<uint8_t> run_cloud_mask_ex(const Scene& scene, TrtEngine& engine, cudaStream_t stream,
                                        Debug* dbg);

}  // namespace cd::mask
