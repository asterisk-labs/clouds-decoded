#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace cd {

// NumPy casts DN to float32, then rounds the addition and division separately.
__device__ __forceinline__ float reflectance(uint16_t dn, float offset, float quant) {
  return __fdiv_rn(__fadd_rn(static_cast<float>(dn), offset), quant);
}

}  // namespace cd
