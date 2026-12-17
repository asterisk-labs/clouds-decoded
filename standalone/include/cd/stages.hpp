// Pipeline stage contracts.
#pragma once

#include <string>
#include <vector>

#include "cd/common.hpp"
#include "cd/scene.hpp"
#include "cd/trt.hpp"

namespace cd {

// 13 bands and detector maps on their native 10/20/60 m grids.
// Python: shared_utils/data/sentinel.py
Scene read_safe(const std::string& safe_dir, cudaStream_t stream);

}  // namespace cd
