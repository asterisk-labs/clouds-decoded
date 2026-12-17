// Loader for test scenes dumped by the Python reference pipeline.
#pragma once

#include "cd/scene.hpp"

namespace cd {

Scene load_golden_scene(const std::string& golden_dir, cudaStream_t stream = nullptr);

}  // namespace cd
