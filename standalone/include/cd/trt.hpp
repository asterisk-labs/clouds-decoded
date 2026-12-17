// Thin wrapper around a serialized TensorRT engine (plan file).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cd {

class TrtEngine {
 public:
  explicit TrtEngine(const std::string& plan_path);
  ~TrtEngine();
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  // Shape of the next run for a dynamic input, e.g. {batch, 13, 512, 512}.
  void set_input_shape(const std::string& name, const std::vector<int64_t>& shape);
  std::vector<int64_t> shape(const std::string& name) const;
  // Largest value allowed for dimension `dim` of input `name` (optimization profile 0).
  int64_t max_dim(const std::string& name, int dim) const;
  void set_tensor(const std::string& name, void* device_ptr);
  void enqueue(cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cd
