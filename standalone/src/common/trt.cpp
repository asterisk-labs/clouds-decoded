#include "cd/trt.hpp"

#include <NvInferRuntime.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace cd {

namespace {

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) std::fprintf(stderr, "[TensorRT] %s\n", msg);
  }
};

Logger& logger() {
  static Logger l;
  return l;
}

}  // namespace

struct TrtEngine::Impl {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::string path;
};

TrtEngine::TrtEngine(const std::string& plan_path) : impl_(std::make_unique<Impl>()) {
  impl_->path = plan_path;
  std::ifstream f(plan_path, std::ios::binary);
  if (!f) throw std::runtime_error("TensorRT: cannot open engine " + plan_path);
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  impl_->runtime.reset(nvinfer1::createInferRuntime(logger()));
  if (!impl_->runtime) throw std::runtime_error("TensorRT: createInferRuntime failed");
  impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!impl_->engine) throw std::runtime_error("TensorRT: cannot deserialize " + plan_path);
  impl_->context.reset(impl_->engine->createExecutionContext());
  if (!impl_->context) throw std::runtime_error("TensorRT: createExecutionContext failed");
}

TrtEngine::~TrtEngine() = default;

void TrtEngine::set_input_shape(const std::string& name, const std::vector<int64_t>& shape) {
  nvinfer1::Dims d{};
  d.nbDims = static_cast<int32_t>(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) d.d[i] = shape[i];
  if (!impl_->context->setInputShape(name.c_str(), d))
    throw std::runtime_error("TensorRT: bad input shape for " + name + " in " + impl_->path);
}

std::vector<int64_t> TrtEngine::shape(const std::string& name) const {
  nvinfer1::Dims d = impl_->context->getTensorShape(name.c_str());
  if (d.nbDims < 0) throw std::runtime_error("TensorRT: unknown tensor " + name);
  return std::vector<int64_t>(d.d, d.d + d.nbDims);
}

int64_t TrtEngine::max_dim(const std::string& name, int dim) const {
  nvinfer1::Dims d = impl_->engine->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
  if (dim < 0 || dim >= d.nbDims) throw std::runtime_error("TensorRT: bad dim for " + name);
  return d.d[dim];
}

void TrtEngine::set_tensor(const std::string& name, void* device_ptr) {
  if (!impl_->context->setTensorAddress(name.c_str(), device_ptr))
    throw std::runtime_error("TensorRT: cannot bind tensor " + name);
}

void TrtEngine::enqueue(cudaStream_t stream) {
  if (!impl_->context->enqueueV3(stream)) throw std::runtime_error("TensorRT: enqueueV3 failed for " + impl_->path);
}

}  // namespace cd
