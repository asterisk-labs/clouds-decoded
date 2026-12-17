// CUDA resources, rasters and timing shared by the standalone pipeline.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CD_CUDA_CHECK(expr)                                                     \
  do {                                                                          \
    cudaError_t cd_err_ = (expr);                                               \
    if (cd_err_ != cudaSuccess) {                                               \
      throw std::runtime_error(std::string("CUDA error: ") +                    \
                               cudaGetErrorString(cd_err_) + " at " __FILE__    \
                               ":" + std::to_string(__LINE__) + " in " #expr);  \
    }                                                                           \
  } while (0)

#define CD_CUDA_CHECK_LAUNCH() CD_CUDA_CHECK(cudaGetLastError())

namespace cd {

class CudaStream {
 public:
  explicit CudaStream(unsigned flags = cudaStreamDefault) {
    CD_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
  }
  ~CudaStream() { cudaStreamDestroy(stream_); }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

class CudaEvent {
 public:
  explicit CudaEvent(unsigned flags = cudaEventDefault) {
    CD_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
  }
  ~CudaEvent() { cudaEventDestroy(event_); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  cudaEvent_t get() const noexcept { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

template <class T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) { resize(n); }
  ~DeviceBuffer() { reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), n_(std::exchange(o.n_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = std::exchange(o.ptr_, nullptr);
      n_ = std::exchange(o.n_, 0);
    }
    return *this;
  }

  // Reallocates (contents are lost) unless the size is unchanged.
  void resize(size_t n) {
    if (n == n_) return;
    reset();
    if (n) {
      CD_CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T)));
      n_ = n;
    }
  }
  void reset() noexcept {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = 0;
  }
  void fill_zero(cudaStream_t s = nullptr) {
    if (n_) CD_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes(), s));
  }
  void upload(const T* src, size_t n, cudaStream_t s = nullptr) {
    resize(n);
    if (n) CD_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice, s));
    CD_CUDA_CHECK(cudaStreamSynchronize(s));
  }
  std::vector<T> download(cudaStream_t s = nullptr) const {
    std::vector<T> out(n_);
    if (n_) CD_CUDA_CHECK(cudaMemcpyAsync(out.data(), ptr_, bytes(), cudaMemcpyDeviceToHost, s));
    CD_CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return n_; }
  size_t bytes() const noexcept { return n_ * sizeof(T); }
  bool empty() const noexcept { return n_ == 0; }

 private:
  T* ptr_ = nullptr;
  size_t n_ = 0;
};

// North-up georeference of the tile: EPSG code and upper-left corner in
// metres. The pixel size belongs to each raster (res_m).
struct GeoRef {
  int epsg = 0;
  double x0 = 0.0;
  double y0 = 0.0;
};

// Band-sequential raster (bands x height x width, row-major) in device memory.
template <class T>
struct DeviceRaster {
  DeviceBuffer<T> data;
  int bands = 1;
  int height = 0;
  int width = 0;
  double res_m = 0.0;

  size_t plane() const { return static_cast<size_t>(height) * width; }
  void allocate(int b, int h, int w, double res) {
    bands = b;
    height = h;
    width = w;
    res_m = res;
    data.resize(static_cast<size_t>(b) * h * w);
  }
};

// Same layout in host memory.
template <class T>
struct HostRaster {
  std::vector<T> data;
  int bands = 1;
  int height = 0;
  int width = 0;
  double res_m = 0.0;

  size_t plane() const { return static_cast<size_t>(height) * width; }
};

template <class T>
HostRaster<T> to_host(const DeviceRaster<T>& r, cudaStream_t s = nullptr) {
  HostRaster<T> h;
  h.data = r.data.download(s);
  h.bands = r.bands;
  h.height = r.height;
  h.width = r.width;
  h.res_m = r.res_m;
  return h;
}

// Queued GPU work counts only when its stream is synchronized in the scope.
class StageTimer {
 public:
  explicit StageTimer(std::string name)
      : name_(std::move(name)), t0_(std::chrono::steady_clock::now()) {}
  ~StageTimer() {
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    std::fprintf(stderr, "[%s] %.3f s\n", name_.c_str(), s);
  }
  StageTimer(const StageTimer&) = delete;
  StageTimer& operator=(const StageTimer&) = delete;

 private:
  std::string name_;
  std::chrono::steady_clock::time_point t0_;
};

}  // namespace cd
