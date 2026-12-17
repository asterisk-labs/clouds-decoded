// Batched JPEG2000 decoding on the GPU with the nvImageCodec C API
// (nvJPEG2000 backend only, no CPU fallback).
#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

namespace cd::io {

struct Jp2Info {
  int height = 0;
  int width = 0;
  int bytes_per_sample = 0;  // 1 (uint8) or 2 (uint16)
  int precision = 0;         // significant bits, e.g. 15 for the L1C bands
};

struct Jp2Options {
  // nvImageCodec max_num_cpu_threads; four match the A100 measurements
  // without tuning the other settings.
  int cpu_threads = 4;
  int parallel_tiles = 0;      // nvjpeg2k_cuda_decoder:num_parallel_tiles (0: library default)
  int cuda_streams = 0;        // nvImageCodec num_cuda_streams (0: library default)
  bool largest_first = true;   // submit the batch by decreasing file size
  bool pooled_memory = true;   // recycle nvJPEG2000 work buffers (see jp2_gpu.cpp)
};

// Owns one nvImageCodec instance with only the nvJPEG2000 extension loaded and
// one GPU-only decoder. Not thread-safe; one object per thread.
class Jp2Decoder {
 public:
  explicit Jp2Decoder(const Jp2Options& opt = {});
  ~Jp2Decoder();
  Jp2Decoder(const Jp2Decoder&) = delete;
  Jp2Decoder& operator=(const Jp2Decoder&) = delete;

  // Parses the headers of `paths` (single component, unsigned 8 or 16 bit)
  // and keeps the code streams open for decode(). Replaces any previous set.
  std::vector<Jp2Info> open(const std::vector<std::string>& paths);

  // Decodes every opened file in one batch into dst[i] (device memory,
  // row-major, height x width samples without padding). The results are
  // ready on `stream` when this returns; the call blocks until nvImageCodec
  // has queued all work. Throws if any image fails.
  void decode(const std::vector<void*>& dst, cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cd::io
