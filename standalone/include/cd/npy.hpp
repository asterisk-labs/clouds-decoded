// Little-endian, C-order .npy IO for tests and reference data.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cd {

struct NpyArray {
  std::string dtype;           // numpy descr, e.g. "<u2", "|u1", "<f4", "<f8"
  std::vector<size_t> shape;
  std::vector<uint8_t> bytes;  // raw little-endian payload

  size_t count() const;
  template <class T>
  const T* as() const { return reinterpret_cast<const T*>(bytes.data()); }
};

NpyArray load_npy(const std::string& path);

// dtype is chosen from T: uint8_t, uint16_t, int32_t, float, double.
template <class T>
void save_npy(const std::string& path, const T* data, const std::vector<size_t>& shape);

}  // namespace cd
