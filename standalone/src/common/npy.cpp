#include "cd/npy.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace cd {

size_t NpyArray::count() const {
  size_t n = 1;
  for (size_t d : shape) n *= d;
  return n;
}

static size_t dtype_size(const std::string& d) {
  if (d.size() < 3) throw std::runtime_error("npy: bad dtype " + d);
  return static_cast<size_t>(std::stoul(d.substr(2)));
}

NpyArray load_npy(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("npy: cannot open " + path);
  char magic[6];
  f.read(magic, 6);
  if (!f) throw std::runtime_error("npy: truncated magic: " + path);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("npy: not a .npy file: " + path);
  uint8_t ver[2];
  f.read(reinterpret_cast<char*>(ver), 2);
  if (!f) throw std::runtime_error("npy: truncated version: " + path);
  uint32_t hlen = 0;
  if (ver[0] == 1 && ver[1] == 0) {
    uint8_t b[2];
    f.read(reinterpret_cast<char*>(b), 2);
    if (!f) throw std::runtime_error("npy: truncated header length: " + path);
    hlen = b[0] | (b[1] << 8);
  } else if ((ver[0] == 2 || ver[0] == 3) && ver[1] == 0) {
    uint8_t b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    if (!f) throw std::runtime_error("npy: truncated header length: " + path);
    hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<uint32_t>(b[3]) << 24);
  } else {
    throw std::runtime_error("npy: unsupported version " + std::to_string(ver[0]) + "." +
                             std::to_string(ver[1]) + ": " + path);
  }
  std::string header(hlen, '\0');
  f.read(header.data(), hlen);
  if (!f) throw std::runtime_error("npy: truncated header: " + path);

  NpyArray a;
  auto descr_pos = header.find("'descr':");
  if (descr_pos == std::string::npos) throw std::runtime_error("npy: missing dtype: " + path);
  auto q1 = header.find('\'', descr_pos + 8);
  if (q1 == std::string::npos) throw std::runtime_error("npy: missing dtype: " + path);
  auto q2 = header.find('\'', q1 + 1);
  if (q2 == std::string::npos || q2 == q1 + 1) throw std::runtime_error("npy: missing dtype: " + path);
  a.dtype = header.substr(q1 + 1, q2 - q1 - 1);
  if (a.dtype[0] == '>') throw std::runtime_error("npy: big-endian data not supported: " + path);
  if (header.find("'fortran_order': True") != std::string::npos)
    throw std::runtime_error("npy: Fortran order not supported: " + path);
  auto shape_pos = header.find("'shape':");
  if (shape_pos == std::string::npos) throw std::runtime_error("npy: missing shape: " + path);
  auto s1 = header.find('(', shape_pos);
  if (s1 == std::string::npos) throw std::runtime_error("npy: missing shape: " + path);
  auto s2 = header.find(')', s1);
  if (s2 == std::string::npos) throw std::runtime_error("npy: missing shape: " + path);
  std::string dims = header.substr(s1 + 1, s2 - s1 - 1);
  size_t pos = 0;
  while (pos < dims.size()) {
    size_t comma = dims.find(',', pos);
    std::string tok = dims.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (tok.find_first_of("0123456789") != std::string::npos) a.shape.push_back(std::stoull(tok));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  size_t nbytes = a.count() * dtype_size(a.dtype);
  a.bytes.resize(nbytes);
  f.read(reinterpret_cast<char*>(a.bytes.data()), static_cast<std::streamsize>(nbytes));
  if (!f) throw std::runtime_error("npy: truncated data: " + path);
  return a;
}

template <class T> static const char* descr();
template <> const char* descr<uint8_t>() { return "|u1"; }
template <> const char* descr<uint16_t>() { return "<u2"; }
template <> const char* descr<int32_t>() { return "<i4"; }
template <> const char* descr<float>() { return "<f4"; }
template <> const char* descr<double>() { return "<f8"; }

template <class T>
void save_npy(const std::string& path, const T* data, const std::vector<size_t>& shape) {
  std::string sh = "(";
  size_t n = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
    n *= shape[i];
  }
  sh += ")";
  std::string header = std::string("{'descr': '") + descr<T>() + "', 'fortran_order': False, 'shape': " + sh + ", }";
  size_t total = 10 + header.size() + 1;
  header.append((64 - total % 64) % 64, ' ');
  header += '\n';
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("npy: cannot write " + path);
  f.write("\x93NUMPY\x01\x00", 8);
  uint16_t hlen = static_cast<uint16_t>(header.size());
  char hb[2] = {static_cast<char>(hlen & 0xff), static_cast<char>(hlen >> 8)};
  f.write(hb, 2);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(T)));
  if (!f) throw std::runtime_error("npy: write failed " + path);
}

template void save_npy<uint8_t>(const std::string&, const uint8_t*, const std::vector<size_t>&);
template void save_npy<uint16_t>(const std::string&, const uint16_t*, const std::vector<size_t>&);
template void save_npy<int32_t>(const std::string&, const int32_t*, const std::vector<size_t>&);
template void save_npy<float>(const std::string&, const float*, const std::vector<size_t>&);
template void save_npy<double>(const std::string&, const double*, const std::vector<size_t>&);

}  // namespace cd
