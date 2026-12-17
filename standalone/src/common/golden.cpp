#include "cd/golden.hpp"

#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>

#include "cd/npy.hpp"

namespace cd {

Scene load_golden_scene(const std::string& dir, cudaStream_t stream) {
  Scene s;
  std::ifstream meta(dir + "/meta.txt");
  if (!meta) throw std::runtime_error("scene: cannot open " + dir + "/meta.txt");
  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(meta, line)) {
    auto sp = line.find(' ');
    if (sp != std::string::npos) kv[line.substr(0, sp)] = line.substr(sp + 1);
  }
  auto num = [&](const std::string& k) { return std::stod(kv.at(k)); };
  s.safe_dir = kv["safe"];
  s.product_uri = kv["product_uri"];
  s.orbit_type = kv["orbit_type"];
  s.sensing_time = kv["sensing_time"];
  s.geo.epsg = static_cast<int>(num("epsg"));
  s.geo.x0 = num("x0");
  s.geo.y0 = num("y0");
  s.quantification = static_cast<float>(num("quantification_value"));
  s.sun_zenith = num("sun_zenith");
  s.sun_azimuth = num("sun_azimuth");
  s.view_zenith = num("view_zenith");
  s.view_azimuth = num("view_azimuth");
  s.image_azimuth = num("image_azimuth");
  s.latitude = num("latitude");
  s.longitude = num("longitude");

  for (const char* name : kBandNames) {
    Band b;
    b.name = name;
    b.res_m = band_resolution(name);
    NpyArray dn = load_npy(dir + "/bands/" + b.name + ".npy");
    if (dn.dtype != "<u2" || dn.shape.size() != 2)
      throw std::runtime_error("scene: invalid band array " + b.name);
    b.height = static_cast<int>(dn.shape[0]);
    b.width = static_cast<int>(dn.shape[1]);
    b.dn.upload(dn.as<uint16_t>(), dn.count(), stream);
    NpyArray det = load_npy(dir + "/footprints/" + b.name + ".npy");
    if (det.dtype != "|u1" || det.count() != dn.count())
      throw std::runtime_error("scene: invalid footprint array " + b.name);
    b.detector.upload(det.as<uint8_t>(), det.count(), stream);
    auto off = kv.find("offset_" + b.name);
    b.add_offset = off == kv.end() ? 0.0f : std::stof(off->second);
    s.bands.push_back(std::move(b));
  }
  return s;
}

}  // namespace cd
