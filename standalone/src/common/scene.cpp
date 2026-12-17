#include "cd/scene.hpp"

#include <map>
#include <stdexcept>

namespace cd {

int band_resolution(const std::string& name) {
  static const std::map<std::string, int> res = {
      {"B01", 60}, {"B02", 10}, {"B03", 10}, {"B04", 10}, {"B05", 20}, {"B06", 20}, {"B07", 20},
      {"B08", 10}, {"B8A", 20}, {"B09", 60}, {"B10", 60}, {"B11", 20}, {"B12", 20}};
  auto it = res.find(name);
  if (it == res.end()) throw std::runtime_error("scene: unknown band " + name);
  return it->second;
}

const Band& Scene::band(const std::string& name) const {
  for (const Band& b : bands)
    if (b.name == name) return b;
  throw std::runtime_error("scene: band not found: " + name);
}

}  // namespace cd
