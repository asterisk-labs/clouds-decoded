// Sentinel-2 metadata XML reader with ElementTree-style tag lookups.
#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cd::io {

struct XmlNode {
  std::string name;
  std::vector<std::pair<std::string, std::string>> attrs;
  std::string text;  // character data before the first child (ElementTree .text)
  std::vector<XmlNode> children;

  const std::string* attr(std::string_view key) const;
  const XmlNode* child(std::string_view tag) const;
  std::vector<const XmlNode*> children_named(std::string_view tag) const;
  // Descendant searches use document order, as in ElementTree.
  const XmlNode* find(std::string_view tag) const;
  std::vector<const XmlNode*> find_all(std::string_view tag) const;
};

// `what` names the source in parse errors.
XmlNode parse_xml(std::string_view doc, const std::string& what = "xml");
XmlNode read_xml_file(const std::string& path);

// Python float(text): surrounding whitespace allowed, nothing else.
double xml_to_double(const std::string& text, const std::string& what);

}  // namespace cd::io
