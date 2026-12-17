#include "xml.hpp"

#include <charconv>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <system_error>

namespace cd::io {

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool is_name_char(char c) {
  switch (c) {
    case ' ': case '\t': case '\n': case '\r': case '<': case '>': case '/': case '=':
    case '?': case '!': case '"': case '\'':
      return false;
    default:
      return true;
  }
}

[[noreturn]] void fail(const std::string& what, size_t pos, const std::string& msg) {
  throw std::runtime_error("xml: " + what + ": " + msg + " at byte " + std::to_string(pos));
}

void append_utf8(std::string& out, unsigned long cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

void append_decoded(std::string& out, std::string_view s, const std::string& what, size_t base) {
  size_t i = 0;
  while (i < s.size()) {
    size_t amp = s.find('&', i);
    if (amp == std::string_view::npos) {
      out.append(s.substr(i));
      return;
    }
    out.append(s.substr(i, amp - i));
    size_t semi = s.find(';', amp);
    if (semi == std::string_view::npos) fail(what, base + amp, "unterminated entity");
    std::string_view ent = s.substr(amp + 1, semi - amp - 1);
    if (ent == "lt") out += '<';
    else if (ent == "gt") out += '>';
    else if (ent == "amp") out += '&';
    else if (ent == "quot") out += '"';
    else if (ent == "apos") out += '\'';
    else if (ent.size() > 1 && ent[0] == '#') {
      bool hex = ent[1] == 'x' || ent[1] == 'X';
      std::string_view digits = ent.substr(hex ? 2 : 1);
      unsigned long cp = 0;
      auto r = std::from_chars(digits.data(), digits.data() + digits.size(), cp, hex ? 16 : 10);
      if (digits.empty() || r.ec != std::errc() || r.ptr != digits.data() + digits.size() || cp > 0x10FFFF)
        fail(what, base + amp, "bad character reference");
      append_utf8(out, cp);
    } else {
      fail(what, base + amp, "unknown entity &" + std::string(ent) + ";");
    }
    i = semi + 1;
  }
}

std::string_view trim(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && is_space(s[b])) ++b;
  while (e > b && is_space(s[e - 1])) --e;
  return s.substr(b, e - b);
}

template <class F>
void walk_descendants(const XmlNode& root, F&& visit) {
  std::vector<const XmlNode*> stack;
  for (auto it = root.children.rbegin(); it != root.children.rend(); ++it) stack.push_back(&*it);
  while (!stack.empty()) {
    const XmlNode* n = stack.back();
    stack.pop_back();
    if (!visit(*n)) return;
    for (auto it = n->children.rbegin(); it != n->children.rend(); ++it) stack.push_back(&*it);
  }
}

}  // namespace

const std::string* XmlNode::attr(std::string_view key) const {
  for (const auto& [k, v] : attrs)
    if (k == key) return &v;
  return nullptr;
}

const XmlNode* XmlNode::child(std::string_view tag) const {
  for (const XmlNode& c : children)
    if (c.name == tag) return &c;
  return nullptr;
}

std::vector<const XmlNode*> XmlNode::children_named(std::string_view tag) const {
  std::vector<const XmlNode*> out;
  for (const XmlNode& c : children)
    if (c.name == tag) out.push_back(&c);
  return out;
}

const XmlNode* XmlNode::find(std::string_view tag) const {
  const XmlNode* found = nullptr;
  walk_descendants(*this, [&](const XmlNode& n) {
    if (n.name == tag) {
      found = &n;
      return false;
    }
    return true;
  });
  return found;
}

std::vector<const XmlNode*> XmlNode::find_all(std::string_view tag) const {
  std::vector<const XmlNode*> out;
  walk_descendants(*this, [&](const XmlNode& n) {
    if (n.name == tag) out.push_back(&n);
    return true;
  });
  return out;
}

XmlNode parse_xml(std::string_view d, const std::string& what) {
  XmlNode root;
  bool have_root = false;
  // Open elements. Each pointer stays valid while the element is open: only
  // the innermost open element gains children.
  std::vector<XmlNode*> open;
  const size_t n = d.size();
  size_t i = 0;
  if (d.substr(0, 3) == "\xEF\xBB\xBF") i = 3;  // UTF-8 byte order mark

  while (i < n) {
    if (d[i] != '<') {
      size_t lt = d.find('<', i);
      if (lt == std::string_view::npos) lt = n;
      std::string_view chunk = d.substr(i, lt - i);
      if (!open.empty()) {
        if (open.back()->children.empty()) append_decoded(open.back()->text, chunk, what, i);
      } else if (!trim(chunk).empty()) {
        fail(what, i, "text outside the root element");
      }
      i = lt;
      continue;
    }
    if (d.compare(i, 4, "<!--") == 0) {
      size_t e = d.find("-->", i + 4);
      if (e == std::string_view::npos) fail(what, i, "unterminated comment");
      i = e + 3;
      continue;
    }
    if (d.compare(i, 9, "<![CDATA[") == 0) {
      size_t e = d.find("]]>", i + 9);
      if (e == std::string_view::npos) fail(what, i, "unterminated CDATA section");
      if (open.empty()) fail(what, i, "CDATA outside the root element");
      if (open.back()->children.empty()) open.back()->text.append(d.substr(i + 9, e - i - 9));
      i = e + 3;
      continue;
    }
    if (d.compare(i, 2, "<?") == 0) {
      size_t e = d.find("?>", i + 2);
      if (e == std::string_view::npos) fail(what, i, "unterminated processing instruction");
      i = e + 2;
      continue;
    }
    if (d.compare(i, 2, "<!") == 0) {
      // DOCTYPE without an internal subset (not used by these files).
      size_t e = d.find('>', i + 2);
      if (e == std::string_view::npos) fail(what, i, "unterminated declaration");
      i = e + 1;
      continue;
    }
    if (d.compare(i, 2, "</") == 0) {
      size_t e = d.find('>', i + 2);
      if (e == std::string_view::npos) fail(what, i, "unterminated end tag");
      std::string_view name = trim(d.substr(i + 2, e - i - 2));
      if (open.empty() || open.back()->name != name)
        fail(what, i, "unexpected end tag </" + std::string(name) + ">");
      open.pop_back();
      i = e + 1;
      continue;
    }

    size_t p = i + 1;
    const size_t name_begin = p;
    while (p < n && is_name_char(d[p])) ++p;
    if (p == name_begin) fail(what, i, "missing element name");
    XmlNode node;
    node.name.assign(d.substr(name_begin, p - name_begin));
    bool self_closing = false;
    for (;;) {
      while (p < n && is_space(d[p])) ++p;
      if (p >= n) fail(what, i, "unterminated start tag");
      if (d[p] == '>') {
        ++p;
        break;
      }
      if (d[p] == '/') {
        if (p + 1 < n && d[p + 1] == '>') {
          self_closing = true;
          p += 2;
          break;
        }
        fail(what, p, "stray '/' in start tag");
      }
      const size_t key_begin = p;
      while (p < n && is_name_char(d[p])) ++p;
      if (p == key_begin) fail(what, p, "bad attribute name");
      std::string key(d.substr(key_begin, p - key_begin));
      while (p < n && is_space(d[p])) ++p;
      if (p >= n || d[p] != '=') fail(what, p, "expected '=' after attribute " + key);
      ++p;
      while (p < n && is_space(d[p])) ++p;
      if (p >= n || (d[p] != '"' && d[p] != '\'')) fail(what, p, "expected quoted value for attribute " + key);
      const char quote = d[p++];
      size_t value_end = d.find(quote, p);
      if (value_end == std::string_view::npos) fail(what, p, "unterminated attribute value");
      std::string value;
      append_decoded(value, d.substr(p, value_end - p), what, p);
      node.attrs.emplace_back(std::move(key), std::move(value));
      p = value_end + 1;
    }

    XmlNode* placed = nullptr;
    if (open.empty()) {
      if (have_root) fail(what, i, "second root element <" + node.name + ">");
      root = std::move(node);
      have_root = true;
      placed = &root;
    } else {
      open.back()->children.push_back(std::move(node));
      placed = &open.back()->children.back();
    }
    if (!self_closing) open.push_back(placed);
    i = p;
  }
  if (!have_root) fail(what, n, "no root element");
  if (!open.empty()) fail(what, n, "element <" + open.back()->name + "> is not closed");
  return root;
}

XmlNode read_xml_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("xml: cannot open " + path);
  std::string doc((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (f.bad()) throw std::runtime_error("xml: cannot read " + path);
  return parse_xml(doc, path);
}

double xml_to_double(const std::string& text, const std::string& what) {
  std::string_view s = trim(text);
  if (!s.empty() && s[0] == '+') s.remove_prefix(1);
  double v = 0.0;
  auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  if (s.empty() || r.ec != std::errc() || r.ptr != s.data() + s.size())
    throw std::runtime_error("xml: " + what + ": not a number: '" + text + "'");
  return v;
}

}  // namespace cd::io
