#include "vector_io.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace veclite::sql {

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Locale-independent number parser (JSON number grammar, lenient on
// leading '+' and leading '.'). Returns false on malformed input.
bool parse_number(const char*& p, const char* end, double& out) {
  bool neg = false;
  if (p < end && (*p == '-' || *p == '+')) {
    neg = *p == '-';
    ++p;
  }
  double mant = 0;
  int exp10 = 0;
  bool digits = false;
  while (p < end && *p >= '0' && *p <= '9') {
    if (mant < 1e18)
      mant = mant * 10 + (*p - '0');
    else
      ++exp10;
    ++p;
    digits = true;
  }
  if (p < end && *p == '.') {
    ++p;
    while (p < end && *p >= '0' && *p <= '9') {
      if (mant < 1e18) {
        mant = mant * 10 + (*p - '0');
        --exp10;
      }
      ++p;
      digits = true;
    }
  }
  if (!digits) return false;
  if (p < end && (*p == 'e' || *p == 'E')) {
    ++p;
    bool eneg = false;
    if (p < end && (*p == '-' || *p == '+')) {
      eneg = *p == '-';
      ++p;
    }
    int e = 0;
    bool edigits = false;
    while (p < end && *p >= '0' && *p <= '9') {
      if (e < 10000) e = e * 10 + (*p - '0');
      ++p;
      edigits = true;
    }
    if (!edigits) return false;
    exp10 += eneg ? -e : e;
  }
  out = mant * std::pow(10.0, exp10);
  if (neg) out = -out;
  return true;
}

}  // namespace

bool parse_json_vector(const char* s, size_t n, std::vector<float>& out, std::string& err) {
  out.clear();
  const char* p = s;
  const char* end = s + n;
  while (p < end && is_space(*p)) ++p;
  if (p >= end || *p != '[') {
    err = "vector text must be a JSON array like [1.0, 2.0]";
    return false;
  }
  ++p;
  while (p < end && is_space(*p)) ++p;
  if (p < end && *p == ']') {
    err = "vector must not be empty";
    return false;
  }
  while (true) {
    while (p < end && is_space(*p)) ++p;
    double v;
    if (!parse_number(p, end, v)) {
      err = "invalid number in vector JSON";
      return false;
    }
    const float f = float(v);
    if (!std::isfinite(f)) {
      err = "vector values must be finite";
      return false;
    }
    out.push_back(f);
    while (p < end && is_space(*p)) ++p;
    if (p < end && *p == ',') {
      ++p;
      continue;
    }
    if (p < end && *p == ']') {
      ++p;
      break;
    }
    err = "expected ',' or ']' in vector JSON";
    return false;
  }
  while (p < end && is_space(*p)) ++p;
  if (p != end) {
    err = "unexpected text after vector JSON";
    return false;
  }
  return true;
}

bool parse_vector(sqlite3_value* v, std::vector<float>& out, std::string& err) {
  switch (sqlite3_value_type(v)) {
    case SQLITE_BLOB: {
      const int n = sqlite3_value_bytes(v);
      const void* b = sqlite3_value_blob(v);
      if (n <= 0 || n % 4 != 0) {
        err = "vector blob size must be a positive multiple of 4 bytes (float32)";
        return false;
      }
      out.resize(size_t(n) / 4);
      std::memcpy(out.data(), b, size_t(n));
      for (float f : out) {
        if (!std::isfinite(f)) {
          err = "vector values must be finite";
          return false;
        }
      }
      return true;
    }
    case SQLITE_TEXT: {
      const char* s = reinterpret_cast<const char*>(sqlite3_value_text(v));
      const int n = sqlite3_value_bytes(v);
      return parse_json_vector(s, size_t(n), out, err);
    }
    case SQLITE_NULL:
      err = "vector must not be NULL";
      return false;
    default:
      err = "vector must be a float32 BLOB or JSON text";
      return false;
  }
}

std::string to_json(const float* x, size_t n) {
  std::string s = "[";
  char buf[32];
  for (size_t i = 0; i < n; ++i) {
    if (i) s += ',';
    std::snprintf(buf, sizeof(buf), "%.9g", double(x[i]));
    // Some C locales print a decimal comma; JSON needs a dot.
    for (char* p = buf; *p; ++p)
      if (*p == ',') *p = '.';
    s += buf;
  }
  s += ']';
  return s;
}

}  // namespace veclite::sql
