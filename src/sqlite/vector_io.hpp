// Conversions between SQL values and float32 vectors.
#pragma once

#include <string>
#include <vector>

#include "sqlite_api.hpp"

namespace veclite::sql {

// Accepts a BLOB of little-endian float32 values or JSON text "[1, 2.5, -3]".
// Rejects NaN/Inf and empty vectors. Returns false and sets err on failure.
bool parse_vector(sqlite3_value* v, std::vector<float>& out, std::string& err);
// Parses JSON array text into floats.
bool parse_json_vector(const char* s, size_t n, std::vector<float>& out, std::string& err);
std::string to_json(const float* x, size_t n);

}  // namespace veclite::sql
