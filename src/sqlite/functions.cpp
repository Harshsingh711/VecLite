// Scalar SQL functions:
//   veclite_version()                  -> '0.1.0'
//   veclite_simd()                     -> 'avx2' | 'neon' | 'scalar'
//   veclite_distance(a, b [, metric])  -> distance ('l2' default, 'cosine', 'ip')
//   veclite_normalize(v)               -> unit-length float32 blob
//   veclite_from_json(text)            -> float32 blob
//   veclite_to_json(v)                 -> JSON array text
//   veclite_info(table)                -> JSON object with index statistics
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "veclite/common.hpp"
#include "veclite/simd.hpp"
#include "vector_io.hpp"
#include "vtab.hpp"

namespace veclite::sql {

namespace {

bool arg_vector(sqlite3_context* ctx, sqlite3_value* v, std::vector<float>& out) {
  std::string err;
  if (!parse_vector(v, out, err)) {
    const std::string m = "veclite: " + err;
    sqlite3_result_error(ctx, m.c_str(), -1);
    return false;
  }
  return true;
}

void result_vector(sqlite3_context* ctx, const std::vector<float>& v) {
  sqlite3_result_blob(ctx, v.data(), int(v.size() * sizeof(float)), SQLITE_TRANSIENT);
}

void fn_version(sqlite3_context* ctx, int, sqlite3_value**) {
  sqlite3_result_text(ctx, version(), -1, SQLITE_STATIC);
}

void fn_simd(sqlite3_context* ctx, int, sqlite3_value**) {
  sqlite3_result_text(ctx, simd::active().name, -1, SQLITE_STATIC);
}

void fn_distance(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (sqlite3_value_type(argv[0]) == SQLITE_NULL || sqlite3_value_type(argv[1]) == SQLITE_NULL) {
    sqlite3_result_null(ctx);
    return;
  }
  std::vector<float> a, b;
  if (!arg_vector(ctx, argv[0], a) || !arg_vector(ctx, argv[1], b)) return;
  if (a.size() != b.size()) {
    sqlite3_result_error(ctx, "veclite: vectors have different dimensions", -1);
    return;
  }
  Metric m = Metric::L2;
  if (argc > 2) {
    const char* s = reinterpret_cast<const char*>(sqlite3_value_text(argv[2]));
    if (!s || !parse_metric(s, m)) {
      sqlite3_result_error(ctx, "veclite: unknown metric (use l2, cosine or ip)", -1);
      return;
    }
  }
  const auto& k = simd::active();
  float d;
  if (m == Metric::L2) {
    d = k.l2sq(a.data(), b.data(), a.size());
  } else if (m == Metric::Cosine) {
    normalize(a.data(), a.size());
    normalize(b.data(), b.size());
    d = 1.0f - k.dot(a.data(), b.data(), a.size());
  } else {
    d = -k.dot(a.data(), b.data(), a.size());
  }
  sqlite3_result_double(ctx, double(user_distance(m, d)));
}

void fn_normalize(sqlite3_context* ctx, int, sqlite3_value** argv) {
  std::vector<float> v;
  if (!arg_vector(ctx, argv[0], v)) return;
  normalize(v.data(), v.size());
  result_vector(ctx, v);
}

void fn_from_json(sqlite3_context* ctx, int, sqlite3_value** argv) {
  std::vector<float> v;
  std::string err;
  const char* s = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  if (!s || !parse_json_vector(s, size_t(sqlite3_value_bytes(argv[0])), v, err)) {
    const std::string m = "veclite: " + (s ? err : std::string("expected JSON text"));
    sqlite3_result_error(ctx, m.c_str(), -1);
    return;
  }
  result_vector(ctx, v);
}

void fn_to_json(sqlite3_context* ctx, int, sqlite3_value** argv) {
  std::vector<float> v;
  if (!arg_vector(ctx, argv[0], v)) return;
  const std::string s = to_json(v.data(), v.size());
  sqlite3_result_text(ctx, s.c_str(), int(s.size()), SQLITE_TRANSIENT);
}

void json_escape(std::string& out, const char* s) {
  out += '"';
  for (; *s; ++s) {
    const char c = *s;
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out += c;
    }
  }
  out += '"';
}

void fn_info(sqlite3_context* ctx, int, sqlite3_value** argv) {
  const char* t = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  if (!t) {
    sqlite3_result_null(ctx);
    return;
  }
  sqlite3* db = sqlite3_context_db_handle(ctx);
  // Accept 'table' or 'schema.table'.
  std::string name = t, prefix;
  const size_t dot = name.find('.');
  if (dot != std::string::npos) {
    prefix = quote_id(name.substr(0, dot)) + ".";
    name = name.substr(dot + 1);
  }
  std::string out = "{";
  bool first = true;
  {
    Stmt s;
    if (s.prepare(db, "SELECT k, v FROM " + prefix + quote_id(name + "_meta") + " WHERE k <> 'quantizer' ORDER BY k") !=
        SQLITE_OK) {
      sqlite3_result_error(ctx, "veclite: not a veclite table", -1);
      return;
    }
    while (sqlite3_step(s.get()) == SQLITE_ROW) {
      if (!first) out += ',';
      first = false;
      json_escape(out, reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 0)));
      out += ':';
      if (sqlite3_column_type(s.get(), 1) == SQLITE_INTEGER) {
        out += std::to_string(sqlite3_column_int64(s.get(), 1));
      } else {
        const char* v = reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 1));
        json_escape(out, v ? v : "");
      }
    }
  }
  {
    Stmt s;
    if (s.prepare(db, "SELECT count(*) FROM " + prefix + quote_id(name + "_data")) == SQLITE_OK &&
        sqlite3_step(s.get()) == SQLITE_ROW) {
      out += first ? "" : ",";
      out += "\"rows\":" + std::to_string(sqlite3_column_int64(s.get(), 0));
    }
  }
  out += "}";
  sqlite3_result_text(ctx, out.c_str(), int(out.size()), SQLITE_TRANSIENT);
}

}  // namespace

int register_functions(sqlite3* db) {
  struct Fn {
    const char* name;
    int argc;
    void (*fn)(sqlite3_context*, int, sqlite3_value**);
    bool deterministic;
  };
  const Fn fns[] = {
      {"veclite_version", 0, fn_version, true},     {"veclite_simd", 0, fn_simd, true},
      {"veclite_distance", 2, fn_distance, true},   {"veclite_distance", 3, fn_distance, true},
      {"veclite_normalize", 1, fn_normalize, true}, {"veclite_from_json", 1, fn_from_json, true},
      {"veclite_to_json", 1, fn_to_json, true},     {"veclite_info", 1, fn_info, false},
  };
  for (const Fn& f : fns) {
    int flags = SQLITE_UTF8 | SQLITE_INNOCUOUS;
    if (f.deterministic) flags |= SQLITE_DETERMINISTIC;
    const int rc = sqlite3_create_function_v2(db, f.name, f.argc, flags, nullptr, f.fn, nullptr, nullptr, nullptr);
    if (rc != SQLITE_OK) return rc;
  }
  return SQLITE_OK;
}

}  // namespace veclite::sql
