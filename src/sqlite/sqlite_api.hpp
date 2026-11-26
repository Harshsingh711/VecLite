// Includes the SQLite extension API. Every translation unit of the extension
// shares the `sqlite3_api` pointer defined in extension.cpp.
#pragma once

#include "sqlite3ext.h"
#ifndef SQLITE_CORE
SQLITE_EXTENSION_INIT3
#endif

#include <string>

namespace veclite::sql {

// "name" -> "\"name\"" with embedded quotes doubled.
inline std::string quote_id(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += '"';
    out += c;
  }
  out += '"';
  return out;
}

// RAII wrapper around a prepared statement.
class Stmt {
 public:
  Stmt() = default;
  Stmt(const Stmt&) = delete;
  Stmt& operator=(const Stmt&) = delete;
  ~Stmt() { finalize(); }

  int prepare(sqlite3* db, const std::string& sql) {
    finalize();
    return sqlite3_prepare_v2(db, sql.c_str(), int(sql.size()), &s_, nullptr);
  }
  void finalize() {
    if (s_) sqlite3_finalize(s_);
    s_ = nullptr;
  }
  void reset() {
    if (s_) {
      sqlite3_reset(s_);
      sqlite3_clear_bindings(s_);
    }
  }
  sqlite3_stmt* get() const { return s_; }
  explicit operator bool() const { return s_ != nullptr; }

 private:
  sqlite3_stmt* s_ = nullptr;
};

// Resets a statement when it goes out of scope.
struct ResetGuard {
  Stmt& s;
  ~ResetGuard() { s.reset(); }
};

}  // namespace veclite::sql
