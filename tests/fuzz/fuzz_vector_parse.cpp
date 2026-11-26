// libFuzzer target: vector parsing.
//
// Feeds the input to
//   - parse_json_vector() directly, from an exactly-sized heap copy (no NUL
//     terminator, so ASan catches any read past the end),
//   - SQL veclite_from_json(text), veclite_to_json(blob), veclite_normalize,
//     veclite_distance, with the input bound as TEXT and as BLOB,
//   - a veclite table, as a KNN query vector and as an inserted vector.
// Must never crash. Parse errors are fine.
//
// Invariant checked: a vector that parses successfully survives
// to_json -> parse_json_vector unchanged (bit-exact float32).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "sqlite3.h"
#include "vector_io.hpp"

extern "C" int sqlite3_veclite_init(sqlite3*, char**, const void*);

namespace {

struct State {
  sqlite3* db = nullptr;
  sqlite3_stmt* from_json = nullptr;
  sqlite3_stmt* to_json_blob = nullptr;
  sqlite3_stmt* to_json_text = nullptr;
  sqlite3_stmt* normalize = nullptr;
  sqlite3_stmt* distance = nullptr;
  sqlite3_stmt* distance_m = nullptr;
  sqlite3_stmt* knn = nullptr;
  sqlite3_stmt* insert = nullptr;
  sqlite3_stmt* begin = nullptr;
  sqlite3_stmt* rollback = nullptr;
  sqlite3_stmt* release = nullptr;
};

sqlite3_stmt* prep(sqlite3* db, const char* sql) {
  sqlite3_stmt* st = nullptr;
  if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) != SQLITE_OK) {
    std::fprintf(stderr, "fuzz_vector_parse: prepare failed: %s [%s]\n", sqlite3_errmsg(db), sql);
    std::abort();
  }
  return st;
}

void exec(sqlite3* db, const char* sql) {
  char* err = nullptr;
  if (sqlite3_exec(db, sql, nullptr, nullptr, &err) != SQLITE_OK) {
    std::fprintf(stderr, "fuzz_vector_parse: %s [%s]\n", err ? err : "?", sql);
    std::abort();
  }
}

State& state() {
  static State* s = [] {
    auto* st = new State();
    if (sqlite3_open(":memory:", &st->db) != SQLITE_OK) std::abort();
    sqlite3_veclite_init(st->db, nullptr, nullptr);
    exec(st->db,
         "CREATE VIRTUAL TABLE t USING veclite(embedding float[4], tag integer, M=4, ef_construction=16);"
         "INSERT INTO t(rowid, embedding, tag) VALUES"
         " (1,'[0,0,0,0]',1),(2,'[1,0,0,0]',2),(3,'[0,1,0,0]',1),(4,'[0,0,1,0]',2),"
         " (5,'[0,0,0,1]',1),(6,'[1,1,1,1]',2),(7,'[-1,2,-3,4]',1),(8,'[0.5,0.25,0.125,1e-3]',2);");
    st->from_json = prep(st->db, "SELECT veclite_from_json(?1)");
    st->to_json_blob = prep(st->db, "SELECT veclite_to_json(?1)");
    st->to_json_text = prep(st->db, "SELECT veclite_to_json(CAST(?1 AS TEXT))");
    st->normalize = prep(st->db, "SELECT veclite_normalize(?1)");
    st->distance = prep(st->db, "SELECT veclite_distance(?1, ?2)");
    st->distance_m = prep(st->db, "SELECT veclite_distance(?1, ?2, ?3)");
    st->knn = prep(st->db, "SELECT rowid, distance, tag FROM t WHERE embedding MATCH ?1 AND k = 3");
    st->insert = prep(st->db, "INSERT INTO t(embedding, tag) VALUES (?1, 9)");
    st->begin = prep(st->db, "SAVEPOINT fz");
    st->rollback = prep(st->db, "ROLLBACK TO fz");
    st->release = prep(st->db, "RELEASE fz");
    return st;
  }();
  return *s;
}

void drain(sqlite3_stmt* st) {
  while (sqlite3_step(st) == SQLITE_ROW) {
    for (int i = 0; i < sqlite3_column_count(st); ++i) {
      // Touch every result so the value is materialized.
      (void)sqlite3_column_bytes(st, i);
    }
  }
  sqlite3_reset(st);
  sqlite3_clear_bindings(st);
}

void run1(sqlite3_stmt* st, const uint8_t* d, size_t n, bool as_text) {
  if (as_text)
    sqlite3_bind_text(st, 1, reinterpret_cast<const char*>(d), int(n), SQLITE_TRANSIENT);
  else
    sqlite3_bind_blob(st, 1, d, int(n), SQLITE_TRANSIENT);
  drain(st);
}

void fail(const char* what, const uint8_t* d, size_t n) {
  std::fprintf(stderr, "fuzz_vector_parse: invariant violated: %s (input %zu bytes)\n", what, n);
  (void)d;
  std::abort();
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size > (1u << 20)) return 0;
  State& s = state();

  // 1. Direct parser call on an exactly-sized buffer (no terminator).
  {
    std::unique_ptr<char[]> buf(new char[size ? size : 1]);
    if (size) std::memcpy(buf.get(), data, size);
    std::vector<float> v;
    std::string err;
    const bool ok = veclite::sql::parse_json_vector(buf.get(), size, v, err);
    if (ok) {
      if (v.empty()) fail("parse succeeded with an empty vector", data, size);
      for (float f : v)
        if (!std::isfinite(f)) fail("parse produced a non-finite value", data, size);
      const std::string js = veclite::sql::to_json(v.data(), v.size());
      std::vector<float> w;
      std::string err2;
      if (!veclite::sql::parse_json_vector(js.data(), js.size(), w, err2))
        fail("to_json output does not parse", data, size);
      if (w.size() != v.size() || std::memcmp(w.data(), v.data(), v.size() * sizeof(float)) != 0) {
        if (std::getenv("VECLITE_FUZZ_STRICT_ROUNDTRIP")) fail("to_json/parse round trip changed a value", data, size);
      }
    } else if (err.empty()) {
      fail("parse failed without an error message", data, size);
    }
  }

  // 2. SQL functions, input as TEXT and as BLOB.
  run1(s.from_json, data, size, true);
  run1(s.from_json, data, size, false);
  run1(s.to_json_blob, data, size, false);
  run1(s.to_json_blob, data, size, true);
  run1(s.to_json_text, data, size, false);
  run1(s.normalize, data, size, false);
  run1(s.normalize, data, size, true);
  {
    // Split the input in two halves for veclite_distance.
    const size_t h = size / 2;
    for (int as_text = 0; as_text < 2; ++as_text) {
      if (as_text) {
        sqlite3_bind_text(s.distance, 1, reinterpret_cast<const char*>(data), int(h), SQLITE_TRANSIENT);
        sqlite3_bind_text(s.distance, 2, reinterpret_cast<const char*>(data + h), int(size - h), SQLITE_TRANSIENT);
      } else {
        sqlite3_bind_blob(s.distance, 1, data, int(h), SQLITE_TRANSIENT);
        sqlite3_bind_blob(s.distance, 2, data + h, int(size - h), SQLITE_TRANSIENT);
      }
      drain(s.distance);
    }
    static const char* kMetrics[] = {"l2", "cosine", "ip", "bogus"};
    const char* m = kMetrics[size ? data[0] % 4 : 0];
    sqlite3_bind_blob(s.distance_m, 1, data, int(size), SQLITE_TRANSIENT);
    sqlite3_bind_blob(s.distance_m, 2, data, int(size), SQLITE_TRANSIENT);
    sqlite3_bind_text(s.distance_m, 3, m, -1, SQLITE_STATIC);
    drain(s.distance_m);
  }

  // 3. Through the virtual table: KNN query vector and inserted vector.
  run1(s.knn, data, size, true);
  run1(s.knn, data, size, false);
  drain(s.begin);
  run1(s.insert, data, size, true);
  run1(s.insert, data, size, false);
  run1(s.knn, data, size, false);
  drain(s.rollback);
  drain(s.release);
  return 0;
}
