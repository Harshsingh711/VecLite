// libFuzzer target: corrupted persisted graph state.
//
// A template database with three veclite tables is built once:
//   t : float[4],  l2,     quant=none, M=2  (multi-level graph, tombstones)
//   s : float[8],  cosine, quant=sq8,  M=4  (quantized, codes in s_graph.vec)
//   p : float[8],  ip,     quant=pq,   M=4  (PQ codebook in p_meta)
// Each input deserializes a fresh copy, then interprets the bytes as a
// sequence of operations: overwrite/delete/insert rows of <name>_graph and
// <name>_meta (links blobs, levels, flags, row ids, vectors, entry point,
// node_count, quantizer blob, gen), tamper with <name>_data, issue KNN
// queries, vtab writes, transactions and savepoints. Finally it runs KNN
// queries and an insert + query on the selected table, before and after COMMIT.
//
// Must never crash or hang. Returning an SQL error, or silently rebuilding
// the graph from <name>_data, is fine.
//
// Set VECLITE_FUZZ_SKIP_KNOWN=1 to skip inputs that hit already reported bugs
// (see known_bug_present()), for long local runs looking for new ones.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "sqlite3.h"

extern "C" int sqlite3_veclite_init(sqlite3*, char**, const void*);

namespace {

// ------------------------------------------------------------------ input reader

struct Reader {
  const uint8_t* p;
  size_t n;
  size_t off = 0;
  bool empty() const { return off >= n; }
  uint8_t u8() { return off < n ? p[off++] : 0; }
  uint16_t u16() { return uint16_t(u8() | (u8() << 8)); }
  uint32_t u32() { return uint32_t(u16()) | (uint32_t(u16()) << 16); }
  uint64_t u64() { return uint64_t(u32()) | (uint64_t(u32()) << 32); }
  std::string bytes(size_t k) {
    k = std::min(k, n - std::min(n, off));
    std::string s(reinterpret_cast<const char*>(p + off), k);
    off += k;
    return s;
  }
};

// ------------------------------------------------------------------ table descriptions

struct Table {
  const char* name;
  size_t dim;
  uint32_t M;
  size_t code_size;  // bytes of <name>_graph.vec for tombstones / codes
};

const Table kTables[] = {
    {"t", 4, 2, 16},  // float32 vectors in graph.vec for tombstones
    {"s", 8, 4, 8},   // SQ8 codes
    {"p", 8, 4, 2},   // PQ codes, pq_m = 2
};

void die(const char* msg, sqlite3* db) {
  std::fprintf(stderr, "fuzz_graph: %s: %s\n", msg, db ? sqlite3_errmsg(db) : "");
  std::abort();
}

void exec_or_die(sqlite3* db, const std::string& sql) {
  char* err = nullptr;
  if (sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err) != SQLITE_OK) {
    std::fprintf(stderr, "fuzz_graph: %s [%s]\n", err ? err : "?", sql.c_str());
    std::abort();
  }
}

std::string vec_json(const std::vector<float>& v) {
  std::string s = "[";
  char buf[32];
  for (size_t i = 0; i < v.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%.6g", i ? "," : "", double(v[i]));
    s += buf;
  }
  return s + "]";
}

// The template database, serialized once.
struct Template {
  std::vector<unsigned char> image;
};

const Template& templ() {
  static Template* t = [] {
    auto* out = new Template();
    sqlite3* db = nullptr;
    if (sqlite3_open(":memory:", &db) != SQLITE_OK) die("open", db);
    sqlite3_veclite_init(db, nullptr, nullptr);
    exec_or_die(db,
                "CREATE VIRTUAL TABLE t USING veclite(embedding float[4], tag integer, M=2, ef_construction=8,"
                " threads=1);"
                "CREATE VIRTUAL TABLE s USING veclite(embedding float[8], tag integer, metric=cosine, quant=sq8,"
                " train_size=256, M=4, ef_construction=16, threads=1);"
                "CREATE VIRTUAL TABLE p USING veclite(embedding float[8], tag integer, metric=ip, quant=pq,"
                " pq_m=2, train_size=256, M=4, ef_construction=16, threads=1);");
    uint32_t x = 12345;
    auto rnd = [&] {
      x = x * 1103515245u + 12345u;
      return float((x >> 8) & 0xffff) / 65536.0f - 0.5f;
    };
    exec_or_die(db, "BEGIN");
    for (int i = 1; i <= 14; ++i) {
      std::vector<float> v(4);
      for (auto& f : v) f = rnd();
      exec_or_die(db, "INSERT INTO t(rowid, embedding, tag) VALUES (" + std::to_string(i) + ", '" + vec_json(v) +
                          "', " + std::to_string(i % 3) + ")");
    }
    for (const char* name : {"s", "p"}) {
      for (int i = 1; i <= 270; ++i) {  // just above train_size: quantized
        std::vector<float> v(8);
        for (auto& f : v) f = rnd();
        exec_or_die(db, std::string("INSERT INTO ") + name + "(rowid, embedding, tag) VALUES (" +
                            std::to_string(i) + ", '" + vec_json(v) + "', " + std::to_string(i % 5) + ")");
      }
    }
    exec_or_die(db, "COMMIT");
    // Tombstones and a second generation.
    exec_or_die(db, "DELETE FROM t WHERE rowid IN (3, 7); UPDATE t SET embedding = '[0.1,0.2,0.3,0.4]' WHERE rowid = 5;"
                    "DELETE FROM s WHERE rowid IN (10, 20, 30); DELETE FROM p WHERE rowid IN (11, 22);");
    sqlite3_int64 sz = 0;
    unsigned char* img = sqlite3_serialize(db, "main", &sz, 0);
    if (!img) die("serialize", db);
    out->image.assign(img, img + sz);
    sqlite3_free(img);
    sqlite3_close(db);
    return out;
  }();
  return *t;
}

// ------------------------------------------------------------------ helpers

struct Ctx {
  sqlite3* db;
  Reader& in;
  const Table* tab;
  std::string tn;  // table name
  int64_t node_count;
};

void run(sqlite3* db, const std::string& sql, const std::vector<std::string>& blobs = {},
         const std::vector<int64_t>& ints = {}) {
  sqlite3_stmt* st = nullptr;
  if (sqlite3_prepare_v2(db, sql.c_str(), int(sql.size()), &st, nullptr) != SQLITE_OK) return;
  int b = 1;
  for (const auto& s : blobs) sqlite3_bind_blob(st, b++, s.data(), int(s.size()), SQLITE_TRANSIENT);
  for (int64_t v : ints) sqlite3_bind_int64(st, b++, v);
  int guard = 0;
  while (sqlite3_step(st) == SQLITE_ROW && ++guard < 100000) {
    for (int i = 0; i < sqlite3_column_count(st); ++i) (void)sqlite3_column_bytes(st, i);
  }
  sqlite3_finalize(st);
}

int64_t scalar_int(sqlite3* db, const std::string& sql, int64_t dflt) {
  sqlite3_stmt* st = nullptr;
  int64_t v = dflt;
  if (sqlite3_prepare_v2(db, sql.c_str(), -1, &st, nullptr) == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW)
    v = sqlite3_column_int64(st, 0);
  sqlite3_finalize(st);
  return v;
}

int64_t pick_node(Ctx& c) {
  const uint8_t b = c.in.u8();
  if (b < 230) return int64_t(b) % (c.node_count + 2);
  return int64_t(c.in.u64());
}

int64_t pick_rid(Ctx& c) {
  const uint8_t b = c.in.u8();
  if (b < 240) return 1 + int64_t(b) % 320;
  return int64_t(c.in.u64());
}

int64_t pick_count(Ctx& c) {
  const uint8_t b = c.in.u8();
  switch (b % 8) {
    case 0: return c.node_count;
    case 1: return c.node_count + int64_t(int8_t(c.in.u8()));
    case 2: return 0;
    case 3: return -int64_t(c.in.u8());
    case 4: return int64_t(c.in.u16());
    default: return int64_t(c.in.u64());
  }
}

// Builds a links blob: either structured ([count, ids...] per level) or raw.
std::string make_links(Ctx& c, int level) {
  const uint8_t mode = c.in.u8();
  if (mode % 4 == 0) return c.in.bytes(c.in.u8());
  std::string s;
  const int levels = (mode % 4 == 3) ? int(c.in.u8() % 6) : level + 1;
  for (int l = 0; l < levels; ++l) {
    const uint32_t cap = l == 0 ? 2 * c.tab->M : c.tab->M;
    uint32_t cnt = c.in.u8() % (cap + 2);
    if (c.in.u8() == 0xff) cnt = c.in.u32();
    uint32_t real = cnt;
    if (real > 300) real = 300;  // keep blobs small even when count lies
    s.append(reinterpret_cast<const char*>(&cnt), 4);
    for (uint32_t j = 0; j < real && !c.in.empty(); ++j) {
      uint32_t id = uint32_t(c.in.u8()) % uint32_t(c.node_count + 3);
      if (id == uint32_t(c.node_count + 2)) id = c.in.u32();
      s.append(reinterpret_cast<const char*>(&id), 4);
    }
  }
  if (mode & 0x80) s += c.in.bytes(c.in.u8() % 8);  // trailing garbage
  return s;
}

std::string make_vec(Ctx& c, size_t want) {
  const uint8_t mode = c.in.u8() % 4;
  if (mode == 0) return c.in.bytes(c.in.u8());   // arbitrary size
  std::string s = c.in.bytes(want);
  s.resize(want, char(c.in.u8()));
  if (mode == 1 && c.tab->code_size == c.tab->dim * 4) {
    // float32: keep values finite but arbitrary
    for (size_t i = 0; i + 4 <= s.size(); i += 4) {
      float f;
      std::memcpy(&f, &s[i], 4);
      if (!std::isfinite(f)) f = 1e30f;
      std::memcpy(&s[i], &f, 4);
    }
  }
  return s;
}

std::vector<float> make_query(Ctx& c) {
  std::vector<float> q(c.tab->dim);
  for (auto& f : q) f = float(int8_t(c.in.u8())) / 32.0f;
  return q;
}

std::string as_blob(const std::vector<float>& v) {
  return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

void op_graph_update(Ctx& c, bool insert) {
  const int64_t node = pick_node(c);
  const uint8_t mask = c.in.u8();
  int64_t level = int64_t(c.in.u8() % 8) - 1;
  if (mask & 0x40) level = int64_t(c.in.u64());
  const std::string g = c.tn + "_graph";
  if (insert) {
    const std::string lk = make_links(c, int(level < 0 ? 0 : level % 8));
    const std::string vec = make_vec(c, c.tab->code_size);
    const int64_t flags = c.in.u8() % 3;
    const int64_t rid = pick_rid(c);
    if (mask & 1)
      run(c.db, "INSERT OR REPLACE INTO " + g + "(node, rid, level, flags, links, vec) VALUES (?3, ?4, ?5, ?6, ?1, ?2)",
          {lk, vec}, {node, rid, level, flags});
    else
      run(c.db, "INSERT OR REPLACE INTO " + g + "(node, rid, level, flags, links, vec) VALUES (?2, ?3, ?4, ?5, ?1, NULL)",
          {lk}, {node, rid, level, flags});
    return;
  }
  if (mask & 1) run(c.db, "UPDATE " + g + " SET level = ?1 WHERE node = ?2", {}, {level, node});
  if (mask & 2) run(c.db, "UPDATE " + g + " SET links = ?1 WHERE node = ?2", {make_links(c, int(level < 0 ? 0 : level % 8))}, {node});
  if (mask & 4) run(c.db, "UPDATE " + g + " SET flags = ?1 WHERE node = ?2", {}, {int64_t(c.in.u8() % 3), node});
  if (mask & 8) run(c.db, "UPDATE " + g + " SET rid = ?1 WHERE node = ?2", {}, {pick_rid(c), node});
  if (mask & 16) run(c.db, "UPDATE " + g + " SET vec = ?1 WHERE node = ?2", {make_vec(c, c.tab->code_size)}, {node});
  if (mask & 32) run(c.db, "UPDATE " + g + " SET vec = NULL WHERE node = ?1", {}, {node});
  if (mask & 128) run(c.db, "UPDATE " + g + " SET node = ?1 WHERE node = ?2", {}, {pick_node(c), node});
}

void op_meta(Ctx& c) {
  static const char* kKeys[] = {"node_count", "entry", "max_level", "gen", "deleted", "quantized",
                                "quantizer", "dim", "format", "M", "pq_m", "metric"};
  const char* key = kKeys[c.in.u8() % (sizeof(kKeys) / sizeof(kKeys[0]))];
  const std::string m = c.tn + "_meta";
  const uint8_t how = c.in.u8() % 8;
  const std::string sql = "INSERT OR REPLACE INTO " + m + "(k, v) VALUES ('" + key + "', ";
  switch (how) {
    case 0: run(c.db, sql + "?1)", {}, {pick_count(c)}); break;
    case 1: run(c.db, sql + "?1)", {}, {pick_node(c)}); break;
    case 2: run(c.db, sql + "?1)", {}, {int64_t(c.in.u8() % 10) - 2}); break;
    case 3: run(c.db, sql + "?1)", {c.in.bytes(c.in.u8())}); break;
    case 4: run(c.db, sql + "NULL)"); break;
    case 5: run(c.db, sql + "'text')"); break;
    case 6: run(c.db, "DELETE FROM " + m + " WHERE k = '" + key + "'"); break;
    default: run(c.db, sql + "?1)", {}, {int64_t(c.in.u64())}); break;
  }
}

// Mutates the existing quantizer blob (header fields, bytes, length).
void op_quantizer(Ctx& c) {
  const std::string m = c.tn + "_meta";
  std::string q;
  {
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(c.db, ("SELECT v FROM " + m + " WHERE k = 'quantizer'").c_str(), -1, &st, nullptr) ==
            SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW && sqlite3_column_type(st, 0) == SQLITE_BLOB) {
      q.assign(static_cast<const char*>(sqlite3_column_blob(st, 0)), size_t(sqlite3_column_bytes(st, 0)));
    }
    sqlite3_finalize(st);
  }
  if (q.empty()) q = c.in.bytes(c.in.u8());
  const int edits = 1 + c.in.u8() % 4;
  for (int e = 0; e < edits; ++e) {
    const uint8_t kind = c.in.u8() % 6;
    if (q.empty()) break;
    if (kind == 0) {
      q.resize(c.in.u16() % (q.size() + 8));
    } else if (kind == 1 && q.size() >= 12) {
      const uint32_t v = (c.in.u8() & 1) ? c.in.u32() : c.in.u8();
      std::memcpy(&q[4 + 4 * (c.in.u8() % 2)], &v, 4);  // dim or m
    } else if (kind == 2) {
      // Overwrite a float with NaN/Inf/0/denormal/huge.
      static const uint32_t kBits[] = {0x7fc00000u, 0x7f800000u, 0xff800000u, 0u, 1u, 0x7f7fffffu, 0x80000000u};
      const size_t at = (c.in.u16() % (q.size() / 4 + 1)) * 4;
      if (at + 4 <= q.size()) std::memcpy(&q[at], &kBits[c.in.u8() % 7], 4);
    } else {
      q[c.in.u16() % q.size()] = char(c.in.u8());
    }
  }
  run(c.db, "INSERT OR REPLACE INTO " + m + "(k, v) VALUES ('quantizer', ?1)", {q});
}

void op_knn(Ctx& c) {
  const uint8_t mode = c.in.u8();
  std::vector<float> q = make_query(c);
  if ((mode & 3) == 3) q.resize(c.in.u8() % 12);
  int64_t k = c.in.u8() % 24;
  if (mode & 4) k = int64_t(c.in.u64());
  std::string sql = "SELECT rowid, distance, tag, embedding FROM " + c.tn + " WHERE embedding MATCH ?1";
  if (mode & 8)
    sql += " AND k = " + std::to_string(k);
  else
    sql += " ORDER BY distance LIMIT " + std::to_string(k);
  if (!(mode & 8) && (mode & 64)) sql += " OFFSET " + std::to_string(c.in.u8() % 5);
  if (mode & 16) {
    const uint8_t e = c.in.u8();
    sql.insert(sql.find(" ORDER BY") == std::string::npos ? sql.size() : sql.find(" ORDER BY"),
               " AND ef = " + std::to_string(e < 200 ? int(e % 50) : int(e) * 1000));
  }
  if (mode & 32) {
    sql.insert(sql.find(" ORDER BY") == std::string::npos ? sql.size() : sql.find(" ORDER BY"),
               " AND tag " + std::string((mode & 128) ? ">=" : "=") + " " + std::to_string(c.in.u8() % 6));
  }
  run(c.db, sql, {as_blob(q)});
}

void op_write(Ctx& c) {
  const uint8_t kind = c.in.u8() % 5;
  const std::vector<float> v = make_query(c);
  switch (kind) {
    case 0: run(c.db, "INSERT INTO " + c.tn + "(rowid, embedding, tag) VALUES (?2, ?1, 1)", {as_blob(v)}, {pick_rid(c)}); break;
    case 1: run(c.db, "INSERT INTO " + c.tn + "(embedding, tag) VALUES (?1, 2)", {as_blob(v)}); break;
    case 2: run(c.db, "UPDATE " + c.tn + " SET embedding = ?1 WHERE rowid = ?2", {as_blob(v)}, {pick_rid(c)}); break;
    case 3: run(c.db, "DELETE FROM " + c.tn + " WHERE rowid = ?1", {}, {pick_rid(c)}); break;
    default: run(c.db, "UPDATE " + c.tn + " SET rowid = ?1 WHERE rowid = ?2", {}, {pick_rid(c), pick_rid(c)}); break;
  }
}

void op_txn(Ctx& c) {
  static const char* kTxn[] = {"BEGIN",          "COMMIT",       "ROLLBACK",     "SAVEPOINT a",
                               "ROLLBACK TO a", "RELEASE a",    "SAVEPOINT b",  "ROLLBACK TO b"};
  run(c.db, kTxn[c.in.u8() % 8]);
}

void op_data_tamper(Ctx& c) {
  const std::string d = c.tn + "_data";
  switch (c.in.u8() % 4) {
    case 0: run(c.db, "DELETE FROM " + d + " WHERE id = ?1", {}, {pick_rid(c)}); break;
    case 1: run(c.db, "UPDATE " + d + " SET vec = ?1 WHERE id = ?2", {c.in.bytes(c.in.u8())}, {pick_rid(c)}); break;
    case 2:
      run(c.db, "INSERT OR REPLACE INTO " + d + "(id, vec) VALUES (?2, ?1)", {make_vec(c, c.tab->dim * 4)},
          {pick_rid(c)});
      break;
    default: run(c.db, "UPDATE " + d + " SET vec = NULL WHERE id = ?1", {}, {pick_rid(c)}); break;
  }
}

void final_checks(sqlite3* db, const Table& t) {
  const std::string tn = t.name;
  std::vector<float> q(t.dim, 0.25f);
  q[0] = -0.5f;
  const std::string b = as_blob(q);
  run(db, "SELECT rowid, distance FROM " + tn + " WHERE embedding MATCH ?1 AND k = 5", {b});
  run(db, "SELECT rowid, distance FROM " + tn + " WHERE embedding MATCH ?1 AND k = 5 AND ef = 0", {b});
  run(db, "SELECT rowid, distance FROM " + tn + " WHERE embedding MATCH ?1 AND k = 3 AND tag = 1", {b});
  run(db, "INSERT INTO " + tn + "(embedding, tag) VALUES (?1, 1)", {b});
  run(db, "SELECT rowid, distance FROM " + tn + " WHERE embedding MATCH ?1 AND k = 5 AND ef = 20", {b});
  run(db, "DELETE FROM " + tn + " WHERE rowid = 2");
  run(db, "SELECT rowid, distance FROM " + tn + " WHERE embedding MATCH ?1 AND k = 5", {b});
  run(db, "SELECT veclite_info('" + tn + "')");
  run(db, "SELECT count(*) FROM " + tn);
}

// ------------------------------------------------------------------ known-bug filter
//
// With VECLITE_FUZZ_SKIP_KNOWN=1 in the environment, an input is abandoned
// (before the next statement that touches the virtual table) as soon as the
// shadow tables contain a corruption that triggers an already reported bug,
// so long runs can look for new ones. Off by default: CI must see them.
//   K1: an upper-level link to a node whose level is lower (links(id, l) on a
//       node without level-l lists in greedy()/search_layer()).
//   K2: node_count = 0 with entry >= 0 (add_batch() inserts relative to a
//       nonexistent entry point).
//   K3: an SQ8 quantizer whose scale is 0 / non-finite or vmin non-finite
//       (NaN -> uint8_t cast in SQ8::encode).
//   K4: node_count < 0 or > 2^20 (load() allocates node_count slots before
//       validating it: std::bad_alloc / ASan allocation-size-too-big).

bool skip_known() {
  static const bool on = [] {
    const char* v = std::getenv("VECLITE_FUZZ_SKIP_KNOWN");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

bool known_bug_present(sqlite3* db, const Table& t) {
  const std::string tn = t.name;
  const int64_t count = scalar_int(db, "SELECT v FROM " + tn + "_meta WHERE k = 'node_count'", 0);
  const int64_t entry = scalar_int(db, "SELECT v FROM " + tn + "_meta WHERE k = 'entry'", -1);
  if (count == 0 && entry >= 0) return true;              // K2
  if (count < 0 || count > (int64_t(1) << 20)) return true;  // K4

  // K3
  {
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, ("SELECT v FROM " + tn + "_meta WHERE k = 'quantizer'").c_str(), -1, &st, nullptr) ==
            SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW && sqlite3_column_type(st, 0) == SQLITE_BLOB) {
      const auto* p = static_cast<const uint8_t*>(sqlite3_column_blob(st, 0));
      const size_t n = size_t(sqlite3_column_bytes(st, 0));
      uint32_t magic = 0, dim = 0;
      if (n >= 8) {
        std::memcpy(&magic, p, 4);
        std::memcpy(&dim, p + 4, 4);
      }
      if (magic == 0x38515356u && n >= 8 + size_t(dim) * 8) {
        for (size_t i = 0; i < size_t(dim) * 2; ++i) {
          float f;
          std::memcpy(&f, p + 8 + i * 4, 4);
          if (!std::isfinite(f) || (i >= dim && !(f > 0))) {
            sqlite3_finalize(st);
            return true;
          }
        }
      }
    }
    sqlite3_finalize(st);
  }

  // K1: parse every links blob the way Hnsw::import_node does.
  std::vector<std::pair<int64_t, int64_t>> lv;  // node, level
  std::vector<std::pair<int64_t, std::string>> lk;
  {
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, ("SELECT node, level, links FROM " + tn + "_graph").c_str(), -1, &st, nullptr) !=
        SQLITE_OK)
      return false;
    while (sqlite3_step(st) == SQLITE_ROW) {
      const int64_t node = sqlite3_column_int64(st, 0);
      lv.emplace_back(node, sqlite3_column_int(st, 1));
      const void* b = sqlite3_column_blob(st, 2);
      lk.emplace_back(node, std::string(static_cast<const char*>(b ? b : ""), size_t(sqlite3_column_bytes(st, 2))));
    }
    sqlite3_finalize(st);
  }
  std::vector<int> level_of;
  for (const auto& x : lv) {
    if (x.first < 0 || x.first > 100000) continue;
    if (size_t(x.first) >= level_of.size()) level_of.resize(size_t(x.first) + 1, -1);
    level_of[size_t(x.first)] = int(x.second);
  }
  for (size_t r = 0; r < lk.size(); ++r) {
    const int level = int(lv[r].second);
    if (level < 1 || level > 30) continue;
    const std::string& s = lk[r].second;
    size_t off = 0;
    for (int l = 0; l <= level; ++l) {
      uint32_t cnt;
      if (off + 4 > s.size()) break;
      std::memcpy(&cnt, s.data() + off, 4);
      off += 4;
      const uint32_t cap = l == 0 ? 2 * t.M : t.M;
      if (cnt > cap || off + size_t(cnt) * 4 > s.size()) break;
      for (uint32_t j = 0; j < cnt; ++j) {
        uint32_t id;
        std::memcpy(&id, s.data() + off + j * 4, 4);
        if (l > 0 && id < level_of.size() && level_of[id] >= 0 && level_of[id] < l) return true;
      }
      off += size_t(cnt) * 4;
    }
  }
  return false;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size > 4096) return 0;
  const Template& tp = templ();

  sqlite3* db = nullptr;
  if (sqlite3_open(":memory:", &db) != SQLITE_OK) die("open", db);
  sqlite3_veclite_init(db, nullptr, nullptr);
  const sqlite3_int64 sz = sqlite3_int64(tp.image.size());
  unsigned char* img = static_cast<unsigned char*>(sqlite3_malloc64(sqlite3_uint64(sz)));
  if (!img) die("malloc", db);
  std::memcpy(img, tp.image.data(), size_t(sz));
  if (sqlite3_deserialize(db, "main", img, sz, sz, SQLITE_DESERIALIZE_FREEONCLOSE | SQLITE_DESERIALIZE_RESIZEABLE) !=
      SQLITE_OK)
    die("deserialize", db);

  Reader in{data, size};
  const Table& tab = kTables[in.u8() % 3];
  Ctx c{db, in, &tab, tab.name, 0};
  c.node_count = scalar_int(db, "SELECT v FROM " + c.tn + "_meta WHERE k = 'node_count'", 0);
  // Optionally load the index first, so later corruption goes through the
  // gen-based reload path instead of the first load.
  if (in.u8() & 1) final_checks(db, tab);

  bool abandoned = false;
  for (int ops = 0; !in.empty() && ops < 64; ++ops) {
    const int op = in.u8() % 13;
    if (op >= 7 && op <= 10 && skip_known() && known_bug_present(db, tab)) {
      abandoned = true;
      break;
    }
    switch (op) {
      case 0: case 1: op_graph_update(c, false); break;
      case 2: op_graph_update(c, true); break;
      case 3: run(db, "DELETE FROM " + c.tn + "_graph WHERE node = ?1", {}, {pick_node(c)}); break;
      case 4: case 5: op_meta(c); break;
      case 6: op_quantizer(c); break;
      case 7: op_knn(c); break;
      case 8: op_write(c); break;
      case 9: op_txn(c); break;
      case 10: run(db, "INSERT INTO " + c.tn + "(" + c.tn + ") VALUES ('rebuild')"); break;
      case 11: op_data_tamper(c); break;
      default:
        // Force a reload of the persisted graph on the next query.
        run(db, "UPDATE " + c.tn + "_meta SET v = v + 1 WHERE k = 'gen'");
        break;
    }
  }
  if (abandoned || (skip_known() && known_bug_present(db, tab))) {
    sqlite3_close(db);
    return 0;
  }
  run(db, "UPDATE " + c.tn + "_meta SET v = v + 1 WHERE k = 'gen'");
  final_checks(db, tab);
  run(db, "COMMIT");
  final_checks(db, tab);
  sqlite3_close(db);
  return 0;
}
