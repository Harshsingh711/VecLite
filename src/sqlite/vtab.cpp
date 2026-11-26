// The `veclite` SQLite virtual table.
//
//   CREATE VIRTUAL TABLE docs USING veclite(
//     embedding float[768],      -- exactly one vector column
//     category text,             -- any number of metadata columns
//     metric=cosine, M=16, ef_construction=200, ef_search=64,
//     quant=none|sq8|pq, pq_m=192, train_size=10000, rerank=4, threads=0);
//
//   SELECT rowid, distance FROM docs
//   WHERE embedding MATCH :query AND k = 10 AND category = 'news';
//
// Storage (shadow tables, all inside the same database file):
//   <name>_data  (id INTEGER PRIMARY KEY, vec BLOB, <metadata columns>)
//                -- the source of truth
//   <name>_graph (node INTEGER PRIMARY KEY, rid, level, flags, links, vec)
//                -- the persisted HNSW graph (vec = codes or tombstone floats)
//   <name>_meta  (k TEXT PRIMARY KEY, v)
//
// Consistency model: writes only touch <name>_data and record the touched
// row ids. The in-memory index catches up lazily (before a query, or in
// xSync), and xSync persists the changed graph nodes in the same
// transaction as the data. A rollback simply drops the in-memory index; it
// is reloaded from the shadow tables, which SQLite already rolled back.

#include "vtab.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "veclite/hnsw.hpp"
#include "vector_io.hpp"

namespace veclite::sql {

namespace {

constexpr const char* kVersion = "0.1.0";
constexpr int kFormatVersion = 1;

// ------------------------------------------------------------------ options

struct MetaCol {
  std::string name;
  std::string type;  // declared SQL type ("" = none)
};

struct Options {
  std::string vec_col;
  int vec_pos = -1;  // position among user columns
  size_t dim = 0;
  Metric metric = Metric::L2;
  Quant quant = Quant::None;
  uint32_t M = 16;
  uint32_t ef_construction = 200;
  uint32_t ef_search = 64;
  size_t pq_m = 0;
  size_t train_size = 10000;
  uint32_t rerank = 0;  // 0 = default: 4 for sq8, 16 for pq
  int threads = 0;
  std::vector<std::string> user_cols;  // names of user columns in order
  std::vector<MetaCol> meta;           // metadata columns in order
  std::vector<int> user_to_meta;       // user column index -> meta index (-1 = vector)
};

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string lower(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string unquote(const std::string& s) {
  if (s.size() >= 2 && (s.front() == '"' || s.front() == '\'' || s.front() == '`') && s.back() == s.front())
    return s.substr(1, s.size() - 2);
  if (s.size() >= 2 && s.front() == '[' && s.back() == ']') return s.substr(1, s.size() - 2);
  return s;
}

bool valid_ident(const std::string& s) {
  if (s.empty() || s.size() > 128) return false;
  if (!(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
  return true;
}

bool parse_uint(const std::string& s, uint64_t lo, uint64_t hi, uint64_t& out) {
  if (s.empty() || s.size() > 12) return false;
  uint64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + uint64_t(c - '0');
  }
  if (v < lo || v > hi) return false;
  out = v;
  return true;
}

size_t default_pq_m(size_t dim) {
  for (size_t m = std::max<size_t>(dim / 4, 1); m >= 1; --m)
    if (dim % m == 0) return m;
  return 1;
}

bool parse_options(int argc, const char* const* argv, const std::string& table, Options& o,
                   std::string& err) {
  for (int i = 3; i < argc; ++i) {
    const std::string arg = trim(argv[i]);
    if (arg.empty()) continue;
    const size_t eq = arg.find('=');
    if (eq != std::string::npos) {
      const std::string key = lower(trim(arg.substr(0, eq)));
      const std::string val = unquote(trim(arg.substr(eq + 1)));
      uint64_t u = 0;
      if (key == "metric" || key == "distance_metric") {
        if (!parse_metric(lower(val), o.metric)) {
          err = "unknown metric '" + val + "' (use l2, cosine or ip)";
          return false;
        }
      } else if (key == "quant" || key == "quantization") {
        if (!parse_quant(lower(val), o.quant)) {
          err = "unknown quant '" + val + "' (use none, sq8 or pq)";
          return false;
        }
      } else if (key == "m") {
        if (!parse_uint(val, 2, 128, u)) {
          err = "M must be an integer between 2 and 128";
          return false;
        }
        o.M = uint32_t(u);
      } else if (key == "ef_construction") {
        if (!parse_uint(val, 1, 100000, u)) {
          err = "ef_construction must be an integer between 1 and 100000";
          return false;
        }
        o.ef_construction = uint32_t(u);
      } else if (key == "ef_search" || key == "ef") {
        if (!parse_uint(val, 1, 100000, u)) {
          err = "ef_search must be an integer between 1 and 100000";
          return false;
        }
        o.ef_search = uint32_t(u);
      } else if (key == "pq_m") {
        if (!parse_uint(val, 1, 65536, u)) {
          err = "pq_m must be a positive integer";
          return false;
        }
        o.pq_m = size_t(u);
      } else if (key == "train_size") {
        if (!parse_uint(val, 256, 100000000, u)) {
          err = "train_size must be an integer >= 256";
          return false;
        }
        o.train_size = size_t(u);
      } else if (key == "rerank") {
        if (!parse_uint(val, 1, 1000, u)) {
          err = "rerank must be an integer between 1 and 1000";
          return false;
        }
        o.rerank = uint32_t(u);
      } else if (key == "threads") {
        if (!parse_uint(val, 0, 1024, u)) {
          err = "threads must be an integer between 0 and 1024";
          return false;
        }
        o.threads = int(u);
      } else {
        err = "unknown option '" + key + "'";
        return false;
      }
      continue;
    }

    // Column definition: "name type".
    size_t sp = 0;
    while (sp < arg.size() && !std::isspace(static_cast<unsigned char>(arg[sp]))) ++sp;
    const std::string name = unquote(arg.substr(0, sp));
    const std::string type = trim(arg.substr(sp));
    const std::string ltype = lower(type);
    if (!valid_ident(name)) {
      err = "invalid column name '" + name + "'";
      return false;
    }
    const std::string lname = lower(name);
    if (lname == "distance" || lname == "k" || lname == "ef" || lname == "rowid" ||
        lname == lower(table) || lname == "id" || lname == "vec") {
      err = "column name '" + name + "' is reserved";
      return false;
    }
    for (const auto& c : o.user_cols) {
      if (lower(c) == lname) {
        err = "duplicate column '" + name + "'";
        return false;
      }
    }

    const size_t lb = ltype.find('[');
    if (lb != std::string::npos) {
      const std::string base = trim(ltype.substr(0, lb));
      const size_t rb = ltype.find(']', lb);
      if ((base != "float" && base != "float32" && base != "f32") || rb == std::string::npos ||
          trim(ltype.substr(rb + 1)) != "") {
        err = "vector column type must look like float[N]";
        return false;
      }
      uint64_t d = 0;
      if (!parse_uint(trim(ltype.substr(lb + 1, rb - lb - 1)), 1, 65536, d)) {
        err = "vector dimension must be between 1 and 65536";
        return false;
      }
      if (!o.vec_col.empty()) {
        err = "only one vector column is supported";
        return false;
      }
      o.vec_col = name;
      o.vec_pos = int(o.user_cols.size());
      o.dim = size_t(d);
      o.user_cols.push_back(name);
      o.user_to_meta.push_back(-1);
      continue;
    }
    static const char* kTypes[] = {"", "text", "integer", "int", "real", "float", "double",
                                   "blob", "numeric", "any", "boolean"};
    bool ok = false;
    for (const char* t : kTypes) ok |= ltype == t;
    if (!ok) {
      err = "unsupported column type '" + type + "' (use text, integer, real, blob, any)";
      return false;
    }
    o.user_to_meta.push_back(int(o.meta.size()));
    o.meta.push_back({name, ltype == "any" ? "" : type});
    o.user_cols.push_back(name);
  }
  if (o.vec_col.empty()) {
    err = "a vector column is required, e.g. embedding float[384]";
    return false;
  }
  if (o.rerank == 0) o.rerank = o.quant == Quant::PQ ? 16 : 4;
  if (o.quant == Quant::PQ) {
    if (o.pq_m == 0) o.pq_m = default_pq_m(o.dim);
    if (o.dim % o.pq_m != 0) {
      err = "pq_m must divide the vector dimension";
      return false;
    }
  }
  return true;
}

// ------------------------------------------------------------------ vtab

struct VTab;

struct Cursor : sqlite3_vtab_cursor {
  VTab* vt = nullptr;
  int mode = 0;  // 1 = knn, 2 = rowid lookup, 3 = full scan
  std::vector<std::pair<RowId, float>> rows;
  size_t pos = 0;
  bool eof = true;
  Stmt scan;     // mode 3
  Stmt row;      // lazily loaded row for modes 1/2
  RowId row_rid = 0;
  bool row_ok = false;
};

struct VTab : sqlite3_vtab {
  sqlite3* db = nullptr;
  std::string schema, name;
  Options opt;
  int n_user = 0;  // number of user columns
  int col_dist = 0, col_k = 0, col_ef = 0, col_cmd = 0;

  std::unique_ptr<Hnsw> index;
  int64_t gen = -1;        // meta generation the index reflects
  bool full_rewrite = false;

  std::vector<RowId> pending;  // row ids touched in the current transaction
  size_t applied = 0;          // pending[0, applied) are reflected in `index`
  uint64_t apply_epoch = 0;    // increments each time pending ops are applied
  uint64_t txn_epoch = 0;      // apply_epoch when the current write transaction began
  struct Mark {
    size_t pending;
    uint64_t epoch;
  };
  std::map<int, Mark> marks;

  Stmt st_gen, st_get_vec, st_insert_mode[3], st_delete, st_data_version;
  std::map<std::string, std::unique_ptr<Stmt>> filter_stmts;

  // Filter cache (see run_knn). Versions change on any event that could
  // change a cached allow-list.
  struct CachedFilter {
    std::string key;
    uint64_t version;
    std::shared_ptr<const Bitset> bits;
  };
  std::vector<CachedFilter> filter_cache;
  uint64_t write_seq = 0;      // bumped by every write and rollback on this connection
  uint64_t index_version = 0;  // bumped whenever node ids may change

  std::string shadow(const char* suffix) const {
    return quote_id(schema) + "." + quote_id(name + "_" + suffix);
  }

  void reset_statements() {
    st_gen.finalize();
    st_get_vec.finalize();
    for (Stmt& s : st_insert_mode) s.finalize();
    st_delete.finalize();
    st_data_version.finalize();
    filter_stmts.clear();
    filter_cache.clear();
  }

  void unload() {
    index.reset();
    ++index_version;
    filter_cache.clear();
    gen = -1;
    applied = 0;
    full_rewrite = false;
  }
};

// Exception carrying an SQLite result code.
struct SqlError : std::runtime_error {
  int rc;
  SqlError(int code, const std::string& m) : std::runtime_error(m), rc(code) {}
};

void check(VTab* vt, int rc, const char* what) {
  if (rc != SQLITE_OK && rc != SQLITE_ROW && rc != SQLITE_DONE)
    throw SqlError(rc, std::string("veclite: ") + what + ": " + sqlite3_errmsg(vt->db));
}

void prepare(VTab* vt, Stmt& st, const std::string& sql) {
  if (!st) check(vt, st.prepare(vt->db, sql), "prepare");
}

int exec(VTab* vt, const std::string& sql) {
  char* zerr = nullptr;
  const int rc = sqlite3_exec(vt->db, sql.c_str(), nullptr, nullptr, &zerr);
  if (rc != SQLITE_OK) {
    std::string m = zerr ? zerr : sqlite3_errstr(rc);
    sqlite3_free(zerr);
    throw SqlError(rc, "veclite: " + m);
  }
  return rc;
}

void set_error(sqlite3_vtab* vt, const std::string& msg) {
  sqlite3_free(vt->zErrMsg);
  vt->zErrMsg = sqlite3_mprintf("%s", msg.c_str());
}

// Runs f, converting exceptions into SQLite errors on the vtab.
template <class F>
int guarded(sqlite3_vtab* vt, F&& f) {
  try {
    return f();
  } catch (const SqlError& e) {
    set_error(vt, e.what());
    return e.rc == SQLITE_OK ? SQLITE_ERROR : e.rc;
  } catch (const std::bad_alloc&) {
    return SQLITE_NOMEM;
  } catch (const std::exception& e) {
    set_error(vt, e.what());
    return SQLITE_ERROR;
  }
}

// ------------------------------------------------------------------ meta helpers

int64_t meta_int(VTab* vt, const char* key, int64_t dflt) {
  Stmt s;
  check(vt, s.prepare(vt->db, "SELECT v FROM " + vt->shadow("meta") + " WHERE k = ?"), "read meta");
  sqlite3_bind_text(s.get(), 1, key, -1, SQLITE_STATIC);
  if (sqlite3_step(s.get()) == SQLITE_ROW && sqlite3_column_type(s.get(), 0) != SQLITE_NULL)
    return sqlite3_column_int64(s.get(), 0);
  return dflt;
}

std::string meta_blob(VTab* vt, const char* key) {
  Stmt s;
  check(vt, s.prepare(vt->db, "SELECT v FROM " + vt->shadow("meta") + " WHERE k = ?"), "read meta");
  sqlite3_bind_text(s.get(), 1, key, -1, SQLITE_STATIC);
  if (sqlite3_step(s.get()) == SQLITE_ROW && sqlite3_column_type(s.get(), 0) == SQLITE_BLOB) {
    const void* p = sqlite3_column_blob(s.get(), 0);
    return std::string(static_cast<const char*>(p), size_t(sqlite3_column_bytes(s.get(), 0)));
  }
  return {};
}

void meta_set_int(VTab* vt, Stmt& s, const char* key, int64_t v) {
  sqlite3_bind_text(s.get(), 1, key, -1, SQLITE_STATIC);
  sqlite3_bind_int64(s.get(), 2, v);
  check(vt, sqlite3_step(s.get()), "write meta");
  s.reset();
}

void meta_set_text(VTab* vt, Stmt& s, const char* key, const std::string& v) {
  sqlite3_bind_text(s.get(), 1, key, -1, SQLITE_STATIC);
  sqlite3_bind_text(s.get(), 2, v.c_str(), int(v.size()), SQLITE_TRANSIENT);
  check(vt, sqlite3_step(s.get()), "write meta");
  s.reset();
}

int64_t read_gen(VTab* vt) {
  prepare(vt, vt->st_gen, "SELECT v FROM " + vt->shadow("meta") + " WHERE k = 'gen'");
  ResetGuard g{vt->st_gen};
  if (sqlite3_step(vt->st_gen.get()) == SQLITE_ROW) return sqlite3_column_int64(vt->st_gen.get(), 0);
  return 0;
}

// ------------------------------------------------------------------ index management

std::unique_ptr<Hnsw> new_index(const Options& o) {
  HnswParams p;
  p.M = o.M;
  p.ef_construction = o.ef_construction;
  p.train_size = o.train_size;
  p.threads = o.threads;
  return std::make_unique<Hnsw>(o.dim, o.metric, o.quant, o.pq_m, p);
}

// Copies a stored float32 blob, normalizing for cosine.
void load_floats(const VTab* vt, const void* blob, int nbytes, std::vector<float>& out) {
  if (nbytes != int(vt->opt.dim * sizeof(float)))
    throw SqlError(SQLITE_CORRUPT, "veclite: stored vector has the wrong size");
  out.resize(vt->opt.dim);
  std::memcpy(out.data(), blob, size_t(nbytes));
  for (float f : out)
    if (!std::isfinite(f)) throw SqlError(SQLITE_CORRUPT, "veclite: stored vector is not finite");
  if (vt->opt.metric == Metric::Cosine) normalize(out.data(), out.size());
}

// Rebuilds the whole index from <name>_data.
void build_from_data(VTab* vt) {
  auto idx = new_index(vt->opt);
  Stmt s;
  check(vt, s.prepare(vt->db, "SELECT id, vec FROM " + vt->shadow("data") + " ORDER BY id"), "scan data");
  const size_t chunk = 65536;
  std::vector<float> vecs;
  std::vector<RowId> rids;
  std::vector<float> tmp;
  auto flush = [&] {
    idx->add_batch(vecs.data(), rids.data(), rids.size());
    vecs.clear();
    rids.clear();
  };
  int rc;
  while ((rc = sqlite3_step(s.get())) == SQLITE_ROW) {
    load_floats(vt, sqlite3_column_blob(s.get(), 1), sqlite3_column_bytes(s.get(), 1), tmp);
    rids.push_back(sqlite3_column_int64(s.get(), 0));
    vecs.insert(vecs.end(), tmp.begin(), tmp.end());
    if (rids.size() >= chunk) flush();
  }
  check(vt, rc, "scan data");
  if (!rids.empty()) flush();
  idx->mark_all_dirty();
  vt->index = std::move(idx);
  vt->full_rewrite = true;
  ++vt->index_version;
}

// Loads the persisted graph. Falls back to a rebuild if the graph does not
// match the data table.
void load(VTab* vt) {
  vt->unload();
  const int64_t gen = read_gen(vt);
  const int64_t count = meta_int(vt, "node_count", 0);
  const int64_t entry = meta_int(vt, "entry", -1);
  const int64_t maxlevel = meta_int(vt, "max_level", -1);
  const std::string qblob = meta_blob(vt, "quantizer");

  auto idx = new_index(vt->opt);
  bool ok = true;
  try {
    // Never trust node_count for allocation: it must match the graph rows.
    {
      Stmt c;
      check(vt, c.prepare(vt->db, "SELECT count(*) FROM " + vt->shadow("graph")), "count graph");
      sqlite3_step(c.get());
      const int64_t rows = sqlite3_column_int64(c.get(), 0);
      if (count < 0 || count != rows || count > int64_t(UINT32_MAX) || entry < -1 || entry >= count ||
          maxlevel < -1 || maxlevel > 30 || (count == 0) != (entry < 0))
        throw veclite::Error("veclite: graph metadata does not match the graph");
    }
    if (!qblob.empty()) idx->store().load_quantizer(qblob.data(), qblob.size());
    idx->import_begin(size_t(count), entry, int(maxlevel));
    Stmt s;
    // Live nodes take their vector from _data (unless stored as codes) and
    // must have a row there; d.id IS NULL flags a live node without one.
    check(vt,
          s.prepare(vt->db, "SELECT g.node, g.rid, g.level, g.flags, g.links, "
                            "CASE WHEN g.flags = 0 THEN coalesce(g.vec, d.vec) ELSE g.vec END, "
                            "g.flags = 0 AND d.id IS NULL FROM " +
                                vt->shadow("graph") + " g LEFT JOIN " + vt->shadow("data") +
                                " d ON d.id = g.rid ORDER BY g.node"),
          "read graph");
    const bool quantized = idx->store().quantized();
    std::vector<float> tmp;
    int64_t seen = 0;
    int rc;
    while ((rc = sqlite3_step(s.get())) == SQLITE_ROW) {
      const int64_t node = sqlite3_column_int64(s.get(), 0);
      if (node != seen || node >= count) {
        ok = false;
        break;
      }
      ++seen;
      if (sqlite3_column_type(s.get(), 5) == SQLITE_NULL || sqlite3_column_int(s.get(), 6) != 0) {
        ok = false;  // live node whose row disappeared, or a vector is missing
        break;
      }
      const void* vec = sqlite3_column_blob(s.get(), 5);
      int vlen = sqlite3_column_bytes(s.get(), 5);
      if (!quantized) {
        load_floats(vt, vec, vlen, tmp);
        vec = tmp.data();
        vlen = int(tmp.size() * sizeof(float));
      }
      idx->import_node(NodeId(node), sqlite3_column_int64(s.get(), 1), sqlite3_column_int(s.get(), 2),
                       sqlite3_column_int(s.get(), 3) != 0, sqlite3_column_blob(s.get(), 4),
                       size_t(sqlite3_column_bytes(s.get(), 4)), vec, size_t(vlen));
    }
    if (ok) check(vt, rc, "read graph");
    if (ok && seen != count) ok = false;
    if (ok) idx->import_end();
    if (ok) {
      // The graph reflects the last commit; the data table also holds this
      // transaction's pending changes. Compare the two outside the pending
      // row ids: anything else that disagrees means the graph is stale.
      std::vector<RowId> p(vt->pending.begin(), vt->pending.end());
      std::sort(p.begin(), p.end());
      p.erase(std::unique(p.begin(), p.end()), p.end());
      int64_t graph_in = 0, data_in = 0;
      Stmt look;
      check(vt, look.prepare(vt->db, "SELECT 1 FROM " + vt->shadow("data") + " WHERE id = ?"), "lookup");
      for (RowId r : p) {
        graph_in += idx->contains(r) ? 1 : 0;
        sqlite3_bind_int64(look.get(), 1, r);
        data_in += sqlite3_step(look.get()) == SQLITE_ROW ? 1 : 0;
        sqlite3_reset(look.get());
      }
      Stmt c;
      check(vt, c.prepare(vt->db, "SELECT count(*) FROM " + vt->shadow("data")), "count");
      sqlite3_step(c.get());
      ok = sqlite3_column_int64(c.get(), 0) - data_in == int64_t(idx->live_count()) - graph_in;
    }
  } catch (const veclite::Error&) {
    ok = false;  // corrupt graph: rebuild from the data, which is the source of truth
  } catch (const SqlError& e) {
    if (e.rc != SQLITE_CORRUPT) throw;  // e.g. SQLITE_BUSY: report it, don't rebuild
    ok = false;
  }
  vt->gen = gen;
  if (ok) {
    vt->index = std::move(idx);
    vt->applied = 0;  // replay this transaction's pending row ids
  } else {
    build_from_data(vt);
    // A rebuild reads the data table as it is now, pending changes included.
    vt->applied = vt->pending.size();
    ++vt->apply_epoch;
  }
}

void apply_pending(VTab* vt) {
  if (vt->applied >= vt->pending.size()) return;
  std::vector<RowId> touched(vt->pending.begin() + std::ptrdiff_t(vt->applied), vt->pending.end());
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

  Hnsw& idx = *vt->index;
  for (RowId r : touched) idx.remove(r);

  prepare(vt, vt->st_get_vec, "SELECT vec FROM " + vt->shadow("data") + " WHERE id = ?");
  std::vector<float> vecs, tmp;
  std::vector<RowId> rids;
  for (RowId r : touched) {
    ResetGuard g{vt->st_get_vec};
    sqlite3_bind_int64(vt->st_get_vec.get(), 1, r);
    const int rc = sqlite3_step(vt->st_get_vec.get());
    if (rc == SQLITE_ROW) {
      load_floats(vt, sqlite3_column_blob(vt->st_get_vec.get(), 0),
                  sqlite3_column_bytes(vt->st_get_vec.get(), 0), tmp);
      rids.push_back(r);
      vecs.insert(vecs.end(), tmp.begin(), tmp.end());
    } else {
      check(vt, rc, "read vector");
    }
  }
  idx.add_batch(vecs.data(), rids.data(), rids.size());
  ++vt->index_version;
  vt->applied = vt->pending.size();
  ++vt->apply_epoch;

  // Too many tombstones slow searches down: compact by rebuilding.
  if (idx.deleted_count() >= 1000 && idx.deleted_count() > idx.live_count()) build_from_data(vt);
}

// Makes the in-memory index current: (re)load if needed, then apply pending.
void ensure_ready(VTab* vt) {
  if (!vt->index || read_gen(vt) != vt->gen) load(vt);
  apply_pending(vt);
}

void flush(VTab* vt) {
  Hnsw& idx = *vt->index;
  if (vt->full_rewrite) exec(vt, "DELETE FROM " + vt->shadow("graph"));
  const std::vector<NodeId> dirty = idx.take_dirty();
  if (!dirty.empty()) {
    Stmt ins;
    check(vt,
          ins.prepare(vt->db, "INSERT OR REPLACE INTO " + vt->shadow("graph") +
                                  "(node, rid, level, flags, links, vec) VALUES (?, ?, ?, ?, ?, ?)"),
          "prepare graph write");
    const bool quantized = idx.store().quantized();
    const size_t cs = idx.store().code_size();
    for (NodeId id : dirty) {
      const std::string lk = idx.links_blob(id);
      sqlite3_bind_int64(ins.get(), 1, id);
      sqlite3_bind_int64(ins.get(), 2, idx.rid(id));
      sqlite3_bind_int(ins.get(), 3, idx.level(id));
      sqlite3_bind_int(ins.get(), 4, idx.deleted(id) ? 1 : 0);
      sqlite3_bind_blob(ins.get(), 5, lk.data(), int(lk.size()), SQLITE_STATIC);
      // Live float vectors live in <name>_data; codes and tombstones here.
      if (quantized || idx.deleted(id))
        sqlite3_bind_blob(ins.get(), 6, idx.store().raw(id), int(cs), SQLITE_STATIC);
      else
        sqlite3_bind_null(ins.get(), 6);
      check(vt, sqlite3_step(ins.get()), "write graph");
      ins.reset();
    }
  }
  Stmt m;
  check(vt, m.prepare(vt->db, "INSERT OR REPLACE INTO " + vt->shadow("meta") + "(k, v) VALUES (?, ?)"),
        "prepare meta write");
  meta_set_int(vt, m, "node_count", int64_t(idx.size()));
  meta_set_int(vt, m, "entry", idx.entry_point());
  meta_set_int(vt, m, "max_level", idx.max_level());
  meta_set_int(vt, m, "deleted", int64_t(idx.deleted_count()));
  meta_set_int(vt, m, "quantized", idx.store().quantized() ? 1 : 0);
  if (idx.store().quantized()) {
    const std::string q = idx.store().serialize_quantizer();
    sqlite3_bind_text(m.get(), 1, "quantizer", -1, SQLITE_STATIC);
    sqlite3_bind_blob(m.get(), 2, q.data(), int(q.size()), SQLITE_TRANSIENT);
    check(vt, sqlite3_step(m.get()), "write meta");
    m.reset();
  }
  const int64_t gen = read_gen(vt) + 1;
  meta_set_int(vt, m, "gen", gen);
  vt->gen = gen;
  vt->full_rewrite = false;
  idx.clear_meta_dirty();
}

// ------------------------------------------------------------------ create / connect

std::string declare_sql(const VTab* vt) {
  std::string s = "CREATE TABLE x(";
  for (size_t i = 0; i < vt->opt.user_cols.size(); ++i) {
    const int m = vt->opt.user_to_meta[i];
    s += quote_id(vt->opt.user_cols[i]);
    if (m < 0)
      s += " BLOB";
    else if (!vt->opt.meta[size_t(m)].type.empty())
      s += " " + vt->opt.meta[size_t(m)].type;
    s += ", ";
  }
  s += "distance REAL HIDDEN, k INTEGER HIDDEN, ef INTEGER HIDDEN, " + quote_id(vt->name) + " HIDDEN)";
  return s;
}

int connect_impl(sqlite3* db, int argc, const char* const* argv, sqlite3_vtab** out, char** pzErr,
                 bool create) {
  auto vt = std::make_unique<VTab>();
  vt->db = db;
  vt->schema = argv[1];
  vt->name = argv[2];
  std::string err;
  if (!parse_options(argc, argv, vt->name, vt->opt, err)) {
    *pzErr = sqlite3_mprintf("veclite: %s", err.c_str());
    return SQLITE_ERROR;
  }
  vt->n_user = int(vt->opt.user_cols.size());
  vt->col_dist = vt->n_user;
  vt->col_k = vt->n_user + 1;
  vt->col_ef = vt->n_user + 2;
  vt->col_cmd = vt->n_user + 3;

  if (create) {
    try {
      std::string data = "CREATE TABLE " + vt->shadow("data") + "(id INTEGER PRIMARY KEY, vec BLOB NOT NULL";
      for (const auto& c : vt->opt.meta) {
        data += ", " + quote_id(c.name);
        if (!c.type.empty()) data += " " + c.type;
      }
      data += ")";
      exec(vt.get(), data);
      for (const auto& c : vt->opt.meta) {
        // Index names may linger from a renamed table: pick an unused one.
        std::string iname = vt->name + "_data_" + c.name;
        for (int n = 2;; ++n) {
          Stmt q;
          check(vt.get(),
                q.prepare(db, "SELECT 1 FROM " + quote_id(vt->schema) + ".sqlite_master WHERE name = ?"),
                "index name");
          sqlite3_bind_text(q.get(), 1, iname.c_str(), -1, SQLITE_TRANSIENT);
          if (sqlite3_step(q.get()) != SQLITE_ROW) break;
          iname = vt->name + "_data_" + c.name + "_" + std::to_string(n);
        }
        exec(vt.get(), "CREATE INDEX " + quote_id(vt->schema) + "." + quote_id(iname) + " ON " +
                           quote_id(vt->name + "_data") + "(" + quote_id(c.name) + ")");
      }
      exec(vt.get(), "CREATE TABLE " + vt->shadow("graph") +
                         "(node INTEGER PRIMARY KEY, rid INTEGER NOT NULL, level INTEGER NOT NULL, "
                         "flags INTEGER NOT NULL, links BLOB NOT NULL, vec BLOB)");
      exec(vt.get(), "CREATE TABLE " + vt->shadow("meta") + "(k TEXT PRIMARY KEY, v) WITHOUT ROWID");
      Stmt m;
      check(vt.get(),
            m.prepare(db, "INSERT INTO " + vt->shadow("meta") + "(k, v) VALUES (?, ?)"), "init meta");
      meta_set_int(vt.get(), m, "format", kFormatVersion);
      meta_set_int(vt.get(), m, "dim", int64_t(vt->opt.dim));
      meta_set_text(vt.get(), m, "metric", metric_name(vt->opt.metric));
      meta_set_text(vt.get(), m, "quant", quant_name(vt->opt.quant));
      meta_set_int(vt.get(), m, "M", vt->opt.M);
      meta_set_int(vt.get(), m, "ef_construction", vt->opt.ef_construction);
      meta_set_int(vt.get(), m, "pq_m", int64_t(vt->opt.pq_m));
      meta_set_int(vt.get(), m, "gen", 0);
      meta_set_int(vt.get(), m, "node_count", 0);
      meta_set_int(vt.get(), m, "entry", -1);
      meta_set_int(vt.get(), m, "max_level", -1);
    } catch (const std::exception& e) {
      *pzErr = sqlite3_mprintf("%s", e.what());
      return SQLITE_ERROR;
    }
  } else {
    try {
      const int64_t dim = meta_int(vt.get(), "dim", -1);
      if (dim != int64_t(vt->opt.dim)) {
        *pzErr = sqlite3_mprintf("veclite: stored dimension %lld does not match declaration",
                                 static_cast<long long>(dim));
        return SQLITE_ERROR;
      }
      if (meta_int(vt.get(), "format", 0) > kFormatVersion) {
        *pzErr = sqlite3_mprintf("veclite: table was written by a newer version of veclite");
        return SQLITE_ERROR;
      }
    } catch (const std::exception& e) {
      *pzErr = sqlite3_mprintf("%s", e.what());
      return SQLITE_ERROR;
    }
  }

  const int rc = sqlite3_declare_vtab(db, declare_sql(vt.get()).c_str());
  if (rc != SQLITE_OK) {
    *pzErr = sqlite3_mprintf("veclite: %s", sqlite3_errmsg(db));
    return rc;
  }
  sqlite3_vtab_config(db, SQLITE_VTAB_INNOCUOUS);
  sqlite3_vtab_config(db, SQLITE_VTAB_CONSTRAINT_SUPPORT, 1);
  *out = vt.release();
  return SQLITE_OK;
}

int xCreate(sqlite3* db, void*, int argc, const char* const* argv, sqlite3_vtab** out, char** err) {
  return connect_impl(db, argc, argv, out, err, true);
}

int xConnect(sqlite3* db, void*, int argc, const char* const* argv, sqlite3_vtab** out, char** err) {
  return connect_impl(db, argc, argv, out, err, false);
}

int xDisconnect(sqlite3_vtab* p) {
  delete static_cast<VTab*>(p);
  return SQLITE_OK;
}

int xDestroy(sqlite3_vtab* p) {
  VTab* vt = static_cast<VTab*>(p);
  const int rc = guarded(p, [&] {
    vt->reset_statements();
    exec(vt, "DROP TABLE IF EXISTS " + vt->shadow("data"));  // also drops its indexes
    exec(vt, "DROP TABLE IF EXISTS " + vt->shadow("graph"));
    exec(vt, "DROP TABLE IF EXISTS " + vt->shadow("meta"));
    return SQLITE_OK;
  });
  if (rc == SQLITE_OK) delete vt;
  return rc;
}

// ------------------------------------------------------------------ planning

// idxStr encodes the meaning of each argv slot passed to xFilter:
//   'M' query vector, 'K' k, 'L' limit, 'E' ef, 'R' rowid,
//   'F' + 3-digit metadata index + op letter for filters.
int xBestIndex(sqlite3_vtab* p, sqlite3_index_info* info) {
  VTab* vt = static_cast<VTab*>(p);
  int match = -1, kc = -1, lim = -1, off = -1, efc = -1, rid = -1;
  bool unusable_match = false;
  std::vector<std::pair<int, char>> filters;  // constraint index, op letter

  for (int i = 0; i < info->nConstraint; ++i) {
    const auto& c = info->aConstraint[i];
    const bool is_vec = c.iColumn == vt->opt.vec_pos;
    if (c.op == SQLITE_INDEX_CONSTRAINT_MATCH && is_vec) {
      if (!c.usable) {
        unusable_match = true;
        continue;
      }
      match = i;
      continue;
    }
    if (!c.usable) continue;
    if (c.op == SQLITE_INDEX_CONSTRAINT_LIMIT) {
      lim = i;
    } else if (c.op == SQLITE_INDEX_CONSTRAINT_OFFSET) {
      off = i;
    } else if (c.iColumn == vt->col_k && c.op == SQLITE_INDEX_CONSTRAINT_EQ) {
      kc = i;
    } else if (c.iColumn == vt->col_ef && c.op == SQLITE_INDEX_CONSTRAINT_EQ) {
      efc = i;
    } else if (c.iColumn == -1 && c.op == SQLITE_INDEX_CONSTRAINT_EQ) {
      rid = i;
    } else if (c.iColumn >= 0 && c.iColumn < vt->n_user && !is_vec) {
      char op = 0;
      switch (c.op) {
        case SQLITE_INDEX_CONSTRAINT_EQ:
          op = '=';
          // `col IN (...)`: ask SQLite for the whole list in one xFilter call
          // (3.38+), so k/LIMIT apply to the union instead of per value.
          if (sqlite3_libversion_number() >= 3038000 && sqlite3_vtab_in(info, i, -1)) {
            sqlite3_vtab_in(info, i, 1);
            op = 'I';
          }
          break;
        case SQLITE_INDEX_CONSTRAINT_GT: op = '>'; break;
        case SQLITE_INDEX_CONSTRAINT_GE: op = 'g'; break;
        case SQLITE_INDEX_CONSTRAINT_LT: op = '<'; break;
        case SQLITE_INDEX_CONSTRAINT_LE: op = 'l'; break;
        case SQLITE_INDEX_CONSTRAINT_NE: op = '!'; break;
        default: break;
      }
      if (op) filters.emplace_back(i, op);
    }
  }

  if (match < 0 && unusable_match) return SQLITE_CONSTRAINT;  // force a plan where MATCH is usable

  std::string idx;
  int argn = 0;
  auto use = [&](int ci, bool omit) {
    info->aConstraintUsage[ci].argvIndex = ++argn;
    info->aConstraintUsage[ci].omit = omit ? 1 : 0;
  };

  if (match >= 0) {
    info->idxNum = 1;
    use(match, true);
    idx += 'M';
    if (kc >= 0) {
      use(kc, true);
      idx += 'K';
    }
    if (lim >= 0) {
      use(lim, false);
      idx += 'L';
      if (off >= 0) {
        use(off, false);
        idx += 'O';
      }
    }
    if (efc >= 0) {
      use(efc, true);
      idx += 'E';
    }
    for (const auto& f : filters) {
      const int col = info->aConstraint[f.first].iColumn;
      const int meta = vt->opt.user_to_meta[size_t(col)];
      char buf[24];
      std::snprintf(buf, sizeof(buf), "F%d%c", meta, f.second);  // op letters are never digits
      use(f.first, false);  // SQLite re-checks; results already satisfy it
      idx += buf;
    }
    if (info->nOrderBy == 1 && info->aOrderBy[0].iColumn == vt->col_dist && !info->aOrderBy[0].desc)
      info->orderByConsumed = 1;
    info->estimatedCost = 10.0;
    info->estimatedRows = 10;
  } else if (rid >= 0) {
    info->idxNum = 2;
    use(rid, true);
    idx += 'R';
    info->estimatedCost = 1.0;
    info->estimatedRows = 1;
    info->idxFlags = SQLITE_INDEX_SCAN_UNIQUE;
  } else {
    info->idxNum = 3;
    info->estimatedCost = 1e6;
    info->estimatedRows = 1000000;
  }
  info->idxStr = sqlite3_mprintf("%s", idx.c_str());
  info->needToFreeIdxStr = 1;
  return SQLITE_OK;
}

// ------------------------------------------------------------------ cursors

int xOpen(sqlite3_vtab* p, sqlite3_vtab_cursor** out) {
  auto* c = new (std::nothrow) Cursor();
  if (!c) return SQLITE_NOMEM;
  c->vt = static_cast<VTab*>(p);
  *out = c;
  return SQLITE_OK;
}

int xClose(sqlite3_vtab_cursor* cur) {
  delete static_cast<Cursor*>(cur);
  return SQLITE_OK;
}

std::string select_row_sql(const VTab* vt) {
  std::string s = "SELECT id, vec";
  for (const auto& c : vt->opt.meta) s += ", " + quote_id(c.name);
  s += " FROM " + vt->shadow("data");
  return s;
}

// Appends a type-tagged encoding of v to a cache key.
void append_value_key(std::string& out, sqlite3_value* v) {
  const int t = sqlite3_value_type(v);
  out += char('0' + t);
  if (t == SQLITE_INTEGER) {
    const sqlite3_int64 i = sqlite3_value_int64(v);
    out.append(reinterpret_cast<const char*>(&i), sizeof(i));
  } else if (t == SQLITE_FLOAT) {
    const double d = sqlite3_value_double(v);
    out.append(reinterpret_cast<const char*>(&d), sizeof(d));
  } else if (t == SQLITE_TEXT || t == SQLITE_BLOB) {
    const void* p = t == SQLITE_TEXT ? static_cast<const void*>(sqlite3_value_text(v)) : sqlite3_value_blob(v);
    const int n = sqlite3_value_bytes(v);
    out += std::to_string(n) + ':';
    if (p) out.append(static_cast<const char*>(p), size_t(n));
  }
  out += '\x1e';
}

// Everything that can change a filter's result: other connections' commits
// (PRAGMA data_version), this connection's writes, and index changes.
uint64_t filter_version(VTab* vt) {
  prepare(vt, vt->st_data_version, "PRAGMA " + quote_id(vt->schema) + ".data_version");
  ResetGuard g{vt->st_data_version};
  int64_t dv = 0;
  if (sqlite3_step(vt->st_data_version.get()) == SQLITE_ROW) dv = sqlite3_column_int64(vt->st_data_version.get(), 0);
  return uint64_t(dv) * 0x9e3779b97f4a7c15ULL ^ (vt->write_seq << 32) ^ vt->index_version;
}

const char* filter_sql_op(char op) {
  switch (op) {
    case '=': return " = ?";
    case '>': return " > ?";
    case 'g': return " >= ?";
    case '<': return " < ?";
    case 'l': return " <= ?";
    case '!': return " != ?";
  }
  return " = ?";
}

void run_knn(Cursor* c, const char* idx, int argc, sqlite3_value** argv) {
  VTab* vt = c->vt;
  sqlite3_value* qv = nullptr;
  int64_t k = -1, limit = -1, offset = 0, ef = vt->opt.ef_search;
  struct ValueFree {
    void operator()(sqlite3_value* v) const { sqlite3_value_free(v); }
  };
  struct Filter {
    int meta;
    char op;
    std::vector<sqlite3_value*> vals;
    // SQLite reuses one object while iterating an IN list, so IN values are copied.
    std::vector<std::unique_ptr<sqlite3_value, ValueFree>> owned;
  };
  std::vector<Filter> filters;
  int a = 0;
  for (const char* s = idx; *s && a < argc;) {
    const char t = *s++;
    sqlite3_value* v = argv[a++];
    switch (t) {
      case 'M': qv = v; break;
      case 'K': k = sqlite3_value_int64(v); break;
      case 'L': limit = sqlite3_value_int64(v); break;
      case 'O': offset = std::max<int64_t>(0, sqlite3_value_int64(v)); break;
      case 'E': ef = sqlite3_value_int64(v); break;
      case 'F': {
        int meta = 0;
        while (*s >= '0' && *s <= '9') meta = meta * 10 + (*s++ - '0');
        if (!*s || meta >= int(vt->opt.meta.size())) throw SqlError(SQLITE_INTERNAL, "veclite: bad plan");
        Filter f{meta, *s, {}, {}};
        if (f.op == 'I') {
          sqlite3_value* x = nullptr;
          for (int rc = sqlite3_vtab_in_first(v, &x); rc == SQLITE_OK && x; rc = sqlite3_vtab_in_next(v, &x)) {
            sqlite3_value* copy = sqlite3_value_dup(x);
            if (!copy) throw std::bad_alloc();
            f.owned.emplace_back(copy);
            f.vals.push_back(copy);
          }
        } else {
          f.vals.push_back(v);
        }
        filters.push_back(std::move(f));
        ++s;  // op letter
        break;
      }
    }
  }
  if (k < 0 && limit < 0)
    throw SqlError(SQLITE_ERROR, "veclite: a vector query needs 'k = N' or 'LIMIT N'");
  // SQLite applies OFFSET after we return rows, so fetch limit + offset.
  if (limit >= 0) limit += offset;
  if (k < 0 || (limit >= 0 && limit < k)) k = limit;
  if (k <= 0) return;
  k = std::min<int64_t>(k, 100000);
  if (ef < 0) throw SqlError(SQLITE_ERROR, "veclite: ef must be >= 0 (0 = exact search)");

  std::vector<float> q;
  std::string err;
  if (!qv || !parse_vector(qv, q, err)) throw SqlError(SQLITE_ERROR, "veclite: query " + err);
  if (q.size() != vt->opt.dim) {
    throw SqlError(SQLITE_ERROR, "veclite: query has " + std::to_string(q.size()) +
                                     " dimensions, table expects " + std::to_string(vt->opt.dim));
  }
  if (vt->opt.metric == Metric::Cosine) normalize(q.data(), q.size());

  ensure_ready(vt);
  Hnsw& index = *vt->index;
  if (index.live_count() == 0) return;

  // Metadata filters become an allow-list of graph nodes.
  std::shared_ptr<const Bitset> allow;
  if (!filters.empty()) {
    std::string key, sql = "SELECT id FROM " + vt->shadow("data") + " WHERE ";
    for (size_t i = 0; i < filters.size(); ++i) {
      const Filter& f = filters[i];
      if (f.vals.empty()) return;  // `IN ()` matches nothing
      if (i) sql += " AND ";
      sql += quote_id(vt->opt.meta[size_t(f.meta)].name);
      if (f.op == 'I') {
        sql += " IN (";
        for (size_t j = 0; j < f.vals.size(); ++j) sql += j ? ",?" : "?";
        sql += ")";
        key += std::to_string(f.meta) + "I" + std::to_string(f.vals.size()) + ";";
      } else {
        sql += filter_sql_op(f.op);
        key += std::to_string(f.meta) + f.op;
      }
    }
    // Filter cache: the allow-list for a predicate + values is reused until
    // anything that could change it happens (a write or rollback on this
    // connection, an index reload/apply, or a commit by another connection).
    std::string ckey = key + '\x1f';
    for (const Filter& f : filters)
      for (sqlite3_value* x : f.vals) append_value_key(ckey, x);
    const uint64_t version = filter_version(vt);
    for (auto it = vt->filter_cache.begin(); it != vt->filter_cache.end(); ++it) {
      if (it->key == ckey && it->version == version && it->bits->size() == index.size()) {
        allow = it->bits;
        std::rotate(vt->filter_cache.begin(), it, it + 1);  // move to front (LRU)
        break;
      }
    }
    if (!allow) {
      // Bound the statement cache (IN lists of many lengths create many keys).
      if (vt->filter_stmts.size() >= 64 && !vt->filter_stmts.count(key)) vt->filter_stmts.clear();
      auto& st = vt->filter_stmts[key];
      if (!st) {
        st = std::make_unique<Stmt>();
        check(vt, st->prepare(vt->db, sql), "prepare filter");
      }
      ResetGuard g{*st};
      int b = 1;
      for (const Filter& f : filters)
        for (sqlite3_value* x : f.vals) sqlite3_bind_value(st->get(), b++, x);
      auto bits = std::make_shared<Bitset>(index.size());
      int rc;
      NodeId node;
      while ((rc = sqlite3_step(st->get())) == SQLITE_ROW)
        if (index.find(sqlite3_column_int64(st->get(), 0), node)) bits->set(node);
      check(vt, rc, "filter");
      allow = bits;
      vt->filter_cache.insert(vt->filter_cache.begin(), {ckey, version, bits});
      if (vt->filter_cache.size() > 16) vt->filter_cache.pop_back();
    }
    if (allow->count() == 0) return;
  }

  const bool quantized = index.store().quantized();
  const size_t want = size_t(k) * (quantized ? vt->opt.rerank : 1);
  const size_t live = index.live_count();
  const size_t allowed = allow ? allow->count() : live;
  // Cost model: filtered graph search touches ~ef*M0/selectivity nodes,
  // brute force touches every allowed node once.
  const double sel = double(allowed) / double(live);
  const double graph_cost = double(std::max<int64_t>(ef, int64_t(want))) * 2.0 * vt->opt.M / std::max(sel, 1e-6);
  const bool exact = ef == 0;
  const bool brute = exact || live <= 2048 || double(allowed) <= graph_cost;

  c->rows.clear();
  if (exact && quantized) {
    // ef = 0 promises exact results: scan the float32 vectors, not the codes.
    Stmt scan;
    check(vt, scan.prepare(vt->db, "SELECT id, vec FROM " + vt->shadow("data")), "exact scan");
    std::vector<float> tmp;
    std::vector<std::pair<float, RowId>> top;  // max-heap on distance
    int rc;
    while ((rc = sqlite3_step(scan.get())) == SQLITE_ROW) {
      const RowId r = sqlite3_column_int64(scan.get(), 0);
      if (allow) {
        NodeId node;
        if (!index.find(r, node) || !allow->test(node)) continue;
      }
      load_floats(vt, sqlite3_column_blob(scan.get(), 1), sqlite3_column_bytes(scan.get(), 1), tmp);
      const float d = index.store().exact(q.data(), tmp.data());
      if (top.size() < size_t(k)) {
        top.emplace_back(d, r);
        std::push_heap(top.begin(), top.end());
      } else if (d < top.front().first) {
        std::pop_heap(top.begin(), top.end());
        top.back() = {d, r};
        std::push_heap(top.begin(), top.end());
      }
    }
    check(vt, rc, "exact scan");
    std::sort_heap(top.begin(), top.end());
    for (const auto& t : top) c->rows.emplace_back(t.second, user_distance(vt->opt.metric, t.first));
    return;
  }

  std::vector<Hit> hits = brute ? index.brute(q.data(), want, allow.get())
                                : index.search(q.data(), want, std::max<size_t>(size_t(ef), want), allow.get());
  if (quantized) {
    // Re-rank compressed-distance candidates with exact float32 vectors.
    prepare(vt, vt->st_get_vec, "SELECT vec FROM " + vt->shadow("data") + " WHERE id = ?");
    std::vector<float> tmp;
    std::vector<std::pair<float, RowId>> scored;
    for (const Hit& h : hits) {
      const RowId r = index.rid(h.node);
      ResetGuard g{vt->st_get_vec};
      sqlite3_bind_int64(vt->st_get_vec.get(), 1, r);
      if (sqlite3_step(vt->st_get_vec.get()) != SQLITE_ROW) continue;
      load_floats(vt, sqlite3_column_blob(vt->st_get_vec.get(), 0), sqlite3_column_bytes(vt->st_get_vec.get(), 0),
                  tmp);
      scored.emplace_back(index.store().exact(q.data(), tmp.data()), r);
    }
    std::sort(scored.begin(), scored.end());
    if (scored.size() > size_t(k)) scored.resize(size_t(k));
    for (const auto& s : scored) c->rows.emplace_back(s.second, user_distance(vt->opt.metric, s.first));
  } else {
    if (hits.size() > size_t(k)) hits.resize(size_t(k));
    for (const Hit& h : hits) c->rows.emplace_back(index.rid(h.node), user_distance(vt->opt.metric, h.dist));
  }
}

int xFilter(sqlite3_vtab_cursor* cur, int idxNum, const char* idxStr, int argc, sqlite3_value** argv) {
  Cursor* c = static_cast<Cursor*>(cur);
  VTab* vt = c->vt;
  return guarded(vt, [&] {
    c->mode = idxNum;
    c->rows.clear();
    c->pos = 0;
    c->row_ok = false;
    c->scan.finalize();
    if (idxNum == 1) {
      run_knn(c, idxStr ? idxStr : "", argc, argv);
      c->eof = c->rows.empty();
    } else if (idxNum == 2) {
      const RowId r = sqlite3_value_int64(argv[0]);
      if (sqlite3_value_type(argv[0]) == SQLITE_INTEGER ||
          (sqlite3_value_numeric_type(argv[0]) == SQLITE_INTEGER)) {
        Stmt s;
        check(vt, s.prepare(vt->db, "SELECT 1 FROM " + vt->shadow("data") + " WHERE id = ?"), "lookup");
        sqlite3_bind_int64(s.get(), 1, r);
        if (sqlite3_step(s.get()) == SQLITE_ROW) c->rows.emplace_back(r, 0.f);
      }
      c->eof = c->rows.empty();
    } else {
      check(vt, c->scan.prepare(vt->db, select_row_sql(vt) + " ORDER BY id"), "scan");
      const int rc = sqlite3_step(c->scan.get());
      check(vt, rc, "scan");
      c->eof = rc != SQLITE_ROW;
    }
    return SQLITE_OK;
  });
}

int xNext(sqlite3_vtab_cursor* cur) {
  Cursor* c = static_cast<Cursor*>(cur);
  if (c->mode == 3) {
    const int rc = sqlite3_step(c->scan.get());
    if (rc == SQLITE_ROW) return SQLITE_OK;
    c->eof = true;
    return rc == SQLITE_DONE ? SQLITE_OK : rc;
  }
  ++c->pos;
  c->row_ok = false;
  c->eof = c->pos >= c->rows.size();
  return SQLITE_OK;
}

int xEof(sqlite3_vtab_cursor* cur) { return static_cast<Cursor*>(cur)->eof ? 1 : 0; }

int xRowid(sqlite3_vtab_cursor* cur, sqlite3_int64* out) {
  Cursor* c = static_cast<Cursor*>(cur);
  *out = c->mode == 3 ? sqlite3_column_int64(c->scan.get(), 0) : c->rows[c->pos].first;
  return SQLITE_OK;
}

int xColumn(sqlite3_vtab_cursor* cur, sqlite3_context* ctx, int col) {
  Cursor* c = static_cast<Cursor*>(cur);
  VTab* vt = c->vt;
  if (col == vt->col_dist) {
    if (c->mode == 1)
      sqlite3_result_double(ctx, double(c->rows[c->pos].second));
    else
      sqlite3_result_null(ctx);
    return SQLITE_OK;
  }
  if (col >= vt->n_user) {
    sqlite3_result_null(ctx);
    return SQLITE_OK;
  }
  const int m = vt->opt.user_to_meta[size_t(col)];
  const int scol = m < 0 ? 1 : 2 + m;  // column in select_row_sql
  sqlite3_stmt* st;
  if (c->mode == 3) {
    st = c->scan.get();
  } else {
    if (sqlite3_vtab_nochange(ctx)) return SQLITE_OK;  // UPDATE leaves this column alone
    const RowId r = c->rows[c->pos].first;
    if (!c->row_ok || c->row_rid != r) {
      const int rc = guarded(vt, [&] {
        if (!c->row) check(vt, c->row.prepare(vt->db, select_row_sql(vt) + " WHERE id = ?"), "prepare row");
        sqlite3_reset(c->row.get());
        sqlite3_bind_int64(c->row.get(), 1, r);
        const int src = sqlite3_step(c->row.get());
        check(vt, src, "read row");
        c->row_ok = src == SQLITE_ROW;
        c->row_rid = r;
        return SQLITE_OK;
      });
      if (rc != SQLITE_OK) return rc;
    }
    if (!c->row_ok) {
      sqlite3_result_null(ctx);
      return SQLITE_OK;
    }
    st = c->row.get();
  }
  sqlite3_result_value(ctx, sqlite3_column_value(st, scol));
  return SQLITE_OK;
}

// ------------------------------------------------------------------ writes

bool same_vector(VTab* vt, RowId r, const std::vector<float>& v) {
  prepare(vt, vt->st_get_vec, "SELECT vec FROM " + vt->shadow("data") + " WHERE id = ?");
  ResetGuard g{vt->st_get_vec};
  sqlite3_bind_int64(vt->st_get_vec.get(), 1, r);
  if (sqlite3_step(vt->st_get_vec.get()) != SQLITE_ROW) return false;
  const int n = sqlite3_column_bytes(vt->st_get_vec.get(), 0);
  return size_t(n) == v.size() * sizeof(float) &&
         std::memcmp(sqlite3_column_blob(vt->st_get_vec.get(), 0), v.data(), size_t(n)) == 0;
}

void run_command(VTab* vt, sqlite3_value* cmd) {
  const char* s = reinterpret_cast<const char*>(sqlite3_value_text(cmd));
  const std::string c = s ? lower(trim(s)) : "";
  if (c == "rebuild") {
    // Recreate the graph from the data table (also retrains quantizers).
    // Keep earlier pending ids: a later ROLLBACK TO a savepoint taken before
    // this rebuild reloads the committed graph and must replay them.
    build_from_data(vt);
    vt->gen = read_gen(vt);
    ++vt->apply_epoch;
    // Make flush happen even if no rows change in this transaction.
    vt->pending.push_back(std::numeric_limits<RowId>::min());
    vt->applied = vt->pending.size();
  } else {
    throw SqlError(SQLITE_ERROR, "veclite: unknown command '" + c + "' (supported: rebuild)");
  }
}

int xUpdate(sqlite3_vtab* p, int argc, sqlite3_value** argv, sqlite3_int64* out_rowid) {
  VTab* vt = static_cast<VTab*>(p);
  ++vt->write_seq;
  return guarded(p, [&]() -> int {
    // DELETE
    if (argc == 1) {
      const RowId r = sqlite3_value_int64(argv[0]);
      prepare(vt, vt->st_delete, "DELETE FROM " + vt->shadow("data") + " WHERE id = ?");
      ResetGuard g{vt->st_delete};
      sqlite3_bind_int64(vt->st_delete.get(), 1, r);
      check(vt, sqlite3_step(vt->st_delete.get()), "delete");
      vt->pending.push_back(r);
      return SQLITE_OK;
    }

    sqlite3_value** cols = argv + 2;
    if (sqlite3_value_type(cols[vt->col_cmd]) != SQLITE_NULL) {
      if (sqlite3_value_type(argv[0]) != SQLITE_NULL)
        throw SqlError(SQLITE_ERROR, "veclite: commands must be issued with INSERT");
      run_command(vt, cols[vt->col_cmd]);
      return SQLITE_OK;
    }

    std::vector<float> v;
    std::string err;
    const bool vec_unchanged =
        sqlite3_value_type(argv[0]) != SQLITE_NULL && sqlite3_value_nochange(cols[vt->opt.vec_pos]);
    if (!vec_unchanged) {
      if (!parse_vector(cols[vt->opt.vec_pos], v, err))
        throw SqlError(SQLITE_CONSTRAINT, "veclite: " + vt->opt.vec_col + ": " + err);
      if (v.size() != vt->opt.dim) {
        throw SqlError(SQLITE_CONSTRAINT, "veclite: " + vt->opt.vec_col + " has " + std::to_string(v.size()) +
                                              " dimensions, expected " + std::to_string(vt->opt.dim));
      }
    }

    // INSERT
    if (sqlite3_value_type(argv[0]) == SQLITE_NULL) {
      std::string cols_sql = "id, vec", vals = "?, ?";
      for (const auto& m : vt->opt.meta) {
        cols_sql += ", " + quote_id(m.name);
        vals += ", ?";
      }
      // Honor INSERT OR REPLACE / OR IGNORE (SQLITE_VTAB_CONSTRAINT_SUPPORT).
      const int mode = sqlite3_vtab_on_conflict(vt->db);
      const int slot = mode == SQLITE_REPLACE ? 1 : mode == SQLITE_IGNORE ? 2 : 0;
      static const char* kVerb[] = {"INSERT", "INSERT OR REPLACE", "INSERT OR IGNORE"};
      Stmt& ins = vt->st_insert_mode[slot];
      prepare(vt, ins, std::string(kVerb[slot]) + " INTO " + vt->shadow("data") + "(" + cols_sql + ") VALUES (" +
                           vals + ")");
      ResetGuard g{ins};
      const bool has_rowid = sqlite3_value_type(argv[1]) != SQLITE_NULL;
      if (has_rowid)
        sqlite3_bind_int64(ins.get(), 1, sqlite3_value_int64(argv[1]));
      else
        sqlite3_bind_null(ins.get(), 1);
      sqlite3_bind_blob(ins.get(), 2, v.data(), int(v.size() * sizeof(float)), SQLITE_TRANSIENT);
      for (int i = 0; i < vt->n_user; ++i) {
        const int m = vt->opt.user_to_meta[size_t(i)];
        if (m >= 0) sqlite3_bind_value(ins.get(), 3 + m, cols[i]);
      }
      check(vt, sqlite3_step(ins.get()), "insert");
      if (slot == 2 && sqlite3_changes(vt->db) == 0) {
        if (has_rowid) *out_rowid = sqlite3_value_int64(argv[1]);
        return SQLITE_OK;  // ignored: row already exists
      }
      const RowId r = sqlite3_last_insert_rowid(vt->db);
      *out_rowid = r;
      vt->pending.push_back(r);  // a replaced row is re-indexed via the same id
      return SQLITE_OK;
    }

    // UPDATE
    const RowId old_r = sqlite3_value_int64(argv[0]);
    const RowId new_r = sqlite3_value_int64(argv[1]);
    const bool vec_changed = !vec_unchanged && !same_vector(vt, old_r, v);
    std::string set = "id = ?";
    if (!vec_unchanged) set += ", vec = ?";
    std::vector<int> metas;
    for (int i = 0; i < vt->n_user; ++i) {
      const int m = vt->opt.user_to_meta[size_t(i)];
      if (m >= 0 && !sqlite3_value_nochange(cols[i])) {
        set += ", " + quote_id(vt->opt.meta[size_t(m)].name) + " = ?";
        metas.push_back(i);
      }
    }
    const int mode = sqlite3_vtab_on_conflict(vt->db);
    const char* verb = mode == SQLITE_REPLACE ? "UPDATE OR REPLACE " : mode == SQLITE_IGNORE ? "UPDATE OR IGNORE " : "UPDATE ";
    Stmt st;  // the SET list varies, so prepare per call
    check(vt, st.prepare(vt->db, verb + vt->shadow("data") + " SET " + set + " WHERE id = ?"), "update");
    int b = 1;
    sqlite3_bind_int64(st.get(), b++, new_r);
    if (!vec_unchanged) sqlite3_bind_blob(st.get(), b++, v.data(), int(v.size() * sizeof(float)), SQLITE_TRANSIENT);
    for (int i : metas) sqlite3_bind_value(st.get(), b++, cols[i]);
    sqlite3_bind_int64(st.get(), b++, old_r);
    check(vt, sqlite3_step(st.get()), "update");
    if (sqlite3_changes(vt->db) == 0) return SQLITE_OK;  // UPDATE OR IGNORE skipped it
    if (vec_changed || old_r != new_r) {
      vt->pending.push_back(old_r);
      vt->pending.push_back(new_r);
    }
    return SQLITE_OK;
  });
}

// ------------------------------------------------------------------ transactions

int xBegin(sqlite3_vtab* p) {
  VTab* vt = static_cast<VTab*>(p);
  vt->txn_epoch = vt->apply_epoch;
  return SQLITE_OK;
}

int xSync(sqlite3_vtab* p) {
  VTab* vt = static_cast<VTab*>(p);
  return guarded(p, [&] {
    if (!vt->pending.empty()) {
      // Graph writes must not clobber the user's last_insert_rowid().
      const sqlite3_int64 last = sqlite3_last_insert_rowid(vt->db);
      ensure_ready(vt);
      flush(vt);
      sqlite3_set_last_insert_rowid(vt->db, last);
    }
    vt->pending.clear();
    vt->applied = 0;
    vt->marks.clear();
    return SQLITE_OK;
  });
}

int xCommit(sqlite3_vtab*) { return SQLITE_OK; }

int xRollback(sqlite3_vtab* p) {
  VTab* vt = static_cast<VTab*>(p);
  ++vt->write_seq;
  // If the index absorbed changes from this transaction, drop it; it will
  // be reloaded from the (rolled back) shadow tables.
  if (vt->apply_epoch != vt->txn_epoch || vt->applied > 0 || vt->full_rewrite) vt->unload();
  vt->pending.clear();
  vt->applied = 0;
  vt->marks.clear();
  return SQLITE_OK;
}

int xSavepoint(sqlite3_vtab* p, int i) {
  VTab* vt = static_cast<VTab*>(p);
  vt->marks[i] = {vt->pending.size(), vt->apply_epoch};
  return SQLITE_OK;
}

int xRelease(sqlite3_vtab* p, int i) {
  VTab* vt = static_cast<VTab*>(p);
  vt->marks.erase(vt->marks.lower_bound(i), vt->marks.end());
  return SQLITE_OK;
}

int xRollbackTo(sqlite3_vtab* p, int i) {
  VTab* vt = static_cast<VTab*>(p);
  ++vt->write_seq;
  auto it = vt->marks.find(i);
  if (it == vt->marks.end()) {
    vt->unload();  // unknown savepoint: be conservative
    return SQLITE_OK;
  }
  const VTab::Mark m = it->second;
  if (vt->apply_epoch != m.epoch || vt->full_rewrite) {
    // The index already absorbed work that is now rolled back. Reload from
    // the shadow tables (unchanged since the transaction began) and replay
    // the pending row ids that survive.
    vt->unload();
  }
  if (m.pending < vt->pending.size()) vt->pending.resize(m.pending);
  if (vt->applied > vt->pending.size()) vt->applied = vt->pending.size();
  vt->marks.erase(vt->marks.upper_bound(i), vt->marks.end());
  return SQLITE_OK;
}

int xRename(sqlite3_vtab* p, const char* zNew) {
  VTab* vt = static_cast<VTab*>(p);
  return guarded(p, [&] {
    vt->reset_statements();
    const std::string nn = zNew;
    for (const char* s : {"data", "graph", "meta"}) {
      exec(vt, "ALTER TABLE " + vt->shadow(s) + " RENAME TO " + quote_id(nn + "_" + s));
    }
    // Metadata indexes follow their table automatically; SQLite does not
    // allow renaming them here, and xCreate picks unused names.
    vt->name = nn;
    return SQLITE_OK;
  });
}

int xShadowName(const char* s) {
  return std::strcmp(s, "data") == 0 || std::strcmp(s, "graph") == 0 || std::strcmp(s, "meta") == 0;
}

sqlite3_module make_module() {
  sqlite3_module m;
  std::memset(&m, 0, sizeof(m));
  m.iVersion = 3;
  m.xCreate = xCreate;
  m.xConnect = xConnect;
  m.xBestIndex = xBestIndex;
  m.xDisconnect = xDisconnect;
  m.xDestroy = xDestroy;
  m.xOpen = xOpen;
  m.xClose = xClose;
  m.xFilter = xFilter;
  m.xNext = xNext;
  m.xEof = xEof;
  m.xColumn = xColumn;
  m.xRowid = xRowid;
  m.xUpdate = xUpdate;
  m.xBegin = xBegin;
  m.xSync = xSync;
  m.xCommit = xCommit;
  m.xRollback = xRollback;
  m.xRename = xRename;
  m.xSavepoint = xSavepoint;
  m.xRelease = xRelease;
  m.xRollbackTo = xRollbackTo;
  m.xShadowName = xShadowName;
  return m;
}

const sqlite3_module kModule = make_module();

}  // namespace

int register_module(sqlite3* db) { return sqlite3_create_module_v2(db, "veclite", &kModule, nullptr, nullptr); }

const char* version() { return kVersion; }

}  // namespace veclite::sql
