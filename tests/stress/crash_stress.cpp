// Crash-consistency stress test for the veclite virtual table.
//
// The parent process repeatedly spawns itself as a child writer and kills it
// at a random moment (the child also sometimes kills itself at a random
// operation, mid-transaction). The child runs random transactions on a file
// database: inserts, vector updates, metadata-only updates, rowid changes,
// deletes, bulk loads/deletes (quantizer training, tombstone compaction),
// 'rebuild' commands, nested savepoints with ROLLBACK TO / RELEASE, KNN
// queries in the middle of transactions, and COMMIT or ROLLBACK. Every change
// is mirrored into a plain table `oracle` in the same transaction, so after a
// crash `oracle` is exactly the committed state.
//
// After every child the parent reopens the database and verifies:
//   - PRAGMA integrity_check is ok;
//   - shadow tables are consistent before veclite touches them: t_data equals
//     oracle; t_meta.node_count = rows of t_graph; t_meta.deleted = tombstone
//     rows; live graph nodes = rows of t_data, with distinct row ids that all
//     exist in t_data;
//   - count(*) FROM t equals the committed row count and a full scan returns
//     exactly the committed row ids;
//   - KNN results (default ef and filtered) only contain committed rows, with
//     correct distances, in ascending order, without duplicates;
//   - ef = 0 (exact) results equal a brute force over the committed rows
//     (tables with quant=none; for quantized tables the recall is reported).
// The child performs the same KNN checks inside its open transactions.
//
//   crash_stress [--seconds N] [--dir DIR] [--seed N] [--iterations N] [--keep]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "sqlite3.h"

extern "C" int sqlite3_veclite_init(sqlite3*, char**, const void*);

namespace fs = std::filesystem;

namespace {

constexpr int kDim = 16;
constexpr int kChildFailure = 3;

struct Config {
  const char* name;
  const char* options;
  bool exact;  // ef = 0 must match brute force exactly
  int metric;  // 0 l2, 1 cosine, 2 ip
};

const Config kConfigs[] = {
    {"l2/none", "metric=l2, M=8, ef_construction=32", true, 0},
    {"cosine/sq8", "metric=cosine, quant=sq8, train_size=256, M=8, ef_construction=32", false, 1},
    {"ip/pq", "metric=ip, quant=pq, pq_m=4, train_size=256, M=8, ef_construction=32", false, 2},
    {"cosine/none", "metric=cosine, M=6, ef_construction=24, threads=2", true, 1},
};

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// ------------------------------------------------------------------ sqlite helpers

struct Db {
  sqlite3* db = nullptr;
  explicit Db(const std::string& path) {
    if (sqlite3_open(path.c_str(), &db) != SQLITE_OK) throw Failure("cannot open " + path);
    sqlite3_veclite_init(db, nullptr, nullptr);
    sqlite3_busy_timeout(db, 5000);
  }
  ~Db() { sqlite3_close(db); }
  Db(const Db&) = delete;
  Db& operator=(const Db&) = delete;

  void exec(const std::string& sql) {
    char* err = nullptr;
    if (sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err) != SQLITE_OK) {
      std::string m = err ? err : "?";
      sqlite3_free(err);
      throw Failure("SQL error: " + m + " [" + sql + "]");
    }
  }
  int64_t scalar(const std::string& sql, int64_t dflt = -1) {
    sqlite3_stmt* st = prepare(sql);
    int64_t v = dflt;
    const int rc = sqlite3_step(st);
    if (rc == SQLITE_ROW && sqlite3_column_type(st, 0) != SQLITE_NULL) v = sqlite3_column_int64(st, 0);
    const std::string msg = sqlite3_errmsg(db);
    sqlite3_finalize(st);
    if (rc != SQLITE_ROW && rc != SQLITE_DONE) throw Failure("SQL error: " + msg + " [" + sql + "]");
    return v;
  }
  std::string text(const std::string& sql) {
    sqlite3_stmt* st = prepare(sql);
    std::string v;
    if (sqlite3_step(st) == SQLITE_ROW && sqlite3_column_text(st, 0))
      v = reinterpret_cast<const char*>(sqlite3_column_text(st, 0));
    sqlite3_finalize(st);
    return v;
  }
  sqlite3_stmt* prepare(const std::string& sql) {
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &st, nullptr) != SQLITE_OK)
      throw Failure(std::string("prepare: ") + sqlite3_errmsg(db) + " [" + sql + "]");
    return st;
  }
  // Runs a statement with (optional) blob ?1 and integer parameters after it.
  void run(const std::string& sql, const std::vector<float>* blob, std::initializer_list<int64_t> ints) {
    sqlite3_stmt* st = prepare(sql);
    int b = 1;
    if (blob) sqlite3_bind_blob(st, b++, blob->data(), int(blob->size() * sizeof(float)), SQLITE_TRANSIENT);
    for (int64_t v : ints) sqlite3_bind_int64(st, b++, v);
    int rc;
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
    }
    const std::string msg = sqlite3_errmsg(db);
    sqlite3_finalize(st);
    if (rc != SQLITE_DONE) throw Failure("SQL error: " + msg + " [" + sql + "]");
  }
};

struct Row {
  std::vector<float> vec;
  int64_t tag;
};

std::map<int64_t, Row> load_oracle(Db& d) {
  std::map<int64_t, Row> out;
  sqlite3_stmt* st = d.prepare("SELECT id, vec, tag FROM oracle");
  while (sqlite3_step(st) == SQLITE_ROW) {
    Row r;
    const int n = sqlite3_column_bytes(st, 1);
    r.vec.resize(size_t(n) / sizeof(float));
    std::memcpy(r.vec.data(), sqlite3_column_blob(st, 1), size_t(n));
    r.tag = sqlite3_column_int64(st, 2);
    out.emplace(sqlite3_column_int64(st, 0), std::move(r));
  }
  sqlite3_finalize(st);
  return out;
}

double distance(int metric, const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0, l2 = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
    l2 += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
  }
  if (metric == 0) return std::sqrt(l2);
  if (metric == 2) return -dot;
  const double sa = na > 0 ? std::sqrt(na) : 1, sb = nb > 0 ? std::sqrt(nb) : 1;
  return 1.0 - dot / (sa * sb);
}

bool close_enough(double a, double b) { return std::fabs(a - b) <= 2e-3 * (1.0 + std::fabs(a) + std::fabs(b)); }

std::vector<float> random_vec(std::mt19937_64& rng) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<float> v(kDim);
  for (auto& f : v) f = u(rng);
  return v;
}

struct KnnStats {
  uint64_t exact_queries = 0, exact_mismatch = 0;
  double recall_sum = 0;
  uint64_t recall_n = 0;
};

// Checks KNN results against the oracle. Throws Failure on a violation.
void check_knn(Db& d, const Config& cfg, const std::map<int64_t, Row>& oracle, std::mt19937_64& rng,
               KnnStats& stats, int queries, const char* where) {
  for (int qi = 0; qi < queries; ++qi) {
    std::vector<float> q = random_vec(rng);
    if (!oracle.empty() && rng() % 4 == 0) {
      // Query exactly at a stored vector.
      auto it = oracle.begin();
      std::advance(it, std::ptrdiff_t(rng() % oracle.size()));
      q = it->second.vec;
    }
    const int k = 1 + int(rng() % 12);
    std::vector<std::pair<double, int64_t>> truth;
    for (const auto& kv : oracle) truth.emplace_back(distance(cfg.metric, q, kv.second.vec), kv.first);
    std::sort(truth.begin(), truth.end());
    if (truth.size() > size_t(k)) truth.resize(size_t(k));

    for (int mode = 0; mode < 3; ++mode) {
      // mode 0: ef = 0 (exact), 1: default ef, 2: filtered by tag
      std::string sql = "SELECT rowid, distance FROM t WHERE embedding MATCH ?1 AND k = ?2";
      if (mode == 0) sql += " AND ef = 0";
      const int64_t tag = int64_t(rng() % 4);
      if (mode == 2) sql += " AND tag = " + std::to_string(tag);
      sqlite3_stmt* st = d.prepare(sql);
      sqlite3_bind_blob(st, 1, q.data(), int(q.size() * sizeof(float)), SQLITE_TRANSIENT);
      sqlite3_bind_int(st, 2, k);
      std::vector<std::pair<double, int64_t>> got;
      int rc;
      while ((rc = sqlite3_step(st)) == SQLITE_ROW) got.emplace_back(sqlite3_column_double(st, 1), sqlite3_column_int64(st, 0));
      const std::string msg = sqlite3_errmsg(d.db);
      sqlite3_finalize(st);
      if (rc != SQLITE_DONE) throw Failure(std::string(where) + ": KNN query failed: " + msg);

      std::set<int64_t> seen;
      for (size_t i = 0; i < got.size(); ++i) {
        const int64_t r = got[i].second;
        auto it = oracle.find(r);
        if (it == oracle.end())
          throw Failure(std::string(where) + ": KNN returned row " + std::to_string(r) + " which is not committed/live");
        if (!seen.insert(r).second) throw Failure(std::string(where) + ": KNN returned row " + std::to_string(r) + " twice");
        const double real = distance(cfg.metric, q, it->second.vec);
        if (!close_enough(real, got[i].first))
          throw Failure(std::string(where) + ": wrong distance for row " + std::to_string(r) + ": got " +
                        std::to_string(got[i].first) + ", expected " + std::to_string(real));
        if (i > 0 && got[i].first + 1e-6 < got[i - 1].first) throw Failure(std::string(where) + ": results not sorted");
        if (mode == 2 && it->second.tag != tag)
          throw Failure(std::string(where) + ": filtered KNN returned row with tag " + std::to_string(it->second.tag));
      }
      if (got.size() > size_t(k)) throw Failure(std::string(where) + ": more than k results");
      if (mode == 0) {
        ++stats.exact_queries;
        bool match = got.size() == truth.size();
        for (size_t i = 0; match && i < got.size(); ++i) match = close_enough(got[i].first, truth[i].first);
        if (!match) {
          ++stats.exact_mismatch;
          if (cfg.exact) {
            std::string m = std::string(where) + ": ef=0 result differs from brute force (k=" + std::to_string(k) +
                            ", rows=" + std::to_string(oracle.size()) + ")\n   got:";
            for (auto& g : got) m += " " + std::to_string(g.second) + ":" + std::to_string(g.first);
            m += "\n  want:";
            for (auto& t : truth) m += " " + std::to_string(t.second) + ":" + std::to_string(t.first);
            throw Failure(m);
          }
        }
      }
      if (mode == 1 && !truth.empty()) {
        std::set<int64_t> tr;
        for (auto& t : truth) tr.insert(t.second);
        size_t hit = 0;
        for (auto& g : got) hit += tr.count(g.second);
        stats.recall_sum += double(hit) / double(truth.size());
        ++stats.recall_n;
      }
    }
  }
}

// ------------------------------------------------------------------ child

[[noreturn]] void hard_kill() {
  std::fflush(stdout);
  std::fflush(stderr);
#ifdef _WIN32
  TerminateProcess(GetCurrentProcess(), 137);
#else
  raise(SIGKILL);
#endif
  std::_Exit(137);
}

int child_main(const std::string& path, uint64_t seed, int64_t kill_at, int cfg_index) {
  const Config& cfg = kConfigs[cfg_index];
  std::mt19937_64 rng(seed);
  KnnStats stats;
  int64_t opno = 0;
  try {
    Db d(path);
    auto maybe_die = [&] {
      if (++opno == kill_at) hard_kill();
    };
    auto exists = [&](int64_t id) { return d.scalar("SELECT count(*) FROM oracle WHERE id = " + std::to_string(id)) > 0; };
    auto pick_existing = [&]() -> int64_t {
      return d.scalar("SELECT id FROM oracle LIMIT 1 OFFSET abs(random()) % max(1, (SELECT count(*) FROM oracle))", -1);
    };
    auto free_id = [&]() -> int64_t {
      for (int tries = 0; tries < 50; ++tries) {
        const int64_t id = 1 + int64_t(rng() % 6000);
        if (!exists(id)) return id;
      }
      return 100000 + int64_t(rng() % 1000000);
    };
    auto insert = [&](int64_t id, const std::vector<float>& v, int64_t tag) {
      d.run("INSERT INTO t(rowid, embedding, tag) VALUES (?2, ?1, ?3)", &v, {id, tag});
      maybe_die();
      d.run("INSERT INTO oracle(id, vec, tag) VALUES (?2, ?1, ?3)", &v, {id, tag});
    };
    auto remove = [&](int64_t id) {
      d.run("DELETE FROM t WHERE rowid = ?1", nullptr, {id});
      maybe_die();
      d.run("DELETE FROM oracle WHERE id = ?1", nullptr, {id});
    };

    for (int txn = 0; txn < 400; ++txn) {
      d.exec(rng() % 2 ? "BEGIN" : "BEGIN IMMEDIATE");
      const int64_t count = d.scalar("SELECT count(*) FROM oracle");
      int nops = 1 + int(rng() % 40);
      int open_sp = 0;
      for (int op = 0; op < nops; ++op) {
        maybe_die();
        const int r = int(rng() % 1000);
        if (r < 380) {  // insert
          if (count > 3000 && rng() % 2) continue;
          std::vector<float> v = random_vec(rng);
          if (rng() % 50 == 0) {
            const int64_t src = pick_existing();
            if (src >= 0) {
              sqlite3_stmt* st = d.prepare("SELECT vec FROM oracle WHERE id = " + std::to_string(src));
              if (sqlite3_step(st) == SQLITE_ROW) std::memcpy(v.data(), sqlite3_column_blob(st, 0), kDim * sizeof(float));
              sqlite3_finalize(st);
            }
          }
          insert(free_id(), v, int64_t(rng() % 4));
        } else if (r < 530) {  // update vector
          const int64_t id = pick_existing();
          if (id < 0) continue;
          const std::vector<float> v = random_vec(rng);
          d.run("UPDATE t SET embedding = ?1 WHERE rowid = ?2", &v, {id});
          maybe_die();
          d.run("UPDATE oracle SET vec = ?1 WHERE id = ?2", &v, {id});
        } else if (r < 580) {  // metadata-only update
          const int64_t id = pick_existing();
          if (id < 0) continue;
          const int64_t tag = int64_t(rng() % 4);
          d.run("UPDATE t SET tag = ?1 WHERE rowid = ?2", nullptr, {tag, id});
          d.run("UPDATE oracle SET tag = ?1 WHERE id = ?2", nullptr, {tag, id});
        } else if (r < 610) {  // rowid change
          const int64_t id = pick_existing();
          if (id < 0) continue;
          const int64_t nid = free_id();
          d.run("UPDATE t SET rowid = ?1 WHERE rowid = ?2", nullptr, {nid, id});
          maybe_die();
          d.run("UPDATE oracle SET id = ?1 WHERE id = ?2", nullptr, {nid, id});
        } else if (r < 810) {  // delete
          const int64_t id = pick_existing();
          if (id >= 0) remove(id);
        } else if (r < 860) {  // savepoint
          d.exec("SAVEPOINT s" + std::to_string(open_sp++));
        } else if (r < 900) {  // rollback to a random open savepoint (it stays open)
          if (open_sp == 0) continue;
          const int s = int(rng() % uint64_t(open_sp));
          d.exec("ROLLBACK TO s" + std::to_string(s));
          open_sp = s + 1;
        } else if (r < 930) {  // release
          if (open_sp == 0) continue;
          const int s = int(rng() % uint64_t(open_sp));
          d.exec("RELEASE s" + std::to_string(s));
          open_sp = s;
        } else if (r < 962) {  // KNN inside the transaction
          const auto oracle = load_oracle(d);
          check_knn(d, cfg, oracle, rng, stats, 1, "child (in transaction)");
        } else if (r < 975) {
          // Multi-row statement that fails on a later row: SQLite must undo
          // the rows it already wrote (statement rollback), so nothing changes.
          const std::vector<float> v = random_vec(rng);
          bool ok;
          if (rng() % 2) {
            const int64_t a = free_id();
            int64_t b = free_id();
            if (b == a) b = a + 1000000;
            ok = sqlite3_exec(d.db,
                              ("INSERT INTO t(rowid, embedding, tag) VALUES (" + std::to_string(a) + ", '[" +
                               std::string(kDim * 2 - 1, ',') + "]', 1)")
                                  .c_str(),
                              nullptr, nullptr, nullptr) == SQLITE_OK;  // malformed vector: must fail
            if (ok) throw Failure("malformed vector was accepted");
            std::string vals;
            for (int i = 0; i < kDim; ++i) vals += (i ? "," : "") + std::to_string(v[size_t(i)]);
            ok = sqlite3_exec(d.db,
                              ("INSERT INTO t(rowid, embedding, tag) VALUES (" + std::to_string(a) + ", '[" + vals +
                               "]', 1), (" + std::to_string(b) + ", '[1,2,3]', 2)")
                                  .c_str(),
                              nullptr, nullptr, nullptr) == SQLITE_OK;
          } else {
            std::vector<int64_t> ids;
            sqlite3_stmt* st = d.prepare("SELECT id FROM oracle ORDER BY random() LIMIT 4");
            while (sqlite3_step(st) == SQLITE_ROW) ids.push_back(sqlite3_column_int64(st, 0));
            sqlite3_finalize(st);
            if (ids.size() < 2) continue;
            std::string in;
            for (size_t i = 0; i < ids.size(); ++i) in += (i ? "," : "") + std::to_string(ids[i]);
            // Every row but the last gets a valid new vector; the last a 3-d one.
            std::string vals;
            for (int i = 0; i < kDim; ++i) vals += (i ? "," : "") + std::to_string(v[size_t(i)]);
            ok = sqlite3_exec(d.db,
                              ("UPDATE t SET embedding = CASE WHEN rowid = " + std::to_string(ids.back()) +
                               " THEN '[1,2,3]' ELSE '[" + vals + "]' END, tag = 3 WHERE rowid IN (" + in + ")")
                                  .c_str(),
                              nullptr, nullptr, nullptr) == SQLITE_OK;
          }
          if (ok) throw Failure("multi-row statement with an invalid vector succeeded");
        } else if (r < 980) {  // rebuild command
          // VECLITE_STRESS_NO_REBUILD=1 disables it (to isolate rebuild-related failures).
          static const bool no_rebuild = std::getenv("VECLITE_STRESS_NO_REBUILD") != nullptr;
          if (!no_rebuild) d.exec("INSERT INTO t(t) VALUES ('rebuild')");
        } else if (r < 990) {  // bulk insert (quantizer training, parallel build)
          const int n = 100 + int(rng() % 400);
          for (int i = 0; i < n; ++i) insert(free_id(), random_vec(rng), int64_t(rng() % 4));
        } else {  // bulk delete (tombstone compaction)
          std::vector<int64_t> ids;
          sqlite3_stmt* st = d.prepare("SELECT id FROM oracle ORDER BY random() LIMIT " +
                                       std::to_string(200 + rng() % 1500));
          while (sqlite3_step(st) == SQLITE_ROW) ids.push_back(sqlite3_column_int64(st, 0));
          sqlite3_finalize(st);
          for (int64_t id : ids) remove(id);
        }
      }
      maybe_die();
      if (rng() % 4 == 0) {
        d.exec("ROLLBACK");
      } else {
        d.exec("COMMIT");
      }
      if (rng() % 20 == 0) {
        const auto oracle = load_oracle(d);
        check_knn(d, cfg, oracle, rng, stats, 2, "child (after commit)");
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "crash_stress child FAILURE (seed %llu, op %lld): %s\n",
                 static_cast<unsigned long long>(seed), static_cast<long long>(opno), e.what());
    return kChildFailure;
  }
  return 0;
}

// ------------------------------------------------------------------ parent

struct ChildResult {
  int code = 0;
  bool killed = false;     // the child did not exit on its own
  bool by_parent = false;  // the parent killed it
};

ChildResult spawn_and_kill(const std::string& exe, const std::vector<std::string>& args, int kill_after_ms) {
  ChildResult res;
#ifdef _WIN32
  std::string cmd = "\"" + exe + "\"";
  for (const auto& a : args) cmd += " \"" + a + "\"";
  STARTUPINFOA si;
  PROCESS_INFORMATION pi;
  std::memset(&si, 0, sizeof(si));
  si.cb = sizeof(si);
  std::memset(&pi, 0, sizeof(pi));
  std::vector<char> buf(cmd.begin(), cmd.end());
  buf.push_back(0);
  if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
    throw Failure("CreateProcess failed");
  if (WaitForSingleObject(pi.hProcess, DWORD(kill_after_ms)) == WAIT_TIMEOUT) {
    TerminateProcess(pi.hProcess, 138);
    res.killed = res.by_parent = true;
    WaitForSingleObject(pi.hProcess, INFINITE);
  }
  DWORD code = 0;
  GetExitCodeProcess(pi.hProcess, &code);
  res.code = int(code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
#else
  std::vector<char*> av;
  av.push_back(const_cast<char*>(exe.c_str()));
  for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
  av.push_back(nullptr);
  const pid_t pid = fork();
  if (pid < 0) throw Failure("fork failed");
  if (pid == 0) {
    execv(exe.c_str(), av.data());
    std::_Exit(127);
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kill_after_ms);
  int status = 0;
  for (;;) {
    const pid_t w = waitpid(pid, &status, WNOHANG);
    if (w == pid) break;
    if (std::chrono::steady_clock::now() >= deadline) {
      kill(pid, SIGKILL);
      res.killed = res.by_parent = true;
      waitpid(pid, &status, 0);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  if (WIFEXITED(status))
    res.code = WEXITSTATUS(status);
  else if (WIFSIGNALED(status))
    res.code = 128 + WTERMSIG(status);
#endif
  if (res.code == 137) res.killed = true;
  return res;
}

void create_db(const std::string& path, const Config& cfg, bool wal) {
  std::error_code ec;
  for (const char* suf : {"", "-journal", "-wal", "-shm"}) fs::remove(path + suf, ec);
  Db d(path);
  if (wal) d.exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL");
  d.exec(std::string("CREATE VIRTUAL TABLE t USING veclite(embedding float[") + std::to_string(kDim) +
         "], tag integer, " + cfg.options + ")");
  d.exec("CREATE TABLE oracle(id INTEGER PRIMARY KEY, vec BLOB NOT NULL, tag)");
}

// Verifies the database after a crash. Throws Failure on a violation.
void verify(const std::string& path, const Config& cfg, std::mt19937_64& rng, KnnStats& stats) {
  Db d(path);
  const std::string ic = d.text("PRAGMA integrity_check");
  if (ic != "ok") throw Failure("integrity_check: " + ic);

  // Shadow tables, before the virtual table is used on this connection.
  const int64_t n_oracle = d.scalar("SELECT count(*) FROM oracle");
  const int64_t n_data = d.scalar("SELECT count(*) FROM t_data");
  if (n_data != n_oracle)
    throw Failure("t_data has " + std::to_string(n_data) + " rows, committed state has " + std::to_string(n_oracle));
  const int64_t same = d.scalar(
      "SELECT count(*) FROM t_data d JOIN oracle o ON o.id = d.id AND o.vec = d.vec AND o.tag IS d.tag");
  if (same != n_oracle) throw Failure("t_data content differs from the committed state");
  const int64_t g_total = d.scalar("SELECT count(*) FROM t_graph");
  const int64_t g_live = d.scalar("SELECT count(*) FROM t_graph WHERE flags = 0");
  const int64_t g_max = d.scalar("SELECT max(node) FROM t_graph", -1);
  const int64_t m_count = d.scalar("SELECT v FROM t_meta WHERE k = 'node_count'");
  const int64_t m_deleted = d.scalar("SELECT v FROM t_meta WHERE k = 'deleted'", 0);
  const int64_t live_ok =
      d.scalar("SELECT count(DISTINCT rid) FROM t_graph WHERE flags = 0 AND rid IN (SELECT id FROM t_data)");
  std::string why;
  if (m_count != g_total) why += " meta.node_count=" + std::to_string(m_count) + " but t_graph has " + std::to_string(g_total) + " rows;";
  if (g_max != g_total - 1) why += " t_graph node ids are not 0..n-1 (max " + std::to_string(g_max) + ");";
  if (m_deleted != g_total - g_live) why += " meta.deleted=" + std::to_string(m_deleted) + " but " + std::to_string(g_total - g_live) + " tombstones;";
  if (g_live != n_data) why += " " + std::to_string(g_live) + " live graph nodes but " + std::to_string(n_data) + " data rows;";
  if (live_ok != n_data) why += " live graph row ids do not match t_data (" + std::to_string(live_ok) + " matching);";
  if (!why.empty()) throw Failure("persisted graph inconsistent with committed data:" + why);

  // Through the virtual table.
  const int64_t n_vt = d.scalar("SELECT count(*) FROM t");
  if (n_vt != n_oracle) throw Failure("count(*) FROM t = " + std::to_string(n_vt) + ", expected " + std::to_string(n_oracle));
  const auto oracle = load_oracle(d);
  {
    sqlite3_stmt* st = d.prepare("SELECT rowid FROM t");
    std::vector<int64_t> ids;
    while (sqlite3_step(st) == SQLITE_ROW) ids.push_back(sqlite3_column_int64(st, 0));
    sqlite3_finalize(st);
    std::vector<int64_t> want;
    for (const auto& kv : oracle) want.push_back(kv.first);
    std::sort(ids.begin(), ids.end());
    if (ids != want) throw Failure("full scan of t does not return the committed row ids");
  }
  check_knn(d, cfg, oracle, rng, stats, 4, "parent (after crash)");
  // Info must be readable.
  if (d.text("SELECT veclite_info('t')").empty()) throw Failure("veclite_info failed");
}

std::string self_path(const char* argv0) {
#ifdef _WIN32
  char buf[MAX_PATH * 4];
  const DWORD n = GetModuleFileNameA(nullptr, buf, DWORD(sizeof(buf)));
  if (n > 0 && n < sizeof(buf)) return std::string(buf, n);
#elif defined(__linux__)
  std::error_code link_ec;
  const auto link = fs::read_symlink("/proc/self/exe", link_ec);
  if (!link_ec) return link.string();
#endif
  std::error_code ec;
  const auto p = fs::absolute(argv0, ec);
  return ec ? std::string(argv0) : p.string();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 6 && std::strcmp(argv[1], "--child") == 0)
    return child_main(argv[2], std::strtoull(argv[3], nullptr, 10), std::atoll(argv[4]), std::atoi(argv[5]));

  double seconds = 60;
  std::string dir = "crash_stress_db";
  uint64_t seed = uint64_t(std::chrono::system_clock::now().time_since_epoch().count());
  int64_t max_iter = -1;
  bool keep = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
    else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--iterations" && i + 1 < argc) max_iter = std::atoll(argv[++i]);
    else if (a == "--keep") keep = true;
    else {
      std::fprintf(stderr, "usage: %s [--seconds N] [--dir DIR] [--seed N] [--iterations N] [--keep]\n", argv[0]);
      return 2;
    }
  }
  std::error_code ec;
  fs::create_directories(dir, ec);
  const std::string exe = self_path(argv[0]);
  std::printf("crash_stress: seed=%llu seconds=%g dir=%s\n", static_cast<unsigned long long>(seed), seconds, dir.c_str());
  std::fflush(stdout);

  std::mt19937_64 rng(seed);
  const auto t0 = std::chrono::steady_clock::now();
  KnnStats stats[sizeof(kConfigs) / sizeof(kConfigs[0])];
  int64_t iter = 0, kills = 0, self_kills = 0, clean = 0;
  int cfg_index = -1;
  bool wal = false;
  std::string path;
  const int kPerDb = 12;
  for (;; ++iter) {
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if ((max_iter >= 0 && iter >= max_iter) || (max_iter < 0 && el >= seconds)) break;
    if (iter % kPerDb == 0) {
      cfg_index = int((iter / kPerDb) % int64_t(sizeof(kConfigs) / sizeof(kConfigs[0])));
      wal = rng() % 2 == 0;
      path = (fs::path(dir) / ("stress-" + std::to_string(iter / kPerDb) + ".db")).string();
      try {
        create_db(path, kConfigs[cfg_index], wal);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "crash_stress: cannot create database: %s\n", e.what());
        return 1;
      }
    }
    const Config& cfg = kConfigs[cfg_index];
    const uint64_t child_seed = rng();
    const int64_t kill_at = rng() % 3 == 0 ? -1 : int64_t(1 + rng() % 4000);
    const int kill_ms = 30 + int(rng() % 2500);
    ChildResult r;
    try {
      r = spawn_and_kill(exe, {"--child", path, std::to_string(child_seed), std::to_string(kill_at),
                               std::to_string(cfg_index)},
                         kill_ms);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "crash_stress: %s\n", e.what());
      return 1;
    }
    if (r.code == kChildFailure || (!r.killed && r.code != 0)) {
      std::fprintf(stderr,
                   "crash_stress: FAILURE in child (exit code %d), iteration %lld, config %s, %s journal, child seed "
                   "%llu, kill_at %lld. Database: %s\n  repro: %s --child %s %llu %lld %d  (on a copy of the db "
                   "from before the iteration)\n",
                   r.code, static_cast<long long>(iter), cfg.name, wal ? "WAL" : "rollback",
                   static_cast<unsigned long long>(child_seed), static_cast<long long>(kill_at), path.c_str(),
                   exe.c_str(), path.c_str(), static_cast<unsigned long long>(child_seed),
                   static_cast<long long>(kill_at), cfg_index);
      return 1;
    }
    if (r.by_parent)
      ++kills;
    else if (r.killed)
      ++self_kills;
    else
      ++clean;
    try {
      verify(path, cfg, rng, stats[cfg_index]);
    } catch (const std::exception& e) {
      std::fprintf(stderr,
                   "crash_stress: FAILURE after iteration %lld (config %s, %s journal, child seed %llu, kill_at %lld, "
                   "kill_ms %d, child %s, exit %d):\n  %s\n  database kept at %s\n",
                   static_cast<long long>(iter), cfg.name, wal ? "WAL" : "rollback",
                   static_cast<unsigned long long>(child_seed), static_cast<long long>(kill_at), kill_ms,
                   r.killed ? "killed" : "exited", r.code, e.what(), path.c_str());
      return 1;
    }
    if (iter % 10 == 9) {
      Db d(path);
      std::printf("crash_stress: iteration %lld (%.0f s): %s, %lld rows, %lld graph nodes\n",
                  static_cast<long long>(iter + 1), el, cfg.name,
                  static_cast<long long>(d.scalar("SELECT count(*) FROM oracle")),
                  static_cast<long long>(d.scalar("SELECT count(*) FROM t_graph")));
      std::fflush(stdout);
    }
  }
  std::printf("crash_stress: %lld iterations OK (%lld killed by parent, %lld self-killed, %lld exited cleanly)\n",
              static_cast<long long>(iter), static_cast<long long>(kills), static_cast<long long>(self_kills),
              static_cast<long long>(clean));
  for (size_t i = 0; i < sizeof(kConfigs) / sizeof(kConfigs[0]); ++i) {
    if (!stats[i].exact_queries) continue;
    std::printf("  %-12s ef=0 queries %llu, differing from brute force %llu; default-ef recall %.4f\n", kConfigs[i].name,
                static_cast<unsigned long long>(stats[i].exact_queries),
                static_cast<unsigned long long>(stats[i].exact_mismatch),
                stats[i].recall_n ? stats[i].recall_sum / double(stats[i].recall_n) : 0.0);
  }
  if (!keep) fs::remove_all(dir, ec);
  return 0;
}
