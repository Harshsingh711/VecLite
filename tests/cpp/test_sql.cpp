// End-to-end tests of the veclite virtual table through SQL.
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "sqlite3.h"

extern "C" int sqlite3_veclite_init(sqlite3*, char**, const void*);

namespace {

using Rows = std::vector<std::vector<std::string>>;

struct Db {
  sqlite3* db = nullptr;
  explicit Db(const std::string& path = ":memory:") {
    if (sqlite3_open(path.c_str(), &db) != SQLITE_OK) throw std::runtime_error("open failed");
    sqlite3_veclite_init(db, nullptr, nullptr);
  }
  ~Db() { sqlite3_close(db); }
  Db(const Db&) = delete;

  void exec(const std::string& sql) {
    char* err = nullptr;
    if (sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err) != SQLITE_OK) {
      std::string m = err ? err : "?";
      sqlite3_free(err);
      throw std::runtime_error(m + "  [" + sql + "]");
    }
  }
  // Returns the error message, or "" if the statement succeeded.
  std::string try_exec(const std::string& sql) {
    char* err = nullptr;
    const int rc = sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &err);
    std::string m = rc == SQLITE_OK ? "" : (err ? err : "error");
    sqlite3_free(err);
    return m;
  }
  Rows query(const std::string& sql, const std::vector<float>* blob = nullptr) {
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &st, nullptr) != SQLITE_OK)
      throw std::runtime_error(std::string(sqlite3_errmsg(db)) + "  [" + sql + "]");
    if (blob) sqlite3_bind_blob(st, 1, blob->data(), int(blob->size() * 4), SQLITE_TRANSIENT);
    Rows rows;
    int rc;
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
      std::vector<std::string> r;
      for (int i = 0; i < sqlite3_column_count(st); ++i) {
        const unsigned char* t = sqlite3_column_text(st, i);
        r.push_back(t ? reinterpret_cast<const char*>(t) : "NULL");
      }
      rows.push_back(r);
    }
    const std::string msg = sqlite3_errmsg(db);
    sqlite3_finalize(st);
    if (rc != SQLITE_DONE) throw std::runtime_error(msg + "  [" + sql + "]");
    return rows;
  }
  std::string scalar(const std::string& sql) {
    auto r = query(sql);
    return r.empty() || r[0].empty() ? "" : r[0][0];
  }
  void insert_vec(const std::string& table, long long id, const std::vector<float>& v,
                  const std::string& extra_cols = "", const std::string& extra_vals = "") {
    const std::string sql = "INSERT INTO " + table + "(rowid, embedding" + extra_cols + ") VALUES (" +
                            std::to_string(id) + ", ?" + extra_vals + ")";
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &st, nullptr) != SQLITE_OK)
      throw std::runtime_error(sqlite3_errmsg(db));
    sqlite3_bind_blob(st, 1, v.data(), int(v.size() * 4), SQLITE_TRANSIENT);
    const int rc = sqlite3_step(st);
    const std::string msg = sqlite3_errmsg(db);
    sqlite3_finalize(st);
    if (rc != SQLITE_DONE) throw std::runtime_error(msg);
  }
};

std::vector<float> rand_vec(std::mt19937_64& rng, size_t d) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> v(d);
  for (auto& x : v) x = nd(rng);
  return v;
}

std::vector<std::string> ids(const Rows& rows) {
  std::vector<std::string> out;
  for (const auto& r : rows) out.push_back(r[0]);
  return out;
}

void fill_random(Db& db, const std::string& table, size_t n, size_t d, uint64_t seed,
                 std::vector<std::vector<float>>* keep = nullptr) {
  std::mt19937_64 rng(seed);
  db.exec("BEGIN");
  for (size_t i = 1; i <= n; ++i) {
    auto v = rand_vec(rng, d);
    db.insert_vec(table, (long long)i, v);
    if (keep) keep->push_back(v);
  }
  db.exec("COMMIT");
}

double recall_vs_exact(Db& db, const std::string& table, size_t d, size_t nq, int ef, uint64_t seed) {
  std::mt19937_64 rng(seed);
  double total = 0;
  for (size_t i = 0; i < nq; ++i) {
    auto q = rand_vec(rng, d);
    auto exact = ids(db.query("SELECT rowid FROM " + table + " WHERE embedding MATCH ? AND k = 10 AND ef = 0", &q));
    auto approx = ids(db.query("SELECT rowid FROM " + table + " WHERE embedding MATCH ? AND k = 10 AND ef = " +
                                   std::to_string(ef),
                               &q));
    std::set<std::string> e(exact.begin(), exact.end());
    size_t hit = 0;
    for (auto& a : approx) hit += e.count(a);
    total += exact.empty() ? 1.0 : double(hit) / double(exact.size());
  }
  return total / double(nq);
}

}  // namespace

TEST(basic_knn_json_and_blob) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[3])");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (1, '[0,0,0]'), (2, '[1,0,0]'), (3, '[0,3,4]')");
  db.insert_vec("v", 4, {10, 10, 10});
  auto rows = db.query("SELECT rowid, distance FROM v WHERE embedding MATCH '[0,0,0]' AND k = 3");
  CHECK(rows.size() == 3);
  CHECK(rows[0][0] == "1");
  CHECK(rows[1][0] == "2");
  CHECK(rows[2][0] == "3");
  CHECK_NEAR(std::stod(rows[2][1]), 5.0, 1e-5);  // true euclidean distance
  // LIMIT works as k, ORDER BY distance is satisfied.
  rows = db.query("SELECT rowid FROM v WHERE embedding MATCH '[1,0,0]' ORDER BY distance LIMIT 2");
  CHECK(rows.size() == 2 && rows[0][0] == "2");
  // OFFSET
  rows = db.query("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0]' LIMIT 2 OFFSET 1");
  CHECK(rows.size() == 2 && rows[0][0] == "2" && rows[1][0] == "3");
  // Reading the vector back gives float32 bytes.
  CHECK(db.scalar("SELECT veclite_to_json(embedding) FROM v WHERE rowid = 3") == "[0,3,4]");
  CHECK(db.scalar("SELECT count(*) FROM v") == "4");
}

TEST(errors_are_reported) {
  Db db;
  CHECK(db.try_exec("CREATE VIRTUAL TABLE a USING veclite(x text)").find("vector column is required") !=
        std::string::npos);
  CHECK(db.try_exec("CREATE VIRTUAL TABLE a USING veclite(e float[0])") != "");
  CHECK(db.try_exec("CREATE VIRTUAL TABLE a USING veclite(e float[4], metric=hamming)").find("unknown metric") !=
        std::string::npos);
  CHECK(db.try_exec("CREATE VIRTUAL TABLE a USING veclite(e float[6], quant=pq, pq_m=4)").find("pq_m") !=
        std::string::npos);
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2])");
  CHECK(db.try_exec("INSERT INTO v(embedding) VALUES ('[1,2,3]')").find("dimensions") != std::string::npos);
  CHECK(db.try_exec("INSERT INTO v(embedding) VALUES ('[1,nope]')") != "");
  CHECK(db.try_exec("INSERT INTO v(embedding) VALUES (NULL)") != "");
  db.exec("INSERT INTO v(embedding) VALUES ('[1,2]')");
  CHECK(db.try_exec("SELECT * FROM v WHERE embedding MATCH '[1,2]'").find("k = N") != std::string::npos);
  CHECK(db.try_exec("SELECT * FROM v WHERE embedding MATCH '[1,2,3]' AND k = 1").find("dimensions") !=
        std::string::npos);
  CHECK(db.try_exec("INSERT INTO v(v) VALUES ('explode')").find("unknown command") != std::string::npos);
}

TEST(metadata_filters) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2], category text, year integer)");
  std::mt19937_64 rng(3);
  db.exec("BEGIN");
  for (int i = 1; i <= 3000; ++i) {
    auto v = rand_vec(rng, 2);
    const std::string cat = i % 3 == 0 ? "'news'" : (i % 3 == 1 ? "'blog'" : "'paper'");
    db.insert_vec("v", i, v, ", category, year", ", " + cat + ", " + std::to_string(2000 + i % 25));
  }
  db.exec("COMMIT");
  auto rows = db.query(
      "SELECT rowid, category, year FROM v WHERE embedding MATCH '[0,0]' AND k = 20 AND category = 'news'");
  CHECK(rows.size() == 20);
  for (auto& r : rows) CHECK(r[1] == "news");
  rows = db.query(
      "SELECT rowid, year FROM v WHERE embedding MATCH '[0,0]' AND k = 15 AND year >= 2020 AND year < 2022");
  CHECK(rows.size() == 15);
  for (auto& r : rows) CHECK(r[1] == "2020" || r[1] == "2021");
  // Filtered approximate results must match exact filtered results.
  auto a = ids(db.query("SELECT rowid FROM v WHERE embedding MATCH '[0.5,0.5]' AND k = 10 AND category = 'blog'"));
  auto e = ids(db.query(
      "SELECT rowid FROM v WHERE embedding MATCH '[0.5,0.5]' AND k = 10 AND category = 'blog' AND ef = 0"));
  std::set<std::string> es(e.begin(), e.end());
  size_t hit = 0;
  for (auto& x : a) hit += es.count(x);
  CHECK(hit >= 9);
  // Filter matching nothing.
  CHECK(db.query("SELECT rowid FROM v WHERE embedding MATCH '[0,0]' AND k = 5 AND category = 'none'").empty());
  // Very selective filter (single row) uses brute force and still finds it.
  rows = db.query("SELECT rowid FROM v WHERE embedding MATCH '[9,9]' AND k = 5 AND year = 2000 AND category = 'blog'");
  for (auto& r : rows) CHECK(std::stoi(r[0]) % 25 == 0);
}

TEST(update_and_delete) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2], note text)");
  db.exec("INSERT INTO v(rowid, embedding, note) VALUES (1, '[0,0]', 'a'), (2, '[5,5]', 'b'), (3, '[9,9]', 'c')");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[9,9]' AND k = 1") == "3");
  db.exec("DELETE FROM v WHERE rowid = 3");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[9,9]' AND k = 1") == "2");
  db.exec("UPDATE v SET embedding = '[9,9]' WHERE rowid = 1");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[9,9]' AND k = 1") == "1");
  db.exec("UPDATE v SET note = 'changed' WHERE rowid = 2");
  CHECK(db.scalar("SELECT note FROM v WHERE rowid = 2") == "changed");
  CHECK(db.scalar("SELECT veclite_to_json(embedding) FROM v WHERE rowid = 2") == "[5,5]");
  db.exec("UPDATE v SET rowid = 20 WHERE rowid = 2");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[5,5]' AND k = 1") == "20");
  CHECK(db.scalar("SELECT count(*) FROM v") == "2");
  // Full scan returns every column.
  auto rows = db.query("SELECT rowid, note FROM v ORDER BY rowid");
  CHECK(rows.size() == 2 && rows[0][1] == "a" && rows[1][1] == "changed");
}

TEST(recall_matches_exact_search) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[24], M=16, ef_construction=100)");
  fill_random(db, "v", 6000, 24, 11);
  const double r = recall_vs_exact(db, "v", 24, 50, 128, 5);
  std::printf("  recall@10 vs exact (ef=128) = %.3f\n", r);
  CHECK(r > 0.9);
}

TEST(cosine_metric) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2], metric=cosine)");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (1, '[1,0]'), (2, '[0,10]'), (3, '[-1,-1]')");
  auto rows = db.query("SELECT rowid, distance FROM v WHERE embedding MATCH '[0,2]' AND k = 3");
  CHECK(rows[0][0] == "2");
  CHECK_NEAR(std::stod(rows[0][1]), 0.0, 1e-6);
  CHECK_NEAR(std::stod(rows[1][1]), 1.0, 1e-6);
  // Stored vectors are returned unnormalized.
  CHECK(db.scalar("SELECT veclite_to_json(embedding) FROM v WHERE rowid = 2") == "[0,10]");
}

TEST(persistence_across_connections) {
  const std::string path = "test_persist.db";
  std::remove(path.c_str());
  std::vector<std::string> before;
  {
    Db db(path);
    db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[8], tag text)");
    fill_random(db, "v", 3000, 8, 21);
    db.exec("DELETE FROM v WHERE rowid % 10 = 0");
    before = ids(db.query("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0,0,0,0,0,0]' AND k = 10"));
    CHECK(db.scalar("SELECT count(*) FROM v_graph") == db.scalar("SELECT v FROM v_meta WHERE k = 'node_count'"));
  }
  {
    Db db(path);
    auto after = ids(db.query("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0,0,0,0,0,0]' AND k = 10"));
    CHECK(before == after);
    for (auto& r : after) CHECK(std::stoi(r) % 10 != 0);
  }
  // Two live connections: B must see A's committed writes.
  {
    Db a(path), b(path);
    b.query("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0,0,0,0,0,0]' AND k = 1");  // B loads index
    a.exec("INSERT INTO v(rowid, embedding) VALUES (99999, '[0,0,0,0,0,0,0,0]')");
    CHECK(b.scalar("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0,0,0,0,0,0]' AND k = 1") == "99999");
    a.exec("DELETE FROM v WHERE rowid = 99999");
    CHECK(b.scalar("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0,0,0,0,0,0]' AND k = 1") != "99999");
  }
  std::remove(path.c_str());
}

TEST(transactions_and_savepoints) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2])");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (1, '[0,0]')");
  // Rollback of a whole transaction.
  db.exec("BEGIN");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (2, '[1,1]')");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[1,1]' AND k = 1") == "2");  // visible inside
  db.exec("ROLLBACK");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[1,1]' AND k = 1") == "1");
  CHECK(db.scalar("SELECT count(*) FROM v") == "1");

  // Savepoint rolled back after the index absorbed its changes.
  db.exec("BEGIN");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (3, '[3,3]')");
  db.exec("SAVEPOINT s1");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (4, '[4,4]')");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[4,4]' AND k = 1") == "4");
  db.exec("ROLLBACK TO s1");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[4,4]' AND k = 1") == "3");
  db.exec("COMMIT");
  CHECK(db.scalar("SELECT group_concat(rowid) FROM (SELECT rowid FROM v ORDER BY rowid)") == "1,3");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[4,4]' AND k = 1") == "3");

  // A failing statement inside a transaction leaves earlier work intact.
  db.exec("BEGIN");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (5, '[5,5]')");
  CHECK(db.try_exec("INSERT INTO v(rowid, embedding) VALUES (6, '[6,6]'), (7, 'bad')") != "");
  db.exec("COMMIT");
  CHECK(db.scalar("SELECT group_concat(rowid) FROM (SELECT rowid FROM v ORDER BY rowid)") == "1,3,5");
  CHECK(db.scalar("SELECT rowid FROM v WHERE embedding MATCH '[6,6]' AND k = 1") == "5");
}

TEST(sq8_quantization) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[32], quant=sq8, train_size=1000)");
  fill_random(db, "v", 4000, 32, 31);
  CHECK(db.scalar("SELECT v FROM v_meta WHERE k = 'quantized'") == "1");
  const double r = recall_vs_exact(db, "v", 32, 30, 64, 7);
  std::printf("  sq8 recall@10 = %.3f\n", r);
  CHECK(r > 0.9);
  // Distances are exact (re-ranked with float32).
  auto e = db.query("SELECT distance FROM v WHERE embedding MATCH (SELECT embedding FROM v WHERE rowid = 5) AND k = 1");
  CHECK_NEAR(std::stod(e[0][0]), 0.0, 1e-5);
}

TEST(pq_quantization_and_reload) {
  const std::string path = "test_pq.db";
  std::remove(path.c_str());
  {
    Db db(path);
    db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[32], quant=pq, pq_m=8, train_size=2000, rerank=8)");
    fill_random(db, "v", 5000, 32, 41);
    CHECK(db.scalar("SELECT v FROM v_meta WHERE k = 'quantized'") == "1");
    const double r = recall_vs_exact(db, "v", 32, 30, 128, 8);
    std::printf("  pq recall@10 = %.3f\n", r);
    CHECK(r > 0.8);
  }
  {
    Db db(path);  // codes + codebook load from disk
    const double r = recall_vs_exact(db, "v", 32, 30, 128, 8);
    std::printf("  pq recall@10 after reload = %.3f\n", r);
    CHECK(r > 0.8);
  }
  std::remove(path.c_str());
}

// Regression: a bulk insert used to build the graph twice (once by a
// "repair" rebuild, then again from the pending list), leaving tombstones.
TEST(bulk_insert_builds_graph_once) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2], note text)");
  db.exec(
      "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM c WHERE i < 3000) "
      "INSERT INTO v(rowid, embedding, note) SELECT i, '[' || i || ',' || (i%7) || ']', "
      "CASE WHEN i % 2 THEN 'odd' ELSE 'even' END FROM c");
  CHECK(db.scalar("SELECT json_extract(veclite_info('v'), '$.node_count')") == "3000");
  CHECK(db.scalar("SELECT json_extract(veclite_info('v'), '$.deleted')") == "0");
  db.exec("DELETE FROM v WHERE note = 'odd'");  // scan-based delete while iterating
  CHECK(db.scalar("SELECT count(*) FROM v") == "1500");
  CHECK(db.scalar("SELECT json_extract(veclite_info('v'), '$.deleted')") == "1500");
  db.exec("UPDATE v SET embedding = '[0,0]' WHERE note = 'even' AND rowid <= 100");
  CHECK(db.scalar("SELECT count(*) FROM (SELECT rowid FROM v WHERE embedding MATCH '[0,0]' AND k = 60 "
                  "AND distance < 0.001)") == "50");
}

// Regressions for bugs found by the Python suite.
TEST(last_insert_rowid_survives_commit) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE t USING veclite(embedding float[2])");
  db.exec("INSERT INTO t(embedding) VALUES ('[1,1]')");
  CHECK(db.scalar("SELECT last_insert_rowid()") == "1");
  db.exec("INSERT INTO t(rowid, embedding) VALUES (10, '[1,1]')");
  CHECK(db.scalar("SELECT last_insert_rowid()") == "10");
}

TEST(insert_or_replace_and_ignore) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE t USING veclite(embedding float[2], tag text)");
  db.exec("INSERT INTO t(rowid, embedding, tag) VALUES (1, '[1,0]', 'a'), (2, '[5,5]', 'b')");
  db.exec("INSERT OR REPLACE INTO t(rowid, embedding, tag) VALUES (1, '[0,1]', 'r')");
  CHECK(db.scalar("SELECT tag FROM t WHERE rowid = 1") == "r");
  CHECK(db.scalar("SELECT rowid FROM t WHERE embedding MATCH '[0,1]' AND k = 1 AND ef = 0") == "1");
  CHECK(db.scalar("SELECT distance FROM t WHERE embedding MATCH '[0,1]' AND k = 1") == "0.0");
  db.exec("INSERT OR IGNORE INTO t(rowid, embedding, tag) VALUES (1, '[9,9]', 'ignored')");
  CHECK(db.scalar("SELECT tag FROM t WHERE rowid = 1") == "r");
  CHECK(db.try_exec("INSERT INTO t(rowid, embedding) VALUES (1, '[9,9]')") != "");
  db.exec("UPDATE OR REPLACE t SET rowid = 2 WHERE rowid = 1");
  CHECK(db.scalar("SELECT count(*) FROM t") == "1");
  CHECK(db.scalar("SELECT rowid FROM t WHERE embedding MATCH '[5,5]' AND k = 1") == "2");
  CHECK(db.scalar("SELECT json_extract(veclite_info('t'), '$.node_count') - "
                  "json_extract(veclite_info('t'), '$.deleted')") == "1");
}

TEST(in_filter_applies_k_to_union) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE t USING veclite(embedding float[2], cat text)");
  db.exec(
      "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM c WHERE i < 300) "
      "INSERT INTO t(rowid, embedding, cat) SELECT i, '[' || i || ',0]', char(97 + i % 3) FROM c");
  auto rows = db.query("SELECT rowid, cat FROM t WHERE embedding MATCH '[0,0]' AND k = 5 AND cat IN ('a','b')");
  CHECK(rows.size() == 5);
  for (auto& r : rows) CHECK(r[1] == "a" || r[1] == "b");
  // cat = char(97 + i % 3): rows 1, 3, 4, 6, 7 are 'b'/'a' and nearest to [0,0].
  CHECK(rows.size() == 5 && rows[0][0] == "1" && rows[1][0] == "3" && rows[4][0] == "7");
  rows = db.query("SELECT rowid FROM t WHERE embedding MATCH '[0,0]' AND cat IN ('a','b') ORDER BY distance LIMIT 4");
  CHECK(rows.size() == 4);
  CHECK(db.query("SELECT rowid FROM t WHERE embedding MATCH '[0,0]' AND k = 5 AND cat IN ('zz')").empty());
}

TEST(filter_cache_never_serves_stale_results) {
  const std::string path = "test_filter_cache.db";
  std::remove(path.c_str());
  {
    Db a(path), b(path);
    a.exec("CREATE VIRTUAL TABLE t USING veclite(embedding float[2], cat text)");
    a.exec(
        "WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM c WHERE i < 3000) "
        "INSERT INTO t(rowid, embedding, cat) SELECT i, '[' || i || ',0]', 'x' FROM c");
    const std::string q = "SELECT group_concat(rowid) FROM (SELECT rowid FROM t WHERE embedding MATCH '[0,0]' AND k = 3 AND cat = 'y')";
    CHECK(a.scalar(q) == "NULL");  // group_concat of no rows
    CHECK(a.scalar(q) == "NULL");  // cached empty allow-list
    // Metadata-only update on the same connection (no graph change).
    a.exec("UPDATE t SET cat = 'y' WHERE rowid IN (5, 6)");
    CHECK(a.scalar(q) == "5,6");
    // Another connection changes metadata: data_version invalidates the cache.
    CHECK(b.scalar(q) == "5,6");
    a.exec("UPDATE t SET cat = 'y' WHERE rowid = 2");
    CHECK(b.scalar(q) == "2,5,6");
    // Rolled-back changes disappear from the cache too.
    a.exec("BEGIN");
    a.exec("UPDATE t SET cat = 'y' WHERE rowid = 1");
    CHECK(a.scalar(q) == "1,2,5");
    a.exec("ROLLBACK");
    CHECK(a.scalar(q) == "2,5,6");
    // New rows that match.
    a.exec("INSERT INTO t(rowid, embedding, cat) VALUES (9000, '[0,0]', 'y')");
    CHECK(a.scalar(q) == "9000,2,5");
  }
  std::remove(path.c_str());
}

TEST(info_accepts_schema_qualified_name) {
  Db db;
  db.exec("ATTACH ':memory:' AS aux");
  db.exec("CREATE VIRTUAL TABLE aux.docs USING veclite(embedding float[2])");
  db.exec("INSERT INTO aux.docs(embedding) VALUES ('[1,2]')");
  CHECK(db.scalar("SELECT json_extract(veclite_info('aux.docs'), '$.rows')") == "1");
  CHECK(db.scalar("SELECT rowid FROM aux.docs WHERE embedding MATCH '[1,2]' AND k = 1") == "1");
}

TEST(rebuild_command) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[4])");
  fill_random(db, "v", 2000, 4, 51);
  db.exec("DELETE FROM v WHERE rowid > 500");
  db.exec("INSERT INTO v(v) VALUES ('rebuild')");
  CHECK(db.scalar("SELECT v FROM v_meta WHERE k = 'deleted'") == "0");
  CHECK(db.scalar("SELECT v FROM v_meta WHERE k = 'node_count'") == "500");
  CHECK(db.scalar("SELECT count(*) FROM v_graph") == "500");
  CHECK(db.query("SELECT rowid FROM v WHERE embedding MATCH '[0,0,0,0]' AND k = 10").size() == 10);
}

TEST(functions) {
  Db db;
  CHECK(db.scalar("SELECT veclite_version()") == "0.1.0");
  const std::string simd = db.scalar("SELECT veclite_simd()");
  CHECK(simd == "avx2" || simd == "neon" || simd == "scalar");
  CHECK_NEAR(std::stod(db.scalar("SELECT veclite_distance('[0,0]', '[3,4]')")), 5.0, 1e-6);
  CHECK_NEAR(std::stod(db.scalar("SELECT veclite_distance('[1,0]', '[0,1]', 'cosine')")), 1.0, 1e-6);
  CHECK_NEAR(std::stod(db.scalar("SELECT veclite_distance('[1,2]', '[3,4]', 'ip')")), -11.0, 1e-6);
  CHECK(db.scalar("SELECT veclite_to_json(veclite_normalize('[3,4]'))") == "[0.600000024,0.800000012]");
  CHECK(db.scalar("SELECT length(veclite_from_json('[1,2,3]'))") == "12");
  CHECK(db.try_exec("SELECT veclite_distance('[1]', '[1,2]')") != "");
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2])");
  db.exec("INSERT INTO v(embedding) VALUES ('[1,1]')");
  const std::string info = db.scalar("SELECT veclite_info('v')");
  CHECK(info.find("\"rows\":1") != std::string::npos);
  CHECK(info.find("\"dim\":2") != std::string::npos);
}

TEST(rename_and_drop) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2], label text)");
  db.exec("INSERT INTO v(embedding, label) VALUES ('[1,1]', 'x')");
  db.exec("ALTER TABLE v RENAME TO w");
  CHECK(db.scalar("SELECT label FROM w WHERE embedding MATCH '[1,1]' AND k = 1") == "x");
  CHECK(db.scalar("SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name LIKE 'v\\_%' ESCAPE '\\'") ==
        "0");
  // A new table may reuse the old name even though index names linger.
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2], label text)");
  db.exec("INSERT INTO v(embedding, label) VALUES ('[2,2]', 'y')");
  CHECK(db.scalar("SELECT label FROM v WHERE embedding MATCH '[2,2]' AND k = 1") == "y");
  db.exec("DROP TABLE w");
  db.exec("DROP TABLE v");
  CHECK(db.scalar("SELECT count(*) FROM sqlite_master") == "0");
}

TEST(join_with_query_table) {
  Db db;
  db.exec("CREATE VIRTUAL TABLE v USING veclite(embedding float[2])");
  db.exec("INSERT INTO v(rowid, embedding) VALUES (1, '[0,0]'), (2, '[10,10]')");
  db.exec("CREATE TABLE q(id INTEGER PRIMARY KEY, vec TEXT)");
  db.exec("INSERT INTO q VALUES (1, '[1,1]'), (2, '[9,9]')");
  auto rows = db.query(
      "SELECT q.id, v.rowid FROM q JOIN v ON v.embedding MATCH q.vec AND v.k = 1 ORDER BY q.id");
  CHECK(rows.size() == 2);
  CHECK(rows[0][1] == "1" && rows[1][1] == "2");
}

RUN_ALL()
