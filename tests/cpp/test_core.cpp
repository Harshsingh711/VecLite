// Unit tests for the database-agnostic core: kernels, quantizers, HNSW.
#include <algorithm>
#include <random>
#include <set>

#include "check.hpp"
#include "veclite/hnsw.hpp"
#include "veclite/quant.hpp"
#include "veclite/simd.hpp"

using namespace veclite;

namespace {

std::vector<float> random_vectors(size_t n, size_t d, uint64_t seed, bool clustered = false) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> v(n * d);
  if (!clustered) {
    for (auto& x : v) x = nd(rng);
    return v;
  }
  const size_t nc = 32;
  std::vector<float> centers(nc * d);
  for (auto& x : centers) x = nd(rng) * 4.f;
  for (size_t i = 0; i < n; ++i) {
    const size_t c = rng() % nc;
    for (size_t j = 0; j < d; ++j) v[i * d + j] = centers[c * d + j] + nd(rng);
  }
  return v;
}

// Queries drawn from the data distribution: random base points plus noise.
std::vector<float> sample_queries(const std::vector<float>& base, size_t n, size_t d, size_t nq,
                                  uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::vector<float> q(nq * d);
  for (size_t i = 0; i < nq; ++i) {
    const size_t src = rng() % n;
    for (size_t j = 0; j < d; ++j) q[i * d + j] = base[src * d + j] + nd(rng);
  }
  return q;
}

float exact_dist(Metric m, const float* a, const float* b, size_t d) {
  const auto& k = simd::scalar();
  if (m == Metric::L2) return k.l2sq(a, b, d);
  const float dot = k.dot(a, b, d);
  return m == Metric::IP ? -dot : 1.f - dot;
}

std::vector<size_t> exact_knn(Metric m, const std::vector<float>& base, size_t n, size_t d,
                              const float* q, size_t k, const std::vector<bool>* allow = nullptr) {
  std::vector<std::pair<float, size_t>> all;
  for (size_t i = 0; i < n; ++i) {
    if (allow && !(*allow)[i]) continue;
    all.emplace_back(exact_dist(m, q, base.data() + i * d, d), i);
  }
  const size_t kk = std::min(k, all.size());
  std::partial_sort(all.begin(), all.begin() + kk, all.end());
  std::vector<size_t> out;
  for (size_t i = 0; i < kk; ++i) out.push_back(all[i].second);
  return out;
}

double recall(const std::vector<size_t>& truth, const std::vector<RowId>& got) {
  if (truth.empty()) return 1.0;
  std::set<RowId> g(got.begin(), got.end());
  size_t hit = 0;
  for (size_t t : truth) hit += g.count(RowId(t));
  return double(hit) / double(truth.size());
}

std::vector<RowId> iota_rids(size_t n) {
  std::vector<RowId> r(n);
  for (size_t i = 0; i < n; ++i) r[i] = RowId(i);
  return r;
}

// Average recall@k of the index over nq random queries.
double index_recall(const Hnsw& h, Metric m, const std::vector<float>& base, size_t n, size_t d,
                    size_t k, size_t ef, size_t nq, uint64_t seed, bool rerank = false) {
  auto queries = sample_queries(base, n, d, nq, seed);
  if (m == Metric::Cosine)
    for (size_t i = 0; i < nq; ++i) normalize(queries.data() + i * d, d);
  double total = 0;
  for (size_t i = 0; i < nq; ++i) {
    const float* q = queries.data() + i * d;
    auto truth = exact_knn(m, base, n, d, q, k);
    auto hits = h.search(q, rerank ? k * 4 : k, ef, nullptr);
    std::vector<std::pair<float, RowId>> scored;
    for (auto& hit : hits) {
      const RowId r = h.rid(hit.node);
      scored.emplace_back(rerank ? exact_dist(m, q, base.data() + size_t(r) * d, d) : hit.dist, r);
    }
    std::sort(scored.begin(), scored.end());
    std::vector<RowId> got;
    for (size_t j = 0; j < std::min(k, scored.size()); ++j) got.push_back(scored[j].second);
    total += recall(truth, got);
  }
  return total / double(nq);
}

}  // namespace

// ------------------------------------------------------------------ kernels

TEST(kernels_match_scalar) {
  const auto& s = simd::scalar();
  const auto& a = simd::active();
  std::printf("  active kernels: %s\n", a.name);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-2.f, 2.f);
  for (size_t d : {1, 3, 7, 8, 15, 16, 17, 31, 64, 100, 128, 300, 768}) {
    std::vector<float> x(d), y(d), sc(d);
    std::vector<uint8_t> c(d);
    for (size_t i = 0; i < d; ++i) {
      x[i] = u(rng);
      y[i] = u(rng);
      sc[i] = std::fabs(u(rng)) / 100.f;
      c[i] = uint8_t(rng() % 256);
    }
    const double tol = 1e-4 * double(d) + 1e-4;
    CHECK_NEAR(a.l2sq(x.data(), y.data(), d), s.l2sq(x.data(), y.data(), d), tol);
    CHECK_NEAR(a.dot(x.data(), y.data(), d), s.dot(x.data(), y.data(), d), tol);
    CHECK_NEAR(a.sq8_l2sq(x.data(), sc.data(), c.data(), d), s.sq8_l2sq(x.data(), sc.data(), c.data(), d),
               tol * 10);
    CHECK_NEAR(a.sq8_dot(x.data(), c.data(), d), s.sq8_dot(x.data(), c.data(), d), tol * 100);
  }
}

TEST(normalize_unit_length) {
  std::vector<float> v = {3, 4};
  normalize(v.data(), 2);
  CHECK_NEAR(v[0], 0.6, 1e-6);
  CHECK_NEAR(v[1], 0.8, 1e-6);
  std::vector<float> z = {0, 0, 0};
  normalize(z.data(), 3);  // must not produce NaN
  CHECK(z[0] == 0.f);
}

TEST(user_distance_conversion) {
  CHECK_NEAR(user_distance(Metric::L2, 25.f), 5.0, 1e-6);
  CHECK_NEAR(user_distance(Metric::Cosine, 0.25f), 0.25, 1e-6);
  CHECK_NEAR(user_distance(Metric::L2, -1e-7f), 0.0, 1e-6);
}

// ------------------------------------------------------------------ quantizers

TEST(sq8_roundtrip) {
  const size_t n = 2000, d = 48;
  auto v = random_vectors(n, d, 7);
  SQ8 q;
  q.train(v.data(), n, d);
  std::vector<uint8_t> code(d);
  std::vector<float> back(d);
  double max_err = 0;
  for (size_t i = 0; i < n; ++i) {
    q.encode(v.data() + i * d, code.data());
    q.decode(code.data(), back.data());
    for (size_t j = 0; j < d; ++j) max_err = std::max(max_err, double(std::fabs(back[j] - v[i * d + j])));
  }
  // Error is at most half a quantization step (range / 255 / 2).
  CHECK(max_err < 0.05);
  SQ8 r;
  const std::string blob = q.serialize();
  r.deserialize(blob.data(), blob.size());
  std::vector<uint8_t> c2(d);
  q.encode(v.data(), code.data());
  r.encode(v.data(), c2.data());
  CHECK(code == c2);
}

TEST(pq_train_encode) {
  const size_t n = 4000, d = 32, m = 8;
  auto v = random_vectors(n, d, 11, true);
  PQ pq;
  pq.train(v.data(), n, d, m, 10, 3, 4);
  CHECK(pq.trained());
  CHECK(pq.code_size() == m);
  std::vector<uint8_t> code(m);
  std::vector<float> back(d), table(m * PQ::kSub);
  double err = 0, norm = 0;
  for (size_t i = 0; i < 200; ++i) {
    const float* x = v.data() + i * d;
    pq.encode(x, code.data());
    pq.decode(code.data(), back.data());
    err += simd::scalar().l2sq(x, back.data(), d);
    norm += simd::scalar().dot(x, x, d);
    // ADC against the query equals the distance to the decoded vector.
    pq.compute_table(v.data() + 7 * d, false, table.data());
    CHECK_NEAR(PQ::adc(table.data(), code.data(), m), simd::scalar().l2sq(v.data() + 7 * d, back.data(), d),
               1e-2);
  }
  CHECK(err / norm < 0.15);  // reconstruction keeps >85% of the energy
  PQ r;
  const std::string blob = pq.serialize();
  r.deserialize(blob.data(), blob.size());
  std::vector<uint8_t> c2(m);
  pq.encode(v.data(), code.data());
  r.encode(v.data(), c2.data());
  CHECK(code == c2);
  bool threw = false;
  try {
    PQ bad;
    bad.train(v.data(), n, d, 5, 1, 1, 1);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw);
}

// ------------------------------------------------------------------ HNSW

TEST(hnsw_empty_and_single) {
  Hnsw h(4, Metric::L2, Quant::None, 0, {});
  std::vector<float> q = {0, 0, 0, 0};
  CHECK(h.search(q.data(), 5, 10, nullptr).empty());
  std::vector<float> one = {1, 2, 3, 4};
  RowId r = 42;
  h.add_batch(one.data(), &r, 1);
  auto res = h.search(q.data(), 5, 10, nullptr);
  CHECK(res.size() == 1);
  CHECK(h.rid(res[0].node) == 42);
  CHECK_NEAR(res[0].dist, 30.0, 1e-4);
}

TEST(hnsw_recall_l2) {
  const size_t n = 10000, d = 32;
  auto base = random_vectors(n, d, 21, true);
  HnswParams p;
  p.M = 16;
  p.ef_construction = 100;
  Hnsw h(d, Metric::L2, Quant::None, 0, p);
  auto rids = iota_rids(n);
  h.add_batch(base.data(), rids.data(), n);
  std::string why;
  CHECK(h.validate(&why));
  if (!why.empty()) std::printf("  validate: %s\n", why.c_str());
  const double r = index_recall(h, Metric::L2, base, n, d, 10, 64, 100, 99);
  std::printf("  recall@10 (ef=64) = %.4f\n", r);
  CHECK(r > 0.95);
  // Recall must rise with ef and approach 1 (sanity check of the search loop).
  double prev = 0;
  for (size_t ef : {16, 64, 256, 1024}) {
    const double re = index_recall(h, Metric::L2, base, n, d, 10, ef, 100, 99);
    std::printf("  ef=%zu recall=%.4f\n", ef, re);
    CHECK(re + 0.02 >= prev);
    prev = re;
  }
  CHECK(prev > 0.995);
}

TEST(hnsw_recall_cosine_and_ip) {
  const size_t n = 5000, d = 24;
  for (Metric m : {Metric::Cosine, Metric::IP}) {
    auto base = random_vectors(n, d, 5, true);
    if (m == Metric::Cosine)
      for (size_t i = 0; i < n; ++i) normalize(base.data() + i * d, d);
    Hnsw h(d, m, Quant::None, 0, {});
    auto rids = iota_rids(n);
    h.add_batch(base.data(), rids.data(), n);
    CHECK(h.validate(nullptr));
    const double r = index_recall(h, m, base, n, d, 10, 100, 50, 77);
    std::printf("  %s recall@10 = %.4f\n", metric_name(m), r);
    CHECK(r > 0.9);
  }
}

TEST(hnsw_incremental_batches_match_single_batch_quality) {
  const size_t n = 6000, d = 16;
  auto base = random_vectors(n, d, 31, true);
  Hnsw h(d, Metric::L2, Quant::None, 0, {});
  auto rids = iota_rids(n);
  for (size_t off = 0; off < n; off += 500) h.add_batch(base.data() + off * d, rids.data() + off, 500);
  CHECK(h.size() == n);
  CHECK(h.validate(nullptr));
  CHECK(index_recall(h, Metric::L2, base, n, d, 10, 64, 50, 1) > 0.95);
}

TEST(hnsw_deletes) {
  const size_t n = 4000, d = 16;
  auto base = random_vectors(n, d, 41, true);
  Hnsw h(d, Metric::L2, Quant::None, 0, {});
  auto rids = iota_rids(n);
  h.add_batch(base.data(), rids.data(), n);
  for (RowId r = 0; r < RowId(n); r += 2) CHECK(h.remove(r));
  CHECK(!h.remove(0));
  CHECK(h.live_count() == n / 2);
  auto queries = random_vectors(30, d, 3, true);
  std::vector<bool> allow(n);
  for (size_t i = 0; i < n; ++i) allow[i] = (i % 2) == 1;
  double total = 0;
  for (size_t i = 0; i < 30; ++i) {
    const float* q = queries.data() + i * d;
    auto res = h.search(q, 10, 64, nullptr);
    std::vector<RowId> got;
    for (auto& hit : res) {
      CHECK(h.rid(hit.node) % 2 == 1);
      got.push_back(h.rid(hit.node));
    }
    total += recall(exact_knn(Metric::L2, base, n, d, q, 10, &allow), got);
  }
  std::printf("  recall after 50%% deletes = %.4f\n", total / 30);
  CHECK(total / 30 > 0.9);
}

TEST(hnsw_replace_rowid) {
  const size_t d = 4;
  Hnsw h(d, Metric::L2, Quant::None, 0, {});
  std::vector<float> a = {0, 0, 0, 0}, b = {10, 10, 10, 10};
  RowId r = 7;
  h.add_batch(a.data(), &r, 1);
  h.add_batch(b.data(), &r, 1);
  CHECK(h.live_count() == 1);
  CHECK(h.deleted_count() == 1);
  auto res = h.search(a.data(), 5, 10, nullptr);
  CHECK(res.size() == 1);
  CHECK_NEAR(res[0].dist, 400.0, 1e-3);
}

TEST(hnsw_filtered_search) {
  const size_t n = 8000, d = 16;
  auto base = random_vectors(n, d, 51, true);
  Hnsw h(d, Metric::L2, Quant::None, 0, {});
  auto rids = iota_rids(n);
  h.add_batch(base.data(), rids.data(), n);
  for (size_t mod : {2, 10, 50}) {
    Bitset allow(n);
    std::vector<bool> allowv(n);
    for (size_t i = 0; i < n; ++i)
      if (i % mod == 0) {
        allow.set(i);  // node ids equal row ids here
        allowv[i] = true;
      }
    auto queries = random_vectors(20, d, 9, true);
    double total = 0;
    for (size_t i = 0; i < 20; ++i) {
      const float* q = queries.data() + i * d;
      auto res = h.search(q, 10, 64, &allow);
      std::vector<RowId> got;
      for (auto& hit : res) {
        CHECK(allow.test(hit.node));
        got.push_back(h.rid(hit.node));
      }
      total += recall(exact_knn(Metric::L2, base, n, d, q, 10, &allowv), got);
    }
    std::printf("  selectivity 1/%zu: recall@10 = %.4f\n", mod, total / 20);
    CHECK(total / 20 > 0.85);
    auto bres = h.brute(queries.data(), 10, &allow);
    CHECK(bres.size() == 10);
  }
}

TEST(hnsw_persistence_roundtrip) {
  const size_t n = 3000, d = 12;
  auto base = random_vectors(n, d, 61, true);
  Hnsw h(d, Metric::L2, Quant::None, 0, {});
  auto rids = iota_rids(n);
  for (auto& r : rids) r = r * 3 + 1000;  // non-trivial row ids
  h.add_batch(base.data(), rids.data(), n);
  h.remove(rids[5]);
  auto dirty = h.take_dirty();
  CHECK(dirty.size() == n);
  CHECK(h.take_dirty().empty());

  Hnsw g(d, Metric::L2, Quant::None, 0, {});
  g.import_begin(h.size(), h.entry_point(), h.max_level());
  for (NodeId id = 0; id < h.size(); ++id) {
    const std::string lk = h.links_blob(id);
    g.import_node(id, h.rid(id), h.level(id), h.deleted(id), lk.data(), lk.size(), h.store().raw(id),
                  h.store().code_size());
  }
  g.import_end();
  CHECK(g.validate(nullptr));
  CHECK(g.live_count() == n - 1);
  auto queries = random_vectors(20, d, 4, true);
  for (size_t i = 0; i < 20; ++i) {
    auto a = h.search(queries.data() + i * d, 10, 50, nullptr);
    auto b = g.search(queries.data() + i * d, 10, 50, nullptr);
    CHECK(a.size() == b.size());
    for (size_t j = 0; j < std::min(a.size(), b.size()); ++j) CHECK(h.rid(a[j].node) == g.rid(b[j].node));
  }
  bool threw = false;
  try {
    Hnsw bad(d, Metric::L2, Quant::None, 0, {});
    bad.import_begin(1, 0, 0);
    uint32_t junk[2] = {5, 99};
    bad.import_node(0, 1, 0, false, junk, sizeof(junk), base.data(), d * 4);
    bad.import_end();
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(hnsw_sq8_rerank_recall) {
  const size_t n = 8000, d = 32;
  auto base = random_vectors(n, d, 71, true);
  HnswParams p;
  p.train_size = 2000;
  Hnsw h(d, Metric::L2, Quant::SQ8, 0, p);
  auto rids = iota_rids(n);
  h.add_batch(base.data(), rids.data(), 1000);  // below train size: floats
  CHECK(!h.store().quantized());
  h.add_batch(base.data() + 1000 * d, rids.data() + 1000, n - 1000);  // triggers training
  CHECK(h.store().quantized());
  CHECK(h.store().code_size() == d);
  CHECK(h.validate(nullptr));
  const double r = index_recall(h, Metric::L2, base, n, d, 10, 64, 50, 5, true);
  std::printf("  SQ8 + rerank recall@10 = %.4f\n", r);
  CHECK(r > 0.93);
}

TEST(hnsw_pq_rerank_recall) {
  const size_t n = 8000, d = 32;
  auto base = random_vectors(n, d, 81, true);
  HnswParams p;
  p.train_size = 4000;
  Hnsw h(d, Metric::L2, Quant::PQ, 8, p);
  auto rids = iota_rids(n);
  h.add_batch(base.data(), rids.data(), n);
  CHECK(h.store().quantized());
  CHECK(h.store().code_size() == 8);  // 16x smaller than 128 bytes of float32
  const double r = index_recall(h, Metric::L2, base, n, d, 10, 128, 50, 6, true);
  std::printf("  PQ(m=8) + rerank recall@10 = %.4f\n", r);
  CHECK(r > 0.8);
}

RUN_ALL()
