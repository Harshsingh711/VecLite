// Core benchmark: builds an HNSW index from .fvecs/.bvecs files (or random
// data) and reports build time, memory, and recall/QPS across ef values.
//
//   bench_core --base sift_base.fvecs --query sift_query.fvecs
//              --gt sift_groundtruth.ivecs [--M 16] [--efc 200]
//              [--quant none|sq8|pq] [--pq_m 32] [--ef 16,32,64,128,256]
//   bench_core --random 100000 --dim 128
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "veclite/hnsw.hpp"
#include "veclite/simd.hpp"

using namespace veclite;
using Clock = std::chrono::steady_clock;

namespace {

bool read_vecs(const std::string& path, std::vector<float>& out, size_t& dim, size_t& n, bool ints = false) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.clear();
  n = 0;
  int32_t d;
  while (f.read(reinterpret_cast<char*>(&d), 4)) {
    dim = size_t(d);
    std::vector<int32_t> buf(dim);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(dim * 4));
    for (size_t i = 0; i < dim; ++i) {
      float v;
      if (ints)
        v = float(buf[i]);
      else
        std::memcpy(&v, &buf[i], 4);
      out.push_back(v);
    }
    ++n;
  }
  return n > 0;
}

std::vector<size_t> parse_list(const std::string& s) {
  std::vector<size_t> out;
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t c = s.find(',', pos);
    out.push_back(size_t(std::atoll(s.substr(pos, c - pos).c_str())));
    if (c == std::string::npos) break;
    pos = c + 1;
  }
  return out;
}

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

}  // namespace

int main(int argc, char** argv) {
  std::string base_p, query_p, gt_p, quant_s = "none", metric_s = "l2", ef_s = "10,16,32,64,128,256";
  size_t random_n = 0, dim = 128, k = 10, pq_m = 0, nq_limit = 0;
  HnswParams p;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--base") base_p = v;
    else if (a == "--query") query_p = v;
    else if (a == "--gt") gt_p = v;
    else if (a == "--random") random_n = size_t(std::atoll(v.c_str()));
    else if (a == "--dim") dim = size_t(std::atoll(v.c_str()));
    else if (a == "--M") p.M = uint32_t(std::atoi(v.c_str()));
    else if (a == "--efc") p.ef_construction = uint32_t(std::atoi(v.c_str()));
    else if (a == "--threads") p.threads = std::atoi(v.c_str());
    else if (a == "--quant") quant_s = v;
    else if (a == "--metric") metric_s = v;
    else if (a == "--pq_m") pq_m = size_t(std::atoll(v.c_str()));
    else if (a == "--ef") ef_s = v;
    else if (a == "--k") k = size_t(std::atoll(v.c_str()));
    else if (a == "--nq") nq_limit = size_t(std::atoll(v.c_str()));
  }
  Quant quant;
  Metric metric;
  if (!parse_quant(quant_s, quant) || !parse_metric(metric_s, metric)) {
    std::fprintf(stderr, "bad --quant or --metric\n");
    return 2;
  }

  std::vector<float> base, queries, gtf;
  size_t n = 0, nq = 0, gd = 0, gn = 0;
  if (!base_p.empty()) {
    if (!read_vecs(base_p, base, dim, n) || !read_vecs(query_p, queries, dim, nq)) {
      std::fprintf(stderr, "cannot read base/query files\n");
      return 1;
    }
  } else {
    n = random_n ? random_n : 100000;
    nq = 1000;
    std::mt19937_64 rng(1);
    std::normal_distribution<float> nd;
    base.resize(n * dim);
    for (auto& x : base) x = nd(rng);
    queries.resize(nq * dim);
    for (auto& x : queries) x = nd(rng);
  }
  if (nq_limit && nq_limit < nq) nq = nq_limit;
  if (metric == Metric::Cosine) {
    for (size_t i = 0; i < n; ++i) normalize(base.data() + i * dim, dim);
    for (size_t i = 0; i < nq; ++i) normalize(queries.data() + i * dim, dim);
  }
  if (quant == Quant::PQ && pq_m == 0) pq_m = dim / 4;

  std::printf("kernels=%s n=%zu dim=%zu nq=%zu M=%u efc=%u quant=%s\n", simd::active().name, n, dim, nq, p.M,
              p.ef_construction, quant_s.c_str());

  // Ground truth: from file, or exact search.
  std::vector<std::vector<size_t>> truth(nq);
  if (!gt_p.empty() && read_vecs(gt_p, gtf, gd, gn, true)) {
    for (size_t i = 0; i < nq; ++i)
      for (size_t j = 0; j < k; ++j) truth[i].push_back(size_t(gtf[i * gd + j]));
  } else {
    VectorStore s(dim, metric, Quant::None, 0);
    for (size_t i = 0; i < nq; ++i) {
      std::vector<std::pair<float, size_t>> all(n);
      for (size_t j = 0; j < n; ++j) all[j] = {s.exact(queries.data() + i * dim, base.data() + j * dim), j};
      std::partial_sort(all.begin(), all.begin() + std::ptrdiff_t(k), all.end());
      for (size_t j = 0; j < k; ++j) truth[i].push_back(all[j].second);
    }
  }

  Hnsw h(dim, metric, quant, pq_m, p);
  std::vector<RowId> rids(n);
  for (size_t i = 0; i < n; ++i) rids[i] = RowId(i);
  auto t0 = Clock::now();
  h.add_batch(base.data(), rids.data(), n);
  auto t1 = Clock::now();
  std::printf("build: %.2f s (%.0f vectors/s), vector memory %.1f MB\n", secs(t0, t1), double(n) / secs(t0, t1),
              double(h.store().memory_bytes()) / 1e6);

  const bool rerank = h.store().quantized();
  std::printf("%8s %10s %12s %12s\n", "ef", "recall@k", "QPS", "dist/query");
  for (size_t ef : parse_list(ef_s)) {
    double hits = 0;
    h.reset_distance_count();
    auto a = Clock::now();
    for (size_t i = 0; i < nq; ++i) {
      const float* q = queries.data() + i * dim;
      auto res = h.search(q, rerank ? k * 4 : k, std::max(ef, rerank ? k * 4 : k), nullptr);
      std::vector<std::pair<float, size_t>> scored;
      for (auto& r : res) {
        const size_t id = size_t(h.rid(r.node));
        scored.emplace_back(rerank ? h.store().exact(q, base.data() + id * dim) : r.dist, id);
      }
      std::sort(scored.begin(), scored.end());
      std::set<size_t> t(truth[i].begin(), truth[i].end());
      for (size_t j = 0; j < std::min(k, scored.size()); ++j) hits += double(t.count(scored[j].second));
    }
    auto b = Clock::now();
    std::printf("%8zu %10.4f %12.0f %12.0f\n", ef, hits / double(nq * k), double(nq) / secs(a, b),
                double(h.distance_count()) / double(nq));
  }
  return 0;
}
