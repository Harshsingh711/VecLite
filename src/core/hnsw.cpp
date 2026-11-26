#include "veclite/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <queue>
#include <thread>

namespace veclite {

// ------------------------------------------------------------------ visited lists

struct Hnsw::VisitedPool {
  struct List {
    std::vector<uint16_t> marks;
    uint16_t epoch = 0;
    void reset(size_t n) {
      if (marks.size() < n) marks.resize(n, 0);
      if (++epoch == 0) {
        std::fill(marks.begin(), marks.end(), uint16_t(0));
        epoch = 1;
      }
    }
    // Returns true if id was already visited; marks it otherwise.
    bool visit(NodeId id) {
      if (marks[id] == epoch) return true;
      marks[id] = epoch;
      return false;
    }
  };

  std::mutex m;
  std::vector<std::unique_ptr<List>> free;

  std::unique_ptr<List> get(size_t n) {
    std::unique_ptr<List> l;
    {
      std::lock_guard<std::mutex> g(m);
      if (!free.empty()) {
        l = std::move(free.back());
        free.pop_back();
      }
    }
    if (!l) l = std::make_unique<List>();
    l->reset(n);
    return l;
  }
  void put(std::unique_ptr<List> l) {
    std::lock_guard<std::mutex> g(m);
    free.push_back(std::move(l));
  }
};

namespace {

struct ByDistMax {
  bool operator()(const std::pair<float, NodeId>& a, const std::pair<float, NodeId>& b) const {
    return a.first < b.first;
  }
};
struct ByDistMin {
  bool operator()(const std::pair<float, NodeId>& a, const std::pair<float, NodeId>& b) const {
    return a.first > b.first;
  }
};

void append_u32(std::string& s, uint32_t v) { s.append(reinterpret_cast<const char*>(&v), 4); }

template <class F>
void parallel_for(size_t begin, size_t end, int threads, F&& f) {
  if (threads <= 1 || end - begin < 2) {
    for (size_t i = begin; i < end; ++i) f(i);
    return;
  }
  std::atomic<size_t> next{begin};
  std::vector<std::thread> pool;
  pool.reserve(threads);
  std::exception_ptr err;
  std::mutex err_m;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      try {
        for (size_t i; (i = next.fetch_add(1)) < end;) f(i);
      } catch (...) {
        std::lock_guard<std::mutex> g(err_m);
        if (!err) err = std::current_exception();
        next.store(end);
      }
    });
  }
  for (auto& th : pool) th.join();
  if (err) std::rethrow_exception(err);
}

}  // namespace

// ------------------------------------------------------------------ construction

Hnsw::Hnsw(size_t dim, Metric metric, Quant quant, size_t pq_m, HnswParams params)
    : dim_(dim),
      p_(params),
      M_(params.M),
      M0_(size_t(params.M) * 2),
      mult_(1.0 / std::log(double(std::max<uint32_t>(params.M, 2)))),
      store_(dim, metric, quant, pq_m),
      locks_(new std::mutex[kStripes]),
      visited_(std::make_unique<VisitedPool>()),
      level_rng_(params.seed) {
  if (p_.M < 2 || p_.M > 256) throw Error("veclite: M must be between 2 and 256");
  if (p_.ef_construction < 1) throw Error("veclite: ef_construction must be positive");
}

Hnsw::~Hnsw() = default;

int Hnsw::thread_count(size_t work) const {
  if (work < 256) return 1;
  int t = p_.threads > 0 ? p_.threads : int(std::thread::hardware_concurrency());
  return std::max(1, t);
}

void Hnsw::grow(size_t n) {
  links0_.resize(n * (M0_ + 1), 0);
  upper_.resize(n);
  levels_.resize(n, 0);
  rids_.resize(n, 0);
  flags_.resize(n, 0);
  dirty_.resize(n, 0);
  store_.resize(n);
  n_ = n;
}

int Hnsw::random_level() {
  const double r = double(level_rng_() >> 11) * 0x1.0p-53;
  const double l = -std::log(std::max(r, 1e-300)) * mult_;
  return int(std::min(l, 30.0));
}

bool Hnsw::find(RowId rid, NodeId& out) const {
  auto it = rid_map_.find(rid);
  if (it == rid_map_.end()) return false;
  out = it->second;
  return true;
}

bool Hnsw::remove(RowId rid) {
  auto it = rid_map_.find(rid);
  if (it == rid_map_.end()) return false;
  const NodeId id = it->second;
  rid_map_.erase(it);
  flags_[id] |= kDeleted;
  dirty_[id] = 1;
  ++n_deleted_;
  return true;
}

void Hnsw::add_batch(const float* vecs, const RowId* rids, size_t n) {
  if (n == 0) return;

  // Train the quantizer once enough vectors exist; existing floats convert.
  if (store_.quant() != Quant::None && !store_.quantized() && n_ + n >= p_.train_size &&
      n_ + n >= PQ::kSub) {
    const size_t total = n_ + n;
    const size_t ns = std::min<size_t>(total, 65536);
    std::vector<size_t> idx(total);
    for (size_t i = 0; i < total; ++i) idx[i] = i;
    std::mt19937_64 rng(p_.seed ^ 0x9e3779b97f4a7c15ULL);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<float> sample(ns * dim_);
    for (size_t s = 0; s < ns; ++s) {
      const size_t i = idx[s];
      if (i < n_)
        store_.get(NodeId(i), sample.data() + s * dim_);
      else
        std::memcpy(sample.data() + s * dim_, vecs + (i - n_) * dim_, dim_ * sizeof(float));
    }
    store_.train(sample.data(), ns, thread_count(ns), p_.seed);
    meta_dirty_ = true;
    std::fill(dirty_.begin(), dirty_.end(), uint8_t(1));  // codes changed
  }

  const size_t base = n_;
  grow(n_ + n);
  for (size_t i = 0; i < n; ++i) {
    const NodeId id = NodeId(base + i);
    auto it = rid_map_.find(rids[i]);
    if (it != rid_map_.end()) {
      flags_[it->second] |= kDeleted;
      dirty_[it->second] = 1;
      ++n_deleted_;
      it->second = id;
    } else {
      rid_map_.emplace(rids[i], id);
    }
    rids_[id] = rids[i];
    const int lvl = random_level();
    levels_[id] = int8_t(lvl);
    if (lvl > 0) upper_[id].assign(size_t(lvl) * (M_ + 1), 0);
    dirty_[id] = 1;
  }
  // Encoding is the expensive part for PQ (256 centroids per sub-space).
  parallel_for(0, n, thread_count(n), [&](size_t i) { store_.set(NodeId(base + i), vecs + i * dim_); });

  size_t start = 0;
  if (entry_ < 0) {
    entry_ = int64_t(base);
    max_level_ = levels_[base];
    start = 1;
  }
  // While the graph is small, concurrent inserts all compete for the same
  // few neighbor lists and can prune each other out, leaving nodes with no
  // incoming links. Grow the first part of the graph sequentially.
  const size_t kSeqPrefix = 2048;
  while (start < n && base + start < kSeqPrefix) {
    insert(NodeId(base + start), vecs + start * dim_);
    ++start;
  }
  parallel_for(start, n, thread_count(n - start),
               [&](size_t i) { insert(NodeId(base + i), vecs + i * dim_); });
  repair_orphans(base, vecs, n);
  meta_dirty_ = true;
}

// Any new node with no incoming level-0 link cannot be found by search.
// Re-insert it as a neighbor of its own nearest neighbors.
void Hnsw::repair_orphans(size_t base, const float* vecs, size_t n) {
  if (n_ < 2) return;
  std::vector<uint8_t> has_in(n_, 0);
  for (NodeId id = 0; id < n_; ++id) {
    const uint32_t* l = links(id, 0);
    for (uint32_t j = 0; j < l[0]; ++j) has_in[l[1 + j]] = 1;
  }
  has_in[size_t(entry_)] = 1;
  for (size_t i = 0; i < n; ++i) {
    const NodeId id = NodeId(base + i);
    if (has_in[id]) continue;
    QueryCtx q;
    store_.prepare(vecs + i * dim_, q);
    std::vector<Pair> cand;
    search_layer<false>(q, NodeId(entry_), p_.ef_construction, 0, [](NodeId) { return true; }, cand);
    // Link from up to M nearest nodes; a full list drops its farthest link.
    size_t added = 0;
    for (const Pair& p : cand) {
      if (p.second == id || added >= M_) continue;
      uint32_t* l = links(p.second, 0);
      bool present = false;
      for (uint32_t j = 0; j < l[0]; ++j) present |= l[1 + j] == id;
      if (present) {
        ++added;
        continue;
      }
      if (l[0] < M0_) {
        l[1 + l[0]] = id;
        ++l[0];
      } else {
        size_t worst = 0;
        float worst_d = -1;
        for (uint32_t j = 0; j < l[0]; ++j) {
          const float dj = store_.dist_nodes(p.second, l[1 + j]);
          if (dj > worst_d) {
            worst_d = dj;
            worst = j;
          }
        }
        if (worst_d <= p.first) continue;
        l[1 + worst] = id;
      }
      dirty_[p.second] = 1;
      ++added;
    }
  }
}

NodeId Hnsw::greedy(const QueryCtx& q, NodeId ep, float& d, int from, int to,
                    bool locked) const {
  NodeId cur = ep;
  uint32_t buf[257];
  for (int level = from; level > to; --level) {
    bool changed = true;
    while (changed) {
      changed = false;
      size_t cnt;
      if (locked) {
        std::lock_guard<std::mutex> g(lock_for(cur));
        const uint32_t* l = links(cur, level);
        cnt = l[0];
        std::memcpy(buf, l + 1, cnt * sizeof(uint32_t));
      } else {
        const uint32_t* l = links(cur, level);
        cnt = l[0];
        std::memcpy(buf, l + 1, cnt * sizeof(uint32_t));
      }
      for (size_t i = 0; i < cnt; ++i) {
        const float dn = dist(q, buf[i]);
        if (dn < d) {
          d = dn;
          cur = buf[i];
          changed = true;
        }
      }
      count(cnt);
    }
  }
  return cur;
}

template <bool kLocked, class Accept>
void Hnsw::search_layer(const QueryCtx& q, NodeId ep, size_t ef, int level, Accept accept,
                        std::vector<Pair>& out) const {
  auto vl = visited_->get(n_);
  std::priority_queue<Pair, std::vector<Pair>, ByDistMax> top;
  std::priority_queue<Pair, std::vector<Pair>, ByDistMin> cand;

  const float d0 = dist(q, ep);
  vl->visit(ep);
  cand.emplace(d0, ep);
  float lower = std::numeric_limits<float>::infinity();
  if (accept(ep)) {
    top.emplace(d0, ep);
    lower = d0;
  }

  const size_t cap = level == 0 ? M0_ : M_;
  std::vector<uint32_t> buf(cap);
  uint64_t ndist = 1;
  while (!cand.empty()) {
    const Pair c = cand.top();
    if (c.first > lower && top.size() >= ef) break;
    cand.pop();

    size_t cnt;
    if (kLocked) {
      std::lock_guard<std::mutex> g(lock_for(c.second));
      const uint32_t* l = links(c.second, level);
      cnt = l[0];
      std::memcpy(buf.data(), l + 1, cnt * sizeof(uint32_t));
    } else {
      const uint32_t* l = links(c.second, level);
      cnt = l[0];
      std::memcpy(buf.data(), l + 1, cnt * sizeof(uint32_t));
    }
    // Drop visited neighbors first, then prefetch only the vectors we will read.
    size_t m = 0;
    for (size_t i = 0; i < cnt; ++i)
      if (!vl->visit(buf[i])) buf[m++] = buf[i];
    for (size_t i = 0; i < m; ++i) store_.prefetch(buf[i]);
    ndist += m;

    for (size_t i = 0; i < m; ++i) {
      const NodeId nb = buf[i];
      if (i + 1 < m) store_.prefetch(buf[i + 1]);
      const float dn = dist(q, nb);
      if (top.size() < ef || dn < lower) {
        cand.emplace(dn, nb);
        if (accept(nb)) {
          top.emplace(dn, nb);
          if (top.size() > ef) top.pop();
        }
        if (!top.empty()) lower = top.top().first;
      }
    }
  }
  visited_->put(std::move(vl));
  count(ndist);

  out.resize(top.size());
  for (size_t i = top.size(); i-- > 0;) {
    out[i] = top.top();
    top.pop();
  }
}

void Hnsw::select_heuristic(std::vector<Pair>& cand, size_t m) const {
  if (cand.size() <= m) return;
  std::vector<Pair> result;
  result.reserve(m);
  for (const Pair& e : cand) {
    if (result.size() >= m) break;
    bool good = true;
    for (const Pair& r : result) {
      if (store_.dist_nodes(e.second, r.second) < e.first) {
        good = false;
        break;
      }
    }
    if (good) result.push_back(e);
  }
  cand.swap(result);
}

void Hnsw::set_own_links(NodeId cur, std::vector<Pair>& cand, int level) {
  select_heuristic(cand, M_);
  std::lock_guard<std::mutex> g(lock_for(cur));
  uint32_t* l = links(cur, level);
  l[0] = uint32_t(cand.size());
  for (size_t i = 0; i < cand.size(); ++i) l[1 + i] = cand[i].second;
  dirty_[cur] = 1;
}

void Hnsw::link_back(NodeId cur, const std::vector<Pair>& cand, int level) {
  const size_t mmax = level == 0 ? M0_ : M_;
  std::vector<Pair> c2;
  for (const Pair& p : cand) {
    const NodeId nb = p.second;
    if (nb == cur) continue;
    std::lock_guard<std::mutex> g(lock_for(nb));
    uint32_t* l = links(nb, level);
    const size_t sz = l[0];
    bool present = false;
    for (size_t j = 0; j < sz; ++j) present |= (l[1 + j] == cur);
    if (present) continue;
    if (sz < mmax) {
      l[1 + sz] = cur;
      l[0] = uint32_t(sz + 1);
    } else {
      c2.clear();
      c2.emplace_back(p.first, cur);
      for (size_t j = 0; j < sz; ++j) c2.emplace_back(store_.dist_nodes(l[1 + j], nb), l[1 + j]);
      std::sort(c2.begin(), c2.end(), [](const Pair& a, const Pair& b) { return a.first < b.first; });
      select_heuristic(c2, mmax);
      l[0] = uint32_t(c2.size());
      for (size_t j = 0; j < c2.size(); ++j) l[1 + j] = c2[j].second;
    }
    dirty_[nb] = 1;
  }
}

void Hnsw::insert(NodeId cur, const float* vec) {
  const int lvl = levels_[cur];
  std::unique_lock<std::mutex> glock(global_);
  const int maxl = max_level_;
  const NodeId ep0 = NodeId(entry_);
  // Nodes that raise the top level keep the global lock for the whole
  // insert (rare: ~1/M of inserts reach a new level).
  if (lvl <= maxl) glock.unlock();

  QueryCtx q;
  store_.prepare(vec, q);
  NodeId ep = ep0;
  float d = dist(q, ep);
  if (lvl < maxl) ep = greedy(q, ep, d, maxl, lvl, true);

  // Phase 1: choose and write this node's own links on every level, top
  // down. No other node links here yet, so no other thread can reach it and
  // see half-built lists.
  const int top = std::min(lvl, maxl);
  std::vector<std::vector<Pair>> chosen(size_t(top + 1));
  auto all = [](NodeId) { return true; };
  for (int level = top; level >= 0; --level) {
    std::vector<Pair>& cand = chosen[size_t(level)];
    search_layer<true>(q, ep, p_.ef_construction, level, all, cand);
    cand.erase(std::remove_if(cand.begin(), cand.end(), [&](const Pair& p) { return p.second == cur; }),
               cand.end());
    if (cand.empty()) continue;
    set_own_links(cur, cand, level);
    ep = cand.front().second;
  }
  // Phase 2: make the node reachable by adding reverse links.
  for (int level = top; level >= 0; --level) link_back(cur, chosen[size_t(level)], level);

  if (lvl > maxl) {
    entry_ = int64_t(cur);
    max_level_ = lvl;
    meta_dirty_ = true;
  }
}

// ------------------------------------------------------------------ queries

std::vector<Hit> Hnsw::search(const float* q, size_t k, size_t ef, const Bitset* allow) const {
  std::vector<Hit> res;
  if (entry_ < 0 || live_count() == 0 || k == 0) return res;
  QueryCtx ctx;
  store_.prepare(q, ctx);
  NodeId ep = NodeId(entry_);
  float d = dist(ctx, ep);
  ep = greedy(ctx, ep, d, max_level_, 0, false);

  std::vector<Pair> out;
  const size_t efs = std::max(ef, k);
  if (allow) {
    search_layer<false>(ctx, ep, efs, 0,
                        [&](NodeId id) { return !(flags_[id] & kDeleted) && allow->test(id); }, out);
  } else if (n_deleted_) {
    search_layer<false>(ctx, ep, efs, 0, [&](NodeId id) { return !(flags_[id] & kDeleted); }, out);
  } else {
    search_layer<false>(ctx, ep, efs, 0, [](NodeId) { return true; }, out);
  }
  const size_t take = std::min(k, out.size());
  res.reserve(take);
  for (size_t i = 0; i < take; ++i) res.push_back({out[i].first, out[i].second});
  return res;
}

std::vector<Hit> Hnsw::brute(const float* q, size_t k, const Bitset* allow) const {
  std::vector<Hit> res;
  if (k == 0 || live_count() == 0) return res;
  QueryCtx ctx;
  store_.prepare(q, ctx);
  std::priority_queue<Pair, std::vector<Pair>, ByDistMax> top;
  for (NodeId id = 0; id < n_; ++id) {
    if (flags_[id] & kDeleted) continue;
    if (allow && !allow->test(id)) continue;
    const float d = dist(ctx, id);
    if (top.size() < k) {
      top.emplace(d, id);
    } else if (d < top.top().first) {
      top.pop();
      top.emplace(d, id);
    }
  }
  res.resize(top.size());
  for (size_t i = top.size(); i-- > 0;) {
    res[i] = {top.top().first, top.top().second};
    top.pop();
  }
  return res;
}

// ------------------------------------------------------------------ persistence

std::string Hnsw::links_blob(NodeId id) const {
  std::string s;
  const int lvl = levels_[id];
  s.reserve((size_t(lvl) * (M_ + 1) + M0_ + 1) * 4);
  for (int level = 0; level <= lvl; ++level) {
    const uint32_t* l = links(id, level);
    append_u32(s, l[0]);
    s.append(reinterpret_cast<const char*>(l + 1), size_t(l[0]) * 4);
  }
  return s;
}

void Hnsw::import_begin(size_t n, int64_t entry, int max_level) {
  links0_.clear();
  upper_.clear();
  levels_.clear();
  rids_.clear();
  flags_.clear();
  dirty_.clear();
  rid_map_.clear();
  n_ = 0;
  n_deleted_ = 0;
  grow(n);
  entry_ = entry;
  max_level_ = max_level;
  rid_map_.reserve(n);
}

void Hnsw::import_node(NodeId id, RowId rid, int level, bool is_deleted, const void* lk,
                       size_t links_len, const void* vec, size_t vec_len) {
  if (id >= n_) throw Error("veclite: graph node id out of range");
  if (level < 0 || level > 30) throw Error("veclite: corrupt graph level");
  rids_[id] = rid;
  levels_[id] = int8_t(level);
  flags_[id] = is_deleted ? kDeleted : 0;
  if (level > 0) upper_[id].assign(size_t(level) * (M_ + 1), 0);
  const uint8_t* p = static_cast<const uint8_t*>(lk);
  size_t off = 0;
  for (int l = 0; l <= level; ++l) {
    uint32_t cnt;
    if (off + 4 > links_len) throw Error("veclite: corrupt graph links");
    std::memcpy(&cnt, p + off, 4);
    off += 4;
    const size_t cap = l == 0 ? M0_ : M_;
    if (cnt > cap || off + size_t(cnt) * 4 > links_len) throw Error("veclite: corrupt graph links");
    uint32_t* dst = links(id, l);
    dst[0] = cnt;
    std::memcpy(dst + 1, p + off, size_t(cnt) * 4);
    off += size_t(cnt) * 4;
  }
  store_.set_raw(id, vec, vec_len);
}

void Hnsw::import_end() {
  // Everything checked here would otherwise be trusted by the search loops,
  // so a corrupt graph is rejected (and rebuilt by the caller), never used.
  n_deleted_ = 0;
  if (n_ == 0 && (entry_ != -1 || max_level_ != -1)) throw Error("veclite: entry point without nodes");
  for (NodeId id = 0; id < n_; ++id) {
    if (levels_[id] > max_level_) throw Error("veclite: node above the top level");
    for (int l = 0; l <= levels_[id]; ++l) {
      const uint32_t* lk = links(id, l);
      for (uint32_t j = 0; j < lk[0]; ++j) {
        const uint32_t t = lk[1 + j];
        if (t >= n_) throw Error("veclite: corrupt graph link target");
        if (levels_[t] < l) throw Error("veclite: link to a node below its level");
      }
    }
    if (flags_[id] & kDeleted) {
      ++n_deleted_;
    } else if (!rid_map_.emplace(rids_[id], id).second) {
      throw Error("veclite: two live graph nodes share a row id");
    }
  }
  if (n_ > 0 && (entry_ < 0 || size_t(entry_) >= n_ || max_level_ != levels_[size_t(entry_)]))
    throw Error("veclite: corrupt graph entry point");
  std::fill(dirty_.begin(), dirty_.end(), uint8_t(0));
  meta_dirty_ = false;
}

std::vector<NodeId> Hnsw::take_dirty() {
  std::vector<NodeId> out;
  for (NodeId id = 0; id < n_; ++id) {
    if (dirty_[id]) {
      out.push_back(id);
      dirty_[id] = 0;
    }
  }
  return out;
}

void Hnsw::mark_all_dirty() {
  std::fill(dirty_.begin(), dirty_.end(), uint8_t(1));
  meta_dirty_ = true;
}

bool Hnsw::validate(std::string* why) const {
  auto fail = [&](const std::string& m) {
    if (why) *why = m;
    return false;
  };
  if (n_ == 0) return true;
  if (entry_ < 0 || size_t(entry_) >= n_) return fail("bad entry point");
  if (levels_[size_t(entry_)] != max_level_) return fail("entry level != max level");
  for (NodeId id = 0; id < n_; ++id) {
    if (levels_[id] > max_level_) return fail("node above max level");
    for (int l = 0; l <= levels_[id]; ++l) {
      const uint32_t* lk = links(id, l);
      if (lk[0] > (l == 0 ? M0_ : M_)) return fail("too many links");
      for (uint32_t j = 0; j < lk[0]; ++j) {
        const uint32_t t = lk[1 + j];
        if (t >= n_) return fail("link out of range");
        if (t == id) return fail("self link");
        if (levels_[t] < l) return fail("link to node below level");
      }
    }
  }
  if (rid_map_.size() != live_count()) return fail("rid map size mismatch");
  return true;
}

}  // namespace veclite
