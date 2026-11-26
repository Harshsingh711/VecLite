// Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016) with:
//  - parallel batch construction (striped per-node locks),
//  - tombstone deletes,
//  - filtered search over an allow-list bitset,
//  - optional SQ8 / PQ compressed vectors (see VectorStore),
//  - per-node dirty tracking so a host database can persist incrementally.
// The class knows nothing about SQLite.
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "veclite/common.hpp"
#include "veclite/store.hpp"

namespace veclite {

struct HnswParams {
  uint32_t M = 16;                 // max links per node on upper levels (2*M on level 0)
  uint32_t ef_construction = 200;  // candidate list size while building
  uint64_t seed = 100;
  size_t train_size = 10000;       // vectors needed before a quantizer is trained
  int threads = 0;                 // 0 = hardware concurrency
};

struct Hit {
  float dist;  // internal distance (smaller is better)
  NodeId node;
};

class Hnsw {
 public:
  Hnsw(size_t dim, Metric metric, Quant quant, size_t pq_m, HnswParams params);
  Hnsw(const Hnsw&) = delete;
  Hnsw& operator=(const Hnsw&) = delete;
  ~Hnsw();

  const HnswParams& params() const { return p_; }
  const VectorStore& store() const { return store_; }
  VectorStore& store() { return store_; }
  size_t dim() const { return dim_; }

  size_t size() const { return n_; }
  size_t deleted_count() const { return n_deleted_; }
  size_t live_count() const { return n_ - n_deleted_; }
  int64_t entry_point() const { return entry_; }
  int max_level() const { return max_level_; }

  // Adds n vectors (dim floats each; unit-normalized when the metric is
  // cosine). If a row id is already present, its old node is tombstoned.
  void add_batch(const float* vecs, const RowId* rids, size_t n);
  // Tombstones the node holding rid. Returns false if rid is absent.
  bool remove(RowId rid);
  bool contains(RowId rid) const { return rid_map_.count(rid) != 0; }
  bool find(RowId rid, NodeId& out) const;

  RowId rid(NodeId id) const { return rids_[id]; }
  bool deleted(NodeId id) const { return flags_[id] & kDeleted; }
  int level(NodeId id) const { return levels_[id]; }

  // Approximate k-NN. `allow` (optional) restricts results to set bits.
  std::vector<Hit> search(const float* q, size_t k, size_t ef, const Bitset* allow) const;
  // Exhaustive k-NN over live (and allowed) nodes, in the store's representation.
  std::vector<Hit> brute(const float* q, size_t k, const Bitset* allow) const;

  // Number of distance evaluations since the last reset (for benchmarks).
  uint64_t distance_count() const { return ndist_.load(std::memory_order_relaxed); }
  void reset_distance_count() { ndist_.store(0); }

  // ---- persistence -------------------------------------------------
  // Links of every level as little-endian uint32: [count, ids...] per level.
  std::string links_blob(NodeId id) const;
  void import_begin(size_t n, int64_t entry, int max_level);
  void import_node(NodeId id, RowId rid, int level, bool is_deleted, const void* links,
                   size_t links_len, const void* vec, size_t vec_len);
  void import_end();
  // Returns and clears the set of nodes modified since the last call.
  std::vector<NodeId> take_dirty();
  void mark_all_dirty();
  bool meta_dirty() const { return meta_dirty_; }
  void clear_meta_dirty() { meta_dirty_ = false; }

  // Self-check used by tests: link ids in range, counts within limits.
  bool validate(std::string* why) const;

 private:
  static constexpr uint8_t kDeleted = 1;
  struct VisitedPool;
  using Pair = std::pair<float, NodeId>;

  uint32_t* links(NodeId id, int level) {
    return level == 0 ? &links0_[size_t(id) * (M0_ + 1)] : &upper_[id][size_t(level - 1) * (M_ + 1)];
  }
  const uint32_t* links(NodeId id, int level) const {
    return level == 0 ? &links0_[size_t(id) * (M0_ + 1)] : &upper_[id][size_t(level - 1) * (M_ + 1)];
  }
  std::mutex& lock_for(NodeId id) const { return locks_[id & (kStripes - 1)]; }

  void grow(size_t n);
  int random_level();
  void insert(NodeId cur, const float* vec);
  float dist(const QueryCtx& q, NodeId id) const { return store_.dist(q, id); }
  void count(uint64_t n) const { ndist_.fetch_add(n, std::memory_order_relaxed); }
  NodeId greedy(const QueryCtx& q, NodeId ep, float& d, int from, int to, bool locked) const;
  template <bool kLocked, class Accept>
  void search_layer(const QueryCtx& q, NodeId ep, size_t ef, int level, Accept accept,
                    std::vector<Pair>& out) const;
  void select_heuristic(std::vector<Pair>& cand, size_t m) const;
  void set_own_links(NodeId cur, std::vector<Pair>& cand, int level);
  void link_back(NodeId cur, const std::vector<Pair>& cand, int level);
  void repair_orphans(size_t base, const float* vecs, size_t n);
  int thread_count(size_t work) const;

  static constexpr size_t kStripes = 1 << 14;

  size_t dim_;
  HnswParams p_;
  size_t M_, M0_;
  double mult_;
  VectorStore store_;

  size_t n_ = 0;
  size_t n_deleted_ = 0;
  std::vector<uint32_t> links0_;
  std::vector<std::vector<uint32_t>> upper_;
  std::vector<int8_t> levels_;
  std::vector<RowId> rids_;
  std::vector<uint8_t> flags_;
  std::vector<uint8_t> dirty_;
  bool meta_dirty_ = false;
  std::unordered_map<RowId, NodeId> rid_map_;
  int64_t entry_ = -1;
  int max_level_ = -1;

  std::unique_ptr<std::mutex[]> locks_;
  std::mutex global_;
  std::unique_ptr<VisitedPool> visited_;
  std::mt19937_64 level_rng_;
  mutable std::atomic<uint64_t> ndist_{0};
};

}  // namespace veclite
