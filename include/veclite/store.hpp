// In-memory vector storage used by the graph: either raw float32 vectors or
// quantized codes (SQ8 / PQ), with distance functions for each mode.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "veclite/common.hpp"
#include "veclite/quant.hpp"
#include "veclite/simd.hpp"

namespace veclite {

// Per-query precomputed state, so each distance evaluation is cheap.
struct QueryCtx {
  std::vector<float> q;    // query (unit-normalized for cosine)
  std::vector<float> aux;  // SQ8: q - vmin (L2) or q * scale (dot); PQ: lookup table
  float bias = 0;          // SQ8 dot: sum_i q[i] * vmin[i]
};

class VectorStore {
 public:
  VectorStore(size_t dim, Metric metric, Quant quant, size_t pq_m);

  size_t dim() const { return dim_; }
  Metric metric() const { return metric_; }
  Quant quant() const { return quant_; }
  size_t pq_m() const { return pq_m_; }
  // True once the quantizer is trained and vectors are stored as codes.
  bool quantized() const { return quantized_; }
  size_t size() const { return n_; }
  size_t code_size() const;      // bytes per vector in the current mode
  size_t memory_bytes() const;   // bytes used for vector data

  void resize(size_t n);
  // Stores vector x (already normalized for cosine) at slot id.
  void set(NodeId id, const float* x);
  // Stores raw bytes as read from disk: float32 when !quantized(), else codes.
  void set_raw(NodeId id, const void* bytes, size_t nbytes);
  // Raw bytes for persistence (float32 or code).
  const uint8_t* raw(NodeId id) const;

  // Trains the quantizer on `sample` and converts all stored floats to codes.
  void train(const float* sample, size_t n, int threads, uint64_t seed);
  std::string serialize_quantizer() const;
  void load_quantizer(const void* data, size_t n);

  void prepare(const float* q, QueryCtx& ctx) const;
  float dist(const QueryCtx& ctx, NodeId id) const;
  float dist_nodes(NodeId a, NodeId b) const;
  // Exact distance between two float vectors in this metric.
  float exact(const float* a, const float* b) const;
  // Copies the (possibly approximate, decoded) vector at id into out.
  void get(NodeId id, float* out) const;

  void prefetch(NodeId id) const {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(raw(id));
#endif
  }

 private:
  float finish_dot(float dot) const { return metric_ == Metric::IP ? -dot : 1.0f - dot; }

  size_t dim_;
  Metric metric_;
  Quant quant_;
  size_t pq_m_;
  bool quantized_ = false;
  size_t n_ = 0;
  const simd::Kernels& k_;
  std::vector<float> f32_;     // n * dim, while not quantized
  std::vector<uint8_t> codes_; // n * code_size, once quantized
  SQ8 sq8_;
  PQ pq_;
};

}  // namespace veclite
