// Vector quantizers: 8-bit scalar quantization (SQ8) and product
// quantization (PQ, 256 centroids per sub-space -> 1 byte per sub-space).
#pragma once

#include <string>
#include <vector>

#include "veclite/common.hpp"

namespace veclite {

class SQ8 {
 public:
  // Learns a per-dimension [min, max] range from n training vectors.
  void train(const float* x, size_t n, size_t dim);
  bool trained() const { return !vmin_.empty(); }
  size_t dim() const { return dim_; }
  size_t code_size() const { return dim_; }
  void encode(const float* x, uint8_t* code) const;
  void decode(const uint8_t* code, float* x) const;
  const float* vmin() const { return vmin_.data(); }
  const float* scale() const { return scale_.data(); }
  std::string serialize() const;
  void deserialize(const void* data, size_t n);

 private:
  size_t dim_ = 0;
  std::vector<float> vmin_, scale_;
};

class PQ {
 public:
  static constexpr size_t kSub = 256;

  // Trains m sub-quantizers with k-means. dim must be divisible by m.
  void train(const float* x, size_t n, size_t dim, size_t m, int iters, uint64_t seed,
             int threads);
  bool trained() const { return !centroids_.empty(); }
  size_t dim() const { return dim_; }
  size_t m() const { return m_; }
  size_t dsub() const { return dsub_; }
  size_t code_size() const { return m_; }
  void encode(const float* x, uint8_t* code) const;
  void decode(const uint8_t* code, float* x) const;
  // Fills table[j * 256 + c] with the squared L2 distance (use_dot = false)
  // or the dot product (use_dot = true) between query sub-vector j and
  // centroid c of sub-space j.
  void compute_table(const float* q, bool use_dot, float* table) const;
  // Asymmetric distance computation: sums the table entries selected by code.
  static float adc(const float* table, const uint8_t* code, size_t m);
  std::string serialize() const;
  void deserialize(const void* data, size_t n);

 private:
  size_t dim_ = 0, m_ = 0, dsub_ = 0;
  std::vector<float> centroids_;  // m * 256 * dsub
};

// k-means on n points of dimension d; writes k centroids to `out`.
void kmeans(const float* x, size_t n, size_t d, size_t k, int iters, uint64_t seed, float* out);

}  // namespace veclite
