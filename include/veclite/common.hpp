// VecLite - approximate nearest-neighbor search for SQLite.
// Core types shared by the database-agnostic index library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace veclite {

// Distance metric. Internally every metric is mapped to "smaller is better":
//   L2     -> squared euclidean distance
//   Cosine -> 1 - dot(a, b) on unit-normalized vectors
//   IP     -> -dot(a, b)
enum class Metric : uint8_t { L2 = 0, Cosine = 1, IP = 2 };

// In-memory vector representation used during graph search.
enum class Quant : uint8_t { None = 0, SQ8 = 1, PQ = 2 };

using NodeId = uint32_t;
using RowId = int64_t;

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

const char* metric_name(Metric m);
const char* quant_name(Quant q);
bool parse_metric(const std::string& s, Metric& out);
bool parse_quant(const std::string& s, Quant& out);

// Converts an internal distance into the value reported to users.
// L2 reports the true (non-squared) euclidean distance.
float user_distance(Metric m, float internal);

// Normalizes x in place to unit length. Zero vectors are left unchanged.
void normalize(float* x, size_t dim);

// Fixed-size bitset over node ids, used for filtered search.
class Bitset {
 public:
  Bitset() = default;
  explicit Bitset(size_t n) : words_((n + 63) / 64, 0), n_(n) {}
  void set(size_t i) {
    uint64_t& w = words_[i >> 6];
    const uint64_t bit = uint64_t(1) << (i & 63);
    if (!(w & bit)) {
      w |= bit;
      ++count_;
    }
  }
  bool test(size_t i) const {
    return i < n_ && (words_[i >> 6] >> (i & 63)) & 1;
  }
  size_t size() const { return n_; }
  size_t count() const { return count_; }

 private:
  std::vector<uint64_t> words_;
  size_t n_ = 0;
  size_t count_ = 0;
};

}  // namespace veclite
