#include "veclite/quant.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>

#include "veclite/simd.hpp"

namespace veclite {

namespace {

constexpr uint32_t kSq8Magic = 0x38515356;  // "VSQ8"
constexpr uint32_t kPqMagic = 0x51505356;   // "VSPQ"

void put_u32(std::string& s, uint32_t v) { s.append(reinterpret_cast<const char*>(&v), 4); }

void put_floats(std::string& s, const std::vector<float>& v) {
  s.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

struct Reader {
  const uint8_t* p;
  size_t n;
  size_t off = 0;
  uint32_t u32() {
    if (off + 4 > n) throw Error("veclite: corrupt quantizer blob");
    uint32_t v;
    std::memcpy(&v, p + off, 4);
    off += 4;
    return v;
  }
  void floats(std::vector<float>& v, size_t count) {
    if (count > (n - off) / sizeof(float)) throw Error("veclite: corrupt quantizer blob");
    v.resize(count);
    if (count == 0) return;  // v.data() may be null; memcpy(nullptr, ..., 0) is UB
    std::memcpy(v.data(), p + off, count * sizeof(float));
    off += count * sizeof(float);
  }
};

}  // namespace

// ---------------------------------------------------------------- SQ8

void SQ8::train(const float* x, size_t n, size_t dim) {
  if (n == 0 || dim == 0) throw Error("veclite: SQ8 needs training data");
  dim_ = dim;
  vmin_.assign(dim, std::numeric_limits<float>::max());
  std::vector<float> vmax(dim, std::numeric_limits<float>::lowest());
  for (size_t i = 0; i < n; ++i) {
    const float* v = x + i * dim;
    for (size_t j = 0; j < dim; ++j) {
      vmin_[j] = std::min(vmin_[j], v[j]);
      vmax[j] = std::max(vmax[j], v[j]);
    }
  }
  scale_.resize(dim);
  for (size_t j = 0; j < dim; ++j) {
    // In double: max - min of extreme floats (+-3e38) overflows float.
    const double range = double(vmax[j]) - double(vmin_[j]);
    const double s = range / 255.0;
    scale_[j] = (std::isfinite(s) && s >= 1e-30) ? float(s) : 1.0f;
  }
}

void SQ8::encode(const float* x, uint8_t* code) const {
  for (size_t j = 0; j < dim_; ++j) {
    const double v = std::round((double(x[j]) - double(vmin_[j])) / double(scale_[j]));
    // NaN fails both comparisons and maps to 0; casting NaN would be UB.
    code[j] = v >= 255.0 ? 255 : (v > 0.0 ? uint8_t(v) : 0);
  }
}

void SQ8::decode(const uint8_t* code, float* x) const {
  for (size_t j = 0; j < dim_; ++j) x[j] = vmin_[j] + scale_[j] * code[j];
}

std::string SQ8::serialize() const {
  std::string s;
  put_u32(s, kSq8Magic);
  put_u32(s, uint32_t(dim_));
  put_floats(s, vmin_);
  put_floats(s, scale_);
  return s;
}

void SQ8::deserialize(const void* data, size_t n) {
  Reader r{static_cast<const uint8_t*>(data), n};
  if (r.u32() != kSq8Magic) throw Error("veclite: bad SQ8 blob");
  dim_ = r.u32();
  if (dim_ == 0) throw Error("veclite: corrupt SQ8 parameters");
  r.floats(vmin_, dim_);
  r.floats(scale_, dim_);
  for (size_t j = 0; j < dim_; ++j)
    if (!std::isfinite(vmin_[j]) || !std::isfinite(scale_[j]) || scale_[j] <= 0)
      throw Error("veclite: corrupt SQ8 parameters");
}

// ---------------------------------------------------------------- k-means

void kmeans(const float* x, size_t n, size_t d, size_t k, int iters, uint64_t seed, float* out) {
  if (n == 0 || k == 0) throw Error("veclite: k-means needs data");
  const auto& K = simd::active();
  std::mt19937_64 rng(seed);

  // Initialize centroids from distinct random points (duplicates allowed
  // only when n < k).
  std::vector<size_t> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  for (size_t c = 0; c < k; ++c) std::memcpy(out + c * d, x + perm[c % n] * d, d * sizeof(float));

  std::vector<uint32_t> assign(n);
  std::vector<double> sums(k * d);
  std::vector<size_t> counts(k);
  for (int it = 0; it < iters; ++it) {
    for (size_t i = 0; i < n; ++i) {
      const float* v = x + i * d;
      float best = std::numeric_limits<float>::max();
      uint32_t bi = 0;
      for (size_t c = 0; c < k; ++c) {
        const float dist = K.l2sq(v, out + c * d, d);
        if (dist < best) {
          best = dist;
          bi = uint32_t(c);
        }
      }
      assign[i] = bi;
    }
    std::fill(sums.begin(), sums.end(), 0.0);
    std::fill(counts.begin(), counts.end(), 0);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t c = assign[i];
      ++counts[c];
      const float* v = x + i * d;
      double* s = sums.data() + size_t(c) * d;
      for (size_t j = 0; j < d; ++j) s[j] += v[j];
    }
    for (size_t c = 0; c < k; ++c) {
      float* cent = out + c * d;
      if (counts[c] == 0) {
        // Empty cluster: re-seed from a random point with a tiny offset.
        const float* v = x + (rng() % n) * d;
        for (size_t j = 0; j < d; ++j) cent[j] = v[j] * (1.0f + 1e-4f * float(int(rng() % 3) - 1));
        continue;
      }
      for (size_t j = 0; j < d; ++j) cent[j] = float(sums[c * d + j] / double(counts[c]));
    }
  }
}

// ---------------------------------------------------------------- PQ

void PQ::train(const float* x, size_t n, size_t dim, size_t m, int iters, uint64_t seed,
               int threads) {
  if (m == 0 || dim % m != 0) throw Error("veclite: pq_m must divide the vector dimension");
  if (n < kSub) throw Error("veclite: PQ needs at least 256 training vectors");
  dim_ = dim;
  m_ = m;
  dsub_ = dim / m;
  centroids_.assign(m * kSub * dsub_, 0.f);

  auto train_sub = [&](size_t j) {
    std::vector<float> sub(n * dsub_);
    for (size_t i = 0; i < n; ++i)
      std::memcpy(sub.data() + i * dsub_, x + i * dim + j * dsub_, dsub_ * sizeof(float));
    kmeans(sub.data(), n, dsub_, kSub, iters, seed + j, centroids_.data() + j * kSub * dsub_);
  };

  threads = std::max(1, std::min<int>(threads, int(m)));
  std::vector<std::thread> pool;
  std::atomic<size_t> next{0};
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      for (size_t j; (j = next.fetch_add(1)) < m;) train_sub(j);
    });
  }
  for (auto& th : pool) th.join();
}

void PQ::encode(const float* x, uint8_t* code) const {
  const auto& K = simd::active();
  for (size_t j = 0; j < m_; ++j) {
    const float* xs = x + j * dsub_;
    const float* cents = centroids_.data() + j * kSub * dsub_;
    float best = std::numeric_limits<float>::max();
    size_t bi = 0;
    for (size_t c = 0; c < kSub; ++c) {
      const float d = K.l2sq(xs, cents + c * dsub_, dsub_);
      if (d < best) {
        best = d;
        bi = c;
      }
    }
    code[j] = uint8_t(bi);
  }
}

void PQ::decode(const uint8_t* code, float* x) const {
  for (size_t j = 0; j < m_; ++j) {
    const float* c = centroids_.data() + (j * kSub + code[j]) * dsub_;
    std::memcpy(x + j * dsub_, c, dsub_ * sizeof(float));
  }
}

void PQ::compute_table(const float* q, bool use_dot, float* table) const {
  const auto& K = simd::active();
  for (size_t j = 0; j < m_; ++j) {
    const float* qs = q + j * dsub_;
    const float* cents = centroids_.data() + j * kSub * dsub_;
    float* t = table + j * kSub;
    if (use_dot) {
      for (size_t c = 0; c < kSub; ++c) t[c] = K.dot(qs, cents + c * dsub_, dsub_);
    } else {
      for (size_t c = 0; c < kSub; ++c) t[c] = K.l2sq(qs, cents + c * dsub_, dsub_);
    }
  }
}

float PQ::adc(const float* table, const uint8_t* code, size_t m) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t j = 0;
  for (; j + 4 <= m; j += 4) {
    s0 += table[(j + 0) * kSub + code[j + 0]];
    s1 += table[(j + 1) * kSub + code[j + 1]];
    s2 += table[(j + 2) * kSub + code[j + 2]];
    s3 += table[(j + 3) * kSub + code[j + 3]];
  }
  for (; j < m; ++j) s0 += table[j * kSub + code[j]];
  return (s0 + s1) + (s2 + s3);
}

std::string PQ::serialize() const {
  std::string s;
  put_u32(s, kPqMagic);
  put_u32(s, uint32_t(dim_));
  put_u32(s, uint32_t(m_));
  put_floats(s, centroids_);
  return s;
}

void PQ::deserialize(const void* data, size_t n) {
  Reader r{static_cast<const uint8_t*>(data), n};
  if (r.u32() != kPqMagic) throw Error("veclite: bad PQ blob");
  dim_ = r.u32();
  m_ = r.u32();
  if (dim_ == 0 || m_ == 0 || dim_ % m_ != 0) throw Error("veclite: bad PQ blob");
  dsub_ = dim_ / m_;
  r.floats(centroids_, size_t(m_) * kSub * dsub_);
  for (float f : centroids_)
    if (!std::isfinite(f)) throw Error("veclite: corrupt PQ codebook");
}

}  // namespace veclite
