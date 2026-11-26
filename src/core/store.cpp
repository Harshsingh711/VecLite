#include "veclite/store.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace veclite {

VectorStore::VectorStore(size_t dim, Metric metric, Quant quant, size_t pq_m)
    : dim_(dim), metric_(metric), quant_(quant), pq_m_(pq_m), k_(simd::active()) {
  if (dim == 0) throw Error("veclite: dimension must be positive");
  if (quant == Quant::PQ && (pq_m == 0 || dim % pq_m != 0))
    throw Error("veclite: pq_m must divide the vector dimension");
}

size_t VectorStore::code_size() const {
  if (!quantized_) return dim_ * sizeof(float);
  return quant_ == Quant::SQ8 ? sq8_.code_size() : pq_.code_size();
}

size_t VectorStore::memory_bytes() const {
  return f32_.capacity() * sizeof(float) + codes_.capacity();
}

void VectorStore::resize(size_t n) {
  n_ = n;
  if (quantized_)
    codes_.resize(n * code_size());
  else
    f32_.resize(n * dim_);
}

void VectorStore::set(NodeId id, const float* x) {
  if (!quantized_) {
    std::memcpy(f32_.data() + size_t(id) * dim_, x, dim_ * sizeof(float));
  } else if (quant_ == Quant::SQ8) {
    sq8_.encode(x, codes_.data() + size_t(id) * code_size());
  } else {
    pq_.encode(x, codes_.data() + size_t(id) * code_size());
  }
}

void VectorStore::set_raw(NodeId id, const void* bytes, size_t nbytes) {
  if (nbytes != code_size()) throw Error("veclite: stored vector has the wrong size");
  if (!quantized_)
    std::memcpy(f32_.data() + size_t(id) * dim_, bytes, nbytes);
  else
    std::memcpy(codes_.data() + size_t(id) * nbytes, bytes, nbytes);
}

const uint8_t* VectorStore::raw(NodeId id) const {
  if (!quantized_) return reinterpret_cast<const uint8_t*>(f32_.data() + size_t(id) * dim_);
  return codes_.data() + size_t(id) * code_size();
}

void VectorStore::train(const float* sample, size_t n, int threads, uint64_t seed) {
  if (quant_ == Quant::None || quantized_) return;
  if (quant_ == Quant::SQ8)
    sq8_.train(sample, n, dim_);
  else
    pq_.train(sample, n, dim_, pq_m_, 20, seed, threads);
  // Convert existing float vectors to codes.
  std::vector<float> old;
  old.swap(f32_);
  quantized_ = true;
  codes_.assign(n_ * code_size(), 0);
  // Encode existing vectors in parallel (slots are independent).
  const size_t nt = std::max<size_t>(1, std::min<size_t>(size_t(std::max(threads, 1)), n_ / 1024 + 1));
  std::vector<std::thread> pool;
  for (size_t t = 0; t < nt; ++t) {
    pool.emplace_back([&, t] {
      for (size_t i = t; i < n_; i += nt) set(NodeId(i), old.data() + i * dim_);
    });
  }
  for (auto& th : pool) th.join();
}

std::string VectorStore::serialize_quantizer() const {
  if (!quantized_) return {};
  return quant_ == Quant::SQ8 ? sq8_.serialize() : pq_.serialize();
}

void VectorStore::load_quantizer(const void* data, size_t n) {
  if (quant_ == Quant::None || n == 0) return;
  if (quant_ == Quant::SQ8) {
    sq8_.deserialize(data, n);
    if (sq8_.dim() != dim_) throw Error("veclite: SQ8 dimension mismatch");
  } else {
    pq_.deserialize(data, n);
    if (pq_.dim() != dim_) throw Error("veclite: PQ dimension mismatch");
  }
  quantized_ = true;
  f32_.clear();
  f32_.shrink_to_fit();
  codes_.assign(n_ * code_size(), 0);
}

void VectorStore::prepare(const float* q, QueryCtx& ctx) const {
  ctx.q.assign(q, q + dim_);
  ctx.bias = 0;
  if (!quantized_) {
    ctx.aux.clear();
    return;
  }
  const bool use_dot = metric_ != Metric::L2;
  if (quant_ == Quant::SQ8) {
    ctx.aux.resize(dim_);
    const float* vmin = sq8_.vmin();
    const float* scale = sq8_.scale();
    if (use_dot) {
      for (size_t i = 0; i < dim_; ++i) {
        ctx.aux[i] = q[i] * scale[i];
        ctx.bias += q[i] * vmin[i];
      }
    } else {
      for (size_t i = 0; i < dim_; ++i) ctx.aux[i] = q[i] - vmin[i];
    }
  } else {
    ctx.aux.resize(pq_.m() * PQ::kSub);
    pq_.compute_table(q, use_dot, ctx.aux.data());
  }
}

float VectorStore::dist(const QueryCtx& ctx, NodeId id) const {
  if (!quantized_) {
    const float* v = f32_.data() + size_t(id) * dim_;
    if (metric_ == Metric::L2) return k_.l2sq(ctx.q.data(), v, dim_);
    return finish_dot(k_.dot(ctx.q.data(), v, dim_));
  }
  const uint8_t* c = raw(id);
  if (quant_ == Quant::SQ8) {
    if (metric_ == Metric::L2) return k_.sq8_l2sq(ctx.aux.data(), sq8_.scale(), c, dim_);
    return finish_dot(ctx.bias + k_.sq8_dot(ctx.aux.data(), c, dim_));
  }
  const float s = PQ::adc(ctx.aux.data(), c, pq_.m());
  return metric_ == Metric::L2 ? s : finish_dot(s);
}

float VectorStore::exact(const float* a, const float* b) const {
  if (metric_ == Metric::L2) return k_.l2sq(a, b, dim_);
  return finish_dot(k_.dot(a, b, dim_));
}

void VectorStore::get(NodeId id, float* out) const {
  if (!quantized_) {
    std::memcpy(out, f32_.data() + size_t(id) * dim_, dim_ * sizeof(float));
  } else if (quant_ == Quant::SQ8) {
    sq8_.decode(raw(id), out);
  } else {
    pq_.decode(raw(id), out);
  }
}

float VectorStore::dist_nodes(NodeId a, NodeId b) const {
  if (!quantized_) return exact(f32_.data() + size_t(a) * dim_, f32_.data() + size_t(b) * dim_);
  thread_local std::vector<float> ba, bb;
  ba.resize(dim_);
  bb.resize(dim_);
  get(a, ba.data());
  get(b, bb.data());
  return exact(ba.data(), bb.data());
}

}  // namespace veclite
