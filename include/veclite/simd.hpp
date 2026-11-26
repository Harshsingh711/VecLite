// Distance kernels with runtime CPU dispatch (AVX2+FMA, NEON, scalar).
#pragma once

#include <cstddef>
#include <cstdint>

namespace veclite::simd {

struct Kernels {
  const char* name;
  // sum_i (a[i] - b[i])^2
  float (*l2sq)(const float* a, const float* b, size_t d);
  // sum_i a[i] * b[i]
  float (*dot)(const float* a, const float* b, size_t d);
  // SQ8 asymmetric L2: sum_i (qp[i] - scale[i] * c[i])^2, where qp = q - vmin.
  float (*sq8_l2sq)(const float* qp, const float* scale, const uint8_t* c, size_t d);
  // SQ8 asymmetric dot: sum_i qs[i] * c[i], where qs = q * scale.
  float (*sq8_dot)(const float* qs, const uint8_t* c, size_t d);
};

// Best kernels supported by this CPU. Set the environment variable
// VECLITE_FORCE_SCALAR=1 to force the portable scalar kernels.
const Kernels& active();
const Kernels& scalar();
// Returns nullptr when not compiled in or not supported by the CPU.
const Kernels* avx2();
const Kernels* neon();

}  // namespace veclite::simd
