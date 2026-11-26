// Portable scalar kernels. Four accumulators let the compiler pipeline the
// loop and keep results close to the SIMD versions.
#include "veclite/simd.hpp"

namespace veclite::simd {
namespace {

float l2sq_scalar(const float* a, const float* b, size_t d) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t i = 0;
  for (; i + 4 <= d; i += 4) {
    const float t0 = a[i] - b[i], t1 = a[i + 1] - b[i + 1];
    const float t2 = a[i + 2] - b[i + 2], t3 = a[i + 3] - b[i + 3];
    s0 += t0 * t0; s1 += t1 * t1; s2 += t2 * t2; s3 += t3 * t3;
  }
  for (; i < d; ++i) {
    const float t = a[i] - b[i];
    s0 += t * t;
  }
  return (s0 + s1) + (s2 + s3);
}

float dot_scalar(const float* a, const float* b, size_t d) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t i = 0;
  for (; i + 4 <= d; i += 4) {
    s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
  }
  for (; i < d; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

float sq8_l2sq_scalar(const float* qp, const float* scale, const uint8_t* c, size_t d) {
  float s0 = 0, s1 = 0;
  size_t i = 0;
  for (; i + 2 <= d; i += 2) {
    const float t0 = qp[i] - scale[i] * c[i];
    const float t1 = qp[i + 1] - scale[i + 1] * c[i + 1];
    s0 += t0 * t0; s1 += t1 * t1;
  }
  for (; i < d; ++i) {
    const float t = qp[i] - scale[i] * c[i];
    s0 += t * t;
  }
  return s0 + s1;
}

float sq8_dot_scalar(const float* qs, const uint8_t* c, size_t d) {
  float s0 = 0, s1 = 0;
  size_t i = 0;
  for (; i + 2 <= d; i += 2) {
    s0 += qs[i] * c[i];
    s1 += qs[i + 1] * c[i + 1];
  }
  for (; i < d; ++i) s0 += qs[i] * c[i];
  return s0 + s1;
}

const Kernels kScalar = {"scalar", l2sq_scalar, dot_scalar, sq8_l2sq_scalar, sq8_dot_scalar};

}  // namespace

const Kernels& scalar() { return kScalar; }

}  // namespace veclite::simd
