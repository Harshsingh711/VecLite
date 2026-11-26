// NEON kernels for arm64 (Apple Silicon, Graviton, Raspberry Pi 4+).
#include "veclite/simd.hpp"

#if defined(VECLITE_HAVE_NEON)
#include <arm_neon.h>

namespace veclite::simd {
namespace {

inline float32x4_t load_u8x4(const uint8_t* p) {
  // Widen 4 bytes -> 4 x u32 -> 4 x f32.
  const uint8x8_t b = vcreate_u8(uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 |
                                 uint64_t(p[3]) << 24);
  const uint16x4_t h = vget_low_u16(vmovl_u8(b));
  return vcvtq_f32_u32(vmovl_u16(h));
}

float l2sq_neon(const float* a, const float* b, size_t d) {
  float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 8 <= d; i += 8) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s0 = vfmaq_f32(s0, d0, d0);
    s1 = vfmaq_f32(s1, d1, d1);
  }
  for (; i + 4 <= d; i += 4) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    s0 = vfmaq_f32(s0, d0, d0);
  }
  float r = vaddvq_f32(vaddq_f32(s0, s1));
  for (; i < d; ++i) {
    const float t = a[i] - b[i];
    r += t * t;
  }
  return r;
}

float dot_neon(const float* a, const float* b, size_t d) {
  float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 8 <= d; i += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  for (; i + 4 <= d; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
  float r = vaddvq_f32(vaddq_f32(s0, s1));
  for (; i < d; ++i) r += a[i] * b[i];
  return r;
}

float sq8_l2sq_neon(const float* qp, const float* scale, const uint8_t* c, size_t d) {
  float32x4_t s0 = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= d; i += 4) {
    const float32x4_t x = vmulq_f32(vld1q_f32(scale + i), load_u8x4(c + i));
    const float32x4_t t = vsubq_f32(vld1q_f32(qp + i), x);
    s0 = vfmaq_f32(s0, t, t);
  }
  float r = vaddvq_f32(s0);
  for (; i < d; ++i) {
    const float t = qp[i] - scale[i] * c[i];
    r += t * t;
  }
  return r;
}

float sq8_dot_neon(const float* qs, const uint8_t* c, size_t d) {
  float32x4_t s0 = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= d; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(qs + i), load_u8x4(c + i));
  float r = vaddvq_f32(s0);
  for (; i < d; ++i) r += qs[i] * c[i];
  return r;
}

const Kernels kNeon = {"neon", l2sq_neon, dot_neon, sq8_l2sq_neon, sq8_dot_neon};

}  // namespace

const Kernels& neon_table() { return kNeon; }

}  // namespace veclite::simd
#endif
