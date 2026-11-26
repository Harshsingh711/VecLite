// AVX2 + FMA kernels. This file is compiled with -mavx2 -mfma (or
// /arch:AVX2) and is only called after a runtime CPU check.
#include "veclite/simd.hpp"

#if defined(VECLITE_HAVE_AVX2)
#include <immintrin.h>

namespace veclite::simd {
namespace {

inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehdup_ps(lo);
  __m128 s = _mm_add_ps(lo, sh);
  sh = _mm_movehl_ps(sh, s);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
}

// Loads 8 uint8 codes and widens them to 8 floats.
inline __m256 load_u8x8(const uint8_t* p) {
  const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
  return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
}

float l2sq_avx2(const float* a, const float* b, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= d; i += 16) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
  }
  for (; i + 8 <= d; i += 8) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
  }
  float r = hsum256(_mm256_add_ps(s0, s1));
  for (; i < d; ++i) {
    const float t = a[i] - b[i];
    r += t * t;
  }
  return r;
}

float dot_avx2(const float* a, const float* b, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= d; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  for (; i + 8 <= d; i += 8) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  }
  float r = hsum256(_mm256_add_ps(s0, s1));
  for (; i < d; ++i) r += a[i] * b[i];
  return r;
}

float sq8_l2sq_avx2(const float* qp, const float* scale, const uint8_t* c, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= d; i += 16) {
    const __m256 x0 = _mm256_mul_ps(_mm256_loadu_ps(scale + i), load_u8x8(c + i));
    const __m256 x1 = _mm256_mul_ps(_mm256_loadu_ps(scale + i + 8), load_u8x8(c + i + 8));
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(qp + i), x0);
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(qp + i + 8), x1);
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
  }
  for (; i + 8 <= d; i += 8) {
    const __m256 x0 = _mm256_mul_ps(_mm256_loadu_ps(scale + i), load_u8x8(c + i));
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(qp + i), x0);
    s0 = _mm256_fmadd_ps(d0, d0, s0);
  }
  float r = hsum256(_mm256_add_ps(s0, s1));
  for (; i < d; ++i) {
    const float t = qp[i] - scale[i] * c[i];
    r += t * t;
  }
  return r;
}

float sq8_dot_avx2(const float* qs, const uint8_t* c, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= d; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + i), load_u8x8(c + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + i + 8), load_u8x8(c + i + 8), s1);
  }
  for (; i + 8 <= d; i += 8) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qs + i), load_u8x8(c + i), s0);
  }
  float r = hsum256(_mm256_add_ps(s0, s1));
  for (; i < d; ++i) r += qs[i] * c[i];
  return r;
}

const Kernels kAvx2 = {"avx2", l2sq_avx2, dot_avx2, sq8_l2sq_avx2, sq8_dot_avx2};

}  // namespace

const Kernels& avx2_table() { return kAvx2; }

}  // namespace veclite::simd
#endif
