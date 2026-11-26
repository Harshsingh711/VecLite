// Picks the fastest kernel table once, at first use.
#include <cstdlib>
#include <cstring>

#include "veclite/simd.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace veclite::simd {

#if defined(VECLITE_HAVE_AVX2)
const Kernels& avx2_table();
#endif
#if defined(VECLITE_HAVE_NEON)
const Kernels& neon_table();
#endif

namespace {

bool cpu_has_avx2_fma() {
#if defined(VECLITE_HAVE_AVX2)
#if defined(_MSC_VER)
  int info[4];
  __cpuid(info, 0);
  if (info[0] < 7) return false;
  __cpuid(info, 1);
  const bool osxsave = (info[2] & (1 << 27)) != 0;
  const bool avx = (info[2] & (1 << 28)) != 0;
  const bool fma = (info[2] & (1 << 12)) != 0;
  if (!(osxsave && avx && fma)) return false;
  const unsigned long long xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6) != 0x6) return false;  // OS saves XMM and YMM state
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 5)) != 0;  // AVX2
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
#else
  return false;
#endif
}

bool force_scalar() {
  const char* v = std::getenv("VECLITE_FORCE_SCALAR");
  return v && *v && std::strcmp(v, "0") != 0;
}

const Kernels& pick() {
  if (force_scalar()) return scalar();
  if (const Kernels* k = avx2()) return *k;
  if (const Kernels* k = neon()) return *k;
  return scalar();
}

}  // namespace

const Kernels* avx2() {
#if defined(VECLITE_HAVE_AVX2)
  static const bool ok = cpu_has_avx2_fma();
  return ok ? &avx2_table() : nullptr;
#else
  return nullptr;
#endif
}

const Kernels* neon() {
#if defined(VECLITE_HAVE_NEON)
  return &neon_table();  // NEON is mandatory on AArch64.
#else
  return nullptr;
#endif
}

const Kernels& active() {
  static const Kernels& k = pick();
  return k;
}

}  // namespace veclite::simd
