// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <wmmintrin.h>
#endif

namespace spu::mpc::active3 {
// Polynomial basis GF(2^128), X^128 + X^7 + X^2 + X + 1.
// Coefficient i is bit i, without the byte/bit reversal of GHASH.
struct F {
  using D = unsigned __int128;
  D a = 0;
  friend F operator+(F x, F y) { return {x.a ^ y.a}; }
  friend F operator-(F x, F y) { return x + y; }
  friend bool operator==(F x, F y) { return x.a == y.a; }

  static F portable(F x, F y) {
    D z = 0;
    for (size_t i = 0; i < 128; ++i) {
      z ^= (0 - (y.a & 1)) & x.a;
      x.a = (x.a << 1) ^ ((0 - (x.a >> 127)) & 0x87);
      y.a >>= 1;
    }
    return {z};
  }
#if defined(__x86_64__)
  // Accumulate unreduced high, low and mixed limbs; reduce once per dot.
  __attribute__((target("pclmul,sse2"))) static F clmul(const F* x, const F* y,
                                                        size_t n,
                                                        size_t stride = 1) {
    __m128i lo = _mm_setzero_si128(), hi = lo, cross = lo;
    for (size_t i = 0; i < n; ++i) {
      __m128i l, r;
      std::memcpy(&l, &x[i].a, 16);
      std::memcpy(&r, &y[i * stride].a, 16);
      lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(l, r, 0));
      hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(l, r, 17));
      cross =
          _mm_xor_si128(cross, _mm_xor_si128(_mm_clmulepi64_si128(l, r, 1),
                                             _mm_clmulepi64_si128(l, r, 16)));
    }
    lo = _mm_xor_si128(lo, _mm_slli_si128(cross, 8));
    hi = _mm_xor_si128(hi, _mm_srli_si128(cross, 8));
    auto k = _mm_cvtsi64_si128(0x87);
    lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(hi, k, 0));
    auto t = _mm_clmulepi64_si128(hi, k, 1);
    lo = _mm_xor_si128(lo, _mm_slli_si128(t, 8));
    lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(t, k, 1));
    F result;
    std::memcpy(&result.a, &lo, 16);
    return result;
  }

  __attribute__((target("pclmul,sse2"))) static void foldClmul(
      F* x, const F* r, size_t rows, size_t stride, size_t begin, size_t end) {
    for (size_t j = begin; j < end; j++) x[j] = clmul(r, x + j, rows, stride);
  }
#endif
  static void fold(F* x, const F* r, size_t rows, size_t stride, size_t begin,
                   size_t end) {
#if defined(__x86_64__)
    if (__builtin_cpu_supports("pclmul"))
      return foldClmul(x, r, rows, stride, begin, end);
#endif
    for (size_t j = begin; j < end; j++) {
      F z{};
      for (size_t i = 0; i < rows; i++)
        z = z + portable(r[i], x[i * stride + j]);
      x[j] = z;
    }
  }

  static F dot(const F* x, const F* y, size_t n) {
#if defined(__x86_64__)
    if (__builtin_cpu_supports("pclmul")) return clmul(x, y, n);
#endif
    F z{};
    for (size_t i = 0; i < n; i++) z = z + portable(x[i], y[i]);
    return z;
  }
  friend F operator*(F x, F y) { return dot(&x, &y, 1); }
};
static_assert(sizeof(F) == 16);
}  // namespace spu::mpc::active3
