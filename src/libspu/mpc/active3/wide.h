// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#pragma once

#include <cstdint>

namespace spu::mpc::active3 {
// Only the low limb enters SPU. The remaining limbs keep random projection
// errors from disappearing into the 2-adic zero divisors of the base ring.
struct Wide {
  using D = unsigned __int128;
  uint64_t a = 0, b = 0, c = 0, d = 0;
  static Wide mul64(uint64_t x, uint64_t y) {
    D t = D(x) * y;
    return {uint64_t(t), uint64_t(t >> 64), 0, 0};
  }
  friend bool operator==(Wide x, Wide y) {
    return x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d;
  }
  friend Wide operator+(Wide x, Wide y) {
    D p = D(x.a) + y.a;
    D q = D(x.b) + y.b + (p >> 64);
    D r = D(x.c) + y.c + (q >> 64);
    return {uint64_t(p), uint64_t(q), uint64_t(r),
            x.d + y.d + uint64_t(r >> 64)};
  }
  friend Wide operator-(Wide x, Wide y) {
    return x + Wide{~y.a, ~y.b, ~y.c, ~y.d} + Wide{1};
  }
  friend Wide operator*(Wide x, uint64_t v) {
    D p = D(x.a) * v;
    D q = D(x.b) * v + (p >> 64);
    D r = D(x.c) * v + (q >> 64);
    return {uint64_t(p), uint64_t(q), uint64_t(r), x.d * v + uint64_t(r >> 64)};
  }
  friend Wide operator*(Wide x, Wide y) {
    return x * y.a + Wide{0, x.a, x.b, x.c} * y.b + Wide{0, 0, x.a, x.b} * y.c +
           Wide{0, 0, 0, x.a * y.d};
  }
};
static_assert(sizeof(Wide) == 32);
}  // namespace spu::mpc::active3
