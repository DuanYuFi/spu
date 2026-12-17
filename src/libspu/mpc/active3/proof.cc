// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#include "libspu/mpc/active3/proof.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#if defined(__x86_64__)
#include <wmmintrin.h>
#endif
#include "yacl/crypto/rand/rand.h"
#include "yacl/crypto/tools/prg.h"
#include "yacl/utils/parallel.h"

namespace spu::mpc::active3 {
namespace {
using Seed = uint128_t;
using Seeds = std::array<Seed, 3>;
enum Role { P = 0, U = 1, V = 2 };
using Link = yacl::link::Context;

// GF(2^64), x^64+x^4+x^3+x+1. The online AND equation embeds
// bit-for-bit, including the XOR of the two zero masks.
struct F {
  Word a = 0;
  friend F operator+(F x, F y) { return {x.a ^ y.a}; }
  friend F operator-(F x, F y) { return x + y; }
  friend bool operator==(F x, F y) { return x.a == y.a; }
#if defined(__x86_64__)
  __attribute__((target("pclmul,sse2"))) friend F operator*(F x, F y) {
    auto p =
        _mm_clmulepi64_si128(_mm_cvtsi64_si128(x.a), _mm_cvtsi64_si128(y.a), 0);
    auto k = _mm_cvtsi64_si128(27);
    auto t = _mm_clmulepi64_si128(p, k, 1);
    auto u = _mm_clmulepi64_si128(t, k, 1);
    return {Word(_mm_cvtsi128_si64(_mm_xor_si128(p, _mm_xor_si128(t, u))))};
  }
#else
  friend F operator*(F x, F y) {
    Word z = 0;
    for (int i = 0; i < 64; i++) {
      z ^= (0 - (y.a & 1)) & x.a;
      x.a = (x.a << 1) ^ ((0 - (x.a >> 63)) & 27);
      y.a >>= 1;
    }
    return {z};
  }
#endif
};

template <class T>
void send(Link& l, size_t dst, const std::vector<T>& a) {
  l.SendAsync(dst, yacl::ByteContainerView(a.data(), a.size() * sizeof(T)),
              "active3.proof");
}
template <class T>
std::vector<T> receive(Link& l, size_t src, size_t n) {
  auto b = l.Recv(src, "active3.proof");
  SPU_ENFORCE(b.size() == int64_t(n * sizeof(T)), "invalid proof length");
  std::vector<T> a(n);
  if (n) std::memcpy(a.data(), b.data(), n * sizeof(T));
  return a;
}

// Each verifier samples after receiving its share of a proof. A rushing
// prover must fix BOTH shares before learning the XOR. Each party is U
// for its successor and V for its predecessor.
Seeds coins(Link& l) {
  std::vector<Seed> a{yacl::crypto::SecureRandSeed(),
                      yacl::crypto::SecureRandSeed()};
  send(l, l.NextRank(), a);
  send(l, l.PrevRank(), a);
  auto n = receive<Seed>(l, l.NextRank(), 2);
  auto p = receive<Seed>(l, l.PrevRank(), 2);
  return {p[0] ^ n[1], a[0] ^ p[1], a[1] ^ n[0]};
}

template <class T>
struct Argument {
  std::vector<T> x, y;  // P keeps both, U only x, V only y
  T claim{};
};
template <class T>
using Triple = std::array<Argument<T>, 3>;

Triple<Wide> arithmetic(const std::vector<Gate>& gates, const Seeds& seeds) {
  size_t count = 0, terms = 0;
  for (auto& g : gates)
    if (!g.bits) {
      count += g.inner ? g.rows + g.cols : g.x.size();
      terms += 2 * (g.inner ? g.inner : g.x.size());
    }
  Triple<Wide> ret;
  auto build = [&](int64_t begin, int64_t end) {
    for (int r = begin; r < end; r++) {
      auto& a = ret[r];
      const bool left = r != V, right = r != U;
      const size_t u = r == U ? 1 : 0, v = r == V ? 0 : 1;
      if (left) a.x.reserve(terms + 4);
      if (right) a.y.reserve(terms + 4);
      auto w = yacl::crypto::PrgAesCtr<Wide>(seeds[r], count);
      size_t t = 0;
      for (auto& g : gates) {
        if (g.bits) continue;
        auto output = [&](size_t j) {
          Wide z{};
          if (left) z = g.lifted[j][u] - g.masks[j][u];
          if (right) z = z + g.masks[j][v];
          return z;
        };
        if (!g.inner) {
          for (size_t j = 0; j < g.x.size(); j++) {
            auto weight = w[t++];
            Wide z = output(j);
            if (left) {
              a.x.push_back(weight * g.x[j][u]);
              a.x.push_back(weight * g.y[j][u]);
              z = z - Wide::mul64(g.x[j][u], g.y[j][u]);
            }
            if (right) {
              a.y.push_back(Wide{g.y[j][v]});
              a.y.push_back(Wide{g.x[j][v]});
            }
            a.claim = a.claim + weight * z;
          }
          continue;
        }
        // Bilinear Freivalds projection r^T (Z-R) s. Do not truncate
        // projections to 64 bits: a high-bit error must survive batching.
        auto row = w.data() + t;
        auto col = row + g.rows;
        t += g.rows + g.cols;
        for (size_t i = 0; i < g.rows; i++) {
          Wide z{};
          for (size_t j = 0; j < g.cols; j++)
            z = z + col[j] * output(i * g.cols + j);
          a.claim = a.claim + row[i] * z;
        }
        for (size_t h = 0; h < g.inner; h++) {
          Wide xl{}, xr{}, yl{}, yr{};
          for (size_t i = 0; i < g.rows; i++) {
            auto& x = g.x[i * g.inner + h];
            if (left) xl = xl + row[i] * x[u];
            if (right) xr = xr + row[i] * x[v];
          }
          for (size_t j = 0; j < g.cols; j++) {
            auto& y = g.y[h * g.cols + j];
            if (left) yl = yl + col[j] * y[u];
            if (right) yr = yr + col[j] * y[v];
          }
          if (left) {
            a.x.push_back(xl);
            a.x.push_back(yl);
            a.claim = a.claim - xl * yl;
          }
          if (right) {
            a.y.push_back(yr);
            a.y.push_back(xr);
          }
        }
      }
    }
  };
  if (terms + count >= 8192)
    yacl::parallel_for(0, 3, 1, build);
  else
    build(0, 3);
  return ret;
}

Triple<F> binary(const std::vector<Gate>& gates, const Seeds& seeds) {
  size_t bits = 0;
  for (auto& g : gates) bits += g.bits * g.x.size();
  Triple<F> ret;
  for (int r = 0; r < 3; r++) {
    auto& a = ret[r];
    const bool left = r != V, right = r != U;
    const size_t u = r == U ? 1 : 0, v = r == V ? 0 : 1;
    if (left) a.x.reserve(2 * bits + 4);
    if (right) a.y.reserve(2 * bits + 4);
    auto weights = yacl::crypto::PrgAesCtr<Word>(seeds[r], bits);
    size_t t = 0;
    for (auto& g : gates)
      if (g.bits) {
        for (size_t j = 0; j < g.x.size(); j++) {
          Word z =
              left ? (g.z[j][u] ^ g.rho[j][u] ^ (g.x[j][u] & g.y[j][u])) : 0;
          if (right) z ^= g.rho[j][v];
          for (size_t k = 0; k < g.bits; k++) {
            Word w = weights[t++];
            if (left) {
              a.x.push_back({w & (0 - ((g.x[j][u] >> k) & 1))});
              a.x.push_back({w & (0 - ((g.y[j][u] >> k) & 1))});
            }
            if (right) {
              a.y.push_back({(g.y[j][v] >> k) & 1});
              a.y.push_back({(g.x[j][v] >> k) & 1});
            }
            a.claim.a ^= w & (0 - ((z >> k) & 1));
          }
        }
      }
  }
  return ret;
}

template <class T>
T dot(const T* x, const T* y, size_t n) {
  T z{};
  for (size_t i = 0; i < n; i++) z = z + x[i] * y[i];
  return z;
}

template <class T>
void fold(std::vector<T>& x, const T* r, size_t q, size_t m) {
  yacl::parallel_for(0, m, 4096, [&](int64_t begin, int64_t end) {
    for (size_t j = begin; j < size_t(end); j++) {
      T z{};
      for (size_t i = 0; i < q; i++) z = z + r[i] * x[i * m + j];
      x[j] = z;
    }
  });
  x.resize(m);
}

// A prover secret-shares the full matrix of pairwise row products.
// Its trace is the old claim. A fresh bilinear projection makes a
// shorter claim. In the final round an extra row masks both openings.
template <class T>
bool verify(Link& l, Triple<T> a, Seeds seeds,
            std::array<std::vector<T>, 3> residual = {},
            std::array<std::vector<Seed>, 3> history = {}) {
  for (;;) {
    size_t n = a[P].x.size();
    size_t q = std::min<size_t>(4, n);
    SPU_ENFORCE(q > 0);
    size_t m = (n + q - 1) / q;
    bool last = m <= 64;
    size_t d = q + size_t(last);
    for (size_t r = 0; r < 3; r++) {
      history[r].push_back(seeds[r]);
      if (r != V) a[r].x.resize(m * d);
      if (r != U) a[r].y.resize(m * d);
    }
    size_t len = d * d + (last ? m : 0);
    auto first =
        yacl::crypto::PrgAesCtr<T>(yacl::crypto::SecureRandSeed(), len);
    std::vector<T> second(len);
    if (last) {
      auto mask =
          yacl::crypto::PrgAesCtr<T>(yacl::crypto::SecureRandSeed(), 2 * m);
      std::copy_n(mask.data(), m, a[P].x.data() + q * m);
      std::copy_n(mask.data() + m, m, a[P].y.data() + q * m);
      std::copy_n(mask.data(), m, first.data() + d * d);
      std::copy_n(mask.data() + m, m, second.data() + d * d);
    }
    // Cells are independent. Only the calling thread uses the link.
    auto cells = [&](int64_t begin, int64_t end) {
      for (size_t cell = begin; cell < size_t(end); cell++) {
        second[cell] = dot(a[P].x.data() + (cell / d) * m,
                           a[P].y.data() + (cell % d) * m, m) -
                       first[cell];
      }
    };
    if (m >= 2048)
      yacl::parallel_for(0, d * d, 1, cells);
    else
      cells(0, d * d);
    send(l, l.PrevRank(), first);
    send(l, l.NextRank(), second);
    auto u = receive<T>(l, l.NextRank(), len);
    auto v = receive<T>(l, l.PrevRank(), len);
    if (last) {
      std::copy_n(u.data() + d * d, m, a[U].x.data() + q * m);
      std::copy_n(v.data() + d * d, m, a[V].y.data() + q * m);
    }
    seeds = coins(l);
    for (size_t r = 0; r < 3; r++) {
      auto w = yacl::crypto::PrgAesCtr<T>(seeds[r], 2 * d);
      if (last) {
        w[q] = T{1};
        w[d + q] = T{1};
      }
      if (r != V) fold(a[r].x, w.data(), d, m);
      if (r != U) fold(a[r].y, w.data() + d, d, m);
      if (r == P) continue;
      auto& h = r == U ? u : v;
      T err = a[r].claim;
      for (size_t i = 0; i < q; i++) err = err - h[i * d + i];
      residual[r].push_back(err);
      T z{};
      for (size_t i = 0; i < d; i++)
        for (size_t j = 0; j < d; j++) z = z + w[i] * w[d + j] * h[i * d + j];
      a[r].claim = z;
    }
    if (last) break;
  }

  // A malicious verifier could equivocate on its seed. The honest
  // verifier checks with the prover before releasing any residuals.
  for (size_t r = 0; r < 3; r++) history[r].push_back(seeds[r]);
  send(l, l.PrevRank(), history[P]);
  send(l, l.NextRank(), history[P]);
  SPU_ENFORCE(
      receive<Seed>(l, l.NextRank(), history[U].size()) == history[U] &&
          receive<Seed>(l, l.PrevRank(), history[V].size()) == history[V],
      "active3 challenge mismatch");
  bool ok = true;
  for (int r : {U, V}) {
    auto& h = residual[r];
    h.push_back(a[r].claim);
    auto& x = r == U ? a[r].x : a[r].y;
    h.insert(h.end(), x.begin(), x.end());
    send(l, r == U ? l.PrevRank() : l.NextRank(), h);
  }
  for (int r : {U, V}) {
    auto& h = residual[r];
    auto other = receive<T>(l, r == U ? l.PrevRank() : l.NextRank(), h.size());
    size_t m = a[P].x.size(), offset = h.size() - m;
    for (size_t j = 0; j + 1 < offset; j++) ok &= (h[j] + other[j] == T{});
    ok &= (h[offset - 1] + other[offset - 1] ==
           dot(h.data() + offset, other.data() + offset, m));
  }
  return ok;
}
// For the first binary reduction, arrange consecutive gates in columns
// of 16 bits. Independent row and column weights define a bilinear check.
// The remaining proof is identical to verify(), including terminal masking.
struct Packed {
  static constexpr size_t rows = 16;
  using Column = std::array<uint16_t, 6>;
  std::vector<Column> values;
  explicit Packed(const std::vector<Gate>& gates, size_t bits)
      : values((bits + rows - 1) / rows) {
    size_t offset = 0;
    for (const auto& g : gates) {
      if (!g.bits) continue;
      Word keep = ~Word(0) >> (64 - g.bits);
      for (size_t i = 0; i < g.x.size(); ++i) {
        Word fields[] = {g.x[i][0],
                         g.y[i][0],
                         g.x[i][1],
                         g.y[i][1],
                         g.z[i][1] ^ g.rho[i][1] ^ (g.x[i][1] & g.y[i][1]),
                         g.rho[i][0]};
        for (size_t k = 0; k < 6; ++k) {
          auto v = Wide::D(fields[k] & keep) << (offset % rows);
          for (size_t j = offset / rows; j * rows < offset + g.bits; ++j) {
            values[j][k] |= uint16_t(v);
            v >>= rows;
          }
        }
        offset += g.bits;
      }
    }
  }

  // Group column weights by the two 4-bit operands. Expanding the 256
  // buckets after the scan computes 16 row-pair dot products per tile.
  std::vector<F> matrix(const std::vector<F>& weights) const {
    std::vector<F> h(rows * rows);
    constexpr size_t tiles = rows / 4;
    std::array<std::array<Word, 256>, tiles * tiles> sums{};
    for (size_t k = 0; k < values.size(); k++) {
      const auto& c = values[k];
      Word w = weights[rows + k].a;
      for (size_t i = 0; i < tiles; i++) {
        unsigned x = ((c[0] >> (4 * i)) & 15) << 4;
        unsigned y = ((c[1] >> (4 * i)) & 15) << 4;
        for (size_t j = 0; j < tiles; j++) {
          auto& table = sums[i * tiles + j];
          table[x | ((c[3] >> (4 * j)) & 15)] ^= w;
          table[y | ((c[2] >> (4 * j)) & 15)] ^= w;
        }
      }
    }
    for (size_t i = 0; i < rows; i++)
      for (size_t j = 0; j < rows; j++) {
        auto& table = sums[(i / 4) * tiles + j / 4];
        Word z = 0;
        for (size_t p = 0; p < 256; p++)
          if ((p & (16 << (i % 4))) && (p & (1 << (j % 4)))) z ^= table[p];
        h[rows * i + j] = weights[i] * F{z};
      }
    return h;
  }

  // Tabulate the two byte halves of a 16-term linear combination.
  struct Lookup {
    F table[2][256]{};
    explicit Lookup(const F* w) {
      for (size_t i = 0; i < 2; i++)
        for (size_t j = 1; j < 256; j++)
          table[i][j] =
              table[i][j & (j - 1)] + w[i * 8 + __builtin_ctz(unsigned(j))];
    }
    F operator()(uint16_t x) const {
      return table[0][x & 255] + table[1][x >> 8];
    }
  };

  void reduce(Argument<F>& a, int role, const std::vector<F>& w,
              const std::vector<F>& r) const {
    std::array<F, rows> coeff;
    for (size_t i = 0; i < rows; i++) coeff[i] = r[i] * w[i];
    Lookup left(coeff.data()), right(r.data() + rows), claim(w.data());
    size_t n = values.size();
    if (role != V) {
      a.x.reserve(2 * n + 4);
      a.x.resize(2 * n);
    }
    if (role != U) {
      a.y.reserve(2 * n + 4);
      a.y.resize(2 * n);
    }
    for (size_t k = 0; k < n; k++) {
      auto& c = values[k];
      auto scale = w[rows + k];
      if (role != V) {
        size_t off = role == U ? 2 : 0;
        a.x[2 * k] = scale * left(c[off]);
        a.x[2 * k + 1] = scale * left(c[off + 1]);
      }
      if (role != U) {
        size_t off = role == V ? 0 : 2;
        a.y[2 * k] = right(c[off + 1]);
        a.y[2 * k + 1] = right(c[off]);
      }
      if (role != P) a.claim = a.claim + scale * claim(c[role == U ? 4 : 5]);
    }
  }
};

bool verifyBinary(Link& l, const std::vector<Gate>& gates) {
  auto seed = coins(l);
  size_t bits = 0;
  for (auto& g : gates) bits += g.bits * g.x.size();
  if (bits < 8192) return verify(l, binary(gates, seed), seed);

  Packed packed(gates, bits);
  constexpr size_t q = Packed::rows;
  std::array<std::vector<F>, 3> weights;
  for (int i = 0; i < 3; i++)
    weights[i] = yacl::crypto::PrgAesCtr<F>(seed[i], q + packed.values.size());
  auto h = packed.matrix(weights[P]);
  auto u = yacl::crypto::PrgAesCtr<F>(yacl::crypto::SecureRandSeed(), q * q);
  for (size_t i = 0; i < h.size(); i++) h[i] = h[i] - u[i];
  send(l, l.PrevRank(), u);
  send(l, l.NextRank(), h);
  u = receive<F>(l, l.NextRank(), q * q);
  auto v = receive<F>(l, l.PrevRank(), q * q);
  auto next = coins(l);
  Triple<F> a;
  std::array<std::vector<F>, 3> residual;
  std::array<std::vector<Seed>, 3> history;
  for (int i = 0; i < 3; i++) {
    history[i].push_back(seed[i]);
    auto r = yacl::crypto::PrgAesCtr<F>(next[i], 2 * q);
    packed.reduce(a[i], i, weights[i], r);
    if (i == P) continue;
    auto& proof = i == U ? u : v;
    F err = a[i].claim;
    F z{};
    for (size_t j = 0; j < q; j++) {
      err = err - proof[j * q + j];
      z = z + r[j] * dot(proof.data() + j * q, r.data() + q, q);
    }
    residual[i].push_back(err);
    a[i].claim = z;
  }
  return verify(l, std::move(a), next, std::move(residual), std::move(history));
}

}  // namespace

void Audit::check() {
  bool has_a = false, has_b = false;
  for (auto& g : gates) {
    has_a |= !g.bits;
    has_b |= g.bits != 0;
  }
  bool ok = true;
  if (has_a) {
    auto seed = coins(*link);
    ok &= verify(*link, arithmetic(gates, seed), seed);
  }
  if (has_b) {
    ok &= verifyBinary(*link, gates);
  }
  std::vector<Word> status{Word(ok)};
  send(*link, link->PrevRank(), status);
  send(*link, link->NextRank(), status);
  auto prev = receive<Word>(*link, link->PrevRank(), 1);
  auto next = receive<Word>(*link, link->NextRank(), 1);
  SPU_ENFORCE(ok && prev == status && next == status,
              "active3 product check failed");
  gates.clear();
  bytes = 0;
}
}  // namespace spu::mpc::active3
