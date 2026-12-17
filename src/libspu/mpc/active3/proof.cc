// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#include "libspu/mpc/active3/proof.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "yacl/crypto/rand/rand.h"
#include "yacl/crypto/tools/prg.h"
#include "yacl/utils/parallel.h"

#include "libspu/mpc/active3/field.h"

namespace spu::mpc::active3 {
// k=s=64. Only the upper half is a free correction. In particular, even
// a dishonest prover choosing an arbitrary correction cannot change z mod 2^64.
Word Gate::correction(size_t index) const {
  Ring h = Ring(rho[index][0]) - rho[index][1] - z[index][0];
  const size_t row = inner ? (index / cols) * inner : index;
  const size_t col = inner ? index % cols : index;
  for (size_t j = 0; j < (inner ? inner : 1); ++j) {
    const Pair& a = x[row + j];
    const Pair& b = y[col + j * cols];
    // Extend BEFORE summing. Both the matrix accumulation and the
    // subtraction of the online masks can wrap in the original ring.
    h += Ring(a[0]) * (Ring(b[0]) + b[1]) + Ring(a[1]) * b[0];
  }
  return Word(h >> 64);
}

void Audit::record(Gate g) {
  SPU_ENFORCE(running, "ACTIVE3 requires device execution");
  if (g.terms() > kMaxTerms) {
    // Slice large Hadamard snapshots without adding online messages.
    SPU_ENFORCE(!g.inner, "matrix inner dimension exceeds ACTIVE3 check limit");
    for (size_t i = 0; i < g.x.size(); i += kMaxTerms / 2) {
      size_t end = std::min(g.x.size(), i + kMaxTerms / 2);
      auto part = [&](const Vec& v) {
        return Vec(v.begin() + i, v.begin() + end);
      };
      record(Gate{part(g.x), part(g.y), part(g.z), part(g.rho)});
    }
    return;
  }
  if (terms + g.terms() > kMaxTerms) check();
  terms += g.terms();
  // Public sizes only. The term limit is hard, the memory estimate soft.
  bytes += (g.x.size() + g.y.size()) * sizeof(Pair);
  bytes += g.bits ? g.z.size() * (32 + 20 * g.bits)
                  : g.z.size() * 64 + g.terms() * 160;
  gates.emplace_back(std::move(g));
  if (terms == kMaxTerms || bytes >= (size_t{1} << 29)) check();
}

namespace {
using Seed = uint128_t;
using Seeds = std::array<Seed, 3>;
enum Role { P = 0, U = 1, V = 2 };
using Link = yacl::link::Context;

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
template <size_t Paths = 1>
std::array<Seeds, Paths> challenges(Link& l) {
  std::vector<Seed> a(2 * Paths);
  for (auto& v : a) v = yacl::crypto::SecureRandSeed();
  send(l, l.NextRank(), a);
  send(l, l.PrevRank(), a);
  auto n = receive<Seed>(l, l.NextRank(), a.size());
  auto p = receive<Seed>(l, l.PrevRank(), a.size());
  std::array<Seeds, Paths> result;
  for (size_t j = 0; j < Paths; ++j) {
    const size_t i = 2 * j;
    result[j] = {p[i] ^ n[i + 1], a[i] ^ p[i + 1], a[i + 1] ^ n[i]};
  }
  return result;
}
Seeds coins(Link& l) { return challenges(l)[0]; }

struct Corrections {
  std::vector<Word> u, v;
};

// P locally computes delta. V already shares a fresh t with P via PRSS.
// P sends only delta-t to U. As V for the preceding prover we retain
// self, while as U for the next prover we receive its masked correction.
// Complete the transfer before issuing ANY batch or projection challenge.
Corrections lift(Link& l, PrgState& prg, const std::vector<Gate>& gates) {
  size_t total = 0;
  for (auto& g : gates)
    if (!g.bits) total += g.z.size();
  std::vector<Word> self(total), next(total);
  prg.fillPrssPair(self.data(), next.data(), total,
                   PrgState::GenPrssCtrl::Both);
  size_t pos = 0;
  for (auto& g : gates) {
    if (g.bits) continue;
    auto compute = [&](int64_t begin, int64_t end) {
      for (size_t j = begin; j < size_t(end); ++j)
        next[pos + j] = g.correction(j) - next[pos + j];
    };
    size_t width = std::max<size_t>(1, g.inner);
    if (g.z.size() > 32768 / width)
      yacl::parallel_for(0, g.z.size(), std::max<size_t>(1, 4096 / width),
                         compute);
    else
      compute(0, g.z.size());
    pos += g.z.size();
  }
  send(l, l.PrevRank(), next);
  return {receive<Word>(l, l.NextRank(), total), std::move(self)};
}

template <class T>
struct Argument {
  std::vector<T> x, y;  // P keeps both, U only x, V only y
  T claim{};
};
template <class T>
using Triple = std::array<Argument<T>, 3>;

Triple<Ring> arithmetic(const std::vector<Gate>& gates, const Corrections& hi,
                        const Seeds& seeds) {
  size_t count = 0, terms = 0;
  for (auto& g : gates)
    if (!g.bits) {
      count += g.inner ? g.rows + g.cols : g.x.size();
      terms += g.terms();
    }
  SPU_ENFORCE(terms <= Audit::kMaxTerms, "arithmetic audit too large");
  Triple<Ring> ret;
  auto build = [&](int64_t begin, int64_t end) {
    for (int r = begin; r < end; r++) {
      auto& a = ret[r];
      const bool left = r != V, right = r != U;
      const size_t u = r == U ? 1 : 0, v = r == V ? 0 : 1;
      if (left) a.x.reserve(terms + 7);
      if (right) a.y.reserve(terms + 7);
      auto w = yacl::crypto::PrgAesCtr<Ring>(seeds[r], count);
      size_t t = 0, offset = 0;
      for (auto& g : gates) {
        if (g.bits) continue;
        size_t start = offset;
        offset += g.z.size();
        auto output = [&](size_t j) -> Ring {
          if (r == U)
            return Ring(g.z[j][1]) - g.rho[j][1] +
                   (Ring(hi.u[start + j]) << 64);
          if (r == V) return Ring(g.rho[j][0]) + (Ring(hi.v[start + j]) << 64);
          return 0;  // P proves the cross terms and never supplies the claim.
        };
        if (!g.inner) {
          for (size_t j = 0; j < g.x.size(); j++) {
            auto weight = w[t++];
            if (left) {
              a.x.push_back(weight * g.x[j][u]);
              a.x.push_back(weight * g.y[j][u]);
            }
            if (right) {
              a.y.push_back(Ring{g.y[j][v]});
              a.y.push_back(Ring{g.x[j][v]});
            }
            if (r == U)
              a.claim += weight * (output(j) - Ring(g.x[j][u]) * g.y[j][u]);
            if (r == V) a.claim += weight * output(j);
          }
          continue;
        }
        // Bilinear Freivalds projection r^T (Z-R) s. Do not truncate
        // projections to 64 bits: a high-bit error must survive batching.
        auto row = w.data() + t;
        auto col = row + g.rows;
        t += g.rows + g.cols;
        if (r != P) {
          for (size_t i = 0; i < g.rows; i++) {
            Ring z{};
            for (size_t j = 0; j < g.cols; j++)
              z = z + col[j] * output(i * g.cols + j);
            a.claim = a.claim + row[i] * z;
          }
        }
        for (size_t h = 0; h < g.inner; h++) {
          Ring xl{}, xr{}, yl{}, yr{};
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
            if (r == U) a.claim -= xl * yl;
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
    auto weights = yacl::crypto::PrgAesCtr<F::D>(seeds[r], bits);
    size_t t = 0;
    for (auto& g : gates)
      if (g.bits) {
        for (size_t j = 0; j < g.x.size(); j++) {
          Word z =
              left ? (g.z[j][u] ^ g.rho[j][u] ^ (g.x[j][u] & g.y[j][u])) : 0;
          if (right) z ^= g.rho[j][v];
          for (size_t k = 0; k < g.bits; k++) {
            auto w = weights[t++];
            if (left) {
              a.x.push_back({w & (F::D(0) - ((g.x[j][u] >> k) & 1))});
              a.x.push_back({w & (F::D(0) - ((g.y[j][u] >> k) & 1))});
            }
            if (right) {
              a.y.push_back({(g.y[j][v] >> k) & 1});
              a.y.push_back({(g.x[j][v] >> k) & 1});
            }
            a.claim.a ^= w & (F::D(0) - ((z >> k) & 1));
          }
        }
      }
  }
  return ret;
}

template <class T>
T dot(const T* x, const T* y, size_t n) {
  if constexpr (std::is_same_v<T, F>) return F::dot(x, y, n);
  T z{};
  for (size_t i = 0; i < n; i++) z = z + x[i] * y[i];
  return z;
}

template <class T>
void fold(std::vector<T>& x, const T* r, size_t q, size_t m) {
  yacl::parallel_for(0, m, 4096, [&](int64_t begin, int64_t end) {
    if constexpr (std::is_same_v<T, F>)
      return F::fold(x.data(), r, q, m, begin, end);
    for (size_t j = begin; j < size_t(end); j++) {
      T z{};
      for (size_t i = 0; i < q; i++) z = z + r[i] * x[i * m + j];
      x[j] = z;
    }
  });
  x.resize(m);
}

// Read the large shared input once. Worker j can overwrite the first
// row only after both projections of column j have consumed that row.
void forkFold(std::vector<Ring>& x, std::vector<Ring>& out, const Ring* r,
              const Ring* s, size_t q, size_t m) {
  out.resize(m);
  yacl::parallel_for(0, m, 4096, [&](int64_t begin, int64_t end) {
    for (size_t j = begin; j < size_t(end); ++j) {
      Ring u = 0, v = 0;
      for (size_t i = 0; i < q; ++i) {
        Ring value = x[i * m + j];
        u += r[i] * value;
        v += s[i] * value;
      }
      x[j] = u;
      out[j] = v;
    }
  });
  x.resize(m);
}

// One q-by-q core in the first round, then a core per path. The last
// round appends a column, a row and a private mask vector per path.
// Even a one-round check shares only the core, never the masking data.
struct Layout {
  size_t q, cores, paths, m;
  bool last;
  size_t coreSize() const { return cores * q * q; }
  size_t cells() const { return coreSize() + (last ? paths * (2 * q + 1) : 0); }
  size_t mask(size_t path) const { return cells() + path * m; }
  size_t length() const { return cells() + (last ? paths * m : 0); }
  size_t cell(size_t path, size_t i, size_t j) const {
    if (i < q && j < q) return ((cores == 1 ? 0 : path) * q + i) * q + j;
    return coreSize() + path * (2 * q + 1) + (i == q ? q + j : i);
  }
};

// Arithmetic repeats the recursion from the first H, in lockstep.
// Commit both proof shares (including both mask borders if present)
// before the verifiers contribute to either projection challenge.
template <class T>
bool verify(Link& l, Triple<T> initial, Seeds seeds,
            std::array<std::vector<T>, 3> residual = {},
            std::array<std::vector<Seed>, 3> history = {}) {
  constexpr bool ring = std::is_same_v<T, Ring>;
  constexpr size_t paths = ring ? 2 : 1;
  std::array<Triple<T>, paths> lanes;
  lanes[0] = std::move(initial);
  for (size_t r = 0; r < 3; ++r) history[r].push_back(seeds[r]);

  for (size_t round = 0;; ++round) {
    size_t n = lanes[0][P].x.size();
    size_t q = std::min<size_t>(ring ? 8 : 4, n);
    SPU_ENFORCE(q > 0);
    size_t m = (n + q - 1) / q;
    bool last = m <= 64;
    bool shared = ring && round == 0 && !last;
    if constexpr (ring) {
      // Small one-round proofs need two independent mask borders.
      if (!round && last) lanes[1] = lanes[0];
    }
    size_t d = q + size_t(last);
    Layout layout{q, round ? paths : 1, paths, m, last};
    auto first = yacl::crypto::PrgAesCtr<T>(yacl::crypto::SecureRandSeed(),
                                            layout.length());
    std::vector<T> second(layout.length());
    for (size_t p = 0; p < (shared ? 1 : paths); ++p) {
      auto& a = lanes[p];
      for (size_t r = 0; r < 3; r++) {
        if (r != V) a[r].x.resize(m * d);
        if (r != U) a[r].y.resize(m * d);
      }
      if (last) {
        auto mask =
            yacl::crypto::PrgAesCtr<T>(yacl::crypto::SecureRandSeed(), 2 * m);
        std::copy_n(mask.data(), m, a[P].x.data() + q * m);
        std::copy_n(mask.data() + m, m, a[P].y.data() + q * m);
        std::copy_n(mask.data(), m, first.data() + layout.mask(p));
        std::copy_n(mask.data() + m, m, second.data() + layout.mask(p));
      }
    }
    // Compute the large first product matrix exactly once.
    auto cells = [&](int64_t begin, int64_t end) {
      for (size_t k = begin; k < size_t(end); ++k) {
        size_t p = k / (q * q);
        const auto& a = lanes[p][P];
        second[k] =
            dot(a.x.data() + (k / q % q) * m, a.y.data() + (k % q) * m, m) -
            first[k];
      }
    };
    if (m >= 2048)
      yacl::parallel_for(0, layout.coreSize(), 1, cells);
    else
      cells(0, layout.coreSize());
    if (last) {
      for (size_t p = 0; p < paths; ++p) {
        const auto& a = lanes[p][P];
        auto border = [&](size_t i, size_t j) {
          size_t k = layout.cell(p, i, j);
          second[k] = dot(a.x.data() + i * m, a.y.data() + j * m, m) - first[k];
        };
        for (size_t i = 0; i < q; ++i) border(i, q);
        for (size_t j = 0; j <= q; ++j) border(q, j);
      }
    }
    send(l, l.PrevRank(), first);
    send(l, l.NextRank(), second);
    auto u = receive<T>(l, l.NextRank(), layout.length());
    auto v = receive<T>(l, l.PrevRank(), layout.length());
    auto next = challenges<paths>(l);
    if (last) {
      for (size_t p = 0; p < paths; ++p) {
        std::copy_n(u.data() + layout.mask(p), m, lanes[p][U].x.data() + q * m);
        std::copy_n(v.data() + layout.mask(p), m, lanes[p][V].y.data() + q * m);
      }
    }
    for (size_t r = 0; r < 3; ++r) {
      std::array<std::vector<T>, paths> weights;
      for (size_t p = 0; p < paths; ++p) {
        history[r].push_back(next[p][r]);
        weights[p] = yacl::crypto::PrgAesCtr<T>(next[p][r], 2 * d);
        if (last) {
          weights[p][q] = T{1};
          weights[p][d + q] = T{1};
        }
      }
      if constexpr (ring) {
        if (shared) {
          if (r != V)
            forkFold(lanes[0][r].x, lanes[1][r].x, weights[0].data(),
                     weights[1].data(), q, m);
          if (r != U)
            forkFold(lanes[0][r].y, lanes[1][r].y, weights[0].data() + q,
                     weights[1].data() + q, q, m);
        }
      }
      for (size_t p = 0; p < paths; ++p) {
        auto& a = lanes[p];
        const auto& w = weights[p];
        if (!shared) {
          if (r != V) fold(a[r].x, w.data(), d, m);
          if (r != U) fold(a[r].y, w.data() + d, d, m);
        }
        if (r == P) continue;
        auto& h = r == U ? u : v;
        if (p < layout.cores) {
          T err = a[r].claim;
          for (size_t i = 0; i < q; i++) err = err - h[layout.cell(p, i, i)];
          residual[r].push_back(err);
        }
        T z{};
        for (size_t i = 0; i < d; i++)
          for (size_t j = 0; j < d; j++)
            z = z + w[i] * w[d + j] * h[layout.cell(p, i, j)];
        a[r].claim = z;
      }
    }
    if (last) break;
  }

  // Reject equivocation on either path before releasing any openings.
  send(l, l.PrevRank(), history[P]);
  send(l, l.NextRank(), history[P]);
  auto nh = receive<Seed>(l, l.NextRank(), history[U].size());
  auto ph = receive<Seed>(l, l.PrevRank(), history[V].size());
  SPU_ENFORCE(nh == history[U] && ph == history[V],
              "active3 challenge mismatch");
  bool ok = true;
  const size_t traces = residual[U].size();
  for (int r : {U, V}) {
    auto& h = residual[r];
    for (auto& a : lanes) {
      h.push_back(a[r].claim);
      auto& x = r == U ? a[r].x : a[r].y;
      h.insert(h.end(), x.begin(), x.end());
    }
    send(l, r == U ? l.PrevRank() : l.NextRank(), h);
  }
  for (int r : {U, V}) {
    auto& h = residual[r];
    auto other = receive<T>(l, r == U ? l.PrevRank() : l.NextRank(), h.size());
    for (size_t j = 0; j < traces; j++) ok &= (h[j] + other[j] == T{});
    size_t m = lanes[0][P].x.size();
    for (size_t p = 0; p < paths; ++p) {
      size_t k = traces + p * (m + 1);
      ok &= (h[k] + other[k] == dot(h.data() + k + 1, other.data() + k + 1, m));
    }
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
          auto v = F::D(fields[k] & keep) << (offset % rows);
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
    // A tile owns four rows, including its private 16-KiB table.
    // No two workers update the same output or bucket.
    auto fill = [&](int64_t begin, int64_t end) {
      for (size_t row = begin; row < size_t(end); row++) {
        std::array<std::array<F::D, 256>, tiles> sums{};
        for (size_t k = 0; k < values.size(); k++) {
          const auto& c = values[k];
          auto w = weights[rows + k].a;
          unsigned x = ((c[0] >> (4 * row)) & 15) << 4;
          unsigned y = ((c[1] >> (4 * row)) & 15) << 4;
          for (size_t j = 0; j < tiles; j++) {
            sums[j][x | ((c[3] >> (4 * j)) & 15)] ^= w;
            sums[j][y | ((c[2] >> (4 * j)) & 15)] ^= w;
          }
        }
        for (size_t i = 4 * row; i < 4 * (row + 1); i++) {
          for (size_t j = 0; j < rows; j++) {
            auto& table = sums[j / 4];
            F::D z = 0;
            for (size_t v = 0; v < 256; v++)
              if ((v & (16 << (i % 4))) && (v & (1 << (j % 4)))) z ^= table[v];
            h[rows * i + j] = weights[i] * F{z};
          }
        }
      }
    };
    if (values.size() >= 4096)
      yacl::parallel_for(0, tiles, 1, fill);
    else
      fill(0, tiles);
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
  SPU_ENFORCE(bits <= (uint64_t(1) << 31), "binary audit too large");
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
  auto reduce = [&](int64_t begin, int64_t end) {
    for (int i = begin; i < end; i++) {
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
  };
  if (packed.values.size() >= 4096)
    yacl::parallel_for(0, 3, 1, reduce);
  else
    reduce(0, 3);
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
    auto hi = lift(*link, prg, gates);
    auto seed = coins(*link);
    ok &= verify(*link, arithmetic(gates, hi, seed), seed);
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
  terms = 0;
}
}  // namespace spu::mpc::active3
