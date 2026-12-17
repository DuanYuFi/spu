// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#include "libspu/mpc/active3/protocol.h"

#include <algorithm>
#include <cstring>

#include "yacl/crypto/hash/blake3.h"
#include "yacl/utils/parallel.h"

#include "libspu/mpc/aby3/arithmetic.h"
#include "libspu/mpc/aby3/boolean.h"
#include "libspu/mpc/aby3/conversion.h"
#include "libspu/mpc/aby3/io.h"
#include "libspu/mpc/aby3/type.h"
#include "libspu/mpc/aby3/value.h"
#include "libspu/mpc/active3/proof.h"
#include "libspu/mpc/common/communicator.h"
#include "libspu/mpc/common/prg_state.h"
#include "libspu/mpc/common/pv2k.h"
#include "libspu/mpc/standard_shape/protocol.h"

namespace spu::mpc::active3 {
namespace {
using Ctx = KernelEvalContext;
using Array = NdArrayRef;
using aby3::AShrTy;
using aby3::BShrTy;

Word mask(size_t b) {
  SPU_ENFORCE(b <= 64);
  return b == 64 ? ~Word(0) : (Word(1) << b) - 1;
}
Vec unpack(const Array& x, bool raw = false) {
  Vec out(x.numel());
  if (x.eltype().isa<AShrTy>()) {
    SPU_ENFORCE(x.eltype().as<AShrTy>()->field() == FM64);
    if (x.isCompact() && !out.empty()) {
      std::memcpy(out.data(), x.data(), out.size() * sizeof(Pair));
      return out;
    }
    NdArrayView<Pair> a(x);
    for (size_t i = 0; i < out.size(); i++) out[i] = a[i];
  } else {
    auto* t = x.eltype().as<BShrTy>();
    SPU_ENFORCE(t->nbits() <= 64 && SizeOf(t->getBacktype()) <= 8);
    auto keep = raw ? ~Word(0) : mask(t->nbits());
    DISPATCH_UINT_PT_TYPES(t->getBacktype(), [&] {
      NdArrayView<std::array<ScalarT, 2>> a(x);
      for (size_t i = 0; i < out.size(); i++)
        out[i] = {Word(a[i][0]) & keep, Word(a[i][1]) & keep};
    });
  }
  return out;
}
Array pack(const Vec& v, const Shape& shape) {
  SPU_ENFORCE(int64_t(v.size()) == shape.numel());
  Array z(makeType<AShrTy>(FM64), shape);
  if (!v.empty()) std::memcpy(z.data(), v.data(), v.size() * sizeof(Pair));
  return z;
}
Array boolean(const Vec& v, const Shape& shape, size_t b) {
  SPU_ENFORCE(int64_t(v.size()) == shape.numel());
  auto pt = aby3::calcBShareBacktype(b);
  Array z(makeType<BShrTy>(pt, b), shape);
  auto keep = mask(b);
  DISPATCH_UINT_PT_TYPES(pt, [&] {
    NdArrayView<std::array<ScalarT, 2>> a(z);
    for (size_t i = 0; i < v.size(); i++)
      a[i] = {ScalarT(v[i][0] & keep), ScalarT(v[i][1] & keep)};
  });
  return z;
}

void record(Ctx* ctx, Gate g) {
  auto* audit = ctx->getState<Audit>();
  SPU_ENFORCE(audit->running, "ACTIVE3 requires device execution");
  // Estimate the snapshot plus projected vectors. The packed reduction
  // expands only one column per 16 bits. Flush only at public boundaries.
  audit->bytes += (g.x.size() + g.y.size()) * sizeof(Pair);
  if (g.bits)
    audit->bytes += g.z.size() * (32 + 20 * g.bits);
  else
    audit->bytes +=
        g.lifted.size() * 160 + (g.inner ? g.inner : g.x.size()) * 320;
  audit->gates.emplace_back(std::move(g));
  if (audit->bytes >= size_t(1) << 29) audit->check();
}

Vec multiply(Ctx* ctx, const Vec& x, const Vec& y, size_t m = 0, size_t k = 0,
             size_t n = 0) {
  size_t count = k ? m * n : x.size();
  SPU_ENFORCE(k ? (x.size() == m * k && y.size() == k * n)
                : x.size() == y.size());
  if (!count) return {};
  Gate g{};
  g.rows = m;
  g.inner = k;
  g.cols = n;
  g.x = x;
  g.y = y;
  g.masks.resize(count);
  g.lifted.resize(count);
  std::vector<Wide> z(count), rho(count), next(count);
  ctx->getState<PrgState>()->fillPrssPair(rho.data(), next.data(), count,
                                          PrgState::GenPrssCtrl::Both);
  // Compute and transmit the lift before any batch coefficient is known.
  // Both high and low limbs are covered by independent PRSS masks.
  auto compute = [&](int64_t begin, int64_t end) {
    for (size_t i = begin; i < size_t(end); i++) {
      // Each local product fits in 128 bits. Carry the overflow of
      // their sum separately and add the two wide masks only once.
      Wide::D low = 0, high = 0;
      auto add = [&](Word l, Word r) {
        Wide::D product = Wide::D(l) * r;
        low += product;
        high += low < product;
      };
      size_t row = k ? (i / n) * k : i;
      size_t col = k ? i % n : i;
      for (size_t h = 0; h < (k ? k : 1); h++) {
        const Pair& a = x[row + h];
        const Pair& b = y[col + h * n];
        add(a[0], b[0]);
        add(a[0], b[1]);
        add(a[1], b[0]);
      }
      z[i] = Wide{Word(low), Word(low >> 64), Word(high), Word(high >> 64)} +
             rho[i] - next[i];
      g.masks[i] = {rho[i], next[i]};
    }
  };
  if (count * std::max<size_t>(k, 1) > 32768) {
    yacl::parallel_for(
        0, count, std::max<size_t>(1, 4096 / std::max<size_t>(1, k)), compute);
  } else
    compute(0, count);
  auto peer = ctx->getState<Communicator>()->rotate<Wide>(z, "active3.mul");
  Vec out(count);
  for (size_t i = 0; i < count; i++) {
    g.lifted[i] = {z[i], peer[i]};
    out[i] = {z[i].a, peer[i].a};
  }
  record(ctx, std::move(g));
  return out;
}

Vec band(Ctx* ctx, const Vec& x, const Vec& y, size_t bits) {
  SPU_ENFORCE(x.size() == y.size());
  size_t count = x.size();
  if (!count || !bits) return Vec(count);
  Gate g{};
  g.bits = bits;
  g.x = x;
  g.y = y;
  g.rho.resize(count);
  Word keep = mask(bits);
  size_t bytes = (bits + 7) / 8;
  std::vector<Word> l(count), r(count);
  std::vector<uint8_t> wire(bytes * count);
  ctx->getState<PrgState>()->fillPrssPair(l.data(), r.data(), count,
                                          PrgState::GenPrssCtrl::Both);
  Vec z(count);
  for (size_t i = 0; i < count; i++) {
    g.rho[i] = {l[i], r[i]};
    z[i][0] =
        ((x[i][0] & (y[i][0] ^ y[i][1])) ^ (x[i][1] & y[i][0]) ^ l[i] ^ r[i]) &
        keep;
    std::memcpy(wire.data() + bytes * i, &z[i][0], bytes);
  }
  auto peer =
      ctx->getState<Communicator>()->rotate<uint8_t>(wire, "active3.and");
  for (size_t i = 0; i < count; i++) {
    std::memcpy(&z[i][1], peer.data() + bytes * i, bytes);
    z[i][1] &= keep;
  }
  g.z = z;
  record(ctx, std::move(g));
  return z;
}

Vec component(const Vec& x, size_t rank, size_t who) {
  Vec z(x.size());
  if (who == rank || who == (rank + 1) % 3) {
    size_t j = who == rank ? 0 : 1;
    for (size_t i = 0; i < x.size(); i++) z[i][j] = x[i][j];
  }
  return z;
}

template <class Op>
Vec combine(const Vec& x, const Vec& y, Op op) {
  SPU_ENFORCE(x.size() == y.size());
  Vec z(x.size());
  for (size_t i = 0; i < x.size(); i++)
    for (int j = 0; j < 2; j++) z[i][j] = op(x[i][j], y[i][j]);
  return z;
}
Vec bxor(const Vec& x, const Vec& y) {
  return combine(x, y, std::bit_xor<Word>());
}

// Convert a vector of XOR-shared single bits without opening a mask.
Vec inject(Ctx* ctx, const Vec& x) {
  size_t rank = ctx->getState<Communicator>()->getRank();
  auto a = component(x, rank, 0);
  for (size_t k = 1; k <= 2; k++) {
    auto b = component(x, rank, k);
    auto prod = multiply(ctx, a, b);
    for (size_t i = 0; i < a.size(); i++)
      for (int j = 0; j < 2; j++) a[i][j] += b[i][j] - 2 * prod[i][j];
  }
  return a;
}

Vec b2a(Ctx* ctx, const Vec& x, size_t b) {
  Vec bits(x.size() * b);
  for (size_t i = 0; i < x.size(); i++)
    for (size_t k = 0; k < b; k++)
      for (int j = 0; j < 2; j++) bits[i * b + k][j] = (x[i][j] >> k) & 1;
  auto a = inject(ctx, bits);
  Vec z(x.size());
  for (size_t i = 0; i < x.size(); i++)
    for (size_t k = 0; k < b; k++)
      for (int j = 0; j < 2; j++) z[i][j] += a[i * b + k][j] << k;
  return z;
}

// Keep bits 0,2,4,... in order. Prefix levels only combine adjacent
// pairs. Compressing all such positions avoids per-bit branches and loops.
Word even(Word v) {
  v &= 0x5555555555555555ULL;
  v = (v | (v >> 1)) & 0x3333333333333333ULL;
  v = (v | (v >> 2)) & 0x0f0f0f0f0f0f0f0fULL;
  v = (v | (v >> 4)) & 0x00ff00ff00ff00ffULL;
  v = (v | (v >> 8)) & 0x0000ffff0000ffffULL;
  return (v | (v >> 16)) & 0xffffffffULL;
}

struct Adder {
  Vec majority, sum, prop, gen;
  Adder(Ctx* ctx, const Vec& x) {
    auto rank = ctx->getState<Communicator>()->getRank();
    auto a = component(x, rank, 0), b = component(x, rank, 1),
         c = component(x, rank, 2);
    majority = bxor(c, band(ctx, bxor(a, c), bxor(b, c), 64));
    auto carry = majority;
    for (auto& pair : carry)
      for (auto& v : pair) v <<= 1;
    auto parity = bxor(bxor(a, b), c);
    sum = prop = bxor(parity, carry);
    gen = band(ctx, parity, carry, 64);
  }
  Vec full(Ctx* ctx) {
    size_t n = gen.size();
    for (size_t s = 1; s < 64; s *= 2) {
      Vec l(2 * n), r(2 * n);
      for (size_t i = 0; i < n; i++)
        for (int j = 0; j < 2; j++) {
          l[i][j] = l[n + i][j] = prop[i][j] >> s;
          r[i][j] = gen[i][j];
          r[n + i][j] = prop[i][j];
        }
      auto p = band(ctx, l, r, 64 - s);
      for (size_t i = 0; i < n; i++)
        for (int j = 0; j < 2; j++) {
          gen[i][j] ^= p[i][j] << s;
          prop[i][j] = (prop[i][j] & mask(s)) ^ (p[n + i][j] << s);
        }
    }
    return combine(sum, gen, [](Word s, Word g) { return s ^ (g << 1); });
  }
  // Compute just the two required carry prefixes in parallel. Odd-length
  // trees carry their last (most significant) node to the next level.
  Vec carries(Ctx* ctx, size_t t) {
    size_t n = gen.size();
    Vec g = gen, p = prop;
    if (t) {
      g.insert(g.end(), gen.begin(), gen.end());
      p.insert(p.end(), prop.begin(), prop.end());
    }
    size_t low = t;
    for (size_t width = 63; width > 1; width = (width + 1) / 2) {
      size_t h = width / 2;
      Vec l(g.size()), r(g.size());
      for (size_t i = 0; i < g.size(); i++)
        for (int j = 0; j < 2; j++) {
          size_t w = i < n ? width : low;
          const Word take = mask(w / 2);
          const Word hi = even(p[i][j] >> 1) & take;
          l[i][j] = hi | (hi << h);
          r[i][j] = (even(g[i][j]) & take) | ((even(p[i][j]) & take) << h);
        }
      auto tmp = band(ctx, l, r, 2 * h);
      for (size_t i = 0; i < g.size(); i++)
        for (int j = 0; j < 2; j++) {
          size_t w = i < n ? width : low;
          Word ng = tmp[i][j] & mask(h), np = tmp[i][j] >> h;
          ng ^= even(g[i][j] >> 1) & mask(w / 2);
          if (w & 1) {
            ng ^= ((g[i][j] >> (w - 1)) & 1) << (w / 2);
            np ^= ((p[i][j] >> (w - 1)) & 1) << (w / 2);
          }
          g[i][j] = ng & mask((w + 1) / 2);
          p[i][j] = np & mask((w + 1) / 2);
        }
      low = (low + 1) / 2;
    }
    return g;
  }
};

Vec truncate(Ctx* ctx, const Vec& x, size_t t) {
  if (!t) return x;
  SPU_ENFORCE(t <= 63);
  Adder ad(ctx, x);
  auto g = ad.carries(ctx, t);
  auto n = x.size();
  Vec bits(5 * n);
  // For a prefix of length b, the sum of the three unsigned residues
  // overflows by majority[b-1] + carry[b]. Use prefixes t and 63.
  for (size_t i = 0; i < n; i++)
    for (int j = 0; j < 2; j++) {
      bits[i][j] = (ad.majority[i][j] >> (t - 1)) & 1;
      bits[n + i][j] = g[n + i][j];
      bits[2 * n + i][j] = (ad.majority[i][j] >> 62) & 1;
      bits[3 * n + i][j] = g[i][j];
      bits[4 * n + i][j] = (ad.sum[i][j] >> 63) ^ g[i][j];
    }
  auto a = inject(ctx, bits);
  Vec out(n);
  for (size_t i = 0; i < n; i++)
    for (int j = 0; j < 2; j++) {
      out[i][j] =
          ((x[i][j] & mask(63)) >> t) + a[i][j] + a[n + i][j] -
          ((a[2 * n + i][j] + a[3 * n + i][j] + a[4 * n + i][j]) << (63 - t));
    }
  return out;
}

class PublicShare final : public UnaryKernel {
 public:
  static constexpr auto kBindName() { return "p2a"; }
  Array proc(Ctx* ctx, const Array& x) const override {
    size_t rank = ctx->getState<Communicator>()->getRank();
    NdArrayView<Word> a(x);
    Vec v(x.numel());
    if (rank != 1)
      for (size_t i = 0; i < v.size(); i++) v[i][rank == 0 ? 0 : 1] = a[i];
    return pack(v, x.shape());
  }
};
class Mul final : public BinaryKernel {
 public:
  static constexpr auto kBindName() { return "mul_aa"; }
  Array proc(Ctx* ctx, const Array& x, const Array& y) const override {
    return pack(multiply(ctx, unpack(x), unpack(y)), x.shape());
  }
};
class MatMul final : public MatmulKernel {
 public:
  static constexpr auto kBindName() { return "mmul_aa"; }
  Array proc(Ctx* ctx, const Array& x, const Array& y) const override {
    SPU_ENFORCE(x.shape().size() == 2 && y.shape().size() == 2 &&
                x.shape()[1] == y.shape()[0]);
    Shape shape{x.shape()[0], y.shape()[1]};
    if (!x.shape()[1]) return pack(Vec(shape.numel()), shape);
    return pack(
        multiply(ctx, unpack(x), unpack(y), shape[0], x.shape()[1], shape[1]),
        shape);
  }
};
class MulBit final : public BinaryKernel {
 public:
  static constexpr auto kBindName() { return "mul_a1b"; }
  Array proc(Ctx* ctx, const Array& x, const Array& y) const override {
    SPU_ENFORCE(y.eltype().as<BShrTy>()->nbits() <= 1);
    return pack(multiply(ctx, unpack(x), inject(ctx, unpack(y))), x.shape());
  }
};
class And final : public BinaryKernel {
 public:
  static constexpr auto kBindName() { return "and_bb"; }
  Array proc(Ctx* ctx, const Array& x, const Array& y) const override {
    auto b = std::min(x.eltype().as<BShrTy>()->nbits(),
                      y.eltype().as<BShrTy>()->nbits());
    return boolean(band(ctx, unpack(x), unpack(y), b), x.shape(), b);
  }
};
class ConvertA final : public UnaryKernel {
 public:
  static constexpr auto kBindName() { return "a2b"; }
  Array proc(Ctx* ctx, const Array& x) const override {
    return boolean(Adder(ctx, unpack(x)).full(ctx), x.shape(), 64);
  }
};
class Msb final : public UnaryKernel {
 public:
  static constexpr auto kBindName() { return "msb_a2b"; }
  Array proc(Ctx* ctx, const Array& x) const override {
    Adder ad(ctx, unpack(x));
    auto bits = combine(ad.sum, ad.carries(ctx, 0),
                        [](Word a, Word b) { return (a >> 63) ^ b; });
    return boolean(bits, x.shape(), 1);
  }
};
class ConvertB final : public UnaryKernel {
 public:
  static constexpr auto kBindName() { return "b2a"; }
  Array proc(Ctx* ctx, const Array& x) const override {
    return pack(b2a(ctx, unpack(x), x.eltype().as<BShrTy>()->nbits()),
                x.shape());
  }
};
class Truncate final : public TruncAKernel {
 public:
  static constexpr auto kBindName() { return "trunc_a"; }
  bool hasMsbError() const override { return false; }
  TruncLsbRounding lsbRounding() const override {
    return TruncLsbRounding::Nearest;
  }
  Array proc(Ctx* ctx, const Array& x, size_t bits, SignType) const override {
    return pack(truncate(ctx, unpack(x), bits), x.shape());
  }
};

// Require both holders of every component to agree. This also covers
// public values and prevents the owner optimization yielding private types.
class CheckedIo final : public BaseIo {
  aby3::Aby3Io inner_{FM64, 3};

 public:
  CheckedIo() : BaseIo(FM64, 3) {}
  Type getShareType(Visibility vis, int) const override {
    return inner_.getShareType(vis, -1);
  }
  std::vector<Array> toShares(const Array& x, Visibility vis,
                              int) const override {
    return inner_.toShares(x, vis, -1);
  }
  bool hasBitSecretSupport() const override { return true; }
  size_t getBitSecretShareSize(size_t n) const override {
    return inner_.getBitSecretShareSize(n);
  }
  std::vector<Array> makeBitSecret(const PtBufferView& in) const override {
    return inner_.makeBitSecret(in);
  }
  Array fromShares(const std::vector<Array>& v) const override {
    SPU_ENFORCE(v.size() == 3);
    for (size_t i = 0; i < 3; i++) {
      auto& a = v[i];
      auto& b = v[(i + 1) % 3];
      SPU_ENFORCE(a.shape() == b.shape() && a.eltype() == b.eltype());
      if (a.eltype().isa<Pub2kTy>()) {
        SPU_ENFORCE(a.elsize() == 8);
        NdArrayView<Word> x(a), y(b);
        for (int64_t j = 0; j < a.numel(); j++)
          SPU_ENFORCE(x[j] == y[j], "public value mismatch");
      } else {
        auto x = unpack(a, true), y = unpack(b, true);
        for (size_t j = 0; j < x.size(); j++)
          SPU_ENFORCE(x[j][1] == y[j][0], "replica mismatch");
      }
    }
    return inner_.fromShares(v);
  }
};

using Hash = yacl::crypto::Blake3Hash;
void agree(SPUContext* ctx, const std::vector<Value>& values,
           std::string_view program) {
  auto& l = *ctx->lctx();
  Hash h[2];
  for (auto& d : h) d.Update(program);
  for (auto& v : values) {
    SPU_ENFORCE(!v.isComplex() && (v.isPublic() || v.isSecret()));
    auto& a = v.data();
    auto desc = fmt::format("{}|{}|{};", v.dtype(), a.eltype(), a.shape());
    for (auto& d : h) d.Update(desc);
    if (v.isPublic()) {
      SPU_ENFORCE(a.eltype().isa<Pub2kTy>() && a.elsize() == 8);
      auto p = a.clone();
      if (a.numel())
        for (auto& d : h) d.Update({p.data(), size_t(a.numel()) * 8});
    } else {
      auto x = unpack(a, true);
      std::vector<Word> buf(x.size());
      if (!x.empty())
        for (size_t j = 0; j < 2; j++) {
          for (size_t i = 0; i < x.size(); i++) buf[i] = x[i][j];
          h[j].Update({buf.data(), buf.size() * 8});
        }
    }
  }
  auto a = h[0].CumulativeHash(), b = h[1].CumulativeHash();
  l.SendAsync(l.PrevRank(), a, "active3.replicas");
  l.SendAsync(l.NextRank(), b, "active3.replicas");
  auto p = l.Recv(l.PrevRank(), "active3.replicas");
  auto n = l.Recv(l.NextRank(), "active3.replicas");
  const uint8_t valid = size_t(p.size()) == a.size() &&
                        size_t(n.size()) == b.size() &&
                        !std::memcmp(p.data(), a.data(), a.size()) &&
                        !std::memcmp(n.data(), b.data(), b.size());
  for (auto peer : {l.PrevRank(), l.NextRank()})
    l.SendAsync(peer, yacl::ByteContainerView(&valid, 1), "active3.agreement");
  bool ok = valid;
  for (auto peer : {l.PrevRank(), l.NextRank()}) {
    auto ack = l.Recv(peer, "active3.agreement");
    ok &= ack.size() == 1 && *ack.data<uint8_t>() == 1;
  }
  SPU_ENFORCE(ok, "ACTIVE3 replica or program mismatch");
}
}  // namespace

void Begin(SPUContext* ctx, const ExecutableProto& exe,
           const std::vector<Value>& inputs) {
  auto* s = ctx->getState<Audit>();
  SPU_ENFORCE(!s->running && s->gates.empty(), "ACTIVE3 busy or aborted");
  s->running = true;
  uint128_t pub{};
  ctx->getState<PrgState>()->fillPubl(absl::MakeSpan(&pub, 1));
  auto binding = exe.SerializeAsString() + ctx->config().SerializeAsString();
  binding.append(reinterpret_cast<const char*>(&pub), sizeof(pub));
  agree(ctx, inputs, binding);
}
void Finish(SPUContext* ctx, const std::vector<Value>& outputs) {
  auto* s = ctx->getState<Audit>();
  SPU_ENFORCE(s->running);
  s->check();
  agree(ctx, outputs, "active3.outputs");
  s->running = false;
}

void Register(SPUContext* ctx,
              const std::shared_ptr<yacl::link::Context>& link) {
  SPU_ENFORCE(link && link->WorldSize() == 3 && ctx->config().field == FM64);
  SPU_ENFORCE(!ctx->config().experimental_enable_inter_op_par &&
              !ctx->config().enable_runtime_snapshot);
  aby3::registerTypes();
  auto* p = ctx->prot();
  p->addState<Z2kState>(FM64);
  p->addState<Communicator>(link);
  p->addState<PrgState>(link);
  p->addState<Audit>(link);
  regPV2kKernels(p);
  regStandardShapeOps(ctx);
  // Whitelist local share-linear kernels. No passive multiplication,
  // OT, private conversion, unchecked reveal, ORAM or permutation.
  p->regKernel<PublicShare, aby3::P2B, ConvertA, ConvertB, Msb, And, Mul,
               MatMul, MulBit, Truncate, aby3::CastTypeB, aby3::NegateA,
               aby3::AddAP, aby3::AddAA, aby3::MulAP, aby3::MatMulAP,
               aby3::LShiftA, aby3::LShiftB, aby3::RShiftB, aby3::ARShiftB,
               aby3::CommonTypeB, aby3::AndBP, aby3::XorBP, aby3::XorBB,
               aby3::BitrevB, aby3::BitIntlB, aby3::BitDeintlB, aby3::RandB>();
}
std::unique_ptr<IoInterface> MakeIo(FieldType field, size_t parties) {
  SPU_ENFORCE(field == FM64 && parties == 3);
  aby3::registerTypes();
  return std::make_unique<CheckedIo>();
}
}  // namespace spu::mpc::active3
