// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#include <random>

#include "gtest/gtest.h"

#include "libspu/mpc/active3/field.h"
#include "libspu/mpc/active3/proof.h"
#include "libspu/mpc/utils/ring_ops.h"
#include "libspu/mpc/utils/simulate.h"

namespace spu::mpc::active3 {
namespace {
using Shares = std::vector<NdArrayRef>;
Shares split(const std::vector<Word>& data, Shape shape) {
  NdArrayRef raw(makeType<RingTy>(FM64), shape);
  std::copy(data.begin(), data.end(), raw.data<Word>());
  return MakeIo(FM64, 3)->toShares(raw, VIS_SECRET, -1);
}
std::vector<Word> read(const Shares& shares) {
  auto a = MakeIo(FM64, 3)->fromShares(shares);
  return {a.data<Word>(), a.data<Word>() + a.numel()};
}
TEST(Active3, DeferredCorrection) {
  // Independent base-2^32 multiply-and-add oracle with explicit carries.
  std::mt19937_64 rng(701);
  for (size_t k : {0, 1, 3, 27, 64}) {
    Gate g;
    g.inner = k;
    g.rows = g.cols = k ? 2 : 0;
    g.x.resize(k ? 2 * k : 4);
    g.y.resize(g.x.size());
    g.rho.resize(4);
    g.z.resize(4);
    for (size_t trial = 0; trial < 100; ++trial) {
      for (auto* v : {&g.x, &g.y, &g.rho})
        for (auto& a : *v)
          a = trial ? Pair{rng(), rng()} : Pair{~Word(0), ~Word(0)};
      for (size_t i = 0; i < 4; ++i) {
        Word lo = g.rho[i][0] - g.rho[i][1],
             hi = 0 - Word(g.rho[i][0] < g.rho[i][1]);
        auto add = [&](Word x, Word y) {
          for (size_t a = 0; a < 2; ++a)
            for (size_t b = 0; b < 2; ++b) {
              Word w = Word(uint32_t(x >> (a * 32))) * uint32_t(y >> (b * 32));
              Word inc = a + b == 2 ? 0 : w << ((a + b) * 32);
              lo += inc;
              hi += Word(lo < inc) + (a + b == 0 ? 0 : w >> ((2 - a - b) * 32));
            }
        };
        for (size_t h = 0; h < (k ? k : 1); ++h) {
          auto x = g.x[k ? (i / 2) * k + h : i], y = g.y[k ? 2 * h + i % 2 : i];
          add(x[0], y[0]);
          add(x[0], y[1]);
          add(x[1], y[0]);
        }
        g.z[i][0] = lo;
        ASSERT_EQ(g.correction(i), hi);
      }
    }
  }
}

TEST(Active3, KernelBoundary) {
  utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
    SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
    Register(&ctx, l);
    for (auto name : {"a2p", "b2p", "a2v", "b2v", "v2a", "v2b"})
      EXPECT_FALSE(ctx.hasKernel(name)) << name;
    for (auto name : {"mul_aa", "mmul_aa", "mul_a1b", "and_bb", "trunc_a",
                      "b2a", "a2b", "msb_a2b"})
      EXPECT_TRUE(ctx.hasKernel(name)) << name;
    EXPECT_FALSE(ctx.prot()->hasLowCostFork());
    EXPECT_ANY_THROW(ctx.getState<Audit>()->fork());
    EXPECT_ANY_THROW(Finish(&ctx, {}));
    return true;
  });
}

TEST(Active3, BinaryField) {
  std::mt19937_64 rng(84539);
  auto random = [&]() { return F{(F::D(rng()) << 64) ^ rng()}; };
  std::vector<F> a(4099), b(4099);
  F ref{};
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = random();
    b[i] = random();
    auto z = F::portable(a[i], b[i]);
    EXPECT_TRUE(a[i] * b[i] == z);
    ref = ref + z;
  }
  EXPECT_TRUE(F::dot(a.data(), b.data(), a.size()) == ref);
  // Include the last (masked) level and an odd number of columns.
  for (size_t rows = 1; rows <= 5; rows++) {
    const size_t stride = 767;
    auto work = b;
    F::fold(work.data(), a.data(), rows, stride, 0, stride / 2);
    F::fold(work.data(), a.data(), rows, stride, stride / 2, stride);
    for (size_t j = 0; j < stride; ++j) {
      F expected{};
      for (size_t i = 0; i < rows; ++i)
        expected = expected + F::portable(a[i], b[i * stride + j]);
      ASSERT_TRUE(expected == work[j]) << rows << " rows, column " << j;
    }
  }
  EXPECT_TRUE(F{F::D(1) << 127} * F{2} == F{0x87});
}

TEST(Active3, ConversionsAndExactTruncation) {
  std::vector<Word> x = {0,
                         1,
                         2,
                         3,
                         ~Word(0),
                         ~Word(1),
                         Word(1) << 63,
                         (Word(1) << 63) - 1,
                         0x123456789abcdef0ULL};
  std::mt19937_64 rng(47);
  for (int i = 0; i < 29; i++) x.push_back(rng());
  auto shares = split(x, {int64_t(x.size())});
  auto all =
      utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
        SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
        Register(&ctx, l);
        Value a(shares[l->Rank()], DT_I64);
        Begin(&ctx, {}, {a});
        std::vector<Value> out;
        for (size_t t = 0; t < 64; t++)
          out.push_back(dynDispatch(&ctx, "trunc_a", a, t, SignType::Unknown));
        auto b = dynDispatch(&ctx, "a2b", a);
        auto c = dynDispatch(&ctx, "msb_a2b", a);
        out.push_back(dynDispatch(&ctx, "b2a", b));
        out.push_back(dynDispatch(&ctx, "mul_a1b", a, c));
        out.push_back(dynDispatch(&ctx, "mul_aa", a, a));
        out.push_back(dynDispatch(&ctx, "and_bb", b, b));
        Finish(&ctx, out);
        return out;
      });
  for (size_t t = 0; t < 68; t++) {
    auto z = read({all[0][t].data(), all[1][t].data(), all[2][t].data()});
    for (size_t i = 0; i < x.size(); i++) {
      Word expected = t < 64    ? Word(int64_t(x[i]) >> t)
                      : t == 65 ? x[i] * (x[i] >> 63)
                      : t == 66 ? x[i] * x[i]
                                : x[i];
      EXPECT_EQ(z[i], expected) << " shift/case=" << t << " index=" << i;
    }
  }
}

TEST(Active3, RectangularMatrixAndOutputIntegrity) {
  auto x = split({1, 2, 3, 4, 5, 6}, {2, 3}),
       y = split({1, 2, 3, 4, 5, 6}, {3, 2});
  auto out =
      utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
        SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
        Register(&ctx, l);
        Value a(x[l->Rank()], DT_I64), b(y[l->Rank()], DT_I64);
        Begin(&ctx, {}, {a, b});
        auto z = dynDispatch(&ctx, "mmul_aa", a, b);
        Finish(&ctx, {z});
        return z.data();
      });
  EXPECT_EQ(read(out), (std::vector<Word>{22, 28, 49, 64}));
  out[1].data<Word>()[0] ^= 1;
  EXPECT_ANY_THROW(read(out));
}

TEST(Active3, RejectCorruptWireAtEachProver) {
  auto x = split(std::vector<Word>(16, 7), {4, 4});
  for (size_t p = 0; p < 3; p++)
    for (int op = 0; op < 3; op++) {
      auto reject = utils::simulate(
          3, [&](const std::shared_ptr<yacl::link::Context>& l) {
            SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
            Register(&ctx, l);
            Value a(x[l->Rank()], DT_I64);
            Begin(&ctx, {}, {a});
            if (op == 2)
              dynDispatch(&ctx, "a2b", a);
            else
              dynDispatch(&ctx, op == 0 ? "mul_aa" : "mmul_aa", a, a);
            auto* s = ctx.getState<Audit>();
            // Inject into the receiver's stored wire, including the hardest
            // single top-bit error, without changing the proof generation code.
            if (l->NextRank() == p) {
              auto& g = s->gates.front();
              g.z.back()[1] ^= Word(1) << 63;
            }
            try {
              Finish(&ctx, {});
            } catch (const std::exception& e) {
              EXPECT_NE(std::string(e.what()).find("product check failed"),
                        std::string::npos);
              EXPECT_ANY_THROW(Begin(&ctx, {}, {}));
              return true;
            }
            return false;
          });
      EXPECT_EQ(reject, (std::vector<bool>{true, true, true}));
    }
}
TEST(Active3, ArithmeticBatchBoundary) {
  // One oversized Hadamard gate splits into exactly one full five-level
  // proof and one two-term proof. Neither requires re-sending the low wire.
  constexpr size_t count = Audit::kMaxTerms / 2 + 1;
  std::vector<Word> x(count);
  std::mt19937_64 rng(984);
  for (auto& v : x) v = rng();
  auto shares = split(x, {count});
  auto out =
      utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
        SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
        Register(&ctx, l);
        Value a(shares[l->Rank()], DT_I64);
        Begin(&ctx, {}, {a});
        auto z = dynDispatch(&ctx, "mul_aa", a, a);
        auto* s = ctx.getState<Audit>();
        EXPECT_EQ(s->terms, 2u);
        EXPECT_EQ(s->gates.size(), 1u);
        Finish(&ctx, {z});
        EXPECT_EQ(s->terms, 0u);
        EXPECT_TRUE(s->gates.empty());
        return z.data();
      });
  auto y = read(out);
  for (size_t i = 0; i < count; ++i) ASSERT_EQ(y[i], x[i] * x[i]);
}

TEST(Active3, SplitLongDotProduct) {
  constexpr int64_t k = Audit::kMaxTerms / 2 + 1;
  std::vector<Word> data(k, ~Word{0});
  data.back() = 7;
  auto x = split(data, {1, k}), y = split(data, {k, 1});
  auto out =
      utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
        SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
        Register(&ctx, l);
        Value a(x[l->Rank()], DT_I64), b(y[l->Rank()], DT_I64);
        Begin(&ctx, {}, {a, b});
        auto z = dynDispatch(&ctx, "mmul_aa", a, b);
        EXPECT_EQ(ctx.getState<Audit>()->terms, 2u);
        Finish(&ctx, {z});
        return z.data();
      });
  EXPECT_EQ(read(out), (std::vector<Word>{k - 1 + 49}));
}

TEST(Active3, PackedBoundaryAndNarrowBits) {
  // Force a partial final column, and exercise both the scalar and
  // packed first rounds on either side of the 8192-bit cutoff.
  for (size_t count :
       {size_t(8191), size_t(8192), size_t(8193), size_t(65537)}) {
    std::vector<Word> x(count);
    std::mt19937_64 rng(241);
    for (auto& v : x) v = rng();
    auto wires = split(x, {int64_t(count)});
    auto shares =
        utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
          SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
          Register(&ctx, l);
          Value a(wires[l->Rank()], DT_I64);
          Begin(&ctx, {}, {a});
          auto sign = dynDispatch(&ctx, "msb_a2b", a);
          ctx.getState<Audit>()->check();
          auto z = dynDispatch(&ctx, "and_bb", sign, sign);
          Finish(&ctx, {z});
          return z.data();
        });
    auto output = read(shares);
    for (size_t i = 0; i < count; i++) ASSERT_EQ(output[i], x[i] >> 63);
  }
}

TEST(Active3, RejectDamagedPartialColumn) {
  constexpr size_t count = 8193;
  auto x = split(std::vector<Word>(count, 0), {count});
  auto reject =
      utils::simulate(3, [&](const std::shared_ptr<yacl::link::Context>& l) {
        SPUContext ctx(RuntimeConfig(ProtocolKind::ACTIVE3, FM64), l);
        Register(&ctx, l);
        Value a(x[l->Rank()], DT_I64);
        Begin(&ctx, {}, {a});
        auto sign = dynDispatch(&ctx, "msb_a2b", a);
        auto* audit = ctx.getState<Audit>();
        audit->check();
        dynDispatch(&ctx, "and_bb", sign, sign);
        if (l->Rank() == 1) audit->gates.at(0).z.back()[1] ^= 1;
        try {
          Finish(&ctx, {});
        } catch (const std::exception& e) {
          return std::string(e.what()).find("product check failed") !=
                 std::string::npos;
        }
        return false;
      });
  EXPECT_EQ(reject, (std::vector<bool>{true, true, true}));
}

TEST(Active3, RejectUnsupportedConfiguration) {
  EXPECT_ANY_THROW(MakeIo(FM32, 3));
  EXPECT_ANY_THROW(MakeIo(FM64, 2));
}
}  // namespace
}  // namespace spu::mpc::active3
