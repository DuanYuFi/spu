// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#include <random>

#include "gtest/gtest.h"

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
              if (op == 2)
                g.z.back()[1] ^= Word(1) << 63;
              else
                g.lifted.back()[1].a ^= Word(1) << 63;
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
TEST(Active3, RejectUnsupportedConfiguration) {
  EXPECT_ANY_THROW(MakeIo(FM32, 3));
  EXPECT_ANY_THROW(MakeIo(FM64, 2));
}
}  // namespace
}  // namespace spu::mpc::active3
