// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// https://www.apache.org/licenses/LICENSE-2.0
#include "libspu/mpc/spdzwise/dzkp.h"

#include <atomic>
#include <random>

#include "gtest/gtest.h"

#include "libspu/mpc/api.h"
#include "libspu/mpc/common/pv2k.h"
#include "libspu/mpc/spdzwise/io.h"
#include "libspu/mpc/spdzwise/protocol.h"
#include "libspu/mpc/spdzwise/state.h"
#include "libspu/mpc/utils/simulate.h"

namespace spu::mpc::spdzwise {
class DzkpTestAccess {
 public:
  static DzkpState& checker(SpdzWiseState* s) { return *s->boolean_->dzkp_; }
  static void corrupt(SpdzWiseState* s, size_t party, size_t item, size_t bit,
                      bool consistent) {
    auto& t = checker(s).records_[bit / 64];
    const auto mask = uint64_t{1} << (bit % 64);
    if (s->rank() == party) t[item][0] ^= mask;
    if (consistent && s->rank() == (party + 2) % 3) t[item][1] ^= mask;
  }
  static void observeOpening(SpdzWiseState* s, bool* opened) {
    const auto old = s->boolean_->tag_;
    s->boolean_->tag_ = [old, opened](std::string_view operation) {
      if (operation == "b2a-open" || operation == "bit2a-open") *opened = true;
      return old(operation);
    };
  }
  static void setBatchCounter(SpdzWiseState* s, uint64_t count) {
    checker(s).batches_ = count;
  }
  static void clearCount(SpdzWiseState* s) { checker(s).bits_ = 0; }
  static void setRecords(DzkpState& s,
                         const std::vector<std::array<RepShare, 4>>& records) {
    s.records_ = records;
  }
  static auto firstPolynomial(DzkpState& s, size_t start, size_t count) {
    return s.firstPolynomial(start, count);
  }
  static auto firstFold(DzkpState& s, size_t start, size_t count, size_t share,
                        bool is_u, uint64_t r) {
    return s.firstFold(start, count, share, is_u, r);
  }
};
namespace {
RuntimeConfig MakeConfig(SpdzWiseConfig::BooleanVerification backend) {
  RuntimeConfig c(SPDZWISE, FM64);
  c.spdzwise_config.domain = SpdzWiseConfig::RING;
  c.spdzwise_config.boolean_verification = backend;
  return c;
}
class Dzkp
    : public ::testing::TestWithParam<SpdzWiseConfig::BooleanVerification> {
 public:
  static RuntimeConfig Config() { return MakeConfig(GetParam()); }
};
void Begin(SpdzWiseState* s, const std::vector<Value>& inputs = {}) {
  std::vector<std::string> names(inputs.size());
  for (size_t i = 0; i < names.size(); ++i) names[i] = std::to_string(i);
  s->begin(ExecutableProto("dzkp-test", names, {"out"}, "test"), inputs);
}
NdArrayRef Plain(size_t n, size_t width, uint64_t salt = 17) {
  NdArrayRef a(makeType<RingTy>(FM64), {static_cast<int64_t>(n)});
  std::mt19937_64 rng(salt);
  for (size_t i = 0; i < n; ++i)
    a.data<uint64_t>()[i] = rng() & BooleanMask(width);
  return a;
}

TEST(DzkpMath, ExhaustiveBooleanRelationAndNoCancellation) {
  const auto half = (kPrime + 1) / 2;
  size_t failures = 0;
  uint64_t aggregate = 0;
  // Independent binary predicate over all seven original input bits.
  for (unsigned tuple = 0; tuple < 128; ++tuple) {
    const auto x = tuple & 1, xn = (tuple >> 1) & 1, y = (tuple >> 2) & 1,
               yn = (tuple >> 3) & 1, rho = (tuple >> 4) & 1,
               rhon = (tuple >> 5) & 1, z = (tuple >> 6) & 1;
    const bool wrong = z != ((x & y) ^ (x & yn) ^ (xn & y) ^ rho ^ rhon);
    const auto u = dzkp::LiftU(x, y, (x & y) ^ z ^ rho);
    const auto v = dzkp::LiftV(yn, xn, rhon);
    uint64_t sum = half;
    for (size_t j = 0; j < 4; ++j) sum = Add(sum, Mul(u[j], v[j]));
    EXPECT_EQ(sum, wrong);
    aggregate = Add(aggregate, sum);
    failures += wrong;
  }
  EXPECT_EQ(aggregate, failures);
  EXPECT_EQ(failures, 64);
}

TEST(DzkpMath, InterpolationAndFinalMask) {
  for (size_t first : {0U, 1U}) {
    const size_t n = first ? 4 : 5;
    // Direct power-series oracle with unsigned 128-bit modular arithmetic.
    std::vector<uint64_t> polynomial(n), samples(n);
    for (size_t j = 0; j < n; ++j) polynomial[j] = kPrime - 100 - 7 * j;
    auto oracle = [&](uint64_t r) {
      __uint128_t value = 0, power = 1;
      for (auto c : polynomial) {
        value = (value + c * power) % kPrime;
        power = (power * r) % kPrime;
      }
      return uint64_t(value);
    };
    for (size_t j = 0; j < n; ++j) samples[j] = oracle(first + j);
    const auto actual = dzkp::Interpolate(samples, first);
    EXPECT_EQ(actual, polynomial);
    for (auto r : {uint64_t{0}, uint64_t{7}, kPrime - 1})
      EXPECT_EQ(dzkp::Evaluate(actual, r), oracle(r));
    if (!first) {
      auto changed = samples;
      changed[0] = Add(changed[0], 1);
      const auto masked = dzkp::Interpolate(changed, 0);
      for (size_t j = 1; j < n; ++j)
        EXPECT_EQ(dzkp::Evaluate(masked, j), samples[j]);
      EXPECT_NE(dzkp::Evaluate(masked, 7), dzkp::Evaluate(actual, 7));
    }
  }
}

// Independent direct Lagrange evaluation with integer modulo, rather than
// the optimized Gram matrix, delayed reduction or coefficient folding.
std::vector<uint64_t> OracleWeights(size_t nodes, uint64_t r) {
  std::vector<uint64_t> weights(nodes);
  const size_t first = (nodes == 5 || nodes == 9 || nodes == 33) ? 0 : 1;
  for (size_t i = 0; i < nodes; ++i) {
    uint64_t numerator = 1, denominator = 1;
    for (size_t j = 0; j < nodes; ++j)
      if (j != i) {
        numerator =
            (__uint128_t(numerator) * ((r + kPrime - first - j) % kPrime)) %
            kPrime;
        denominator =
            (__uint128_t(denominator) * ((i + kPrime - j) % kPrime)) % kPrime;
      }
    weights[i] = (__uint128_t(numerator) * Inv(denominator)) % kPrime;
  }
  return weights;
}
uint64_t OracleDot(absl::Span<const uint64_t> a, absl::Span<const uint64_t> b) {
  uint64_t result = 0;
  for (size_t i = 0; i < a.size(); ++i)
    result = (result + __uint128_t(a[i]) * b[i]) % kPrime;
  return result;
}

TEST(DzkpMath,
     OptimizedRoundsMatchScalarIncludingReductionAndParallelBoundaries) {
  std::mt19937_64 rng(20261102);
  for (size_t lambda : {8U, 32U})
    for (size_t groups : {1U, 2U, 31U, 32U, 33U, 4095U, 4096U, 4097U})
      for (int pattern : {0, 1, 2}) {
        std::vector<uint64_t> u(lambda * groups), v(lambda * groups);
        for (size_t i = 0; i < u.size(); ++i) {
          u[i] = pattern == 0   ? rng() % kPrime
                 : pattern == 1 ? kPrime - 1
                                : (i % 2) * (kPrime - 1);
          v[i] = pattern == 0 ? rng() % kPrime : kPrime - 1;
        }
        const uint64_t eta = 17, tau = kPrime - 1;
        const auto coefficients = dzkp::RoundPolynomial(u, v, eta, tau, lambda);
        const size_t nodes = lambda + (groups == 1);
        for (uint64_t point = 0; point < coefficients.size(); ++point) {
          const auto r = point + 5;
          const auto weights = OracleWeights(nodes, r);
          uint64_t expected = 0;
          const auto folded = dzkp::FoldVector(u, r, eta, lambda);
          for (size_t g = 0; g < groups; ++g) {
            std::vector<uint64_t> a(u.begin() + lambda * g,
                                    u.begin() + lambda * g + lambda);
            std::vector<uint64_t> b(v.begin() + lambda * g,
                                    v.begin() + lambda * g + lambda);
            if (groups == 1) {
              a.insert(a.begin(), eta);
              b.insert(b.begin(), tau);
            }
            const auto x = OracleDot(a, weights), y = OracleDot(b, weights);
            ASSERT_EQ(folded[g], x);
            expected = (expected + __uint128_t(x) * y) % kPrime;
          }
          EXPECT_EQ(dzkp::Evaluate(coefficients, r), expected);
        }
      }
}

TEST(DzkpMath, PackedFirstRoundMatchesScalarIncludingInvalidRelationsAndTails) {
  utils::simulate(3, [&](const auto& link) {
    // No network operations: arbitrary witnesses, including invalid gates.
    DzkpState s(link, [](std::string_view op) { return std::string(op); });
    std::mt19937_64 rng(19);
    std::vector<std::array<RepShare, 4>> records(35);
    for (auto& record : records)
      for (auto& item : record) item = {rng(), rng()};
    // Exhaust all 7-bit original witnesses once, followed by random tail bits.
    for (size_t bit = 0; bit < 128; ++bit) {
      const uint64_t mask = uint64_t{1} << (bit % 64);
      auto& record = records[bit / 64];
      for (size_t k = 0; k < 7; ++k) {
        const size_t item = k < 4 ? k / 2 : k == 4 ? 2 : 3;
        const size_t share = k < 4 ? k % 2 : k == 6 ? 1 : 0;
        record[item][share] =
            (record[item][share] & ~mask) | (((bit >> k) & 1) << (bit % 64));
      }
    }
    DzkpTestAccess::setRecords(s, records);
    for (size_t start : {0U, 64U})
      for (size_t count :
           {2U, 3U, 63U, 64U, 65U, 127U, 128U, 129U, 511U, 512U, 513U, 1025U}) {
        const size_t groups = (count + 7) / 8;
        std::vector<uint64_t> u(32 * groups), v(32 * groups);
        for (size_t group = 0; group < groups; ++group)
          for (size_t slot = 0; slot < 8; ++slot) {
            const size_t j = slot * groups + group;
            if (j >= count) continue;
            const auto& record = records[(start + j) / 64];
            auto bit = [&](size_t item, size_t share) {
              return (record[item][share] >> ((start + j) % 64)) & 1;
            };
            const auto a = bit(0, 0), c = bit(1, 0);
            auto g = dzkp::LiftU(a, c, (a & c) ^ bit(2, 0) ^ bit(3, 0));
            const auto h = dzkp::LiftV(bit(1, 1), bit(0, 1), bit(3, 1));
            for (size_t k = 0; k < 4; ++k) {
              u[32 * group + 4 * slot + k] =
                  (__uint128_t(g[k]) * (uint64_t{1} << (group % 32))) % kPrime;
              v[32 * group + 4 * slot + k] = h[k];
            }
          }
        const auto proof = DzkpTestAccess::firstPolynomial(s, start, count);
        for (uint64_t r : {0U, 5U, 19U}) {
          const auto weights = OracleWeights(32, r);
          const auto fu =
              DzkpTestAccess::firstFold(s, start, count, 0, true, r);
          const auto fv =
              DzkpTestAccess::firstFold(s, start, count, 1, false, r);
          uint64_t expected = 0;
          for (size_t j = 0; j < groups; ++j) {
            const auto x =
                OracleDot(absl::MakeConstSpan(u).subspan(32 * j, 32), weights);
            const auto y =
                OracleDot(absl::MakeConstSpan(v).subspan(32 * j, 32), weights);
            ASSERT_EQ(fu[j], x);
            ASSERT_EQ(fv[j], y);
            expected = (expected + __uint128_t(x) * y) % kPrime;
          }
          EXPECT_EQ(dzkp::Evaluate(proof, r), expected);
        }
      }
  });
}

TEST_P(Dzkp, EveryWidthStridesPackingSnapshotAndReuse) {
  SpdzWiseIo io(FM64, 3);
  for (size_t width = 1; width <= 64; ++width) {
    const auto x = Plain(67, width), y = Plain(67, width, 31);
    const auto xs = io.toBooleanShares(x, width),
               ys = io.toBooleanShares(y, width);
    const auto results = utils::simulate(3, [&](const auto& link) {
      SPUContext ctx(Config(), link);
      registerArithmeticPrototype(&ctx, link);
      auto* s = ctx.prot()->getState<SpdzWiseState>();
      Value a(xs[link->Rank()], DT_U64), b(ys[link->Rank()], DT_U64);
      Begin(s, {a, b});
      a = import_s(&ctx, a);
      b = import_s(&ctx, b);
      // Accumulate partial words across distinct strided calls.
      auto left = a.data().slice({0}, {67}, {2});
      auto right = b.data().slice({0}, {67}, {2});
      auto z = s->booleanBinary(left, right, true, false);
      auto ignored =
          s->booleanBinary(a.data().slice({1}, {2}, {1}),
                           b.data().slice({1}, {2}, {1}), true, false);
      EXPECT_EQ(s->pendingBooleanBits(), 35 * width);
      // A later mutation cannot rewrite the online proof witness.
      a.data().data<RepShare>()[0][0] ^= 1;
      s->checkBoolean();
      EXPECT_EQ(s->pendingBooleanBits(), 0);
      EXPECT_EQ(s->booleanChecks(), 1);
      s->checkBoolean();
      EXPECT_EQ(s->booleanChecks(), 1);
      s->prepareOutputs(&ctx, {"out"}, {Value(z, DT_U64)});
      s->commit();
      auto output = s->exportedValue("out").data();
      Begin(s, {Value(z, DT_U64)});
      s->booleanBinary(z, z, true, false);
      s->finalize();
      EXPECT_EQ(s->booleanChecks(), 2);
      return output;
    });
    const auto actual = io.fromShares(results);
    for (size_t j = 0; j < 34; ++j)
      EXPECT_EQ(actual.data<uint64_t>()[j],
                x.data<uint64_t>()[2 * j] & y.data<uint64_t>()[2 * j]);
  }
}

TEST_P(Dzkp, EmptySingleAndProofBatchBoundary) {
  std::vector<size_t> counts{0, 1, dzkp::kBatchBits / 64,
                             dzkp::kBatchBits / 64 + 1};
  counts.push_back(dzkp::kWindowBatches * dzkp::kBatchBits / 64 + 1);
  for (size_t count : counts) {
    utils::simulate(3, [&](const auto& link) {
      SPUContext ctx(Config(), link);
      registerArithmeticPrototype(&ctx, link);
      auto* s = ctx.prot()->getState<SpdzWiseState>();
      Begin(s);
      const auto x =
          s->publicBoolean(Plain(count, 64).as(makeType<Pub2kTy>(FM64)));
      s->booleanBinary(x, x, true, false);
      s->finalize();
      EXPECT_EQ(s->booleanChecks(), count ? 1 : 0);
    });
  }
}

TEST_P(Dzkp, WitnessFaultsAtEveryPartyBlockOpeningAndExport) {
  for (size_t party = 0; party < 3; ++party)
    for (size_t item = 0; item < 4; ++item)
      for (bool consistent : {false, true}) {
        utils::simulate(3, [&](const auto& link) {
          SPUContext ctx(Config(), link);
          registerArithmeticPrototype(&ctx, link);
          auto* s = ctx.prot()->getState<SpdzWiseState>();
          Begin(s);
          // x=y=all-one gives a nonzero cross-term for input bit faults.
          auto p = Plain(65, 7).as(makeType<Pub2kTy>(FM64));
          std::fill_n(p.data<uint64_t>(), p.numel(), 127);
          auto x = s->publicBoolean(p).as(makeType<BShrTy>(s->session(), 7));
          // Every replicated component is one. Changing an input component
          // changes at least one adjacent prover's relation.
          for (int64_t j = 0; j < x.numel(); ++j)
            x.data<RepShare>()[j] = {127, 127};
          const auto z = s->booleanBinary(x, x, true, false);
          DzkpTestAccess::corrupt(s, party, item, 65 * 7 - 1, consistent);
          bool opened = false;
          DzkpTestAccess::observeOpening(s, &opened);
          EXPECT_ANY_THROW(s->b2a(z));
          EXPECT_FALSE(opened);
          EXPECT_TRUE(s->failed());
          EXPECT_ANY_THROW(s->exportedValue("out"));
          EXPECT_ANY_THROW(Begin(s));
        });
      }
}

TEST_P(Dzkp, MetadataAndCounterFailures) {
  for (int kind : {0, 1, 2})
    utils::simulate(3, [&](const auto& link) {
      SPUContext ctx(Config(), link);
      registerArithmeticPrototype(&ctx, link);
      auto* s = ctx.prot()->getState<SpdzWiseState>();
      Begin(s);
      auto x = s->publicBoolean(Plain(1, 64).as(makeType<Pub2kTy>(FM64)));
      s->booleanBinary(x, x, true, false);
      if (kind == 0 && link->Rank() == 0) DzkpTestAccess::setBatchCounter(s, 1);
      if (kind == 1) DzkpTestAccess::setBatchCounter(s, UINT64_MAX);
      if (kind == 2 && link->Rank() == 1) {
        DzkpTestAccess::clearCount(s);
      }
      EXPECT_ANY_THROW(s->finalize());
      EXPECT_TRUE(s->failed());
    });
}

TEST_P(Dzkp, SingleBitAndSmallFinalProofInBothArithmeticDomains) {
  for (auto domain : {SpdzWiseConfig::FIELD, SpdzWiseConfig::RING}) {
    utils::simulate(3, [&](const auto& link) {
      auto config = Config();
      config.spdzwise_config.domain = domain;
      SPUContext ctx(config, link);
      registerArithmeticPrototype(&ctx, link);
      auto* s = ctx.prot()->getState<SpdzWiseState>();
      Begin(s);
      for (size_t count : {1U, 2U, 3U, 4U, 5U}) {
        auto p = Plain(count, 1).as(makeType<Pub2kTy>(FM64));
        auto x = s->publicBoolean(p).as(makeType<BShrTy>(s->session(), 1));
        s->booleanBinary(x, x, true, false);
        EXPECT_EQ(s->pendingBooleanBits(), count);
        s->checkBoolean();
      }
      EXPECT_EQ(s->booleanChecks(), 5);
    });
  }
}

TEST_P(Dzkp, BackendDisagreementRejectedBeforeOnlineWork) {
  utils::simulate(3, [&](const auto& link) {
    auto config = Config();
    if (link->Rank() == 1)
      config.spdzwise_config.boolean_verification = SpdzWiseConfig::ABFL;
    SPUContext ctx(config, link);
    registerArithmeticPrototype(&ctx, link);
    auto* s = ctx.prot()->getState<SpdzWiseState>();
    EXPECT_ANY_THROW(Begin(s));
    EXPECT_TRUE(s->failed());
  });
}

// Decorate the transport, never add fault branches to production code.
class DzkpFaultChannel : public yacl::link::transport::IChannel {
  std::shared_ptr<yacl::link::transport::IChannel> inner_;
  std::string phase_;
  int fault_;
  std::shared_ptr<std::atomic<size_t>> hits_;
  std::string replay_;
  bool changed_ = false;
  yacl::Buffer change(yacl::Buffer value) {
    const std::string_view bytes(value);
    if (bytes.substr(0, 6) != "DZKP2/") return value;
    const auto colon = bytes.find(':', 6);
    if (colon == std::string_view::npos) return value;
    const auto length = std::stoull(std::string(bytes.substr(6, colon - 6)));
    const auto context = bytes.substr(colon + 1, length);
    if (context.size() < phase_.size() ||
        context.substr(context.size() - phase_.size()) != phase_)
      return value;
    const size_t payload =
        colon + 1 + length + 1 +
        (((fault_ == 2 || fault_ == 4) && phase_ == "/fs/proof") ? 128 : 0);
    if (fault_ == 3) {
      if (replay_.empty()) {
        replay_ = std::string(bytes);
        return value;
      }
      if (hits_->fetch_add(1) == 0)
        return yacl::Buffer(replay_.data(), replay_.size());
      return value;
    }
    if (changed_) return value;
    changed_ = true;
    hits_->fetch_add(1);
    if (fault_ == 1) return yacl::Buffer(value.data(), value.size() - 1);
    if (fault_ == 2) {
      // p is not a canonical field element.
      for (size_t j = 0; j < 8; ++j)
        value.data<char>()[payload + j] = char(kPrime >> (8 * j));
    } else
      value.data<char>()[payload] ^= 1;
    return value;
  }

 public:
  DzkpFaultChannel(std::shared_ptr<yacl::link::transport::IChannel> inner,
                   std::string phase, int fault,
                   std::shared_ptr<std::atomic<size_t>> hits)
      : inner_(std::move(inner)),
        phase_(std::move(phase)),
        fault_(fault),
        hits_(std::move(hits)) {}
  void SendAsync(const std::string& k, yacl::Buffer v) override {
    inner_->SendAsync(k, change(std::move(v)));
  }
  void SendAsyncThrottled(const std::string& k, yacl::Buffer v) override {
    inner_->SendAsyncThrottled(k, change(std::move(v)));
  }
  void Send(const std::string& k, yacl::ByteContainerView v) override {
    const auto b = change(yacl::Buffer(v));
    inner_->Send(k, yacl::ByteContainerView(b));
  }
  yacl::Buffer Recv(const std::string& k) override { return inner_->Recv(k); }
  void SetRecvTimeout(uint64_t t) override { inner_->SetRecvTimeout(t); }
  uint64_t GetRecvTimeout() const override { return inner_->GetRecvTimeout(); }
  void WaitLinkTaskFinish() override { inner_->WaitLinkTaskFinish(); }
  void Abort() override { inner_->Abort(); }
  void SetThrottleWindowSize(size_t s) override {
    inner_->SetThrottleWindowSize(s);
  }
  void TestSend(uint32_t t) override { inner_->TestSend(t); }
  void TestRecv() override { inner_->TestRecv(); }
  void SetChunkParallelSendSize(size_t s) override {
    inner_->SetChunkParallelSendSize(s);
  }
};

TEST_P(Dzkp, WireProofChallengeSumFinalFaultsAndReplay) {
  const std::vector<const char*> phases{"/and", "/fs/proof", "/final"};
  for (size_t party = 0; party < 3; ++party)
    for (const auto* phase : phases)
      for (int fault : {0, 1, 2, 3, 4}) {
        if (fault == 4 && (std::string_view(phase) != "/fs/proof")) continue;
        auto hits = std::make_shared<std::atomic<size_t>>(0);
        utils::simulate(3, [&](const auto& base) {
          yacl::link::ContextDesc desc;
          desc.id = base->Id();
          std::vector<std::shared_ptr<yacl::link::transport::IChannel>>
              channels(3);
          for (size_t peer = 0; peer < 3; ++peer) {
            desc.parties.push_back({std::to_string(peer), "memory"});
            if (peer == base->Rank()) continue;
            // Alter only one recipient, including equivocation in public proof
            // messages.
            if (base->Rank() == party &&
                (((fault == 0 || fault == 2 || fault == 4) &&
                  std::string_view(phase) == "/fs/proof") ||
                 peer ==
                     (party + (std::string_view(phase) == "/and" ? 2 : 1)) % 3))
              channels[peer] = std::make_shared<DzkpFaultChannel>(
                  base->GetChannel(peer), phase, fault, hits);
            else
              channels[peer] = base->GetChannel(peer);
          }
          auto link = std::make_shared<yacl::link::Context>(desc, base->Rank(),
                                                            channels, nullptr);
          link->SetRecvTimeout(3000);
          SPUContext ctx(Config(), link);
          registerArithmeticPrototype(&ctx, link);
          auto* s = ctx.prot()->getState<SpdzWiseState>();
          Begin(s);
          const auto x =
              s->publicBoolean(Plain(2, 7).as(makeType<Pub2kTy>(FM64)))
                  .as(makeType<BShrTy>(s->session(), 7));
          bool opened = false;
          DzkpTestAccess::observeOpening(s, &opened);
          EXPECT_ANY_THROW({
            if (fault == 3) {
              s->booleanBinary(x, x, true, false);
              s->checkBoolean();
            }
            const auto z = s->booleanBinary(x, x, true, false);
            s->b2a(z);
          });
          EXPECT_FALSE(opened);
          EXPECT_TRUE(s->failed());
          EXPECT_ANY_THROW(s->exportedValue("out"));
        });
        EXPECT_GT(hits->load(), 0) << phase << " " << fault << " " << party;
      }
}
INSTANTIATE_TEST_SUITE_P(Backends, Dzkp,
                         ::testing::Values(SpdzWiseConfig::DZKP_USS23));
}  // namespace
}  // namespace spu::mpc::spdzwise
