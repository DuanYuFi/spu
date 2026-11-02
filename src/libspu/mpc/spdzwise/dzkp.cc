// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// https://www.apache.org/licenses/LICENSE-2.0

#include "libspu/mpc/spdzwise/dzkp.h"

#include <cstring>
#include <limits>

#include "yacl/crypto/hash/blake3.h"
#include "yacl/link/algorithm/allgather.h"

#include "libspu/core/parallel_utils.h"

namespace spu::mpc::spdzwise {
namespace {
std::string Hash(std::string_view context, std::string_view value) {
  yacl::crypto::Blake3Hash hash;
  hash.Update("SPDZWISE-DZKP_USS23-v2/" + std::to_string(context.size()) + ":" +
              std::string(context));
  hash.Update(value);
  const auto digest = hash.CumulativeHash();
  return {reinterpret_cast<const char*>(digest.data()), digest.size()};
}

// Explicit little-endian encoding, also used for packed binary words.
std::string Words(absl::Span<const uint64_t> words) {
  std::string bytes(words.size() * 8, '\0');
  for (size_t i = 0; i < words.size(); ++i)
    for (size_t j = 0; j < 8; ++j) bytes[8 * i + j] = char(words[i] >> (8 * j));
  return bytes;
}
uint64_t ReadWord(const char* bytes) {
  uint64_t word = 0;
  for (size_t j = 0; j < 8; ++j)
    word |= uint64_t(static_cast<unsigned char>(bytes[j])) << (8 * j);
  return word;
}
uint64_t Mask(size_t width) {
  return width == 64 ? UINT64_MAX : (uint64_t{1} << width) - 1;
}
std::string Prefix(const std::string& context) {
  return "DZKP2/" + std::to_string(context.size()) + ":" + context + "/";
}
}  // namespace

namespace dzkp {
uint64_t Evaluate(absl::Span<const uint64_t> c, uint64_t r) {
  uint64_t out = 0;
  for (size_t i = c.size(); i-- > 0;) out = Add(Mul(out, r), c[i]);
  return out;
}

Polynomial Interpolate(absl::Span<const uint64_t> values, size_t first) {
  Polynomial out(values.size());
  for (size_t j = 0; j < values.size(); ++j) {
    Polynomial basis{1};
    uint64_t denominator = 1;
    for (size_t k = 0; k < values.size(); ++k) {
      if (k == j) continue;
      Polynomial next(basis.size() + 1);
      for (size_t t = 0; t < basis.size(); ++t) {
        next[t] = Sub(next[t], Mul(first + k, basis[t]));
        next[t + 1] = Add(next[t + 1], basis[t]);
      }
      basis.swap(next);
      denominator = Mul(denominator, Sub(first + j, first + k));
    }
    const auto scale = Mul(values[j], Inv(denominator));
    for (size_t k = 0; k < basis.size(); ++k)
      out[k] = Add(out[k], Mul(scale, basis[k]));
  }
  return out;
}

std::array<uint64_t, 4> LiftU(uint64_t a, uint64_t c, uint64_t e) {
  const auto sign = Sub(1, 2 * e);
  return {Neg(Mul(2 * a * c, sign)), Mul(c, sign), Mul(a, sign),
          Neg(Mul((kPrime + 1) / 2, sign))};
}
std::array<uint64_t, 4> LiftV(uint64_t b, uint64_t d, uint64_t f) {
  const auto sign = Sub(1, 2 * f);
  return {Mul(b * d, sign), Mul(d, sign), Mul(b, sign), sign};
}
namespace {
using Matrix = std::vector<uint64_t>;
using Basis = std::vector<Polynomial>;
const Basis& OrdinaryBasis(size_t lambda) {
  static const auto bases = [] {
    std::array<Basis, 2> all;
    for (size_t k = 0; k < 2; ++k) {
      const size_t n = std::array<size_t, 2>{8, 32}[k];
      all[k].resize(n);
      for (size_t j = 0; j < n; ++j) {
        std::vector<uint64_t> unit(n);
        unit[j] = 1;
        all[k][j] = Interpolate(unit, 1);
      }
    }
    return all;
  }();
  SPU_ENFORCE(lambda == 8 || lambda == 32);
  return bases[lambda == 8 ? 0 : 1];
}

// Sum up to 32 canonical products before reduction: 32*(p-1)^2 < 2^127.
// Two Mersenne folds are needed; the first fold can exceed uint64_t.
uint64_t ReduceWide(__uint128_t x) {
  const auto folded = (x & kPrime) + (x >> 61);
  const auto reduced = uint64_t(folded & kPrime) + uint64_t(folded >> 61);
  return reduced >= kPrime ? reduced - kPrime : reduced;
}

Polynomial FromGram(const Matrix& gram, size_t lambda) {
  Polynomial out(2 * lambda - 1);
  const auto& basis = OrdinaryBasis(lambda);
  Matrix intermediate(lambda * lambda);
  // B^T M B: cubic work, rather than expanding all lambda^4 products.
  for (size_t a = 0; a < lambda; ++a)
    for (size_t j = 0; j < lambda; ++j) {
      __uint128_t sum = 0;
      for (size_t i = 0; i < lambda; ++i)
        sum += __uint128_t(basis[i][a]) * gram[i * lambda + j];
      intermediate[a * lambda + j] = ReduceWide(sum);
    }
  for (size_t a = 0; a < lambda; ++a)
    for (size_t b = 0; b < lambda; ++b) {
      __uint128_t sum = 0;
      for (size_t j = 0; j < lambda; ++j)
        sum += __uint128_t(intermediate[a * lambda + j]) * basis[j][b];
      out[a + b] = Add(out[a + b], ReduceWide(sum));
    }
  return out;
}
}  // namespace

Polynomial RoundPolynomial(absl::Span<const uint64_t> u,
                           absl::Span<const uint64_t> v, uint64_t eta,
                           uint64_t tau, size_t lambda) {
  SPU_ENFORCE(u.size() == v.size() && !u.empty() && u.size() % lambda == 0);
  if (u.size() == lambda) {
    std::vector<uint64_t> a{eta}, b{tau};
    a.insert(a.end(), u.begin(), u.end());
    b.insert(b.end(), v.begin(), v.end());
    const auto p = Interpolate(a, 0), q = Interpolate(b, 0);
    Polynomial out(2 * lambda + 1);
    for (size_t i = 0; i <= lambda; ++i)
      for (size_t j = 0; j <= lambda; ++j)
        out[i + j] = Add(out[i + j], Mul(p[i], q[j]));
    return out;
  }
  const size_t groups = u.size() / lambda;
  constexpr size_t kTileGroups = 4096;
  const size_t tiles = (groups + kTileGroups - 1) / kTileGroups;
  std::vector<Matrix> partials(tiles, Matrix(lambda * lambda));
  yacl::parallel_for(0, tiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t tile = begin; tile < end; ++tile) {
      auto& sum = partials[tile];
      const auto stop = std::min(groups, (tile + 1) * kTileGroups);
      for (size_t block = tile * kTileGroups; block < stop; block += 32)
        for (size_t i = 0; i < lambda; ++i)
          for (size_t j = 0; j < lambda; ++j) {
            __uint128_t wide = 0;
            for (size_t g = block; g < std::min(stop, block + 32); ++g)
              wide += __uint128_t(u[lambda * g + i]) * v[lambda * g + j];
            sum[lambda * i + j] = Add(sum[lambda * i + j], ReduceWide(wide));
          }
    }
  });
  Matrix gram(lambda * lambda);
  for (const auto& part : partials)
    for (size_t j = 0; j < gram.size(); ++j) gram[j] = Add(gram[j], part[j]);
  return FromGram(gram, lambda);
}
std::vector<uint64_t> FoldVector(absl::Span<const uint64_t> values, uint64_t r,
                                 uint64_t mask, size_t lambda) {
  SPU_ENFORCE(!values.empty() && values.size() % lambda == 0);
  if (values.size() == lambda) {
    std::vector<uint64_t> nodes{mask};
    nodes.insert(nodes.end(), values.begin(), values.end());
    return {Evaluate(Interpolate(nodes, 0), r)};
  }
  std::vector<uint64_t> weights(lambda);
  for (size_t j = 0; j < lambda; ++j)
    weights[j] = Evaluate(OrdinaryBasis(lambda)[j], r);
  std::vector<uint64_t> folded(values.size() / lambda);
  yacl::parallel_for(0, folded.size(), 4096, [&](int64_t begin, int64_t end) {
    for (int64_t g = begin; g < end; ++g) {
      __uint128_t sum = 0;
      for (size_t j = 0; j < lambda; ++j)
        sum += __uint128_t(weights[j]) * values[lambda * g + j];
      folded[g] = ReduceWide(sum);
    }
  });
  return folded;
}
uint64_t InitialTarget(size_t count) {
  const size_t groups = (count + 7) / 8;
  uint64_t weight = 0;
  for (size_t slot = 0; slot < 8; ++slot) {
    const size_t n =
        std::min(groups, count > slot * groups ? count - slot * groups : 0);
    weight += (n / 32) * uint64_t(UINT32_MAX) + ((uint64_t{1} << (n % 32)) - 1);
  }
  // Each residual is 0 or 1 with positive weight <= 2^31; sum < p.
  return Neg(Mul(weight, (kPrime + 1) / 2));
}
}  // namespace dzkp

DzkpState::DzkpState(std::shared_ptr<yacl::link::Context> link,
                     std::function<std::string(std::string_view)> tag)
    : link_(std::move(link)),
      tag_(std::move(tag)),
      online_prg_(link_),
      proof_prg_(link_) {}

void DzkpState::requireAll(bool ok, const std::string& context) {
  // Propagate a locally detected error before throwing on the calling thread.
  for (size_t round = 0; round < 2; ++round) {
    const auto id = context + "/status/" + std::to_string(round);
    const std::string status = Prefix(id) + (ok ? "1" : "0");
    const auto peers =
        yacl::link::AllGather(link_, yacl::ByteContainerView(status), id);
    for (const auto& peer : peers)
      ok &= std::string_view(peer) == Prefix(id) + "1";
  }
  SPU_ENFORCE(ok, "DZKP_USS23 verification failed: {}", context);
}

std::vector<yacl::Buffer> DzkpState::publicGather(std::string_view bytes,
                                                  const std::string& context) {
  const auto prefix = Prefix(context);
  const auto frame = prefix + std::string(bytes);
  auto buffers =
      yacl::link::AllGather(link_, yacl::ByteContainerView(frame), context);
  std::string transcript;
  bool ok = true;
  for (const auto& buffer : buffers) {
    const auto view = std::string_view(buffer);
    ok &=
        view.size() >= prefix.size() && view.substr(0, prefix.size()) == prefix;
    transcript += std::to_string(buffer.size()) + ":";
    transcript.append(std::string_view(buffer));
  }
  const auto digest = Prefix(context + "/views") + Hash(context, transcript);
  const auto views = yacl::link::AllGather(
      link_, yacl::ByteContainerView(digest), context + "/views");
  for (const auto& view : views) ok &= std::string_view(view) == digest;
  requireAll(ok, context + "/agreement");
  for (auto& buffer : buffers) {
    const auto payload =
        std::string(std::string_view(buffer).substr(prefix.size()));
    buffer = yacl::Buffer(payload.data(), payload.size());
  }
  return buffers;
}

void DzkpState::sendFields(size_t peer, const std::vector<uint64_t>& words,
                           const std::string& context) {
  link_->SendAsync(
      peer, yacl::ByteContainerView(Prefix(context) + Words(words)), context);
}
std::vector<uint64_t> DzkpState::receiveFields(size_t peer, size_t count,
                                               const std::string& context,
                                               bool& ok) {
  const auto bytes = link_->Recv(peer, context);
  const auto prefix = Prefix(context);
  std::vector<uint64_t> values(count);
  if (size_t(bytes.size()) != prefix.size() + 8 * count ||
      std::string_view(bytes).substr(0, prefix.size()) != prefix) {
    ok = false;
    return values;
  }
  for (size_t j = 0; j < count; ++j) {
    const auto word = ReadWord(bytes.data<char>() + prefix.size() + 8 * j);
    ok &= word < kPrime;
    values[j] = word < kPrime ? word : 0;
  }
  return values;
}

NdArrayRef DzkpState::andBB(const NdArrayRef& x, const NdArrayRef& y,
                            const std::string& session) {
  const size_t width = std::min(x.eltype().as<BShrTy>()->nbits(),
                                y.eltype().as<BShrTy>()->nbits());
  SPU_ENFORCE(width >= 1 && width <= 64 && x.shape() == y.shape(),
              "DZKP_USS23 invalid AND shape/width");
  const size_t count = x.numel();
  SPU_ENFORCE(count <= (SIZE_MAX - total_bits_) / width &&
                  count <= (SIZE_MAX - bits_) / width && count <= SIZE_MAX / 8,
              "DZKP_USS23 AND count overflow");
  NdArrayRef out(makeType<BShrTy>(session, width), x.shape());
  layout_ += fmt::format("{}:{};", x.shape(), width);
  if (!count) return out;
  const auto mask = Mask(width);
  const NdArrayView<RepShare> xv(x), yv(y);
  std::vector<uint64_t> first(count), second(count), sent(count);
  online_prg_.fillPrssPair(first.data(), second.data(), count,
                           PrgState::GenPrssCtrl::Both);
  for (size_t j = 0; j < count; ++j) {
    sent[j] = ((xv[j][0] & yv[j][0]) ^ (xv[j][0] & yv[j][1]) ^
               (xv[j][1] & yv[j][0]) ^ first[j] ^ second[j]) &
              mask;
  }
  const auto context = tag_("dzkp/and");
  const auto prefix = Prefix(context);
  link_->SendAsync(link_->PrevRank(),
                   yacl::ByteContainerView(prefix + Words(sent)), context);
  const auto received = link_->Recv(link_->NextRank(), context);
  bool valid = size_t(received.size()) == prefix.size() + count * 8 &&
               std::string_view(received).substr(0, prefix.size()) == prefix;
  if (valid)
    for (size_t j = 0; j < count; ++j)
      valid &= (ReadWord(received.data<char>() + prefix.size() + 8 * j) &
                ~mask) == 0;
  requireAll(valid, context + "/received");
  const size_t new_bits = bits_ + count * width;
  records_.resize(new_bits / 64 + (new_bits % 64 != 0));
  auto* z = out.data<RepShare>();
  for (size_t j = 0; j < count; ++j) {
    const auto next = ReadWord(received.data<char>() + prefix.size() + 8 * j);
    z[j] = {sent[j], next};
    const Record record{xv[j], yv[j], z[j], RepShare{first[j], second[j]}};
    const size_t offset = bits_ % 64, index = bits_ / 64;
    for (size_t k = 0; k < 4; ++k) {
      for (size_t share = 0; share < 2; ++share) {
        const auto word = record[k][share] & mask;
        records_[index][k][share] |= word << offset;
        if (offset + width > 64)
          records_[index + 1][k][share] |= word >> (64 - offset);
      }
    }
    bits_ += width;
  }
  total_bits_ += count * width;
  return out;
}

void DzkpState::freeze(const std::string& context) {
  // Each digest goes only to a holder of that same replicated component.
  // Hash incrementally: no second full-size copy of the record queue.
  yacl::crypto::Blake3Hash first, second;
  first.Update(context);
  second.Update(context);
  for (const auto& record : records_) {
    std::array<uint64_t, 4> a, b;
    for (size_t j = 0; j < 4; ++j) {
      a[j] = record[j][0];
      b[j] = record[j][1];
    }
    first.Update(Words(a));
    second.Update(Words(b));
  }
  const auto a = first.CumulativeHash(), b = second.CumulativeHash();
  frozen_[0] = std::string(reinterpret_cast<const char*>(a.data()), a.size());
  frozen_[1] = std::string(reinterpret_cast<const char*>(b.data()), b.size());
  link_->SendAsync(link_->PrevRank(), yacl::ByteContainerView(a), context);
  const auto received = link_->Recv(link_->NextRank(), context);
  requireAll(
      std::string_view(received) ==
          std::string_view(reinterpret_cast<const char*>(b.data()), b.size()),
      context);
}

dzkp::Polynomial DzkpState::firstPolynomial(size_t start, size_t count) const {
  const size_t groups = (count + 7) / 8;
  std::array<int64_t, 1024> sums{};
  // Eight strata of gates. A 64-lane word holds 64 polynomial groups.
  auto word = [&](size_t item, size_t share, size_t at, size_t n) {
    if (!n) return uint64_t{0};
    uint64_t out = records_[at / 64][item][share] >> (at % 64);
    if (at % 64 && n > 64 - at % 64)
      out |= records_[at / 64 + 1][item][share] << (64 - at % 64);
    return out & Mask(n);
  };
  auto weighted = [](uint64_t x) {
    return int64_t(x & UINT32_MAX) + int64_t(x >> 32);
  };
  for (size_t g = 0; g < groups; g += 64) {
    std::array<uint64_t, 32> u{}, v{}, eu{}, fv{};
    for (size_t slot = 0; slot < 8; ++slot) {
      const size_t at = slot * groups + g;
      const size_t n =
          at < count ? std::min({size_t{64}, groups - g, count - at}) : 0;
      const auto valid = n ? Mask(n) : 0;
      const auto a = word(0, 0, start + at, n), c = word(1, 0, start + at, n);
      const auto b = word(1, 1, start + at, n), d = word(0, 1, start + at, n);
      const auto e =
          (a & c) ^ word(2, 0, start + at, n) ^ word(3, 0, start + at, n);
      const auto f = word(3, 1, start + at, n);
      const std::array<uint64_t, 4> left{a & c, c, a, valid},
          right{b & d, d, b, valid};
      for (size_t j = 0; j < 4; ++j) {
        u[4 * slot + j] = left[j];
        v[4 * slot + j] = right[j];
        eu[4 * slot + j] = e;
        fv[4 * slot + j] = f;
      }
    }
    for (size_t i = 0; i < 32; ++i)
      for (size_t j = 0; j < 32; ++j) {
        const auto lanes = u[i] & v[j];
        sums[32 * i + j] +=
            weighted(lanes) - 2 * weighted(lanes & (eu[i] ^ fv[j]));
      }
  }
  const std::array<uint64_t, 4> scale{Neg(2), 1, 1, Neg((kPrime + 1) / 2)};
  dzkp::Matrix gram(1024);
  for (size_t i = 0; i < 32; ++i)
    for (size_t j = 0; j < 32; ++j)
      gram[32 * i + j] = Mul(scale[i % 4], FromSigned(sums[32 * i + j]));
  return dzkp::FromGram(gram, 32);
}
std::vector<uint64_t> DzkpState::firstVector(size_t start, size_t count,
                                             size_t share, bool is_u) const {
  SPU_ENFORCE(count <= 8);
  std::vector<uint64_t> out(32);
  for (size_t j = 0; j < count; ++j) {
    const auto& rec = records_[(start + j) / 64];
    auto bit = [&](size_t item) {
      return (rec[item][share] >> ((start + j) % 64)) & 1;
    };
    const auto a = bit(0), c = bit(1);
    const auto values = is_u ? dzkp::LiftU(a, c, (a & c) ^ bit(2) ^ bit(3))
                             : dzkp::LiftV(c, a, bit(3));
    std::copy(values.begin(), values.end(), out.begin() + 4 * j);
  }
  return out;
}
std::vector<uint64_t> DzkpState::firstFold(size_t start, size_t count,
                                           size_t share, bool is_u,
                                           uint64_t r) const {
  const size_t groups = (count + 7) / 8;
  std::array<std::array<uint64_t, 8>, 8> lookup{};
  const auto& basis = dzkp::OrdinaryBasis(32);
  for (size_t slot = 0; slot < 8; ++slot) {
    std::array<uint64_t, 4> weights;
    for (size_t j = 0; j < 4; ++j)
      weights[j] = dzkp::Evaluate(basis[slot * 4 + j], r);
    for (size_t key = 0; key < 8; ++key) {
      const auto values = is_u ? dzkp::LiftU(key & 1, (key >> 1) & 1, key >> 2)
                               : dzkp::LiftV(key & 1, (key >> 1) & 1, key >> 2);
      for (size_t j = 0; j < 4; ++j)
        lookup[slot][key] = Add(lookup[slot][key], Mul(weights[j], values[j]));
    }
  }
  std::vector<uint64_t> folded(groups);
  yacl::parallel_for(0, groups, 4096, [&](int64_t begin, int64_t end) {
    for (int64_t g = begin; g < end; ++g) {
      uint64_t sum = 0;
      for (size_t slot = 0; slot < 8; ++slot) {
        const size_t at = slot * groups + g;
        if (at >= count) continue;
        const auto& rec = records_[(start + at) / 64];
        const auto shift = (start + at) % 64;
        const auto a = (rec[0][share] >> shift) & 1,
                   c = (rec[1][share] >> shift) & 1;
        const auto rho = (rec[3][share] >> shift) & 1;
        const auto third =
            is_u ? (a & c) ^ ((rec[2][share] >> shift) & 1) ^ rho : rho;
        const auto key =
            is_u ? a | (c << 1) | (third << 2) : c | (a << 1) | (third << 2);
        sum += lookup[slot][key];  // At most eight canonical terms, <2^64.
      }
      folded[g] = dzkp::ReduceWide(sum);
      if (is_u) folded[g] = Mul(folded[g], uint64_t{1} << (g % 32));
    }
  });
  return folded;
}

namespace {
struct FsRound {
  size_t lambda, groups, coefficients;
  bool final;
};
std::vector<FsRound> FsRounds(size_t count) {
  std::vector<FsRound> out;
  size_t length = 32 * ((count + 7) / 8);
  for (size_t round = 0;; ++round) {
    const size_t lambda = round ? dzkp::kLambda : dzkp::kFirstLambda;
    const size_t groups = (length + lambda - 1) / lambda;
    const bool final = groups == 1;
    out.push_back({lambda, groups, 2 * lambda - 1 + 2 * size_t(final), final});
    if (final) return out;
    length = groups;
  }
}
uint64_t FsChallenge(const std::string& transcript, const std::string& context,
                     size_t repeat, const FsRound& round) {
  for (uint64_t attempt = 0;; ++attempt) {
    SPU_ENFORCE(attempt != UINT64_MAX,
                "DZKP_USS23 FS challenge counter overflow");
    const auto digest =
        Hash(context + fmt::format("/repeat/{}/draw/{}", repeat, attempt),
             transcript);
    const auto r = ReadWord(digest.data()) & kPrime;
    if (r < kPrime && (r > round.lambda || (!round.final && r == 0))) return r;
  }
}
struct FsMasks {
  std::vector<uint64_t> u, v;
};
struct FsJob {
  size_t start, count;
  std::vector<FsRound> rounds;
  std::array<std::array<FsMasks, 2>, 3> masks;
};
}  // namespace

void DzkpState::checkFsWindow(size_t start, size_t window_bits,
                              const std::string& context) {
  const size_t rank = link_->Rank();
  std::vector<FsJob> jobs;
  size_t proof_bytes = 0, report_words = 0;
  // PRSS is consumed in a common deterministic order, before local parallel
  // work.
  for (size_t offset = 0; offset < window_bits; offset += dzkp::kBatchBits) {
    FsJob job;
    job.start = start + offset;
    job.count = std::min(dzkp::kBatchBits, window_bits - offset);
    job.rounds = FsRounds(job.count);
    size_t words = 4;  // three secret salt elements, then the final-vector mask
    for (const auto& round : job.rounds) words += round.coefficients;
    proof_bytes += 128 + 2 * (words - 4) * 8;
    report_words += 2 * (job.rounds.size() + 2);
    for (size_t prover = 0; prover < 3; ++prover)
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        std::vector<uint64_t> first(words), second(words);
        FillF61PrssPair(&proof_prg_, first, second);
        auto& masks = job.masks[prover][repeat];
        if (rank == prover) {
          masks.u = std::move(first);
          masks.v = std::move(second);
        } else if (rank == (prover + 2) % 3)
          masks.u = std::move(second);
        else
          masks.v = std::move(first);
      }
    jobs.push_back(std::move(job));
  }
  auto jobId = [&](size_t job, size_t prover) {
    return context + fmt::format("/batch/{}/prover/{}/m/{}", batches_ + job,
                                 prover, jobs[job].count);
  };
  auto commitment = [&](const std::string& id, size_t repeat, bool is_u,
                        const std::vector<uint64_t>& mask, size_t component) {
    return Hash(
        id + fmt::format("/repeat/{}/statement/{}", repeat, is_u ? "u" : "v"),
        frozen_[component] + Words(absl::MakeConstSpan(mask).first(3)));
  };
  // Every party generates only its own proof; the three prover roles run at
  // the same time. All batches in this bounded window share one exchange.
  std::string outgoing;
  for (size_t j = 0; j < jobs.size(); ++j) {
    const auto& job = jobs[j];
    const auto id = jobId(j, rank);
    std::array<std::vector<uint64_t>, 2> u, v;
    std::string header;
    for (size_t repeat = 0; repeat < 2; ++repeat) {
      const auto& masks = job.masks[rank][repeat];
      header += commitment(id, repeat, true, masks.u, 0);
      header += commitment(id, repeat, false, masks.v, 1);
      if (job.count <= 8) {
        u[repeat] = firstVector(job.start, job.count, 0, true);
        v[repeat] = firstVector(job.start, job.count, 1, false);
      }
    }
    outgoing += header;
    std::string transcript = Hash(id + "/fs-32-8-v1", header);
    size_t cursor = 4;
    for (size_t round = 0; round < job.rounds.size(); ++round) {
      const auto& spec = job.rounds[round];
      const auto round_id = id + "/round/" + std::to_string(round);
      const bool packed = round == 0 && job.count > 8;
      std::string messages;
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        const auto& masks = job.masks[rank][repeat];
        if (!packed) {
          u[repeat].resize(spec.groups * spec.lambda);
          v[repeat].resize(spec.groups * spec.lambda);
        }
        auto coefficients =
            packed ? firstPolynomial(job.start, job.count)
                   : dzkp::RoundPolynomial(u[repeat], v[repeat], masks.u[3],
                                           masks.v[3], spec.lambda);
        for (size_t k = 0; k < coefficients.size(); ++k)
          coefficients[k] = Sub(Sub(coefficients[k], masks.u[cursor + k]),
                                masks.v[cursor + k]);
        messages += Words(coefficients);
      }
      outgoing += messages;
      // Bind BOTH repetitions before deriving either challenge, including all
      // earlier rounds and salted commitments to the frozen witness copies.
      transcript = Hash(round_id, transcript + messages);
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        const auto& masks = job.masks[rank][repeat];
        const auto r = FsChallenge(transcript, round_id, repeat, spec);
        u[repeat] =
            packed ? firstFold(job.start, job.count, 0, true, r)
                   : dzkp::FoldVector(u[repeat], r, masks.u[3], spec.lambda);
        v[repeat] =
            packed ? firstFold(job.start, job.count, 1, false, r)
                   : dzkp::FoldVector(v[repeat], r, masks.v[3], spec.lambda);
      }
      cursor += spec.coefficients;
    }
  }
  SPU_ENFORCE(outgoing.size() == proof_bytes);
  const auto proofs = publicGather(outgoing, context + "/fs/proof");
  bool ok = true;
  for (const auto& proof : proofs) ok &= size_t(proof.size()) == proof_bytes;
  requireAll(ok, context + "/fs/length");
  // Reject malformed field encodings and mismatched witness commitments before
  // doing proof arithmetic. Other-side commitments remain hiding (183-bit
  // salt).
  for (size_t prover = 0; prover < 3; ++prover) {
    if (prover == rank) continue;
    const bool is_u = rank == (prover + 2) % 3;
    const auto bytes = std::string_view(proofs[prover]);
    size_t offset = 0;
    for (size_t j = 0; j < jobs.size(); ++j) {
      const auto& job = jobs[j];
      const auto id = jobId(j, prover);
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        const auto& masks = job.masks[prover][repeat];
        const auto expected = commitment(
            id, repeat, is_u, is_u ? masks.u : masks.v, is_u ? 1 : 0);
        ok &= bytes.substr(offset + repeat * 64 + (is_u ? 0 : 32), 32) ==
              expected;
      }
      offset += 128;
      for (const auto& spec : job.rounds)
        for (size_t k = 0; k < 2 * spec.coefficients; ++k, offset += 8)
          ok &= ReadWord(bytes.data() + offset) < kPrime;
    }
  }
  requireAll(ok, context + "/fs/canonical-and-statement");
  std::array<std::vector<uint64_t>, 3> reports;
  for (size_t prover = 0; prover < 3; ++prover) {
    if (prover == rank) continue;
    const bool is_u = rank == (prover + 2) % 3;
    const auto bytes = std::string_view(proofs[prover]);
    size_t offset = 0;
    auto& report = reports[prover];
    for (size_t j = 0; j < jobs.size(); ++j) {
      const auto& job = jobs[j];
      const auto id = jobId(j, prover);
      std::array<std::vector<uint64_t>, 2> values, residuals;
      std::array<uint64_t, 2> targets{};
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        targets[repeat] = is_u ? dzkp::InitialTarget(job.count) : 0;
        if (job.count <= 8)
          values[repeat] =
              firstVector(job.start, job.count, is_u ? 1 : 0, is_u);
      }
      std::string transcript =
          Hash(id + "/fs-32-8-v1", bytes.substr(offset, 128));
      offset += 128;
      size_t cursor = 4;
      for (size_t round = 0; round < job.rounds.size(); ++round) {
        const auto& spec = job.rounds[round];
        const auto round_id = id + "/round/" + std::to_string(round);
        const auto messages = bytes.substr(offset, 2 * spec.coefficients * 8);
        transcript = Hash(round_id, transcript + std::string(messages));
        for (size_t repeat = 0; repeat < 2; ++repeat) {
          const auto& masks = job.masks[prover][repeat];
          const auto& mask = is_u ? masks.u : masks.v;
          std::vector<uint64_t> coefficients(spec.coefficients);
          for (size_t k = 0; k < spec.coefficients; ++k)
            coefficients[k] =
                is_u ? Add(ReadWord(messages.data() +
                                    8 * (repeat * spec.coefficients + k)),
                           mask[cursor + k])
                     : mask[cursor + k];
          uint64_t sum = 0;
          for (size_t node = 1; node <= spec.lambda; ++node)
            sum = Add(sum, dzkp::Evaluate(coefficients, node));
          residuals[repeat].push_back(Sub(sum, targets[repeat]));
          const auto r = FsChallenge(transcript, round_id, repeat, spec);
          targets[repeat] = dzkp::Evaluate(coefficients, r);
          if (round == 0 && job.count > 8)
            values[repeat] =
                firstFold(job.start, job.count, is_u ? 1 : 0, is_u, r);
          else {
            values[repeat].resize(spec.groups * spec.lambda);
            values[repeat] =
                dzkp::FoldVector(values[repeat], r, mask[3], spec.lambda);
          }
        }
        offset += messages.size();
        cursor += spec.coefficients;
      }
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        report.insert(report.end(), residuals[repeat].begin(),
                      residuals[repeat].end());
        report.push_back(targets[repeat]);
        report.push_back(values[repeat][0]);
      }
    }
    SPU_ENFORCE(report.size() == report_words);
    const size_t peer = is_u ? (prover + 1) % 3 : (prover + 2) % 3;
    // Verifier-private residuals/evaluations go only to the other verifier.
    sendFields(peer, report,
               context + fmt::format("/fs/verifier/{}/final", prover));
  }
  for (size_t prover = 0; prover < 3; ++prover) {
    if (prover == rank) continue;
    const size_t peer =
        rank == (prover + 2) % 3 ? (prover + 1) % 3 : (prover + 2) % 3;
    const auto other = receiveFields(
        peer, report_words,
        context + fmt::format("/fs/verifier/{}/final", prover), ok);
    const auto& local = reports[prover];
    size_t offset = 0;
    for (const auto& job : jobs)
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        for (size_t round = 0; round < job.rounds.size(); ++round, ++offset)
          ok &= Add(local[offset], other[offset]) == 0;
        ok &= Mul(local[offset + 1], other[offset + 1]) ==
              Add(local[offset], other[offset]);
        offset += 2;
      }
  }
  requireAll(ok, context + "/fs/verified");
}

void DzkpState::check() {
  const auto context = tag_("dzkp/check");
  const auto descriptor =
      fmt::format("uss23:{}:{}:{}:{}:{}:{}:{}:{}", bits_, checks_, batches_,
                  dzkp::kFirstLambda, dzkp::kLambda, dzkp::kBatchBits,
                  dzkp::kRepetitions, layout_);
  bool ok = true;
  for (const auto& peer : publicGather(descriptor, context + "/descriptor"))
    ok &= std::string_view(peer) == descriptor;
  requireAll(ok, context + "/layout");
  if (!bits_) {
    layout_.clear();
    return;
  }
  SPU_ENFORCE(checks_ != UINT64_MAX, "DZKP_USS23 check counter overflow");
  freeze(context + "/copies");
  for (size_t start = 0; start < bits_;) {
    SPU_ENFORCE(batches_ != UINT64_MAX, "DZKP_USS23 batch counter overflow");
    const auto window =
        std::min(dzkp::kBatchBits * dzkp::kWindowBatches, bits_ - start);
    const auto n = (window + dzkp::kBatchBits - 1) / dzkp::kBatchBits;
    SPU_ENFORCE(n <= UINT64_MAX - batches_,
                "DZKP_USS23 batch counter overflow");
    checkFsWindow(start, window,
                  context + "/window/" + std::to_string(batches_));
    batches_ += n;
    start += window;
  }
  ++checks_;
  records_.clear();
  bits_ = 0;
  layout_.clear();
}
}  // namespace spu::mpc::spdzwise
