// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// https://www.apache.org/licenses/LICENSE-2.0
#pragma once

#include <functional>

#include "libspu/mpc/common/prg_state.h"
#include "libspu/mpc/spdzwise/replicated.h"

namespace spu::mpc::spdzwise {
namespace ring {
class ConversionTestAccess;
class MulA1BTestAccess;
}  // namespace ring

namespace dzkp {
inline constexpr size_t kFirstLambda = 32;
inline constexpr size_t kLambda = 8;
inline constexpr size_t kWindowBatches = 4;
inline constexpr size_t kBatchBits = 1 << 20;
inline constexpr size_t kRepetitions = 2;
using Polynomial = std::vector<uint64_t>;  // ascending coefficients
Polynomial Interpolate(absl::Span<const uint64_t> values, size_t first);
uint64_t Evaluate(absl::Span<const uint64_t> coefficients, uint64_t point);
std::array<uint64_t, 4> LiftU(uint64_t a, uint64_t c, uint64_t e);
std::array<uint64_t, 4> LiftV(uint64_t b, uint64_t d, uint64_t f);
// Local algebra for the 32/8 compressed proof.
Polynomial RoundPolynomial(absl::Span<const uint64_t> u,
                           absl::Span<const uint64_t> v, uint64_t eta,
                           uint64_t tau, size_t lambda);
std::vector<uint64_t> FoldVector(absl::Span<const uint64_t> values, uint64_t r,
                                 uint64_t mask, size_t lambda);
}  // namespace dzkp

// Efficient 3PC, USENIX '23, Appendix B.0.1. All networking is scheduled on
// the caller thread. No application opening API and no background work.
class DzkpState {
  friend class DzkpTestAccess;
  friend class BooleanTestAccess;
  friend class ring::ConversionTestAccess;
  friend class ring::MulA1BTestAccess;
  using Record = std::array<RepShare, 4>;  // x, y, z, original PRSS rho
  std::shared_ptr<yacl::link::Context> link_;
  std::function<std::string(std::string_view)> tag_;
  PrgState online_prg_, proof_prg_;
  std::array<std::string, 2> frozen_;
  std::vector<Record> records_;
  size_t bits_ = 0, total_bits_ = 0;
  uint64_t checks_ = 0, batches_ = 0;
  std::string layout_;

  void requireAll(bool ok, const std::string& context);
  std::vector<yacl::Buffer> publicGather(std::string_view bytes,
                                         const std::string& context);
  void freeze(const std::string& context);
  dzkp::Polynomial firstPolynomial(size_t start, size_t count) const;
  std::vector<uint64_t> firstFold(size_t start, size_t count, size_t share,
                                  bool is_u, uint64_t r) const;
  std::vector<uint64_t> firstVector(size_t start, size_t count, size_t share,
                                    bool is_u) const;
  void checkFsWindow(size_t start, size_t window_bits,
                     const std::string& context);
  std::vector<uint64_t> receiveFields(size_t peer, size_t count,
                                      const std::string& context, bool& ok);
  void sendFields(size_t peer, const std::vector<uint64_t>& words,
                  const std::string& context);

 public:
  DzkpState(std::shared_ptr<yacl::link::Context> link,
            std::function<std::string(std::string_view)> tag);
  size_t pendingBits() const { return bits_; }
  size_t totalBits() const { return total_bits_; }
  uint64_t checks() const { return checks_; }
  NdArrayRef andBB(const NdArrayRef& x, const NdArrayRef& y,
                   const std::string& session);
  void check();
};
}  // namespace spu::mpc::spdzwise
