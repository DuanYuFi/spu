// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#pragma once

#include "libspu/mpc/active3/protocol.h"
#include "libspu/mpc/common/prg_state.h"

namespace spu::mpc::active3 {
using Word = uint64_t;
using Ring = unsigned __int128;
using Pair = std::array<Word, 2>;
using Vec = std::vector<Pair>;

// At rank i, components 0 and 1 carry indices i and i+1, respectively.
// Store snapshots, never references to mutable kernel argument buffers.
struct Gate {
  Vec x, y, z, rho;
  size_t bits = 0;                       // 0 for arithmetic
  size_t rows = 0, inner = 0, cols = 0;  // inner=0 for Hadamard
  size_t terms() const { return bits ? 0 : 2 * (inner ? inner : x.size()); }
  Word correction(size_t index) const;
};

class Audit final : public State {
 public:
  static constexpr const char* kBindName() { return "active3.audit"; }
  // q=8, at most five reductions, including the masked last one.
  static constexpr size_t kMaxTerms = size_t{1} << 21;
  Audit(std::shared_ptr<yacl::link::Context> l, PrgState& rng)
      : link(std::move(l)), prg(rng) {}
  void record(Gate g);
  void check();
  std::shared_ptr<yacl::link::Context> link;
  PrgState& prg;  // owned by the same non-forkable protocol object
  std::vector<Gate> gates;
  bool running = false;
  size_t bytes = 0;
  size_t terms = 0;
};
}  // namespace spu::mpc::active3
