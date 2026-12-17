// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#pragma once

#include "libspu/mpc/active3/protocol.h"
#include "libspu/mpc/active3/wide.h"

namespace spu::mpc::active3 {
using Word = uint64_t;
using Pair = std::array<Word, 2>;
using Vec = std::vector<Pair>;

// At rank i, components 0 and 1 carry indices i and i+1, respectively.
// Store snapshots, never references to mutable kernel argument buffers.
struct Gate {
  Vec x, y;
  Vec z, rho;  // binary wires and masks only
  std::vector<std::array<Wide, 2>> lifted, masks;
  size_t bits;               // 0 for arithmetic
  size_t rows, inner, cols;  // inner=0 for Hadamard
};

class Audit final : public State {
 public:
  static constexpr const char* kBindName() { return "active3.audit"; }
  explicit Audit(std::shared_ptr<yacl::link::Context> l) : link(std::move(l)) {}
  void check();
  std::shared_ptr<yacl::link::Context> link;
  std::vector<Gate> gates;
  bool running = false;
  size_t bytes = 0;
};
}  // namespace spu::mpc::active3
