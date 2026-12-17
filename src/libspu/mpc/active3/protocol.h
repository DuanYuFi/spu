// Copyright 2026 The SPU Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0
#pragma once

#include "libspu/core/context.h"
#include "libspu/mpc/io_interface.h"

namespace spu::mpc::active3 {
void Register(SPUContext* ctx,
              const std::shared_ptr<yacl::link::Context>& link);
std::unique_ptr<IoInterface> MakeIo(FieldType field, size_t parties);
void Begin(SPUContext* ctx, const ExecutableProto& exe,
           const std::vector<Value>& inputs);
void Finish(SPUContext* ctx, const std::vector<Value>& outputs);
}  // namespace spu::mpc::active3
