# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
import hashlib
import json
import sys
from pathlib import Path

import jax
import numpy as np
from common import config, encode
from suite import EXTRA, PRIMARY, build

from spu import api, libspu


def prepare(root, name, *, example=None):
    fn, args = build(name) if example is None else example
    flat = [np.asarray(x) for x in jax.tree_util.tree_leaves(args)]
    cpu = np.asarray(jax.jit(fn)(*args))
    hlo = jax.jit(fn, keep_unused=True).lower(*args).compiler_ir("hlo")
    secret = libspu.Visibility.VIS_SECRET
    src = libspu.CompilationSource(
        libspu.SourceIRType.XLA,
        hlo.as_serialized_hlo_module_proto(),
        [secret] * len(flat),
    )
    code = api.compile(src, libspu.CompilerOptions())
    info = {
        "name": name,
        "shapes": [x.shape for x in flat],
        "output": cpu.shape,
        "sha256": hashlib.sha256(code).hexdigest(),
        "elements": sum(x.size for x in flat),
    }
    np.save(root / f"{name}.npy", cpu)
    for rank in range(3):
        folder = root / str(rank)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.pphlo").write_bytes(code)
        (folder / f"{name}.json").write_text(json.dumps(info))
    for protocol in ("ACTIVE3", "ABY3"):
        io = api.Io(3, config(protocol))
        shares = [io.make_shares(x, secret) for x in flat]
        for rank in range(3):
            path = root / str(rank) / f"{name}.{protocol}.json"
            path.write_text(json.dumps([encode(s[rank]) for s in shares]))
    print(info, flush=True)
    return info


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    cases = sys.argv[2:] or list(PRIMARY + EXTRA)
    for name in cases:
        prepare(root, name)
    (root / "cases.json").write_text(json.dumps(cases))
