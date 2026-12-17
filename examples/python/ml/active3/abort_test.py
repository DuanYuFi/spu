# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Three-host fault checks on the synthetic MLP, separate from timing runs.

Run via cluster.py --abort-test. Each attempt uses fresh authenticated
channels and a fresh runtime. First complete an honest control pass to
populate the output. Then flip one bit at one sender and check both the
product verdict and suppression of a stale output on every rank.
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import tls_channel
from common import config, decode

from spu import api, libspu

# Expected byte lengths and the 0-based index of the byte to change.
# The first layer has 30 products. Flip bit 63 on the arithmetic wire.
# Both proof changes touch H[0,1], an off-diagonal entry. Its value has
# no effect on the trace. Detecting it requires the random projections.
FAULTS = {
    "matrix_wire": (30 * 32, 7),
    "and_wire": (30 * 8, 0),
    "ring_off_diagonal": (4 * 4 * 32, 32),
    "binary_off_diagonal": (16 * 16 * 16, 16),
}


def check(rank, peers, session, prover, fault, exe, shares):
    desc = libspu.link.Desc()
    desc.id = f"{session}-{prover}-{fault}"
    desc.recv_timeout_ms = 30000
    for i, peer in enumerate(peers.split(",")):
        desc.add_party(f"p{i}", peer)
    link = tls_channel.create(desc, rank, Path("credentials"))
    original = tls_channel.Channel.SendAsync
    size, offset = FAULTS[fault]
    frames = []
    changed = []

    def send(ch, key, buf):
        if ch.src == prover and ch.dst == (prover - 1) % 3:
            previous = frames[-1] if frames else 0
            frames.append(len(buf))
            # This is the first 30-wide dot, the first 64-bit AND, or
            # the first proof share of that type after a two-seed coin.
            if (
                not changed
                and len(buf) == size
                and (fault.endswith("_wire") or previous == 32)
            ):
                tmp = bytearray(buf)
                tmp[offset] ^= 128
                buf = bytes(tmp)
                changed.append(len(frames))
        original(ch, key, buf)

    try:
        rt = api.Runtime(link, config("ACTIVE3"))
        for name, share in zip(exe.input_names, shares, strict=True):
            rt.set_var(name, share)
        rt.run(exe)
        rt.get_var("out")
        link.barrier()
        with patch.object(tls_channel.Channel, "SendAsync", send):
            try:
                rt.run(exe)
            except RuntimeError as exc:
                if "product check failed" not in str(exc):
                    raise
            else:
                raise AssertionError(
                    f"expected a failed product check {fault} {frames}"
                )
        if len(changed) != int(rank == prover):
            raise AssertionError(f"unexpected frame schedule {fault} {frames}")
        try:
            rt.get_var("out")
        except RuntimeError as exc:
            if "runtime aborted" not in str(exc):
                raise
        else:
            raise AssertionError("stale output readable after failed check")
        link.barrier()
        print(
            json.dumps(
                {
                    "session": session,
                    "rank": rank,
                    "prover": prover,
                    "fault": fault,
                    "frame": changed[0] if changed else None,
                    "control": True,
                    "product_rejected": True,
                    "read_blocked": True,
                }
            ),
            flush=True,
        )
    finally:
        link.stop_link()


def run(rank, peers, session):
    data = Path("data") / str(rank)
    info = json.loads((data / "mlp.json").read_text())
    code = (data / "mlp.pphlo").read_bytes()
    if hashlib.sha256(code).hexdigest() != info["sha256"]:
        raise ValueError("MLP digest mismatch")
    raw = json.loads((data / "mlp.ACTIVE3.json").read_text())
    exe = libspu.Executable(
        name="mlp",
        input_names=[f"in{i}" for i in range(len(raw))],
        output_names=["out"],
        code=code,
    )
    shares = [decode(x) for x in raw]
    for prover in range(3):
        for fault in FAULTS:
            check(rank, peers, session, prover, fault, exe, shares)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
