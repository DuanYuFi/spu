# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Isolated, untouched upstream ABY3 control. No ACTIVE3 extension or counters."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from common import config, decode, encode

from spu import api, libspu


def run(args):
    if hasattr(libspu.ProtocolKind, "ACTIVE3"):
        raise RuntimeError("expected the original SPU main runtime")
    desc = libspu.link.Desc()
    desc.id = args.session
    desc.recv_timeout_ms = desc.http_timeout_ms = 180000
    desc.connect_retry_times = 120
    desc.connect_retry_interval_ms = 500
    for i, addr in enumerate(args.peers.split(",")):
        desc.add_party(f"p{i}", addr)
    if args.tls:
        import tls_channel

        link = tls_channel.create(desc, args.rank, args.tls)
    elif args.plain_brpc:
        link = libspu.link.create_brpc(desc, args.rank)
    else:
        raise ValueError("select a transport")
    try:
        for name in args.cases:
            info = json.loads((args.data / f"{name}.json").read_text())
            code = (args.data / f"{name}.pphlo").read_bytes()
            if hashlib.sha256(code).hexdigest() != info["sha256"]:
                raise ValueError("PPHLO digest mismatch")
            inputs = [f"in{i}" for i in range(len(info["shapes"]))]
            exe = libspu.Executable(
                name=name, input_names=inputs, output_names=["out"], code=code
            )
            raw = json.loads((args.data / f"{name}.ABY3.json").read_text())
            rt = api.Runtime(link, config("ABY3"))
            for label, part in zip(inputs, raw, strict=True):
                rt.set_var(label, decode(part))
            for it in range(-args.warmups, args.reps):
                link.barrier()
                t0 = time.perf_counter_ns()
                rt.run(exe)
                elapsed = time.perf_counter_ns() - t0
                result = {
                    "name": name,
                    "protocol": "ABY3",
                    "rank": args.rank,
                    "iteration": it,
                    "ns": elapsed,
                    "sha256": info["sha256"],
                    "session": args.session,
                    "timing": "run",
                    "transport": "tls13" if args.tls else "brpc",
                    "share": encode(rt.get_var("out")),
                }
                print("MEASURE", json.dumps(result), flush=True)
        link.barrier()
    finally:
        link.stop_link()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rank", type=int, choices=range(3))
    p.add_argument("peers")
    p.add_argument("session")
    p.add_argument("data", type=Path)
    p.add_argument("cases", nargs="+")
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--tls", type=Path)
    p.add_argument("--plain-brpc", action="store_true")
    run(p.parse_args())
