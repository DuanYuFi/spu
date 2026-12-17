# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Run one rank. Use a private authenticated network for the YACL channels."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from common import config, decode, encode

from spu import api, libspu


def run(args):
    desc = libspu.link.Desc()
    desc.id = args.session
    desc.recv_timeout_ms = desc.http_timeout_ms = 180000
    desc.connect_retry_times = 120
    desc.connect_retry_interval_ms = 500
    for i, addr in enumerate(args.peers.split(",")):
        desc.add_party(f"p{i}", addr)
    link = libspu.link.create_brpc(desc, args.rank)
    try:
        for name in args.cases:
            info = json.loads((args.data / f"{name}.json").read_text())
            code = (args.data / f"{name}.pphlo").read_bytes()
            assert hashlib.sha256(code).hexdigest() == info["sha256"]
            inputs = [f"in{i}" for i in range(len(info["shapes"]))]
            exe = libspu.Executable(
                name=name, input_names=inputs, output_names=["out"], code=code
            )
            machines = {}
            for proto in ("ABY3", "ACTIVE3"):
                rt = api.Runtime(link, config(proto))
                parts = json.loads((args.data / f"{name}.{proto}.json").read_text())
                for label, part in zip(inputs, parts, strict=True):
                    rt.set_var(label, decode(part))
                machines[proto] = rt
            for iteration in range(-args.warmups, args.reps):
                order = list(machines)
                if iteration % 2:
                    order.reverse()
                for proto in order:
                    rt = machines[proto]
                    link.barrier()
                    start = link.link_stats()
                    t0 = time.perf_counter_ns()
                    rt.run(exe)
                    elapsed = time.perf_counter_ns() - t0
                    stats = [
                        v - u for u, v in zip(start, link.link_stats(), strict=True)
                    ]
                    result = {
                        "name": name,
                        "protocol": proto,
                        "rank": args.rank,
                        "iteration": iteration,
                        "ns": elapsed,
                        "stats": stats,
                        "sha256": info["sha256"],
                        "session": args.session,
                        "share": encode(rt.get_var("out")),
                    }
                    print("MEASURE", json.dumps(result), flush=True)
        link.barrier()
    finally:
        link.stop_link()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int, choices=range(3))
    parser.add_argument("peers", help="comma separated host:port list in rank order")
    parser.add_argument("session")
    parser.add_argument("data", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--warmups", default=1, type=int)
    parser.add_argument("--reps", default=5, type=int)
    run(parser.parse_args())
