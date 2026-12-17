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
    if args.reps < 1 or args.warmups < 0 or len(args.peers.split(",")) != 3:
        raise ValueError("expected three peers and a positive repetition count")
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
    else:
        if not args.plain_brpc and any(
            not p.host.startswith("127.0.0.1:") for p in desc.parties
        ):
            raise ValueError("supply --tls or explicitly select --plain-brpc")
        link = libspu.link.create_brpc(desc, args.rank)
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
            shares = {}
            for proto in ("ABY3", "ACTIVE3"):
                parts = json.loads((args.data / f"{name}.{proto}.json").read_text())
                shares[proto] = [decode(part) for part in parts]

            def make_runtime(protocol, labels=inputs, values=shares):
                rt = api.Runtime(link, config(protocol))
                for label, part in zip(labels, values[protocol], strict=True):
                    rt.set_var(label, part)
                return rt

            machines = (
                {} if args.fresh_runtime else {p: make_runtime(p) for p in shares}
            )
            for iteration in range(-args.warmups, args.reps):
                order = list(shares)
                if iteration % 2:
                    order.reverse()
                for proto in order:
                    link.barrier()
                    start = link.link_stats()
                    t0 = time.perf_counter_ns()
                    rt = make_runtime(proto) if args.fresh_runtime else machines[proto]
                    rt.run(exe)
                    output = rt.get_var("out") if args.fresh_runtime else None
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
                        "timing": "fresh" if args.fresh_runtime else "run",
                        "transport": "tls13" if args.tls else "brpc",
                        "share": encode(
                            output if args.fresh_runtime else rt.get_var("out")
                        ),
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tls", type=Path, help="directory with pinned TLS identities")
    mode.add_argument(
        "--plain-brpc", action="store_true", help="use externally protected links"
    )
    parser.add_argument(
        "--fresh-runtime",
        action="store_true",
        help="also time a fresh Runtime, set_var and get_var per iteration",
    )
    parser.add_argument("--warmups", default=1, type=int)
    parser.add_argument("--reps", default=5, type=int)
    run(parser.parse_args())
