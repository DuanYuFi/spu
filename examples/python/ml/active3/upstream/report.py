# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Check independent main-branch ABY3 against the matching prior ACTIVE3 run."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from common import config, decode

from spu import api, libspu


def report(folder, data, cases, warmups, reps):
    if hasattr(libspu.ProtocolKind, "ACTIVE3"):
        raise RuntimeError("expected the original SPU main runtime")
    io = api.Io(3, config("ABY3"))
    by_rank = []
    for rank in range(3):
        obs = {}
        for line in (folder / f"{rank}.log").read_text().splitlines():
            if line.startswith("MEASURE "):
                m = json.loads(line[8:])
                key = (m["name"], m["iteration"])
                if (
                    m["rank"] != rank
                    or key in obs
                    or m["protocol"] != "ABY3"
                    or m["ns"] <= 0
                ):
                    raise ValueError(key)
                obs[key] = m
        by_rank.append(obs)
    ((transport, session),) = {
        (m["transport"], m["session"]) for obs in by_rank for m in obs.values()
    }
    if transport not in ("tls13", "brpc"):
        raise ValueError(transport)
    ref = json.loads((data.parent / f"{transport}-reference.json").read_text())
    if (ref["transport"], ref["timing"], ref["warmups"], ref["reps"]) != (
        transport,
        "run",
        warmups,
        reps,
    ):
        raise ValueError("mismatched control")
    rows, measurements = [], []
    for name, comparison in zip(cases, ref["results"], strict=True):
        cpu = np.load(data / f"{name}.npy", allow_pickle=False)
        code = json.loads((data / "0" / f"{name}.json").read_text())["sha256"]
        if (name, code) != (comparison["model"], comparison["sha256"]):
            raise ValueError(name)
        times = []
        for it in range(-warmups, reps):
            ms = [r.pop((name, it)) for r in by_rank]
            if any(m["sha256"] != code or m["timing"] != "run" for m in ms):
                raise ValueError(name)
            out = io.reconstruct([decode(m["share"]) for m in ms])
            if (
                out.shape != cpu.shape
                or not np.isfinite(out).all()
                or not np.allclose(cpu, out, atol=0.02, rtol=0.02)
                or out.argmax() != cpu.argmax()
            ):
                raise ValueError((name, it))
            t = [m["ns"] for m in ms]
            measurements.append(
                {
                    "model": name,
                    "iteration": it,
                    "ns": t,
                    "output": out.tolist(),
                    "reference": cpu.tolist(),
                }
            )
            if it >= 0:
                times.append(max(t) / 1e6)
        a = comparison["ACTIVE3"]["median_ms"]
        b = statistics.median(times)
        rows.append(
            {
                "model": name,
                "sha256": code,
                "main_aby3_ms": b,
                "active3_ms": a,
                "branch_aby3_ms": comparison["ABY3"]["median_ms"],
                "ratio": a / b,
            }
        )
        print(f"{name:15s} main ABY3 {b:9.3f} ms  ACTIVE3 {a:9.3f} ms  {a / b:.4f}x")
    if any(by_rank):
        raise ValueError("unmatched observations")
    summary = {
        "session": session,
        "transport": transport,
        "reps": reps,
        "warmups": warmups,
        "separate_reference_session": ref["session"],
        "results": rows,
        "measurements": measurements,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("cases", nargs="+")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--warmups", type=int, default=1)
    report(**vars(p.parse_args()))
