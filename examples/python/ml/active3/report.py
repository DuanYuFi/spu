# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Client-side validation. Do not import untrusted pickles from servers."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from common import config, decode

from spu import api


def load(folder, rank):
    out = {}
    for line in (folder / f"{rank}.log").read_text(errors="replace").splitlines():
        if not line.startswith("MEASURE "):
            continue
        rec = json.loads(line.split(" ", 1)[1])
        key = (rec["name"], rec["protocol"], rec["iteration"])
        if rec["rank"] != rank or key in out or rec["ns"] <= 0:
            raise ValueError(key)
        out[key] = rec
    return out


def report(folder, data, cases, warmups, reps):
    records = [load(folder, rank) for rank in range(3)]
    protocols = ["ABY3", "ACTIVE3"]
    expected = {
        (name, p, j) for name in cases for p in protocols for j in range(-warmups, reps)
    }
    for rank in range(3):
        if set(records[rank]) != expected:
            raise ValueError((rank, expected.symmetric_difference(records[rank])))
    sessions = {v["session"] for recs in records for v in recs.values()}
    if len(sessions) != 1:
        raise ValueError(sessions)
    profiles = {
        (v["timing"], v["transport"]) for recs in records for v in recs.values()
    }
    if len(profiles) != 1:
        raise ValueError(profiles)
    timing, transport = profiles.pop()
    results, measurements = [], []
    for name in cases:
        reference = np.load(data / f"{name}.npy", allow_pickle=False)
        info = json.loads((data / "0" / f"{name}.json").read_text())
        row = {"model": name, "sha256": info["sha256"]}
        for proto in protocols:
            io = api.Io(3, config(proto))
            samples, errors, traffic = [], [], []
            for j in range(-warmups, reps):
                msgs = [rec[name, proto, j] for rec in records]
                if not all(msg["sha256"] == info["sha256"] for msg in msgs):
                    raise ValueError("unexpected executable")
                if sum(m["stats"][0] - m["stats"][1] for m in msgs):
                    raise ValueError("unbalanced YACL payload bytes")
                out = io.reconstruct([decode(m["share"]) for m in msgs])
                if out.shape != reference.shape or not np.isfinite(out).all():
                    raise ValueError((name, proto, j, out.shape, reference.shape))
                err = float(np.max(np.abs(out.astype(float) - reference)))
                ok = bool(np.allclose(reference, out, atol=0.02, rtol=0.02))
                if reference.size > 1:
                    ok &= int(out.argmax()) == int(reference.argmax())
                if not ok:
                    raise ValueError((name, proto, j, err, reference, out))
                times = [msg["ns"] / 1e6 for msg in msgs]
                stats = [msg["stats"] for msg in msgs]
                latency = max(times)
                measurements.append(
                    {
                        "model": name,
                        "protocol": proto,
                        "iteration": j,
                        "ms": latency,
                        "party_ms": times,
                        "link_stats": stats,
                        "max_abs_err": err,
                        "reference": reference.tolist(),
                        "output": out.tolist(),
                    }
                )
                if j >= 0:
                    samples.append(latency)
                    traffic.append(sum(s[0] for s in stats) / 3)
                errors.append(err)
            row[proto] = {
                "median_ms": statistics.median(samples),
                "times_ms": samples,
                "max_abs_err": max(errors),
                "mean_sent": statistics.mean(traffic),
            }
        row["ratio"] = row["ACTIVE3"]["median_ms"] / row["ABY3"]["median_ms"]
        row["worst_pair"] = max(
            a / b
            for a, b in zip(
                row["ACTIVE3"]["times_ms"], row["ABY3"]["times_ms"], strict=True
            )
        )
        results.append(row)
        print(
            f"{name:13} {row['ABY3']['median_ms']:10.2f} {row['ACTIVE3']['median_ms']:10.2f}"
            f"   {row['ratio']:.3f}x   worst {row['worst_pair']:.3f}x"
        )
    summary = {
        "session": sessions.pop(),
        "timing": timing,
        "transport": transport,
        "warmups": warmups,
        "reps": reps,
        "results": results,
        "measurements": measurements,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("cases", nargs="+")
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    report(**vars(args))
