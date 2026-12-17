# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Check trained cases, including scalar decisions. Python standard library."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from recheck import check, flat, recheck


def decision(name, value):
    v = flat(value)
    if name == "kmeans":
        check(len(v) == 1 and v[0] == int(v[0]) and 0 <= v[0] < 8, "cluster id")
        return int(v[0])
    if name in ("lr", "mlp", "svm"):
        check(len(v) == 1, "expected a scalar prediction")
        return int(v[0] > (0.5 if name == "lr" else 0))
    return v.index(max(v))


def assess(folder, fits, baseline):
    raw = recheck(folder)
    check(all(r["median_le_5"] for r in raw), "a held-out case exceeded the threshold")
    summary = json.loads((folder / "summary.json").read_text())
    reference = json.loads((baseline / "summary.json").read_text())
    out = []
    results = {r["model"]: r for r in summary["results"]}
    decisions = {}
    for base in reference["results"]:
        name = base["model"]
        info = json.loads((fits / f"{name}.fit.json").read_text())
        check(info["model"] == name and len(info["cases"]) == 5, "training manifest")
        ab, active, ratios, worst, errors = [], [], [], [], []
        for index, case in enumerate(info["cases"]):
            key = case["name"]
            check(key == f"{name}_heldout_{index}", key)
            r = results.pop(key)
            check(case["sha256"] == r["sha256"] == base["sha256"], "graph changed")
            decisions[key] = (name, case["prediction"])
            ab.extend(r["ABY3"]["times_ms"])
            active.extend(r["ACTIVE3"]["times_ms"])
            ratios.append(r["ratio"])
            worst.append(r["worst_pair"])
            errors.append(r["ACTIVE3"]["max_abs_err"])
        a, b = statistics.median(active), statistics.median(ab)
        out.append(
            {
                "model": name,
                "dataset": info["dataset"],
                "n_train": info["train"],
                "n_holdout": info["held_out"],
                "clear_holdout_accuracy": info.get("accuracy"),
                "clear_adjusted_rand": info.get("adjusted_rand"),
                "mpc_inputs": len(info["cases"]),
                "paired_samples": len(ab),
                "aby3_median_ms": b,
                "active3_median_ms": a,
                "ratio": a / b,
                "worst_input_ratio": max(ratios),
                "worst_paired_ratio": max(worst),
                "max_active3_abs_error": max(errors),
                "pphlo_sha256": base["sha256"],
            }
        )
    check(not results, "unmatched case")
    for m in summary["measurements"]:
        n, d = decisions[m["model"]]
        check(decision(n, m["output"]) == d == decision(n, m["reference"]), m["model"])
    check(all(r["ratio"] <= 5 for r in out), "a model exceeded the threshold")
    return out, len(summary["measurements"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="paired logs of held-out inputs")
    p.add_argument(
        "fits", type=Path, help="directory containing the public *.fit.json files"
    )
    p.add_argument(
        "baseline", type=Path, help="paired logs of the original inference suite"
    )
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    rows, n = assess(args.folder, args.fits, args.baseline)
    print(f"{len(rows)} models, {n} decisions agree with plaintext including warmups")
    for r in rows:
        print(
            f"{r['model']:12s} {r['ratio']:.4f}x, largest per-input median ratio {r['worst_input_ratio']:.4f}x"
        )
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
