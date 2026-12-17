# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Verify a separate upstream ABY3 run against one paired ACTIVE3 series.

Usage: python3 check_control.py original-run paired-run [--export fresh-folder]
The export contains synthetic outputs and references, but no shares.
"""

import argparse
import json
import math
import shutil
import statistics
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def flat(x):
    return [v for a in x for v in flat(a)] if isinstance(x, list) else [x]


def verify(folder, paired, export=None):
    data = json.loads((folder / "summary.json").read_text())
    ref = json.loads((paired / "summary.json").read_text())
    network = json.loads((folder / "network.json").read_text())
    check(data["session"] == network["session"] != ref["session"], "session")
    check(data["separate_reference_session"] == ref["session"], "comparison session")
    check(data["transport"] == network["transport"] == ref["transport"], "transport")
    check(
        network["timing"] == ref["timing"] == "run" and not network["delay_ms"],
        "timing",
    )
    check(
        data["reps"] == ref["reps"] > 0 and data["warmups"] == ref["warmups"] >= 0,
        "repetitions",
    )
    check(
        (folder / "manifest.sha256").read_text().split()[0]
        != (paired / "manifest.sha256").read_text().split()[0],
        "expected two builds",
    )
    if export:
        export.mkdir(parents=True, exist_ok=False)
        for filename in (
            "summary.json",
            "network.json",
            "manifest.sha256",
            "0.cpu",
            "1.cpu",
            "2.cpu",
        ):
            shutil.copyfile(folder / filename, export / filename)
    records = []
    for rank in range(3):
        out = {}
        raw = folder / f"{rank}.log"
        lines = (
            [x[8:] for x in raw.read_text().splitlines() if x.startswith("MEASURE ")]
            if raw.exists()
            else (folder / f"{rank}.jsonl").read_text().splitlines()
        )
        for line in lines:
            m = json.loads(line)
            key = (m["name"], m["iteration"])
            check(key not in out and m["rank"] == rank and m["ns"] > 0, key)
            check(
                m["session"] == data["session"]
                and m["protocol"] == "ABY3"
                and m["timing"] == "run"
                and m["transport"] == data["transport"],
                key,
            )
            out[key] = {
                k: m[k]
                for k in (
                    "name",
                    "iteration",
                    "rank",
                    "session",
                    "protocol",
                    "timing",
                    "transport",
                    "ns",
                    "sha256",
                )
            }
        records.append(out)
        if export:
            (export / f"{rank}.jsonl").write_text(
                "".join(json.dumps(m) + "\n" for m in out.values())
            )
    refs = {m["model"]: m["reference"] for m in ref["measurements"]}
    observations = {(m["model"], m["iteration"]): m for m in data["measurements"]}
    check(len(observations) == len(data["measurements"]), "duplicate samples")
    ratios = []
    for row, paired_row in zip(data["results"], ref["results"], strict=True):
        name = row["model"]
        check(
            name == paired_row["model"] and row["sha256"] == paired_row["sha256"], name
        )
        times = []
        for it in range(-data["warmups"], data["reps"]):
            key = (name, it)
            m = observations.pop(key)
            items = [r.pop(key) for r in records]
            check(all(i["sha256"] == row["sha256"] for i in items), key)
            check([i["ns"] for i in items] == m["ns"], key)
            check(m["reference"] == refs[name], key)
            expected, out = flat(refs[name]), flat(m["output"])
            check(
                all(
                    math.isfinite(x)
                    and math.isfinite(y)
                    and abs(x - y) <= 0.02 + 0.02 * abs(y)
                    for x, y in zip(expected, out, strict=True)
                ),
                key,
            )
            check(expected.index(max(expected)) == out.index(max(out)), key)
            if it >= 0:
                times.append(max(m["ns"]) / 1e6)
        b = statistics.median(times)
        a = statistics.median(paired_row["ACTIVE3"]["times_ms"])
        check(
            row["main_aby3_ms"] == b
            and row["active3_ms"] == a
            and row["ratio"] == a / b,
            name,
        )
        check(row["branch_aby3_ms"] == paired_row["ABY3"]["median_ms"], name)
        ratios.append(a / b)
    check(not any(records) and not observations, "unmatched records")
    print(
        f"{folder.name}: {len(ratios)} models, highest ratio to original ABY3 {max(ratios):.6f}"
    )
    check(max(ratios) <= 5, "control over 5x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("--export", type=Path)
    verify(**vars(p.parse_args()))
