# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Independently check paired logs and export share-free benchmark evidence.

Uses only the standard library. Synthetic reference and output vectors remain
in the export. Do not publish a real application's plaintext results.
"""

import argparse
import csv
import json
import math
import re
import shutil
import statistics
from pathlib import Path

COLUMNS = (
    "name",
    "protocol",
    "rank",
    "iteration",
    "ns",
    "stats",
    "sha256",
    "session",
    "timing",
    "transport",
)
PROTOCOLS = ("ABY3", "ACTIVE3")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def flat(x):
    return [v for a in x for v in flat(a)] if isinstance(x, list) else [x]


def read_rank(folder, rank, export):
    public = folder / f"{rank}.jsonl"
    private = folder / f"{rank}.log"
    if public.exists():
        lines = public.read_text().splitlines()
    else:
        lines = [
            x[8:] for x in private.read_text().splitlines() if x.startswith("MEASURE ")
        ]
    log = {}
    for line in lines:
        v = json.loads(line)
        key = (v["name"], v["protocol"], v["iteration"])
        check(
            v["rank"] == rank and key not in log and v["ns"] > 0,
            f"bad rank log {rank} {key}",
        )
        log[key] = {k: v[k] for k in COLUMNS if k in v}
    if export:
        (export / public.name).write_text(
            "".join(json.dumps(x) + "\n" for x in log.values())
        )
    return log


def validate_output(m):
    ref, out = flat(m["reference"]), flat(m["output"])
    check(len(ref) == len(out) > 0, "output length mismatch")
    check(all(math.isfinite(x) for x in ref + out), "nonfinite output")
    errors = [abs(x - y) for x, y in zip(ref, out, strict=True)]
    check(max(errors) == m["max_abs_err"], "wrong error")
    check(
        all(e <= 0.02 + 0.02 * abs(y) for e, y in zip(errors, out, strict=True)),
        "allclose failed",
    )
    check(ref.index(max(ref)) == out.index(max(out)), "argmax mismatch")
    if m["model"] in ("train_svm", "train_kmeans"):
        start = 4 if m["model"] == "train_kmeans" else 0
        check(out[start:] == ref[start:], "training labels differ")


def recheck(folder, export=None):
    s = json.loads((folder / "summary.json").read_text())
    network = json.loads((folder / "network.json").read_text())
    count, warm = s["reps"], s["warmups"]
    check(count > 0 and warm >= 0, "bad counts")
    for k in ("session", "transport", "timing"):
        if k in network:
            check(s[k] == network[k], f"inconsistent {k}")
    if export:
        export.mkdir(parents=True, exist_ok=False)
        for file in (
            "summary.json",
            "network.json",
            "manifest.sha256",
            *(
                f"{i}.{suffix}"
                for i in range(3)
                for suffix in ("before", "after", "cpu")
            ),
        ):
            path = folder / file
            if path.is_file():
                shutil.copyfile(path, export / file)
    logs = [read_rank(folder, i, export) for i in range(3)]
    if network["delay_ms"]:
        for i in range(3):
            q = (folder / f"{i}.after").read_text()
            check(len(re.findall("qdisc netem", q)) == 2, "missing netem classes")
            check(q.count(f"delay {network['delay_ms']}ms") == 2, "delay mismatch")
            check(q.strip().endswith("qdisc mq 0: root"), "qdisc not restored")
            check(
                set(re.findall(r"dropped (\d+)", q)) == {"0"},
                "nonzero or absent drop count",
            )
            if "class htb" in q:
                check(q.lower().count(f"rate {network['rate']} ") == 2, "rate mismatch")
    measures = {}
    for m in s["measurements"]:
        key = (m["model"], m["protocol"], m["iteration"])
        check(key not in measures, f"duplicate sample {key}")
        measures[key] = m
    seen = set()
    rows = []
    for result in s["results"]:
        name = result["model"]
        check(
            name not in seen and re.fullmatch("[0-9a-f]{64}", result["sha256"]),
            "duplicate model or bad digest",
        )
        seen.add(name)
        samples = {}
        reference = None
        for proto in PROTOCOLS:
            times, errors, traffic = [], [], []
            for it in range(-warm, count):
                key = (name, proto, it)
                m = measures.pop(key)
                records = [log.pop(key) for log in logs]
                for obs in records:
                    check(
                        obs["session"] == s["session"]
                        and obs["sha256"] == result["sha256"],
                        f"wrong executable or session {key}",
                    )
                    for k in ("transport", "timing"):
                        if k in s:
                            check(obs[k] == s[k], f"inconsistent {k}")
                party = [r["ns"] / 1e6 for r in records]
                stats = [r["stats"] for r in records]
                check(
                    party == m["party_ms"] and max(party) == m["ms"],
                    f"timing mismatch {key}",
                )
                check(
                    m["link_stats"] == stats
                    and all(len(x) == 4 and min(x) >= 0 for x in stats),
                    "stats mismatch",
                )
                for j in (0, 2):
                    check(
                        sum(x[j] - x[j + 1] for x in stats) == 0,
                        f"unbalanced traffic {key}",
                    )
                if reference is None:
                    reference = m["reference"]
                check(
                    reference == m["reference"], f"different plaintext reference {name}"
                )
                validate_output(m)
                errors.append(m["max_abs_err"])
                if it >= 0:
                    times.append(max(party))
                    traffic.append(sum(x[0] for x in stats) / 3)
            obs = result[proto]
            check(
                times == obs["times_ms"]
                and statistics.median(times) == obs["median_ms"],
                "incorrect aggregate",
            )
            check(
                max(errors) == obs["max_abs_err"]
                and statistics.mean(traffic) == obs["mean_sent"],
                "wrong error or traffic aggregate",
            )
            samples[proto] = times
        base, active = samples["ABY3"], samples["ACTIVE3"]
        ratio = statistics.median(active) / statistics.median(base)
        worst = max(a / b for a, b in zip(active, base, strict=True))
        check(
            ratio == result["ratio"] and result["worst_pair"] == worst, "wrong ratios"
        )
        rows.append(
            {
                "profile": folder.name,
                "model": name,
                "reps": count,
                "warmups": warm,
                "transport": s.get("transport", "brpc"),
                "timing": s.get("timing", "run"),
                "rate": network["rate"],
                "one_way_delay_ms": network["delay_ms"],
                "aby3_median_ms": statistics.median(base),
                "active3_median_ms": statistics.median(active),
                "ratio": ratio,
                "max_paired_ratio": worst,
                "max_active_over_min_aby3": max(active) / min(base),
                "aby3_mean_sent_bytes_per_party": result["ABY3"]["mean_sent"],
                "active3_mean_sent_bytes_per_party": result["ACTIVE3"]["mean_sent"],
                "aby3_max_abs_error": result["ABY3"]["max_abs_err"],
                "active3_max_abs_error": result["ACTIVE3"]["max_abs_err"],
                "pphlo_sha256": result["sha256"],
                "median_le_5": ratio <= 5,
            }
        )
    check(not measures and not any(logs) and rows, "unmatched records")
    return rows


def check_aborts(folder):
    network = json.loads((folder / "network.json").read_text())
    check(network["transport"] == "tls13" and not network["delay_ms"], "fault profile")
    # 1-based frame numbers on the prover-to-predecessor stream. Fail if
    # compiler or graph changes invalidate the MLP test's fault locations.
    frames = {
        "matrix_wire": 3,
        "and_wire": 4,
        "correction": 80,
        "ring_off_diagonal": 82,
        "first_path": 84,
        "second_path": 84,
        "binary_off_diagonal": 89,
    }
    for rank in range(3):
        expected = {(p, fault) for p in range(3) for fault in frames}
        for line in (folder / f"{rank}.jsonl").read_text().splitlines():
            rec = json.loads(line)
            p, fault = rec["prover"], rec["fault"]
            check((p, fault) in expected, "duplicate or invalid fault")
            expected.remove((p, fault))
            check(
                rec["session"] == network["session"]
                and rec["rank"] == rank
                and rec["frame"] == (frames[fault] if rank == p else None),
                "wrong session, frame, or rank",
            )
            for field in ("control", "product_rejected", "read_blocked"):
                check(rec[field] is True, f"failed {field} on rank {rank}")
        check(not expected, "missing fault record")
    print(
        f"{folder.name}: all {3 * len(frames)} single-sender faults rejected on all three ranks"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--export", type=Path, help="new share-free results directory")
    p.add_argument("--csv", type=Path)
    p.add_argument("--aborts", type=Path, help="also verify three-host fault logs")
    args = p.parse_args()
    if args.aborts:
        check_aborts(args.aborts)
    rows = []
    programs = {}
    for folder in args.folders:
        block = recheck(folder, args.export / folder.name if args.export else None)
        for r in block:
            check(
                programs.setdefault(r["model"], r["pphlo_sha256"]) == r["pphlo_sha256"],
                "program changed across runs",
            )
        print(
            f"{folder.name}: {sum(x['median_le_5'] for x in block)}/{len(block)}, "
            f"max median ratio {max(x['ratio'] for x in block):.6f}, "
            f"max paired ratio {max(x['max_paired_ratio'] for x in block):.6f}"
        )
        rows.extend(block)
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not all(r["median_le_5"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
