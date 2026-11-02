"""Archive two small AND workloads for ABY3, ABFL and DZKP_USS23.

Build //:binary_bench in this directory, then run:
  YACL_NUM_THREADS=4 python3 run_binary_small.py NEW_OUTPUT_DIRECTORY
One warmup and three measured repetitions per condition; no network emulation.
"""

import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[4]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_binary_small.py NEW_OUTPUT_DIRECTORY")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    binary = BENCH / "bazel-bin/binary_bench"
    sources = sorted(BENCH.parent.glob("*.cc")) + sorted(BENCH.parent.glob("*.h"))
    sources += [BENCH / "binary_bench.cc", Path(__file__),
                ROOT / "src/libspu/spu.h", ROOT / "src/libspu/spu.cc",
                ROOT / "src/libspu/spu.proto", BENCH / "BUILD.bazel",
                BENCH.parent / "BUILD.bazel", BENCH / "MODULE.bazel"]
    parameters = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "workloads": [{"width": 1024, "depth": d, "bit_ands": 1024 * d * 64}
                      for d in (1, 16)],
        "warmups": 1, "repetitions": 3, "nbits": 64,
        "transport": "FactoryMem; three parties in one process; no LAN/WAN",
        "aggregation": "max over parties per phase per iteration; total=sum of phase maxima; median/min/max across three measured iterations",
        "bytes": "maximum sent payload per party, including protocol framing; not three-party sum",
        "excluded": "input sharing, context/PRSS setup, import, output export/reconstruction and comparison",
        "DZKP_USS23": "lambda=32/8, weighted packed first round, max 2^20 active AND bits per batch, 2 repetitions; DZKP_USS23 joint-transcript Fiat-Shamir, simultaneous provers, up to 4 batches per exchange",
        "YACL_NUM_THREADS": os.environ.get("YACL_NUM_THREADS"),
        "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "loadavg_start": os.getloadavg(),
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "binary_sha256": digest(binary),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
    }
    write_json(out / "parameters.json", parameters)
    (out / "lscpu.txt").write_text(subprocess.check_output(["lscpu"], text=True))
    (out / "run_binary_small.py").write_bytes(Path(__file__).read_bytes())
    summary = []
    for depth in (1, 16):
        for protocol, flags in (("aby3-boolean", ["--aby3"]),
                                ("spdzwise-abfl", []),
                                ("spdzwise-dzkp-uss23", ["--dzkp-uss23"])):
            name = f"w1024-d{depth}-{protocol}"
            cmd = [str(binary), *flags, "--width", "1024", "--depth", str(depth),
                   "--repetitions", "3"]
            print("Running", name, flush=True)
            with (out / f"{name}.stdout").open("w") as stdout, \
                    (out / f"{name}.log").open("w") as stderr:
                subprocess.run(cmd, stdout=stdout, stderr=stderr, check=True)
            lines = [s for s in (out / f"{name}.stdout").read_text().splitlines(True)
                     if s.startswith(("protocol,", protocol + ","))]
            (out / f"{name}.csv").write_text("".join(lines))
            rows = list(csv.DictReader(lines))
            assert len(rows) == 12
            samples = []
            for iteration in range(4):
                batch = [r for r in rows if int(r["iteration"]) == iteration]
                assert len(batch) == 3 and {int(r["rank"]) for r in batch} == {0, 1, 2}
                for r in batch:
                    assert int(r["width"]) == 1024 and int(r["depth"]) == depth
                    assert int(r["bit_ands"]) == 1024 * depth * 64
                    assert int(r["checks"]) == (0 if protocol == "aby3-boolean" else 1)
                if iteration:
                    online = max(float(r["online_ms"]) for r in batch)
                    verify = max(float(r["verify_ms"]) for r in batch)
                    samples.append({"online_ms": online, "verify_ms": verify,
                                    "total_ms": online + verify})
            result = {
                "protocol": protocol, "width": 1024, "depth": depth,
                "bit_ands": 1024 * depth * 64,
                "validated_iterations": 4, "validated_output_words_per_iteration": 1024,
                "phases": {key: {"median_ms": statistics.median(r[key] for r in samples),
                                 "min_ms": min(r[key] for r in samples),
                                 "max_ms": max(r[key] for r in samples)}
                           for key in ("online_ms", "verify_ms", "total_ms")},
                "bytes_per_party_max": {
                    key: max(int(r[key]) for r in rows)
                    for key in ("online_bytes", "verify_bytes")},
                "samples": samples,
            }
            summary.append(result)
            write_json(out / "summary.json", summary)
            print(json.dumps(result), flush=True)
    parameters["finished_at"] = datetime.now(timezone.utc).isoformat()
    parameters["loadavg_end"] = os.getloadavg()
    write_json(out / "parameters.json", parameters)
    (out / "SHA256SUMS").write_text("".join(
        f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()))


if __name__ == "__main__":
    main()
