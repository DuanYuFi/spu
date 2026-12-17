# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Run the three-host suite from a trusted workstation with SSH access.

The trusted compiler/client may be local or an SSH alias. No private SSH
or TLS key is copied. Inputs are transported in rank-specific archives.
The working directories must be dedicated to this test. For sample
commands and transport assumptions, see README.md.
"""

import argparse
import concurrent.futures
import hashlib
import ipaddress
import json
import re
import secrets
import shlex
import subprocess
from pathlib import Path

FILES = ["worker.py", "common.py", "tls_channel.py", "identity.sh", "network.sh"]
RANKS = range(3)
PRIMARY = [
    "secureml",
    "minionn",
    "lenet",
    "chameleon",
    "mlp",
    "tree",
    "forest",
    "rnn",
    "residual",
    "gcn",
]


def parallel(fn):
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        return list(pool.map(fn, RANKS))


def ssh(host, command, key=None, **kwargs):
    if host is None:
        argv = ["bash", "-c", command]
    else:
        argv = [
            "ssh",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
        ]
        if key:
            argv += ["-i", str(key.expanduser()), "-o", "IdentitiesOnly=yes"]
        argv += ["--", host, "bash -c " + shlex.quote(command)]
    return subprocess.run(argv, check=True, stdout=subprocess.PIPE, **kwargs).stdout


class Cluster:
    def __init__(self, args):
        self.args = args
        self.path = args.logs.absolute()
        self.session = secrets.token_hex(16)
        self.peers = ",".join(f"{ip}:{args.port}" for ip in args.addresses)
        self.directory = shlex.quote(args.remote_dir)
        self.stage = shlex.quote(args.stage)
        self.source = shlex.quote(args.source)
        self.flags = args.cases + [
            "--warmups",
            str(args.warmups),
            "--reps",
            str(args.reps),
        ]
        self.started = [False] * 3

    def client(self, command, **kwargs):
        return ssh(self.args.client, "umask 077; " + command, **kwargs)

    def server(self, rank, command, **kwargs):
        return ssh(
            self.args.hosts[rank], "umask 077; " + command, self.args.key, **kwargs
        )

    def remote(self, rank, command, **kwargs):
        return self.server(rank, f"cd {self.directory} && {command}", **kwargs)

    def deploy(self):
        # mkdir without -p on a new leaf prevents an accidental replacement.
        bundle = self.client(
            f"tar czf - -C {self.stage} runtime/spu/__init__.py runtime/spu/api.py "
            f"runtime/spu/libspu.so -C {self.source} " + " ".join(FILES)
        )

        def one(i):
            self.server(i, f"mkdir -- {self.directory}")
            self.remote(i, "tar xzf -", input=bundle)
            archive = self.client(f"tar czf - -C {self.stage} data/{i}")
            self.remote(i, "tar xzf -", input=archive)
            self.remote(i, f"bash identity.sh credentials {i}")
            return self.remote(i, f"cat credentials/{i}.crt")

        pins = parallel(one)
        if len(set(pins)) != 3 or any(
            not re.fullmatch(
                rb"-----BEGIN CERTIFICATE-----\s+[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----\s*",
                p,
            )
            for p in pins
        ):
            raise RuntimeError("invalid or duplicate public certificate")
        for j, pem in enumerate(pins):
            parallel(
                lambda i, j=j, pem=pem: (
                    self.remote(i, f"cat > credentials/{j}.crt", input=pem)
                    if i != j
                    else None
                )
            )

    def preflight(self):
        common = "runtime/spu/libspu.so runtime/spu/api.py runtime/spu/__init__.py"
        scripts = " ".join(FILES)
        wanted = self.client(
            f"(cd {self.stage} && sha256sum {common}) && "
            f"(cd {self.source} && sha256sum {scripts})"
        )
        if len(wanted.splitlines()) != 3 + len(FILES):
            raise ValueError("incomplete trusted manifest")

        def one(i):
            observed = self.remote(i, f"sha256sum {common} {scripts}")
            if observed != wanted:
                raise ValueError(f"rank {i} differs from trusted stage")
            hardware = self.remote(
                i,
                "LC_ALL=C lscpu | grep -E '^(CPU\\(s\\):|Model name:|Thread\\(s\\) per core:)'",
            )
            (self.path / f"{i}.cpu").write_bytes(hardware)
            if not self.args.plain_brpc:
                return self.remote(
                    i, "sha256sum credentials/0.crt credentials/1.crt credentials/2.crt"
                )

        if len(set(parallel(one))) != 1:
            raise ValueError("inconsistent peer certificate lists")
        (self.path / "manifest.sha256").write_bytes(wanted)
        print(wanted.decode().splitlines()[0], flush=True)

    def start(self, i):
        a = self.args
        others = [str(a.addresses[j]) for j in RANKS if i != j]
        command = shlex.join(
            [
                "bash",
                "network.sh",
                "start",
                a.interface,
                a.rate,
                f"{a.delay_ms}ms",
                str(a.port),
                *others,
            ]
        )
        out = self.remote(i, command)
        self.started[i] = True
        (self.path / f"{i}.before").write_bytes(out)

    def stop(self, i):
        if self.started[i]:
            dev = shlex.quote(self.args.interface)
            out = self.remote(
                i,
                f"tc class show dev {dev}; tc -s qdisc show dev {dev}; "
                f"bash network.sh stop {dev} && tc qdisc show dev {dev} | head -1",
            )
            (self.path / f"{i}.after").write_bytes(out)

    def run(self, i):
        a = self.args
        flags = ["--plain-brpc"] if a.plain_brpc else ["--tls", "credentials"]
        if a.fresh_runtime:
            flags += ["--fresh-runtime"]
        cmd = [
            "timeout",
            str(a.timeout),
            a.python,
            "-u",
            "worker.py",
            str(i),
            self.peers,
            self.session,
            f"data/{i}",
            *self.flags,
            *flags,
        ]
        env = "PYTHONPATH=runtime YACL_NUM_THREADS=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
        try:
            out = self.remote(i, env + " " + shlex.join(cmd), stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as err:
            (self.path / f"{i}.log").write_bytes(err.stdout)
            raise
        (self.path / f"{i}.log").write_bytes(out)

    def check_aborts(self):
        from recheck import check_aborts

        a = self.args
        # Keep fault injection out of worker.py and off the normal run path.
        script = self.client(f"cat {self.source}/abort_test.py")
        (self.path / "abort_test.sha256").write_text(
            hashlib.sha256(script).hexdigest() + "  abort_test.py\n"
        )

        def one(i):
            cmd = shlex.join(
                [
                    "timeout",
                    str(a.timeout),
                    a.python,
                    "-u",
                    "-",
                    str(i),
                    self.peers,
                    self.session,
                ]
            )
            env = "PYTHONPATH=runtime YACL_NUM_THREADS=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
            out = self.remote(i, env + " " + cmd, input=script)
            (self.path / f"{i}.jsonl").write_bytes(out)

        parallel(one)
        check_aborts(self.path)

    def collect(self):
        # The report is always reconstructed on the trusted client.
        root = f"{self.stage}/runs/{self.session}"
        self.client(f"mkdir -p {self.stage}/runs && mkdir {root}")
        for i in RANKS:
            self.client(
                f"cat > {root}/{i}.log", input=(self.path / f"{i}.log").read_bytes()
            )
        python = shlex.quote(self.args.client_python)
        text = self.client(
            f"PYTHONPATH={self.stage}/runtime OPENBLAS_NUM_THREADS=1 {python} "
            f"{self.source}/report.py {root} {self.stage}/data {shlex.join(self.flags)}"
        )
        raw = self.client(f"cat {root}/summary.json")
        (self.path / "summary.json").write_bytes(raw)
        summary = json.loads(raw)
        if summary["session"] != self.session:
            raise ValueError("unexpected report session")
        print(text.decode(), end="")
        if any(r["ratio"] > 5 for r in summary["results"]):
            raise SystemExit("at least one model exceeded 5x")

    def execute(self):
        a = self.args
        self.path.mkdir(mode=0o700, parents=True, exist_ok=False)
        profile = {
            "session": self.session,
            "rate": a.rate if a.delay_ms else None,
            "delay_ms": a.delay_ms,
            "timing": "fresh" if a.fresh_runtime else "run",
            "transport": "brpc" if a.plain_brpc else "tls13",
        }
        (self.path / "network.json").write_text(json.dumps(profile, indent=2) + "\n")
        if a.deploy:
            self.deploy()
        self.preflight()
        if a.abort_test:
            return self.check_aborts()
        try:
            if a.delay_ms:
                parallel(self.start)
            parallel(self.run)
        finally:
            if a.delay_ms:
                parallel(self.stop)
        self.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--client", help="trusted SSH host, omit for local execution")
    p.add_argument("--stage", required=True, help="absolute trusted stage path")
    p.add_argument(
        "--source", required=True, help="absolute client directory containing worker.py"
    )
    p.add_argument("--client-python", default="python3")
    p.add_argument("--hosts", required=True, nargs=3, help="SSH targets in rank order")
    p.add_argument("--addresses", required=True, nargs=3, type=ipaddress.IPv4Address)
    p.add_argument("--port", default=32517, type=int)
    p.add_argument("--key", type=Path)
    p.add_argument("--python", default="python3", help="interpreter on each worker")
    p.add_argument(
        "--deploy",
        action="store_true",
        help="create a new staging directory on each host",
    )
    p.add_argument("--remote-dir", required=True, help="absolute worker staging path")
    p.add_argument(
        "--logs", required=True, type=Path, help="new private results directory"
    )
    p.add_argument("--rate", default="1gbit")
    p.add_argument("--interface", default="eth0")
    p.add_argument(
        "--delay-ms", type=int, default=0, help="0 leaves traffic control untouched"
    )
    p.add_argument(
        "--timeout", type=int, default=3600, help="worker timeout in seconds"
    )
    p.add_argument("--cases", nargs="+", default=PRIMARY)
    p.add_argument("--warmups", default=1, type=int)
    p.add_argument("--reps", default=5, type=int)
    p.add_argument("--plain-brpc", action="store_true")
    p.add_argument("--fresh-runtime", action="store_true")
    p.add_argument(
        "--abort-test",
        action="store_true",
        help="run the separate 12-case MLP fault suite using TLS",
    )
    args = p.parse_args()
    if args.abort_test and (args.delay_ms or args.fresh_runtime or args.plain_brpc):
        p.error("the fault test needs the unmodified TLS profile")
    if (
        len(set(args.hosts)) != 3
        or len(set(args.addresses)) != 3
        or not all(
            Path(s).is_absolute() for s in (args.stage, args.source, args.remote_dir)
        )
        or len(set(args.cases)) != len(args.cases)
        or not all(re.fullmatch("[a-z0-9_]+", s) for s in args.cases)
        or not 0 < args.port < 65536
        or args.reps < 1
        or args.warmups < 0
        or args.timeout < 1
        or args.delay_ms < 0
    ):
        p.error("check hosts, absolute paths, port, cases and repetition counts")
    Cluster(args).execute()


if __name__ == "__main__":
    main()
