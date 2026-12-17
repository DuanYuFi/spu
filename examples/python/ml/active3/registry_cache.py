# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Optional Bazel 7 cache seed for the locked ippcp registry revision."""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

BASE = "https://raw.githubusercontent.com/secretflow/bazel-registry"
REVISION = "109bae5dff96b2502b7b720c5a450073dd24fab6"
MODULE = "modules/ippcp/2021.8.bcr.2"


def fetch(cache, name, digest):
    artifact = cache / "content_addressable" / "sha256" / digest / "file"
    if artifact.exists():
        data = artifact.read_bytes()
    else:
        url = f"{BASE}/{REVISION}/{MODULE}/{name}"
        data = subprocess.check_output(
            ["curl", "--fail", "--silent", "--show-error", "--retry", "3", url]
        )
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected content for {name}")
    if not artifact.exists():
        artifact.parent.mkdir(parents=True, exist_ok=True)
        with artifact.open("xb") as f:
            f.write(data)
    print(name, digest)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="Bazel --repository_cache directory")
    root = Path(__file__).resolve().parents[4]
    cache = p.parse_args().cache
    hashes = json.loads((root / "MODULE.bazel.lock").read_text())["registryFileHashes"]
    prefix = f"{BASE}/main/{MODULE}"
    fetch(cache, "MODULE.bazel", hashes[f"{prefix}/MODULE.bazel"])
    source = json.loads(fetch(cache, "source.json", hashes[f"{prefix}/source.json"]))
    for name, integrity in source["patches"].items():
        algorithm, encoded = integrity.split("-", 1)
        if algorithm != "sha256":
            raise ValueError(integrity)
        digest = base64.b64decode(encoded, validate=True).hex()
        fetch(cache, f"patches/{name}", digest)


if __name__ == "__main__":
    main()
