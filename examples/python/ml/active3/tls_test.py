# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""End-to-end negative tests using local, ephemeral pinned identities."""

import contextlib
import secrets
import socket
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
import tls_channel
from common import config

from spu import api, libspu


def description():
    d = libspu.link.Desc()
    d.id = secrets.token_hex(16)
    d.recv_timeout_ms = 10000
    with contextlib.ExitStack() as stack:
        for i in range(3):
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            d.add_party(str(i), f"127.0.0.1:{sock.getsockname()[1]}")
    return d


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for i in range(3):
            subprocess.run(
                ["bash", Path(__file__).with_name("identity.sh"), self.folder, str(i)],
                check=True,
                capture_output=True,
            )

    def test_reject_duplicate_identity(self):
        (self.folder / "1.crt").write_bytes((self.folder / "2.crt").read_bytes())
        with self.assertRaisesRegex(ValueError, "distinct pinned certificates"):
            tls_channel.create(description(), 0, self.folder)

    def test_wire(self):
        # Each server in turn sends a wrong arithmetic component over its own
        # authenticated connection. Neither honest peer may publish a result.
        cfg = config("ACTIVE3")
        io = api.Io(3, cfg)
        secret = libspu.Visibility.VIS_SECRET
        x = np.arange(15, dtype=np.int32)
        y = 17 - x
        sx, sy = [io.make_shares(v, secret) for v in (x, y)]
        hlo = jax.jit(lambda a, b: a * b).lower(x, y).compiler_ir("hlo")
        src = libspu.CompilationSource(
            libspu.SourceIRType.XLA, hlo.as_serialized_hlo_module_proto(), [secret] * 2
        )
        exe = libspu.Executable(
            name="test_product",
            input_names=["x", "y"],
            output_names=["z"],
            code=api.compile(src, libspu.CompilerOptions()),
        )
        self._wire_case(None, None, cfg, sx, sy, exe, x * y)
        for prover in range(3):
            for fault in ("wire", "proof", "challenge"):
                with self.subTest(prover=prover, fault=fault):
                    self._wire_case(prover, fault, cfg, sx, sy, exe, x * y)

    def _wire_case(self, prover, fault, cfg, sx, sy, exe, expected):
        d = description()
        changed = []
        original = tls_channel.Channel.SendAsync

        # One round for 30 cross terms. The proof contains a 5x5
        # matrix (4 rows and a mask) and an eight-element mask vector.
        wire = expected.size * 32
        sizes = {"wire": wire, "proof": (25 + 8) * 32, "challenge": 32}
        seen_wire = False

        def send(channel, key, buf):
            nonlocal seen_wire
            if channel.src == prover and not changed:
                seen_wire |= len(buf) == wire
                if (
                    seen_wire
                    and channel.dst == (prover - 1) % 3
                    and len(buf) == sizes[fault]
                ):
                    bad = bytearray(buf)
                    # Alter the low limb's top bit. For a challenge this
                    # equivocates on one contribution to an honest proof.
                    bad[7] ^= 128
                    buf = bytes(bad)
                    changed.append(channel.dst)
            original(channel, key, buf)

        def run(i):
            link = tls_channel.create(d, i, self.folder)
            try:
                rt = api.Runtime(link, cfg)
                rt.set_var("x", sx[i])
                rt.set_var("y", sy[i])
                if prover is None:
                    rt.run(exe)
                    return rt.get_var("z")
                if fault == "challenge":
                    # A peer can also observe its honest partner closing
                    # the stream on the challenge mismatch.
                    with self.assertRaises((RuntimeError, OSError, EOFError)) as error:
                        rt.run(exe)
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "product check failed"
                    ) as error:
                        rt.run(exe)
                with self.assertRaisesRegex(RuntimeError, "runtime aborted"):
                    rt.get_var("z")
                return str(error.exception)
            finally:
                if fault == "challenge":
                    link.abort_link()
                else:
                    link.stop_link()

        with (
            patch.object(tls_channel.Channel, "SendAsync", send),
            ThreadPoolExecutor(3) as pool,
        ):
            out = list(pool.map(run, range(3)))
        if prover is None:
            np.testing.assert_array_equal(api.Io(3, cfg).reconstruct(out), expected)
        else:
            self.assertEqual(changed, [(prover - 1) % 3])
            if fault == "challenge":
                self.assertIn("challenge mismatch", out[(prover - 1) % 3])


if __name__ == "__main__":
    unittest.main()
