# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Exercise the pybind/PPHLO path, output blocking and reconstruction."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from spu import api, libspu


class Active3Test(unittest.TestCase):
    def setUp(self):
        self.config = libspu.RuntimeConfig(
            protocol=api.parse_protocol_kind("ACTIVE3"),
            field=libspu.FieldType.FM64,
            fxp_fraction_bits=18,
        )
        self.io = api.Io(3, self.config)
        self.secret = libspu.Visibility.VIS_SECRET

    def test_io(self):
        for x in (np.arange(9, dtype=np.int32), np.array([True, False, True])):
            shares = self.io.make_shares(x, self.secret, 1)
            np.testing.assert_array_equal(self.io.reconstruct(shares), x)
            chunk = libspu.ValueChunk()
            chunk.ParseFromString(shares[2].share_chunks[0])
            payload = bytearray(chunk.content)
            payload[0] ^= 1
            chunk.content = bytes(payload)
            shares[2].share_chunks = [chunk.SerializeToString()]
            with self.assertRaisesRegex(RuntimeError, "replica mismatch"):
                self.io.reconstruct(shares)

    def test_check_before_decode(self):
        x = np.arange(10, dtype=np.int32)
        self.config.share_max_chunk_size = 32
        io = api.Io(3, self.config)
        shares = io.make_shares(x, self.secret)
        self.assertGreater(len(shares[0].share_chunks), 1)
        np.testing.assert_array_equal(io.reconstruct(shares), x)
        initial = shares[0].meta
        shares[0].meta = b""
        with self.assertRaisesRegex(RuntimeError, "output metadata"):
            io.reconstruct(shares)
        shares[0].meta = initial
        chunk = libspu.ValueChunk()
        chunks = shares[0].share_chunks
        chunk.ParseFromString(chunks[-1])
        chunk.content = bytes(chunk.content) + b"extra"
        chunks[-1] = chunk.SerializeToString()
        shares[0].share_chunks = chunks
        with self.assertRaisesRegex(RuntimeError, "invalid ACTIVE3 share chunk"):
            io.reconstruct(shares)

    def test_abort_and_stale_output(self):
        def forward(x, w):
            return jnp.maximum(x @ w, 0.0)

        x = np.array([[0.5, -1.0]], np.float32)
        w = np.array([[0.5, 1.0], [0.75, -1.0]], np.float32)
        hlo = jax.jit(forward).lower(x, w).compiler_ir("hlo")
        src = libspu.CompilationSource(
            libspu.SourceIRType.XLA,
            hlo.as_serialized_hlo_module_proto(),
            [self.secret] * 2,
        )
        exe = libspu.Executable(
            name="active3_relu",
            input_names=["x", "w"],
            output_names=["out"],
            code=api.compile(src, libspu.CompilerOptions()),
        )
        inputs = [self.io.make_shares(a, self.secret) for a in (x, w, -x)]
        desc = libspu.link.Desc()
        desc.recv_timeout_ms = 10000
        for i in range(3):
            desc.add_party(str(i), f"local_{i}")

        def run(rank):
            link = libspu.link.create_mem(desc, rank)
            try:
                rt = api.Runtime(link, self.config)
                rt.set_var("x", inputs[0][rank])
                rt.set_var("w", inputs[1][rank])
                rt.run(exe)
                out = rt.get_var("out")
                if rank == 1:
                    rt.set_var("x", inputs[2][rank])
                with self.assertRaisesRegex(
                    RuntimeError, "replica or program mismatch"
                ):
                    rt.run(exe)
                with self.assertRaisesRegex(RuntimeError, "runtime aborted"):
                    rt.get_var("out")
                with self.assertRaisesRegex(RuntimeError, "runtime aborted"):
                    rt.get_var_meta("out")
                with self.assertRaisesRegex(RuntimeError, "busy or aborted"):
                    rt.run(exe)
                return out
            finally:
                link.stop_link()

        with ThreadPoolExecutor(3) as pool:
            output = list(pool.map(run, range(3)))
        np.testing.assert_allclose(
            self.io.reconstruct(output), forward(x, w), atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
