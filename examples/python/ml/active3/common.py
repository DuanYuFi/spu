# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Data-only serialization for benchmark shares."""

import base64

from spu import libspu


def config(protocol):
    cfg = libspu.RuntimeConfig(
        protocol=getattr(libspu.ProtocolKind, protocol), field=libspu.FieldType.FM64
    )
    cfg.fxp_fraction_bits = 18
    return cfg


def encode(s):
    return [base64.b64encode(b).decode("ascii") for b in [s.meta, *s.share_chunks]]


def decode(fields):
    s = libspu.Share()
    meta, *chunks = [base64.b64decode(x, validate=True) for x in fields]
    s.meta, s.share_chunks = meta, chunks
    return s
