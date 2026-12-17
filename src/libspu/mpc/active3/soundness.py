# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Projection bounds in the ideal uniform-coefficient hybrid, per proof."""

from fractions import Fraction
from math import comb, log2


def levels(terms):
    assert terms > 0
    rounds = 1
    while (terms + 3) // 4 > 64:
        terms = (terms + 3) // 4
        rounds += 1
    return rounds


def ring(terms):
    # v_2(error) <= 63. To reach 256, need at least 193 tails
    # before seeing t heads. Two projections for initial matrix batching
    # and two projections in each reduction (including the mask step).
    t = 2 + 2 * levels(terms)
    n = 193 + t - 1
    return Fraction(sum(comb(n, k) for k in range(t)), 2**n)


def binary(terms):
    # The packed first reduction uses row and column weights, degree two,
    # and consumes a factor of 16 rather than 4. Count the extra degree
    # but keep the conservative depth of an all-four-way reduction.
    return Fraction(2 + 2 * levels(terms), 2**128)


def check_field():
    """Rabin test for X^128 + X^7 + X^2 + X + 1 over GF(2)."""
    modulus = (1 << 128) | 0x87

    def reduce(a, b):
        while a.bit_length() >= b.bit_length():
            a ^= b << (a.bit_length() - b.bit_length())
        return a

    x = 2
    for step in range(1, 129):
        square = sum(((x >> k) & 1) << (2 * k) for k in range(128))
        x = reduce(square, modulus)
        if step == 64:
            a, b = modulus, x ^ 2
            while b:
                a, b = b, reduce(a, b)
            assert a == 1
    assert x == 2


if __name__ == "__main__":
    check_field()
    for bound in (2**16, 2**24, 2**32, 2**48):
        print(
            f"{bound=:>16} rounds={levels(bound):2} "
            f"ring={-log2(ring(bound)):.2f} bits, "
            f"binary={-log2(binary(bound)):.2f} bits"
        )
    assert levels(256) == 1 and levels(257) == 2
    assert ring(2**32) < Fraction(1, 2**105)
    assert binary(2**32) < Fraction(1, 2**123)
