# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Projection bounds in the ideal uniform-coefficient hybrid, per proof."""

from fractions import Fraction
from math import comb, log2

MAX_TERMS = 1 << 21
MAX_BINARY_TERMS = 1 << 32
NEEDED = 128 - 63  # even a change of bit 63 must vanish in the full ring


def levels(terms, q=8):
    """The masked final reduction also counts as a level."""
    assert terms > 0 and q > 1
    rounds = 1
    while (terms + q - 1) // q > 64:
        terms = (terms + q - 1) // q
        rounds += 1
    return rounds


def tail(t, remaining):
    """At least remaining tails before the t-th head."""
    if remaining <= 0:
        return Fraction(1)
    n = remaining + t - 1
    return Fraction(sum(comb(n, j) for j in range(t)), 2**n)


def dual(t, remaining):
    # Two shared linear projections, each dominated by a geometric loss.
    # Charge shared failure only once. Condition on the sum i of the
    # dominating shared losses before multiplying the per-path bounds.
    return tail(2, remaining) + sum(
        Fraction(i + 1, 2 ** (i + 2)) * tail(t, remaining - i) ** 2
        for i in range(remaining)
    )


def ring(terms):
    assert 0 < terms <= MAX_TERMS
    return dual(2 * levels(terms), NEEDED)


def binary(terms):
    # Batched row/column weights are degree two. The packed reduction
    # decreases length by 16, so all-four-way depth is conservative.
    assert 0 < terms <= MAX_BINARY_TERMS
    return Fraction(2 + 2 * levels(terms, q=4), 2**128)


def independent_check(t, remaining):
    # Cross-check the negative-binomial tail by integer enumeration of
    # first-head transitions, without binomial coefficients.
    def one_step(p):
        out = [Fraction(1)]
        for i in range(1, len(p)):
            out.append((p[i] + out[-1]) / 2)
        return out

    v = [Fraction(1)] + [Fraction(0)] * remaining
    for _ in range(t):
        v = one_step(v)
    v = [p * p for p in v]
    return one_step(one_step(v))[-1]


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
    for depth in range(1, 6):
        bound = 64 * 8**depth
        assert levels(bound) == depth and levels(bound + 1) == depth + 1
        assert ring(bound) == independent_check(2 * depth, NEEDED)
        print(
            f"terms <= {bound:>7} levels={depth} "
            f"single={-log2(tail(2 + 2 * depth, NEEDED)):.4f} bits "
            f"dual={-log2(ring(bound)):.4f} bits"
        )
    assert bound == MAX_TERMS
    assert levels(256, 4) == 1 and levels(257, 4) == 2
    assert ring(MAX_TERMS) < Fraction(1, 2**47)
    assert binary(MAX_BINARY_TERMS) < Fraction(1, 2**123)
    # A conservative union budget, independent of any first-error argument.
    budget = 128 * (ring(MAX_TERMS) + binary(MAX_BINARY_TERMS))
    assert budget < Fraction(1, 2**40)
    print(f"binary bound = {-log2(binary(MAX_BINARY_TERMS)):.4f} bits")
    print(f"union over 128 checks of each kind = {-log2(budget):.4f} bits")
