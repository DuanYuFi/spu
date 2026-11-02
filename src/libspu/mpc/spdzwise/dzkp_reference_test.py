"""Independent integer specification of Efficient 3PC's binary verification.

This oracle uses Lagrange evaluation directly, not the C++ coefficient code.
Run with: python3 src/libspu/mpc/spdzwise/dzkp_reference_test.py
"""

from itertools import product
from pathlib import Path
import random
import unittest

P = 2**61 - 1
HALF = pow(2, -1, P)
FIRST_LAMBDA = 32
LAMBDA = 8
MAX_BITS = 2**20
REPETITIONS = 2


def evaluate(points, r):
    result = 0
    for x, y in points:
        numerator = denominator = 1
        for other, _ in points:
            if other != x:
                numerator = numerator * (r - other) % P
                denominator = denominator * (x - other) % P
        result = (result + y * numerator * pow(denominator, -1, P)) % P
    return result


def lift(x, xn, y, yn, rho, rhon, z):
    a, b, c, d, e, f = x, yn, y, xn, (x & y) ^ z ^ rho, rhon
    u = [-2*a*c*(1-2*e), c*(1-2*e), a*(1-2*e), -HALF*(1-2*e)]
    v = [b*d*(1-2*f), d*(1-2*f), b*(1-2*f), 1-2*f]
    return [a % P for a in u], [b % P for b in v]


class ReferenceTest(unittest.TestCase):
    def test_exhaustive_relation(self):
        for bits in product((0, 1), repeat=7):
            x, xn, y, yn, rho, rhon, z = bits
            u, v = lift(*bits)
            residual = (sum(a*b for a, b in zip(u, v)) + HALF) % P
            self.assertEqual(residual, z ^ (x & y) ^ (x & yn) ^ (xn & y) ^ rho ^ rhon)

    def test_recursive_oracle_including_padding_and_final_masks(self):
        rng = random.Random(20261102)
        for m in (1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 257):
            u, v = [], []
            for _ in range(m):
                x, xn, y, yn, rho, rhon = [rng.randrange(2) for _ in range(6)]
                z = (x & y) ^ (x & yn) ^ (xn & y) ^ rho ^ rhon
                a, b = lift(x, xn, y, yn, rho, rhon, z)
                u.extend(a)
                v.extend(b)
            groups = (m+7)//8
            original_u, original_v = u, v
            u, v = [0]*(32*groups), [0]*(32*groups)
            total_weight = 0
            for group in range(groups):
                for slot in range(8):
                    gate = slot*groups+group
                    if gate >= m:
                        continue
                    weight = 1 << (group%32)
                    total_weight += weight
                    for k in range(4):
                        u[32*group+4*slot+k] = original_u[4*gate+k]*weight % P
                        v[32*group+4*slot+k] = original_v[4*gate+k]
            self.assertLess(total_weight, P)
            target = -total_weight * HALF % P
            round_number = 0
            while True:
                compression = FIRST_LAMBDA if round_number == 0 else LAMBDA
                round_number += 1
                groups = (len(u) + compression - 1) // compression
                u += [0] * (groups * compression - len(u))
                v += [0] * (groups * compression - len(v))
                up = [list(enumerate(u[i:i+compression], 1)) for i in range(0, len(u), compression)]
                vp = [list(enumerate(v[i:i+compression], 1)) for i in range(0, len(v), compression)]
                if groups == 1:
                    up[0].append((0, rng.randrange(P)))
                    vp[0].append((0, rng.randrange(P)))
                degree = 2*compression if groups == 1 else 2*compression-2
                polynomial = [(k, sum(evaluate(a, k)*evaluate(b, k)
                    for a, b in zip(up, vp)) % P) for k in range(degree + 1)]
                self.assertEqual(sum(evaluate(polynomial, k) for k in range(1, compression+1)) % P, target)
                r = rng.randrange(compression+1, P)
                u = [evaluate(a, r) for a in up]
                v = [evaluate(b, r) for b in vp]
                target = evaluate(polynomial, r)
                self.assertEqual(sum(a*b for a, b in zip(u, v)) % P, target)
                if groups == 1:
                    break

    def test_final_mask_has_nonzero_coefficient_at_allowed_challenges(self):
        for size in (8, 32):
            basis = [(0, 1)] + [(i, 0) for i in range(1, size+1)]
            for r in (size+1, size+2, P-1):
                self.assertNotEqual(evaluate(basis, r), 0)
            for r in range(1, size+1):
                self.assertEqual(evaluate(basis, r), 0)

    def test_compression_parameters_match_cpp(self):
        header = Path(__file__).with_name("dzkp.h").read_text()
        self.assertRegex(header, r"kLambda\s*=\s*8;")
        self.assertRegex(header, r"kBatchBits\s*=\s*1\s*<<\s*20;")
        self.assertRegex(header, r"kRepetitions\s*=\s*2;")
        self.assertRegex(header, r"kFirstLambda\s*=\s*32;")
        n, rounds = 4 * MAX_BITS, 0
        while n > 1:
            compression = FIRST_LAMBDA if rounds == 0 else LAMBDA
            n = (n + compression - 1) // compression
            rounds += 1
        self.assertEqual(rounds, 7)



if __name__ == "__main__":
    unittest.main()
