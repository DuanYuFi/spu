# ACTIVE3

ACTIVE3 is an experimental three-server backend for deterministic, secret-in /
secret-out PPHLO inference. It supports one static, actively corrupt server
with abort, assuming private authenticated channels, fresh randomness, and a
client that distributes consistent inputs and checks all three outputs for
the same invocation. It is a research implementation. The following is a
design argument and a review guide. It has not had independent security review.

## Runtime boundary

Use ProtocolKind.ACTIVE3, FM64 and three parties. See
[the inference suite](../../../../examples/python/ml/active3/README.md).
As with ABY3, rank i stores components i and i+1 (indices modulo three).
Arithmetic combines them by addition and binary by XOR. Physical types use
the ABY3 layout. The protocol factory registers only local share operations
from ABY3. It installs separate implementations of every secret product,
conversion, comparison bit and fixed-point truncation. Owner-local secret
inputs are shared. There is no in-program secret reveal, OT, ORAM, shuffle,
private output, snapshot, inter-op parallel execution or unchecked fallback.
A graph requiring a missing kernel or context fork must fail. Use fresh
runtimes after failure. Direct kernel calls bypass the device transaction
and are for tests only.

Begin binds the serialized executable, config, a public PRG check word,
types, shapes, public values and overlapping input components using BLAKE3.
Only the two holders compare a secret component. Finish drains all proof
queues and checks overlapping outputs before publishing to the symbol table.
The Python wrapper blocks reads of results after a failed run, including stale
names. The client checks types, shapes and matching replicated components
at reconstruction. Each component has at least one honest holder. An honest
client must bind sender, program, invocation and output slot in its transport.
The raw SPU share format has no anti-replay token.

Scope excludes adaptive corruption, side channels, denial of service,
guaranteed output delivery, malicious client deserialization, untrusted
executables and randomness-dependent public programs. Inputs, weights,
graph and precision policy must be agreed before running. The training-data
owner and output client are outside the server corruption set. Network
isolation or authenticated transport is a deployment responsibility. Bare
BRPC plus IP addresses alone does not supply that guarantee.

## Product records

Let U = i-1 and V = i+1 verify prover P = i. For arithmetic the online wire is

    z_i = x_i y_i + x_i y_(i+1) + x_(i+1) y_i + rho_i - rho_(i+1).

Products can be rectangular matrix products. Input components are zero
extended, masks and sent wires use Z/(2^256), and only the low 64 bits
feed the next SPU gate. The high part is fixed *before* coefficients are
drawn. A prover allowed to supply arbitrary upper bits after seeing a
coefficient could erase certain high-bit errors. Boolean wires instead
use AND and XOR on active bits. The PRSS stream held by the honest pair
masks the wire entering a corrupt recipient. No intermediate clear value
is opened. U has a copy of z_i, rho_i, x_i and y_i. V has rho_(i+1),
x_(i+1) and y_(i+1). Together the honest parties define the expected
components even if P uses unrelated local buffers.

U's claim is z_i - rho_i - x_i y_i and V's is rho_(i+1). Their sum must
equal the inner product of U's (x_i,y_i) with V's (y_(i+1),x_(i+1)).
Weights multiply both U terms and both claim shares. A matrix uses
independent left and right weights to project the equation to a scalar
before concatenation. Each bit of a binary equation embeds in GF(2^64)
with modulus X^64 + X^4 + X^3 + X + 1. No packed integer carry enters it.

## Interactive distributed check

For each prover, each verifier draws a fresh 128-bit contribution after
receiving its proof share (initially, the online records). They send to
each other and P. AES-CTR expands the XOR seed. With corrupt P, at least
one fresh contribution is unavailable until both shares have been fixed,
even under rushing. With a corrupt verifier, the other verifier compares
its entire challenge history to the honest prover's before releasing
masked values. Challenge agreement matters because a verifier could
otherwise use different projections to extract information.

The scalar path splits each vector into q <= 4 rows, zero padding the tail. P additively
shares every entry of H, the matrix of row-pair inner products. The verifiers
record the difference of their old claim and the trace of H. Independent
random row weights r and s fold the vectors and replace the claim by
r^T H s. Repeat down to at most 64 columns. In the last step append two
fresh independent random mask rows with coefficient one, excluded from
the trace. P gives U only its own mask row and V only its own. Each
verifier learns the other side's masked vector, its share of the final
claim and its trace residuals. Check the final dot product and every
residual individually. All ranks exchange accept flags.

Starting at 8192 binary ANDs the first reduction packs 16 consecutive
equations per column, with weight R_i C_j on row i of column j. The
prover computes all 16 by 16 row dot products with 4-bit lookup buckets.
Each bucket XORs column weights with a fixed operand pattern, so expanding
the bucket indices and multiplying by R_i gives the same matrix as
explicit field arithmetic. Each verifier evaluates its own linear form with
two byte lookups per column. The initial weights and the subsequent row
projections use separate challenges. No final mask is omitted.

For an honest prover the view of one verifier can be generated using
uniform matrix shares and its own mask, the other masked vector sampled
uniformly, the additive complements of its residuals, and the complementary
claim determined by the two masked vectors. The other mask is independent
of the transcript even when challenges are selected by the corrupt
verifier. For a corrupt prover, the two verifiers exchange the final
data on their private channel. The prover already knows the intended
witness components, and the tests depend only on those and its messages.
Online messages from the honest successor are masked independently even
after a false wire. Thus later checks may be deferred while processing
a fixed, non-revealing graph. Acceptance enforces the online equations
except for the probability below. Local deterministic operations preserve
the replicated interpretation by induction.

## Soundness accounting

In the ideal uniform-coefficient hybrid, a false scalar relation persists
unless a random projection kills its error. If the trace check passes, at
least one entry of the matrix error has valuation no greater than that
of the incoming error. Each linear projection can increase the minimum
2-adic valuation by at most a geometrically distributed loss with tail
Pr[loss >= j] <= 2^(-j). Condition on all coefficients but one attaining
the minimum. Its odd part is invertible. An affine constant (the fixed mask
coefficient) can only force a smaller loss when it has lower valuation.
This argument applies conditionally at every level, including the two
initial projections on a block diagonal matrix of independent gates.
Starting with a false low limb, at least 193 lost bits are needed to reach
zero. With t = 2 + 2L projections at L levels, the tail is bounded by the
probability of fewer than t heads in 193+t-1 fair tosses. In the binary
field the initial weighted sum fails with probability at most 2/2^64 and
each bilinear test adds at most 2/2^64 by the degree bound.

Run python3 soundness.py to recompute. For <= 2^32 inner-product terms per
check the bounds are below 2^-105 and 2^-59 respectively. Sum over checks
and executions. For hidden masks assume secure private PRG streams.
For public challenges the seed is revealed. We model fresh public AES-CTR
expansions as random coefficients (ideal cipher heuristic, ignoring block
collisions and advance key guesses). Ordinary hidden-seed PRG security
alone does not imply this assumption. Digest checks assume collision
resistance. These estimates do not establish 128-bit statistical security
or a composable security certification.

## Mixed circuits

Split the three components into separate binary shares. The majority bit
uses c XOR ((a XOR c) AND (b XOR c)). A parallel prefix adder combines
parity and shifted majority. For truncation define C_b as the overflow of
the sum of the three unsigned b-bit residues. C_b is majority[b-1] plus
the prefix carry into b. Let S be the sign of the 64-bit reconstructed
value. The exact signed floor after shifting by t, 1 <= t <= 63, is

    sum_i ((x_i mod 2^63) >> t) + C_t - (C_63 + S) * 2^(63-t).

Two parallel reduction trees compute the required carries. Only five
binary bits per word require arithmetic injection. Injection splits
the three XOR components and uses two checked applications of
a XOR b = a + b - 2ab on bits. Full B2A applies this bitwise.
A zero shift returns its input. As elsewhere in SPU, users must choose
precision and ranges that avoid unintended fixed-point overflow.

## References and deviations

- [Li et al., CCS 2024, §4 and §5](https://eprint.iacr.org/2024/700).
  The implementation uses wider online wires, matrix projections, explicit
  trace residuals and a masked vector terminal check.
- [Li et al., USENIX Security 2023](https://www.usenix.org/conference/usenixsecurity23/presentation/li-yun).
  The distributed two-verifier approach and need for terminal masking
  motivate the binary path. Here the check uses a characteristic-two field
  with the same recursive bilinear compression as the arithmetic path.
  No Fiat-Shamir heuristic or preprocessing dealer is used for proofs.
