# ACTIVE3

ACTIVE3 is an experimental three-server backend for deterministic, secret-in /
secret-out PPHLO computations. The examples cover inference and bounded
training loops. It supports one static, actively corrupt server
with abort, assuming private authenticated channels, fresh randomness, and a
client that distributes consistent inputs and checks all three outputs for
the same invocation. It is a research implementation. The following is a
design argument and a review guide. It has not had independent security review.

## Runtime boundary

Use ProtocolKind.ACTIVE3, FM64 and three parties. See
[the inference suite](../../../../examples/python/ml/active3/README.md).
As with ABY3, rank i stores components i and i+1 (indices modulo three).
Arithmetic combines them by addition and binary by XOR. Physical types use
the ABY3 layout. The factory registers ACTIVE3 wrappers for all secret
products. Arithmetic wrappers call ABY3's MulAA and MatMulAA kernels
directly and record their wires for mandatory verification. Other
wrappers implement AND, conversion, comparison and fixed-point truncation.
Owner-local secret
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
names and result metadata. Before decoding an ACTIVE3 output the Python
binding requires three byte-identical metadata records and checks the
boundaries of every serialized chunk. The client then checks types,
shapes and matching replicated components at reconstruction. Each component has at least one honest holder. An honest
client must bind sender, program, invocation and output slot in its transport.
The raw SPU share format has no anti-replay token.

Scope excludes adaptive corruption, side channels, denial of service,
guaranteed output delivery, malicious client deserialization, untrusted
executables and randomness-dependent public programs. Inputs, weights,
graph and precision policy must be agreed before running. The training-data
owner and output client are outside the server corruption set. Use the
example's certificate-pinned TLS 1.3 transport for remote execution.
The raw BRPC mode assumes equivalent external protection. The trusted
loopback Python scheduler in the original examples accepts Python objects
and is unsuitable for an adversarial deployment.

## FM64 online products and deferred lifting

Let U = i-1 and V = i+1 verify P = i. In the online phase all components,
masks and arithmetic product wires are 64-bit words. For scalar or
rectangular matrix products, write

    D_i = x_i y_i + x_i y_(i+1) + x_(i+1) y_i,
    z_i = D_i + rho_i - rho_(i+1) mod 2^64.

P sends z_i to U using the original ABY3 rotate. The wrappers take
immutable snapshots of the inputs and output. Both ABY3 kernels consume
one output-sized pair of PRSS arrays. A private pre-call copy of PrgState
replays precisely that draw for the local audit record, without advancing
or replacing the live stream. The copy is never used for fresh masks.
Changing the ABY3 draw order or allowing concurrent kernels would require
revisiting this integration. The Boolean online equations use AND and XOR
on the active bits. The honest pair's PRSS masks the wire received by a
corrupt server. No intermediate value is opened.

At verification time, zero-extend the individual 64-bit operands and
masks before recomputing the following difference in Z/(2^128), including
the full inner sum in each matrix output.

    h_i = D_i + rho_i - rho_(i+1) - z_i mod 2^128,
    delta_i = floor(h_i / 2^64).

For honest P the low half of h_i is zero. P and V take a fresh private
64-bit PRSS word t per output. P sends u = delta_i - t mod 2^64 to U.
The two shares arrive before the verifiers release the initial batch
challenge. U gets no clear correction and V receives no z_i. U and V
then use the following additive claim shares in Z/(2^128).

    U: z_i - rho_i - x_i y_i + 2^64 u
    V: rho_(i+1) + 2^64 t

Their sum should equal x_i y_(i+1) + y_i x_(i+1) for a scalar product.
For matrices the second summand is X_(i+1) Y_i, preserving the operand
order. U holds the first components and V the second. Together the honest
verifiers define the expected relation even if P uses different local
buffers. Any choice of the correction preserves the low 64 bits. It must
be fixed before the coefficients, since adaptive upper bits could cancel
a projected error. Each output costs 8 bytes online and another 8 for the
masked correction, per party, before proof traffic and framing.

Each scalar equation has a fresh weight. Each matrix equation uses
independent row and column weights and is projected bilinearly before
concatenation. Corrections are per output, including for matrices.
For Boolean products, embed each bit in GF(2^128) with modulus
X^128 + X^7 + X^2 + X + 1.

## Interactive distributed check

For each prover, each verifier draws a fresh 128-bit contribution after
receiving its proof share (initially, the online records). They send to
each other and P. AES-CTR expands the XOR seed. With corrupt P, at least
one fresh contribution is unavailable until both shares have been fixed,
even under rushing. With a corrupt verifier, the other verifier compares
its entire challenge history to the honest prover's before releasing
masked values. Challenge agreement matters because a verifier could
otherwise use different projections to extract information.

Split the vectors into at most q rows and zero-pad their tails. P shares
the matrix H of row-pair inner products additively between U and V. The
verifiers record the old claim minus the trace of H. Independent random
row weights r and s fold the vectors and replace the claim by r^T H s.
Repeat until a reduction produces at most 64 columns. In the final round,
append independent random rows to the two operands, with coefficient one
and excluded from the trace. U gets the left mask and V the right mask.
Each verifier learns only the other side's masked vector, its final claim
share and the trace residuals at opening.

Arithmetic uses q = 8. Both paths share the lifting, initial combination
and first q-by-q core of H. The first fold reads the common vector once.
Each path uses fresh independently sampled contributions in every round,
including the first projection. Both proof shares for both paths must
be fixed before either challenge is available to a corrupt prover. Later
matrices, terminal mask rows, border cells and masked openings are separate.
Even a one-round proof shares only the core. Both challenge histories are
checked before opening. The shared trace is tested once and all subsequent
traces and both terminal dot products must pass individually. All parties
exchange accept flags. Binary proofs retain one path with q = 4.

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

The following bounds use the ideal uniform-coefficient hybrid. A nonzero
low-limb error has 2-adic valuation at most 63. It must lose at least
128 - 63 = 65 bits of precision to disappear. If a trace test passes, at
least one core entry of the matrix error has valuation no greater than
the incoming error. In one random linear projection, condition on all but
a coefficient of minimum valuation. Its odd part is invertible. Thus
the probability of at least j bits of additional loss is at most 2^(-j).
A fixed additive term cannot increase this bound. At the masked terminal
step first select an original column containing such a core entry. The
mask row is an affine term in the projection of this column. The mask
column is an affine term in the second projection.

The initial batch costs at most two **shared** linear projections.
View the separate matrices as blocks with independent row/column weights.
Scalar errors can be included in a constant row with independent column
weights. A single shared projection suffices if a scalar error attains
the minimum. The two-projection bound covers both cases.

Let Q(t,b) bound the probability of losing at least b bits in t projections.
For b > 0 it is the probability of fewer than t heads in b+t-1 fair tosses.

    Q(t,b) = sum_{j=0}^{t-1} binom(b+t-1,j) / 2^(b+t-1)
    Q(t,0) = 1

For L reductions per path, including the final masked one, the bound is

    Q(2,65) + sum_{i=0}^{64} (i+1)/2^(i+2) * Q(2L,65-i)^2.

The sum conditions on the dominating loss i of two shared geometric
variables. Only the conditional continuation bound is squared. A prover
may adapt later proof matrices using both paths' previous challenges.
Given the prefix, the two current matrices are fixed before fresh,
independent projections. The product of the two remaining Q bounds is
therefore a valid backward-induction bound even for such adaptation.
Simply squaring a single-path probability would undercount shared errors.

Run `python3 soundness.py` to check exact rational values using both a
binomial formula and a recurrence. With at most 2^21 concatenated terms,
q = 8 and terminal length 64, L <= 5. The worst single-path bound is
2^-33.36. The dual bound is below 2^-47.54 per arithmetic batch. In the
binary field, the degree bound is at most 2/2^128 initially and 2/2^128
per reduction, below 2^-123 for at most 2^32 terms.

A scalar product or AND bit contributes two terms. A projected m-by-k
times k-by-n product contributes 2k. Oversized Hadamard records are
split locally, and oversized matrix inner dimensions use separately
checked partial products that are added locally. Arithmetic batches flush
before exceeding the term cap. A public 512 MiB memory estimate can also
trigger a check. This estimate is advisory.

With one corrupt server only one prover can submit false low wires.
A conservative union bound over 128 batches of each kind is below 2^-40.54.
This is an example accounting budget, not a runtime limit. Within one
fail-closed invocation, a wrong result requires acceptance of the first
batch containing a false online equation. Which batch is first is fixed
before its fresh coefficients. Conditioning on that prefix gives the
per-batch bound, without assuming independent executions. Budget separately
for repeated invocations and retries. High-only corrections cannot alter
an online output and need not satisfy the low-wire error bound.

### Randomness assumptions

These numerical bounds concern independent uniform coefficients. Actual
challenges expand fresh public 128-bit seeds using AES-CTR. They are
computational and incur an additional expansion assumption. One can
model fresh AES expansions with an ideal cipher, accounting separately
for repeated keys, advance queries and the PRP/PRF switching term. No
numerical estimate for those terms is included in the exponents above.
Digest checks assume collision resistance. Private masks require separate
secure hidden-seed PRG streams. This is not a 128-bit statistical or
composable security certification.

For clarity, the check does not require a seed and its expansion to look
jointly random. In the corrupt-prover case, stop at the instant the last
honest verifier fixes its received share, just before its fresh coin. At
that point the error matrix, both masks if present, and the trace test
are fixed. The current projection's valuation loss (or zero in the field)
is a test on that fixed state and expanded coefficients alone. The
verifiers compute the same projection regardless of the prover's later
actions. For a reduction based on a hidden-seed PRG test, the distinguisher
can generate the prefix, test this single transition on its challenge
string, and stop without continuing the public transcript. For the ring,
weight the transition by the remaining geometric-tail bound given the
new valuation, clipped at 128. After the fork use the product potential. That weight is efficiently computable
and lies in [0,1]. Averaging over real prefixes and telescoping the
potential over rounds gives one distinguishing term per expansion.
Replacing entire transcripts after publishing their seeds would be
invalid. This argument concerns soundness with a corrupt prover. In
the corrupt-verifier case privacy relies on hidden masks even if the
public contributions are biased.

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
  See §4.1.1 for deferred correction and Appendix G.6.2 for sharing work
  across two recursive checks. The matrix projections, explicit trace
  residuals and masked vector terminal check here require the separate
  analysis above.
- [Li et al., USENIX Security 2023](https://www.usenix.org/conference/usenixsecurity23/presentation/li-yun).
  The distributed two-verifier approach and need for terminal masking
  motivate the binary path. Here the check uses a characteristic-two field
  with the same recursive bilinear compression as the arithmetic path.
  No Fiat-Shamir heuristic or preprocessing dealer is used for proofs.
- [Exact fixed-point multiplication for replicated 3PC, ePrint 2026/822](https://opencryptology.org/2026/822).
  This is a related quotient-correction approach. ACTIVE3 uses the two
  prefix carry counts above on an FM64 input and does not implement a
  general cross-ring signed extension. Exact truncation is relative to
  the wrapped FM64 product. It cannot recover discarded product overflow.
