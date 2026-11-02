# Efficient 3PC binary verification

ABFL remains the default. `DZKP_USS23` is the sole Efficient 3PC backend.
It uses first-round compression 32, later compression 8, F61 arithmetic,
up to 2²⁰ active AND bits per proof batch, and two repetitions with paired
Fiat–Shamir transcripts, simultaneous provers and bounded batch aggregation.
Security is computational in the random-oracle model.
The selection is serialized in C++/protobuf/JSON/Python and agreed at startup.
Invalid values and configuration disagreements reject; no backend fallback exists.

```json
{
  "protocol": "SPDZWISE",
  "field": "FM64",
  "spdzwise_config": {
    "domain": "RING",
    "boolean_verification": "DZKP_USS23"
  }
}
```

```python
config.spdzwise_config.boolean_verification = libspu.SpdzWiseConfig.DZKP_USS23
```

## Specification and orientation

The specification is Li et al., *Efficient 3PC for Binary Circuits with
Application to Maliciously-Secure DNN Inference*, §3.2, §4 and **Securely
Computing Fvrfy**, Appendix B.0.1 in the
[USENIX proceedings](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf).
The [ePrint full version](https://eprint.iacr.org/2023/909.pdf) uses different
appendix numbering; identify the protocol by its title. ePrint returned HTTP
403 during the initial implementation, so the proceedings protocol box was used.

The authors' implementation was examined at commit
[`e6bf70030cc76659a75fb942c2442311b5c1c774`](https://github.com/AntCPLab/malicious_3pc_binary/tree/e6bf70030cc76659a75fb942c2442311b5c1c774):
[BinaryCheck.hpp](https://github.com/AntCPLab/malicious_3pc_binary/blob/e6bf70030cc76659a75fb942c2442311b5c1c774/Protocols/BinaryCheck.hpp)
contains packed first-round computation, lookup tables, masked proofs and
hash challenges; [Malicious3PCProtocol.hpp](https://github.com/AntCPLab/malicious_3pc_binary/blob/e6bf70030cc76659a75fb942c2442311b5c1c774/Protocols/Malicious3PCProtocol.hpp)
contains pairwise proof masks and queued proof/verification scheduling. Its
other PPML primitives are not used. This implementation retains explicit final
vector masks, canonical encodings, rejection sampling and transcript agreement.

SPU stores `(x_i,x_(i+1))` and sends its local output to `i-1`. This reverses
the paper's cyclic convention `(x_i,x_(i-1))`, send to `i+1`.

| Role for prover i | SPU rank | Witness copy |
| --- | --- | --- |
| Prover | i | Both input/rho shares and sent z |
| u verifier | i-1 | Its second x/y/z/rho components |
| v verifier | i+1 | Its first x/y/rho components |

The online equation is
`z_i = x_i*y_i XOR x_i*y_(i+1) XOR x_(i+1)*y_i XOR rho_i XOR rho_(i+1)`.
Each AND snapshots x/y/z and both original rho components before callers can
modify inputs. Narrow values pack across calls; only declared active bits
contribute to the count. Storage padding is excluded. Padding that an existing
conversion circuit intentionally computes as actual full-width gates is checked.

Set `a=x_i`, `c=y_i`, `e=(x_i*y_i) XOR z_i XOR rho_i`,
`b=y_(i+1)`, `d=x_(i+1)`, `f=rho_(i+1)`. Over `p=2^61-1`,

```
g = (-2ac(1-2e), c(1-2e), a(1-2e), -(1-2e)/2)
h = (bd(1-2f), d(1-2f), b(1-2f), 1-2f)
```

`<g,h> + 1/2` is exactly the binary error bit, either 0 or 1.

## Weighted first round and local computation

For m gates let `s=ceil(m/8)`. Polynomial group t contains gate indices
`t, s+t, ..., 7s+t`, omitting indices >=m. These provide 32 interpolation
nodes at 1…32. Each g tuple is multiplied by `w_t=2^(t mod 32)`; h is unchanged.
Missing tuples are four zeros, not the lifted representation of a zero gate.
The target becomes `-sum(valid gate weights)/2`, not `-m/2`.

Weights are positive and the maximum accumulated error is at most
`m*2^31 <= 2^51 < p`. Errors therefore cannot cancel. The weights implement
§4.2's packed-integer summation idea; they do not introduce random coefficients
or change which gates are verified. A full 32-group stripe has weight sum
`2^32-1`; the partial stripe is counted exactly.

The first Gram matrix is computed with 64-bit Boolean operations. The weighted
sum of a 64-lane mask is its low 32 bits plus its high 32 bits; negative lanes
subtract twice this value. No 4m-element field expansion is needed. Eight
8-entry lookup tables evaluate the folded vector after the challenge; only the
u fold receives the weight. The output length is s.

Later rounds pad to multiples of 8. They form the Gram matrix before
interpolating once. The coefficient transform `B^T M B` takes cubic rather
than quartic work in the compression parameter. At most 32 canonical products
accumulate before modular reduction: `32*(p-1)^2 < 2^127`. Two Mersenne folds
preserve the accumulator's high bits. Folding uses precomputed Lagrange
weights and disjoint destination buffers. Local work uses the existing YACL
pool; there is no additional pool or asynchronous background proof pipeline.

The final round has one group. It adds independent `p(0)=eta`, `q(0)=tau`,
raising the polynomial degree to 2λ. Ordinary challenges exclude 1…λ; final
challenges also exclude 0. Thus the final mask's Lagrange coefficient is nonzero.
Batches of at most eight gates finalize in the first, 32-node round, with 65
coefficients; larger batches use 63 first-round coefficients, then 15 ordinary
or 17 final coefficients at λ=8.

## Witness agreement

Before proving, all parties agree queue count/layout, persistent counters and
parameters, including for empty queues. Replicated x/y/z/rho digests go only
to the existing duplicate holder. The records are then frozen for all repetitions.

## Fiat–Shamir DZKP_USS23

The implementation follows the reference's public *masked*
polynomial technique rather than publishing unmasked coefficients or witnesses.
Each bounded window contains at most four proof batches:

1. Consume pairwise randomness in a common order for every batch/prover/repeat.
   For each prover, its u verifier knows only mask U and its v verifier only
   mask V; the prover knows both. Distinct draws provide coefficient masks,
   final eta/tau, and three field elements of secret salt (about 183 bits).
2. Commit to both frozen witness-copy digests with their corresponding secret
   salts. Each verifier can validate its own commitment; the other commitment
   is hiding. The salts themselves are never broadcast. Commitments bind the
   exact frozen input statement without publishing a brute-forceable digest
   of a small witness.
3. Each party generates its own paired proof locally, so the three prover roles
   execute simultaneously. For each polynomial, broadcast only `C=G-U-V`.
   The u verifier reconstructs share `C+U`; the v verifier uses V.
4. A full BLAKE3 transcript starts from the session/execution/check/window/
   batch/prover/count context and all four salted commitments (two repetitions).
   Each round hashes **both repetitions' masked coefficient messages** and the
   previous transcript before deriving either challenge. Repeat and draw
   identifiers domain-separate challenges. Hash-to-field rejects p and the
   forbidden interpolation points; it does not reduce into an allowed range.
5. Exchange the complete proof messages once per window. Check exact lengths,
   canonical coefficients, salted witness commitments and all parties' views.
   Both verifiers independently reproduce the same challenge chains.
6. Each verifier accumulates every round's sum residual, target share and masked
   final evaluation. These private reports are sent only to the other verifier,
   aggregated across the window. Check every residual separately and each final
   product; no random aggregation can cancel residuals. Agree success before
   clearing records or allowing any dependent opening/output.

Proof messages contain no verifier-private final values. No party learns the
unmasked polynomial by reconstructing its two additive shares. Pairwise PRG
consumption and every protocol message retain a deterministic order.

### Security accounting

The backend assumes at most one static corrupt party, private authenticated
channels, secure PRGs, and hiding/binding commitments. AES-128 PRGs and full
BLAKE3 digests provide the computational components.

For **DZKP_USS23**, challenges are adversarially searchable hash outputs, not
fresh external randomness. Security is computational in the random-oracle
model and depends on adversarial hash-query/grinding bounds. Hashing the paired
repetition messages avoids independently choosing one completed transcript and
then splicing a separately ground second proof. Nevertheless, no formal
reduction establishing a whole-session 2^-40 bound for this concrete batched FS
variant has been completed. Interactive-protocol statistical bounds do not certify Fiat–Shamir.
Tests validate algebra, binding and rejection cases; they are not such a proof.

Counters persist across executions and reject overflow. Arithmetic MAC checks,
daBit generation and client IO retain their existing assumptions; none of the
Boolean bounds is a composed security proof for all SpdzWise PPML.

## Runtime integration and validation

Existing `checkBoolean`, `verify`, `finalize`, packed-word thresholds and output
commit semantics remain. A2B/comparison record ANDs through the selected backend;
B2A, Bit2A/MulA1B and exact truncation verify pending dependencies before masked
openings. Every window/batch must pass before clearing the queue. Any failure
poisons the enclosing session and forbids continuation, openings and exports.

Wire version `DZKP2` separates this implementation from the earlier λ=4
transcript. Expected lengths, domain-canonical values, metadata agreement,
replica consistency and context binding apply to this backend.

See [validation](DZKP_VALIDATION.md) and
[final microbenchmark measurements](benchmarks/dzkp-uss23-2026-11-02/RESULTS.md).

The paper's Table 2 uses 64 million AND gates across three machines; at depth
1 its LAN result is Semi 0.12 s versus Ours 1.15 s (about 9.6×). This is distinct
from the mixed PPML ratio in Table 4. Our small FactoryMem runs in one process
are not LAN/WAN measurements. We now use the paper's 32/8 compression and the
Fiat–Shamir path, but use different batch/security accounting, runtime and
scheduling. Reproduction of the paper's performance is not claimed.
