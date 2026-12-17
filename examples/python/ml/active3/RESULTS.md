# ACTIVE3 three-host results

All 13 inference models satisfied the 5× time ceiling relative to ABY3 on
the private network with mutual TLS and **no traffic shaping**. The highest
ratio of medians was 3.612× on the synthetic inputs and 3.637× on the fitted
models. The highest paired observation across all the reported profiles was
4.057×. These are measurements for the workloads and hosts below. See the
[runner](README.md) and [protocol assumptions](../../../../src/libspu/mpc/active3/README.md).

## Method

- Base revision `826537d90d60c1a94286852c5ba13c8eb470a785`. Measured
  extension built at `2fedfb9f3bcc4becf4f29d46d2eac0ea067cb977`.
  The extension SHA-256 was
  `a7a821a5acb957f9c3e73a1463272c00d16fd941dbd2bf6edf9ad4282160901f`
  on all three hosts. Later changes add checks, model preparation and
  documentation. The original ABY3 implementation is unchanged.
- One rank per independent Alibaba Cloud instance, 16 vCPUs per rank,
  Xeon Platinum 8575C / 8475B / 8575C, about 62 GiB each, Ubuntu 24.04,
  Python 3.11.14 and NumPy 2.1.3. JAX 0.8.0 on the compiler host.
  YACL uses 16 threads. OpenBLAS and OpenMP each use one thread.
- FM64, 18 fractional bits, secret inputs and parameters, shared PPHLO
  digest for both protocols. ABY3 keeps its default truncation. ACTIVE3
  applies deterministic signed floor to the wrapped ring value.
- Synchronize before each execution. Alternate protocol order by repetition.
  Time the entire local `Runtime.run`, including consistency checks, proof
  generation and verification. Take the maximum across ranks each time.
  Divide the ACTIVE3 median by the ABY3 median. Exclude compilation, runtime
  setup, share generation, input loading, output serialization and
  reconstruction. The fresh-runtime control also counts PRSS setup,
  share loading and output serialization.
- Verify every result including warmups. Compare shape, finite values,
  allclose with absolute and relative tolerance 0.02, and argmax for
  vectors. Also compare scalar decisions on all fitted cases. One example,
  sequence or graph per execution.

## Inference times

Times are milliseconds. The first pair uses one deterministic synthetic
input per model with one warmup and five measurements. The second pair
uses five fixed held-out inputs, each with one warmup and five measurements.
The fitted ratio uses all 25 observations per protocol. The last column
gives the largest **single-input** ratio of medians among those five.

| Model | ABY3 | ACTIVE3 | Ratio | Fitted ABY3 | Fitted ACTIVE3 | Fitted ratio | Worst input |
|---|---:|---:|---:|---:|---:|---:|---:|
| SecureML | 6.380 | 19.511 | 3.058× | 6.451 | 20.142 | 3.122× | 3.166× |
| MiniONN | 44.823 | 138.674 | 3.094× | 44.186 | 134.348 | 3.041× | 3.088× |
| LeNet | 55.714 | 191.732 | 3.441× | 56.899 | 192.426 | 3.382× | 3.507× |
| Chameleon | 7.051 | 23.965 | 3.399× | 7.166 | 24.955 | 3.483× | 3.542× |
| MLP | 5.360 | 12.470 | 2.327× | 5.451 | 12.746 | 2.338× | 2.371× |
| Decision tree | 3.733 | 8.183 | 2.192× | 3.773 | 8.545 | 2.264× | 2.328× |
| Random forest | 4.293 | 11.587 | 2.699× | 4.525 | 11.785 | 2.604× | 2.712× |
| ReLU RNN | 12.141 | 28.287 | 2.330× | 12.470 | 28.155 | 2.258× | 2.281× |
| Residual MLP | 10.050 | 21.872 | 2.176× | 10.277 | 22.375 | 2.177× | 2.217× |
| GCN | 5.944 | 21.469 | 3.612× | 5.949 | 21.636 | 3.637× | 3.739× |
| Logistic regression | 8.335 | 24.231 | 2.907× | 8.496 | 24.617 | 2.897× | 2.919× |
| Linear SVM | 2.889 | 6.801 | 2.354× | 2.941 | 6.952 | 2.364× | 2.393× |
| K-means | 17.449 | 29.579 | 1.695× | 17.976 | 29.986 | 1.668× | 1.688× |

Every fitted case used the byte-identical PPHLO of its synthetic counterpart.
All 780 fitted decisions across the two protocols, including warmups, matched
the clear predictions. The largest ACTIVE3 absolute deviation was 0.002310.
The four image models use the original Stax definitions. The remaining
graphs, datasets and training settings are described in the [guide](README.md).
Training these inference models was local and outside the benchmark.

A preliminary export using the next float32 above a tree threshold lost
a comparison boundary at fixed-point precision. Both protocols differed
from the clear forest by 0.125 on one sample. We changed the common feature
and threshold encoding for trees to integer inputs and half-integer splits.
We reran all 65 cases with the same holdout order, PPHLO, clear reference
outputs and error tolerance. Only this corrected export is in the table.

## Other paired measurements

| Profile | Inputs per model | Repetitions per input | Highest model ratio | Highest paired ratio |
|---|---:|---:|---:|---:|
| Native TLS | 1 | 5 | 3.612× | 3.684× |
| Repeat with two warmups | 1 | 21 | 3.592× | 4.055× |
| Fitted models, TLS | 5 | 5 | 3.637× | 4.057× |
| Fresh runtime, TLS | 1 | 5 | 3.572× | 3.725× |
| Native BRPC | 1 | 5 | 3.532× | 3.751× |
| TLS with 10 ms extra one-way delay, 1 Gbit/s per peer | 1 | 5 | 3.362× | 3.374× |

The shaped profile used HTB and netem for benchmark TCP traffic only.
The three qdisc counters recorded zero drops. All hosts returned to mq
with 16 fq_codel queues. BRPC is a trusted-network performance control
only. Use private authenticated channels for the active threat model.

The [separate control](upstream/README.md) used a clean original-main
ABY3 library, SHA-256
`fb0b1ad6db82c39d31993115b35e1a09f192e35f9cb92ae78a6c1e2c57e1e4c3`.
Comparing the corresponding earlier ACTIVE3 medians against this original
library gave maxima of 3.382× over TLS and 3.827× over BRPC. These sessions
were separate, so they do not supply paired ratios.

Communication is higher. On synthetic LeNet, each rank sent 1,110 KiB
on average with ABY3 and 7,923 KiB with ACTIVE3, counting YACL payloads.
The 5× goal concerns elapsed time. Different bandwidth, tensor sizes or
hardware may change the conclusion.

## Repository training examples and integrity tests

The original `jax_svm` and `jax_kmeans` drivers ran with the ACTIVE3
configuration on the trusted loopback scheduler. We also compiled their
training functions into PPHLO and ran them on the three independent
hosts using TLS, one warmup and three measurements each.

| Training computation | ABY3 ms | ACTIVE3 ms | Ratio | Output check |
|---|---:|---:|---:|---|
| Linear SVM, one epoch, 455 rows | 1256.360 | 3536.627 | 2.815× | 114 predictions agree |
| K-means, 10 iterations, 60 points | 10115.482 | 20762.431 | 2.053× | 60 labels agree, center error ≤ 0.00002242 |

The separate three-host MLP fault test rejected all 12 injected errors.
Each of three senders in turn altered a matrix product, an AND, or one
off-diagonal entry of an arithmetic or binary proof. All three runtimes
rejected the product check and blocked reads of the old result. Additional
local TLS tests cover inconsistent challenges and duplicate certificates.
The six C++ test targets ran 376 passing tests with result caching disabled.
These tests cover specific behaviors. Independent review of the protocol
and its implementation is still needed for deployment.
