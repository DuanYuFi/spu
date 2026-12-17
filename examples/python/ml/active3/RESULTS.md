# ACTIVE3 three-host measurements after deferred lifting

All 13 inference graphs passed the 5× ceiling on three separate Alibaba
Cloud hosts over their native private network. In the paired 21-run
series the largest ratio of medians was **3.337×** for GCN. On fitted
models it was **3.421×**. The largest individual paired observation across
the five profiles below was 3.689×. These numbers include the deferred
correction and both arithmetic proof paths.

[Run the suite](README.md) · [Protocol, limits and soundness](../../../../src/libspu/mpc/active3/README.md)
· [Earlier 256-bit implementation and results](https://github.com/DuanYuFi/spu/blob/c010bfb458981c1db94b540ca5039d6746dcffaa/examples/python/ml/active3/RESULTS.md)

## Measurement method

- The extension was built from `3d7fc04f86ada3427fbc5f816bc302e660426e06`.
  Its SHA-256 was `7810a6dd8ca8e05607c52e667ae1e1f165518937092df9d010422f053cec3ebf`
  on all hosts and in the installed wheel. The original main revision was
  `826537d90d60c1a94286852c5ba13c8eb470a785`. The ABY3 source tree is unchanged.
- One rank per machine. Each machine had 16 vCPUs, approximately 62 GiB
  of memory, Python 3.11.14 and NumPy 2.1.3. Processors were Intel Xeon
  Platinum 8575C, 8475B and 8575C. JAX 0.8.0 compiled the programs.
  Both protocols used YACL_NUM_THREADS=16, OPENBLAS_NUM_THREADS=1 and
  OMP_NUM_THREADS=1. The settings specify pool budgets. Worker counts
  fluctuate during execution. Both protocols use the original ABY3
  arithmetic product kernels. Recording, checking, conversions and
  truncation have separate costs in ACTIVE3.
- Mutual TLS 1.3 with pinned identities. All measurements here use the
  unshaped private network. No traffic control was applied.
- FM64 and 18 fractional bits. Secret inputs and model parameters.
  Each pair used identical PPHLO. ABY3 kept its default truncation,
  while ACTIVE3 uses the signed floor of the wrapped FM64 value.
- Synchronize before each execution, alternate protocol order, take
  the maximum rank time for each execution and divide the two protocol
  medians. The timer spans Runtime.run including agreement, online
  execution, correction, proof creation and all checks. Compilation,
  runtime setup, sharing, loading, serialization and reconstruction are
  outside the primary timer. The fresh-runtime control adds setup,
  loading and serialization. Numerical outputs also passed on warmups.

## Synthetic and fitted inference

Times are milliseconds. The first pair uses one fixed synthetic input,
two warmups and 21 measurements. The fitted pair pools five separate
held-out inputs per model with five measurements each, after one warmup
per input. The last column is the maximum ratio of medians for any one
of those five inputs. One input is one example, sequence or graph.

| Model | ABY3 | ACTIVE3 | Ratio | Fitted ABY3 | Fitted ACTIVE3 | Fitted ratio | Worst input |
|---|---:|---:|---:|---:|---:|---:|---:|
| SecureML | 6.840 | 19.597 | 2.865× | 6.500 | 18.691 | 2.875× | 3.049× |
| MiniONN | 44.694 | 129.565 | 2.899× | 43.713 | 125.854 | 2.879× | 2.921× |
| LeNet | 57.927 | 181.727 | 3.137× | 58.401 | 175.257 | 3.001× | 3.142× |
| Chameleon | 7.073 | 22.374 | 3.163× | 7.172 | 22.634 | 3.156× | 3.196× |
| MLP | 5.528 | 13.181 | 2.384× | 5.705 | 13.703 | 2.402× | 2.430× |
| Decision tree | 3.818 | 8.353 | 2.188× | 3.858 | 8.654 | 2.243× | 2.279× |
| Random forest | 4.397 | 10.959 | 2.492× | 4.634 | 11.217 | 2.421× | 2.581× |
| ReLU RNN | 12.512 | 28.410 | 2.271× | 12.953 | 29.577 | 2.283× | 2.363× |
| Residual MLP | 10.346 | 21.569 | 2.085× | 10.727 | 22.499 | 2.097× | 2.129× |
| GCN | 5.940 | 19.825 | 3.337× | 5.943 | 20.330 | 3.421× | 3.445× |
| Logistic regression | 8.726 | 24.420 | 2.799× | 8.932 | 25.671 | 2.874× | 2.910× |
| Linear SVM | 2.904 | 7.029 | 2.420× | 3.051 | 7.404 | 2.426× | 2.569× |
| K-means | 17.895 | 29.753 | 1.663× | 18.709 | 30.760 | 1.644× | 1.679× |

All 65 fitted cases used the same program digest as the corresponding
synthetic graph. All 780 decisions, including both protocols and warmups,
matched the clear reference. The largest ACTIVE3 absolute deviation was
0.002310. Training the fitted classifiers and clustering model was
outside the inference timer. The [workload descriptions](README.md)
cover input sizes and fitting methods. The original K-means and SVM
training programs were also measured separately.

## Traffic and the previous build

Each arithmetic output sends 8 bytes online and 8 in the correction batch
per rank. The previous implementation sent 32 bytes online. The shared
first core and the two continuations also change proof size. Total bytes
below include all SPU messages in Runtime.run, excluding TLS and network
headers. Columns show arithmetic outputs, arithmetic reduction levels,
bytes sent per participant, and 21-run medians in milliseconds. Separate
local traces captured frame lengths with the two measured libraries.
Their totals match all per-rank traffic counters for these graphs.

| Model | Outputs | Levels | Previous bytes | Current bytes | Saved | Previous ms | Current ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| SecureML | 3,694 | 3 | 163,336 | 108,808 | 33.38% | 20.681 | 19.597 |
| MiniONN | 144,870 | 5 | 5,522,324 | 3,215,284 | 41.78% | 134.275 | 129.565 |
| LeNet | 213,190 | 5 | 8,113,284 | 4,712,612 | 41.91% | 193.045 | 181.727 |
| Chameleon | 15,230 | 3 | 602,064 | 367,792 | 38.91% | 24.709 | 22.374 |
| MLP | 753 | 2 | 48,565 | 40,101 | 17.43% | 12.767 | 13.181 |
| Decision tree | 620 | 2 | 42,433 | 36,097 | 14.93% | 8.326 | 8.353 |
| Random forest | 2,430 | 3 | 109,650 | 76,370 | 30.35% | 11.448 | 10.959 |
| ReLU RNN | 2,444 | 3 | 113,596 | 80,092 | 29.49% | 28.832 | 28.410 |
| Residual MLP | 2,743 | 3 | 127,534 | 88,990 | 30.22% | 22.326 | 21.569 |
| GCN | 9,713 | 3 | 386,554 | 239,018 | 38.17% | 21.488 | 19.825 |
| Logistic regression | 251 | 2 | 23,424 | 20,848 | 11.00% | 24.994 | 24.420 |
| Linear SVM | 16 | 1 | 10,314 | 10,250 | 0.62% | 7.007 | 7.029 |
| K-means | 752 | 2 | 48,844 | 40,396 | 17.30% | 30.124 | 29.753 |

For one execution of each graph the sum per rank fell from 15,311,922
to 9,036,658 bytes (40.98%). All models sent less data. Ten had
lower ACTIVE3 medians in the new session. MLP, decision tree and linear
SVM had slightly higher medians. The previous build was measured in
a separate session, so these differences cannot identify the impact
of any single optimization. The 128-bit ring has a smaller statistical
margin than the original 256-bit design. See the protocol document for
the shared-projection bound and computational assumptions.

## Additional controls and training

| Profile | Cases | Repetitions per case | Highest median ratio | Highest paired ratio |
|---|---:|---:|---:|---:|
| Native TLS | 13 | 5 | 3.349× | 3.685× |
| Native TLS repeat | 13 | 21 | 3.337× | 3.642× |
| Fitted, per held-out input | 65 | 5 | 3.445× | 3.689× |
| Fresh runtime | 13 | 5 | 2.999× | 3.109× |
| SVM and K-means training | 2 | 3 | 2.766× | 2.769× |

A separate run used the unmodified main build without ACTIVE3, SHA-256
`fb0b1ad6db82c39d31993115b35e1a09f192e35f9cb92ae78a6c1e2c57e1e4c3`.
It used the same 13 programs, ABY3 input shares, TLS, two warmups and
21 measured repetitions. Its highest cross-session ratio to the new
ACTIVE3 medians was 3.151× for LeNet. Session load and network drift
can affect this comparison. The paired series above is primary.

| Example | ABY3 ms | ACTIVE3 ms | Ratio | Output check |
|---|---:|---:|---:|---|
| SVM, one epoch on 455 rows | 1251.62 | 3462.36 | 2.766× | All 114 predictions matched |
| K-means, 60 points, ten iterations | 10162.02 | 20528.97 | 2.020× | All labels matched, max center error 0.000023 |

A separate trace of each program showed one batch per inference graph
and K-means training invocation, and two for SVM training. The original
JAX SVM and K-means example entry points also completed on a trusted
loopback deployment using the installed wheel.

## Fault checks

All 21 three-host MLP faults were rejected on all ranks. Each sender in
turn changed one arithmetic wire, an AND wire, an overflow correction,
an off-diagonal entry of the common core, an off-diagonal entry of
either path or an off-diagonal binary proof entry. Each attempt began
with a successful control run. Every runtime blocked reads of the old
output after failure. The small single-round TLS test separately changed
the first and second mask borders and challenge contributions. C++ tests
include all signed shifts, top-bit changes, an independent carry oracle,
a split Hadamard gate and a split matrix inner dimension of 2^20+1.
These tests are regression evidence. Independent security review is
still required before deployment with adversarial parties.
