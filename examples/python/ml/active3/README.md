# ACTIVE3 vs ABY3 private inference

All model parameters, thresholds, tree selectors, graph weights and examples
are secret. Shapes and topology are public. Batch size is one, with one
sequence for RNN and one graph for GCN. The deterministic synthetic cases
measure execution and numerical agreement. They do not measure trained
accuracy. See [protocol and trust assumptions](../../../../src/libspu/mpc/active3/README.md).

## Build

Use the repository's Bazel version and Python 3.11, JAX 0.8.0, NumPy 2.1.3
and cachetools. From the repository root, build the SPU extension and run
the protocol tests. If using a full SPU wheel, use one built with this
branch. For inference only, this minimal staging tree avoids the unrelated
PSI extension.

```bash
bazel build -c opt //spu:libspu
(cd src && bazel test -c opt //libspu/mpc/active3:active3_test)
stage=$(mktemp -d)
mkdir -p "$stage/runtime/spu"
cp bazel-bin/spu/libspu.so spu/api.py "$stage/runtime/spu/"
touch "$stage/runtime/spu/__init__.py"
export PYTHONPATH="$stage/runtime"
export YACL_NUM_THREADS=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python spu/tests/active3_test.py -v
cd examples/python/ml/active3
python tls_test.py -v
python prepare.py "$stage/data"
primary=(secureml minionn lenet chameleon mlp tree forest rnn residual gcn)
bash local.sh "$stage/data" "$stage/local" "${primary[@]}" --warmups 1 --reps 5
```

The four Stax networks use the unmodified definitions in
[models.py](../stax_nn/models.py) on 28 by 28 grayscale images. The
tabular MLP uses the dense widths of the Flax MLP example. The tree and
forest evaluate all nodes of a depth-5 tree and eight depth-4 trees,
respectively. Other cases use a six-step ReLU RNN, a three-block residual
MLP, and two graph convolutions with global pooling. Optional cases
`lr svm kmeans` evaluate logistic regression, an SVM and centroid selection.
The included script compiles each function once into one PPHLO program
for both protocols. JAX builds references before sharing.

## Three independent hosts

Copy only runtime/, worker.py, common.py, tls_channel.py, identity.sh,
network.sh and the corresponding
data/RANK directory to each host in a new directory. Use the pinned TLS transport below for private,
authenticated links. Never send the client reference files or
another rank's input directory. Use the same extension checksum and environment
on all hosts. Start the three workers concurrently with different RANK values
(0, 1, 2). PEERS is a comma-separated list of three private host:port values
in rank order. SESSION must be a fresh common identifier. The example assumes
each command runs in its staging directory.

Run `bash identity.sh credentials "$RANK"` once on each host. Copy only
the public .crt files using authenticated transfer (for example SSH with
trusted host keys). Each credentials directory should contain all three
certificates and its single local private key. The test identities
expire after seven days. The two directed connections per pair use TLS 1.3
with mutual authentication, pin exact certificates to ranks and bind the
session ID. The transport expects a sequential graph and messages up to
64 MiB. The same transport is used by both protocols. The plain BRPC
alternative for trusted test environments needs `--plain-brpc` outside
loopback. It does not authenticate a malicious peer.

```bash
export PYTHONPATH="$PWD/runtime"
export YACL_NUM_THREADS=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
primary=(secureml minionn lenet chameleon mlp tree forest rnn residual gcn)
python -u worker.py "$RANK" "$PEERS" "$SESSION" "data/$RANK" "${primary[@]}" \
    --tls credentials --warmups 1 --reps 5 >"$RANK.log" 2>&1
```

Each log contains one party's output shares. Return the three logs securely
to the client in a fresh directory LOGS. On the client, with the same
model list and counts, run

```bash
python report.py "$LOGS" "$stage/data" "${primary[@]}" --warmups 1 --reps 5
```

For a WAN run on dedicated Linux hosts with the default mq/fq_codel setup,
run the following on each host before starting any worker. Use the other
two private IPs without ports as FIRST and SECOND. Use one common server
port on all three hosts. The script temporarily replaces the root qdisc.
It applies the chosen rate and delay to each peer's benchmark TCP flow.
Restore on every host on success or failure, then verify qdisc state.

```bash
bash network.sh start eth0 1gbit 10ms "$PORT" "$FIRST" "$SECOND"
# ... run the same paired protocol suite ...
tc -s qdisc show dev eth0
bash network.sh stop eth0
tc qdisc show dev eth0
```

## Timing and acceptance

Each iteration alternates protocol order. Each rank waits at a barrier and
measures Runtime.run with its monotonic clock. This includes PPHLO parsing,
the online graph, deferred proofs and consistency checks. It excludes the
compiler, connection and runtime setup, input sharing, set/get, transfer
of outputs to the client and reconstruction. The statistic is the median
of the per-iteration maximum across ranks, divided by the analogous ABY3
median per model. The report also includes the largest paired ratio and
individual timings. Link stats are YACL payload bytes sent/received and
actions sent/received, in that order. They exclude transport headers.

For a more inclusive timing window, append `--fresh-runtime` to all
worker commands. Each invocation then includes runtime construction,
PRSS setup, loading the prepared input shares and serializing the output
share. The client command remains the same.

The client checks program hashes, all rank/iteration combinations, finite
outputs, shapes, allclose to JAX with atol=rtol=0.02 and argmax for vector
outputs, including warmups. The summary contains plaintext references and
outputs for the synthetic test. Keep data and logs private for real inputs.
ABY3 uses its default probabilistic truncation. ACTIVE3 uses exact signed
floor. Both use FM64 with 18 fractional bits.

## Original examples

With the full package installed and the examples' Python dependencies,
use the following from the repository root. Start the first command in
a separate shell and stop the nodes when done. These unmodified examples
use SPU's trusted loopback Python scheduler for functional checks. The
scheduler accepts Python objects and must stay in a trusted environment.

```bash
python examples/python/utils/nodectl.py -c examples/python/conf/3pc_active3.json up
python examples/python/ml/jax_svm/jax_svm.py -c examples/python/conf/3pc_active3.json --n_epochs 1
python examples/python/ml/jax_kmeans/jax_kmeans.py -c examples/python/conf/3pc_active3.json
```
