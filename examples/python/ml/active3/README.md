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

### Build environment used for the experiments

The test hosts use Linux x86-64. We built with Bazel 7.7.1, GCC 13.3,
an installed CMake, and Python 3.11. The full package also builds
`//spu:libpsi`. For a checkout affected by registry drift, the optional
helper downloads the locked ippcp 2021.8.bcr.2 metadata and patches
from a pinned upstream registry revision. It verifies the lockfile and
patch digests before populating a user-specified Bazel repository cache.
The per-file flag below allows a GCC warning in the upstream MLIR code.

```bash
cache=$(mktemp -d)
python3 examples/python/ml/active3/registry_cache.py "$cache"
opts=(-c opt --lockfile_mode=off --repository_cache="$cache"
      --extra_toolchains=@@rules_foreign_cc~//toolchains:preinstalled_cmake_toolchain
      --per_file_copt=libspu/dialect/pphlo/IR/type_inference.cc@-Wno-error=maybe-uninitialized)
bazel build "${opts[@]}" //spu:libspu //spu:libpsi
(cd src && bazel test "${opts[@]}" //libspu/mpc/active3:active3_test)
```

## Three independent hosts

Copy only runtime/, worker.py, common.py, tls_channel.py, identity.sh,
network.sh and the corresponding data/RANK directory to each host in a
new directory. Use the pinned TLS transport below for private,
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

## SSH runner

Run [cluster.py](cluster.py) on a trusted workstation with SSH access to
the three workers. It uses Python's standard library. Verify SSH host keys
before running. The compiler and reconstruction client can be a separate
Linux machine selected by `--client` or the local Linux host. The workers
need Bash, GNU tar, GNU coreutils, OpenSSL, Python 3.11, NumPy and cachetools.
Only the trusted client needs JAX. The source directory and stage are
absolute paths on that client. Both extensions and Python files must
come from the same revision.

```bash
args=(--client "$CLIENT" --stage "$STAGE" --source "$SOURCE"
      --client-python "$CLIENT_PYTHON" --hosts "$H0" "$H1" "$H2"
      --key "$SSH_KEY" --addresses "$IP0" "$IP1" "$IP2"
      --remote-dir "$NEW_DIR" --python "$WORKER_PYTHON" --port 32517)
models=(secureml minionn lenet chameleon mlp tree forest rnn residual gcn lr svm kmeans)
python3 cluster.py "${args[@]}" --deploy --logs results-lan --cases "${models[@]}"
python3 cluster.py "${args[@]}" --fresh-runtime --logs results-fresh --cases "${models[@]}"
# Only on dedicated machines with traffic control permission.
python3 cluster.py "${args[@]}" --delay-ms 10 --rate 1gbit --logs results-wan --cases "${models[@]}"
```

Use `--deploy` exactly once for a fresh leaf directory whose parent exists
on all three hosts. Each rank receives its own subdirectory of secret
shares. The runner exchanges public certificates through SSH. Reuse the
same staging directory for the other profiles with new log directories.
With no delay the runner leaves the network configuration alone. With
delay enabled it runs the traffic control script and attempts restoration
in a finally block. After an interrupted SSH connection, verify each
worker's qdisc manually. A successful invocation checks the trusted
runtime and script manifest on each worker, tests the results against
JAX and returns a nonzero status if any median ratio exceeds five.
The trusted workstation and client store private logs. Remove the test
directories, temporary keys and logs after the experiment.

### Additional training cases

The optional `train_svm` and `train_kmeans` cases import the example
functions directly. Generate their inputs with the full SPU package and
the repository on PYTHONPATH. These are separate from the 13 inference
models and are excluded from the default list in prepare.py.

```bash
python prepare.py "$STAGE/data" train_svm train_kmeans
python3 cluster.py "${args[@]}" --deploy --logs results-train --cases train_svm train_kmeans
```

Use a fresh remote directory for a changed dataset. SVM processes one epoch
over 455 training rows and predicts all 114 held-out labels. The K-means
example uses 60 points, two public initial indices and ten iterations.
The output concatenates four center coordinates and the 60 labels.

### Check an experiment independently

`recheck.py` needs only Python 3.11. It matches every observation in
the rank logs to the summary and recomputes the slowest rank, median,
paired ratios, traffic balance, numerical errors and output decisions.
It returns a nonzero status on a failed median threshold. It can also
export timing records without shares. Plaintext references and outputs
are retained, so use the export only with releasable benchmark cases.

```bash
python3 recheck.py results-lan results-fresh --export evidence --csv results.csv
python3 recheck.py evidence/results-lan evidence/results-fresh
```

### Test aborts on three hosts

Run the following against a deployment containing the synthetic MLP.
The runner supplies a separate test program over SSH. No fault code is
loaded by the timing worker. Each attempt opens a new authenticated link
and runtime, completes a clean inference, and repeats with just one
sender flipping one bit before TLS framing. The test rotates that sender
across all ranks and targets a matrix wire, an AND wire, and off-diagonal
entries in both proof types. An off-diagonal error preserves the trace
and tests the random projections. A successful case must report a product
failure and block the old result on all ranks. A disconnect or timeout
fails the test. The frame indices deliberately bind this test to the
current compiled MLP and proof schedule.

```bash
python3 cluster.py "${args[@]}" --abort-test --logs results-abort
python3 recheck.py results-lan --aborts results-abort
```
