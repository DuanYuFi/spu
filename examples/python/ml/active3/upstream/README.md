# Control build from main

This optional check detects changes to the baseline elsewhere in the
runtime. It runs ABY3 alone in a second build of the original main revision.
The reference run and control run use separate sessions. Compare medians
by model, without claiming paired samples. The main paired benchmark
remains the primary result.

Build the original `//spu:libspu` with the same flags and toolchain as
ACTIVE3. Set MAIN to that source tree and ORIGINAL to a fresh directory on
the compiler host. Use the same input stage and PPHLO as the standard run.
The stock runtime has no `link_stats` method. Both worker and client
reject a library exposing `ProtocolKind.ACTIVE3`. The client checks the
executable digests, repetition counts and transport against the existing
paired summary.

Run on the compiler host from the parent of this folder. Use the leaves of
`$STAGE/runs` for TLS_RUN and BRPC_RUN, identifying the 21-repeat TLS and
5-repeat BRPC paired sessions.

```bash
mkdir -p "$ORIGINAL/runtime/spu" "$ORIGINAL/scripts" "$ORIGINAL/data"
cp "$MAIN/bazel-bin/spu/libspu.so" "$MAIN/spu/api.py" "$ORIGINAL/runtime/spu/"
touch "$ORIGINAL/runtime/spu/__init__.py"
cp common.py tls_channel.py identity.sh network.sh upstream/{worker,report}.py "$ORIGINAL/scripts/"
models=(secureml minionn lenet chameleon mlp tree forest rnn residual gcn lr svm kmeans)
for i in 0 1 2; do
    mkdir "$ORIGINAL/data/$i"
    for m in "${models[@]}"; do
        cp "$STAGE/data/$i/$m".{json,pphlo,ABY3.json} "$ORIGINAL/data/$i/"
        cp "$STAGE/data/$m.npy" "$ORIGINAL/data/"
    done
done
cp "$STAGE/runs/$TLS_RUN/summary.json" "$ORIGINAL/tls13-reference.json"
cp "$STAGE/runs/$BRPC_RUN/summary.json" "$ORIGINAL/brpc-reference.json"
```

On the trusted workstation construct the SSH argument array from the
[parent guide](../README.md) with `--stage "$ORIGINAL"`, `--source "$ORIGINAL/scripts"`
and a new remote directory. Use the original Linux client Python environment
with the minimal stock runtime at the head of PYTHONPATH. The example
assumes a trusted test network for the optional unprotected BRPC control.

```bash
python3 cluster.py "${args[@]}" --deploy --logs original-tls --warmups 2 --reps 21 --cases "${models[@]}"
python3 cluster.py "${args[@]}" --plain-brpc --logs original-brpc --cases "${models[@]}"
python3 upstream/check_control.py original-tls results-repeat --export evidence/upstream/tls
python3 upstream/check_control.py original-brpc results-brpc --export evidence/upstream/brpc
```

The standard checker in the parent directory validates the paired series.
The control checker independently validates rank times, program hashes,
session IDs, reference outputs and both medians. Export only public test
cases. Keep the original share logs private.
