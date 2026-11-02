# DZKP_USS23 validation — 2026-11-02

Only ABFL and DZKP_USS23 remain selectable. The removed names `DZKP` and
`DZKP_FS` are not aliases; numeric value 1 is reserved and rejected.
DZKP_USS23 retains value 2. See [protocol and security model](DZKP.md).

The final implementation is tested with:

```sh
# From src/
libspu/mpc/spdzwise/benchmarks/tools/bin/bazel-7.7.1 --batch --output_user_root=/tmp/malicious-spu-bazel test -c opt //libspu/mpc/spdzwise:dzkp_test //libspu/mpc/spdzwise:config_test //libspu/mpc/spdzwise:ring_conversion_test --lockfile_mode=off --jobs=12 --test_env=YACL_NUM_THREADS=4 --test_timeout=120 --extra_toolchains=@rules_foreign_cc//toolchains:preinstalled_cmake_toolchain

# From repository root
python3 src/libspu/mpc/spdzwise/dzkp_reference_test.py

# With the freshly built C++ extension on PYTHONPATH
python3 -m unittest spu.tests.spdzwise_runtime_test.SpdzWiseDzkpUss23RuntimeTest -v
```

The native tests cover 32/8 algebra and weighted packing, all bit widths,
strided input views and immutable snapshots, empty queues, batch/window
boundaries, reuse, configuration agreement, counter overflow, corrupt witnesses,
malformed/equivocating/replayed proof messages, and refusal to open after failure.
Conversion tests run with both ABFL and DZKP_USS23. The scalar reference checks
the bit relation, weighted non-cancellation, recursive folding and final masks.
Python runtime tests cover configuration, execution reuse, output export,
small checkpoints, LR inference/update and Conv/BatchNorm/ReLU.

Only small functional tests and two AND workloads are rerun for this final
cleanup. Full SecureML training/inference and LAN/WAN performance are not part
of this acceptance run. Functional tests do not establish a formal whole-session
Fiat–Shamir security bound.

Actual logs and counts are archived with the
[final microbenchmark results](benchmarks/dzkp-uss23-2026-11-02/RESULTS.md).
