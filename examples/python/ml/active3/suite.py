# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Single-example private inference. Shape and topology are public."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

PRIMARY = (
    "secureml",
    "minionn",
    "lenet",
    "chameleon",
    "mlp",
    "tree",
    "forest",
    "rnn",
    "residual",
    "gcn",
)
EXTRA = ("lr", "svm", "kmeans")


def build(name):
    rng = np.random.default_rng(20261217)

    def rand(*shape, scale=0.2):
        return rng.normal(0, scale, shape).astype(np.float32)

    if name in PRIMARY[:4]:
        path = Path(__file__).resolve().parents[1] / "stax_nn" / "models.py"
        spec = importlib.util.spec_from_file_location("stax_models", path)
        models = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(models)
        init, apply = getattr(models, name)()
        x = rng.random((1, 28, 28, 1), dtype=np.float32)
        _, params = init(jax.random.PRNGKey(17), x.shape)
        return lambda x, p: apply(p, x), (x, params)

    if name == "mlp":
        # examples/python/ml/flax_mlp, FEATURES = [30, 15, 8, 1]
        def forward(x, layers):
            for w, b in layers[:-1]:
                x = jax.nn.relu(x @ w + b)
            return x @ layers[-1][0] + layers[-1][1]

        layers = [
            (rand(a, b), rand(b)) for a, b in ((30, 30), (30, 15), (15, 8), (8, 1))
        ]
        return forward, (rand(1, 30), layers)

    if name in ("forest", "tree"):
        # Full binary trees, private one-hot selectors, thresholds, leaf scores.
        trees, depth, features = (8, 4, 16) if name == "forest" else (1, 5, 16)
        leaves = 2**depth
        indices = rng.integers(features, size=trees * (leaves - 1))
        selectors = np.eye(features, dtype=np.float32)[indices].T.copy()

        def predict(x, weights, thresholds, scores):
            decisions = (x @ weights).reshape(trees, leaves - 1) < thresholds
            for level in reversed(range(depth)):
                width = 2**level
                choice = decisions[:, width - 1 : 2 * width - 1, None]
                scores = jnp.where(choice, scores[:, 0::2, :], scores[:, 1::2, :])
            return jnp.mean(scores[:, 0, :], axis=0)

        return predict, (
            rand(1, features),
            selectors,
            rand(trees, leaves - 1),
            rand(trees, leaves, 3),
        )

    if name == "rnn":

        def predict(seq, state, wx, wh, b, wo):
            for t in range(6):
                state = jax.nn.relu(seq[t] @ wx + state @ wh + b)
            return state @ wo

        return predict, (
            rand(6, 1, 8),
            rand(1, 16),
            rand(8, 16),
            rand(16, 16, scale=0.12),
            rand(16),
            rand(16, 4),
        )

    if name == "residual":

        def predict(x, blocks, head):
            for w, b, v, c in blocks:
                x = jax.nn.relu(x + jax.nn.relu(x @ w + b) @ v + c)
            return x @ head

        blocks = [
            (rand(32, 32, scale=0.1), rand(32), rand(32, 32, scale=0.1), rand(32))
            for _ in range(3)
        ]
        return predict, (rand(1, 32), blocks, rand(32, 5))

    if name == "gcn":

        def predict(x, graph, w, v, head):
            x = jax.nn.relu((graph @ x) @ w)
            x = jax.nn.relu((graph @ x) @ v)
            return jnp.mean(x, axis=0) @ head

        a = np.triu((rng.random((16, 16)) < 0.2).astype(np.float32), 1)
        a = a + a.T + np.eye(16, dtype=np.float32)
        d = 1 / np.sqrt(a.sum(axis=0))
        return predict, (
            rand(16, 8),
            d[:, None] * a * d[None, :],
            rand(8, 16),
            rand(16, 8),
            rand(8, 3),
        )

    if name == "lr":
        return lambda x, w, b: 1 / (1 + jnp.exp(-(x @ w + b))), (
            rand(1, 30),
            rand(30, 1),
            rand(1),
        )
    if name == "svm":
        return lambda x, w, b: jnp.sign(x @ w - b), (rand(1, 30), rand(30, 1), rand(1))
    if name == "kmeans":
        return lambda x, centers: jnp.argmin(jnp.sum((x - centers) ** 2, axis=1)), (
            rand(1, 8),
            rand(8, 8),
        )
    if name == "train_svm":
        # One full epoch of the repository example on its original split.
        from examples.python.ml.jax_svm.jax_svm import LinearSVM, predict
        from examples.python.utils.dataset_utils import breast_cancer

        x, y = breast_cancer(train=True)
        test_x, _ = breast_cancer(train=False)

        def train(x, y, test_x):
            w, b = LinearSVM(n_epochs=1).fit(x, jnp.where(y <= 0, -1, 1))
            return predict(test_x, w, b)

        return train, (
            x.astype(np.float32),
            y.astype(np.int32),
            test_x.astype(np.float32),
        )
    if name == "train_kmeans":
        # Same points, public initial indices and iteration count as jax_kmeans.
        from examples.python.ml.jax_kmeans.jax_kmeans import kmeans

        def points(seed):
            return (np.random.RandomState(seed).normal(size=(30, 2)) * 5).astype(
                np.float32
            )

        initial = (
            np.random.RandomState(0xCAFEBABE).randint(60, size=(2,)).astype(np.int32)
        )

        def cluster(x, y):
            centers, labels = kmeans(x, y, 2, jnp.asarray(initial), 10)
            return jnp.concatenate([centers.reshape(-1), labels])

        return cluster, (points(0xDEADBEEF), points(0xC0FFEE))
    raise ValueError(name)
