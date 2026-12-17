# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Fit the inference suite on public sklearn data at the trusted client.

The first five examples of each fixed, stratified holdout enter the
three-host study. Every model uses exactly the graph in suite.build.
The data transforms and fitting run in plaintext before any sharing.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.example_libraries import optimizers
from prepare import prepare
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from suite import EXTRA, PRIMARY, build

SEED = 20261217
SAMPLES = 5


def split(name):
    if name in ("tree", "forest"):
        dataset = "wine"
        x, y = load_wine(return_X_y=True)
    elif name in ("mlp", "lr", "svm"):
        dataset = "breast_cancer"
        x, y = load_breast_cancer(return_X_y=True)
    else:
        dataset = "digits"
        x, y = load_digits(return_X_y=True)
        k = {"rnn": 4, "residual": 5, "gcn": 3}.get(name, 10)
        x, y = x[y < k] / 16, y[y < k]
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
    if dataset != "digits":
        x = StandardScaler().fit(x[train]).transform(x)
    if dataset == "wine":
        # Integer feature lattice before fitting. A single float32 ULP
        # between a threshold and an input may disappear at 18 fractional
        # bits. This transform is independent of the private split points.
        x = np.pad(np.rint(x * 4096), ((0, 0), (0, 3)))
    return dataset, x.astype(np.float32), y.astype(np.int32), train, test


def images(name, x):
    a = x.reshape(-1, 8, 8)
    if name in PRIMARY[:4]:
        large = np.repeat(np.repeat(a, 3, axis=1), 3, axis=2)
        return np.pad(large, ((0, 0), (2, 2), (2, 2)))[..., None]
    if name == "rnn":
        return a[:, 1:7, None, :]
    if name == "residual":
        return a.reshape(-1, 4, 2, 8).mean(axis=2).reshape(-1, 1, 32)
    if name == "gcn":
        patches = a.reshape(-1, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 16, 4)
        u, v = np.indices((4, 4), dtype=np.float32).reshape(2, -1) / 3
        coords = np.column_stack((u, v, 1 - u, 1 - v))
        return np.concatenate(
            [patches, np.broadcast_to(coords, patches.shape)], axis=-1
        )
    raise ValueError(name)


def graph():
    pos = np.indices((4, 4)).reshape(2, -1).T
    a = (np.abs(pos[:, None] - pos[None, :]).sum(axis=-1) <= 1).astype(np.float32)
    d = 1 / np.sqrt(a.sum(axis=0))
    return d[:, None] * a * d[None, :]


def fit_neural(name, fn, initial, x, y, train, test):
    x = images(name, x)
    fixed = (graph(),) if name == "gcn" else ()
    params = initial[1 + len(fixed) :]

    def predict(p, xx):
        if name in PRIMARY[:4]:
            return fn(xx, *p)
        return jax.vmap(lambda row: fn(row, *fixed, *p).reshape(-1))(xx)

    def loss(p, xx, yy):
        logits = predict(p, xx)
        return -jnp.mean(jax.nn.log_softmax(logits)[jnp.arange(yy.shape[0]), yy])

    epochs, rate = {
        "rnn": (40, 0.008),
        "residual": (25, 0.003),
        "gcn": (100, 0.015),
    }.get(name, (8, 0.001))
    init, update, weights = optimizers.adam(rate)

    @jax.jit
    def step(i, state, xx, yy):
        return update(i, jax.grad(loss)(weights(state), xx, yy), state)

    state = init(params)
    rng = np.random.default_rng(SEED)
    step_id = 0
    for _ in range(epochs):
        order = rng.permutation(train)
        for idx in np.resize(order, ((len(order) + 63) // 64, 64)):
            state = step(step_id, state, x[idx], y[idx])
            step_id += 1
    params = weights(state)
    pred = np.asarray(jax.jit(predict)(params, x[test])).argmax(axis=1)
    if name in PRIMARY[:4]:
        x = x[:, None, ...]  # Preserve the batch axis for single-image inference.
    return x, (*fixed, *params), pred


def as_forest(est, depth):
    # Pad early leaves by duplicating their class distribution. The
    # selectors are secret one-hot columns even for unused internal nodes.
    trees = est.estimators_ if hasattr(est, "estimators_") else [est]
    leaves = 2**depth
    features = np.zeros((len(trees), leaves - 1), np.int32)
    thresholds = np.zeros(features.shape, np.float32)
    scores = np.zeros((len(trees), leaves, 3), np.float32)
    for j, tree in enumerate(trees):
        t = tree.tree_
        nodes = [0]
        for i in range(leaves - 1):
            u = nodes[i]
            if t.children_left[u] < 0:
                nodes.extend([u, u])
            else:
                nodes.extend([t.children_left[u], t.children_right[u]])
                features[j, i] = t.feature[u]
                # On all integer inputs, x <= b iff x < floor(b) + 1/2.
                # The margin is at least 1/2 for either truncation mode.
                thresholds[j, i] = np.floor(t.threshold[u]) + 0.5
        for k, u in enumerate(nodes[leaves - 1 :]):
            counts = t.value[u, 0]
            scores[j, k] = counts / counts.sum()
    selectors = np.eye(16, dtype=np.float32)[features.ravel()].T.copy()
    return selectors, thresholds, scores


def fit_classic(name, x, y, train, test):
    seed = {"random_state": SEED}
    if name == "kmeans":
        x = PCA(8, svd_solver="full").fit(x[train]).transform(x).astype(np.float32)
        est = KMeans(n_clusters=8, n_init=10, **seed)
    elif name == "tree":
        est = DecisionTreeClassifier(max_depth=5, **seed)
    elif name == "forest":
        est = RandomForestClassifier(n_estimators=8, max_depth=4, **seed)
    elif name == "mlp":
        est = MLPClassifier(
            hidden_layer_sizes=(30, 15, 8),
            activation="relu",
            solver="lbfgs",
            max_iter=1000,
            alpha=1.0,
            **seed,
        )
    elif name == "lr":
        est = LogisticRegression(C=0.03, **seed)
    else:
        est = LinearSVC(C=0.1, **seed)
    est.fit(x[train], y[train])
    if name == "kmeans":
        params = (est.cluster_centers_,)
    elif name in ("tree", "forest"):
        params = as_forest(est, 5 if name == "tree" else 4)
    elif name == "mlp":
        params = (list(zip(est.coefs_, est.intercepts_, strict=True)),)
    else:
        b = est.intercept_ if name == "lr" else -est.intercept_
        params = (est.coef_.T.copy(), b)
    return (
        x[:, None, :],
        jax.tree.map(lambda a: np.asarray(a, dtype=np.float32), params),
        est.predict(x[test]),
    )


def fit(root, name):
    dataset, x, y, train, test = split(name)
    fn, initial = build(name)
    if name in (*PRIMARY[:4], "rnn", "residual", "gcn"):
        x, params, pred = fit_neural(name, fn, initial, x, y, train, test)
    else:
        x, params, pred = fit_classic(name, x, y, train, test)
    record = {
        "model": name,
        "dataset": dataset,
        "train": len(train),
        "held_out": len(test),
    }
    if name == "kmeans":
        record["adjusted_rand"] = float(adjusted_rand_score(y[test], pred))
    else:
        record["accuracy"] = float(np.mean(pred == y[test]))
    cases = []
    for j, i in enumerate(test[:SAMPLES]):
        key = f"{name}_heldout_{j}"
        args = (x[i], *params)
        meta = prepare(root, key, example=(fn, args))
        if [a.shape for a in jax.tree.leaves(initial)] != meta["shapes"]:
            raise ValueError(f"signature changed for {name}")
        out = np.load(root / f"{key}.npy", allow_pickle=False).reshape(-1)
        if name == "kmeans":
            prediction = int(out.item())
        elif name in ("mlp", "svm", "lr"):
            prediction = int(out.item() > (0.5 if name == "lr" else 0))
        else:
            prediction = int(out.argmax())
        if prediction != pred[j]:
            raise ValueError(f"prediction mismatch for {key}")
        cases.append({"name": key, "prediction": prediction, "sha256": meta["sha256"]})
    record["cases"] = cases
    (root / f"{name}.fit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        "FIT",
        name,
        dataset,
        record.get("accuracy", record.get("adjusted_rand")),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cases", nargs="*", default=list(PRIMARY + EXTRA))
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        fit(args.root, name)
