"""Unit tests for Elliptic graph feature engineering, LogReg/RF baselines, and splits."""

from __future__ import annotations

import numpy as np

from graphshield.data.elliptic import (
    ENGINEERED_GRAPH_FEATURE_NAMES,
    compute_elliptic_graph_features,
    make_random_stratified_split,
)
from graphshield.models import (
    train_logistic_regression_baseline,
    train_random_forest_baseline,
)


def test_compute_elliptic_graph_features_shapes_and_finite():
    rng = np.random.default_rng(42)
    n_nodes = 120
    X_local = rng.normal(size=(n_nodes, 93)).astype(np.float32)
    src = rng.integers(0, n_nodes, size=260)
    dst = rng.integers(0, n_nodes, size=260)
    steps = rng.integers(1, 10, size=n_nodes)

    eng = compute_elliptic_graph_features(X_local, src, dst, steps)
    assert eng.shape == (n_nodes, len(ENGINEERED_GRAPH_FEATURE_NAMES))
    assert np.isfinite(eng).all()
    # In-degree sum equals number of edges
    assert np.isclose(eng[:, 0].sum(), len(src))
    # Out-degree sum equals number of edges
    assert np.isclose(eng[:, 1].sum(), len(src))


def test_logreg_and_random_forest_baselines_and_split():
    rng = np.random.default_rng(9)
    n = 300
    X = rng.normal(size=(n, 25)).astype(np.float32)
    y = np.full(n, -1, dtype=np.int64)
    y[:240] = (X[:240, 0] + 0.5 * X[:240, 1] > 1.2).astype(np.int64)

    tr, va, te = make_random_stratified_split(y, train_ratio=0.6, val_ratio=0.2, seed=9)
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    assert len(tr) + len(va) + len(te) == 240
    assert (y[tr] >= 0).all() and (y[va] >= 0).all() and (y[te] >= 0).all()

    y_bin = np.where(y >= 0, y, 0)
    lr = train_logistic_regression_baseline(X, y_bin, tr, va, te, feature_set="graph_enriched", seed=9)
    rf = train_random_forest_baseline(X, y_bin, tr, va, te, feature_set="graph_enriched", params={"n_estimators": 40, "max_depth": 8}, seed=9)

    assert lr.val_probs.shape == (len(va),) and lr.test_probs.shape == (len(te),)
    assert rf.val_probs.shape == (len(va),) and rf.test_probs.shape == (len(te),)
    assert np.all((lr.test_probs >= 0.0) & (lr.test_probs <= 1.0))
    assert np.all((rf.test_probs >= 0.0) & (rf.test_probs <= 1.0))
