"""Unit tests for synthetic data generator, feature engineering, and PyG graph builder."""

from __future__ import annotations

import numpy as np

from graphshield.data import build_pyg_dataset, generate_transaction_network


def _small_network():
    return generate_transaction_network(
        n_accounts=220,
        n_devices=90,
        n_ips=80,
        n_merchants=20,
        n_legit_txs=900,
        n_smurfing_rings=3,
        n_cycle_rings=2,
        n_layering_chains=2,
        n_device_mule_clusters=2,
        time_steps=12,
        seed=7,
    )


def test_generator_imbalance_and_patterns():
    net = _small_network()
    assert len(net.accounts) == 220
    fraud_rate = net.accounts["is_fraud"].mean()
    assert 0.05 < fraud_rate < 0.45
    patterns = set(net.accounts["fraud_pattern"].unique())
    assert {"NONE", "SMURFING", "CYCLE", "LAYERING", "MULE_CLUSTER"}.issubset(patterns)


def test_pyg_dataset_no_nans_and_disjoint_splits():
    net = _small_network()
    ds = build_pyg_dataset(net, train_ratio=0.60, val_ratio=0.20, seed=7)
    assert ds.data.x.shape[0] == 220
    assert ds.data.edge_index.shape[0] == 2
    assert not np.isnan(ds.X_tabular_scaled).any()
    assert not np.isnan(ds.X_all_scaled).any()

    tr, va, te = set(ds.train_idx.tolist()), set(ds.val_idx.tolist()), set(ds.test_idx.tolist())
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert len(tr | va | te) == 220
    # Verify both classes exist in every stratified split
    assert ds.y[ds.train_idx].sum() > 0
    assert ds.y[ds.val_idx].sum() > 0
    assert ds.y[ds.test_idx].sum() > 0
