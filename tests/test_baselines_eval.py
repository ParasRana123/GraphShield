"""Unit tests for XGBoost/LightGBM baselines, threshold tuning, and metrics."""

from __future__ import annotations

from graphshield.data import build_pyg_dataset, generate_transaction_network
from graphshield.evaluation import compute_classification_metrics, results_to_markdown_table
from graphshield.models import train_lightgbm_baseline, train_xgboost_baseline
from graphshield.training import find_cost_sensitive_threshold, find_optimal_threshold


def test_baselines_and_metrics_end_to_end():
    net = generate_transaction_network(
        n_accounts=220,
        n_devices=80,
        n_ips=70,
        n_merchants=15,
        n_legit_txs=900,
        n_smurfing_rings=3,
        n_cycle_rings=2,
        n_layering_chains=2,
        n_device_mule_clusters=2,
        time_steps=10,
        seed=23,
    )
    ds = build_pyg_dataset(net, seed=23)

    xgb_res = train_xgboost_baseline(
        ds.X_all_scaled, ds.y, ds.train_idx, ds.val_idx, ds.test_idx,
        feature_set="graph_enriched", params={"n_estimators": 40, "max_depth": 4}, seed=23,
    )
    lgb_res = train_lightgbm_baseline(
        ds.X_all_scaled, ds.y, ds.train_idx, ds.val_idx, ds.test_idx,
        feature_set="graph_enriched", params={"n_estimators": 40, "max_depth": 4}, seed=23,
    )

    rows = []
    for res in (xgb_res, lgb_res):
        t_opt, _ = find_optimal_threshold(ds.y[ds.val_idx], res.val_probs)
        t_cost, _ = find_cost_sensitive_threshold(ds.y[ds.val_idx], res.val_probs)
        assert 0.0 <= t_opt <= 1.0
        assert 0.05 <= t_cost <= 0.95
        m = compute_classification_metrics(ds.y[ds.test_idx], res.test_probs, threshold=t_opt)
        assert 0.0 <= m["pr_auc"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0
        rows.append({"model": res.name, "family": "GBDT", **m})

    table = results_to_markdown_table(rows)
    assert "XGBoost" in table and "LightGBM" in table
