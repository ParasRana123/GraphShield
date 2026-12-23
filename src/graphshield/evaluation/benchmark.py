"""End-to-end unified benchmark comparing GCN, GAT, GraphSAGE, XGBoost, and LightGBM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from graphshield.data import build_pyg_dataset, generate_transaction_network, save_network_csv
from graphshield.models import build_gnn_model, train_lightgbm_baseline, train_xgboost_baseline
from graphshield.training import find_optimal_threshold, train_gnn
from graphshield.utils import ensure_dir, get_device, save_json, set_seed

from .metrics import compute_classification_metrics, results_to_markdown_table
from .plots import (
    plot_confusion_matrix_grid,
    plot_model_comparison,
    plot_pr_curves,
    plot_training_curves,
)


def run_full_benchmark(
    cfg: dict[str, Any],
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Generate/load the network, train all GNN and GBDT models, evaluate, and save plots."""
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_seed(seed)
    device = get_device()

    artifacts_dir = Path(cfg.get("project", {}).get("artifacts_dir", "artifacts"))
    ckpt_dir = ensure_dir(artifacts_dir / "checkpoints")
    plots_dir = ensure_dir(artifacts_dir / "plots")
    results_dir = ensure_dir(artifacts_dir / "results")
    data_dir = ensure_dir("data/processed")

    dcfg = cfg.get("data", {})
    net = generate_transaction_network(
        n_accounts=int(dcfg.get("n_accounts", 3000)),
        n_devices=int(dcfg.get("n_devices", 1200)),
        n_ips=int(dcfg.get("n_ips", 1000)),
        n_merchants=int(dcfg.get("n_merchants", 180)),
        n_legit_txs=int(dcfg.get("n_legit_txs", 16000)),
        n_smurfing_rings=int(dcfg.get("n_smurfing_rings", 12)),
        n_cycle_rings=int(dcfg.get("n_cycle_rings", 10)),
        n_layering_chains=int(dcfg.get("n_layering_chains", 10)),
        n_device_mule_clusters=int(dcfg.get("n_device_mule_clusters", 10)),
        time_steps=int(dcfg.get("time_steps", 24)),
        seed=seed,
    )
    if save_artifacts:
        save_network_csv(net, data_dir)

    ds = build_pyg_dataset(
        net,
        train_ratio=float(dcfg.get("train_ratio", 0.60)),
        val_ratio=float(dcfg.get("val_ratio", 0.20)),
        seed=seed,
    )

    y = ds.y
    y_val = y[ds.val_idx]
    y_test = y[ds.test_idx]
    n_fraud_acc = int(np.sum(y == 1))
    n_fraud_tx = int(net.transactions["is_fraud"].sum())

    dataset_summary = {
        "n_accounts": len(net.accounts),
        "n_fraud_accounts": n_fraud_acc,
        "account_fraud_rate": round(n_fraud_acc / len(net.accounts), 4),
        "n_transactions": len(net.transactions),
        "n_fraud_transactions": n_fraud_tx,
        "tx_fraud_rate": round(n_fraud_tx / len(net.transactions), 4),
        "n_graph_edges": int(ds.data.edge_index.shape[1]),
        "n_tabular_features": len(ds.tabular_cols),
        "n_total_features": len(ds.all_cols),
        "train_nodes": int(len(ds.train_idx)),
        "val_nodes": int(len(ds.val_idx)),
        "test_nodes": int(len(ds.test_idx)),
        "device": device,
    }

    rows: list[dict[str, Any]] = []
    test_probs_map: dict[str, np.ndarray] = {}
    all_probs_map: dict[str, np.ndarray] = {}
    gnn_histories: dict[str, dict[str, list[float]]] = {}

    mcfg = cfg.get("model", {})
    bcfg = cfg.get("baselines", {})

    # --- 1. Gradient-boosted baselines (tabular-only vs. graph-enriched) ---
    for fset, X_mat in [("tabular", ds.X_tabular_scaled), ("graph_enriched", ds.X_all_scaled)]:
        xgb_res = train_xgboost_baseline(
            X_mat, y, ds.train_idx, ds.val_idx, ds.test_idx,
            feature_set=fset, params=bcfg.get("xgboost"), seed=seed,
        )
        t_opt, _ = find_optimal_threshold(y_val, xgb_res.val_probs, beta=1.0)
        m = compute_classification_metrics(y_test, xgb_res.test_probs, threshold=t_opt)
        rows.append({"model": xgb_res.name, "family": "GBDT", **m})
        test_probs_map[xgb_res.name] = xgb_res.test_probs
        all_probs_map[xgb_res.name] = xgb_res.all_probs
        if save_artifacts and fset == "graph_enriched":
            joblib.dump(xgb_res.model, ckpt_dir / "xgb_graph.joblib")

        lgb_res = train_lightgbm_baseline(
            X_mat, y, ds.train_idx, ds.val_idx, ds.test_idx,
            feature_set=fset, params=bcfg.get("lightgbm"), seed=seed,
        )
        t_opt, _ = find_optimal_threshold(y_val, lgb_res.val_probs, beta=1.0)
        m = compute_classification_metrics(y_test, lgb_res.test_probs, threshold=t_opt)
        rows.append({"model": lgb_res.name, "family": "GBDT", **m})
        test_probs_map[lgb_res.name] = lgb_res.test_probs
        all_probs_map[lgb_res.name] = lgb_res.all_probs
        if save_artifacts and fset == "graph_enriched":
            joblib.dump(lgb_res.model, ckpt_dir / "lgb_graph.joblib")

    # --- 2. Graph Neural Networks (GCN, GAT, GraphSAGE) ---
    in_dim = int(ds.data.x.shape[1])
    edge_dim = int(ds.data.edge_attr.shape[1]) if ds.data.edge_attr is not None else None

    for arch, display in [("gcn", "GCN"), ("gat", "GATv2"), ("sage", "GraphSAGE")]:
        set_seed(seed)
        model = build_gnn_model(
            arch=arch,
            in_dim=in_dim,
            hidden_dim=int(mcfg.get("hidden_dim", 64)),
            num_layers=int(mcfg.get("num_layers", 3)),
            dropout=float(mcfg.get("dropout", 0.30)),
            gat_heads=int(mcfg.get("gat_heads", 4)),
            edge_dim=edge_dim if arch == "gat" else None,
        )
        ckpt_path = ckpt_dir / f"{arch}_best.pt" if save_artifacts else None
        tr = train_gnn(
            model=model,
            data=ds.data,
            arch=arch,
            loss_name=str(mcfg.get("loss", "focal")),
            focal_alpha=float(mcfg.get("focal_alpha", 0.75)),
            focal_gamma=float(mcfg.get("focal_gamma", 2.0)),
            lr=float(mcfg.get("lr", 5e-3)),
            weight_decay=float(mcfg.get("weight_decay", 5e-4)),
            epochs=int(mcfg.get("epochs", 140)),
            patience=int(mcfg.get("patience", 25)),
            device=device,
            checkpoint_path=ckpt_path,
        )
        t_opt, _ = find_optimal_threshold(y_val, tr.val_probs, beta=1.0)
        m = compute_classification_metrics(y_test, tr.test_probs, threshold=t_opt)
        rows.append({"model": display, "family": "GNN", "best_epoch": tr.best_epoch, **m})
        test_probs_map[display] = tr.test_probs
        all_probs_map[display] = tr.all_probs
        gnn_histories[display] = {"train_losses": tr.train_losses, "val_pr_aucs": tr.val_pr_aucs}

    # --- 3. Weighted GNN + GBDT Ensemble ---
    gnn_best_probs = 0.5 * all_probs_map["GATv2"] + 0.5 * all_probs_map["GraphSAGE"]
    gbdt_best_probs = 0.5 * all_probs_map["XGBoost (Graph)"] + 0.5 * all_probs_map["LightGBM (Graph)"]
    ens_all = 0.55 * gnn_best_probs + 0.45 * gbdt_best_probs
    t_ens, _ = find_optimal_threshold(y_val, ens_all[ds.val_idx], beta=1.0)
    m_ens = compute_classification_metrics(y_test, ens_all[ds.test_idx], threshold=t_ens)
    rows.append({"model": "GraphShield Ensemble", "family": "Hybrid", **m_ens})
    test_probs_map["GraphShield Ensemble"] = ens_all[ds.test_idx]
    all_probs_map["GraphShield Ensemble"] = ens_all

    rows_sorted = sorted(rows, key=lambda r: r["pr_auc"], reverse=True)
    md_table = results_to_markdown_table(rows_sorted)

    payload = {
        "dataset": dataset_summary,
        "results": rows_sorted,
        "markdown_table": md_table,
    }

    if save_artifacts:
        save_json(payload, results_dir / "benchmark_results.json")
        pd.DataFrame(rows_sorted).to_csv(results_dir / "benchmark_results.csv", index=False)
        (results_dir / "benchmark_table.md").write_text(md_table + "\n", encoding="utf-8")

        # Save node predictions for GraphRAG and serving
        preds_df = pd.DataFrame(
            {
                "account_id": ds.account_ids,
                "account_idx": np.arange(len(ds.account_ids)),
                "is_fraud": y,
                "fraud_pattern": net.accounts.sort_values("account_idx")["fraud_pattern"].values,
                "ring_id": net.accounts.sort_values("account_idx")["ring_id"].values,
                "gnn_prob": gnn_best_probs,
                "gbdt_prob": gbdt_best_probs,
                "ensemble_prob": ens_all,
            }
        )
        preds_df.to_csv(results_dir / "node_scores.csv", index=False)
        joblib.dump(
            {
                "scaler_all": ds.scaler_all,
                "all_cols": ds.all_cols,
                "tabular_cols": ds.tabular_cols,
                "graph_cols": ds.graph_cols,
                "in_dim": in_dim,
                "edge_dim": edge_dim,
            },
            ckpt_dir / "feature_meta.joblib",
        )
        torch.save(ds.data.cpu(), ckpt_dir / "graph_data.pt")

        plot_pr_curves(y_test, test_probs_map, plots_dir / "pr_curves.png")
        plot_model_comparison(rows_sorted, plots_dir / "model_comparison.png")
        plot_confusion_matrix_grid(rows_sorted, plots_dir / "confusion_matrices.png")
        plot_training_curves(gnn_histories, plots_dir / "gnn_training_curves.png")

    return payload
