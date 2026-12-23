"""Comprehensive 6-experiment evaluation suite on the real Elliptic Bitcoin dataset.

Experiments executed:
  1. Baseline Comparison: Logistic Regression, Random Forest, XGBoost, LightGBM vs. GCN, GraphSAGE, GATv2.
  2. Ablation Study: Local (93) vs. Local+Eng (113) vs. Elliptic All (165) vs. Full (185).
  3. Temporal Evaluation: Per-timestep (t=35..49) & windowed drift analysis across future transactions.
  4. Class Imbalance Analysis: PR-AUC, Recall@1%FPR, Recall@5%FPR, MCC, threshold trade-off curves.
  5. Generalization Analysis: Temporal Future split vs. Stratified Random split + multi-seed variance.
  6. Scalability Analysis: Latency & throughput across optimization modes and graph sizes (up to 203,769 nodes).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch_geometric.data import Data

from graphshield.data.elliptic import (
    EllipticGraphDataset,
    load_elliptic_graph_dataset,
    make_random_stratified_split,
)
from graphshield.evaluation.metrics import compute_classification_metrics, recall_at_fpr
from graphshield.models import (
    build_gnn_model,
    train_lightgbm_baseline,
    train_logistic_regression_baseline,
    train_random_forest_baseline,
    train_xgboost_baseline,
)
from graphshield.serving.inference import OptimizedInferenceEngine
from graphshield.training import find_optimal_threshold, train_gnn
from graphshield.utils import ensure_dir, get_device, save_json, set_seed

from .plots import (
    plot_ablation_study,
    plot_elliptic_baselines,
    plot_elliptic_pr_curves,
    plot_generalization_gap,
    plot_imbalance_thresholds,
    plot_scalability_benchmark,
    plot_temporal_drift,
)


def _eval_full(
    model_name: str,
    family: str,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    train_time_s: float,
) -> dict[str, Any]:
    t_opt, _ = find_optimal_threshold(y_val, val_probs, beta=1.0)
    m = compute_classification_metrics(y_test, test_probs, threshold=t_opt)
    r5 = recall_at_fpr(y_test, test_probs, max_fpr=0.05)
    return {
        "model": model_name,
        "family": family,
        **m,
        "recall_at_5pct_fpr": round(r5, 4),
        "train_time_s": round(train_time_s, 2),
    }


def _train_ml_model(
    key: str,
    X: np.ndarray,
    y_bin: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    if key == "logreg":
        res = train_logistic_regression_baseline(X, y_bin, tr, va, te, feature_set="graph_enriched", params=cfg.get("logreg"), seed=seed)
    elif key == "rf":
        res = train_random_forest_baseline(X, y_bin, tr, va, te, feature_set="graph_enriched", params=cfg.get("random_forest"), seed=seed)
    elif key == "xgb":
        res = train_xgboost_baseline(X, y_bin, tr, va, te, feature_set="graph_enriched", params=cfg.get("xgboost"), seed=seed)
    elif key == "lgb":
        res = train_lightgbm_baseline(X, y_bin, tr, va, te, feature_set="graph_enriched", params=cfg.get("lightgbm"), seed=seed)
    else:
        raise ValueError(f"Unknown ML key: {key}")
    return res.val_probs, res.test_probs, time.perf_counter() - t0


def _run_scalability(
    ds: EllipticGraphDataset,
    gnn_model: torch.nn.Module,
    n_warmup: int = 5,
    n_requests: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_nodes = int(ds.data.x.shape[0])
    # Sample test nodes with 50% hot-pool repeat traffic
    pool = rng.choice(ds.test_idx, size=min(30, len(ds.test_idx)), replace=False)
    req_idx = [int(rng.choice(pool)) if rng.random() < 0.50 else int(rng.choice(ds.test_idx)) for _ in range(n_requests)]
    ids = [str(i) for i in range(n_nodes)]

    engine = OptimizedInferenceEngine(
        model=gnn_model,
        data=ds.data,
        account_ids=ids,
        k_hops=2,
        max_neighbors_per_hop=25,
        cache_size=4096,
        use_int8=False,
        device="cpu",
    )

    for i in range(n_warmup):
        engine.score_gnn_prob_full_graph(req_idx[i])
        engine.score_gnn_prob_ego(req_idx[i], use_cache=False)

    # Full-graph baseline (fewer reps because full 203k graph is heavy!)
    full_reps = min(15, n_requests)
    full_lats: list[float] = []
    for idx in req_idx[:full_reps]:
        t0 = time.perf_counter()
        engine.score_gnn_prob_full_graph(idx)
        full_lats.append((time.perf_counter() - t0) * 1000.0)

    # 2-Hop Ego uncached
    ego_lats: list[float] = []
    for idx in req_idx:
        t0 = time.perf_counter()
        engine.score_gnn_prob_ego(idx, use_cache=False)
        ego_lats.append((time.perf_counter() - t0) * 1000.0)

    # 2-Hop Ego + LRU Cache
    engine.clear_cache()
    cached_lats: list[float] = []
    for idx in req_idx:
        t0 = time.perf_counter()
        engine.score_gnn_prob_ego(idx, use_cache=True)
        cached_lats.append((time.perf_counter() - t0) * 1000.0)
    cache_stats = engine.metrics_snapshot()

    # Batch-256 amortized per node
    batch_ids = [str(i) for i in req_idx[: min(256, len(req_idx))]]
    batch_lats: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        engine.score_batch(batch_ids)
        batch_lats.append(((time.perf_counter() - t0) * 1000.0) / len(batch_ids))

    def summarize(name: str, lats: list[float], ref_p95: float) -> dict[str, Any]:
        arr = np.asarray(lats, dtype=float)
        mean_ms = float(np.mean(arr))
        p95 = float(np.percentile(arr, 95))
        return {
            "mode": name,
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "throughput_qps": round(1000.0 / max(mean_ms, 1e-6), 1),
            "p95_speedup": round(ref_p95 / max(p95, 1e-6), 2),
        }

    ref_p95 = float(np.percentile(full_lats, 95))
    mode_rows = [
        summarize("Full-Graph (FP32)", full_lats, ref_p95),
        summarize("2-Hop Ego (FP32)", ego_lats, ref_p95),
        summarize("2-Hop Ego + LRU Cache", cached_lats, ref_p95),
        summarize("Batch Amortized", batch_lats, ref_p95),
    ]

    # Graph-size scaling sweep: induced prefixes at N = 20k, 50k, 100k, full
    scaling_rows: list[dict[str, Any]] = []
    ei_np = ds.data.edge_index.numpy()
    for target_n in [20_000, 50_000, 100_000, n_nodes]:
        if target_n >= n_nodes:
            scaling_rows.append(
                {
                    "n_nodes": n_nodes,
                    "n_edges": int(ei_np.shape[1]),
                    "full_p95_ms": mode_rows[0]["p95_ms"],
                    "ego_p95_ms": mode_rows[1]["p95_ms"],
                }
            )
            continue
        keep_mask = (ei_np[0] < target_n) & (ei_np[1] < target_n)
        sub_ei = torch.tensor(ei_np[:, keep_mask], dtype=torch.long)
        sub_data = Data(x=ds.data.x[:target_n], edge_index=sub_ei)
        sub_eng = OptimizedInferenceEngine(
            model=gnn_model,
            data=sub_data,
            account_ids=[str(i) for i in range(target_n)],
            k_hops=2,
            max_neighbors_per_hop=25,
            cache_size=0,
        )
        sample_nodes = rng.integers(0, target_n, size=10).tolist()
        sub_eng.score_gnn_prob_full_graph(sample_nodes[0])
        sub_eng.score_gnn_prob_ego(sample_nodes[0], use_cache=False)

        f_l, e_l = [], []
        for s_idx in sample_nodes:
            t0 = time.perf_counter()
            sub_eng.score_gnn_prob_full_graph(s_idx)
            f_l.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            sub_eng.score_gnn_prob_ego(s_idx, use_cache=False)
            e_l.append((time.perf_counter() - t0) * 1000.0)
        scaling_rows.append(
            {
                "n_nodes": target_n,
                "n_edges": int(sub_ei.shape[1]),
                "full_p95_ms": round(float(np.percentile(f_l, 95)), 3),
                "ego_p95_ms": round(float(np.percentile(e_l, 95)), 3),
            }
        )

    return {
        "n_nodes": n_nodes,
        "n_edges": int(ds.data.edge_index.shape[1]),
        "cache_hit_rate": cache_stats["cache_hit_rate"],
        "modes": mode_rows,
        "scaling": scaling_rows,
    }


def run_elliptic_experiments(cfg: dict[str, Any], quick: bool = False) -> dict[str, Any]:
    """Execute all 6 experiments on the real Elliptic Bitcoin transaction dataset."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = get_device()
    out_dir = ensure_dir(cfg.get("artifacts_dir", "artifacts/elliptic"))
    plots_dir = ensure_dir(out_dir / "plots")

    print("[1/7] Loading real Elliptic Bitcoin dataset & engineering graph features...")
    t_load = time.perf_counter()
    ds = load_elliptic_graph_dataset(
        root=cfg.get("data_root", "data/raw/elliptic"),
        train_max_step=int(cfg.get("train_max_step", 30)),
        val_max_step=int(cfg.get("val_max_step", 34)),
    )
    load_s = time.perf_counter() - t_load

    y_bin = np.where(ds.y >= 0, ds.y, 0).astype(np.int64)
    tr, va, te = ds.train_idx, ds.val_idx, ds.test_idx
    y_val, y_test = y_bin[va], y_bin[te]

    summary = {
        "dataset": "Elliptic Bitcoin (Real-World AML)",
        "source": "https://data.pyg.org/datasets/elliptic",
        "n_nodes": int(len(ds.y)),
        "n_edges_directed": int(ds.data.edge_index.shape[1] // 2),
        "n_edges_bidir": int(ds.data.edge_index.shape[1]),
        "n_labeled": int(np.sum(ds.y >= 0)),
        "n_illicit_total": int(np.sum(ds.y == 1)),
        "n_licit_total": int(np.sum(ds.y == 0)),
        "n_unknown": int(np.sum(ds.y == -1)),
        "train_nodes": int(len(tr)),
        "train_illicit_rate": round(float(np.mean(y_bin[tr])), 4),
        "val_nodes": int(len(va)),
        "val_illicit_rate": round(float(np.mean(y_val)), 4),
        "test_nodes": int(len(te)),
        "test_illicit_rate": round(float(np.mean(y_test)), 4),
        "feature_dims": {"local": 93, "elliptic_agg": 72, "engineered_graph": int(ds.X_eng_graph.shape[1]), "full": int(ds.X_full.shape[1])},
        "load_and_fe_time_s": round(load_s, 2),
        "device": device,
    }
    print(f"      Loaded {summary['n_nodes']:,} nodes, {summary['n_edges_directed']:,} directed edges in {load_s:.1f}s")
    print(f"      Train (1..30): {len(tr):,} ({summary['train_illicit_rate']*100:.2f}% illicit) | Val (31..34): {len(va):,} ({summary['val_illicit_rate']*100:.2f}%) | Test (35..49): {len(te):,} ({summary['test_illicit_rate']*100:.2f}%)")

    ml_cfg = cfg.get("models", {})
    gnn_cfg = cfg.get("gnn", {})

    # === Experiment 1: Baseline Comparison (Traditional ML vs. GNN) ===
    print("[2/7] Experiment 1 — Baseline Comparison (Traditional ML vs. GNN)...")
    baseline_rows: list[dict[str, Any]] = []
    val_probs_map: dict[str, np.ndarray] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    for key, label in [("logreg", "Logistic Regression"), ("rf", "Random Forest"), ("xgb", "XGBoost"), ("lgb", "LightGBM")]:
        vp, tp, elapsed = _train_ml_model(key, ds.X_full, y_bin, tr, va, te, ml_cfg, seed)
        row = _eval_full(label, "Traditional ML", y_val, vp, y_test, tp, elapsed)
        baseline_rows.append(row)
        val_probs_map[label] = vp
        test_probs_map[label] = tp
        print(f"      {label:22s} | PR-AUC={row['pr_auc']:.4f} | F1={row['f1']:.4f} | P={row['precision']:.4f} | R={row['recall']:.4f} | {elapsed:.1f}s")

    trained_gnns: dict[str, torch.nn.Module] = {}
    gnn_epochs = int(gnn_cfg.get("quick_epochs", 20) if quick else gnn_cfg.get("epochs", 75))
    gnn_patience = int(gnn_cfg.get("quick_patience", 10) if quick else gnn_cfg.get("patience", 20))
    for arch, label in [("gcn", "GCN"), ("sage", "GraphSAGE"), ("gat", "GATv2")]:
        set_seed(seed)
        heads = int(gnn_cfg.get("gat_heads", 2))
        ep = min(gnn_epochs, int(gnn_cfg.get("gat_epochs", 45))) if arch == "gat" else gnn_epochs
        model = build_gnn_model(
            arch=arch,
            in_dim=int(ds.data.x.shape[1]),
            hidden_dim=int(gnn_cfg.get("hidden_dim", 64)),
            num_layers=int(gnn_cfg.get("num_layers", 2)),
            dropout=float(gnn_cfg.get("dropout", 0.30)),
            gat_heads=heads,
            edge_dim=None,
        )
        t0 = time.perf_counter()
        tr_res = train_gnn(
            model=model,
            data=ds.data,
            arch=arch,
            loss_name=str(gnn_cfg.get("loss", "focal")),
            focal_alpha=float(gnn_cfg.get("focal_alpha", 0.78)),
            focal_gamma=float(gnn_cfg.get("focal_gamma", 2.0)),
            lr=float(gnn_cfg.get("lr", 0.004)),
            weight_decay=float(gnn_cfg.get("weight_decay", 5e-4)),
            epochs=ep,
            patience=gnn_patience,
            device=device,
        )
        elapsed = time.perf_counter() - t0
        row = _eval_full(label, "GNN", y_val, tr_res.val_probs, y_test, tr_res.test_probs, elapsed)
        row["best_epoch"] = tr_res.best_epoch
        baseline_rows.append(row)
        val_probs_map[label] = tr_res.val_probs
        test_probs_map[label] = tr_res.test_probs
        trained_gnns[arch] = tr_res.model
        print(f"      {label:22s} | PR-AUC={row['pr_auc']:.4f} | F1={row['f1']:.4f} | P={row['precision']:.4f} | R={row['recall']:.4f} | {elapsed:.1f}s")

    # Hybrid Ensemble combining top GBDTs + top GNNs
    ens_val = 0.35 * val_probs_map["LightGBM"] + 0.35 * val_probs_map["XGBoost"] + 0.15 * val_probs_map["GraphSAGE"] + 0.15 * val_probs_map["GATv2"]
    ens_test = 0.35 * test_probs_map["LightGBM"] + 0.35 * test_probs_map["XGBoost"] + 0.15 * test_probs_map["GraphSAGE"] + 0.15 * test_probs_map["GATv2"]
    ens_row = _eval_full("GraphShield Hybrid", "Hybrid", y_val, ens_val, y_test, ens_test, 0.0)
    baseline_rows.append(ens_row)
    val_probs_map["GraphShield Hybrid"] = ens_val
    test_probs_map["GraphShield Hybrid"] = ens_test
    baseline_rows.sort(key=lambda r: r["pr_auc"], reverse=True)

    # === Experiment 2: Ablation Study (Graph Features Contribution) ===
    print("[3/7] Experiment 2 — Ablation Study (Contribution of Graph Features)...")
    feature_regimes = [
        ("Local (93)", ds.X_local),
        ("Local + Eng. Graph (113)", ds.X_local_plus_eng),
        ("Elliptic All (165)", ds.X_elliptic),
        ("Full (185)", ds.X_full),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for key, label in [("logreg", "Logistic Regression"), ("rf", "Random Forest"), ("xgb", "XGBoost"), ("lgb", "LightGBM")]:
        base_pr = None
        for reg_name, X_mat in feature_regimes:
            vp, tp, elapsed = _train_ml_model(key, X_mat, y_bin, tr, va, te, ml_cfg, seed)
            row = _eval_full(label, reg_name, y_val, vp, y_test, tp, elapsed)
            row["feature_set"] = reg_name
            if base_pr is None:
                base_pr = row["pr_auc"]
            row["delta_pr_auc_vs_local"] = round(row["pr_auc"] - base_pr, 4)
            ablation_rows.append(row)

    # === Experiment 3: Temporal Evaluation (Future Transactions t=35..49) ===
    print("[4/7] Experiment 3 — Temporal Evaluation (t=35..49 concept drift)...")
    te_steps = ds.time_steps[te]
    tracked_models = ["Random Forest", "XGBoost", "LightGBM", "GCN", "GraphSAGE", "GATv2"]
    thresholds = {r["model"]: r["threshold"] for r in baseline_rows}

    per_step_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    windows = [("Early (35-39)", 35, 39), ("Mid (40-44)", 40, 44), ("Late (45-49)", 45, 49)]

    for m_name in tracked_models:
        probs = test_probs_map[m_name]
        thr = thresholds[m_name]
        for s in range(35, 50):
            mask = te_steps == s
            if not np.any(mask):
                continue
            ys = y_test[mask]
            ps = probs[mask]
            preds = (ps >= thr).astype(int)
            n_ill = int(np.sum(ys == 1))
            f1_s = float(f1_score(ys, preds, zero_division=0))
            pr_s = float(average_precision_score(ys, ps)) if n_ill > 0 else 0.0
            per_step_rows.append(
                {
                    "model": m_name,
                    "time_step": s,
                    "n_labeled": int(mask.sum()),
                    "n_illicit": n_ill,
                    "pr_auc": round(pr_s, 4),
                    "f1": round(f1_s, 4),
                }
            )
        for w_label, lo, hi in windows:
            mask = (te_steps >= lo) & (te_steps <= hi)
            ys = y_test[mask]
            ps = probs[mask]
            preds = (ps >= thr).astype(int)
            window_rows.append(
                {
                    "model": m_name,
                    "window": w_label,
                    "n_labeled": int(mask.sum()),
                    "n_illicit": int(np.sum(ys == 1)),
                    "pr_auc": round(float(average_precision_score(ys, ps)), 4),
                    "precision": round(float(precision_score(ys, preds, zero_division=0)), 4),
                    "recall": round(float(recall_score(ys, preds, zero_division=0)), 4),
                    "f1": round(float(f1_score(ys, preds, zero_division=0)), 4),
                }
            )

    # === Experiment 4: Class Imbalance Threshold Trade-Offs ===
    print("[5/7] Experiment 4 — Class Imbalance & Operating Points...")
    top_ml_name = max([r for r in baseline_rows if r["family"] == "Traditional ML"], key=lambda r: r["pr_auc"])["model"]
    imbalance_points: list[dict[str, Any]] = []
    for beta, tag in [(0.5, "Precision-focused (F0.5)"), (1.0, "Balanced (F1)"), (2.0, "Recall-focused (F2)")]:
        t_b, _ = find_optimal_threshold(y_val, val_probs_map[top_ml_name], beta=beta)
        m_b = compute_classification_metrics(y_test, test_probs_map[top_ml_name], threshold=t_b)
        imbalance_points.append({"model": top_ml_name, "profile": tag, **m_b})

    # === Experiment 5: Generalization (Random Split vs. Future Temporal + Multi-Seed) ===
    print("[6/7] Experiment 5 — Generalization Gap (Random vs. Temporal + Multi-Seed)...")
    r_tr, r_va, r_te = make_random_stratified_split(ds.y, train_ratio=0.65, val_ratio=0.10, seed=seed)
    gen_rows: list[dict[str, Any]] = []
    temp_lookup = {r["model"]: r for r in baseline_rows}
    for key, label in [("logreg", "Logistic Regression"), ("rf", "Random Forest"), ("xgb", "XGBoost"), ("lgb", "LightGBM")]:
        vp_r, tp_r, _ = _train_ml_model(key, ds.X_full, y_bin, r_tr, r_va, r_te, ml_cfg, seed)
        t_r, _ = find_optimal_threshold(y_bin[r_va], vp_r)
        m_r = compute_classification_metrics(y_bin[r_te], tp_r, threshold=t_r)
        t_row = temp_lookup[label]
        gen_rows.append(
            {
                "model": label,
                "random_pr_auc": m_r["pr_auc"],
                "random_f1": m_r["f1"],
                "temporal_pr_auc": t_row["pr_auc"],
                "temporal_f1": t_row["f1"],
                "pr_auc_drop": round(m_r["pr_auc"] - t_row["pr_auc"], 4),
                "f1_drop": round(m_r["f1"] - t_row["f1"], 4),
            }
        )

    # Multi-seed stability check on LightGBM & XGBoost
    seed_stability: list[dict[str, Any]] = []
    seeds = [7, 42] if quick else [7, 42, 123]
    for key, label in [("xgb", "XGBoost"), ("lgb", "LightGBM")]:
        prs, f1s = [], []
        for s_val in seeds:
            vp_s, tp_s, _ = _train_ml_model(key, ds.X_full, y_bin, tr, va, te, ml_cfg, s_val)
            t_s, _ = find_optimal_threshold(y_val, vp_s)
            m_s = compute_classification_metrics(y_test, tp_s, threshold=t_s)
            prs.append(m_s["pr_auc"])
            f1s.append(m_s["f1"])
        seed_stability.append(
            {
                "model": label,
                "seeds": seeds,
                "pr_auc_mean": round(float(np.mean(prs)), 4),
                "pr_auc_std": round(float(np.std(prs)), 4),
                "f1_mean": round(float(np.mean(f1s)), 4),
                "f1_std": round(float(np.std(f1s)), 4),
            }
        )

    # === Experiment 6: Scalability on Full 203,769-Node Elliptic Graph ===
    print("[7/7] Experiment 6 — Scalability Benchmark on 203,769-node Graph...")
    scalability = _run_scalability(
        ds=ds,
        gnn_model=trained_gnns["sage"],
        n_warmup=4,
        n_requests=40 if quick else 100,
        seed=seed,
    )

    # --- Save plots ---
    plot_elliptic_baselines(baseline_rows, plots_dir / "elliptic_baseline_comparison.png")
    pr_subset = {k: test_probs_map[k] for k in ["LightGBM", "XGBoost", "Random Forest", "Logistic Regression", "GATv2", "GraphSAGE", "GCN", "GraphShield Hybrid"] if k in test_probs_map}
    plot_elliptic_pr_curves(y_test, pr_subset, plots_dir / "elliptic_pr_curves.png")
    plot_ablation_study(ablation_rows, plots_dir / "elliptic_ablation.png")
    plot_temporal_drift(per_step_rows, plots_dir / "elliptic_temporal_drift.png")
    plot_imbalance_thresholds(top_ml_name, y_test, test_probs_map[top_ml_name], plots_dir / "elliptic_imbalance_thresholds.png")
    plot_generalization_gap(gen_rows, plots_dir / "elliptic_generalization.png")
    plot_scalability_benchmark(scalability["scaling"], scalability["modes"], plots_dir / "elliptic_scalability.png")

    payload = {
        "summary": summary,
        "baselines": baseline_rows,
        "ablation": ablation_rows,
        "temporal_per_step": per_step_rows,
        "temporal_windows": window_rows,
        "imbalance_operating_points": imbalance_points,
        "generalization": gen_rows,
        "seed_stability": seed_stability,
        "scalability": scalability,
    }
    save_json(payload, out_dir / "elliptic_results.json")
    pd.DataFrame(baseline_rows).to_csv(out_dir / "elliptic_baselines.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "elliptic_ablation.csv", index=False)
    pd.DataFrame(window_rows).to_csv(out_dir / "elliptic_temporal_windows.csv", index=False)
    pd.DataFrame(gen_rows).to_csv(out_dir / "elliptic_generalization.csv", index=False)

    # Markdown summary report
    md = [
        "# Elliptic Bitcoin Real-World Experiment Report",
        "",
        f"- **Nodes:** `{summary['n_nodes']:,}` | **Directed Edges:** `{summary['n_edges_directed']:,}` | **Time Steps:** `49`",
        f"- **Train (`t=1..30`):** `{len(tr):,}` ({summary['train_illicit_rate']*100:.2f}% illicit) | **Val (`t=31..34`):** `{len(va):,}` ({summary['val_illicit_rate']*100:.2f}%) | **Test (`t=35..49`):** `{len(te):,}` ({summary['test_illicit_rate']*100:.2f}%)",
        "",
        "## 1. Baseline Comparison (Traditional ML vs. GNN)",
        "| Model | Family | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall@1%FPR | Train (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in baseline_rows:
        md.append(f"| {r['model']} | {r['family']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['recall_at_1pct_fpr']:.4f} | {r['train_time_s']:.1f} |")

    md.extend([
        "",
        "## 2. Ablation Study (Graph Features Contribution)",
        "| Model | Feature Set | PR-AUC | Δ vs Local | F1 |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for r in ablation_rows:
        md.append(f"| {r['model']} | {r['feature_set']} | {r['pr_auc']:.4f} | {r['delta_pr_auc_vs_local']:+.4f} | {r['f1']:.4f} |")

    md.extend([
        "",
        "## 3. Temporal Windows (Future Unseen Transactions)",
        "| Model | Window | Illicit | PR-AUC | Precision | Recall | F1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in window_rows:
        md.append(f"| {r['model']} | {r['window']} | {r['n_illicit']} | {r['pr_auc']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")

    md.extend([
        "",
        "## 4. Generalization Gap (Random Split vs. Temporal Future Split)",
        "| Model | Random PR-AUC | Temporal PR-AUC | Δ PR-AUC Drop | Random F1 | Temporal F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in gen_rows:
        md.append(f"| {r['model']} | {r['random_pr_auc']:.4f} | {r['temporal_pr_auc']:.4f} | {r['pr_auc_drop']:+.4f} | {r['random_f1']:.4f} | {r['temporal_f1']:.4f} |")

    md.extend([
        "",
        "## 5. Scalability on Full 203,769-Node Graph (GraphSAGE, CPU)",
        "| Inference Mode | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (QPS) | p95 Speedup |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in scalability["modes"]:
        md.append(f"| {m['mode']} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['p99_ms']:.3f} | {m['throughput_qps']:.1f} | {m['p95_speedup']:.2f}x |")

    (out_dir / "elliptic_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload
