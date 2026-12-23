"""Publication-quality plots for the 6 Elliptic Bitcoin experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


PALETTE = ["#2563EB", "#DC2626", "#059669", "#7C3AED", "#D97706", "#0891B2", "#475569", "#EC4899"]


def _style(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_elliptic_baselines(rows: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Grouped bar chart comparing Traditional ML vs GNN models on Elliptic future test steps."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r["pr_auc"], reverse=True)
    names = [r["model"] for r in ordered]
    metrics = [("pr_auc", "PR-AUC", "#2563EB"), ("precision", "Precision", "#059669"), ("recall", "Recall", "#D97706"), ("f1", "F1-Score", "#7C3AED")]

    x = np.arange(len(names))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11.2, 5.5), dpi=160)
    for i, (k, lbl, col) in enumerate(metrics):
        vals = [r[k] for r in ordered]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Elliptic Bitcoin (t=35..49) — Traditional ML vs. GNN Benchmark", fontsize=13, fontweight="bold")
    _style(ax)
    ax.legend(ncol=4, loc="upper right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_elliptic_pr_curves(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    out_path: str | Path,
) -> Path:
    """Plot Precision-Recall curves highlighting severe class imbalance on Elliptic."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=160)
    prevalence = float(np.mean(y_test))

    for i, (name, probs) in enumerate(probs_map.items()):
        p, r, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(r, p, label=f"{name} (PR-AUC={ap:.3f})", linewidth=2.0, color=PALETTE[i % len(PALETTE)])

    ax.axhline(prevalence, color="#64748B", linestyle=":", linewidth=1.4, label=f"No-skill ({prevalence:.3f})")
    ax.set_xlabel("Recall (Illicit Class)", fontsize=11)
    ax.set_ylabel("Precision (Illicit Class)", fontsize=11)
    ax.set_title("Elliptic Bitcoin — Precision-Recall Curves (Class Imbalance)", fontsize=13, fontweight="bold")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    _style(ax)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_ablation_study(ablation_rows: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Grouped bar chart showing PR-AUC across the 4 feature-set ablation regimes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(r["model"] for r in ablation_rows))
    regimes = ["Local (93)", "Local + Eng. Graph (113)", "Elliptic All (165)", "Full (185)"]
    colors = ["#94A3B8", "#0891B2", "#2563EB", "#059669"]

    lookup = {(r["model"], r["feature_set"]): r["pr_auc"] for r in ablation_rows}
    x = np.arange(len(models))
    w = 0.19
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=160)
    for i, (reg, col) in enumerate(zip(regimes, colors)):
        vals = [lookup.get((m, reg), 0.0) for m in models]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=reg, color=col, alpha=0.93)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6.7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Test PR-AUC (t=35..49)", fontsize=11)
    ax.set_title("Elliptic Ablation Study — Contribution of Graph Features", fontsize=13, fontweight="bold")
    _style(ax)
    ax.legend(ncol=2, loc="lower right", fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_temporal_drift(
    per_step_rows: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Line chart of per-timestep F1 & illicit count across future steps t=35..49."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(r["model"] for r in per_step_rows))
    steps = sorted({int(r["time_step"]) for r in per_step_rows})

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), dpi=160, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    for i, m in enumerate(models):
        m_rows = {int(r["time_step"]): r for r in per_step_rows if r["model"] == m}
        f1s = [m_rows.get(s, {}).get("f1", 0.0) for s in steps]
        ax1.plot(steps, f1s, marker="o", linewidth=2.0, markersize=4.5, label=m, color=PALETTE[i % len(PALETTE)])

    ax1.axvline(43, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.8)
    ax1.text(43.15, 0.92, "Darknet Shutdown\n(Concept Drift ~t=43)", color="#DC2626", fontsize=8.5, va="top")
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_ylabel("F1-Score (Illicit)", fontsize=10.5)
    ax1.set_title("Elliptic Temporal Evaluation — Performance on Future Transactions (t=35..49)", fontsize=12.5, fontweight="bold")
    _style(ax1)
    ax1.legend(loc="lower left", fontsize=8.5, ncol=2, frameon=True)

    # Bottom panel: actual illicit count per time step
    first_m = models[0]
    first_rows = {int(r["time_step"]): r for r in per_step_rows if r["model"] == first_m}
    illicit_cnts = [first_rows.get(s, {}).get("n_illicit", 0) for s in steps]
    ax2.bar(steps, illicit_cnts, color="#64748B", alpha=0.75)
    ax2.axvline(43, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.8)
    ax2.set_ylabel("Illicit Count", fontsize=10)
    ax2.set_xlabel("Bitcoin Time Step", fontsize=11)
    ax2.set_xticks(steps)
    _style(ax2)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_imbalance_thresholds(
    model_name: str,
    y_test: np.ndarray,
    probs: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Plot Precision, Recall, F1, and F2 across decision thresholds for imbalanced fraud."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ts = np.linspace(0.05, 0.95, 91)
    precs, recs, f1s, f2s = [], [], [], []
    y_t = np.asarray(y_test).astype(int)
    for t in ts:
        pred = (probs >= t).astype(int)
        tp = int(np.sum((y_t == 1) & (pred == 1)))
        fp = int(np.sum((y_t == 0) & (pred == 1)))
        fn = int(np.sum((y_t == 1) & (pred == 0)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        f2 = 5 * p * r / (4 * p + r) if (4 * p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        f2s.append(f2)

    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
    ax.plot(ts, precs, label="Precision", linewidth=2.1, color="#059669")
    ax.plot(ts, recs, label="Recall", linewidth=2.1, color="#D97706")
    ax.plot(ts, f1s, label="F1-Score", linewidth=2.3, color="#2563EB")
    ax.plot(ts, f2s, label="F2-Score (Recall-weighted)", linewidth=2.0, linestyle="--", color="#7C3AED")

    best_f1_idx = int(np.argmax(f1s))
    ax.axvline(ts[best_f1_idx], color="#2563EB", linestyle=":", alpha=0.7)
    ax.text(ts[best_f1_idx] + 0.015, 0.12, f"Best F1={f1s[best_f1_idx]:.3f}\n(t={ts[best_f1_idx]:.2f})", color="#2563EB", fontsize=8.5)

    ax.set_xlabel("Decision Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"Class Imbalance Threshold Trade-Off — {model_name} (Elliptic Test)", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    _style(ax)
    ax.legend(fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_generalization_gap(gen_rows: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Side-by-side chart comparing Stratified Random Split vs Future Temporal Split."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    models = [r["model"] for r in gen_rows]
    rand_pr = [r["random_pr_auc"] for r in gen_rows]
    temp_pr = [r["temporal_pr_auc"] for r in gen_rows]

    x = np.arange(len(models))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=160)
    b1 = ax.bar(x - w / 2, rand_pr, width=w, label="Random Split (In-Distribution)", color="#60A5FA")
    b2 = ax.bar(x + w / 2, temp_pr, width=w, label="Temporal Future Split (t=35..49)", color="#DC2626")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("PR-AUC", fontsize=11)
    ax.set_title("Generalization Gap — In-Distribution vs. Unseen Future Transactions", fontsize=12.2, fontweight="bold")
    _style(ax)
    ax.legend(fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_scalability_benchmark(
    scaling_rows: list[dict[str, Any]],
    mode_rows: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Two-panel chart: (left) latency scaling with graph size N, (right) mode comparison at 203.8k nodes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=160)

    ns = [r["n_nodes"] / 1000.0 for r in scaling_rows]
    full_p95 = [r["full_p95_ms"] for r in scaling_rows]
    ego_p95 = [r["ego_p95_ms"] for r in scaling_rows]

    ax1.plot(ns, full_p95, marker="o", linewidth=2.2, color="#DC2626", label="Full-Graph p95 (ms)")
    ax1.plot(ns, ego_p95, marker="s", linewidth=2.2, color="#059669", label="2-Hop Ego p95 (ms)")
    ax1.set_xlabel("Graph Size (Thousands of Nodes)", fontsize=10.5)
    ax1.set_ylabel("p95 Latency (ms)", fontsize=10.5)
    ax1.set_title("Scalability vs. Graph Size (Elliptic)", fontsize=11.5, fontweight="bold")
    _style(ax1)
    ax1.legend(fontsize=9)

    labels = [m["mode"] for m in mode_rows]
    qps = [m["throughput_qps"] for m in mode_rows]
    bars = ax2.barh(labels, qps, color=["#DC2626", "#2563EB", "#7C3AED", "#059669"][: len(labels)], alpha=0.92)
    ax2.set_xscale("log")
    for b, q in zip(bars, qps):
        ax2.text(q * 1.12, b.get_y() + b.get_height() / 2, f"{q:.1f} QPS", va="center", fontsize=8.5)
    ax2.set_xlabel("Throughput (QPS, log scale)", fontsize=10.5)
    ax2.set_title("Throughput on Full 203,769-Node Graph", fontsize=11.5, fontweight="bold")
    _style(ax2)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
