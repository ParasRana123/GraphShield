"""Publication-quality diagnostic visualizations for GraphShield."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


PALETTE = ["#2563EB", "#DC2626", "#059669", "#7C3AED", "#D97706", "#0891B2", "#475569"]


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_pr_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: str | Path,
) -> Path:
    """Plot Precision-Recall curves for all benchmarked models."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=160)
    prevalence = float(np.mean(y_true))

    for i, (name, probs) in enumerate(model_probs.items()):
        p, r, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(r, p, label=f"{name} (PR-AUC = {ap:.3f})", linewidth=2.1, color=PALETTE[i % len(PALETTE)])

    ax.axhline(prevalence, color="#64748B", linestyle=":", linewidth=1.3, label=f"No-skill baseline ({prevalence:.3f})")
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("GraphShield — Precision-Recall Curves (Test Split)", fontsize=13, fontweight="bold")
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.05])
    _style_ax(ax)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_model_comparison(results: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Grouped bar chart comparing PR-AUC, Precision, Recall, and F1 across models."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(results, key=lambda x: x["pr_auc"], reverse=True)
    names = [r["model"] for r in ordered]
    metrics = ["pr_auc", "precision", "recall", "f1"]
    labels = ["PR-AUC", "Precision", "Recall", "F1-Score"]
    colors = ["#2563EB", "#059669", "#D97706", "#7C3AED"]

    x = np.arange(len(names))
    w = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
    for i, (m, lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = [r[m] for r in ordered]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("GraphShield — GNN vs. GBDT Benchmark on Imbalanced Fraud Data", fontsize=13, fontweight="bold")
    _style_ax(ax)
    ax.legend(ncol=4, loc="upper right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_confusion_matrix_grid(results: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Plot confusion matrix panels for the top 4 models by PR-AUC."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    top = sorted(results, key=lambda x: x["pr_auc"], reverse=True)[:4]
    fig, axes = plt.subplots(1, len(top), figsize=(3.6 * len(top), 3.4), dpi=160)
    if len(top) == 1:
        axes = [axes]

    for ax, r in zip(axes, top):
        mat = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(mat, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                thresh = mat.max() / 2.0
                ax.text(j, i, f"{val}", ha="center", va="center", color="white" if val > thresh else "#0F172A", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Legit", "Pred Fraud"], fontsize=8.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Legit", "Fraud"], fontsize=8.5)
        ax.set_title(f"{r['model']}\nF1={r['f1']:.3f}", fontsize=9.5, fontweight="bold")

    fig.suptitle("Top Models — Test Confusion Matrices", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(
    histories: dict[str, dict[str, list[float]]],
    out_path: str | Path,
) -> Path:
    """Plot training Focal/BCE loss and validation PR-AUC curves for GNN models."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=160)

    for i, (name, hist) in enumerate(histories.items()):
        c = PALETTE[i % len(PALETTE)]
        epochs = np.arange(1, len(hist["train_losses"]) + 1)
        ax1.plot(epochs, hist["train_losses"], label=name, linewidth=2.0, color=c)
        ax2.plot(epochs, hist["val_pr_aucs"], label=name, linewidth=2.0, color=c)

    ax1.set_title("GNN Training Loss", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    _style_ax(ax1)
    ax1.legend(fontsize=9)

    ax2.set_title("GNN Validation PR-AUC", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("PR-AUC")
    ax2.set_ylim([0.0, 1.05])
    _style_ax(ax2)
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fraud_subgraph(
    g: nx.DiGraph,
    highlight_account: str,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Render an entity neighborhood subgraph highlighting fraud vs. legitimate nodes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=160)
    pos = nx.spring_layout(g, seed=42, k=0.85)

    node_colors = []
    node_sizes = []
    for n, attrs in g.nodes(data=True):
        if n == highlight_account:
            node_colors.append("#DC2626")
            node_sizes.append(620)
        elif attrs.get("node_type") == "Device":
            node_colors.append("#7C3AED")
            node_sizes.append(260)
        elif attrs.get("node_type") == "IP":
            node_colors.append("#0891B2")
            node_sizes.append(260)
        elif attrs.get("node_type") == "Merchant":
            node_colors.append("#D97706")
            node_sizes.append(260)
        elif attrs.get("is_fraud", 0) == 1:
            node_colors.append("#EF4444")
            node_sizes.append(340)
        else:
            node_colors.append("#60A5FA")
            node_sizes.append(220)

    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#94A3B8", arrows=True, arrowsize=10, width=1.1, alpha=0.75)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="#0F172A", linewidths=0.8)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=6.5, font_color="#0F172A")

    ax.set_title(title or f"Suspicious Subgraph Around {highlight_account}", fontsize=11.5, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
