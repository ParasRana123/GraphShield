"""Comprehensive imbalanced classification metrics for fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    """Compute highest achievable recall while keeping FPR <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = fpr <= max_fpr
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute PR-AUC, ROC-AUC, Precision, Recall, F1, MCC, Recall@1%FPR, and confusion counts."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0
    r_at_1fpr = recall_at_fpr(y_true, y_prob, max_fpr=0.01)

    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mcc": round(mcc, 4),
        "recall_at_1pct_fpr": round(r_at_1fpr, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def results_to_markdown_table(results: list[dict[str, Any]]) -> str:
    """Render benchmark metrics rows as a clean Markdown comparison table."""
    header = (
        "| Model | Family | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall@1%FPR | Threshold |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = []
    for r in sorted(results, key=lambda x: x["pr_auc"], reverse=True):
        rows.append(
            f"| {r['model']} | {r['family']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['recall_at_1pct_fpr']:.4f} | {r['threshold']:.3f} |"
        )
    return header + "\n" + "\n".join(rows)
