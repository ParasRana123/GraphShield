"""Decision-threshold calibration tailored for imbalanced fraud detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 1.0,
    min_precision: float | None = None,
) -> tuple[float, float]:
    """Select the probability threshold maximizing F-beta score on the PR curve.

    Args:
        y_true: Binary ground-truth labels (validation split).
        y_prob: Predicted fraud probabilities.
        beta: Beta weight in F-beta (>1 prioritizes recall, <1 prioritizes precision).
        min_precision: Optional precision floor for low-false-positive operations.

    Returns:
        (best_threshold, best_f_beta)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0

    p = precisions[:-1]
    r = recalls[:-1]
    b2 = beta ** 2
    denom = b2 * p + r
    f_beta = np.where(denom > 0, (1.0 + b2) * p * r / denom, 0.0)

    if min_precision is not None:
        valid = p >= min_precision
        if np.any(valid):
            f_beta = np.where(valid, f_beta, -1.0)

    best_idx = int(np.argmax(f_beta))
    return float(thresholds[best_idx]), float(max(f_beta[best_idx], 0.0))


def find_cost_sensitive_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    false_negative_cost: float = 25.0,
    false_positive_cost: float = 1.0,
) -> tuple[float, float]:
    """Find the threshold minimizing expected financial misclassification cost."""
    candidates = np.linspace(0.05, 0.95, 181)
    y_true = np.asarray(y_true).astype(int)
    best_t = 0.5
    best_cost = float("inf")
    for t in candidates:
        pred = (y_prob >= t).astype(int)
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        cost = fn * false_negative_cost + fp * false_positive_cost
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, float(best_cost)
