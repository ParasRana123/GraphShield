"""XGBoost and LightGBM baseline wrappers for imbalanced fraud detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


@dataclass
class BaselineResult:
    """Predictions and trained model artifact from a GBDT baseline."""

    name: str
    feature_set: str  # 'tabular' or 'graph_enriched'
    model: Any
    val_probs: np.ndarray
    test_probs: np.ndarray
    all_probs: np.ndarray


def _compute_scale_pos_weight(y_train: np.ndarray) -> float:
    n_pos = max(int(np.sum(y_train == 1)), 1)
    n_neg = max(int(np.sum(y_train == 0)), 1)
    return float(n_neg / n_pos)


def train_xgboost_baseline(
    X_all: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    feature_set: str = "tabular",
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> BaselineResult:
    """Train a class-weighted XGBoost classifier with validation early stopping."""
    cfg = params or {}
    spw = _compute_scale_pos_weight(y[train_idx])

    model = XGBClassifier(
        n_estimators=int(cfg.get("n_estimators", 350)),
        max_depth=int(cfg.get("max_depth", 5)),
        learning_rate=float(cfg.get("learning_rate", 0.05)),
        subsample=float(cfg.get("subsample", 0.85)),
        colsample_bytree=float(cfg.get("colsample_bytree", 0.85)),
        scale_pos_weight=spw,
        eval_metric="aucpr",
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(
        X_all[train_idx],
        y[train_idx],
        eval_set=[(X_all[val_idx], y[val_idx])],
        verbose=False,
    )

    all_probs = model.predict_proba(X_all)[:, 1]
    name = f"XGBoost ({'Graph' if feature_set == 'graph_enriched' else 'Tabular'})"
    return BaselineResult(
        name=name,
        feature_set=feature_set,
        model=model,
        val_probs=all_probs[val_idx],
        test_probs=all_probs[test_idx],
        all_probs=all_probs,
    )


def train_lightgbm_baseline(
    X_all: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    feature_set: str = "tabular",
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> BaselineResult:
    """Train a class-weighted LightGBM classifier with validation early stopping."""
    import lightgbm as lgb

    cfg = params or {}
    spw = _compute_scale_pos_weight(y[train_idx])

    model = LGBMClassifier(
        n_estimators=int(cfg.get("n_estimators", 350)),
        max_depth=int(cfg.get("max_depth", 5)),
        learning_rate=float(cfg.get("learning_rate", 0.05)),
        num_leaves=int(cfg.get("num_leaves", 31)),
        subsample=float(cfg.get("subsample", 0.85)),
        colsample_bytree=float(cfg.get("colsample_bytree", 0.85)),
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_all[train_idx],
        y[train_idx],
        eval_set=[(X_all[val_idx], y[val_idx])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    all_probs = model.predict_proba(X_all)[:, 1]
    name = f"LightGBM ({'Graph' if feature_set == 'graph_enriched' else 'Tabular'})"
    return BaselineResult(
        name=name,
        feature_set=feature_set,
        model=model,
        val_probs=all_probs[val_idx],
        test_probs=all_probs[test_idx],
        all_probs=all_probs,
    )
