"""Training loop and threshold calibration utilities for fraud detection models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data

from graphshield.models.losses import build_loss


@dataclass
class TrainResult:
    """Artifacts and learning curves from a GNN training run."""

    arch: str
    model: nn.Module
    best_epoch: int
    best_val_pr_auc: float
    train_losses: list[float] = field(default_factory=list)
    val_pr_aucs: list[float] = field(default_factory=list)
    val_probs: np.ndarray | None = None
    test_probs: np.ndarray | None = None
    all_probs: np.ndarray | None = None
    checkpoint_path: str | None = None


def train_gnn(
    model: nn.Module,
    data: Data,
    arch: str,
    loss_name: str = "focal",
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    lr: float = 5e-3,
    weight_decay: float = 5e-4,
    epochs: int = 140,
    patience: int = 25,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> TrainResult:
    """Train a GNN with early stopping on validation PR-AUC and best-state restoration."""
    model = model.to(device)
    data = data.to(device)

    y_train = data.y[data.train_mask]
    n_pos = max(int((y_train == 1).sum().item()), 1)
    n_neg = max(int((y_train == 0).sum().item()), 1)
    pos_weight = float(n_neg / n_pos)

    criterion = build_loss(
        loss_name=loss_name,
        pos_weight=pos_weight,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

    edge_attr = getattr(data, "edge_attr", None)
    best_val_pr = -1.0
    best_epoch = 0
    best_state: dict[str, Any] = {}
    epochs_no_improve = 0
    train_losses: list[float] = []
    val_pr_aucs: list[float] = []

    y_val_np = data.y[data.val_mask].detach().cpu().numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index, edge_attr=edge_attr)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            val_logits = model(data.x, data.edge_index, edge_attr=edge_attr)
            val_probs = torch.sigmoid(val_logits[data.val_mask]).detach().cpu().numpy()

        val_pr = float(average_precision_score(y_val_np, val_probs))
        train_losses.append(float(loss.item()))
        val_pr_aucs.append(val_pr)

        if val_pr > best_val_pr + 1e-5:
            best_val_pr = val_pr
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()

    ckpt_str: str | None = None
    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)
        ckpt_str = str(ckpt)

    with torch.inference_mode():
        final_logits = model(data.x, data.edge_index, edge_attr=edge_attr)
        all_probs = torch.sigmoid(final_logits).detach().cpu().numpy()

    return TrainResult(
        arch=arch,
        model=model,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val_pr,
        train_losses=train_losses,
        val_pr_aucs=val_pr_aucs,
        val_probs=all_probs[data.val_mask.detach().cpu().numpy()],
        test_probs=all_probs[data.test_mask.detach().cpu().numpy()],
        all_probs=all_probs,
        checkpoint_path=ckpt_str,
    )
