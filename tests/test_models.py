"""Unit tests for GNN architectures, Focal Loss, and training step."""

from __future__ import annotations

import torch

from graphshield.data import build_pyg_dataset, generate_transaction_network
from graphshield.models import FocalLoss, FraudGAT, build_gnn_model
from graphshield.training import train_gnn


def _small_pyg():
    net = generate_transaction_network(
        n_accounts=160,
        n_devices=60,
        n_ips=50,
        n_merchants=15,
        n_legit_txs=600,
        n_smurfing_rings=2,
        n_cycle_rings=2,
        n_layering_chains=2,
        n_device_mule_clusters=2,
        time_steps=10,
        seed=11,
    )
    return build_pyg_dataset(net, seed=11)


def test_gnn_architectures_forward_shapes():
    ds = _small_pyg()
    in_dim = int(ds.data.x.shape[1])
    edge_dim = int(ds.data.edge_attr.shape[1])

    for arch in ("gcn", "gat", "sage"):
        model = build_gnn_model(
            arch=arch,
            in_dim=in_dim,
            hidden_dim=32,
            num_layers=2,
            dropout=0.1,
            gat_heads=4,
            edge_dim=edge_dim if arch == "gat" else None,
        )
        out = model(ds.data.x, ds.data.edge_index, edge_attr=ds.data.edge_attr)
        assert out.shape == (ds.data.x.shape[0],)
        assert torch.isfinite(out).all()


def test_gat_attention_weights_returned():
    ds = _small_pyg()
    gat = FraudGAT(
        in_dim=int(ds.data.x.shape[1]),
        hidden_dim=32,
        num_layers=2,
        heads=4,
        edge_dim=int(ds.data.edge_attr.shape[1]),
    )
    logits, (ei, alpha) = gat(
        ds.data.x,
        ds.data.edge_index,
        edge_attr=ds.data.edge_attr,
        return_attention_weights=True,
    )
    assert logits.shape[0] == ds.data.x.shape[0]
    assert ei.shape[0] == 2
    assert alpha.shape[0] == ei.shape[1]


def test_focal_loss_and_short_training():
    ds = _small_pyg()
    crit = FocalLoss(alpha=0.75, gamma=2.0)
    loss_val = crit(torch.randn(16), torch.randint(0, 2, (16,)))
    assert torch.isfinite(loss_val) and loss_val.item() > 0

    model = build_gnn_model("sage", in_dim=int(ds.data.x.shape[1]), hidden_dim=32, num_layers=2)
    res = train_gnn(model, ds.data, arch="sage", epochs=5, patience=5, device="cpu")
    assert len(res.train_losses) == 5
    assert 0.0 <= res.best_val_pr_auc <= 1.0
