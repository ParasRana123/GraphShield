"""CSV persistence and Elliptic-compatible dataset loaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .generator import TransactionNetwork


def save_network_csv(net: TransactionNetwork, out_dir: str | Path) -> Path:
    """Persist all ``TransactionNetwork`` tables to CSV files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    net.accounts.to_csv(out / "accounts.csv", index=False)
    net.devices.to_csv(out / "devices.csv", index=False)
    net.ips.to_csv(out / "ips.csv", index=False)
    net.merchants.to_csv(out / "merchants.csv", index=False)
    net.transactions.to_csv(out / "transactions.csv", index=False)
    net.account_device_edges.to_csv(out / "account_device_edges.csv", index=False)
    net.account_ip_edges.to_csv(out / "account_ip_edges.csv", index=False)
    return out


def load_csv_network(data_dir: str | Path) -> TransactionNetwork:
    """Load a ``TransactionNetwork`` previously exported with ``save_network_csv``."""
    d = Path(data_dir)
    return TransactionNetwork(
        accounts=pd.read_csv(d / "accounts.csv"),
        devices=pd.read_csv(d / "devices.csv"),
        ips=pd.read_csv(d / "ips.csv"),
        merchants=pd.read_csv(d / "merchants.csv"),
        transactions=pd.read_csv(d / "transactions.csv"),
        account_device_edges=pd.read_csv(d / "account_device_edges.csv"),
        account_ip_edges=pd.read_csv(d / "account_ip_edges.csv"),
    )


def load_elliptic_dataset(
    elliptic_dir: str | Path,
    train_max_step: int = 34,
    val_max_step: int = 41,
) -> Data:
    """Load the public Elliptic Bitcoin dataset into a PyG ``Data`` object.

    Expects ``elliptic_txs_features.csv``, ``elliptic_txs_edgelist.csv``, and
    ``elliptic_txs_classes.csv`` in ``elliptic_dir``.
    """
    d = Path(elliptic_dir)
    feats = pd.read_csv(d / "elliptic_txs_features.csv", header=None)
    edges = pd.read_csv(d / "elliptic_txs_edgelist.csv")
    classes = pd.read_csv(d / "elliptic_txs_classes.csv")

    tx_ids = feats.iloc[:, 0].values
    time_steps = feats.iloc[:, 1].values.astype(np.int64)
    x = feats.iloc[:, 2:].values.astype(np.float32)

    id_map = {tx_id: idx for idx, tx_id in enumerate(tx_ids)}
    class_map = {"1": 1, "2": 0, "unknown": -1}
    y_lookup = dict(zip(classes["txId"], classes["class"].astype(str).map(class_map)))
    y = np.array([y_lookup.get(tid, -1) for tid in tx_ids], dtype=np.int64)

    src = edges["txId1"].map(id_map)
    dst = edges["txId2"].map(id_map)
    valid = src.notna() & dst.notna()
    edge_index = torch.tensor(
        np.vstack([src[valid].astype(np.int64).values, dst[valid].astype(np.int64).values]),
        dtype=torch.long,
    )

    known = y >= 0
    train_mask = torch.tensor(known & (time_steps <= train_max_step), dtype=torch.bool)
    val_mask = torch.tensor(known & (time_steps > train_max_step) & (time_steps <= val_max_step), dtype=torch.bool)
    test_mask = torch.tensor(known & (time_steps > val_max_step), dtype=torch.bool)

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(y, dtype=torch.long),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
