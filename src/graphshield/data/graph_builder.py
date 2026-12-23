"""PyTorch Geometric dataset builder with stratified splits and train-only scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from .features import build_account_features
from .generator import STRUCTURING_THRESHOLD, TransactionNetwork


@dataclass
class GraphDataset:
    """Bundled PyG Data object and aligned tabular/graph matrices for fair benchmarking."""

    data: Data
    feature_df: pd.DataFrame
    tabular_cols: list[str]
    graph_cols: list[str]
    all_cols: list[str]
    X_tabular_scaled: np.ndarray
    X_all_scaled: np.ndarray
    y: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    scaler_tabular: StandardScaler
    scaler_all: StandardScaler
    account_ids: list[str]


def build_pyg_dataset(
    net: TransactionNetwork,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    seed: int = 42,
    include_reverse_edges: bool = True,
) -> GraphDataset:
    """Convert a ``TransactionNetwork`` into a leakage-free PyG ``Data`` object."""
    feature_df, tab_cols, graph_cols = build_account_features(net)
    all_cols = tab_cols + graph_cols

    accounts_sorted = net.accounts.sort_values("account_idx").reset_index(drop=True)
    y = accounts_sorted["is_fraud"].values.astype(np.int64)
    n_nodes = len(y)
    indices = np.arange(n_nodes)

    test_ratio = max(0.05, 1.0 - train_ratio - val_ratio)
    train_idx, temp_idx = train_test_split(
        indices,
        train_size=train_ratio,
        stratify=y,
        random_state=seed,
    )
    rel_val = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=rel_val,
        stratify=y[temp_idx],
        random_state=seed,
    )

    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    # Fit scalers strictly on training nodes to avoid distribution leakage
    X_tab_raw = feature_df[tab_cols].values.astype(np.float32)
    X_all_raw = feature_df[all_cols].values.astype(np.float32)

    scaler_tab = StandardScaler().fit(X_tab_raw[train_idx])
    scaler_all = StandardScaler().fit(X_all_raw[train_idx])

    X_tab_scaled = scaler_tab.transform(X_tab_raw).astype(np.float32)
    X_all_scaled = scaler_all.transform(X_all_raw).astype(np.float32)

    # Aggregate transaction edges + edge features
    tx = net.transactions.copy()
    tx["is_struct"] = ((tx["amount"] >= 0.78 * STRUCTURING_THRESHOLD) & (tx["amount"] < STRUCTURING_THRESHOLD)).astype(float)
    tx["is_high_risk_ch"] = tx["channel"].isin(["WIRE", "CRYPTO_BRIDGE"]).astype(float)
    max_step = max(float(tx["time_step"].max()), 1.0)

    edge_df = tx.groupby(["src_idx", "dst_idx"]).agg(
        total_amount=("amount", "sum"),
        tx_count=("amount", "size"),
        mean_step=("time_step", "mean"),
        struct_frac=("is_struct", "mean"),
        high_risk_ch_frac=("is_high_risk_ch", "mean"),
    ).reset_index()

    src_list = edge_df["src_idx"].values.astype(np.int64)
    dst_list = edge_df["dst_idx"].values.astype(np.int64)
    edge_attr = np.column_stack(
        [
            np.log1p(edge_df["total_amount"].values),
            np.log1p(edge_df["tx_count"].values),
            edge_df["mean_step"].values / max_step,
            edge_df["struct_frac"].values,
            edge_df["high_risk_ch_frac"].values,
            np.ones(len(edge_df), dtype=np.float32),  # forward direction indicator
        ]
    ).astype(np.float32)

    if include_reverse_edges:
        rev_attr = edge_attr.copy()
        rev_attr[:, 5] = 0.0  # reverse direction indicator
        src_full = np.concatenate([src_list, dst_list])
        dst_full = np.concatenate([dst_list, src_list])
        edge_attr_full = np.concatenate([edge_attr, rev_attr], axis=0)
    else:
        src_full, dst_full, edge_attr_full = src_list, dst_list, edge_attr

    # Also add lightweight shared-device / shared-IP affinity edges between accounts
    # (capped per entity to prevent massive household cliques dominating message passing).
    shared_src: list[int] = []
    shared_dst: list[int] = []
    aid_to_idx = dict(zip(accounts_sorted["account_id"], accounts_sorted["account_idx"]))

    for df_ent, col in [(net.account_device_edges, "device_id"), (net.account_ip_edges, "ip_id")]:
        grouped = df_ent.groupby(col)["account_id"].apply(list)
        for members in grouped:
            if 2 <= len(members) <= 12:
                idxs = [int(aid_to_idx[m]) for m in members if m in aid_to_idx]
                for i in range(len(idxs)):
                    for j in range(i + 1, len(idxs)):
                        shared_src.extend([idxs[i], idxs[j]])
                        shared_dst.extend([idxs[j], idxs[i]])

    if shared_src:
        sh_src = np.array(shared_src, dtype=np.int64)
        sh_dst = np.array(shared_dst, dtype=np.int64)
        sh_attr = np.zeros((len(sh_src), edge_attr_full.shape[1]), dtype=np.float32)
        sh_attr[:, 5] = 0.5  # entity-sharing relation indicator
        src_full = np.concatenate([src_full, sh_src])
        dst_full = np.concatenate([dst_full, sh_dst])
        edge_attr_full = np.concatenate([edge_attr_full, sh_attr], axis=0)

    edge_index = torch.tensor(np.vstack([src_full, dst_full]), dtype=torch.long)
    edge_attr_tensor = torch.tensor(edge_attr_full, dtype=torch.float32)

    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data = Data(
        x=torch.tensor(X_all_scaled, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr_tensor,
        y=torch.tensor(y, dtype=torch.long),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

    return GraphDataset(
        data=data,
        feature_df=feature_df,
        tabular_cols=tab_cols,
        graph_cols=graph_cols,
        all_cols=all_cols,
        X_tabular_scaled=X_tab_scaled,
        X_all_scaled=X_all_scaled,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        scaler_tabular=scaler_tab,
        scaler_all=scaler_all,
        account_ids=accounts_sorted["account_id"].tolist(),
    )
