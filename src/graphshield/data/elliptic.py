"""Real-world Elliptic Bitcoin transaction dataset loader & graph feature engineering.

Dataset:
    Weber et al., "Anti-Money Laundering in Bitcoin: Experimenting with Graph
    Convolutional Networks for Financial Forensics" (arXiv:1908.02591).
    Official PyG mirror: https://data.pyg.org/datasets/elliptic
    - 203,769 Bitcoin transaction nodes across 49 discrete time steps.
    - 234,355 directed payment-flow edges.
    - 165 anonymized node features: 93 local transaction features (cols 0..92)
      and 72 one-hop aggregated neighborhood features (cols 93..164).
    - Labels: 0 = licit (42,019), 1 = illicit (4,545), 2 = unknown (157,205).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data


LOCAL_FEATURE_DIM = 93
TOTAL_ELLIPTIC_FEATURE_DIM = 165

ENGINEERED_GRAPH_FEATURE_NAMES = [
    "in_degree",
    "out_degree",
    "total_degree",
    "log_in_degree",
    "log_out_degree",
    "log_total_degree",
    "degree_balance",
    "is_source_only",
    "is_sink_only",
    "pagerank_norm",
    "rev_pagerank_norm",
    "clustering_coeff",
    "neighbor_in_deg_mean",
    "neighbor_out_deg_mean",
    "neighbor_deg_max",
    "self_local_l2",
    "neighbor_local_l2_mean",
    "neighbor_local_l2_std",
    "step_tx_volume_log",
    "rel_degree_in_step",
]


@dataclass
class EllipticGraphDataset:
    """Bundled Elliptic Bitcoin dataset with feature blocks and temporal split masks."""

    data: Data
    tx_ids: np.ndarray
    time_steps: np.ndarray          # int64 in [1..49]
    y: np.ndarray                   # int64: 0=licit, 1=illicit, -1=unknown
    X_local: np.ndarray             # (N, 93) raw tx-local features
    X_agg: np.ndarray               # (N, 72) Elliptic 1-hop aggregated features
    X_elliptic: np.ndarray          # (N, 165) local + agg
    X_eng_graph: np.ndarray         # (N, 20) GraphShield engineered structural features
    X_local_plus_eng: np.ndarray    # (N, 113) local + engineered graph features
    X_full: np.ndarray              # (N, 185) all Elliptic + engineered graph features
    engineered_feature_names: list[str]
    train_idx: np.ndarray           # labeled nodes in [1..train_max_step]
    val_idx: np.ndarray             # labeled nodes in (train_max_step..val_max_step]
    test_idx: np.ndarray            # labeled nodes in (val_max_step..49]


def ensure_elliptic_raw_files(root: str | Path = "data/raw/elliptic") -> Path:
    """Ensure raw Elliptic CSV files exist locally, downloading from PyG mirror if needed."""
    root_path = Path(root)
    raw_dir = root_path / "raw"
    needed = [
        raw_dir / "elliptic_txs_features.csv",
        raw_dir / "elliptic_txs_edgelist.csv",
        raw_dir / "elliptic_txs_classes.csv",
    ]
    if all(p.exists() for p in needed):
        return raw_dir

    # Trigger official PyG mirror download (https://data.pyg.org/datasets/elliptic)
    from torch_geometric.datasets import EllipticBitcoinDataset

    EllipticBitcoinDataset(root=str(root_path))
    if not all(p.exists() for p in needed):
        raise FileNotFoundError(
            f"Elliptic raw CSVs not found under {raw_dir}. "
            "Download from https://www.kaggle.com/datasets/ellipticco/elliptic-data-set "
            "or run with internet access to fetch via PyG."
        )
    return raw_dir


def _fast_pagerank(
    src: np.ndarray,
    dst: np.ndarray,
    n_nodes: int,
    alpha: float = 0.85,
    n_iter: int = 25,
) -> np.ndarray:
    """Vectorized sparse power-iteration PageRank normalized by mean=1.0."""
    out_deg = np.bincount(src, minlength=n_nodes).astype(np.float64)
    inv_out = np.where(out_deg > 0, 1.0 / np.maximum(out_deg, 1.0), 0.0)
    # Transition matrix M[dst, src] = 1 / out_deg[src]
    M = sp.csr_matrix((inv_out[src], (dst, src)), shape=(n_nodes, n_nodes))
    dangling = (out_deg == 0).astype(np.float64)

    pr = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
    teleport = (1.0 - alpha) / n_nodes
    for _ in range(n_iter):
        dangling_sum = float(np.dot(pr, dangling))
        pr = teleport + alpha * (M.dot(pr) + dangling_sum / n_nodes)
    return (pr * n_nodes).astype(np.float32)


def compute_elliptic_graph_features(
    X_local: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    time_steps: np.ndarray,
) -> np.ndarray:
    """Compute 20 fast vectorized structural graph features on the Elliptic DAG."""
    n = len(time_steps)
    src = edge_src.astype(np.int64)
    dst = edge_dst.astype(np.int64)

    in_deg = np.bincount(dst, minlength=n).astype(np.float32)
    out_deg = np.bincount(src, minlength=n).astype(np.float32)
    tot_deg = in_deg + out_deg
    log_in = np.log1p(in_deg)
    log_out = np.log1p(out_deg)
    log_tot = np.log1p(tot_deg)
    deg_bal = (out_deg - in_deg) / (tot_deg + 1.0)
    is_src_only = ((out_deg > 0) & (in_deg == 0)).astype(np.float32)
    is_sink_only = ((in_deg > 0) & (out_deg == 0)).astype(np.float32)

    pr_fwd = _fast_pagerank(src, dst, n_nodes=n, alpha=0.85, n_iter=25)
    pr_rev = _fast_pagerank(dst, src, n_nodes=n, alpha=0.85, n_iter=25)

    # Undirected adjacency (symmetric, binary, zero diagonal) for neighborhood stats & clustering
    u_src = np.concatenate([src, dst])
    u_dst = np.concatenate([dst, src])
    ones = np.ones(len(u_src), dtype=np.float32)
    A = sp.coo_matrix((ones, (u_src, u_dst)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    A.setdiag(0.0)
    A.eliminate_zeros()

    u_deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    # Sparse triangle count per node: diag(A^3) / 2 = 0.5 * sum((A @ A) * A, axis=1)
    # Guarded for very large graphs: Elliptic has ~234k edges so A @ A is fast (~0.4s).
    if len(src) <= 600_000:
        tri = np.asarray((A @ A).multiply(A).sum(axis=1)).ravel().astype(np.float32) / 2.0
    else:
        tri = np.zeros(n, dtype=np.float32)
    denom_c = u_deg * (u_deg - 1.0) / 2.0
    clustering = np.where(denom_c > 0, np.clip(tri / np.maximum(denom_c, 1.0), 0.0, 1.0), 0.0).astype(np.float32)

    # Neighbor degree statistics (mean & max via sparse matrix)
    inv_udeg = np.where(u_deg > 0, 1.0 / np.maximum(u_deg, 1.0), 0.0).astype(np.float32)
    neigh_in_mean = (A.dot(in_deg) * inv_udeg).astype(np.float32)
    neigh_out_mean = (A.dot(out_deg) * inv_udeg).astype(np.float32)

    # Neighbor max degree via NumPy maximum.at
    neigh_deg_max = np.zeros(n, dtype=np.float32)
    np.maximum.at(neigh_deg_max, u_src, tot_deg[u_dst])

    # Local feature energy / dispersion compared with neighborhood
    self_l2 = np.linalg.norm(X_local, axis=1).astype(np.float32)
    neigh_l2_mean = (A.dot(self_l2) * inv_udeg).astype(np.float32)
    neigh_l2_sq_mean = (A.dot(self_l2 ** 2) * inv_udeg).astype(np.float32)
    neigh_l2_var = np.maximum(neigh_l2_sq_mean - neigh_l2_mean ** 2, 0.0)
    neigh_l2_std = np.sqrt(neigh_l2_var).astype(np.float32)

    # Time-step transaction volume context (macro network activity)
    step_counts = np.bincount(time_steps, minlength=int(time_steps.max()) + 1).astype(np.float32)
    step_vol_log = np.log1p(step_counts[time_steps]).astype(np.float32)

    step_deg_sum = np.bincount(time_steps, weights=tot_deg, minlength=len(step_counts)).astype(np.float32)
    step_deg_avg = np.where(step_counts > 0, step_deg_sum / np.maximum(step_counts, 1.0), 1.0)
    rel_deg_step = (tot_deg / np.maximum(step_deg_avg[time_steps], 1e-6)).astype(np.float32)

    feats = np.column_stack(
        [
            in_deg,
            out_deg,
            tot_deg,
            log_in,
            log_out,
            log_tot,
            deg_bal,
            is_src_only,
            is_sink_only,
            pr_fwd,
            pr_rev,
            clustering,
            neigh_in_mean,
            neigh_out_mean,
            neigh_deg_max,
            self_l2,
            neigh_l2_mean,
            neigh_l2_std,
            step_vol_log,
            rel_deg_step,
        ]
    ).astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


def load_elliptic_graph_dataset(
    root: str | Path = "data/raw/elliptic",
    train_max_step: int = 30,
    val_max_step: int = 34,
    include_reverse_edges: bool = True,
) -> EllipticGraphDataset:
    """Load real Elliptic Bitcoin dataset, engineer graph features, and build temporal splits.

    Default split follows the standard leak-free Elliptic temporal protocol:
      - Train: time steps 1..30 (labeled only)
      - Val:   time steps 31..34 (labeled only, used for early stopping & threshold tuning)
      - Test:  time steps 35..49 (future unseen transactions, including t~43 concept drift)
    """
    raw_dir = ensure_elliptic_raw_files(root)
    feat_df = pd.read_csv(raw_dir / "elliptic_txs_features.csv", header=None)
    edge_df = pd.read_csv(raw_dir / "elliptic_txs_edgelist.csv")
    class_df = pd.read_csv(raw_dir / "elliptic_txs_classes.csv")

    tx_ids = feat_df.iloc[:, 0].values.astype(np.int64)
    time_steps = feat_df.iloc[:, 1].values.astype(np.int64)
    X_elliptic = feat_df.iloc[:, 2:].values.astype(np.float32)
    X_local = X_elliptic[:, :LOCAL_FEATURE_DIM]
    X_agg = X_elliptic[:, LOCAL_FEATURE_DIM:]

    # Map classes strictly aligned to tx_ids order
    class_map = {"1": 1, "2": 0, "unknown": -1}
    cls_lookup = dict(zip(class_df["txId"].values, class_df["class"].astype(str).map(class_map).values))
    y = np.array([cls_lookup.get(tid, -1) for tid in tx_ids], dtype=np.int64)

    id_to_idx = {tid: idx for idx, tid in enumerate(tx_ids)}
    src_s = edge_df["txId1"].map(id_to_idx)
    dst_s = edge_df["txId2"].map(id_to_idx)
    valid = src_s.notna() & dst_s.notna()
    edge_src = src_s[valid].astype(np.int64).values
    edge_dst = dst_s[valid].astype(np.int64).values

    # Compute 20 structural graph features (uses only topology + local tx attributes, zero labels!)
    X_eng = compute_elliptic_graph_features(X_local, edge_src, edge_dst, time_steps)
    X_local_plus_eng = np.hstack([X_local, X_eng]).astype(np.float32)
    X_full = np.hstack([X_elliptic, X_eng]).astype(np.float32)

    known = y >= 0
    train_idx = np.where(known & (time_steps <= train_max_step))[0]
    val_idx = np.where(known & (time_steps > train_max_step) & (time_steps <= val_max_step))[0]
    test_idx = np.where(known & (time_steps > val_max_step))[0]

    # Fit scaler strictly on training nodes for GNN stability
    scaler = StandardScaler().fit(X_full[train_idx])
    X_full_scaled = np.clip(scaler.transform(X_full), -10.0, 10.0).astype(np.float32)

    if include_reverse_edges:
        src_all = np.concatenate([edge_src, edge_dst])
        dst_all = np.concatenate([edge_dst, edge_src])
    else:
        src_all, dst_all = edge_src, edge_dst

    edge_index = torch.tensor(np.vstack([src_all, dst_all]), dtype=torch.long)
    n_nodes = len(tx_ids)

    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data = Data(
        x=torch.tensor(X_full_scaled, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(np.where(y >= 0, y, 0), dtype=torch.long),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

    return EllipticGraphDataset(
        data=data,
        tx_ids=tx_ids,
        time_steps=time_steps,
        y=y,
        X_local=X_local,
        X_agg=X_agg,
        X_elliptic=X_elliptic,
        X_eng_graph=X_eng,
        X_local_plus_eng=X_local_plus_eng,
        X_full=X_full,
        engineered_feature_names=list(ENGINEERED_GRAPH_FEATURE_NAMES),
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )


def make_random_stratified_split(
    y: np.ndarray,
    train_ratio: float = 0.65,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a stratified random split over labeled nodes (for generalization gap vs. temporal)."""
    labeled = np.where(y >= 0)[0]
    y_lab = y[labeled]
    test_ratio = max(0.05, 1.0 - train_ratio - val_ratio)
    tr, tmp = train_test_split(labeled, train_size=train_ratio, stratify=y_lab, random_state=seed)
    rel_val = val_ratio / (val_ratio + test_ratio)
    va, te = train_test_split(tmp, train_size=rel_val, stratify=y[tmp], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)
