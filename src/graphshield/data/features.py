"""Feature engineering separating account-local tabular features from graph structural features."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .generator import STRUCTURING_THRESHOLD, TransactionNetwork


TABULAR_FEATURE_COLS = [
    "account_age_days",
    "log_avg_balance",
    "kyc_tier",
    "is_business",
    "is_freelance",
    "tx_sent_count",
    "tx_recv_count",
    "tx_total_count",
    "log_total_sent",
    "log_total_recv",
    "amount_mean",
    "amount_std",
    "amount_max",
    "amount_ratio_to_balance",
    "structuring_ratio",
    "night_tx_ratio",
    "weekend_tx_ratio",
    "crypto_wire_ratio",
    "merchant_tx_ratio",
    "active_steps",
    "tx_velocity",
    "sent_recv_amount_ratio",
    "unique_sent_counterparties",
    "unique_recv_counterparties",
]

GRAPH_FEATURE_COLS = [
    "in_degree",
    "out_degree",
    "total_degree",
    "log_in_degree",
    "log_out_degree",
    "degree_balance",
    "reciprocal_edge_ratio",
    "clustering_coeff",
    "pagerank",
    "neighbor_amt_mean",
    "neighbor_amt_max",
    "neighbor_amt_std",
    "two_hop_reach",
    "pass_through_ratio",
    "shared_device_accounts",
    "shared_ip_accounts",
    "uses_emulator_device",
    "uses_vpn_ip",
    "avg_merchant_risk",
    "device_count",
    "ip_count",
]


def build_account_features(net: TransactionNetwork) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Compute leakage-free tabular and graph-structural features for every account.

    Returns:
        (feature_df, tabular_cols, graph_cols) aligned on ``account_idx``.
    """
    acc = net.accounts.sort_values("account_idx").reset_index(drop=True)
    n = len(acc)
    tx = net.transactions

    df = pd.DataFrame(index=np.arange(n))
    df["account_id"] = acc["account_id"].values
    df["account_idx"] = acc["account_idx"].values

    # --- Base profile features ---
    df["account_age_days"] = acc["account_age_days"].values.astype(float)
    df["log_avg_balance"] = np.log1p(acc["avg_balance"].values.astype(float))
    df["kyc_tier"] = acc["kyc_tier"].values.astype(float)
    df["is_business"] = (acc["account_type"] == "BUSINESS").astype(float).values
    df["is_freelance"] = (acc["account_type"] == "FREELANCE").astype(float).values

    # --- Transaction-level local aggregations ---
    tx_work = tx.copy()
    tx_work["is_structuring"] = ((tx_work["amount"] >= 0.78 * STRUCTURING_THRESHOLD) & (tx_work["amount"] < STRUCTURING_THRESHOLD)).astype(float)
    tx_work["is_night"] = tx_work["hour_of_day"].isin([0, 1, 2, 3, 4, 22, 23]).astype(float)
    tx_work["is_crypto_wire"] = tx_work["channel"].isin(["WIRE", "CRYPTO_BRIDGE"]).astype(float)
    tx_work["is_merchant"] = (tx_work["merchant_id"].astype(str) != "").astype(float)

    sent_grp = tx_work.groupby("src_idx")
    recv_grp = tx_work.groupby("dst_idx")

    df["tx_sent_count"] = sent_grp.size().reindex(df.index, fill_value=0).values.astype(float)
    df["tx_recv_count"] = recv_grp.size().reindex(df.index, fill_value=0).values.astype(float)
    df["tx_total_count"] = df["tx_sent_count"] + df["tx_recv_count"]

    total_sent = sent_grp["amount"].sum().reindex(df.index, fill_value=0.0).values
    total_recv = recv_grp["amount"].sum().reindex(df.index, fill_value=0.0).values
    df["log_total_sent"] = np.log1p(total_sent)
    df["log_total_recv"] = np.log1p(total_recv)

    # Combined sent+recv rows for local amount stats
    sent_view = tx_work[["src_idx", "amount", "is_structuring", "is_night", "is_weekend", "is_crypto_wire", "is_merchant", "time_step"]].rename(columns={"src_idx": "account_idx"})
    recv_view = tx_work[["dst_idx", "amount", "is_structuring", "is_night", "is_weekend", "is_crypto_wire", "is_merchant", "time_step"]].rename(columns={"dst_idx": "account_idx"})
    all_view = pd.concat([sent_view, recv_view], ignore_index=True)
    all_grp = all_view.groupby("account_idx")

    df["amount_mean"] = all_grp["amount"].mean().reindex(df.index, fill_value=0.0).values
    df["amount_std"] = all_grp["amount"].std().reindex(df.index, fill_value=0.0).fillna(0.0).values
    df["amount_max"] = all_grp["amount"].max().reindex(df.index, fill_value=0.0).values
    df["amount_ratio_to_balance"] = df["amount_max"] / (acc["avg_balance"].values + 1.0)
    df["structuring_ratio"] = all_grp["is_structuring"].mean().reindex(df.index, fill_value=0.0).values
    df["night_tx_ratio"] = all_grp["is_night"].mean().reindex(df.index, fill_value=0.0).values
    df["weekend_tx_ratio"] = all_grp["is_weekend"].mean().reindex(df.index, fill_value=0.0).values
    df["crypto_wire_ratio"] = all_grp["is_crypto_wire"].mean().reindex(df.index, fill_value=0.0).values
    df["merchant_tx_ratio"] = all_grp["is_merchant"].mean().reindex(df.index, fill_value=0.0).values
    df["active_steps"] = all_grp["time_step"].nunique().reindex(df.index, fill_value=0).values.astype(float)
    df["tx_velocity"] = df["tx_total_count"] / np.maximum(df["active_steps"], 1.0)
    df["sent_recv_amount_ratio"] = (total_sent + 1.0) / (total_recv + 1.0)
    df["unique_sent_counterparties"] = sent_grp["dst_idx"].nunique().reindex(df.index, fill_value=0).values.astype(float)
    df["unique_recv_counterparties"] = recv_grp["src_idx"].nunique().reindex(df.index, fill_value=0).values.astype(float)

    # --- Directed weighted transaction graph features ---
    g_dir = nx.DiGraph()
    g_dir.add_nodes_from(range(n))
    edge_agg = tx_work.groupby(["src_idx", "dst_idx"]).agg(
        weight=("amount", "sum"),
        count=("amount", "size"),
        min_step=("time_step", "min"),
        max_step=("time_step", "max"),
    ).reset_index()
    for row in edge_agg.itertuples(index=False):
        g_dir.add_edge(int(row.src_idx), int(row.dst_idx), weight=float(row.weight), count=int(row.count))

    g_undir = g_dir.to_undirected()

    in_deg = np.array([g_dir.in_degree(i) for i in range(n)], dtype=float)
    out_deg = np.array([g_dir.out_degree(i) for i in range(n)], dtype=float)
    df["in_degree"] = in_deg
    df["out_degree"] = out_deg
    df["total_degree"] = in_deg + out_deg
    df["log_in_degree"] = np.log1p(in_deg)
    df["log_out_degree"] = np.log1p(out_deg)
    df["degree_balance"] = (out_deg - in_deg) / (in_deg + out_deg + 1.0)

    # Reciprocal edges (2-cycles and mutual flows)
    recip = np.zeros(n, dtype=float)
    for u in range(n):
        succs = set(g_dir.successors(u))
        preds = set(g_dir.predecessors(u))
        total_u = len(succs | preds)
        if total_u > 0:
            recip[u] = len(succs & preds) / total_u
    df["reciprocal_edge_ratio"] = recip

    clustering = nx.clustering(g_undir)
    df["clustering_coeff"] = np.array([clustering.get(i, 0.0) for i in range(n)], dtype=float)

    pr = nx.pagerank(g_dir, alpha=0.85, max_iter=100)
    df["pagerank"] = np.array([pr.get(i, 0.0) for i in range(n)], dtype=float) * n

    # Neighbor transaction amount statistics
    node_mean_amt = df["amount_mean"].values
    neigh_mean = np.zeros(n, dtype=float)
    neigh_max = np.zeros(n, dtype=float)
    neigh_std = np.zeros(n, dtype=float)
    two_hop = np.zeros(n, dtype=float)
    for u in range(n):
        nbrs = list(g_undir.neighbors(u))
        if nbrs:
            vals = node_mean_amt[nbrs]
            neigh_mean[u] = float(np.mean(vals))
            neigh_max[u] = float(np.max(vals))
            neigh_std[u] = float(np.std(vals))
            seen = set(nbrs)
            for v in nbrs:
                seen.update(g_undir.neighbors(v))
            seen.discard(u)
            two_hop[u] = float(len(seen))
    df["neighbor_amt_mean"] = neigh_mean
    df["neighbor_amt_max"] = neigh_max
    df["neighbor_amt_std"] = neigh_std
    df["two_hop_reach"] = np.log1p(two_hop)

    # Rapid pass-through ratio: fraction of active steps with BOTH inbound and outbound txs
    in_steps = tx_work.groupby("dst_idx")["time_step"].apply(lambda s: set(s.tolist()))
    out_steps = tx_work.groupby("src_idx")["time_step"].apply(lambda s: set(s.tolist()))
    pass_through = np.zeros(n, dtype=float)
    for u in range(n):
        si = in_steps.get(u, set())
        so = out_steps.get(u, set())
        if si and so:
            near = sum(1 for t in si if (t in so or (t + 1) in so))
            pass_through[u] = near / max(len(si), 1)
    df["pass_through_ratio"] = pass_through

    # --- Entity sharing features (Device, IP, Merchant risk) ---
    dev_map = net.devices.set_index("device_id")["is_emulator"].to_dict()
    ip_map = net.ips.set_index("ip_id")["is_vpn_proxy"].to_dict()
    mer_map = net.merchants.set_index("merchant_id")["risk_score"].to_dict()

    dev_sizes = net.account_device_edges.groupby("device_id")["account_id"].nunique()
    ip_sizes = net.account_ip_edges.groupby("ip_id")["account_id"].nunique()

    ad = net.account_device_edges.copy()
    ad["dev_accounts"] = ad["device_id"].map(dev_sizes)
    ad["is_emulator"] = ad["device_id"].map(dev_map).fillna(0)
    ad_grp = ad.groupby("account_id")

    ai = net.account_ip_edges.copy()
    ai["ip_accounts"] = ai["ip_id"].map(ip_sizes)
    ai["is_vpn"] = ai["ip_id"].map(ip_map).fillna(0)
    ai_grp = ai.groupby("account_id")

    aid_series = acc["account_id"]
    df["shared_device_accounts"] = np.log1p(aid_series.map(ad_grp["dev_accounts"].max()).fillna(1.0).values - 1.0)
    df["shared_ip_accounts"] = np.log1p(aid_series.map(ai_grp["ip_accounts"].max()).fillna(1.0).values - 1.0)
    df["uses_emulator_device"] = aid_series.map(ad_grp["is_emulator"].max()).fillna(0.0).values
    df["uses_vpn_ip"] = aid_series.map(ai_grp["is_vpn"].max()).fillna(0.0).values
    df["device_count"] = aid_series.map(ad_grp["device_id"].nunique()).fillna(0.0).values
    df["ip_count"] = aid_series.map(ai_grp["ip_id"].nunique()).fillna(0.0).values

    tx_mer = tx_work[tx_work["merchant_id"].astype(str) != ""].copy()
    if len(tx_mer) > 0:
        tx_mer["mer_risk"] = tx_mer["merchant_id"].map(mer_map).fillna(0.0)
        mer_grp = tx_mer.groupby("src_idx")["mer_risk"].mean()
        df["avg_merchant_risk"] = mer_grp.reindex(df.index, fill_value=0.0).values
    else:
        df["avg_merchant_risk"] = 0.0

    # Replace any unexpected inf/nan cleanly
    feature_cols = TABULAR_FEATURE_COLS + GRAPH_FEATURE_COLS
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    return df, list(TABULAR_FEATURE_COLS), list(GRAPH_FEATURE_COLS)
