"""Synthetic imbalanced financial transaction network generator with planted fraud rings.

Designed to mirror real-world AML / payment-fraud characteristics:
- Multi-entity schema: Accounts, Devices, IPs, Merchants, Transactions.
- Severe class imbalance (~3-6% fraudulent accounts, ~2-5% fraudulent transactions).
- Realistic fraud typologies:
  1. Smurfing / fan-out -> fan-in rings (structured amounts near reporting threshold).
  2. Circular laundering cycles (A -> B -> C -> D -> A with decaying amounts).
  3. Rapid layering chains (multi-hop pass-throughs within tight time windows).
  4. Shared-device / shared-IP mule clusters coordinating cash-outs.
- Hard negatives: legitimate high-value transfers and legitimate household device/IP sharing
  so tabular-only baselines face realistic overlap while graph topology remains informative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


CHANNELS = ["ACH", "WIRE", "P2P", "CARD", "CRYPTO_BRIDGE"]
COUNTRIES = ["US", "UK", "SG", "DE", "CA", "IN", "AE", "HK"]
ACCOUNT_TYPES = ["PERSONAL", "BUSINESS", "FREELANCE"]
MERCHANT_CATEGORIES = ["RETAIL", "GROCERY", "TRAVEL", "ELECTRONICS", "GAMING", "CRYPTO", "UTILITIES"]
STRUCTURING_THRESHOLD = 10000.0


@dataclass
class TransactionNetwork:
    """Container holding all entity and transaction tables of the financial network."""

    accounts: pd.DataFrame
    devices: pd.DataFrame
    ips: pd.DataFrame
    merchants: pd.DataFrame
    transactions: pd.DataFrame
    account_device_edges: pd.DataFrame
    account_ip_edges: pd.DataFrame


def generate_transaction_network(
    n_accounts: int = 3000,
    n_devices: int = 1200,
    n_ips: int = 1000,
    n_merchants: int = 180,
    n_legit_txs: int = 16000,
    n_smurfing_rings: int = 12,
    n_cycle_rings: int = 10,
    n_layering_chains: int = 10,
    n_device_mule_clusters: int = 10,
    time_steps: int = 24,
    seed: int = 42,
) -> TransactionNetwork:
    """Generate a realistic multi-entity financial transaction network with planted fraud rings."""
    rng = np.random.default_rng(seed)

    # --- Entities ---
    account_ids = [f"ACC_{i:05d}" for i in range(n_accounts)]
    device_ids = [f"DEV_{i:05d}" for i in range(n_devices)]
    ip_ids = [f"IP_{i:05d}" for i in range(n_ips)]
    merchant_ids = [f"MER_{i:04d}" for i in range(n_merchants)]

    account_types = rng.choice(ACCOUNT_TYPES, size=n_accounts, p=[0.72, 0.18, 0.10])
    kyc_tiers = rng.choice([1, 2, 3], size=n_accounts, p=[0.22, 0.53, 0.25])
    account_age = np.clip(rng.gamma(shape=2.6, scale=190.0, size=n_accounts), 10, 2400).round(0)
    avg_balance = np.clip(np.exp(rng.normal(8.6, 1.35, size=n_accounts)), 250, 500000).round(2)
    home_country = rng.choice(COUNTRIES, size=n_accounts, p=[0.35, 0.14, 0.10, 0.10, 0.10, 0.11, 0.05, 0.05])

    accounts = pd.DataFrame(
        {
            "account_id": account_ids,
            "account_idx": np.arange(n_accounts, dtype=np.int64),
            "account_type": account_types,
            "kyc_tier": kyc_tiers,
            "account_age_days": account_age,
            "avg_balance": avg_balance,
            "home_country": home_country,
            "is_fraud": np.zeros(n_accounts, dtype=np.int64),
            "fraud_pattern": ["NONE"] * n_accounts,
            "ring_id": [""] * n_accounts,
        }
    )

    devices = pd.DataFrame(
        {
            "device_id": device_ids,
            "os_type": rng.choice(["iOS", "Android", "Windows", "macOS", "Linux"], size=n_devices, p=[0.32, 0.34, 0.20, 0.11, 0.03]),
            "is_emulator": rng.choice([0, 1], size=n_devices, p=[0.95, 0.05]),
        }
    )

    ips = pd.DataFrame(
        {
            "ip_id": ip_ids,
            "country": rng.choice(COUNTRIES, size=n_ips, p=[0.33, 0.13, 0.10, 0.10, 0.10, 0.11, 0.07, 0.06]),
            "is_vpn_proxy": rng.choice([0, 1], size=n_ips, p=[0.88, 0.12]),
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "category": rng.choice(MERCHANT_CATEGORIES, size=n_merchants, p=[0.24, 0.18, 0.14, 0.16, 0.10, 0.08, 0.10]),
            "risk_score": np.clip(rng.beta(2.0, 5.0, size=n_merchants), 0.02, 0.98).round(4),
        }
    )

    # --- Base device & IP assignments (includes realistic household sharing hard negatives) ---
    acc_dev_rows: list[tuple[str, str]] = []
    acc_ip_rows: list[tuple[str, str]] = []

    household_devices = rng.choice(device_ids, size=max(1, n_devices // 6), replace=False)
    household_ips = rng.choice(ip_ids, size=max(1, n_ips // 6), replace=False)

    for i, aid in enumerate(account_ids):
        if rng.random() < 0.18:
            dev = str(rng.choice(household_devices))
        else:
            dev = device_ids[i % n_devices]
        acc_dev_rows.append((aid, dev))
        if rng.random() < 0.12:
            acc_dev_rows.append((aid, str(rng.choice(device_ids))))

        if rng.random() < 0.22:
            ip = str(rng.choice(household_ips))
        else:
            ip = ip_ids[i % n_ips]
        acc_ip_rows.append((aid, ip))
        if rng.random() < 0.18:
            acc_ip_rows.append((aid, str(rng.choice(ip_ids))))

    # --- Legitimate transactions ---
    # Heavy-tailed hub preference mimics payroll/business/active retail accounts.
    pop_weights = np.clip(rng.lognormal(mean=0.0, sigma=0.75, size=n_accounts), 0.2, 15.0)
    pop_probs = pop_weights / pop_weights.sum()

    tx_records: list[dict[str, Any]] = []
    tx_counter = 0

    def add_tx(
        src: int,
        dst: int,
        amount: float,
        step: int,
        channel: str,
        is_fraud: int,
        pattern: str,
        ring_id: str,
        merchant_id: str = "",
        device_id: str = "",
        ip_id: str = "",
        hour_of_day: int | None = None,
    ) -> None:
        nonlocal tx_counter
        tx_counter += 1
        hr = int(hour_of_day) if hour_of_day is not None else int(rng.integers(0, 24))
        is_weekend = int(step % 7 in (5, 6))
        tx_records.append(
            {
                "tx_id": f"TX_{tx_counter:06d}",
                "src_idx": int(src),
                "dst_idx": int(dst),
                "src_account": account_ids[src],
                "dst_account": account_ids[dst],
                "amount": round(float(max(1.5, amount)), 2),
                "time_step": int(step),
                "hour_of_day": hr,
                "is_weekend": is_weekend,
                "channel": channel,
                "merchant_id": merchant_id,
                "device_id": device_id,
                "ip_id": ip_id,
                "is_fraud": int(is_fraud),
                "fraud_pattern": pattern,
                "ring_id": ring_id,
            }
        )

    # Pre-map primary device/ip per account for convenience
    primary_dev = {aid: dev for aid, dev in reversed(acc_dev_rows)}
    primary_ip = {aid: ip for aid, ip in reversed(acc_ip_rows)}

    srcs = rng.choice(n_accounts, size=n_legit_txs, p=pop_probs)
    dsts = rng.choice(n_accounts, size=n_legit_txs, p=pop_probs)
    legit_steps = rng.integers(0, time_steps, size=n_legit_txs)
    legit_channels = rng.choice(CHANNELS, size=n_legit_txs, p=[0.30, 0.08, 0.34, 0.25, 0.03])

    hour_weights = np.array(
        [1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 8, 7, 7, 7, 6, 6, 5, 5, 4, 3, 2, 2, 1],
        dtype=float,
    )
    hour_probs = hour_weights / hour_weights.sum()
    legit_hours = rng.choice(np.arange(24), size=n_legit_txs, p=hour_probs)

    for i in range(n_legit_txs):
        s = int(srcs[i])
        d = int(dsts[i])
        if s == d:
            d = (d + 1) % n_accounts
        # Occasional legitimate high-value transfers act as hard negatives
        if rng.random() < 0.04:
            amt = float(rng.uniform(7500.0, 14500.0))
        else:
            amt = float(np.clip(np.exp(rng.normal(6.3, 1.35)), 12.0, 18000.0))
        ch = str(legit_channels[i])
        mer = str(rng.choice(merchant_ids)) if ch == "CARD" else ""
        # Slight daytime bias for legitimate traffic
        hr = int(legit_hours[i])
        add_tx(
            src=s,
            dst=d,
            amount=amt,
            step=int(legit_steps[i]),
            channel=ch,
            is_fraud=0,
            pattern="NONE",
            ring_id="",
            merchant_id=mer,
            device_id=primary_dev[account_ids[s]],
            ip_id=primary_ip[account_ids[s]],
            hour_of_day=hr,
        )

    # Add a few legitimate closed loops (roommates/business reimbursements) as hard negatives
    for _ in range(18):
        tri = rng.choice(n_accounts, size=3, replace=False)
        t0 = int(rng.integers(0, max(1, time_steps - 4)))
        for k in range(3):
            add_tx(
                src=int(tri[k]),
                dst=int(tri[(k + 1) % 3]),
                amount=float(rng.uniform(180.0, 1600.0)),
                step=min(time_steps - 1, t0 + k),
                channel="P2P",
                is_fraud=0,
                pattern="NONE",
                ring_id="",
                device_id=primary_dev[account_ids[int(tri[k])]],
                ip_id=primary_ip[account_ids[int(tri[k])]],
            )

    # --- Planted Fraud Rings (disjoint pools so each account has one canonical pattern) ---
    used_fraud: set[int] = set()

    def sample_clean_accounts(k: int) -> list[int]:
        chosen: list[int] = []
        while len(chosen) < k:
            cand = int(rng.integers(0, n_accounts))
            if cand not in used_fraud and cand not in chosen:
                chosen.append(cand)
        used_fraud.update(chosen)
        return chosen

    def mark_fraud(acc_indices: list[int], pattern: str, ring_id: str) -> None:
        for idx in acc_indices:
            accounts.at[idx, "is_fraud"] = 1
            accounts.at[idx, "fraud_pattern"] = pattern
            accounts.at[idx, "ring_id"] = ring_id
            # Subtle realistic profile overlap: only moderate downward age/KYC shift
            if rng.random() < 0.55:
                accounts.at[idx, "account_age_days"] = float(rng.uniform(8, 120))
            if rng.random() < 0.45:
                accounts.at[idx, "kyc_tier"] = 1

    # 1. Smurfing / Fan-out -> Fan-in rings
    for r in range(n_smurfing_rings):
        ring_id = f"RING_SMURF_{r:03d}"
        n_mules = int(rng.integers(4, 7))
        members = sample_clean_accounts(n_mules + 2)
        origin, collector, mules = members[0], members[1], members[2:]
        mark_fraud(members, "SMURFING", ring_id)
        t0 = int(rng.integers(0, max(1, time_steps - 3)))
        shared_ip = str(rng.choice(ip_ids))
        for m in mules:
            amt = float(rng.uniform(8200.0, 9850.0)) if rng.random() < 0.72 else float(rng.uniform(2400.0, 6200.0))
            ch = str(rng.choice(["ACH", "WIRE", "P2P", "CRYPTO_BRIDGE"], p=[0.30, 0.25, 0.25, 0.20]))
            hr = int(rng.choice([0, 1, 2, 3, 22, 23, 10, 14]))
            add_tx(origin, m, amt, t0, ch, 1, "SMURFING", ring_id, device_id=primary_dev[account_ids[origin]], ip_id=shared_ip, hour_of_day=hr)
            fee = float(rng.uniform(0.02, 0.08))
            add_tx(m, collector, amt * (1.0 - fee), min(time_steps - 1, t0 + 1), ch, 1, "SMURFING", ring_id, device_id=primary_dev[account_ids[m]], ip_id=shared_ip, hour_of_day=(hr + 2) % 24)
            if rng.random() < 0.60:
                acc_ip_rows.append((account_ids[m], shared_ip))

    # 2. Circular Laundering Cycles
    for r in range(n_cycle_rings):
        ring_id = f"RING_CYCLE_{r:03d}"
        cycle_len = int(rng.integers(3, 6))
        members = sample_clean_accounts(cycle_len)
        mark_fraud(members, "CYCLE", ring_id)
        t0 = int(rng.integers(0, max(1, time_steps - cycle_len - 1)))
        amt = float(rng.uniform(3500.0, 14000.0))
        shared_dev = str(rng.choice(device_ids))
        for k in range(cycle_len):
            src = members[k]
            dst = members[(k + 1) % cycle_len]
            amt *= float(rng.uniform(0.91, 0.97))
            ch = str(rng.choice(["WIRE", "ACH", "CRYPTO_BRIDGE"], p=[0.40, 0.30, 0.30]))
            add_tx(src, dst, amt, min(time_steps - 1, t0 + k // 2), ch, 1, "CYCLE", ring_id, device_id=shared_dev if rng.random() < 0.55 else primary_dev[account_ids[src]], ip_id=primary_ip[account_ids[src]], hour_of_day=int(rng.integers(0, 24)))
        # Extra cross-cycle hop to strengthen ring density
        if cycle_len >= 4:
            add_tx(members[0], members[2], amt * 0.45, min(time_steps - 1, t0 + 1), "P2P", 1, "CYCLE", ring_id, device_id=shared_dev, ip_id=primary_ip[account_ids[members[0]]])

    # 3. Rapid Layering Chains
    for r in range(n_layering_chains):
        ring_id = f"RING_LAYER_{r:03d}"
        chain_len = int(rng.integers(4, 7))
        members = sample_clean_accounts(chain_len)
        mark_fraud(members, "LAYERING", ring_id)
        t0 = int(rng.integers(0, max(1, time_steps - 3)))
        amt = float(rng.uniform(5000.0, 16500.0))
        shared_ip = str(rng.choice(ip_ids))
        for k in range(chain_len - 1):
            src, dst = members[k], members[k + 1]
            amt *= float(rng.uniform(0.92, 0.98))
            step = min(time_steps - 1, t0 + (1 if k >= chain_len // 2 else 0))
            ch = str(rng.choice(["WIRE", "CRYPTO_BRIDGE", "ACH"], p=[0.42, 0.35, 0.23]))
            add_tx(src, dst, amt, step, ch, 1, "LAYERING", ring_id, device_id=primary_dev[account_ids[src]], ip_id=shared_ip if rng.random() < 0.65 else primary_ip[account_ids[src]], hour_of_day=int(rng.choice([1, 2, 3, 4, 23, 15])))
            if rng.random() < 0.50:
                acc_ip_rows.append((account_ids[src], shared_ip))

    # 4. Shared-Device / Shared-IP Mule Clusters
    for r in range(n_device_mule_clusters):
        ring_id = f"RING_MULE_{r:03d}"
        cluster_sz = int(rng.integers(4, 7))
        members = sample_clean_accounts(cluster_sz)
        mark_fraud(members, "MULE_CLUSTER", ring_id)
        shared_dev = str(rng.choice(device_ids))
        shared_ip = str(rng.choice(ip_ids))
        # Flag device/ip higher-risk characteristics realistically
        dev_idx = int(shared_dev.split("_")[1])
        ip_idx = int(shared_ip.split("_")[1])
        if rng.random() < 0.60:
            devices.at[dev_idx, "is_emulator"] = 1
        if rng.random() < 0.65:
            ips.at[ip_idx, "is_vpn_proxy"] = 1

        t0 = int(rng.integers(0, max(1, time_steps - 3)))
        hub = members[0]
        high_risk_merchants = merchants.sort_values("risk_score", ascending=False)["merchant_id"].head(25).tolist()
        for m in members:
            acc_dev_rows.append((account_ids[m], shared_dev))
            acc_ip_rows.append((account_ids[m], shared_ip))
            if m != hub:
                amt = float(rng.uniform(1800.0, 9200.0))
                add_tx(m, hub, amt, t0, str(rng.choice(["P2P", "ACH"])), 1, "MULE_CLUSTER", ring_id, device_id=shared_dev, ip_id=shared_ip, hour_of_day=int(rng.choice([0, 1, 2, 23, 11])))
            # Cash-out via high-risk merchant
            dst_random = int(rng.integers(0, n_accounts))
            if dst_random == m:
                dst_random = (dst_random + 1) % n_accounts
            add_tx(m, dst_random, float(rng.uniform(1200.0, 5800.0)), min(time_steps - 1, t0 + 1), "CARD", 1, "MULE_CLUSTER", ring_id, merchant_id=str(rng.choice(high_risk_merchants)), device_id=shared_dev, ip_id=shared_ip, hour_of_day=int(rng.choice([0, 1, 2, 3, 22, 23])))

    transactions = pd.DataFrame(tx_records)
    transactions = transactions.sort_values(["time_step", "hour_of_day", "tx_id"]).reset_index(drop=True)

    account_device_edges = pd.DataFrame(acc_dev_rows, columns=["account_id", "device_id"]).drop_duplicates().reset_index(drop=True)
    account_ip_edges = pd.DataFrame(acc_ip_rows, columns=["account_id", "ip_id"]).drop_duplicates().reset_index(drop=True)

    return TransactionNetwork(
        accounts=accounts,
        devices=devices,
        ips=ips,
        merchants=merchants,
        transactions=transactions,
        account_device_edges=account_device_edges,
        account_ip_edges=account_ip_edges,
    )
