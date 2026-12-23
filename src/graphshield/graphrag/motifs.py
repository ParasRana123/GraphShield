"""Structural fraud motif detection on extracted account subgraphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from graphshield.data.generator import STRUCTURING_THRESHOLD
from graphshield.kg.memory_store import MemoryKnowledgeGraph


@dataclass
class MotifFinding:
    """Detected structural anomaly backed by exact graph node and transaction citations."""

    motif_type: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    score: float
    summary: str
    citations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_fraud_motifs(
    kg: MemoryKnowledgeGraph,
    account_id: str,
    subgraph: nx.DiGraph,
) -> list[MotifFinding]:
    """Identify laundering cycles, smurfing, layering, shared infrastructure, and risky peers."""
    findings: list[MotifFinding] = []
    acct_txs = kg.get_account_transactions(account_id)

    # 1. Circular laundering cycles involving the target account (length 2..5)
    tx_sub = nx.DiGraph()
    for u, v, data in subgraph.edges(data=True):
        if data.get("rel_type") == "SENT_TO":
            tx_sub.add_edge(u, v, tx_id=data.get("tx_id", ""), amount=float(data.get("total_amount", data.get("amount", 0.0))))

    cycles: list[list[str]] = []
    if account_id in tx_sub:
        for cyc in nx.simple_cycles(tx_sub, length_bound=5):
            if account_id in cyc and len(cyc) >= 2:
                cycles.append(cyc)
            if len(cycles) >= 8:
                break

    if cycles:
        sample = cycles[0]
        score = min(1.0, 0.55 + 0.15 * len(cycles))
        citations = sorted({n for c in cycles[:4] for n in c})
        findings.append(
            MotifFinding(
                motif_type="CIRCULAR_LAUNDERING_CYCLE",
                severity="CRITICAL" if len(cycles) >= 2 or len(sample) >= 3 else "HIGH",
                score=round(score, 4),
                summary=(
                    f"Detected {len(cycles)} directed cycle(s) returning funds to {account_id} "
                    f"(e.g., {' -> '.join(sample + [sample[0]])})."
                ),
                citations=citations,
                metadata={"cycle_count": len(cycles), "sample_cycle": sample},
            )
        )

    # 2. Structuring / smurfing transactions just below reporting threshold
    struct_txs = [
        t for t in acct_txs
        if 0.78 * STRUCTURING_THRESHOLD <= float(t.get("amount", 0.0)) < STRUCTURING_THRESHOLD
    ]
    if len(struct_txs) >= 2:
        total_amt = sum(float(t["amount"]) for t in struct_txs)
        cites = [str(t["tx_id"]) for t in struct_txs[:6]]
        score = min(1.0, 0.45 + 0.12 * len(struct_txs))
        findings.append(
            MotifFinding(
                motif_type="STRUCTURING_SMURFING",
                severity="CRITICAL" if len(struct_txs) >= 4 else "HIGH",
                score=round(score, 4),
                summary=(
                    f"Observed {len(struct_txs)} transactions structured just below the "
                    f"${STRUCTURING_THRESHOLD:,.0f} reporting threshold totaling ${total_amt:,.2f}."
                ),
                citations=cites,
                metadata={"count": len(struct_txs), "total_amount": round(total_amt, 2)},
            )
        )

    # 3. Rapid pass-through / layering behavior
    inbound = [t for t in acct_txs if t.get("dst_account") == account_id]
    outbound = [t for t in acct_txs if t.get("src_account") == account_id]
    rapid_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for tin in inbound:
        for tout in outbound:
            dt = int(tout["time_step"]) - int(tin["time_step"])
            if 0 <= dt <= 1:
                ratio = float(tout["amount"]) / max(float(tin["amount"]), 1.0)
                if 0.75 <= ratio <= 1.05:
                    rapid_pairs.append((tin, tout))
    if rapid_pairs:
        cites = sorted({str(p[0]["tx_id"]) for p in rapid_pairs[:4]} | {str(p[1]["tx_id"]) for p in rapid_pairs[:4]})
        score = min(1.0, 0.38 + 0.14 * len(rapid_pairs))
        findings.append(
            MotifFinding(
                motif_type="RAPID_LAYERING_PASS_THROUGH",
                severity="HIGH" if len(rapid_pairs) >= 2 else "MEDIUM",
                score=round(score, 4),
                summary=(
                    f"Identified {len(rapid_pairs)} rapid pass-through pair(s) forwarding 75%-105% "
                    f"of inbound funds within 1 time step."
                ),
                citations=cites,
                metadata={"pair_count": len(rapid_pairs)},
            )
        )

    # 4. Shared Device clusters (emulator flags elevate severity)
    shared_devs = kg.get_shared_entity_peers(account_id, rel_type="USES_DEVICE")
    for item in shared_devs[:2]:
        peers = item["peers"]
        is_emu = int(item.get("is_emulator", 0)) == 1
        if len(peers) >= 2 or is_emu:
            score = min(1.0, 0.30 + 0.10 * len(peers) + (0.28 if is_emu else 0.0))
            sev = "CRITICAL" if (is_emu and len(peers) >= 3) else ("HIGH" if len(peers) >= 4 or is_emu else "MEDIUM")
            findings.append(
                MotifFinding(
                    motif_type="SHARED_DEVICE_CLUSTER",
                    severity=sev,
                    score=round(score, 4),
                    summary=(
                        f"Device {item['entity_id']} ({'EMULATOR' if is_emu else item.get('os_type', 'Unknown')}) "
                        f"is shared with {len(peers)} other account(s)."
                    ),
                    citations=[str(item["entity_id"])] + peers[:5],
                    metadata={"device_id": item["entity_id"], "is_emulator": is_emu, "peer_count": len(peers)},
                )
            )

    # 5. Shared IP clusters (VPN/proxy flags elevate severity)
    shared_ips = kg.get_shared_entity_peers(account_id, rel_type="USES_IP")
    for item in shared_ips[:2]:
        peers = item["peers"]
        is_vpn = int(item.get("is_vpn_proxy", 0)) == 1
        if len(peers) >= 3 or (is_vpn and len(peers) >= 1):
            score = min(1.0, 0.25 + 0.08 * len(peers) + (0.22 if is_vpn else 0.0))
            sev = "HIGH" if (is_vpn and len(peers) >= 3) else "MEDIUM"
            findings.append(
                MotifFinding(
                    motif_type="SHARED_IP_INFRASTRUCTURE",
                    severity=sev,
                    score=round(score, 4),
                    summary=(
                        f"IP {item['entity_id']} ({'VPN/PROXY' if is_vpn else 'Standard'}, {item.get('country', 'UNK')}) "
                        f"is shared with {len(peers)} other account(s)."
                    ),
                    citations=[str(item["entity_id"])] + peers[:5],
                    metadata={"ip_id": item["entity_id"], "is_vpn_proxy": is_vpn, "peer_count": len(peers)},
                )
            )

    # 6. High-risk neighbor counterparties in subgraph
    risky_peers = [
        (n, float(d.get("risk_score", 0.0)))
        for n, d in subgraph.nodes(data=True)
        if n != account_id and d.get("node_type") == "Account" and float(d.get("risk_score", 0.0)) >= 0.55
    ]
    risky_peers.sort(key=lambda x: x[1], reverse=True)
    if risky_peers:
        top_peers = risky_peers[:6]
        avg_risk = sum(r for _, r in top_peers) / len(top_peers)
        findings.append(
            MotifFinding(
                motif_type="HIGH_RISK_COUNTERPARTIES",
                severity="HIGH" if avg_risk >= 0.75 or len(risky_peers) >= 3 else "MEDIUM",
                score=round(min(1.0, avg_risk), 4),
                summary=(
                    f"Connected within 2 hops to {len(risky_peers)} elevated-risk account(s) "
                    f"(top risk score: {top_peers[0][1]:.2f})."
                ),
                citations=[p for p, _ in top_peers],
                metadata={"count": len(risky_peers), "max_peer_risk": round(top_peers[0][1], 4)},
            )
        )

    # 7. High-risk merchant cash-out exposure
    risky_mers = [
        (n, float(d.get("risk_score", 0.0)), str(d.get("category", "")))
        for n, d in subgraph.nodes(data=True)
        if d.get("node_type") == "Merchant" and float(d.get("risk_score", 0.0)) >= 0.60
    ]
    if risky_mers:
        risky_mers.sort(key=lambda x: x[1], reverse=True)
        findings.append(
            MotifFinding(
                motif_type="HIGH_RISK_MERCHANT_EXPOSURE",
                severity="MEDIUM",
                score=round(min(1.0, risky_mers[0][1]), 4),
                summary=(
                    f"Linked to {len(risky_mers)} high-risk merchant(s), led by "
                    f"{risky_mers[0][0]} ({risky_mers[0][2]}, risk={risky_mers[0][1]:.2f})."
                ),
                citations=[m[0] for m in risky_mers[:4]],
                metadata={"count": len(risky_mers)},
            )
        )

    findings.sort(key=lambda f: f.score, reverse=True)
    return findings
