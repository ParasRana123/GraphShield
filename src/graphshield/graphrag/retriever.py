"""Hybrid structural + lexical (TF-IDF) evidence retriever for GraphRAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from graphshield.kg.memory_store import MemoryKnowledgeGraph

from .motifs import MotifFinding


@dataclass
class EvidenceItem:
    """Single verifiable graph fact retrieved for an investigation report."""

    evidence_id: str
    category: str  # MOTIF | TRANSACTION | ENTITY_LINK | ACCOUNT_RISK
    text: str
    citations: list[str] = field(default_factory=list)
    structural_score: float = 0.0
    lexical_score: float = 0.0
    combined_score: float = 0.0


def retrieve_evidence(
    kg: MemoryKnowledgeGraph,
    account_id: str,
    subgraph: nx.DiGraph,
    motifs: list[MotifFinding],
    query: str,
    max_items: int = 12,
) -> list[EvidenceItem]:
    """Build candidate evidence items from the subgraph and rank with hybrid scoring."""
    candidates: list[EvidenceItem] = []
    idx = 0

    def push(category: str, text: str, citations: list[str], structural_score: float) -> None:
        nonlocal idx
        idx += 1
        candidates.append(
            EvidenceItem(
                evidence_id=f"EV_{idx:03d}",
                category=category,
                text=text,
                citations=list(dict.fromkeys(citations)),
                structural_score=float(np.clip(structural_score, 0.0, 1.0)),
            )
        )

    # 1. Motif findings carry highest structural weight
    for m in motifs:
        push(
            category="MOTIF",
            text=f"[{m.motif_type} | {m.severity}] {m.summary}",
            citations=m.citations,
            structural_score=0.55 + 0.45 * m.score,
        )

    # 2. High-value or high-risk transactions touching the target account
    txs = kg.get_account_transactions(account_id)
    txs_sorted = sorted(
        txs,
        key=lambda t: (int(t.get("channel") in ("WIRE", "CRYPTO_BRIDGE")), float(t.get("amount", 0.0))),
        reverse=True,
    )
    for t in txs_sorted[:14]:
        direction = "OUT" if t.get("src_account") == account_id else "IN"
        cp = t.get("dst_account") if direction == "OUT" else t.get("src_account")
        amt = float(t.get("amount", 0.0))
        ch = t.get("channel", "UNKNOWN")
        step = t.get("time_step", 0)
        hr = t.get("hour_of_day", 0)
        s_score = 0.30 + min(0.45, amt / 18000.0) + (0.15 if ch in ("WIRE", "CRYPTO_BRIDGE") else 0.0)
        push(
            category="TRANSACTION",
            text=(
                f"{t['tx_id']}: {direction} ${amt:,.2f} via {ch} "
                f"({'to' if direction == 'OUT' else 'from'} {cp}) at step {step} ({hr:02d}:00)."
            ),
            citations=[str(t["tx_id"]), str(cp)],
            structural_score=s_score,
        )

    # 3. Subgraph account risk facts
    for n, attrs in subgraph.nodes(data=True):
        if n == account_id or attrs.get("node_type") != "Account":
            continue
        rs = float(attrs.get("risk_score", 0.0))
        if rs >= 0.45:
            push(
                category="ACCOUNT_RISK",
                text=(
                    f"Neighbor account {n} ({attrs.get('account_type', 'UNKNOWN')}, KYC tier {attrs.get('kyc_tier', '?')}) "
                    f"carries risk score {rs:.2f}."
                ),
                citations=[str(n)],
                structural_score=0.25 + 0.65 * rs,
            )

    # 4. Shared device / IP links
    for rel, label in [("USES_DEVICE", "Device"), ("USES_IP", "IP")]:
        for item in kg.get_shared_entity_peers(account_id, rel_type=rel)[:4]:
            flag = ""
            if rel == "USES_DEVICE" and int(item.get("is_emulator", 0)) == 1:
                flag = " [EMULATOR]"
            elif rel == "USES_IP" and int(item.get("is_vpn_proxy", 0)) == 1:
                flag = " [VPN/PROXY]"
            peer_preview = ", ".join(item["peers"][:5])
            push(
                category="ENTITY_LINK",
                text=f"Shared {label} {item['entity_id']}{flag} linked to {len(item['peers'])} peer(s): {peer_preview}.",
                citations=[str(item["entity_id"])] + item["peers"][:5],
                structural_score=min(0.95, 0.30 + 0.09 * len(item["peers"]) + (0.22 if flag else 0.0)),
            )

    if not candidates:
        return []

    # Hybrid scoring: 0.72 * structural + 0.28 * TF-IDF lexical relevance
    corpus = [c.text for c in candidates]
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(corpus + [query])
        sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
    except ValueError:
        sims = np.zeros(len(candidates), dtype=float)

    for c, lex in zip(candidates, sims):
        c.lexical_score = float(lex)
        c.combined_score = round(0.72 * c.structural_score + 0.28 * c.lexical_score, 4)

    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    return candidates[:max_items]
