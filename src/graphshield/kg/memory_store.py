"""In-memory NetworkX Knowledge Graph mirror matching the Neo4j entity schema.

Enables GraphRAG investigations, motif detection, unit tests, and local demos
to run end-to-end with zero external database dependency.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx
import pandas as pd

from graphshield.data.generator import TransactionNetwork


class MemoryKnowledgeGraph:
    """Directed multi-entity property graph mirroring the Neo4j GraphShield schema."""

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.tx_index: dict[str, dict[str, Any]] = {}

    def ingest_network(
        self,
        net: TransactionNetwork,
        node_scores: pd.DataFrame | None = None,
    ) -> dict[str, int]:
        """Load accounts, devices, IPs, merchants, and transactions into the property graph."""
        score_map: dict[str, float] = {}
        gnn_map: dict[str, float] = {}
        gbdt_map: dict[str, float] = {}
        if node_scores is not None:
            score_map = dict(zip(node_scores["account_id"], node_scores["ensemble_prob"]))
            if "gnn_prob" in node_scores.columns:
                gnn_map = dict(zip(node_scores["account_id"], node_scores["gnn_prob"]))
            if "gbdt_prob" in node_scores.columns:
                gbdt_map = dict(zip(node_scores["account_id"], node_scores["gbdt_prob"]))

        for row in net.accounts.itertuples(index=False):
            aid = row.account_id
            self.graph.add_node(
                aid,
                node_type="Account",
                account_id=aid,
                account_type=row.account_type,
                kyc_tier=int(row.kyc_tier),
                account_age_days=float(row.account_age_days),
                avg_balance=float(row.avg_balance),
                home_country=row.home_country,
                is_fraud=int(row.is_fraud),
                fraud_pattern=row.fraud_pattern,
                ring_id=row.ring_id,
                risk_score=float(score_map.get(aid, 0.0)),
                gnn_prob=float(gnn_map.get(aid, 0.0)),
                gbdt_prob=float(gbdt_map.get(aid, 0.0)),
            )

        for row in net.devices.itertuples(index=False):
            self.graph.add_node(
                row.device_id,
                node_type="Device",
                device_id=row.device_id,
                os_type=row.os_type,
                is_emulator=int(row.is_emulator),
            )

        for row in net.ips.itertuples(index=False):
            self.graph.add_node(
                row.ip_id,
                node_type="IP",
                ip_id=row.ip_id,
                country=row.country,
                is_vpn_proxy=int(row.is_vpn_proxy),
            )

        for row in net.merchants.itertuples(index=False):
            self.graph.add_node(
                row.merchant_id,
                node_type="Merchant",
                merchant_id=row.merchant_id,
                category=row.category,
                risk_score=float(row.risk_score),
            )

        for row in net.account_device_edges.itertuples(index=False):
            self.graph.add_edge(row.account_id, row.device_id, rel_type="USES_DEVICE")

        for row in net.account_ip_edges.itertuples(index=False):
            self.graph.add_edge(row.account_id, row.ip_id, rel_type="USES_IP")

        for row in net.transactions.itertuples(index=False):
            tx_props = {
                "tx_id": row.tx_id,
                "src_account": row.src_account,
                "dst_account": row.dst_account,
                "amount": float(row.amount),
                "time_step": int(row.time_step),
                "hour_of_day": int(row.hour_of_day),
                "channel": row.channel,
                "merchant_id": str(row.merchant_id) if pd.notna(row.merchant_id) else "",
                "device_id": str(row.device_id) if pd.notna(row.device_id) else "",
                "ip_id": str(row.ip_id) if pd.notna(row.ip_id) else "",
                "is_fraud": int(row.is_fraud),
            }
            self.tx_index[row.tx_id] = tx_props
            self.graph.add_edge(
                row.src_account,
                row.dst_account,
                key=row.tx_id,
                rel_type="SENT_TO",
                **tx_props,
            )
            if tx_props["merchant_id"]:
                self.graph.add_edge(
                    row.src_account,
                    tx_props["merchant_id"],
                    key=f"M_{row.tx_id}",
                    rel_type="PAID_TO",
                    tx_id=row.tx_id,
                    amount=tx_props["amount"],
                    time_step=tx_props["time_step"],
                )

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "transactions": len(self.tx_index),
        }

    def get_account_info(self, account_id: str) -> dict[str, Any]:
        """Return property dictionary for an account node."""
        if account_id not in self.graph:
            raise KeyError(f"Account not found in Knowledge Graph: {account_id}")
        return dict(self.graph.nodes[account_id])

    def extract_khop_subgraph(
        self,
        account_id: str,
        k_hops: int = 2,
        max_nodes: int = 80,
    ) -> nx.DiGraph:
        """Extract a bounded k-hop ego subgraph around ``account_id`` across all entity types."""
        if account_id not in self.graph:
            raise KeyError(f"Account not found in Knowledge Graph: {account_id}")

        visited = {account_id}
        queue: deque[tuple[str, int]] = deque([(account_id, 0)])

        while queue and len(visited) < max_nodes:
            curr, depth = queue.popleft()
            if depth >= k_hops:
                continue
            neighbors = list(self.graph.successors(curr)) + list(self.graph.predecessors(curr))
            # Prioritize high-risk accounts and infrastructure nodes first
            neighbors.sort(
                key=lambda n: (
                    self.graph.nodes[n].get("node_type") in ("Device", "IP"),
                    self.graph.nodes[n].get("risk_score", 0.0),
                ),
                reverse=True,
            )
            for nb in neighbors:
                if nb not in visited and len(visited) < max_nodes:
                    visited.add(nb)
                    queue.append((nb, depth + 1))

        sub = nx.DiGraph()
        for n in visited:
            sub.add_node(n, **self.graph.nodes[n])
        for u, v, _, data in self.graph.edges(keys=True, data=True):
            if u in visited and v in visited:
                if not sub.has_edge(u, v):
                    sub.add_edge(u, v, **data, tx_count=1, total_amount=float(data.get("amount", 0.0)))
                else:
                    sub[u][v]["tx_count"] = sub[u][v].get("tx_count", 1) + 1
                    sub[u][v]["total_amount"] = sub[u][v].get("total_amount", 0.0) + float(data.get("amount", 0.0))
        return sub

    def get_shared_entity_peers(self, account_id: str, rel_type: str = "USES_DEVICE") -> list[dict[str, Any]]:
        """Find other accounts sharing a Device or IP with ``account_id``."""
        if account_id not in self.graph:
            return []
        results: list[dict[str, Any]] = []
        for _, ent, data in self.graph.out_edges(account_id, data=True):
            if data.get("rel_type") != rel_type:
                continue
            peers = [
                u for u, _, d in self.graph.in_edges(ent, data=True)
                if u != account_id and d.get("rel_type") == rel_type
            ]
            if peers:
                ent_attrs = dict(self.graph.nodes[ent])
                results.append({"entity_id": ent, **ent_attrs, "peers": sorted(set(peers))})
        results.sort(key=lambda r: len(r["peers"]), reverse=True)
        return results

    def get_account_transactions(self, account_id: str) -> list[dict[str, Any]]:
        """Return all inbound and outbound transaction dicts touching ``account_id``."""
        if account_id not in self.graph:
            return []
        txs: list[dict[str, Any]] = []
        for _, _, data in self.graph.out_edges(account_id, data=True):
            if data.get("rel_type") == "SENT_TO":
                txs.append(dict(data))
        for _, _, data in self.graph.in_edges(account_id, data=True):
            if data.get("rel_type") == "SENT_TO":
                txs.append(dict(data))
        txs.sort(key=lambda t: (t.get("time_step", 0), t.get("tx_id", "")))
        return txs
