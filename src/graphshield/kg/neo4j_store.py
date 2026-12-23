"""Neo4j driver wrapper for batched UNWIND ingestion and fraud-hunting Cypher queries."""

from __future__ import annotations

from typing import Any

import pandas as pd

from graphshield.data.generator import TransactionNetwork

from .schema import SCHEMA_CONSTRAINTS, load_cypher_queries


class Neo4jKnowledgeGraph:
    """Production Neo4j Knowledge Graph client for GraphShield."""

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "graphshield_password",
        database: str = "neo4j",
    ) -> None:
        from neo4j import GraphDatabase

        self.uri = uri
        self.database = database
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.queries = load_cypher_queries()

    def close(self) -> None:
        self.driver.close()

    def verify_connectivity(self) -> bool:
        self.driver.verify_connectivity()
        return True

    def init_schema(self) -> None:
        """Create uniqueness constraints and property indexes idempotently."""
        with self.driver.session(database=self.database) as session:
            for stmt in SCHEMA_CONSTRAINTS:
                session.run(stmt)

    @staticmethod
    def _chunks(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
        return [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]

    def ingest_network(
        self,
        net: TransactionNetwork,
        node_scores: pd.DataFrame | None = None,
        batch_size: int = 1000,
    ) -> dict[str, int]:
        """Ingest entities and transactions using batched parameterized UNWIND queries."""
        self.init_schema()
        score_map: dict[str, float] = {}
        if node_scores is not None:
            score_map = dict(zip(node_scores["account_id"], node_scores["ensemble_prob"]))

        acc_rows = []
        for r in net.accounts.to_dict(orient="records"):
            r["risk_score"] = float(score_map.get(r["account_id"], 0.0))
            acc_rows.append(r)

        dev_rows = net.devices.to_dict(orient="records")
        ip_rows = net.ips.to_dict(orient="records")
        mer_rows = net.merchants.to_dict(orient="records")
        ad_rows = net.account_device_edges.to_dict(orient="records")
        ai_rows = net.account_ip_edges.to_dict(orient="records")
        tx_rows = net.transactions.fillna("").to_dict(orient="records")

        with self.driver.session(database=self.database) as session:
            for chunk in self._chunks(acc_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (a:Account {account_id: row.account_id})
                    SET a.account_type = row.account_type,
                        a.kyc_tier = toInteger(row.kyc_tier),
                        a.account_age_days = toFloat(row.account_age_days),
                        a.avg_balance = toFloat(row.avg_balance),
                        a.home_country = row.home_country,
                        a.is_fraud = toInteger(row.is_fraud),
                        a.fraud_pattern = row.fraud_pattern,
                        a.risk_score = toFloat(row.risk_score)
                    """,
                    rows=chunk,
                )

            for chunk in self._chunks(dev_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (d:Device {device_id: row.device_id})
                    SET d.os_type = row.os_type,
                        d.is_emulator = toInteger(row.is_emulator)
                    """,
                    rows=chunk,
                )

            for chunk in self._chunks(ip_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (i:IP {ip_id: row.ip_id})
                    SET i.country = row.country,
                        i.is_vpn_proxy = toInteger(row.is_vpn_proxy)
                    """,
                    rows=chunk,
                )

            for chunk in self._chunks(mer_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (m:Merchant {merchant_id: row.merchant_id})
                    SET m.category = row.category,
                        m.risk_score = toFloat(row.risk_score)
                    """,
                    rows=chunk,
                )

            for chunk in self._chunks(ad_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (a:Account {account_id: row.account_id})
                    MATCH (d:Device {device_id: row.device_id})
                    MERGE (a)-[:USES_DEVICE]->(d)
                    """,
                    rows=chunk,
                )

            for chunk in self._chunks(ai_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (a:Account {account_id: row.account_id})
                    MATCH (i:IP {ip_id: row.ip_id})
                    MERGE (a)-[:USES_IP]->(i)
                    """,
                    rows=chunk,
                )

            for chunk in self._chunks(tx_rows, batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (src:Account {account_id: row.src_account})
                    MATCH (dst:Account {account_id: row.dst_account})
                    MERGE (t:Transaction {tx_id: row.tx_id})
                    SET t.amount = toFloat(row.amount),
                        t.time_step = toInteger(row.time_step),
                        t.hour_of_day = toInteger(row.hour_of_day),
                        t.channel = row.channel,
                        t.is_fraud = toInteger(row.is_fraud)
                    MERGE (src)-[:SENT]->(t)
                    MERGE (t)-[:RECEIVED]->(dst)
                    WITH t, row
                    WHERE row.merchant_id <> ''
                    MATCH (m:Merchant {merchant_id: row.merchant_id})
                    MERGE (t)-[:PAID_TO]->(m)
                    """,
                    rows=chunk,
                )

        return {
            "accounts": len(acc_rows),
            "devices": len(dev_rows),
            "ips": len(ip_rows),
            "merchants": len(mer_rows),
            "transactions": len(tx_rows),
        }

    def run_named_query(self, name: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute a named query from ``queries.cypher`` and return record dicts."""
        if name not in self.queries:
            raise KeyError(f"Unknown Cypher query: {name!r}")
        with self.driver.session(database=self.database) as session:
            result = session.run(self.queries[name], **(params or {}))
            return [rec.data() for rec in result]
