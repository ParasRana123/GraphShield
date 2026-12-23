"""Unit tests for Knowledge Graph schema, memory store, and GraphRAG pipeline."""

from __future__ import annotations

import pandas as pd

from graphshield.data import generate_transaction_network
from graphshield.graphrag import GraphRAGInvestigator
from graphshield.kg import MemoryKnowledgeGraph, SCHEMA_CONSTRAINTS, load_cypher_queries


def test_cypher_schema_and_queries_loaded():
    assert len(SCHEMA_CONSTRAINTS) >= 5
    queries = load_cypher_queries()
    assert "circular_laundering_cycles" in queries
    assert "smurfing_fan_out" in queries
    assert "shared_device_clusters" in queries


def test_graphrag_grounded_investigation():
    net = generate_transaction_network(
        n_accounts=200,
        n_devices=70,
        n_ips=60,
        n_merchants=15,
        n_legit_txs=700,
        n_smurfing_rings=3,
        n_cycle_rings=2,
        n_layering_chains=2,
        n_device_mule_clusters=2,
        time_steps=12,
        seed=5,
    )
    scores = pd.DataFrame(
        {
            "account_id": net.accounts["account_id"],
            "gnn_prob": net.accounts["is_fraud"].astype(float) * 0.85 + 0.05,
            "gbdt_prob": net.accounts["is_fraud"].astype(float) * 0.80 + 0.05,
            "ensemble_prob": net.accounts["is_fraud"].astype(float) * 0.83 + 0.05,
        }
    )

    kg = MemoryKnowledgeGraph()
    counts = kg.ingest_network(net, node_scores=scores)
    assert counts["transactions"] == len(net.transactions)

    fraud_acc = str(net.accounts[net.accounts["fraud_pattern"] == "SMURFING"].iloc[0]["account_id"])
    inv = GraphRAGInvestigator(kg=kg, k_hops=2, max_subgraph_nodes=60, max_evidence_items=10)
    report = inv.investigate(fraud_acc, query="Investigate structuring and smurfing patterns")

    assert report.account_id == fraud_acc
    assert report.risk_score > 40.0
    assert report.grounding_rate >= 0.99
    assert len(report.evidence) > 0
    assert fraud_acc in report.markdown_report
