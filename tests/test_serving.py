"""Unit tests for optimized inference engine, risk fusion, and FastAPI endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from graphshield.data import build_pyg_dataset, generate_transaction_network
from graphshield.graphrag import GraphRAGInvestigator
from graphshield.kg import MemoryKnowledgeGraph
from graphshield.models import build_gnn_model
from graphshield.serving import OptimizedInferenceEngine, RiskFusionScorer
from graphshield.serving.api import create_app


def _build_fixture():
    net = generate_transaction_network(
        n_accounts=140,
        n_devices=50,
        n_ips=40,
        n_merchants=12,
        n_legit_txs=450,
        n_smurfing_rings=2,
        n_cycle_rings=2,
        n_layering_chains=1,
        n_device_mule_clusters=2,
        time_steps=10,
        seed=19,
    )
    ds = build_pyg_dataset(net, seed=19)
    model = build_gnn_model("sage", in_dim=int(ds.data.x.shape[1]), hidden_dim=32, num_layers=2)
    scorer = RiskFusionScorer()
    engine = OptimizedInferenceEngine(model=model, data=ds.data, account_ids=ds.account_ids, scorer=scorer)

    scores = pd.DataFrame(
        {
            "account_id": ds.account_ids,
            "gnn_prob": 0.2,
            "gbdt_prob": 0.2,
            "ensemble_prob": 0.2,
        }
    )
    kg = MemoryKnowledgeGraph()
    kg.ingest_network(net, node_scores=scores)
    inv = GraphRAGInvestigator(kg=kg, k_hops=2, max_subgraph_nodes=40, max_evidence_items=8)
    return ds, engine, inv


def test_risk_fusion_tiers():
    scorer = RiskFusionScorer()
    low = scorer.score("ACC_00001", gnn_prob=0.1, gbdt_prob=0.1, motif_score=0.0)
    crit = scorer.score("ACC_00002", gnn_prob=0.95, gbdt_prob=0.92, motif_score=0.85, motif_codes=["CYCLE"])
    assert low.risk_tier == "LOW" and low.recommended_action == "ALLOW"
    assert crit.risk_tier == "CRITICAL" and "CYCLE" in crit.reason_codes


def test_fastapi_endpoints():
    ds, engine, inv = _build_fixture()
    app = create_app(engine=engine, investigator=inv)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["engine_loaded"] is True

    aid = ds.account_ids[0]
    r_score = client.post("/score/account", json={"account_id": aid, "use_cache": True})
    assert r_score.status_code == 200
    assert 0.0 <= r_score.json()["risk_score"] <= 100.0

    # Second hit should populate cache
    client.post("/score/account", json={"account_id": aid, "use_cache": True})
    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["cache_hit_rate"] > 0.0

    r_batch = client.post("/score/batch", json={"account_ids": ds.account_ids[:5]})
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 5

    r_inv = client.post(f"/investigate/{aid}", json={"query": "Check suspicious patterns"})
    assert r_inv.status_code == 200
    assert r_inv.json()["grounding_rate"] >= 0.99

    r_404 = client.post("/score/account", json={"account_id": "ACC_DOES_NOT_EXIST"})
    assert r_404.status_code == 404
