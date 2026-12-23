"""FastAPI serving layer for real-time fraud risk scoring and GraphRAG investigations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graphshield.config import load_config
from graphshield.data import load_csv_network
from graphshield.graphrag import GraphRAGInvestigator
from graphshield.kg import MemoryKnowledgeGraph
from graphshield.models import build_gnn_model

from .inference import OptimizedInferenceEngine
from .risk_fusion import RiskFusionScorer


class ScoreAccountRequest(BaseModel):
    account_id: str = Field(..., examples=["ACC_00042"])
    use_cache: bool = True


class ScoreBatchRequest(BaseModel):
    account_ids: list[str] = Field(..., min_length=1, max_length=500)


class InvestigateRequest(BaseModel):
    query: str | None = Field(default=None, examples=["Check for structuring or shared device rings"])


def create_app(
    engine: OptimizedInferenceEngine | None = None,
    investigator: GraphRAGInvestigator | None = None,
    cfg_path: str | Path | None = None,
) -> FastAPI:
    """Create a FastAPI app with optional injected engine/investigator (for testing)."""
    app = FastAPI(
        title="GraphShield Fraud Detection API",
        version="0.1.0",
        description="Real-time GNN+GBDT fraud risk scoring and evidence-grounded GraphRAG investigations.",
    )

    state: dict[str, Any] = {"engine": engine, "investigator": investigator}

    if engine is None or investigator is None:
        cfg = load_config(cfg_path)
        artifacts = Path(cfg.get("project", {}).get("artifacts_dir", "artifacts"))
        ckpt_dir = artifacts / "checkpoints"
        results_dir = artifacts / "results"
        data_dir = Path("data/processed")

        if (ckpt_dir / "sage_best.pt").exists() and (ckpt_dir / "graph_data.pt").exists() and data_dir.exists():
            meta = joblib.load(ckpt_dir / "feature_meta.joblib")
            data = torch.load(ckpt_dir / "graph_data.pt", weights_only=False)
            net = load_csv_network(data_dir)
            scores_path = results_dir / "node_scores.csv"
            scores_df = pd.read_csv(scores_path) if scores_path.exists() else None
            account_ids = net.accounts.sort_values("account_idx")["account_id"].tolist()

            mcfg = cfg.get("model", {})
            model = build_gnn_model(
                arch="sage",
                in_dim=int(meta["in_dim"]),
                hidden_dim=int(mcfg.get("hidden_dim", 64)),
                num_layers=int(mcfg.get("num_layers", 3)),
                dropout=float(mcfg.get("dropout", 0.30)),
            )
            model.load_state_dict(torch.load(ckpt_dir / "sage_best.pt", map_location="cpu", weights_only=True))

            gbdt_probs = scores_df["gbdt_prob"].values if (scores_df is not None and "gbdt_prob" in scores_df.columns) else None
            scfg = cfg.get("serving", {})
            fw = scfg.get("fusion_weights", {})
            rt = scfg.get("risk_tiers", {})
            scorer = RiskFusionScorer(
                w_gnn=float(fw.get("gnn", 0.45)),
                w_gbdt=float(fw.get("gbdt", 0.35)),
                w_motif=float(fw.get("motif", 0.20)),
                tier_low=float(rt.get("low", 30)),
                tier_medium=float(rt.get("medium", 60)),
                tier_high=float(rt.get("high", 80)),
            )
            if state["engine"] is None:
                state["engine"] = OptimizedInferenceEngine(
                    model=model,
                    data=data,
                    account_ids=account_ids,
                    gbdt_probs=gbdt_probs,
                    scorer=scorer,
                    cache_size=int(scfg.get("cache_size", 2048)),
                )
            if state["investigator"] is None:
                kg = MemoryKnowledgeGraph()
                kg.ingest_network(net, node_scores=scores_df)
                gcfg = cfg.get("graphrag", {})
                state["investigator"] = GraphRAGInvestigator(
                    kg=kg,
                    k_hops=int(gcfg.get("k_hops", 2)),
                    max_subgraph_nodes=int(gcfg.get("max_subgraph_nodes", 80)),
                    max_evidence_items=int(gcfg.get("max_evidence_items", 12)),
                    llm_provider=str(gcfg.get("llm_provider", "none")),
                    llm_model=str(gcfg.get("llm_model", "gpt-4o-mini")),
                )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine_loaded": state["engine"] is not None,
            "graphrag_loaded": state["investigator"] is not None,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Inference engine not initialized.")
        return eng.metrics_snapshot()

    @app.post("/score/account")
    def score_account(req: ScoreAccountRequest) -> dict[str, Any]:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Inference engine not initialized.")
        try:
            decision = eng.score_account(req.account_id, use_cache=req.use_cache)
            return decision.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/score/batch")
    def score_batch(req: ScoreBatchRequest) -> dict[str, Any]:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Inference engine not initialized.")
        try:
            decisions = eng.score_batch(req.account_ids)
            return {"count": len(decisions), "results": [d.to_dict() for d in decisions]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown account_id: {exc}") from exc

    @app.post("/investigate/{account_id}")
    def investigate(account_id: str, req: InvestigateRequest | None = None) -> dict[str, Any]:
        inv = state["investigator"]
        if inv is None:
            raise HTTPException(status_code=503, detail="GraphRAG investigator not initialized.")
        try:
            query = req.query if req is not None else None
            report = inv.investigate(account_id=account_id, query=query)
            return report.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
