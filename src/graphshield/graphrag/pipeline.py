"""End-to-end GraphRAG fraud investigation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from graphshield.kg.memory_store import MemoryKnowledgeGraph

from .motifs import MotifFinding, detect_fraud_motifs
from .retriever import EvidenceItem, retrieve_evidence
from .synthesizer import synthesize_report


@dataclass
class InvestigationReport:
    """Structured output returned by ``GraphRAGInvestigator.investigate``."""

    account_id: str
    query: str
    risk_score: float
    risk_tier: str
    grounding_rate: float
    synthesis_mode: str
    subgraph_nodes: int
    subgraph_edges: int
    motifs: list[MotifFinding] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    markdown_report: str = ""
    subgraph: nx.DiGraph | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_id": self.account_id,
            "query": self.query,
            "risk_score": self.risk_score,
            "risk_tier": self.risk_tier,
            "grounding_rate": self.grounding_rate,
            "synthesis_mode": self.synthesis_mode,
            "subgraph_nodes": self.subgraph_nodes,
            "subgraph_edges": self.subgraph_edges,
            "motifs": [
                {
                    "motif_type": m.motif_type,
                    "severity": m.severity,
                    "score": m.score,
                    "summary": m.summary,
                    "citations": m.citations,
                }
                for m in self.motifs
            ],
            "evidence": [
                {
                    "evidence_id": e.evidence_id,
                    "category": e.category,
                    "text": e.text,
                    "citations": e.citations,
                    "combined_score": e.combined_score,
                }
                for e in self.evidence
            ],
            "markdown_report": self.markdown_report,
        }


def _tier_from_score(score_100: float) -> str:
    if score_100 >= 80:
        return "CRITICAL"
    if score_100 >= 60:
        return "HIGH"
    if score_100 >= 30:
        return "MEDIUM"
    return "LOW"


class GraphRAGInvestigator:
    """Coordinates subgraph retrieval, motif analysis, and grounded report generation."""

    def __init__(
        self,
        kg: MemoryKnowledgeGraph,
        k_hops: int = 2,
        max_subgraph_nodes: int = 80,
        max_evidence_items: int = 12,
        llm_provider: str = "none",
        llm_model: str = "gpt-4o-mini",
    ) -> None:
        self.kg = kg
        self.k_hops = k_hops
        self.max_subgraph_nodes = max_subgraph_nodes
        self.max_evidence_items = max_evidence_items
        self.llm_provider = llm_provider
        self.llm_model = llm_model

    def investigate(
        self,
        account_id: str,
        query: str | None = None,
        risk_override_100: float | None = None,
    ) -> InvestigationReport:
        """Run a full evidence-grounded fraud investigation for ``account_id``."""
        acct_info = self.kg.get_account_info(account_id)
        q = query or f"Investigate suspicious structuring, laundering cycles, and shared device/IP activity for {account_id}."

        sub = self.kg.extract_khop_subgraph(
            account_id=account_id,
            k_hops=self.k_hops,
            max_nodes=self.max_subgraph_nodes,
        )
        motifs = detect_fraud_motifs(self.kg, account_id, sub)
        evidence = retrieve_evidence(
            kg=self.kg,
            account_id=account_id,
            subgraph=sub,
            motifs=motifs,
            query=q,
            max_items=self.max_evidence_items,
        )

        # Combine model probability with strongest structural motif evidence
        base_prob = float(acct_info.get("risk_score", 0.0))
        motif_max = max((m.score for m in motifs), default=0.0)
        computed_100 = round(100.0 * min(1.0, 0.75 * base_prob + 0.25 * motif_max), 2)
        risk_100 = float(risk_override_100) if risk_override_100 is not None else computed_100
        tier = _tier_from_score(risk_100)

        md_report, grounding_rate, mode = synthesize_report(
            account_id=account_id,
            account_info=acct_info,
            subgraph=sub,
            query=q,
            motifs=motifs,
            evidence=evidence,
            risk_score_100=risk_100,
            risk_tier=tier,
            llm_provider=self.llm_provider,
            llm_model=self.llm_model,
        )

        return InvestigationReport(
            account_id=account_id,
            query=q,
            risk_score=risk_100,
            risk_tier=tier,
            grounding_rate=grounding_rate,
            synthesis_mode=mode,
            subgraph_nodes=sub.number_of_nodes(),
            subgraph_edges=sub.number_of_edges(),
            motifs=motifs,
            evidence=evidence,
            markdown_report=md_report,
            subgraph=sub,
        )
