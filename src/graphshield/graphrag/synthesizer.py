"""Evidence-grounded investigation report synthesizer (deterministic + optional LLM)."""

from __future__ import annotations

import os
import re
from typing import Any

import networkx as nx

from .motifs import MotifFinding
from .retriever import EvidenceItem


_ID_PATTERN = re.compile(r"\b(?:ACC_\d+|TX_\d+|DEV_\d+|IP_\d+|MER_\d+)\b")


def _compute_grounding_rate(report_text: str, subgraph: nx.DiGraph, valid_tx_ids: set[str]) -> float:
    """Verify every entity/transaction ID cited in the report actually exists in the subgraph."""
    cited = set(_ID_PATTERN.findall(report_text))
    if not cited:
        return 1.0
    valid_nodes = set(subgraph.nodes())
    verified = sum(1 for cid in cited if (cid in valid_nodes or cid in valid_tx_ids))
    return round(verified / len(cited), 4)


def _deterministic_synthesis(
    account_id: str,
    account_info: dict[str, Any],
    query: str,
    motifs: list[MotifFinding],
    evidence: list[EvidenceItem],
    risk_score_100: float,
    risk_tier: str,
) -> str:
    lines: list[str] = [
        f"# GraphShield Fraud Investigation Report: `{account_id}`",
        "",
        f"- **Analyst Query:** {query}",
        f"- **Composite Risk Score:** **{risk_score_100:.1f} / 100** (`{risk_tier}`)",
        f"- **Model Probabilities:** GNN=`{account_info.get('gnn_prob', 0.0):.3f}` | "
        f"GBDT=`{account_info.get('gbdt_prob', 0.0):.3f}` | Ensemble=`{account_info.get('risk_score', 0.0):.3f}`",
        f"- **Account Profile:** Type=`{account_info.get('account_type', 'UNKNOWN')}`, "
        f"KYC Tier=`{account_info.get('kyc_tier', '?')}`, Age=`{float(account_info.get('account_age_days', 0)):.0f}d`, "
        f"Country=`{account_info.get('home_country', '?')}`",
        "",
        "## Executive Assessment",
    ]

    if motifs:
        top_names = ", ".join(m.motif_type for m in motifs[:3])
        lines.append(
            f"`{account_id}` is flagged at **{risk_tier}** risk driven by {len(motifs)} structural graph "
            f"motif(s): **{top_names}**. Immediate review of cited counterparties and transactions is recommended."
        )
    else:
        lines.append(
            f"`{account_id}` exhibits no strong multi-hop fraud motifs in its immediate neighborhood. "
            f"Continue routine automated monitoring."
        )

    lines.extend(["", "## Detected Fraud Motifs"])
    if motifs:
        for m in motifs:
            cite_str = ", ".join(f"`{c}`" for c in m.citations[:6])
            lines.append(f"- **[{m.severity}] {m.motif_type}** (score={m.score:.2f}): {m.summary} *Citations:* {cite_str}")
    else:
        lines.append("- None detected above threshold.")

    lines.extend(["", "## Grounded Evidence Ledger"])
    for ev in evidence:
        cite_str = ", ".join(f"`{c}`" for c in ev.citations[:6])
        lines.append(f"- `{ev.evidence_id}` **{ev.category}** (rel={ev.combined_score:.2f}): {ev.text} *(Refs: {cite_str})*")

    lines.extend(["", "## Recommended Actions"])
    if risk_tier == "CRITICAL":
        lines.extend(
            [
                "1. Place temporary outbound hold pending Enhanced Due Diligence (EDD).",
                "2. Escalate ring entities and cited transactions for SAR filing review.",
                "3. Freeze shared emulator/VPN-linked mule accounts pending KYC reverification.",
            ]
        )
    elif risk_tier == "HIGH":
        lines.extend(
            [
                "1. Route case to L2 fraud analyst queue with attached 2-hop subgraph.",
                "2. Require step-up authentication on outbound WIRE/CRYPTO_BRIDGE transfers.",
            ]
        )
    else:
        lines.extend(["1. Retain in passive monitoring cohort; re-score on next transaction burst."])

    return "\n".join(lines) + "\n"


def synthesize_report(
    account_id: str,
    account_info: dict[str, Any],
    subgraph: nx.DiGraph,
    query: str,
    motifs: list[MotifFinding],
    evidence: list[EvidenceItem],
    risk_score_100: float,
    risk_tier: str,
    llm_provider: str = "none",
    llm_model: str = "gpt-4o-mini",
) -> tuple[str, float, str]:
    """Synthesize a citation-grounded investigation report.

    Returns:
        (markdown_report, citation_grounding_rate, synthesis_mode)
    """
    valid_tx_ids = {
        str(d.get("tx_id"))
        for _, _, d in subgraph.edges(data=True)
        if d.get("tx_id")
    }

    mode = "deterministic_grounded"
    report = _deterministic_synthesis(
        account_id=account_id,
        account_info=account_info,
        query=query,
        motifs=motifs,
        evidence=evidence,
        risk_score_100=risk_score_100,
        risk_tier=risk_tier,
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if llm_provider.lower() == "openai" and api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            evidence_block = "\n".join(
                f"- {e.evidence_id} [{e.category}] {e.text} (citations: {', '.join(e.citations)})"
                for e in evidence
            )
            prompt = (
                "You are a senior AML/fraud investigator. Write a concise, evidence-grounded SAR memo "
                "using ONLY the cited facts below. Every claim must reference exact entity/tx IDs.\n\n"
                f"Target Account: {account_id}\nRisk Score: {risk_score_100:.1f}/100 ({risk_tier})\n"
                f"Analyst Query: {query}\n\nEvidence:\n{evidence_block}"
            )
            resp = client.chat.completions.create(
                model=llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            llm_text = resp.choices[0].message.content or ""
            if llm_text.strip():
                report = llm_text.strip() + "\n"
                mode = f"openai:{llm_model}"
        except Exception:
            # Safe fallback to deterministic grounded synthesis
            mode = "deterministic_grounded_fallback"

    grounding_rate = _compute_grounding_rate(report, subgraph, valid_tx_ids)
    return report, grounding_rate, mode
