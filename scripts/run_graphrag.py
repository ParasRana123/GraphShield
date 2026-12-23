"""CLI entry point to run a GraphRAG fraud investigation and save Markdown/JSON/plot outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphshield.config import load_config
from graphshield.data import load_csv_network
from graphshield.evaluation.plots import plot_fraud_subgraph
from graphshield.graphrag import GraphRAGInvestigator
from graphshield.kg import MemoryKnowledgeGraph
from graphshield.utils import ensure_dir, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphShield GraphRAG investigation.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--account-id", type=str, default=None, help="Target account ID (defaults to highest-risk account).")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--scores-csv", type=str, default="artifacts/results/node_scores.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gcfg = cfg.get("graphrag", {})
    artifacts_dir = Path(cfg.get("project", {}).get("artifacts_dir", "artifacts"))
    reports_dir = ensure_dir(artifacts_dir / "reports")
    plots_dir = ensure_dir(artifacts_dir / "plots")

    net = load_csv_network(args.data_dir)
    scores_path = Path(args.scores_csv)
    scores = pd.read_csv(scores_path) if scores_path.exists() else None

    kg = MemoryKnowledgeGraph()
    kg.ingest_network(net, node_scores=scores)

    account_id = args.account_id
    if account_id is None:
        if scores is not None and len(scores) > 0:
            account_id = str(scores.sort_values("ensemble_prob", ascending=False).iloc[0]["account_id"])
        else:
            account_id = str(net.accounts[net.accounts["is_fraud"] == 1].iloc[0]["account_id"])

    investigator = GraphRAGInvestigator(
        kg=kg,
        k_hops=int(gcfg.get("k_hops", 2)),
        max_subgraph_nodes=int(gcfg.get("max_subgraph_nodes", 80)),
        max_evidence_items=int(gcfg.get("max_evidence_items", 12)),
        llm_provider=str(gcfg.get("llm_provider", "none")),
        llm_model=str(gcfg.get("llm_model", "gpt-4o-mini")),
    )
    report = investigator.investigate(account_id=account_id, query=args.query)

    md_path = reports_dir / f"investigation_{account_id}.md"
    json_path = reports_dir / f"investigation_{account_id}.json"
    plot_path = plots_dir / f"subgraph_{account_id}.png"

    md_path.write_text(report.markdown_report, encoding="utf-8")
    save_json(report.to_dict(), json_path)
    if report.subgraph is not None:
        plot_fraud_subgraph(report.subgraph, account_id, plot_path, title=f"GraphRAG Subgraph: {account_id} ({report.risk_tier}, {report.risk_score:.1f}/100)")

    print(report.markdown_report)
    print(f"Citation grounding rate: {report.grounding_rate*100:.1f}%")
    print(f"Saved report: {md_path} | Plot: {plot_path}")


if __name__ == "__main__":
    main()
