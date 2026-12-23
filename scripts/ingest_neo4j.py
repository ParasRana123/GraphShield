"""Ingest GraphShield transaction network CSVs and node risk scores into Neo4j."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphshield.config import load_config
from graphshield.data import load_csv_network
from graphshield.kg import Neo4jKnowledgeGraph


def main() -> None:
    parser = argparse.ArgumentParser(description="Load GraphShield transaction graph into Neo4j.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--scores-csv", type=str, default="artifacts/results/node_scores.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ncfg = cfg.get("neo4j", {})

    net = load_csv_network(args.data_dir)
    scores_path = Path(args.scores_csv)
    scores = pd.read_csv(scores_path) if scores_path.exists() else None

    kg = Neo4jKnowledgeGraph(
        uri=ncfg.get("uri", "bolt://localhost:7687"),
        user=ncfg.get("user", "neo4j"),
        password=ncfg.get("password", "graphshield_password"),
        database=ncfg.get("database", "neo4j"),
    )
    try:
        kg.verify_connectivity()
        counts = kg.ingest_network(net, node_scores=scores, batch_size=int(ncfg.get("batch_size", 1000)))
        print("Ingested into Neo4j:", counts)
    finally:
        kg.close()


if __name__ == "__main__":
    main()
