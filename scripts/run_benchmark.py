"""CLI entry point to run the full GraphShield GNN vs. GBDT benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphshield.config import load_config
from graphshield.evaluation import run_full_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphShield fraud detection benchmark.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--no-save", action="store_true", help="Do not write artifacts/plots to disk.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_full_benchmark(cfg, save_artifacts=not args.no_save)

    ds = res["dataset"]
    print("\n=== GraphShield Dataset Summary ===")
    print(
        f"Accounts: {ds['n_accounts']:,} ({ds['n_fraud_accounts']} fraud, {ds['account_fraud_rate']*100:.2f}%) | "
        f"Transactions: {ds['n_transactions']:,} ({ds['n_fraud_transactions']} fraud, {ds['tx_fraud_rate']*100:.2f}%) | "
        f"Graph Edges: {ds['n_graph_edges']:,} | Device: {ds['device']}"
    )
    print("\n=== Benchmark Results (Test Split) ===\n")
    print(res["markdown_table"])
    print("\nArtifacts saved under:", cfg.get("project", {}).get("artifacts_dir", "artifacts"))


if __name__ == "__main__":
    main()
