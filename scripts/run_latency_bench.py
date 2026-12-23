"""CLI entry point to profile inference latency (p50/p95/p99) and optimization speedups."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphshield.config import load_config
from graphshield.data import load_csv_network
from graphshield.models import build_gnn_model
from graphshield.serving.latency_bench import run_latency_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphShield inference latency benchmark.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--arch", type=str, default="sage", choices=["gcn", "gat", "sage"])
    parser.add_argument("--n-requests", type=int, default=150)
    args = parser.parse_args()

    cfg = load_config(args.config)
    artifacts = Path(cfg.get("project", {}).get("artifacts_dir", "artifacts"))
    ckpt_dir = artifacts / "checkpoints"
    results_dir = artifacts / "results"

    meta = joblib.load(ckpt_dir / "feature_meta.joblib")
    data = torch.load(ckpt_dir / "graph_data.pt", weights_only=False)
    net = load_csv_network("data/processed")
    account_ids = net.accounts.sort_values("account_idx")["account_id"].tolist()
    scores_path = results_dir / "node_scores.csv"
    gbdt_probs = pd.read_csv(scores_path)["gbdt_prob"].values if scores_path.exists() else None

    mcfg = cfg.get("model", {})
    model = build_gnn_model(
        arch=args.arch,
        in_dim=int(meta["in_dim"]),
        hidden_dim=int(mcfg.get("hidden_dim", 64)),
        num_layers=int(mcfg.get("num_layers", 3)),
        dropout=float(mcfg.get("dropout", 0.30)),
        gat_heads=int(mcfg.get("gat_heads", 4)),
        edge_dim=meta.get("edge_dim") if args.arch == "gat" else None,
    )
    ckpt = ckpt_dir / f"{args.arch}_best.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    report = run_latency_benchmark(
        model=model,
        data=data,
        account_ids=account_ids,
        gbdt_probs=gbdt_probs,
        n_requests=args.n_requests,
        seed=int(cfg.get("project", {}).get("seed", 42)),
        save_dir=artifacts,
    )

    print(f"\n=== GraphShield Latency Benchmark ({args.arch.upper()}, {report['n_nodes']:,} nodes, {report['n_edges']:,} edges) ===\n")
    print(report["markdown_table"])
    print(f"\nLRU cache hit rate: {report['cache_hit_rate']*100:.1f}%")
    print(f"Ego vs Full mean |prob diff|: {report['ego_vs_full_mean_abs_diff']:.5f}")


if __name__ == "__main__":
    main()
