"""Latency profiling benchmark comparing full-graph vs. optimized k-hop, INT8, and cached inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from torch_geometric.data import Data

from graphshield.utils import ensure_dir, save_json

from .inference import OptimizedInferenceEngine


def _summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=float)
    mean_ms = float(np.mean(arr))
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(mean_ms, 3),
        "throughput_qps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def plot_latency_comparison(report: dict[str, Any], out_path: str | Path) -> Path:
    """Plot p50 and p95 latency comparison across inference optimization strategies."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    modes = report["modes"]
    labels = [m["mode"] for m in modes]
    p50 = [m["p50_ms"] for m in modes]
    p95 = [m["p95_ms"] for m in modes]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=160)
    b1 = ax.bar(x - w / 2, p50, width=w, label="p50 Latency (ms)", color="#2563EB", alpha=0.92)
    b2 = ax.bar(x + w / 2, p95, width=w, label="p95 Latency (ms)", color="#DC2626", alpha=0.92)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.02 + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Latency (ms) — lower is better", fontsize=10.5)
    ax.set_title("GraphShield — Inference Optimization Latency Benchmark (CPU)", fontsize=12.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def run_latency_benchmark(
    model: nn.Module,
    data: Data,
    account_ids: list[str],
    gbdt_probs: np.ndarray | None = None,
    n_warmup: int = 15,
    n_requests: int = 150,
    seed: int = 42,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Measure p50/p95/p99 latency and throughput across optimization stages."""
    rng = np.random.default_rng(seed)
    n_nodes = len(account_ids)
    # Mix of unique and repeated hot-entity requests (simulates 50% repeat burst traffic)
    hot_pool = rng.choice(n_nodes, size=min(40, n_nodes), replace=False)
    req_indices = [
        int(rng.choice(hot_pool)) if rng.random() < 0.50 else int(rng.integers(0, n_nodes))
        for _ in range(n_requests)
    ]

    fp32_engine = OptimizedInferenceEngine(
        model=model,
        data=data,
        account_ids=account_ids,
        gbdt_probs=gbdt_probs,
        use_int8=False,
        cache_size=2048,
    )
    int8_engine = OptimizedInferenceEngine(
        model=model,
        data=data,
        account_ids=account_ids,
        gbdt_probs=gbdt_probs,
        use_int8=True,
        cache_size=2048,
    )

    # Warmup
    for i in range(n_warmup):
        idx = int(req_indices[i % len(req_indices)])
        fp32_engine.score_gnn_prob_full_graph(idx)
        fp32_engine.score_gnn_prob_ego(idx, use_cache=False)
        int8_engine.score_gnn_prob_ego(idx, use_cache=False)

    # 1. Full-graph single-node baseline
    full_lats: list[float] = []
    for idx in req_indices:
        t0 = time.perf_counter()
        fp32_engine.score_gnn_prob_full_graph(idx)
        full_lats.append((time.perf_counter() - t0) * 1000.0)

    # 2. 2-hop ego-subgraph FP32 (uncached)
    ego_fp32_lats: list[float] = []
    for idx in req_indices:
        t0 = time.perf_counter()
        fp32_engine.score_gnn_prob_ego(idx, use_cache=False)
        ego_fp32_lats.append((time.perf_counter() - t0) * 1000.0)

    # 3. 2-hop ego-subgraph INT8 dynamic quantized (uncached)
    ego_int8_lats: list[float] = []
    for idx in req_indices:
        t0 = time.perf_counter()
        int8_engine.score_gnn_prob_ego(idx, use_cache=False)
        ego_int8_lats.append((time.perf_counter() - t0) * 1000.0)

    # 4. 2-hop ego-subgraph FP32 + LRU Cache (realistic hot traffic)
    fp32_engine.clear_cache()
    cached_lats: list[float] = []
    for idx in req_indices:
        t0 = time.perf_counter()
        fp32_engine.score_gnn_prob_ego(idx, use_cache=True)
        cached_lats.append((time.perf_counter() - t0) * 1000.0)
    cache_stats = fp32_engine.metrics_snapshot()

    # 5. End-to-end risk scoring (batch=64 amortized per account)
    batch_ids = [account_ids[i] for i in req_indices[:64]]
    batch_lats: list[float] = []
    for _ in range(12):
        t0 = time.perf_counter()
        fp32_engine.score_batch(batch_ids)
        batch_lats.append(((time.perf_counter() - t0) * 1000.0) / len(batch_ids))

    full_summary = _summarize_latencies(full_lats)
    modes = [
        {"mode": "Full-Graph (FP32)", **full_summary},
        {"mode": "2-Hop Ego (FP32)", **_summarize_latencies(ego_fp32_lats)},
        {"mode": "2-Hop Ego (INT8)", **_summarize_latencies(ego_int8_lats)},
        {"mode": "2-Hop Ego + LRU Cache", **_summarize_latencies(cached_lats)},
        {"mode": "Batch-64 Amortized", **_summarize_latencies(batch_lats)},
    ]

    for m in modes:
        m["p95_speedup_vs_full"] = round(full_summary["p95_ms"] / max(m["p95_ms"], 1e-6), 2)

    # Numerical fidelity check: ego vs full-graph max/mean probability delta
    sample_idx = req_indices[:30]
    diffs = [
        abs(fp32_engine.score_gnn_prob_full_graph(i) - fp32_engine.score_gnn_prob_ego(i, use_cache=False))
        for i in sample_idx
    ]

    md_lines = [
        "| Inference Mode | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (QPS) | p95 Speedup |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in modes:
        md_lines.append(
            f"| {m['mode']} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['p99_ms']:.3f} | "
            f"{m['throughput_qps']:.1f} | {m['p95_speedup_vs_full']:.2f}x |"
        )
    md_table = "\n".join(md_lines)

    report = {
        "n_nodes": n_nodes,
        "n_edges": int(data.edge_index.shape[1]),
        "n_requests": n_requests,
        "cache_hit_rate": cache_stats["cache_hit_rate"],
        "ego_vs_full_mean_abs_diff": round(float(np.mean(diffs)), 5),
        "modes": modes,
        "markdown_table": md_table,
    }

    if save_dir is not None:
        sd = ensure_dir(save_dir)
        save_json(report, sd / "results" / "latency_benchmark.json")
        (sd / "results" / "latency_table.md").write_text(md_table + "\n", encoding="utf-8")
        plot_latency_comparison(report, sd / "plots" / "latency_comparison.png")

    return report
