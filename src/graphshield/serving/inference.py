"""Optimized graph-based inference engine with adjacency caching, LRU cache, and INT8 option."""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from .risk_fusion import RiskDecision, RiskFusionScorer


class OptimizedInferenceEngine:
    """Low-latency real-time fraud inference over PyG graphs.

    Optimizations implemented:
    - Precomputed adjacency list for O(|subgraph|) k-hop ego extraction (vs. full-graph scan).
    - ``torch.inference_mode()`` execution with eval-locked model weights.
    - Bounded LRU score cache for repeated/hot entity scoring.
    - Optional INT8 dynamic quantization on Linear layers for CPU serving.
    - Rolling latency telemetry (p50 / p95 / p99).
    """

    def __init__(
        self,
        model: nn.Module,
        data: Data,
        account_ids: list[str],
        gbdt_probs: np.ndarray | None = None,
        motif_scores: dict[str, float] | None = None,
        scorer: RiskFusionScorer | None = None,
        k_hops: int = 2,
        max_neighbors_per_hop: int = 25,
        cache_size: int = 2048,
        use_int8: bool = False,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.k_hops = k_hops
        self.max_neighbors_per_hop = max_neighbors_per_hop
        self.cache_size = cache_size
        self.account_ids = list(account_ids)
        self.id_to_idx = {aid: i for i, aid in enumerate(self.account_ids)}
        self.gbdt_probs = gbdt_probs
        self.motif_scores = motif_scores or {}
        self.scorer = scorer or RiskFusionScorer()

        model = model.to(device)
        model.eval()
        if use_int8 and device == "cpu":
            model = torch.quantization.quantize_dynamic(
                model,
                {nn.Linear},
                dtype=torch.qint8,
            )
        self.model = model

        self.x = data.x.to(device)
        self.edge_index = data.edge_index.to(device)
        self.edge_attr = data.edge_attr.to(device) if getattr(data, "edge_attr", None) is not None else None

        # Precompute compact incoming adjacency for fast k-hop ego extraction
        ei_cpu = data.edge_index.detach().cpu().numpy()
        n_nodes = int(data.x.shape[0])
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
        for e_id in range(ei_cpu.shape[1]):
            u = int(ei_cpu[0, e_id])
            v = int(ei_cpu[1, e_id])
            adj[v].append((u, e_id))
        self._in_adj = adj

        # LRU cache and rolling telemetry
        self._cache: OrderedDict[int, float] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._latencies_ms: deque[float] = deque(maxlen=5000)

    def _extract_ego_subgraph(
        self,
        center_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
        """Extract a bounded k-hop incoming ego subgraph around ``center_idx``."""
        visited = {center_idx: 0}
        frontier = [center_idx]
        sub_edges_src: list[int] = []
        sub_edges_dst: list[int] = []
        sub_edge_ids: list[int] = []

        for _ in range(self.k_hops):
            next_frontier: list[int] = []
            for node in frontier:
                nbrs = self._in_adj[node]
                if len(nbrs) > self.max_neighbors_per_hop:
                    nbrs = nbrs[: self.max_neighbors_per_hop]
                dst_local = visited[node]
                for src, e_id in nbrs:
                    if src not in visited:
                        visited[src] = len(visited)
                        next_frontier.append(src)
                    sub_edges_src.append(visited[src])
                    sub_edges_dst.append(dst_local)
                    sub_edge_ids.append(e_id)
            frontier = next_frontier
            if not frontier:
                break

        node_ids = torch.tensor(list(visited.keys()), dtype=torch.long, device=self.device)
        x_sub = self.x[node_ids]
        if sub_edges_src:
            ei_sub = torch.tensor([sub_edges_src, sub_edges_dst], dtype=torch.long, device=self.device)
            ea_sub = self.edge_attr[sub_edge_ids] if self.edge_attr is not None else None
        else:
            ei_sub = torch.zeros((2, 0), dtype=torch.long, device=self.device)
            ea_sub = self.edge_attr[:0] if self.edge_attr is not None else None
        return x_sub, ei_sub, ea_sub, 0  # center node is always local index 0

    def _cache_get(self, idx: int) -> float | None:
        if idx in self._cache:
            self._cache.move_to_end(idx)
            self._cache_hits += 1
            return self._cache[idx]
        self._cache_misses += 1
        return None

    def _cache_put(self, idx: int, prob: float) -> None:
        if self.cache_size <= 0:
            return
        self._cache[idx] = prob
        self._cache.move_to_end(idx)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def score_gnn_prob_full_graph(self, node_idx: int) -> float:
        """Baseline eager-style full-graph forward pass for a single node."""
        with torch.inference_mode():
            logits = self.model(self.x, self.edge_index, edge_attr=self.edge_attr)
            return float(torch.sigmoid(logits[node_idx]).item())

    def score_gnn_prob_ego(self, node_idx: int, use_cache: bool = True) -> float:
        """Optimized k-hop ego-subgraph GNN scoring with optional LRU caching."""
        if use_cache:
            cached = self._cache_get(node_idx)
            if cached is not None:
                return cached

        x_sub, ei_sub, ea_sub, local_center = self._extract_ego_subgraph(node_idx)
        with torch.inference_mode():
            logits = self.model(x_sub, ei_sub, edge_attr=ea_sub)
            prob = float(torch.sigmoid(logits[local_center]).item())

        if use_cache:
            self._cache_put(node_idx, prob)
        return prob

    def score_account(self, account_id: str, use_cache: bool = True) -> RiskDecision:
        """Score a single account and return a calibrated ``RiskDecision``."""
        if account_id not in self.id_to_idx:
            raise KeyError(f"Unknown account_id: {account_id}")
        idx = self.id_to_idx[account_id]
        t0 = time.perf_counter()
        gnn_prob = self.score_gnn_prob_ego(idx, use_cache=use_cache)
        gbdt_prob = float(self.gbdt_probs[idx]) if self.gbdt_probs is not None else gnn_prob
        motif_score = float(self.motif_scores.get(account_id, 0.0))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(elapsed_ms)
        return self.scorer.score(
            account_id=account_id,
            gnn_prob=gnn_prob,
            gbdt_prob=gbdt_prob,
            motif_score=motif_score,
            latency_ms=elapsed_ms,
        )

    def score_batch(self, account_ids: list[str]) -> list[RiskDecision]:
        """Vectorized batch scoring over the full graph for high-throughput jobs."""
        t0 = time.perf_counter()
        indices = [self.id_to_idx[aid] for aid in account_ids]
        with torch.inference_mode():
            logits = self.model(self.x, self.edge_index, edge_attr=self.edge_attr)
            probs = torch.sigmoid(logits[indices]).detach().cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(len(account_ids), 1)

        decisions: list[RiskDecision] = []
        for aid, idx, gp in zip(account_ids, indices, probs):
            bp = float(self.gbdt_probs[idx]) if self.gbdt_probs is not None else float(gp)
            ms = float(self.motif_scores.get(aid, 0.0))
            decisions.append(
                self.scorer.score(
                    account_id=aid,
                    gnn_prob=float(gp),
                    gbdt_prob=bp,
                    motif_score=ms,
                    latency_ms=per_item_ms,
                )
            )
        return decisions

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return rolling latency percentiles and cache efficiency stats."""
        lats = np.array(self._latencies_ms, dtype=float) if self._latencies_ms else np.array([0.0])
        total_lookups = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_lookups) if total_lookups > 0 else 0.0
        return {
            "requests_recorded": len(self._latencies_ms),
            "cache_hit_rate": round(hit_rate, 4),
            "cache_entries": len(self._cache),
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
            "latency_p99_ms": round(float(np.percentile(lats, 99)), 3),
        }
