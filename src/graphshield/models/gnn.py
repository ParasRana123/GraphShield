"""PyTorch Geometric GNN architectures for financial fraud detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv


class FraudGCN(nn.Module):
    """Residual multi-layer GCN with LayerNorm and dropout for node-level fraud scoring."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.num_layers = max(2, num_layers)
        self.dropout = dropout

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(self.num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h0 = F.gelu(self.input_proj(x))
        h = h0
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index)
            h_new = norm(h_new)
            h_new = F.gelu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h + h_new  # residual connection mitigates oversmoothing
        return torch.cat([h, h0], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        emb = self.encode(x, edge_index)
        return self.head(emb).squeeze(-1)


class FraudGAT(nn.Module):
    """Edge-aware multi-head GATv2 network with residual skips and LayerNorm.

    Supports returning edge attention weights for analyst explainability.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.30,
        edge_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_layers = max(2, num_layers)
        self.dropout = dropout
        self.edge_dim = edge_dim
        head_dim = max(8, hidden_dim // heads)
        out_dim = head_dim * heads

        self.input_proj = nn.Linear(in_dim, out_dim)
        self.convs = nn.ModuleList(
            [
                GATv2Conv(
                    in_channels=out_dim,
                    out_channels=head_dim,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    edge_dim=edge_dim,
                    add_self_loops=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(out_dim) for _ in range(self.num_layers)])
        self.head = nn.Sequential(
            nn.Linear(out_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        return_attention_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h0 = F.elu(self.input_proj(x))
        h = h0
        attn_out: tuple[torch.Tensor, torch.Tensor] | None = None
        use_edge_attr = edge_attr if (self.edge_dim is not None and edge_attr is not None) else None

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            is_last = i == len(self.convs) - 1
            if return_attention_weights and is_last:
                h_new, attn_out = conv(
                    h,
                    edge_index,
                    edge_attr=use_edge_attr,
                    return_attention_weights=True,
                )
            else:
                h_new = conv(h, edge_index, edge_attr=use_edge_attr)
            h_new = norm(h_new)
            h_new = F.elu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h + h_new

        logits = self.head(torch.cat([h, h0], dim=-1)).squeeze(-1)
        if return_attention_weights and attn_out is not None:
            return logits, attn_out
        return logits


class FraudGraphSAGE(nn.Module):
    """Inductive residual GraphSAGE model suited for low-latency k-hop inference."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.num_layers = max(2, num_layers)
        self.dropout = dropout

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([SAGEConv(hidden_dim, hidden_dim, aggr="mean") for _ in range(self.num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h0 = F.gelu(self.input_proj(x))
        h = h0
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index)
            h_new = norm(h_new)
            h_new = F.gelu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h + h_new
        return self.head(torch.cat([h, h0], dim=-1)).squeeze(-1)


def build_gnn_model(
    arch: str,
    in_dim: int,
    hidden_dim: int = 64,
    num_layers: int = 3,
    dropout: float = 0.30,
    gat_heads: int = 4,
    edge_dim: int | None = None,
) -> nn.Module:
    """Factory function for GraphShield GNN backbones."""
    name = arch.lower()
    if name == "gcn":
        return FraudGCN(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if name == "gat":
        return FraudGAT(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=gat_heads,
            dropout=dropout,
            edge_dim=edge_dim,
        )
    if name in ("sage", "graphsage"):
        return FraudGraphSAGE(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    raise ValueError(f"Unknown GNN architecture: {arch!r}. Expected 'gcn', 'gat', or 'sage'.")
