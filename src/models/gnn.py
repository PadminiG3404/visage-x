"""Graph neural network models for reasoning baselines."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, RGCNConv, global_max_pool, global_mean_pool


@dataclass(eq=False)
class GraphReasoner(nn.Module):
    """
    Graph reasoning model supporting GCN, GAT, and R-GCN.

    Args:
        in_dim: Input feature dimension (bbox features + optional embeddings).
        hidden_dim: Hidden dimension.
        out_dim: Output dimension (number of classes for VQA).
        model_type: "gcn", "gat", or "rgcn".
        dropout: Dropout probability.
        num_relations: Number of relation types (for R-GCN).
        pool: "mean" or "max".
        num_node_labels: Size of node label vocab.
        node_emb_dim: Embedding size for node labels.

    Example:
        # Minimal usage
        # model = GraphReasoner(7, 256, 100)
    """

    in_dim: int
    hidden_dim: int
    out_dim: int
    model_type: str = "gat"
    dropout: float = 0.2
    num_relations: int = 1
    pool: str = "mean"
    num_node_labels: int = 100000
    node_emb_dim: int = 128

    def __post_init__(self) -> None:
        super().__init__()
        self.node_embedding = nn.Embedding(self.num_node_labels, self.node_emb_dim)
        self.input_dim = self.in_dim + self.node_emb_dim

        if self.model_type == "gcn":
            self.conv1 = GCNConv(self.input_dim, self.hidden_dim)
            self.conv2 = GCNConv(self.hidden_dim, self.hidden_dim)
        elif self.model_type == "gat":
            self.conv1 = GATConv(self.input_dim, self.hidden_dim, heads=2, concat=False)
            self.conv2 = GATConv(self.hidden_dim, self.hidden_dim, heads=2, concat=False)
        elif self.model_type == "rgcn":
            self.conv1 = RGCNConv(self.input_dim, self.hidden_dim, num_relations=self.num_relations)
            self.conv2 = RGCNConv(self.hidden_dim, self.hidden_dim, num_relations=self.num_relations)
        else:
            raise ValueError("model_type must be one of: gcn, gat, rgcn")

        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.out_dim),
        )

    def forward(
        self,
        data,
        pair_index: Optional[torch.Tensor] = None,
        relation_head: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            data: PyG Data object.
            pair_index: Optional tensor [2, P] of node pairs for relation task.
            relation_head: Optional head for relation classification.

        Returns:
            node_embs, graph_emb, logits (graph logits or relation logits if provided).
        """
        x = data.x
        node_ids = getattr(data, "node_label_ids", None)
        if node_ids is None:
            raise ValueError("data.node_label_ids is required")
        node_embed = self.node_embedding(node_ids)
        x = torch.cat([x, node_embed], dim=-1)

        if isinstance(self.conv1, RGCNConv):
            edge_type = data.edge_attr
            h = self.conv1(x, data.edge_index, edge_type)
            h = torch.relu(h)
            h = nn.functional.dropout(h, p=self.dropout, training=self.training)
            h = self.conv2(h, data.edge_index, edge_type)
        else:
            h = self.conv1(x, data.edge_index)
            h = torch.relu(h)
            h = nn.functional.dropout(h, p=self.dropout, training=self.training)
            h = self.conv2(h, data.edge_index)

        if self.pool == "max":
            graph_emb = global_max_pool(h, data.batch)
        else:
            graph_emb = global_mean_pool(h, data.batch)

        logits = None
        if pair_index is not None and relation_head is not None:
            src = h[pair_index[0]]
            dst = h[pair_index[1]]
            logits = relation_head(torch.cat([src, dst], dim=-1))
        else:
            logits = self.mlp(graph_emb)

        return h, graph_emb, logits


class RelationHead(nn.Module):
    """
    Simple relation classifier head.

    Example:
        # Minimal usage
        # head = RelationHead(256, 50)
    """

    def __init__(self, hidden_dim: int, num_relations: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_relations),
        )

    def forward(self, pair_emb: torch.Tensor) -> torch.Tensor:
        return self.net(pair_emb)
