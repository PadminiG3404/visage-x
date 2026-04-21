"""Training pipeline for GNN baselines."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from src.data.graph_dataset import GraphSceneDataset
from src.models.gnn import GraphReasoner, RelationHead
from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.train")


@dataclass
class TrainConfig:
    """Training configuration."""

    hidden_dim: int = 256
    num_layers: int = 2
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-3
    dropout: float = 0.2
    patience: int = 5
    seed: int = 42


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _split_indices(n: int, val_ratio: float = 0.2) -> Tuple[List[int], List[int]]:
    indices = list(range(n))
    random.shuffle(indices)
    split = int(n * (1 - val_ratio))
    return indices[:split], indices[split:]


def _relation_pairs(data: Batch, neg_k: int, no_rel_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    edge_index = data.edge_index
    edge_attr = data.edge_attr
    num_nodes = data.x.shape[0]

    pairs = []
    labels = []
    for i in range(edge_index.shape[1]):
        src = edge_index[0, i].item()
        dst = edge_index[1, i].item()
        pairs.append((src, dst))
        labels.append(edge_attr[i].item())

        for _ in range(neg_k):
            neg_src = random.randint(0, num_nodes - 1)
            neg_dst = random.randint(0, num_nodes - 1)
            pairs.append((neg_src, neg_dst))
            labels.append(no_rel_id)

    pair_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    labels_t = torch.tensor(labels, dtype=torch.long)
    return pair_index, labels_t


def main() -> None:
    """
    Train GNN model.

    Example:
        # Minimal usage
        # python train/train_gnn.py --task relation --dataset visualgenome
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="visualgenome", choices=["visualgenome", "gqa"])
    parser.add_argument("--task", default="relation", choices=["relation", "vqa"])
    parser.add_argument("--model_type", default="gat", choices=["gcn", "gat", "rgcn"])
    parser.add_argument("--neg_k", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--relation_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--curriculum", action="store_true")
    args = parser.parse_args()

    _seed_everything(args.seed)

    ds = GraphSceneDataset(args.dataset, max_samples=args.max_samples)
    train_idx, val_idx = _split_indices(len(ds))
    train_ds = [ds[i] for i in train_idx]
    val_ds = [ds[i] for i in val_idx]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=Batch.from_data_list)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=Batch.from_data_list)

    relation_vocab_path = Path("data/processed/relation_vocab.json")
    relation_vocab = json.loads(relation_vocab_path.read_text(encoding="utf-8"))
    num_relations = len(relation_vocab)

    model = GraphReasoner(
        in_dim=train_ds[0].x.shape[1],
        hidden_dim=256,
        out_dim=num_relations if args.task == "relation" else 100,
        model_type=args.model_type,
        dropout=0.2,
        num_relations=num_relations,
    )

    relation_head = RelationHead(256, num_relations)

    optimizer = torch.optim.Adam(list(model.parameters()) + list(relation_head.parameters()), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_val = float("inf")
    patience = 0
    ckpt_dir = Path("checkpoints/gnn")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(task: str) -> float:
        model.train()
        relation_head.train()
        total = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            if task == "relation":
                pair_index, labels = _relation_pairs(batch, args.neg_k, relation_vocab["no_relation"])
                _, _, logits = model(batch, pair_index=pair_index, relation_head=relation_head)
                loss = loss_fn(logits, labels)
            else:
                if batch.y is None:
                    raise ValueError("VQA task requires labels in dataset.")
                _, _, logits = model(batch)
                loss = loss_fn(logits, batch.y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / max(1, len(train_loader))

    def eval_epoch(task: str) -> float:
        model.eval()
        relation_head.eval()
        total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if task == "relation":
                    pair_index, labels = _relation_pairs(batch, args.neg_k, relation_vocab["no_relation"])
                    _, _, logits = model(batch, pair_index=pair_index, relation_head=relation_head)
                    loss = loss_fn(logits, labels)
                else:
                    if batch.y is None:
                        raise ValueError("VQA task requires labels in dataset.")
                    _, _, logits = model(batch)
                    loss = loss_fn(logits, batch.y)
                total += loss.item()
        return total / max(1, len(val_loader))

    def run_training(task: str, epochs: int) -> None:
        nonlocal best_val, patience
        for epoch in range(epochs):
            avg_train = train_epoch(task)
            avg_val = eval_epoch(task)
            LOGGER.info("Epoch %d | train=%.4f | val=%.4f", epoch + 1, avg_train, avg_val)
            torch.save({"model": model.state_dict()}, ckpt_dir / "last.pt")
            if avg_val < best_val:
                best_val = avg_val
                torch.save({"model": model.state_dict()}, ckpt_dir / "best.pt")
                patience = 0
            else:
                patience += 1
                if patience >= 5:
                    LOGGER.info("Early stopping.")
                    break

    if args.task == "relation":
        run_training("relation", args.epochs)
    else:
        if args.curriculum:
            LOGGER.info("Stage 1: relation pretraining")
            run_training("relation", args.relation_epochs)
            for param in model.parameters():
                param.requires_grad = False
            for param in model.mlp.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(model.mlp.parameters(), lr=1e-3)
        LOGGER.info("Stage 2: graph-to-answer")
        run_training("vqa", args.epochs)


if __name__ == "__main__":
    main()
