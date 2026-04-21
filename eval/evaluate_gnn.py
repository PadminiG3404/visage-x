"""Evaluation script for GNN baselines."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Tuple
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from src.data.graph_dataset import GraphSceneDataset
from src.models.gnn import GraphReasoner, RelationHead
from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.eval")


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
            neg_src = torch.randint(0, num_nodes, (1,)).item()
            neg_dst = torch.randint(0, num_nodes, (1,)).item()
            pairs.append((neg_src, neg_dst))
            labels.append(no_rel_id)

    pair_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    labels_t = torch.tensor(labels, dtype=torch.long)
    return pair_index, labels_t


def main() -> None:
    """
    Evaluate trained GNN model.

    Example:
        # Minimal usage
        # python eval/evaluate_gnn.py --task relation --dataset visualgenome
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="visualgenome", choices=["visualgenome", "gqa"])
    parser.add_argument("--task", default="relation", choices=["relation", "vqa"])
    parser.add_argument("--model_type", default="gat", choices=["gcn", "gat", "rgcn"])
    parser.add_argument("--neg_k", type=int, default=2)
    parser.add_argument("--checkpoint", default="checkpoints/gnn/best.pt")
    args = parser.parse_args()

    ds = GraphSceneDataset(args.dataset)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=Batch.from_data_list)

    relation_vocab = json.loads(Path("data/processed/relation_vocab.json").read_text(encoding="utf-8"))
    num_relations = len(relation_vocab)

    model = GraphReasoner(
        in_dim=ds[0].x.shape[1],
        hidden_dim=256,
        out_dim=num_relations if args.task == "relation" else 100,
        model_type=args.model_type,
        dropout=0.2,
        num_relations=num_relations,
    )

    relation_head = RelationHead(256, num_relations) if args.task == "relation" else None
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=False)

    model.eval()
    if relation_head:
        relation_head.eval()

    y_true: List[int] = []
    y_pred: List[int] = []

    for batch in loader:
        if args.task == "relation":
            pair_index, labels = _relation_pairs(batch, args.neg_k, relation_vocab["no_relation"])
            _, _, logits = model(batch, pair_index=pair_index, relation_head=relation_head)
            preds = torch.argmax(logits, dim=-1).tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(preds)
        else:
            if batch.y is None:
                raise ValueError("VQA task requires labels in dataset.")
            _, _, logits = model(batch)
            preds = torch.argmax(logits, dim=-1).tolist()
            y_true.extend(batch.y.tolist())
            y_pred.extend(preds)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    rel_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rel_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    rel_f1 = f1_score(y_true, y_pred, average="macro")

    results_path = Path("results/gnn_eval.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["accuracy", "macro_f1", "relation_precision", "relation_recall", "relation_f1"])
        writer.writerow([acc, macro_f1, rel_prec, rel_rec, rel_f1])

    LOGGER.info("Accuracy=%.4f | Macro-F1=%.4f", acc, macro_f1)
    LOGGER.info("Relation Precision=%.4f | Recall=%.4f | F1=%.4f", rel_prec, rel_rec, rel_f1)
    LOGGER.info("Confusion Matrix:\n%s", cm)


if __name__ == "__main__":
    main()
