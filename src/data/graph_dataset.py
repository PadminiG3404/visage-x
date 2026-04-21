"""Graph dataset loader for Visual Genome and GQA ground-truth scene graphs."""
from __future__ import annotations

import argparse
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.graph-dataset")

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_dataset_root(root: str, dataset: str) -> Path:
    root_path = Path(root) / dataset
    if root_path.exists():
        return root_path
    if dataset == "visualgenome":
        alt = REPO_ROOT.parent / "VisualGenome"
        if alt.exists():
            return alt
    if dataset == "gqa":
        alt = REPO_ROOT.parent / "GQA"
        if alt.exists():
            return alt
    return root_path


def _bbox_features(box: Dict[str, Any]) -> List[float]:
    x = float(box.get("x", 0.0))
    y = float(box.get("y", 0.0))
    w = float(box.get("w", 0.0))
    h = float(box.get("h", 0.0))
    x2 = x + w
    y2 = y + h
    area = w * h
    return [x, y, x2, y2, w, h, area]


def _stable_id(text: str, modulo: int = 100000) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest, 16) % modulo


def _load_visual_genome_scene_graphs(root: Path) -> List[Dict[str, Any]]:
    scene_path = root / "scene_graphs.json"
    if not scene_path.exists():
        scene_path = root / "annotations" / "scene_graphs.json"
    if not scene_path.exists():
        raise FileNotFoundError(f"scene_graphs.json not found at {scene_path}")
    with open(scene_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_gqa_scene_graphs(root: Path) -> List[Dict[str, Any]]:
    graph_path = root / "sceneGraphs" / "train_sceneGraphs.json"
    if not graph_path.exists():
        graph_path = root / "sceneGraphs" / "val_sceneGraphs.json"
    if not graph_path.exists():
        raise FileNotFoundError("GQA sceneGraphs not found.")
    with open(graph_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_relation_vocab(graphs: List[Dict[str, Any]], out_path: Path) -> Dict[str, int]:
    relations: Dict[str, int] = {"no_relation": 0}
    for graph in graphs:
        rels = graph.get("relationships", []) or graph.get("edges", [])
        for rel in rels:
            name = rel.get("predicate") or rel.get("relation") or ""
            if not name:
                continue
            if name not in relations:
                relations[name] = len(relations)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(relations, indent=2), encoding="utf-8")
    return relations


def _load_relation_vocab(path: Path) -> Optional[Dict[str, int]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass
class GraphSceneDataset(Dataset):
    """
    Dataset that converts ground-truth scene graphs into PyG Data.

    Args:
        graph_dir: Root directory of dataset graphs or dataset name (visualgenome/gqa).
        annotations_file: Optional path to QA annotations for VQA task.
        relation_vocab_path: Path to relation vocab JSON.
        max_samples: Optional cap on number of graphs.

    Example:
        # Minimal usage
        # ds = GraphSceneDataset("visualgenome")
        # data = ds[0]
    """

    graph_dir: str
    annotations_file: Optional[str] = None
    relation_vocab_path: str = "data/processed/relation_vocab.json"
    max_samples: Optional[int] = None

    def __post_init__(self) -> None:
        root = _resolve_dataset_root("data/raw", self.graph_dir)
        if root.exists() and (root / "annotations").exists() or (root / "scene_graphs.json").exists():
            self._dataset = "visualgenome"
            self._graphs = _load_visual_genome_scene_graphs(root)
        elif root.exists() and (root / "sceneGraphs").exists():
            self._dataset = "gqa"
            self._graphs = _load_gqa_scene_graphs(root)
        else:
            raise FileNotFoundError("Could not resolve scene graph data.")

        if self.max_samples is not None:
            self._graphs = self._graphs[: self.max_samples]

        self._relation_vocab_path = Path(self.relation_vocab_path)
        vocab = _load_relation_vocab(self._relation_vocab_path)
        if vocab is None:
            vocab = _build_relation_vocab(self._graphs, self._relation_vocab_path)
        self._relation_vocab = vocab

        self._qa_map = self._load_annotations(self.annotations_file)

    def __len__(self) -> int:
        return len(self._graphs)

    def __getitem__(self, idx: int) -> Data:
        graph = self._graphs[idx]

        if self._dataset == "visualgenome":
            nodes, node_labels, bboxes = self._parse_vg_nodes(graph)
            edges, edge_attr = self._parse_vg_edges(graph, nodes)
            img_id = str(graph.get("image_id"))
        else:
            nodes, node_labels, bboxes = self._parse_gqa_nodes(graph)
            edges, edge_attr, img_id = self._parse_gqa_edges(graph, nodes)

        x = torch.tensor(bboxes, dtype=torch.float32)
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.tensor(edge_attr, dtype=torch.long) if edge_attr else torch.empty((0,), dtype=torch.long)
        node_label_ids = torch.tensor(node_labels, dtype=torch.long)

        y = None
        meta = {"img_id": img_id}
        if img_id in self._qa_map:
            qa = self._qa_map[img_id]
            meta.update(qa)
            if "label" in qa:
                y = torch.tensor(qa["label"], dtype=torch.long)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.node_label_ids = node_label_ids
        data.y = y
        data.meta = meta
        return data

    def _load_annotations(self, annotations_file: Optional[str]) -> Dict[str, Dict[str, Any]]:
        if not annotations_file:
            return {}
        path = Path(annotations_file)
        if not path.exists():
            raise FileNotFoundError(f"annotations_file not found: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        qa_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(data, list):
            for item in data:
                img_id = str(item.get("image_id") or item.get("img_id"))
                qa_map[img_id] = item
        elif isinstance(data, dict):
            for key, item in data.items():
                img_id = str(item.get("image_id") or item.get("img_id") or key)
                qa_map[img_id] = item
        return qa_map

    def _parse_vg_nodes(self, graph: Dict[str, Any]) -> Tuple[Dict[int, int], List[int], List[List[float]]]:
        nodes: Dict[int, int] = {}
        node_labels: List[int] = []
        bboxes: List[List[float]] = []
        objects = graph.get("objects", [])
        for idx, obj in enumerate(objects):
            obj_id = obj.get("object_id", idx)
            nodes[obj_id] = idx
            name = (obj.get("names") or ["unknown"])[0]
            label_id = _stable_id(name)
            node_labels.append(label_id)
            bboxes.append(_bbox_features(obj))
        return nodes, node_labels, bboxes

    def _parse_vg_edges(self, graph: Dict[str, Any], nodes: Dict[int, int]) -> Tuple[List[List[int]], List[int]]:
        edges: List[List[int]] = []
        edge_attr: List[int] = []
        for rel in graph.get("relationships", []):
            src = nodes.get(rel.get("subject_id"))
            dst = nodes.get(rel.get("object_id"))
            if src is None or dst is None:
                continue
            predicate = rel.get("predicate", "")
            rel_id = self._relation_vocab.get(predicate, 0)
            edges.append([src, dst])
            edge_attr.append(rel_id)
        return edges, edge_attr

    def _parse_gqa_nodes(self, graph: Dict[str, Any]) -> Tuple[Dict[str, int], List[int], List[List[float]]]:
        nodes: Dict[str, int] = {}
        node_labels: List[int] = []
        bboxes: List[List[float]] = []
        objects = graph.get("objects", {})
        for idx, (obj_id, obj) in enumerate(objects.items()):
            nodes[obj_id] = idx
            name = obj.get("name", "unknown")
            label_id = _stable_id(name)
            node_labels.append(label_id)
            bboxes.append(_bbox_features(obj))
        return nodes, node_labels, bboxes

    def _parse_gqa_edges(self, graph: Dict[str, Any], nodes: Dict[str, int]) -> Tuple[List[List[int]], List[int], str]:
        edges: List[List[int]] = []
        edge_attr: List[int] = []
        img_id = str(graph.get("imageId") or graph.get("image_id") or "")
        relationships = graph.get("relationships", {})
        for src_id, rels in relationships.items():
            for rel in rels:
                dst_id = rel.get("object")
                predicate = rel.get("name", "")
                if src_id not in nodes or dst_id not in nodes:
                    continue
                edges.append([nodes[src_id], nodes[dst_id]])
                edge_attr.append(self._relation_vocab.get(predicate, 0))
        return edges, edge_attr, img_id


def main() -> None:
    """
    Validate dataset loading and report basic statistics.

    Example:
        # Minimal usage
        # python -m src.data.graph_dataset
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="visualgenome", choices=["visualgenome", "gqa"])
    parser.add_argument("--max_samples", type=int, default=200)
    args = parser.parse_args()

    ds = GraphSceneDataset(args.dataset, max_samples=args.max_samples)
    node_counts = []
    edge_counts = []
    for item in ds:
        node_counts.append(item.x.shape[0])
        edge_counts.append(item.edge_index.shape[1])

    avg_nodes = sum(node_counts) / len(node_counts) if node_counts else 0
    avg_edges = sum(edge_counts) / len(edge_counts) if edge_counts else 0

    print(f"graphs: {len(ds)}")
    print(f"avg nodes: {avg_nodes:.2f}")
    print(f"avg edges: {avg_edges:.2f}")
    if len(ds) > 0:
        print(f"node feature dim: {ds[0].x.shape[1]}")


if __name__ == "__main__":
    main()
