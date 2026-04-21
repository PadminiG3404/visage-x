"""Scene graph builder for region-level data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import networkx as nx
import torch


def _box_center(box: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _distance(box_a: List[float], box_b: List[float]) -> float:
    ax, ay = _box_center(box_a)
    bx, by = _box_center(box_b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


@dataclass
class SceneGraphBuilder:
    """
    Build scene graphs from region data.

    Args:
        mode: "rule" for heuristic relations or "supervised" for optional classifier.
        iou_threshold: IOU threshold for overlapping.
        near_threshold: Distance threshold for near relation.

    Example:
        # Minimal usage
        # builder = SceneGraphBuilder()
        # graph = builder.build(region_data)
    """

    mode: str = "rule"
    iou_threshold: float = 0.5
    near_threshold: float = 75.0

    def build(self, region_data: Dict[str, Any]) -> nx.DiGraph:
        """
        Build a directed scene graph.

        Args:
            region_data: Metadata with regions containing box/label/embedding_path.

        Returns:
            networkx.DiGraph with nodes and edges.
        """
        if self.mode not in {"rule", "supervised"}:
            raise ValueError("mode must be 'rule' or 'supervised'")

        graph = nx.DiGraph()
        if "img_id" in region_data:
            graph.graph["img_id"] = region_data["img_id"]
        regions = region_data.get("regions", [])

        for idx, region in enumerate(regions):
            graph.add_node(
                idx,
                id=idx,
                label=region.get("label", "unknown"),
                bbox=region.get("box"),
                embedding_path=region.get("embedding_path"),
            )

        if self.mode == "supervised":
            raise NotImplementedError("Supervised mode is optional and not implemented in Phase B.")

        for i in range(len(regions)):
            for j in range(len(regions)):
                if i == j:
                    continue
                box_i = regions[i].get("box")
                box_j = regions[j].get("box")
                if not box_i or not box_j:
                    continue

                relations = self._spatial_relations(box_i, box_j)
                for rel in relations:
                    graph.add_edge(i, j, relation=rel)

        return graph

    def _spatial_relations(self, box_a: List[float], box_b: List[float]) -> List[str]:
        relations: List[str] = []
        ax, ay = _box_center(box_a)
        bx, by = _box_center(box_b)

        if _iou(box_a, box_b) >= self.iou_threshold:
            relations.append("overlapping")

        if ax < bx:
            relations.append("left_of")
        elif ax > bx:
            relations.append("right_of")

        if ay < by:
            relations.append("above")
        elif ay > by:
            relations.append("below")

        if _distance(box_a, box_b) <= self.near_threshold:
            relations.append("near")

        return relations


def graph_to_json(graph: nx.DiGraph) -> Dict[str, Any]:
    """
    Serialize a scene graph to JSON-compatible dict.

    Example:
        # Minimal usage
        # graph_json = graph_to_json(graph)
    """
    nodes = [graph.nodes[n] for n in graph.nodes]
    edges = [
        {"source": u, "target": v, "relation": data.get("relation", "")}
        for u, v, data in graph.edges(data=True)
    ]
    return {"img_id": graph.graph.get("img_id"), "nodes": nodes, "edges": edges}


def json_to_graph(graph_json: Dict[str, Any]) -> nx.DiGraph:
    """
    Deserialize JSON into a graph.

    Example:
        # Minimal usage
        # graph = json_to_graph(graph_json)
    """
    graph = nx.DiGraph()
    for node in graph_json.get("nodes", []):
        graph.add_node(node.get("id"), **node)
    for edge in graph_json.get("edges", []):
        graph.add_edge(edge.get("source"), edge.get("target"), relation=edge.get("relation"))
    return graph
