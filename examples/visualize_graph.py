"""Visualize scene graph and bounding boxes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any, Dict

import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image, ImageDraw

from src.models.scene_graph import json_to_graph


def _draw_boxes(image: Image.Image, graph_json: Dict[str, Any]) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for node in graph_json.get("nodes", []):
        box = node.get("bbox")
        label = node.get("label", "")
        if not box:
            continue
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="blue", width=2)
        draw.text((x1, y1), label, fill="blue")
    return image


def _plot_graph(graph: nx.DiGraph) -> None:
    pos = nx.spring_layout(graph, seed=42)
    labels = {n: graph.nodes[n].get("label", str(n)) for n in graph.nodes}
    edge_labels = {(u, v): data.get("relation", "") for u, v, data in graph.edges(data=True)}
    nx.draw(graph, pos, with_labels=True, labels=labels, node_color="lightblue")
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)


def main() -> None:
    """
    Visualize image boxes and scene graph.

    Example:
        # Minimal usage
        # python examples/visualize_graph.py --img data/raw/visualgenome/images/1.jpg --graph data/processed/scene_graphs/1.json
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--output", default="outputs/graph_vis.png")
    args = parser.parse_args()

    img_path = Path(args.img)
    graph_path = Path(args.graph)
    if not img_path.exists() or not graph_path.exists():
        raise FileNotFoundError("Image or graph path not found.")

    with open(graph_path, "r", encoding="utf-8") as handle:
        graph_json = json.load(handle)

    image = Image.open(img_path).convert("RGB")
    vis = _draw_boxes(image.copy(), graph_json)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(output_path)

    graph = json_to_graph(graph_json)
    plt.figure(figsize=(6, 4))
    _plot_graph(graph)
    plt.show()


if __name__ == "__main__":
    main()
