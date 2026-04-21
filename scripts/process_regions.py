"""Run detection, region embedding, and scene graph creation pipeline."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.data.save_region_embeddings import RegionEmbeddingSaver
from src.models.detector import ObjectDetector
from src.models.perception import PerceptionModel
from src.models.scene_graph import SceneGraphBuilder, graph_to_json
from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.process")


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


def _load_region_meta(meta_path: Path) -> Dict[str, Any]:
    with open(meta_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _list_meta_files(meta_dir: Path) -> List[Path]:
    return sorted(meta_dir.glob("*.json"))


def main() -> None:
    """
    CLI entry point for processing regions into scene graphs.

    Example:
        # Minimal usage
        # python scripts/process_regions.py --dataset visualgenome --max_samples 1000 --top_k 36
    """
    parser = argparse.ArgumentParser(description="Process dataset into region embeddings and scene graphs.")
    parser.add_argument("--dataset", required=True, choices=["visualgenome"])
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--top_k", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default="data/raw", help="Root data directory")
    parser.add_argument("--processed", default="data/processed", help="Processed output directory")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_root = _resolve_dataset_root(args.root, args.dataset)
    processed_root = Path(args.processed)
    manifest_path = dataset_root / "subset_manifest.json"

    detector = ObjectDetector()
    perception = PerceptionModel()
    saver = RegionEmbeddingSaver(detector, perception)

    processed = saver.process_visualgenome(
        dataset_root=str(dataset_root),
        manifest_path=str(manifest_path),
        output_root=str(processed_root),
        top_k=args.top_k,
        max_samples=args.max_samples,
    )

    LOGGER.info("Region embeddings saved for %d samples", processed)

    graph_builder = SceneGraphBuilder()
    meta_dir = processed_root / "region_meta"
    scene_dir = processed_root / "scene_graphs"
    scene_dir.mkdir(parents=True, exist_ok=True)

    meta_files = _list_meta_files(meta_dir)
    if not meta_files:
        raise FileNotFoundError("No region metadata found; run region embedding first.")

    for meta_path in meta_files:
        meta = _load_region_meta(meta_path)
        graph = graph_builder.build(meta)
        graph_json = graph_to_json(graph)
        out_path = scene_dir / f"{meta['img_id']}.json"
        out_path.write_text(json.dumps(graph_json, indent=2), encoding="utf-8")

    LOGGER.info("Scene graphs written to %s", scene_dir)


if __name__ == "__main__":
    main()
