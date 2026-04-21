"""Save region embeddings for detected objects."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import sys

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.detector import ObjectDetector
from src.models.perception import PerceptionModel
from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.region-embs")


def _load_captions_visualgenome(dataset_root: Path) -> Dict[str, List[str]]:
    region_path = dataset_root / "region_descriptions.json"
    if not region_path.exists():
        region_path = dataset_root / "annotations" / "region_descriptions.json"
    if not region_path.exists():
        return {}
    with open(region_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    captions: Dict[str, List[str]] = {}
    for item in data:
        image_id = str(item.get("image_id"))
        phrases = [r.get("phrase", "") for r in item.get("regions", []) if r.get("phrase")]
        if phrases:
            captions[image_id] = phrases
    return captions


def _load_manifest(manifest_path: Path) -> List[str]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Subset manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return [str(i) for i in data.get("image_ids", [])]


def _image_path(dataset_root: Path, image_id: str) -> Optional[Path]:
    for ext in (".jpg", ".jpeg", ".png"):
        candidates = [
            dataset_root / "images" / f"{image_id}{ext}",
            dataset_root / "images" / "VG_100K" / f"{image_id}{ext}",
            dataset_root / "images" / "VG_100K_2" / f"{image_id}{ext}",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return None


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


def _save_embeddings(
    img_id: str,
    boxes: List[List[int]],
    labels: List[str],
    scores: torch.Tensor,
    embeddings: torch.Tensor,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    regions = []
    for idx, (box, label, score, emb) in enumerate(zip(boxes, labels, scores, embeddings)):
        emb_path = out_dir / f"{img_id}_reg{idx}.pt"
        torch.save(emb.to(dtype=torch.float16), emb_path)
        regions.append(
            {
                "box": [float(v) for v in box],
                "label": label,
                "score": float(score),
                "embedding_path": str(emb_path.as_posix()),
            }
        )
    return regions


@dataclass
class RegionEmbeddingSaver:
    """
    Pipeline to detect objects, encode regions, and save embeddings.

    Args:
        detector: Object detector instance.
        perception: Perception model instance.
        batch_size: Batch size for region encoding.

    Example:
        # Minimal usage
        # saver = RegionEmbeddingSaver(ObjectDetector(), PerceptionModel())
        # saver.process_visualgenome("data/raw/visualgenome", "data/raw/visualgenome/subset_manifest.json")
    """

    detector: ObjectDetector
    perception: PerceptionModel
    batch_size: int = 16

    def process_visualgenome(
        self,
        dataset_root: str,
        manifest_path: str,
        output_root: str,
        top_k: int = 36,
        max_samples: Optional[int] = None,
    ) -> int:
        """
        Process Visual Genome images and save region embeddings.

        Returns:
            Number of processed samples.
        """
        dataset_root = Path(dataset_root)
        output_root = Path(output_root)
        captions = _load_captions_visualgenome(dataset_root)
        image_ids = _load_manifest(Path(manifest_path))

        processed = 0
        for image_id in image_ids:
            if max_samples is not None and processed >= max_samples:
                break
            img_path = _image_path(dataset_root, image_id)
            if not img_path:
                LOGGER.warning("Image not found for id %s", image_id)
                continue

            image = Image.open(img_path).convert("RGB")
            boxes_t, labels, scores = self.detector.detect(image, top_k=top_k)
            boxes = boxes_t.int().tolist()
            if not boxes:
                continue

            embeddings = self.perception.encode_regions(image, boxes, batch_size=self.batch_size)
            regions = _save_embeddings(
                image_id,
                boxes,
                labels,
                scores,
                embeddings,
                output_root / "embs",
            )

            meta = {
                "img_id": str(image_id),
                "regions": regions,
                "captions": captions.get(str(image_id), []),
            }
            meta_path = output_root / "region_meta" / f"{image_id}.json"
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            processed += 1

        return processed


def main() -> None:
    """
    CLI entry point for saving region embeddings.

    Example:
        # Minimal usage
        # python src/data/save_region_embeddings.py --dataset visualgenome --max_samples 10
    """
    parser = argparse.ArgumentParser(description="Save region embeddings for datasets.")
    parser.add_argument("--dataset", required=True, choices=["visualgenome"])
    parser.add_argument("--max_samples", type=int, default=10)
    parser.add_argument("--top_k", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default="data/raw", help="Root data directory")
    parser.add_argument("--processed", default="data/processed", help="Processed output directory")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    dataset_root = _resolve_dataset_root(args.root, args.dataset)
    manifest_path = dataset_root / "subset_manifest.json"

    detector = ObjectDetector()
    perception = PerceptionModel()
    saver = RegionEmbeddingSaver(detector, perception)
    saver.process_visualgenome(
        dataset_root=str(dataset_root),
        manifest_path=str(manifest_path),
        output_root=args.processed,
        top_k=args.top_k,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
