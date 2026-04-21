"""Create deterministic subset manifests for datasets."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.subset")

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _sample(ids: List[str], seed: int, n: int) -> List[str]:
    rng = random.Random(seed)
    ids = list(ids)
    rng.shuffle(ids)
    return ids[: min(n, len(ids))]


def _image_ids_from_dir(images_dir: Path) -> List[str]:
    if not images_dir.exists():
        return []
    return [p.stem for p in images_dir.glob("**/*") if p.suffix.lower() in IMAGE_EXTS]


def _image_ids_visualgenome(dataset_root: Path) -> List[str]:
    image_data = dataset_root / "image_data.json"
    if not image_data.exists():
        image_data = dataset_root / "annotations" / "image_data.json"
    if image_data.exists():
        with open(image_data, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        ids = [str(item.get("image_id")) for item in data if "image_id" in item]
        return [i for i in ids if i is not None]

    ids = _image_ids_from_dir(dataset_root / "images")
    ids += _image_ids_from_dir(dataset_root / "images" / "VG_100K")
    ids += _image_ids_from_dir(dataset_root / "images" / "VG_100K_2")
    return ids


def _image_ids_gqa(dataset_root: Path) -> List[str]:
    questions_dir = dataset_root / "questions"
    if questions_dir.exists():
        json_files = sorted(questions_dir.glob("*.json"))
        if json_files:
            with open(json_files[0], "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                ids = [str(v.get("imageId")) for v in data.values() if isinstance(v, dict) and "imageId" in v]
                return [i for i in ids if i is not None]
    return _image_ids_from_dir(dataset_root / "images")


def _image_ids_esnli_ve(dataset_root: Path) -> List[str]:
    return _image_ids_from_dir(dataset_root / "images")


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


def main() -> None:
    """
    CLI entry point for subset manifest creation.

    Example:
        # Minimal usage
        # python scripts/download_subset.py --dataset visualgenome --seed 42 --n 1000
    """
    parser = argparse.ArgumentParser(description="Create subset manifest for datasets.")
    parser.add_argument("--dataset", required=True, choices=["visualgenome", "gqa", "esnli_ve"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--root", default="data/raw", help="Root data directory")
    args = parser.parse_args()

    dataset_root = _resolve_dataset_root(args.root, args.dataset)
    dataset_root.mkdir(parents=True, exist_ok=True)

    if args.dataset == "visualgenome":
        image_ids = _image_ids_visualgenome(dataset_root)
    elif args.dataset == "gqa":
        image_ids = _image_ids_gqa(dataset_root)
    else:
        image_ids = _image_ids_esnli_ve(dataset_root)

    if not image_ids:
        raise FileNotFoundError(
            "No image ids found. Ensure dataset is downloaded under data/raw/<dataset>/."
        )

    subset_ids = _sample(image_ids, args.seed, args.n)
    manifest = {
        "dataset": args.dataset,
        "seed": args.seed,
        "n": len(subset_ids),
        "image_ids": subset_ids,
    }

    manifest_path = dataset_root / "subset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Subset manifest written to %s", manifest_path)


if __name__ == "__main__":
    main()
