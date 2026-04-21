"""Dataset download utilities for visage-x."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.logging import get_logger

LOGGER = get_logger("visage-x.download")

VISUAL_GENOME_URLS = [
    "https://visualgenome.org/api/v0/api_home.html",
    "https://visualgenome.org/api/v0/download/",
]

GQA_URLS = [
    "https://cs.stanford.edu/people/dorarad/gqa/download.html",
]

ESNLI_VE_URLS = [
    "https://github.com/esnli/esnli",
    "https://github.com/skyblue98/e-SNLI-VE",
]


def _write_urls(dataset_dir: Path, urls: List[str]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    url_file = dataset_dir / "SOURCE_URLS.txt"
    url_file.write_text("\n".join(urls), encoding="utf-8")
    for url in urls:
        LOGGER.info("Source URL: %s", url)


def _maybe_write_subset_manifest(dataset_dir: Path, seed: int, n: int) -> None:
    """
    Attempt to create a subset manifest if images are present.
    """
    images_dir = dataset_dir / "images"
    if not images_dir.exists():
        LOGGER.info("No images folder found; skipping subset manifest creation.")
        return

    image_ids = sorted([p.stem for p in images_dir.glob("**/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not image_ids:
        LOGGER.info("No image files found; skipping subset manifest creation.")
        return

    manifest = {
        "dataset": dataset_dir.name,
        "seed": seed,
        "n": min(n, len(image_ids)),
        "image_ids": image_ids[: min(n, len(image_ids))],
    }
    (dataset_dir / "subset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Subset manifest written to %s", dataset_dir / "subset_manifest.json")


def download_visual_genome(out_dir: str, subset: bool = False, seed: int = 42, n: int = 1000) -> None:
    """
    Prepare Visual Genome dataset folder and instructions.

    Args:
        out_dir: Output root directory.
        subset: Whether to attempt a small subset manifest.
        seed: Random seed for subset selection.
        n: Subset size.

    Example:
        # Minimal usage
        # download_visual_genome("data/raw")
    """
    dataset_dir = Path(out_dir) / "visualgenome"
    _write_urls(dataset_dir, VISUAL_GENOME_URLS)

    instructions = (
        "Download Visual Genome annotations and images manually from the links in SOURCE_URLS.txt.\n"
        "Supported layouts:\n"
        "1) data/raw/visualgenome/ with image_data.json + scene_graphs.json at root and images/ folder.\n"
        "2) VisualGenome/ with annotations/ (image_data.json, scene_graphs.json, region_descriptions.json)\n"
        "   and images/VG_100K or images/VG_100K_2.\n"
    )
    (dataset_dir / "README.md").write_text(instructions, encoding="utf-8")
    LOGGER.info("Visual Genome instructions written to %s", dataset_dir / "README.md")

    if subset:
        _maybe_write_subset_manifest(dataset_dir, seed, n)


def download_gqa(out_dir: str, subset: bool = False, seed: int = 42, n: int = 1000) -> None:
    """
    Prepare GQA dataset folder and instructions.

    Args:
        out_dir: Output root directory.
        subset: Whether to attempt a small subset manifest.
        seed: Random seed for subset selection.
        n: Subset size.

    Example:
        # Minimal usage
        # download_gqa("data/raw")
    """
    dataset_dir = Path(out_dir) / "gqa"
    _write_urls(dataset_dir, GQA_URLS)

    instructions = (
        "Download GQA questions and images manually from the links in SOURCE_URLS.txt.\n"
        "Place questions under data/raw/gqa/questions/ and images under data/raw/gqa/images/.\n"
    )
    (dataset_dir / "README.md").write_text(instructions, encoding="utf-8")
    LOGGER.info("GQA instructions written to %s", dataset_dir / "README.md")

    if subset:
        _maybe_write_subset_manifest(dataset_dir, seed, n)


def download_esnli_ve(out_dir: str, subset: bool = False, seed: int = 42, n: int = 1000) -> None:
    """
    Prepare e-SNLI-VE dataset folder and instructions.

    Args:
        out_dir: Output root directory.
        subset: Whether to attempt a small subset manifest.
        seed: Random seed for subset selection.
        n: Subset size.

    Example:
        # Minimal usage
        # download_esnli_ve("data/raw")
    """
    dataset_dir = Path(out_dir) / "esnli_ve"
    _write_urls(dataset_dir, ESNLI_VE_URLS)

    instructions = (
        "Download e-SNLI-VE annotations and images manually from the links in SOURCE_URLS.txt.\n"
        "Place files under data/raw/esnli_ve/.\n"
    )
    (dataset_dir / "README.md").write_text(instructions, encoding="utf-8")
    LOGGER.info("e-SNLI-VE instructions written to %s", dataset_dir / "README.md")

    if subset:
        _maybe_write_subset_manifest(dataset_dir, seed, n)


def main() -> None:
    """
    CLI entry point for dataset download helpers.

    Example:
        # Minimal usage
        # python src/data/download_datasets.py --dataset visualgenome --out_dir data/raw
    """
    parser = argparse.ArgumentParser(description="Dataset download helpers")
    parser.add_argument("--dataset", choices=["visualgenome", "gqa", "esnli_ve", "all"], required=True)
    parser.add_argument("--out_dir", default="data/raw")
    parser.add_argument("--subset", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    if args.dataset in {"visualgenome", "all"}:
        download_visual_genome(args.out_dir, subset=args.subset, seed=args.seed, n=args.n)
    if args.dataset in {"gqa", "all"}:
        download_gqa(args.out_dir, subset=args.subset, seed=args.seed, n=args.n)
    if args.dataset in {"esnli_ve", "all"}:
        download_esnli_ve(args.out_dir, subset=args.subset, seed=args.seed, n=args.n)


if __name__ == "__main__":
    main()
