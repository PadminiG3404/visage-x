"""Data integrity and validation utilities for visage-x."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[2]


def compute_md5(file_path: str) -> str:
    """
    Compute MD5 checksum for a file.

    Args:
        file_path: Path to file.

    Returns:
        Hex MD5 string.

    Example:
        # Minimal usage
        # checksum = compute_md5("data/raw/visualgenome/image_data.json")
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def check_files_exist(paths: Iterable[str]) -> List[str]:
    """
    Check that all files exist.

    Args:
        paths: Iterable of paths.

    Returns:
        List of missing paths.

    Example:
        # Minimal usage
        # missing = check_files_exist(["a.json", "b.json"])
    """
    missing = []
    for path in paths:
        if not Path(path).exists():
            missing.append(path)
    return missing


def verify_json_format(file_path: str) -> bool:
    """
    Verify a JSON file is parseable.

    Args:
        file_path: JSON file path.

    Returns:
        True if valid JSON, else False.

    Example:
        # Minimal usage
        # is_valid = verify_json_format("data/raw/visualgenome/image_data.json")
    """
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            json.load(handle)
        return True
    except (json.JSONDecodeError, OSError):
        return False


def validate_sample_pair(image_path: str, annotation_path: str) -> bool:
    """
    Validate an image/annotation pair exists and is readable.

    Args:
        image_path: Image file path.
        annotation_path: Annotation JSON path.

    Returns:
        True if both exist and annotation is valid JSON.

    Example:
        # Minimal usage
        # ok = validate_sample_pair("image.jpg", "ann.json")
    """
    if not Path(image_path).exists():
        return False
    if not Path(annotation_path).exists():
        return False
    return verify_json_format(annotation_path)


def _validate_visual_genome(root: Path) -> None:
    required = [
        root / "image_data.json",
        root / "scene_graphs.json",
    ]
    if not (required[0].exists() and required[1].exists()):
        required = [
            root / "annotations" / "image_data.json",
            root / "annotations" / "scene_graphs.json",
        ]
    missing = check_files_exist([str(p) for p in required])
    if missing:
        raise FileNotFoundError(f"Missing Visual Genome files: {missing}")
    for file_path in required:
        if not verify_json_format(str(file_path)):
            raise ValueError(f"Invalid JSON file: {file_path}")


def _validate_gqa(root: Path) -> None:
    questions_dir = root / "questions"
    if not questions_dir.exists():
        raise FileNotFoundError("Missing GQA questions directory")
    json_files = list(questions_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError("No GQA question JSON files found")
    if not verify_json_format(str(json_files[0])):
        raise ValueError(f"Invalid JSON file: {json_files[0]}")


def _validate_esnli_ve(root: Path) -> None:
    json_files = list(root.glob("*.json")) + list(root.glob("*.jsonl"))
    if not json_files:
        raise FileNotFoundError("No e-SNLI-VE annotation files found")


def main() -> None:
    """
    CLI entry point for dataset validation.

    Example:
        # Minimal usage
        # python -m src.data.validator --dataset visualgenome
    """
    parser = argparse.ArgumentParser(description="Validate dataset integrity.")
    parser.add_argument("--dataset", required=True, choices=["visualgenome", "gqa", "esnli_ve"])
    parser.add_argument("--root", default="data/raw", help="Root data directory")
    args = parser.parse_args()

    dataset_root = Path(args.root) / args.dataset
    if not dataset_root.exists():
        if args.dataset == "visualgenome":
            alt = REPO_ROOT.parent / "VisualGenome"
            if alt.exists():
                dataset_root = alt
        if args.dataset == "gqa":
            alt = REPO_ROOT.parent / "GQA"
            if alt.exists():
                dataset_root = alt
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    if args.dataset == "visualgenome":
        _validate_visual_genome(dataset_root)
    elif args.dataset == "gqa":
        _validate_gqa(dataset_root)
    else:
        _validate_esnli_ve(dataset_root)

    print(f"Validation OK: {args.dataset}")


if __name__ == "__main__":
    main()
