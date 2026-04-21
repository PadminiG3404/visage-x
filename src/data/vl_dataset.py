"""Vision-language dataset wrapper for visage-x."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parents[2]

import torch
from torch.utils.data import Dataset

from src.data.image_loader import ImageLoader
from src.data.tokenizer import TokenizerWrapper


@dataclass
class VLASample:
    """
    Container for a single vision-language sample.

    Args:
        image_path: Path to image file.
        caption: Caption text.
        img_id: Image identifier.
        raw_ann: Raw annotation dictionary.
    """

    image_path: str
    caption: str
    img_id: str
    raw_ann: Dict[str, Any]


class VLADataset(Dataset):
    """
    Dataset returning image tensors, captions, tokens, and metadata.

    Args:
        samples: List of VLASample items.
        image_loader: ImageLoader instance.
        tokenizer: TokenizerWrapper instance.

    Example:
        # Minimal usage
        # samples = [VLASample("path.jpg", "a cat", "1", {"id": 1})]
        # ds = VLADataset(samples, ImageLoader(), TokenizerWrapper("bert-base-uncased"))
        # item = ds[0]
    """

    def __init__(
        self,
        samples_or_dataset: Union[List[VLASample], str],
        image_loader: Optional[ImageLoader] = None,
        tokenizer: Optional[TokenizerWrapper] = None,
        root: str = "data/raw",
        max_samples: Optional[int] = None,
    ) -> None:
        self._image_loader = image_loader or ImageLoader()
        self._tokenizer = tokenizer or TokenizerWrapper("bert-base-uncased")

        if isinstance(samples_or_dataset, str):
            self._samples = self._load_from_dataset(samples_or_dataset, root, max_samples)
        else:
            self._samples = samples_or_dataset

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self._samples[index]
        image = self._image_loader(sample.image_path)
        tokens = self._tokenizer(sample.caption)
        tokens = {k: v.squeeze(0) for k, v in tokens.items()}

        return {
            "image": image,
            "caption": sample.caption,
            "tokens": tokens,
            "meta": {"img_id": sample.img_id, "raw_ann": sample.raw_ann},
        }

    def _load_from_dataset(self, dataset: str, root: str, max_samples: Optional[int]) -> List[VLASample]:
        if dataset != "visualgenome":
            raise ValueError("Only visualgenome is supported for auto-loading in Phase A/B")

        dataset_root = Path(root) / dataset
        if not dataset_root.exists():
            alt = REPO_ROOT.parent / "VisualGenome"
            if alt.exists():
                dataset_root = alt

        annotations_root = dataset_root / "annotations"
        image_data_path = dataset_root / "image_data.json"
        region_path = dataset_root / "region_descriptions.json"
        if annotations_root.exists():
            image_data_path = annotations_root / "image_data.json"
            region_path = annotations_root / "region_descriptions.json"

        if not image_data_path.exists():
            raise FileNotFoundError(f"image_data.json not found at {image_data_path}")
        if not region_path.exists():
            raise FileNotFoundError(f"region_descriptions.json not found at {region_path}")

        with open(image_data_path, "r", encoding="utf-8") as handle:
            image_data = json.load(handle)
        with open(region_path, "r", encoding="utf-8") as handle:
            region_data = json.load(handle)

        captions = {}
        for item in region_data:
            image_id = str(item.get("image_id"))
            regions = item.get("regions", [])
            if regions:
                captions[image_id] = regions[0].get("phrase", "")

        manifest_path = dataset_root / "subset_manifest.json"
        subset_ids: Optional[List[str]] = None
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            subset_ids = [str(i) for i in manifest.get("image_ids", [])]

        samples: List[VLASample] = []
        for item in image_data:
            image_id = str(item.get("image_id"))
            if subset_ids is not None and image_id not in subset_ids:
                continue
            image_path = self._resolve_vg_image(dataset_root, image_id)
            if not image_path:
                continue
            samples.append(
                VLASample(
                    image_path=str(image_path),
                    caption=captions.get(image_id, ""),
                    img_id=image_id,
                    raw_ann=item,
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break

        if not samples:
            raise FileNotFoundError("No samples found; check dataset paths and manifest.")
        return samples

    @staticmethod
    def _resolve_vg_image(dataset_root: Path, image_id: str) -> Optional[Path]:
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
