"""Scene graph loader utilities."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from torch.utils.data import Dataset


@dataclass
class SceneGraphDataset(Dataset):
    """
    Dataset for loading scene graph JSON files.

    Args:
        root_dir: Directory containing scene graph JSON files.

    Example:
        # Minimal usage
        # ds = SceneGraphDataset("data/processed/scene_graphs")
        # graph = ds[0]
    """

    root_dir: str

    def __post_init__(self) -> None:
        self._root = Path(self.root_dir)
        self._files: List[Path] = sorted(self._root.glob("*.json"))
        if not self._files:
            raise FileNotFoundError(f"No scene graph JSON files in {self._root}")

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, idx: int) -> Dict:
        file_path = self._files[idx]
        with open(file_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
