"""Image loading utilities for visage-x."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from PIL import Image
from torchvision import transforms


@dataclass
class ImageLoader:
    """
    Load images as torch tensors with deterministic preprocessing.

    Args:
        image_size: Target (width, height) for resizing.

    Example:
        # Minimal usage
        # loader = ImageLoader(image_size=(224, 224))
        # tensor = loader("data/raw/visualgenome/images/1.jpg")
    """

    image_size: Tuple[int, int] = (224, 224)

    def __post_init__(self) -> None:
        self._transform = transforms.Compose(
            [
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
            ]
        )

    def __call__(self, image_path: str) -> torch.Tensor:
        """
        Read image, convert to RGB, resize, and return tensor.

        Args:
            image_path: Path to image file.

        Returns:
            torch.Tensor of shape (C, H, W) in range [0, 1].
        """
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            return self._transform(img)
