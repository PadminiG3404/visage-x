"""CLIP-based perception model wrapper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


@dataclass
class PerceptionModel:
    """
    Multimodal encoder using HuggingFace CLIP.

    Args:
        model_name: HuggingFace CLIP model name.
        device: Optional torch device string.

    Example:
        # Minimal usage
        # model = PerceptionModel()
        # emb = model.encode_text("a cat")
    """

    model_name: str = "openai/clip-vit-base-patch32"
    device: Optional[str] = None

    def __post_init__(self) -> None:
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model = CLIPModel.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Return global image embedding.

        Args:
            image: PIL image.

        Returns:
            Tensor with shape (D,).
        """
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        vision_outputs = self._model.vision_model(**inputs)
        pooled = vision_outputs.pooler_output
        embeds = self._model.visual_projection(pooled)
        return embeds.cpu()

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """
        Return text embedding.

        Args:
            text: Input string.

        Returns:
            Tensor with shape (D,).
        """
        inputs = self._processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        text_outputs = self._model.text_model(**inputs)
        pooled = text_outputs.pooler_output
        embeds = self._model.text_projection(pooled)
        return embeds.cpu()

    @torch.no_grad()
    def encode_regions(self, image: Image.Image, boxes: List[List[int]], batch_size: int = 16) -> torch.Tensor:
        """
        Return region embeddings for cropped boxes.

        Args:
            image: PIL image.
            boxes: List of [x1, y1, x2, y2] boxes.
            batch_size: Batch size for processing.

        Returns:
            Tensor with shape (N, D).
        """
        if not boxes:
            return torch.empty((0, self._model.config.projection_dim))

        crops = [image.crop((x1, y1, x2, y2)) for x1, y1, x2, y2 in boxes]
        outputs = []
        for start in range(0, len(crops), batch_size):
            batch = crops[start : start + batch_size]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            vision_outputs = self._model.vision_model(**inputs)
            pooled = vision_outputs.pooler_output
            embeds = self._model.visual_projection(pooled)
            outputs.append(embeds.cpu())
        return torch.cat(outputs, dim=0)
