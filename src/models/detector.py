"""Object detector wrapper for region proposals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn


@dataclass
class ObjectDetector:
    """
    Faster R-CNN detector with COCO labels.

    Args:
        device: Optional torch device string.

    Example:
        # Minimal usage
        # detector = ObjectDetector()
        # boxes, labels, scores = detector.detect(Image.open("img.jpg"))
    """

    device: str | None = None
    score_threshold: float = 0.5

    def __post_init__(self) -> None:
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self._model = fasterrcnn_resnet50_fpn(weights=weights)
        self._model.to(self.device)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False
        self._transform = weights.transforms()
        self._labels = weights.meta["categories"]

    @torch.no_grad()
    def detect(self, image: Image.Image, top_k: int = 36) -> Tuple[torch.Tensor, List[str], torch.Tensor]:
        """
        Detect objects in an image.

        Args:
            image: PIL image.
            top_k: Maximum number of detections.

        Returns:
            boxes: Tensor [K, 4]
            labels: List[str]
            scores: Tensor [K]
        """
        tensor = self._transform(image).to(self.device)
        outputs = self._model([tensor])[0]

        scores = outputs["scores"].detach().cpu()
        boxes = outputs["boxes"].detach().cpu()
        labels_idx = outputs["labels"].detach().cpu()

        keep = scores >= self.score_threshold
        boxes = boxes[keep]
        scores = scores[keep]
        labels_idx = labels_idx[keep]

        if boxes.numel() == 0:
            return boxes, [], scores

        if boxes.shape[0] > top_k:
            idx = torch.argsort(scores, descending=True)[:top_k]
            boxes = boxes[idx]
            scores = scores[idx]
            labels_idx = labels_idx[idx]

        labels = [self._labels[i] for i in labels_idx.tolist()]
        return boxes, labels, scores
