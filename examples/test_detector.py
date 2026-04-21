"""Validate detector and save visualization."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import List

from PIL import Image, ImageDraw

from src.models.detector import ObjectDetector


def _draw_boxes(image: Image.Image, boxes: List[List[float]], labels: List[str]) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, y1), label, fill="red")
    return image


def main() -> None:
    """
    Detect objects and write visualization to outputs/regions.png.

    Example:
        # Minimal usage
        # python examples/test_detector.py --image data/raw/visualgenome/images/1.jpg
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="")
    parser.add_argument("--output", default="outputs/regions.png")
    args = parser.parse_args()

    if args.image:
        image_path = Path(args.image)
    else:
        candidates = list((ROOT.parent / "VisualGenome" / "images" / "VG_100K").glob("*.jpg"))
        candidates += list((ROOT.parent / "VisualGenome" / "images" / "VG_100K_2").glob("*.jpg"))
        if not candidates:
            raise FileNotFoundError("No image provided and no VisualGenome images found.")
        image_path = candidates[0]
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    detector = ObjectDetector()
    boxes_t, labels, scores = detector.detect(image)
    boxes = boxes_t.tolist()

    vis = _draw_boxes(image.copy(), boxes, labels)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(output_path)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
