"""Validate CLIP perception wrapper."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

from src.models.perception import PerceptionModel


def main() -> None:
    """
    Load one image and print embedding shapes.

    Example:
        # Minimal usage
        # python examples/test_perception.py --image data/raw/visualgenome/images/1.jpg
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="")
    parser.add_argument("--text", default="a photo of an object")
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
    model = PerceptionModel()

    img_emb = model.encode_image(image)
    txt_emb = model.encode_text(args.text)
    region_emb = model.encode_regions(image, [[0, 0, image.width // 2, image.height // 2]])

    print("global image embedding:", tuple(img_emb.shape))
    print("text embedding:", tuple(txt_emb.shape))
    print("region embeddings:", tuple(region_emb.shape))


if __name__ == "__main__":
    main()
