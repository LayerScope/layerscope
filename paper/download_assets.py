"""One-time download of Imagenette val split and torchvision pretrained weights into paper/data/."""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TORCH_CACHE = DATA_DIR / "torch_cache"
os.environ["TORCH_HOME"] = str(TORCH_CACHE)

import torchvision.datasets as ds
import torchvision.models as models


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TORCH_CACHE.mkdir(parents=True, exist_ok=True)

    print("Downloading/verifying Imagenette (320px, val)...")
    dataset = ds.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=True)
    print(f"Imagenette val ready: {len(dataset)} images across {len(dataset.classes)} classes.")

    print("Downloading/verifying ResNet-18 pretrained weights...")
    models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    print("ResNet-18 ready.")

    print("Downloading/verifying ViT-B/16 pretrained weights...")
    models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
    print("ViT-B/16 ready.")


if __name__ == "__main__":
    main()
