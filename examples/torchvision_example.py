"""Optional torchvision example using inspect_layers, preset_layers, compare, and evaluate.

Requires the optional ``examples`` extra:
    pip install -e ".[examples]"

Usage:
    python examples/torchvision_example.py --arch resnet50 --out-dir artifacts/torchvision_demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import layerscope as ls


def main() -> None:
    try:
        from torchvision import models, transforms as T
    except ImportError as exc:
        raise SystemExit(
            'torchvision is required for this example. Install with: pip install -e ".[examples]"'
        ) from exc

    parser = argparse.ArgumentParser(description="LayerScope torchvision example.")
    parser.add_argument("--arch", choices=("resnet50", "vit_b_16"), default="resnet50")
    parser.add_argument("--weights", action="store_true", help="Download official pretrained weights.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/torchvision_demo"))
    args = parser.parse_args()

    if args.arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if args.weights else None
        model = models.resnet50(weights=weights).eval()
        name = "ResNet-50"
    else:
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if args.weights else None
        model = models.vit_b_16(weights=weights).eval()
        name = "ViT-B/16"

    normalize = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    sites = ls.preset_layers(model)
    classes = weights.meta["categories"] if weights is not None else None

    torch.manual_seed(76)
    clean = torch.rand(4, 3, 224, 224)
    eps = 4 / 255
    # Synthetic paired variants for local demonstration; supply your own attack & control here.
    variant_a = (clean + eps * torch.randn_like(clean).sign()).clamp(0, 1)
    variant_b = (clean + (eps / 2) * torch.randn_like(clean).sign()).clamp(0, 1)

    # 1. Inspect available layers and shapes on one input
    probed = [m for m in ls.inspect_layers(model, clean[:1], preprocess=normalize) if m.module_path in sites]
    print(f"Selected sites for {name}:")
    for info in probed:
        print(f"  {info.module_path:35s} {info.module_type:18s} shape={info.output_shape}")

    # 2. Single-pair comparison -> v1 browser JSON
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run = ls.compare(
        model,
        clean[:1],
        variant_a[:1],
        layers=sites,
        preprocess=normalize,
        name=name,
        method="Random sign · ε = 4/255",
        classes=classes,
        thumbnails=True,
        maps=True,
    )
    run.export_json(args.out_dir / f"{args.arch}_run.json")

    # 3. Paired batch evaluation -> tidy CSV + manifest
    batch = ls.PairedBatch(
        sample_ids=[f"img_{i}" for i in range(clean.shape[0])],
        clean=clean,
        conditions={"eps_4_255": variant_a, "eps_2_255": variant_b},
        budgets={"eps_4_255": eps, "eps_2_255": eps / 2},
    )
    study = ls.evaluate(
        model,
        [batch],
        layers=sites,
        preprocess=normalize,
        model_name=name,
        weights_id=weights.name if weights is not None else "random_init",
        transform_description="ImageNet RGB normalization ([0.485,0.456,0.406], [0.229,0.224,0.225])",
        classes=classes,
        input_space="pixel",
    )
    study.save(args.out_dir)
    print()
    print(study.paired_table("eps_4_255", "eps_2_255", metric="linf", include_diff=True))


if __name__ == "__main__":
    main()
