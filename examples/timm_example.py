"""Optional timm example using inspect_layers, preset_layers, compare, and evaluate.

Requires the optional ``examples`` extra:
    pip install -e ".[examples]"

Usage:
    python examples/timm_example.py --model resnet18 --out-dir artifacts/timm_demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import layerscope as ls


def main() -> None:
    try:
        import timm
    except ImportError as exc:
        raise SystemExit(
            'timm is required for this example. Install with: pip install -e ".[examples]"'
        ) from exc

    parser = argparse.ArgumentParser(description="LayerScope timm example.")
    parser.add_argument("--model", default="resnet18", help="timm model name (e.g. resnet18, vit_tiny_patch16_224).")
    parser.add_argument("--pretrained", action="store_true", help="Download pretrained timm weights.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/timm_demo"))
    args = parser.parse_args()

    model = timm.create_model(args.model, pretrained=args.pretrained).eval()
    try:
        sites = ls.preset_layers(model)
    except ValueError:
        leaf_names = ls.list_layers(model, leaf_only=True)
        sites = [leaf_names[0], leaf_names[len(leaf_names) // 2], leaf_names[-1]]

    data_cfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(data_cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(data_cfg["std"]).view(1, 3, 1, 1)
    h, w = data_cfg["input_size"][1:]
    normalize = lambda x: (x - mean.to(x.device)) / std.to(x.device)

    torch.manual_seed(76)
    clean = torch.rand(2, 3, h, w)
    eps = 4 / 255
    pert_a = (clean + eps * torch.randn_like(clean).sign()).clamp(0, 1)
    pert_b = (clean + (eps / 2) * torch.randn_like(clean).sign()).clamp(0, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run = ls.compare(
        model,
        clean[:1],
        pert_a[:1],
        layers=sites,
        preprocess=normalize,
        name=f"timm/{args.model}",
        method="Random sign · ε = 4/255",
        thumbnails=True,
        maps=True,
    )
    run.export_json(args.out_dir / f"{args.model}_run.json")

    study = ls.evaluate(
        model,
        [
            ls.PairedBatch(
                sample_ids=[0, 1],
                clean=clean,
                conditions={"full_eps": pert_a, "half_eps": pert_b},
                budgets={"full_eps": eps, "half_eps": eps / 2},
            )
        ],
        layers=sites,
        preprocess=normalize,
        model_name=f"timm/{args.model}",
        weights_id="pretrained" if args.pretrained else "random_init",
        transform_description=f"timm normalize mean={data_cfg['mean']} std={data_cfg['std']}",
        input_space="pixel",
    )
    study.save(args.out_dir)
    print(study.paired_table("full_eps", "half_eps", metric="linf", include_diff=True))


if __name__ == "__main__":
    main()
