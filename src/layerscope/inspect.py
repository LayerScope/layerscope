"""Model layer inspection helpers and preset site lists for common architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModuleInfo:
    """Summary of one named module in a PyTorch model."""

    module_path: str
    module_type: str
    is_leaf: bool
    num_parameters: int
    output_shape: tuple[int, ...] | None = None
    invocations: int = 0


def inspect_layers(
    model: nn.Module,
    sample_input: torch.Tensor | None = None,
    *,
    leaf_only: bool = False,
    preprocess: Any = None,
) -> list[ModuleInfo]:
    """List named modules in ``model``, optionally probing output shapes with a sample input.

    When ``sample_input`` is provided, runs a single ``torch.no_grad()`` pass in
    eval mode and records each executed module's output shape (without batch dim)
    and invocation count. Hooks are always cleaned up on exit or error.
    """
    named = [(name, mod) for name, mod in model.named_modules() if name]
    if leaf_only:
        named = [(name, mod) for name, mod in named if len(list(mod.children())) == 0]

    shapes: dict[str, tuple[int, ...] | None] = {}
    counts: dict[str, int] = {}

    if sample_input is not None:
        if any(m.training for m in model.modules()):
            raise ValueError("Call model.eval() before probing layers with sample_input.")
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def make_hook(key: str):
            def _hook(_mod: nn.Module, _args: Any, out: Any) -> None:
                counts[key] = counts.get(key, 0) + 1
                z = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(z, torch.Tensor) and z.ndim >= 2:
                    shapes[key] = tuple(int(d) for d in z.shape[1:])
                else:
                    shapes[key] = None

            return _hook

        try:
            for name, mod in named:
                handles.append(mod.register_forward_hook(make_hook(name)))
            with torch.no_grad():
                x = preprocess(sample_input.clone()) if preprocess is not None else sample_input.clone()
                model(x)
        finally:
            for h in handles:
                h.remove()

    result: list[ModuleInfo] = []
    for name, mod in named:
        is_leaf = len(list(mod.children())) == 0
        n_params = sum(p.numel() for p in mod.parameters(recurse=False))
        result.append(
            ModuleInfo(
                module_path=name,
                module_type=type(mod).__name__,
                is_leaf=is_leaf,
                num_parameters=n_params,
                output_shape=shapes.get(name),
                invocations=counts.get(name, 0),
            )
        )
    return result


def list_layers(model: nn.Module, *, leaf_only: bool = False) -> list[str]:
    """Return all nonempty module paths from ``model.named_modules()``."""
    return [info.module_path for info in inspect_layers(model, leaf_only=leaf_only)]


def preset_layers(model: nn.Module) -> list[str]:
    """Suggest canonical measurement sites for common torchvision, timm, and built-in models.

    Inspects the model's actual ``named_modules()`` so returned names are guaranteed
    to exist on the supplied model.
    """
    names = set(list_layers(model))

    # Built-in LayerScope DigitsCNN
    digits_sites = ["conv1_relu", "conv2_relu", "maxpool", "conv3_relu", "dense_relu", "logits"]
    if all(s in names for s in digits_sites):
        return digits_sites

    # torchvision ResNet family (resnet18/34/50/101/152, wide_resnet, resnext)
    tv_resnet = ["relu", "layer1", "layer2", "layer3", "layer4", "fc"]
    if all(s in names for s in tv_resnet):
        return tv_resnet

    # timm ResNet family (act1, layer1..layer4, fc)
    timm_resnet = ["act1", "layer1", "layer2", "layer3", "layer4", "fc"]
    if all(s in names for s in timm_resnet):
        return timm_resnet

    # torchvision ViT (conv_proj, encoder.layers.encoder_layer_*, heads.head)
    if "conv_proj" in names and "heads.head" in names:
        enc_layers = sorted(
            [
                n
                for n in names
                if n.startswith("encoder.layers.encoder_layer_")
                and n.count(".") == 2
            ],
            key=lambda s: int(s.rsplit("_", 1)[1]),
        )
        if enc_layers:
            idxs = sorted({0, len(enc_layers) // 4, (2 * len(enc_layers)) // 3, len(enc_layers) - 1})
            return ["conv_proj"] + [enc_layers[i] for i in idxs] + ["heads.head"]

    # timm VisionTransformer (patch_embed, blocks.0..N, head)
    if "patch_embed" in names and "head" in names:
        blocks = sorted(
            [n for n in names if n.startswith("blocks.") and n.count(".") == 1 and n.split(".")[1].isdigit()],
            key=lambda s: int(s.split(".")[1]),
        )
        if blocks:
            idxs = sorted({0, len(blocks) // 4, (2 * len(blocks)) // 3, len(blocks) - 1})
            return ["patch_embed"] + [blocks[i] for i in idxs] + ["head"]

    # torchvision ConvNeXt (features.0..7, classifier.2)
    if "features.0" in names and "classifier.2" in names:
        stages = [f"features.{i}" for i in (0, 1, 3, 5, 7) if f"features.{i}" in names]
        if stages:
            return stages + ["classifier.2"]

    raise ValueError(
        "No preset layer list matched this model automatically. "
        "Use inspect_layers(model) or list_layers(model) to choose module names explicitly."
    )
