"""Distance calculations, ratios, activation previews, and thumbnails."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

_MIN_BROWSER_NONZERO = 1e-60


def sanitize_browser_float(value: float) -> float:
    """Ensure finite float values satisfy the v1 browser importer bounds."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite measurement value: {v}")
    if v != 0.0 and abs(v) < _MIN_BROWSER_NONZERO:
        return 0.0
    return v


def compute_batch_distances(
    clean: torch.Tensor, perturbed: torch.Tensor
) -> tuple[list[float], list[float], list[float], tuple[int, ...], int]:
    """Compute per-sample full-tensor (l2, linf, rms) in float64.

    Excludes the batch dimension (dim 0) and computes Δ = perturbed - clean
    on all remaining elements before any reduction or previewing.
    """
    if clean.shape != perturbed.shape:
        raise ValueError(
            f"Shape mismatch between clean {tuple(clean.shape)} and perturbed {tuple(perturbed.shape)}."
        )
    if clean.ndim < 2 or clean.shape[0] < 1 or clean.numel() == 0:
        raise ValueError(
            f"Expected nonempty batch-first tensors with ndim >= 2, got {tuple(clean.shape)}."
        )

    sample_shape = tuple(int(d) for d in clean.shape[1:])
    numel = math.prod(sample_shape)
    batch_size = clean.shape[0]

    diff = (perturbed.detach().to(dtype=torch.float64) - clean.detach().to(dtype=torch.float64)).reshape(
        batch_size, numel
    )
    l2_t = torch.linalg.vector_norm(diff, ord=2, dim=1)
    linf_t = diff.abs().amax(dim=1)
    rms_t = l2_t / math.sqrt(numel)

    l2 = [sanitize_browser_float(v) for v in l2_t.cpu().tolist()]
    linf = [sanitize_browser_float(v) for v in linf_t.cpu().tolist()]
    rms = [sanitize_browser_float(v) for v in rms_t.cpu().tolist()]
    return l2, linf, rms, sample_shape, numel


def compute_single_distances(
    clean: torch.Tensor, perturbed: torch.Tensor
) -> tuple[float, float, float, tuple[int, ...], int]:
    """Compute (l2, linf, rms, shape, numel) for a single sample (without batch dim)."""
    l2, linf, rms, shape, numel = compute_batch_distances(
        clean.unsqueeze(0), perturbed.unsqueeze(0)
    )
    return l2[0], linf[0], rms[0], shape, numel


def safe_ratio(last_value: float, first_value: float) -> float | None:
    """Compute last / first; return None when the denominator is zero."""
    if first_value == 0.0:
        return None
    return float(last_value / first_value)


def make_preview_map(clean: torch.Tensor, perturbed: torch.Tensor) -> dict[str, Any]:
    """Create a v1-compatible up-to-16x16 pooled activation preview map.

    Expects single-sample tensors without batch dimension. Preserves exact
    semantics of ``dist/layerscope.py::_map``.
    """
    x = clean.detach().to(device="cpu", dtype=torch.float32)
    y = perturbed.detach().to(device="cpu", dtype=torch.float32)
    delta = (y - x).abs()

    if x.ndim == 3:
        # CHW: compare the same channel on both passes, choosing peak |delta|.
        idx = int(delta.flatten(1).amax(1).argmax())
        x, y, delta = x[idx], y[idx], delta[idx]
        label = f"Channel {idx + 1} with the largest absolute change"
    elif x.ndim == 2:
        label = "Matrix • rows × features"
    else:
        x, y, delta = (z.reshape(1, -1) for z in (x, y, delta))
        label = "Flattened units in order"

    h, w = int(x.shape[0]), int(x.shape[1])
    size = (min(16, h), min(16, w))
    preview = F.adaptive_avg_pool2d(torch.stack([x, y, delta]), size)
    if h == 1 and size[1] == 16:
        size = (4, 4)

    def _encode(tensor: torch.Tensor, *, nonneg: bool = False) -> list[float]:
        values: list[float] = []
        for raw_v in tensor.flatten().tolist():
            val = float(f"{raw_v:.6g}")
            if nonneg and val < 0.0:
                val = 0.0
            values.append(sanitize_browser_float(val))
        return values

    return {
        "rows": size[0],
        "cols": size[1],
        "description": label,
        "clean": _encode(preview[0]),
        "perturbed": _encode(preview[1]),
        "delta": _encode(preview[2], nonneg=True),
    }


def make_thumbnail(raw: torch.Tensor) -> list[int]:
    """Create a v1-compatible 64x64 RGB byte thumbnail from [1, 1|3, H, W] in [0, 1]."""
    if (
        raw.ndim != 4
        or raw.shape[0] != 1
        or raw.shape[1] not in (1, 3)
        or float(raw.min()) < 0.0
        or float(raw.max()) > 1.0
    ):
        raise ValueError("Thumbnails require [1, 1 or 3, H, W] inputs in [0,1].")
    im = F.interpolate(
        raw.detach().to(device="cpu", dtype=torch.float32),
        (64, 64),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return (
        im[0]
        .expand(3, -1, -1)
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .byte()
        .flatten()
        .tolist()
    )
