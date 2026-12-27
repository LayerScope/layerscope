"""Single-pair comparison API and v1 website exporter compatibility wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .hooks import capture_forward, normalize_site_specs
from .metrics import (
    compute_single_distances,
    make_preview_map,
    make_thumbnail,
    safe_ratio,
    sanitize_browser_float,
)
from .types import Prediction, RatioResult, SiteMeasurement, SiteSpec

MAX_V1_BYTES = 10 * 1024 * 1024


def _prediction_from_logits(
    logits_1d: torch.Tensor, classes: Sequence[str] | None
) -> Prediction:
    prob = logits_1d.to(dtype=torch.float64).softmax(0)
    idx = int(prob.argmax().item())
    label = str(classes[idx] if classes is not None else idx)
    score = sanitize_browser_float(float(prob[idx].item()))
    return Prediction(index=idx, label=label, score=score)


@dataclass
class ComparisonRun:
    """Result of comparing one clean/perturbed input pair through a model."""

    model: str
    method: str
    layers: list[SiteMeasurement]
    input_l2: float
    input_linf: float
    input_rms: float
    input_space: str
    predictions: tuple[Prediction, Prediction] | None = None
    thumbnails: tuple[list[int], list[int]] | None = None
    note: str = ""
    version: int = 1
    source: str | None = None

    def ratio(
        self,
        metric: str = "l2",
        *,
        first_site: str | None = None,
        last_site: str | None = None,
    ) -> RatioResult:
        """Compute last-to-first distance ratio, naming both endpoint sites."""
        if metric not in ("l2", "linf", "rms"):
            raise ValueError(f"Unknown metric {metric!r}; expected 'l2', 'linf', or 'rms'.")
        if not self.layers:
            raise ValueError("ComparisonRun contains no captured layers.")

        by_id = {layer.site_id: layer for layer in self.layers}
        first = self.layers[0] if first_site is None else by_id.get(first_site)
        last = self.layers[-1] if last_site is None else by_id.get(last_site)
        if first is None:
            raise ValueError(f"Unknown first_site: {first_site!r}")
        if last is None:
            raise ValueError(f"Unknown last_site: {last_site!r}")

        first_val = float(getattr(first, metric))
        last_val = float(getattr(last, metric))
        return RatioResult(
            metric=metric,
            first_site=first.site_id,
            last_site=last.site_id,
            value=safe_ratio(last_val, first_val),
            first_value=first_val,
            last_value=last_val,
        )

    def to_v1_dict(self) -> dict[str, Any]:
        """Serialize to the LayerScope v1 browser JSON schema."""
        if not (2 <= len(self.layers) <= 128):
            raise ValueError(
                f"LayerScope v1 browser format requires 2-128 layers, got {len(self.layers)}."
            )
        payload: dict[str, Any] = {
            "version": 1,
            "model": self.model,
            "method": self.method,
            "note": self.note,
            "layers": [layer.to_v1_dict() for layer in self.layers],
        }
        if self.predictions is not None:
            payload["predictions"] = [p.to_v1_dict() for p in self.predictions]
        if self.thumbnails is not None:
            payload["thumbnails"] = [list(self.thumbnails[0]), list(self.thumbnails[1])]
        if self.source is not None:
            payload["source"] = self.source
        return payload

    def export_json(self, out: str | Path = "run.json") -> dict[str, Any]:
        """Write a v1-compatible JSON file that opens on the LayerScope Layers page."""
        run_dict = self.to_v1_dict()
        serialized = json.dumps(run_dict, allow_nan=False, separators=(",", ":"))
        if len(serialized.encode("utf-8")) > MAX_V1_BYTES:
            raise ValueError("File exceeds 10 MiB. Use fewer layers or set maps=False.")
        Path(out).write_text(serialized, encoding="utf-8")
        return run_dict

    def plot(
        self,
        *,
        metric: str = "l2",
        scale: str = "linear",
        title: str | None = None,
        width: int = 860,
        height: int = 390,
        engine: str = "auto",
    ):
        """Render a static vector figure of this single-pair comparison."""
        from .figures import plot_single_pair

        return plot_single_pair(
            self,
            metric=metric,
            scale=scale,
            title=title,
            width=width,
            height=height,
            engine=engine,
        )

    def to_html(
        self,
        out: str | Path,
        *,
        metric: str = "l2",
        scale: str = "linear",
        title: str | None = None,
        engine: str = "auto",
    ) -> Path:
        """Save a self-contained offline HTML view of this comparison."""
        return self.plot(metric=metric, scale=scale, title=title, engine=engine).save(out)

    def _repr_svg_(self) -> str:
        """Jupyter/IPython native crisp vector display."""
        return self.plot(metric="l2").to_svg()


@torch.no_grad()
def compare(
    model: nn.Module,
    clean: torch.Tensor,
    perturbed: torch.Tensor,
    layers: Sequence[str | SiteSpec],
    *,
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    name: str | None = None,
    method: str = "Paired inputs",
    classes: Sequence[str] | None = None,
    thumbnails: bool = False,
    maps: bool = True,
    note: str = "",
    output_selector: Callable[..., torch.Tensor] | None = None,
    logits_selector: Callable[[Any], torch.Tensor] | None = None,
    require_logits: bool = False,
    include_input: bool = False,
    input_space: str | None = None,
    max_calls: int | None = 128,
) -> ComparisonRun:
    """Compare one clean and one perturbed tensor through an eval-mode PyTorch model.

    Args:
        model: Eval-mode PyTorch ``nn.Module``.
        clean: Clean tensor with singleton batch dimension ``[1, ...]``.
        perturbed: Perturbed tensor with exact same shape as ``clean``.
        layers: Sequence of module names from ``model.named_modules()`` or ``SiteSpec``.
        preprocess: Optional deterministic preprocessing transform applied to both inputs.
        name: Model display name (defaults to ``type(model).__name__``).
        method: Perturbation/experiment label.
        classes: Optional sequence mapping class index to class label string.
        thumbnails: Include 64x64 RGB thumbnails (requires ``[1, 1|3, H, W]`` in ``[0, 1]``).
        maps: Include up-to-16x16 pooled activation previews computed *after* full-tensor norms.
        note: Optional free-text description for the v1 JSON run details.
        output_selector: Optional callable to extract a tensor from custom module outputs.
        logits_selector: Optional callable to extract ``[1, classes]`` logits from model output.
        require_logits: If True, raise if the model output is not ``[1, classes]`` with >= 2 logits.
        include_input: If True, prepend an ``"input"`` site at ``execution_order=0``.
        input_space: ``"pixel"`` or ``"normalized"`` (defaults to ``"pixel"`` when
            ``preprocess`` is provided, otherwise ``"input"``).
        max_calls: Maximum allowed captured module calls (default 128 for v1 compatibility;
            pass ``None`` to disable).
    """
    if not isinstance(clean, torch.Tensor) or not isinstance(perturbed, torch.Tensor):
        raise TypeError("clean and perturbed must be PyTorch tensors.")
    if clean.shape != perturbed.shape or clean.ndim < 2 or clean.shape[0] != 1:
        raise ValueError("Expected a matched pair with batch size 1.")

    resolved_space = (
        input_space
        if input_space is not None
        else ("pixel" if preprocess is not None else "input")
    )
    if resolved_space not in ("pixel", "normalized", "input"):
        raise ValueError(
            f"input_space must be 'pixel', 'normalized', or 'input', got {resolved_space!r}."
        )

    specs = normalize_site_specs(model, layers)
    min_calls = 1 if include_input else 2

    pass_a = capture_forward(
        model,
        clean,
        specs,
        preprocess=preprocess,
        output_selector=output_selector,
        logits_selector=logits_selector,
        min_calls=min_calls,
        max_calls=max_calls,
        require_logits=require_logits,
    )
    pass_b = capture_forward(
        model,
        perturbed,
        specs,
        preprocess=preprocess,
        output_selector=output_selector,
        logits_selector=logits_selector,
        min_calls=min_calls,
        max_calls=max_calls,
        require_logits=require_logits,
    )

    ids_a = [site.site_id for site in pass_a.sites]
    ids_b = [site.site_id for site in pass_b.sites]
    if ids_a != ids_b:
        raise ValueError(
            f"Module calls differ between passes: clean={ids_a} vs perturbed={ids_b}."
        )

    if resolved_space == "normalized" and preprocess is not None:
        in_clean = preprocess(clean.clone())[0]
        in_pert = preprocess(perturbed.clone())[0]
    else:
        in_clean = clean[0]
        in_pert = perturbed[0]
    input_l2, input_linf, input_rms, input_shape, input_numel = compute_single_distances(
        in_clean, in_pert
    )

    measurements: list[SiteMeasurement] = []
    if include_input:
        measurements.append(
            SiteMeasurement(
                site_id="input",
                module_path="__input__",
                invocation_index=1,
                execution_order=0,
                shape=input_shape,
                numel=input_numel,
                l2=input_l2,
                linf=input_linf,
                rms=input_rms,
                preview_map=make_preview_map(in_clean, in_pert) if maps else None,
            )
        )

    for site_a, site_b in zip(pass_a.sites, pass_b.sites):
        ta = site_a.tensor[0]
        tb = site_b.tensor[0]
        if ta.shape != tb.shape:
            raise ValueError(
                f"Shape mismatch for {site_a.site_id}: {tuple(ta.shape)} vs {tuple(tb.shape)}."
            )
        l2, linf, rms, shape, numel = compute_single_distances(ta, tb)
        preview = make_preview_map(ta, tb) if maps else None
        measurements.append(
            SiteMeasurement(
                site_id=site_a.site_id,
                module_path=site_a.module_path,
                invocation_index=site_a.invocation_index,
                execution_order=site_a.execution_order,
                shape=shape,
                numel=numel,
                l2=l2,
                linf=linf,
                rms=rms,
                preview_map=preview,
            )
        )

    predictions: tuple[Prediction, Prediction] | None = None
    if pass_a.logits is not None and pass_b.logits is not None:
        predictions = (
            _prediction_from_logits(pass_a.logits[0], classes),
            _prediction_from_logits(pass_b.logits[0], classes),
        )

    thumbs: tuple[list[int], list[int]] | None = None
    if thumbnails:
        thumbs = (make_thumbnail(clean), make_thumbnail(perturbed))

    return ComparisonRun(
        model=name or type(model).__name__,
        method=method,
        layers=measurements,
        input_l2=input_l2,
        input_linf=input_linf,
        input_rms=input_rms,
        input_space=resolved_space,
        predictions=predictions,
        thumbnails=thumbs,
        note=note,
    )


@torch.no_grad()
def export_pair(
    model: nn.Module,
    clean: torch.Tensor,
    perturbed: torch.Tensor,
    layers: Sequence[str | SiteSpec],
    out: str | Path = "run.json",
    *,
    name: str | None = None,
    method: str = "Paired inputs",
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    classes: Sequence[str] | None = None,
    thumbnails: bool = False,
    maps: bool = True,
    note: str = "",
    output_selector: Callable[..., torch.Tensor] | None = None,
    logits_selector: Callable[[Any], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper matching ``dist/layerscope.py::export_pair``."""
    run = compare(
        model,
        clean,
        perturbed,
        layers,
        preprocess=preprocess,
        name=name,
        method=method,
        classes=classes,
        thumbnails=thumbnails,
        maps=maps,
        note=note,
        output_selector=output_selector,
        logits_selector=logits_selector,
        require_logits=True,
        include_input=False,
        max_calls=128,
    )
    return run.export_json(out)
