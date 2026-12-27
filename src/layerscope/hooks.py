"""Forward hook management and site capture for PyTorch models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .types import SiteSpec


@dataclass(frozen=True)
class CapturedSite:
    """One recorded module invocation during a forward pass."""

    site_id: str
    module_path: str
    invocation_index: int
    execution_order: int
    tensor: torch.Tensor


@dataclass(frozen=True)
class CapturedPass:
    """All captured site outputs and final model output for one forward pass."""

    sites: list[CapturedSite]
    output: Any
    logits: torch.Tensor | None


def normalize_site_specs(
    model: nn.Module, layers: Sequence[str | SiteSpec]
) -> list[SiteSpec]:
    """Validate and normalize layer selectors against ``model.named_modules()``."""
    modules = dict(model.named_modules())
    specs: list[SiteSpec] = []
    seen_paths: set[str] = set()
    seen_bases: set[str] = set()

    for item in layers:
        if isinstance(item, SiteSpec):
            spec = item
        elif isinstance(item, str):
            spec = SiteSpec(module_path=item)
        else:
            raise TypeError(
                f"Each layer must be a module name string or SiteSpec, got {type(item).__name__}."
            )
        if not spec.module_path or spec.module_path not in modules:
            raise ValueError(
                "Choose unique, nonempty names from model.named_modules(). "
                f"Invalid module path: {spec.module_path!r}."
            )
        if spec.module_path in seen_paths:
            raise ValueError(
                f"Choose unique, nonempty names from model.named_modules(). Duplicate: {spec.module_path!r}."
            )
        base = spec.display_base()
        if not base or not isinstance(base, str):
            raise ValueError(f"Site alias must be a nonempty string, got {base!r}.")
        if base in seen_bases:
            raise ValueError(f"Duplicate site name/alias: {base!r}.")
        seen_paths.add(spec.module_path)
        seen_bases.add(base)
        specs.append(spec)

    if not specs:
        raise ValueError("Choose unique, nonempty names from model.named_modules().")
    return specs


def ensure_eval_mode(model: nn.Module) -> None:
    """Require all submodules to be in eval mode for deterministic measurements."""
    if any(m.training for m in model.modules()):
        raise ValueError("Call model.eval() before running LayerScope.")


def _select_tensor(
    output: Any,
    *,
    expected_batch: int,
    module_path: str,
    site_selector: Callable[[Any], torch.Tensor] | None = None,
    global_selector: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    if site_selector is not None:
        z = site_selector(output)
    elif global_selector is not None:
        try:
            z = global_selector(module_path, output)
        except TypeError:
            z = global_selector(output)
    else:
        z = output[0] if isinstance(output, (tuple, list)) else output

    if not isinstance(z, torch.Tensor):
        raise ValueError(
            f"Site {module_path!r} returned {type(z).__name__}; expected a batch-first Tensor "
            "(or tuple/list with a Tensor first, or provide output_selector)."
        )
    if z.ndim < 2 or z.shape[0] != expected_batch or z.numel() == 0:
        raise ValueError(
            f"Site {module_path!r} produced shape {tuple(z.shape)}; expected a nonempty "
            f"batch-first tensor with batch size {expected_batch}."
        )
    target_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    return z.detach().to(device="cpu", dtype=target_dtype, copy=True)


def _extract_logits(
    output: Any,
    *,
    expected_batch: int,
    logits_selector: Callable[[Any], torch.Tensor] | None = None,
    require_logits: bool = False,
) -> torch.Tensor | None:
    if logits_selector is not None:
        z = logits_selector(output)
    else:
        z = output[0] if isinstance(output, (tuple, list)) else output

    if not isinstance(z, torch.Tensor):
        if require_logits:
            raise ValueError(
                "Classifier output must be a batch-first tensor [B, classes] with at least two logits."
            )
        return None
    if z.ndim != 2 or z.shape[0] != expected_batch or z.shape[1] < 2:
        if require_logits:
            raise ValueError(
                f"Classifier output must be [{expected_batch}, classes] with at least two logits, "
                f"got {tuple(z.shape)}."
            )
        return None
    target_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    return z.detach().to(device="cpu", dtype=target_dtype, copy=True)


@torch.no_grad()
def capture_forward(
    model: nn.Module,
    batch: torch.Tensor,
    specs: Sequence[SiteSpec],
    *,
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    output_selector: Callable[..., torch.Tensor] | None = None,
    logits_selector: Callable[[Any], torch.Tensor] | None = None,
    min_calls: int = 1,
    max_calls: int | None = None,
    require_logits: bool = False,
) -> CapturedPass:
    """Run one eval-mode forward pass and capture all requested module invocations.

    Always removes registered hooks in a ``finally`` block even on errors.
    """
    ensure_eval_mode(model)
    if not isinstance(batch, torch.Tensor) or batch.ndim < 2 or batch.shape[0] < 1:
        raise ValueError(
            f"Expected a batch-first input tensor with ndim >= 2, got "
            f"{type(batch).__name__} {tuple(batch.shape) if isinstance(batch, torch.Tensor) else ''}."
        )

    expected_batch = int(batch.shape[0])
    modules = dict(model.named_modules())
    captured: list[CapturedSite] = []
    counts: dict[str, int] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(spec: SiteSpec):
        def record(_module: nn.Module, _args: Any, output: Any) -> None:
            inv = counts.get(spec.module_path, 0) + 1
            counts[spec.module_path] = inv
            suffix = f" #{inv}" if inv > 1 else ""
            site_id = f"{spec.display_base()}{suffix}"
            execution_order = len(captured) + 1
            if max_calls is not None and execution_order > max_calls:
                raise ValueError(f"Select at most {max_calls} module calls.")
            tensor = _select_tensor(
                output,
                expected_batch=expected_batch,
                module_path=spec.module_path,
                site_selector=spec.output_selector,
                global_selector=output_selector,
            )
            captured.append(
                CapturedSite(
                    site_id=site_id,
                    module_path=spec.module_path,
                    invocation_index=inv,
                    execution_order=execution_order,
                    tensor=tensor,
                )
            )

        return record

    try:
        for spec in specs:
            handles.append(modules[spec.module_path].register_forward_hook(make_hook(spec)))
        model_input = preprocess(batch.clone()) if preprocess is not None else batch.clone()
        raw_output = model(model_input)
    finally:
        for handle in handles:
            handle.remove()

    requested_paths = {s.module_path for s in specs}
    missing = requested_paths - set(counts.keys())
    if missing or len(captured) < min_calls:
        raise ValueError(
            f"Select at least {min_calls} executed module calls. Missing: {sorted(missing)}"
        )

    logits = _extract_logits(
        raw_output,
        expected_batch=expected_batch,
        logits_selector=logits_selector,
        require_logits=require_logits,
    )
    return CapturedPass(sites=captured, output=raw_output, logits=logits)
