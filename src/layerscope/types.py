"""Core data structures for LayerScope."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch


@dataclass(frozen=True)
class SiteSpec:
    """Specification of a module measurement site.

    Attributes:
        module_path: Exact module name from ``model.named_modules()``.
        alias: Optional display/site name override. Defaults to ``module_path``.
        output_selector: Optional callable ``(output) -> Tensor`` for extracting
            a batch-first tensor from custom module outputs (e.g., dicts,
            dataclasses, or non-zero tuple elements).
    """

    module_path: str
    alias: str | None = None
    output_selector: Callable[[Any], torch.Tensor] | None = None

    def display_base(self) -> str:
        return self.alias if self.alias is not None else self.module_path


@dataclass(frozen=True)
class Prediction:
    """Top-1 classification prediction for a single pass."""

    index: int
    label: str
    score: float

    def to_v1_dict(self) -> dict[str, Any]:
        return {"label": self.label, "score": float(self.score)}


@dataclass(frozen=True)
class SiteMeasurement:
    """Full-tensor perturbation distance measurement at a single site."""

    site_id: str
    module_path: str
    invocation_index: int
    execution_order: int
    shape: tuple[int, ...]
    numel: int
    l2: float
    linf: float
    rms: float
    preview_map: dict[str, Any] | None = None

    def to_v1_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.site_id,
            "shape": list(self.shape),
            "l2": self.l2,
            "linf": self.linf,
        }
        if self.preview_map is not None:
            payload["map"] = self.preview_map
        return payload


@dataclass(frozen=True)
class RatioResult:
    """Last-to-first distance ratio naming both endpoint sites."""

    metric: str
    first_site: str
    last_site: str
    value: float | None
    first_value: float
    last_value: float


@dataclass
class PairedBatch:
    """One aligned batch of clean and perturbed inputs for paired evaluation.

    Attributes:
        sample_ids: Unique sample identifiers of length ``B``.
        clean: Clean input tensor of shape ``[B, ...]``.
        conditions: Mapping from condition name (e.g. ``"pgd"``, ``"random"``)
            to perturbed tensor of shape ``[B, ...]`` matching ``clean.shape``.
        labels: Optional ground-truth integer class labels of length ``B``.
        replicate: Optional replicate identifier (scalar applied to all
            conditions in this batch, or per-condition mapping).
        budgets: Optional declared perturbation budget (scalar or per-condition
            mapping).
    """

    sample_ids: Sequence[Any]
    clean: torch.Tensor
    conditions: Mapping[str, torch.Tensor]
    labels: Sequence[int] | torch.Tensor | None = None
    replicate: str | int | Mapping[str, str | int] = 0
    budgets: float | Mapping[str, float | None] | None = None


@dataclass(frozen=True)
class MeasurementRow:
    """One tidy measurement record (sample, condition, replicate, site)."""

    sample_id: str | int
    condition: str
    replicate: str | int
    site_id: str
    module_path: str
    invocation_index: int
    execution_order: int
    shape: str
    numel: int
    l2: float
    linf: float
    rms: float
    declared_budget: float | None
    input_l2: float
    input_linf: float
    input_rms: float
    input_space: str
    truth: int | None
    clean_prediction: int | None
    clean_label: str | None
    clean_score: float | None
    prediction: int | None
    predicted_label: str | None
    score: float | None
    flipped: bool | None
    clean_correct: bool | None
    perturbed_correct: bool | None
    became_incorrect: bool | None
    outcome_stratum: str

    def to_csv_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "condition": self.condition,
            "replicate": self.replicate,
            "site_id": self.site_id,
            "module_path": self.module_path,
            "invocation_index": self.invocation_index,
            "execution_order": self.execution_order,
            "shape": self.shape,
            "numel": self.numel,
            "l2": repr(self.l2),
            "linf": repr(self.linf),
            "rms": repr(self.rms),
            "declared_budget": "" if self.declared_budget is None else repr(self.declared_budget),
            "input_l2": repr(self.input_l2),
            "input_linf": repr(self.input_linf),
            "input_rms": repr(self.input_rms),
            "input_space": self.input_space,
            "truth": "" if self.truth is None else self.truth,
            "clean_prediction": "" if self.clean_prediction is None else self.clean_prediction,
            "clean_label": "" if self.clean_label is None else self.clean_label,
            "clean_score": "" if self.clean_score is None else repr(self.clean_score),
            "prediction": "" if self.prediction is None else self.prediction,
            "predicted_label": "" if self.predicted_label is None else self.predicted_label,
            "score": "" if self.score is None else repr(self.score),
            "flipped": "" if self.flipped is None else ("true" if self.flipped else "false"),
            "clean_correct": (
                "" if self.clean_correct is None else ("true" if self.clean_correct else "false")
            ),
            "perturbed_correct": (
                ""
                if self.perturbed_correct is None
                else ("true" if self.perturbed_correct else "false")
            ),
            "became_incorrect": (
                ""
                if self.became_incorrect is None
                else ("true" if self.became_incorrect else "false")
            ),
            "outcome_stratum": self.outcome_stratum,
        }


CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "condition",
    "replicate",
    "site_id",
    "module_path",
    "invocation_index",
    "execution_order",
    "shape",
    "numel",
    "l2",
    "linf",
    "rms",
    "declared_budget",
    "input_l2",
    "input_linf",
    "input_rms",
    "input_space",
    "truth",
    "clean_prediction",
    "clean_label",
    "clean_score",
    "prediction",
    "predicted_label",
    "score",
    "flipped",
    "clean_correct",
    "perturbed_correct",
    "became_incorrect",
    "outcome_stratum",
)


@dataclass(frozen=True)
class BootstrapCI:
    """Paired bootstrap confidence interval."""

    low: float
    high: float
    level: float
    n_bootstrap: int


@dataclass(frozen=True)
class PairedSiteComparison:
    """Paired summary comparing condition_a against condition_b at one site."""

    site_id: str
    execution_order: int
    metric: str
    condition_a: str
    condition_b: str
    n_pairs: int
    median_a: float
    q25_a: float
    q75_a: float
    median_b: float
    q25_b: float
    q75_b: float
    n_a_greater_b: int
    n_equal: int
    n_b_greater_a: int
    diff_median: float
    diff_q25: float
    diff_q75: float
    diff_ci: BootstrapCI | None = None
    median_a_ci: BootstrapCI | None = None
    median_b_ci: BootstrapCI | None = None


@dataclass(frozen=True)
class OutcomeSummary:
    """Outcome summary with separate denominators for flips and errors."""

    condition: str
    label_policy: str
    n_pairs: int
    n_flips: int
    flip_rate: float | None
    n_clean_correct: int | None
    n_clean_incorrect: int | None
    n_errors_among_clean_correct: int | None
    error_rate_among_clean_correct: float | None
    n_stayed_correct_among_clean_correct: int | None
    strata_counts: dict[str, int] = field(default_factory=dict)
