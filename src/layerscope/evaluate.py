"""Paired dataset evaluation, tidy CSV export, and run manifest generation."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .hooks import capture_forward, ensure_eval_mode, normalize_site_specs
from .metrics import compute_batch_distances, sanitize_browser_float
from .stats import (
    format_paired_table,
    paired_comparison,
    summarize_outcomes,
    summarize_ratios,
    summarize_site_distributions,
)
from .types import (
    CSV_COLUMNS,
    MeasurementRow,
    OutcomeSummary,
    PairedBatch,
    PairedSiteComparison,
    SiteSpec,
)


def _coerce_batch(raw: PairedBatch | Mapping[str, Any]) -> PairedBatch:
    if isinstance(raw, PairedBatch):
        return raw
    if isinstance(raw, Mapping):
        if "sample_ids" not in raw or "clean" not in raw or "conditions" not in raw:
            raise ValueError(
                "Each batch mapping must contain 'sample_ids', 'clean', and 'conditions'."
            )
        return PairedBatch(
            sample_ids=raw["sample_ids"],
            clean=raw["clean"],
            conditions=raw["conditions"],
            labels=raw.get("labels"),
            replicate=raw.get("replicate", 0),
            budgets=raw.get("budgets"),
        )
    raise TypeError(f"Expected PairedBatch or mapping, got {type(raw).__name__}.")


def _normalize_id(value: Any) -> str | int:
    if isinstance(value, torch.Tensor):
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        raise ValueError("sample_id/replicate cannot be a boolean.")
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _resolve_replicate(
    replicate: str | int | Mapping[str, str | int], condition: str
) -> str | int:
    if isinstance(replicate, Mapping):
        if condition not in replicate:
            raise ValueError(f"Missing replicate id for condition {condition!r}.")
        return _normalize_id(replicate[condition])
    return _normalize_id(replicate)


def _resolve_budget(
    budgets: float | Mapping[str, float | None] | None, condition: str
) -> float | None:
    if budgets is None:
        return None
    if isinstance(budgets, Mapping):
        val = budgets.get(condition)
        return None if val is None else float(val)
    return float(budgets)


def _outcome_stratum(
    *,
    flipped: bool | None,
    clean_correct: bool | None,
    perturbed_correct: bool | None,
) -> str:
    if flipped is None:
        return "no_predictions"
    if clean_correct is None or perturbed_correct is None:
        return "flipped" if flipped else "unchanged"
    if clean_correct and perturbed_correct:
        return "clean_correct_stayed_correct"
    if clean_correct and not perturbed_correct:
        return "clean_correct_became_incorrect"
    if not clean_correct and perturbed_correct:
        return "clean_incorrect_became_correct"
    return "clean_incorrect_stayed_incorrect"


def _parse_optional_int(text: str) -> int | None:
    return None if text == "" else int(text)


def _parse_optional_float(text: str) -> float | None:
    return None if text == "" else float(text)


def _parse_optional_bool(text: str) -> bool | None:
    if text == "":
        return None
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise ValueError(f"Invalid boolean CSV value: {text!r}")


def _parse_id(text: str) -> str | int:
    try:
        return int(text)
    except ValueError:
        return text


@dataclass
class StudyResult:
    """Tidy measurements and machine-readable manifest from a paired evaluation study."""

    rows: list[MeasurementRow]
    manifest: dict[str, Any]

    def to_csv(self, path: str | Path) -> Path:
        """Write tidy measurements (one row per sample, condition, replicate, site)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row.to_csv_dict())
        return out

    def to_manifest(self, path: str | Path) -> Path:
        """Write machine-readable study manifest JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out

    def to_study_dict(
        self,
        *,
        site_labels: Mapping[str, str] | None = None,
        replicate_agg: str = "median",
        builtin_digits: bool = False,
    ) -> dict[str, Any]:
        """Serialize into the versioned LayerScope Study JSON schema for the Compare page.

        Aggregates repeated replicates within each ``(sample_id, condition, site_id)``
        using ``replicate_agg`` (``"median"`` or ``"mean"``) while preserving full
        per-sample paired measurements across all captured sites and metrics.
        """
        if replicate_agg not in ("median", "mean"):
            raise ValueError(f"replicate_agg must be 'median' or 'mean', got {replicate_agg!r}.")

        site_order: dict[str, int] = {}
        site_meta_by_id: dict[str, dict[str, Any]] = {}
        conditions: list[str] = []
        sample_order: list[str | int] = []
        sample_seen: set[str | int] = set()

        # Group measurements by (sample_id, condition, site_id) across replicates
        grouped_metrics: dict[tuple[str | int, str, str], dict[str, list[float]]] = defaultdict(
            lambda: {"l2": [], "linf": [], "rms": []}
        )
        sample_meta: dict[str | int, dict[str, Any]] = {}
        cond_meta: dict[tuple[str | int, str], dict[str, Any]] = {}
        cond_reps: dict[tuple[str | int, str], set[str | int]] = defaultdict(set)

        for r in self.rows:
            if r.condition not in conditions:
                conditions.append(r.condition)
            if r.sample_id not in sample_seen:
                sample_seen.add(r.sample_id)
                sample_order.append(r.sample_id)
            site_order[r.site_id] = r.execution_order
            if r.site_id not in site_meta_by_id:
                site_meta_by_id[r.site_id] = {
                    "site_id": r.site_id,
                    "label": site_labels.get(r.site_id, r.site_id) if site_labels else r.site_id,
                    "module_path": r.module_path,
                    "execution_order": r.execution_order,
                    "shape": [int(x) for x in r.shape.split("x") if x],
                    "numel": r.numel,
                }
            grouped_metrics[(r.sample_id, r.condition, r.site_id)]["l2"].append(r.l2)
            grouped_metrics[(r.sample_id, r.condition, r.site_id)]["linf"].append(r.linf)
            grouped_metrics[(r.sample_id, r.condition, r.site_id)]["rms"].append(r.rms)
            cond_reps[(r.sample_id, r.condition)].add(r.replicate)

            if r.sample_id not in sample_meta:
                sample_meta[r.sample_id] = {
                    "truth": r.truth,
                    "clean_prediction": r.clean_prediction,
                    "clean_label": r.clean_label,
                    "clean_score": r.clean_score,
                }
            if (r.sample_id, r.condition) not in cond_meta:
                cond_meta[(r.sample_id, r.condition)] = {
                    "prediction": r.prediction,
                    "label": r.predicted_label,
                    "score": r.score,
                    "flipped": r.flipped,
                    "clean_correct": r.clean_correct,
                    "perturbed_correct": r.perturbed_correct,
                    "became_incorrect": r.became_incorrect,
                    "stratum": r.outcome_stratum,
                    "budget": r.declared_budget,
                }

        ordered_site_ids = sorted(site_order.keys(), key=lambda s: (site_order[s], s))
        sites = [site_meta_by_id[s] for s in ordered_site_ids]

        agg_fn = np.median if replicate_agg == "median" else np.mean
        samples_out: list[dict[str, Any]] = []
        for ordinal, sid in enumerate(sample_order):
            s_info = sample_meta[sid]
            conds_out: dict[str, dict[str, Any]] = {}
            for cond in conditions:
                cm = cond_meta[(sid, cond)]
                l2_list: list[float] = []
                linf_list: list[float] = []
                rms_list: list[float] = []
                for site_id in ordered_site_ids:
                    bucket = grouped_metrics[(sid, cond, site_id)]
                    l2_list.append(float(agg_fn(bucket["l2"])))
                    linf_list.append(float(agg_fn(bucket["linf"])))
                    rms_list.append(float(agg_fn(bucket["rms"])))
                conds_out[cond] = {
                    "prediction": cm["prediction"],
                    "label": cm["label"],
                    "score": cm["score"],
                    "flipped": cm["flipped"],
                    "clean_correct": cm["clean_correct"],
                    "perturbed_correct": cm["perturbed_correct"],
                    "became_incorrect": cm["became_incorrect"],
                    "stratum": cm["stratum"],
                    "budget": cm["budget"],
                    "replicates": len(cond_reps[(sid, cond)]),
                    "l2": l2_list,
                    "linf": linf_list,
                    "rms": rms_list,
                }
            samples_out.append(
                {
                    "id": sid,
                    "ordinal": ordinal,
                    "truth": s_info["truth"],
                    "clean_prediction": s_info["clean_prediction"],
                    "clean_label": s_info["clean_label"],
                    "clean_score": s_info["clean_score"],
                    "conditions": conds_out,
                }
            )

        endpoints = self.manifest.get("ratio_endpoints")
        if not endpoints:
            non_input = [s["site_id"] for s in sites if s["site_id"] != "input"]
            ep_sites = non_input or [s["site_id"] for s in sites]
            endpoints = {"first_site": ep_sites[0], "last_site": ep_sites[-1]} if ep_sites else {}

        model_info = dict(self.manifest.get("model") or {})
        model_info.setdefault("name", "Model")
        model_info["builtin_digits"] = bool(builtin_digits)

        has_labels = any(s["truth"] is not None for s in samples_out)
        return {
            "kind": "layerscope-study",
            "version": 1,
            "model": model_info,
            "input_space": self.manifest.get("input_space")
            or (self.rows[0].input_space if self.rows else "input"),
            "label_policy": self.manifest.get("label_policy")
            or ("labeled" if has_labels else "unlabeled"),
            "replicate_agg": replicate_agg,
            "sites": sites,
            "conditions": conditions,
            "ratio_endpoints": endpoints,
            "manifest": self.manifest,
            "samples": samples_out,
        }

    def export_study_json(
        self,
        path: str | Path,
        *,
        site_labels: Mapping[str, str] | None = None,
        replicate_agg: str = "median",
        builtin_digits: bool = False,
    ) -> dict[str, Any]:
        """Write a versioned Study JSON file directly readable by the Compare page."""
        payload = self.to_study_dict(
            site_labels=site_labels,
            replicate_agg=replicate_agg,
            builtin_digits=builtin_digits,
        )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(payload, allow_nan=False, separators=(",", ":")),
            encoding="utf-8",
        )
        return payload

    def save(
        self,
        directory: str | Path,
        *,
        csv_name: str = "measurements.csv",
        manifest_name: str = "manifest.json",
    ) -> tuple[Path, Path]:
        """Save both measurements CSV and manifest JSON into ``directory``."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        return self.to_csv(root / csv_name), self.to_manifest(root / manifest_name)

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        *,
        manifest_path: str | Path | None = None,
    ) -> StudyResult:
        """Load saved measurements (and optional manifest) without rerunning a model."""
        rows: list[MeasurementRow] = []
        with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                rows.append(
                    MeasurementRow(
                        sample_id=_parse_id(raw["sample_id"]),
                        condition=raw["condition"],
                        replicate=_parse_id(raw["replicate"]),
                        site_id=raw["site_id"],
                        module_path=raw["module_path"],
                        invocation_index=int(raw["invocation_index"]),
                        execution_order=int(raw["execution_order"]),
                        shape=raw["shape"],
                        numel=int(raw["numel"]),
                        l2=float(raw["l2"]),
                        linf=float(raw["linf"]),
                        rms=float(raw["rms"]),
                        declared_budget=_parse_optional_float(raw["declared_budget"]),
                        input_l2=float(raw["input_l2"]),
                        input_linf=float(raw["input_linf"]),
                        input_rms=float(raw["input_rms"]),
                        input_space=raw["input_space"],
                        truth=_parse_optional_int(raw["truth"]),
                        clean_prediction=_parse_optional_int(raw["clean_prediction"]),
                        clean_label=raw["clean_label"] or None,
                        clean_score=_parse_optional_float(raw["clean_score"]),
                        prediction=_parse_optional_int(raw["prediction"]),
                        predicted_label=raw["predicted_label"] or None,
                        score=_parse_optional_float(raw["score"]),
                        flipped=_parse_optional_bool(raw["flipped"]),
                        clean_correct=_parse_optional_bool(raw["clean_correct"]),
                        perturbed_correct=_parse_optional_bool(raw["perturbed_correct"]),
                        became_incorrect=_parse_optional_bool(raw["became_incorrect"]),
                        outcome_stratum=raw["outcome_stratum"],
                    )
                )
        manifest: dict[str, Any] = {}
        if manifest_path is not None and Path(manifest_path).exists():
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        return cls(rows=rows, manifest=manifest)

    def outcomes(self) -> dict[str, OutcomeSummary]:
        """Return per-condition outcome summaries with separate flip and error denominators."""
        return summarize_outcomes(self.rows)

    def site_distributions(
        self, *, metric: str = "linf", replicate_agg: str = "median"
    ) -> dict[tuple[str, str], dict[str, float | int]]:
        return summarize_site_distributions(
            self.rows, metric=metric, replicate_agg=replicate_agg
        )

    def paired_summary(
        self,
        condition_a: str,
        condition_b: str,
        *,
        metric: str = "linf",
        replicate_agg: str = "median",
        n_bootstrap: int = 0,
        ci: float = 0.95,
        seed: int | None = None,
        stratum: str | None = None,
        stratum_condition: str | None = None,
    ) -> list[PairedSiteComparison]:
        """Compute paired statistics comparing ``condition_a`` against ``condition_b``."""
        return paired_comparison(
            self.rows,
            condition_a,
            condition_b,
            metric=metric,
            replicate_agg=replicate_agg,
            n_bootstrap=n_bootstrap,
            ci=ci,
            seed=seed,
            stratum=stratum,
            stratum_condition=stratum_condition,
        )

    def paired_table(
        self,
        condition_a: str,
        condition_b: str,
        *,
        metric: str = "linf",
        replicate_agg: str = "median",
        site_labels: dict[str, str] | None = None,
        precision: int = 3,
        include_diff: bool = False,
        stratum: str | None = None,
        stratum_condition: str | None = None,
    ) -> str:
        """Render a paired comparison Markdown table directly from numeric measurements."""
        comparisons = self.paired_summary(
            condition_a,
            condition_b,
            metric=metric,
            replicate_agg=replicate_agg,
            stratum=stratum,
            stratum_condition=stratum_condition,
        )
        return format_paired_table(
            comparisons,
            site_labels=site_labels,
            precision=precision,
            include_diff=include_diff,
        )

    def ratios(
        self,
        *,
        first_site: str | None = None,
        last_site: str | None = None,
    ) -> dict[str, dict[str, dict[str, float | int | str | None]]]:
        """Compute last-to-first distance ratios, naming both sites and reporting exclusions."""
        endpoints = self.manifest.get("ratio_endpoints", {})
        f_site = first_site or endpoints.get("first_site")
        l_site = last_site or endpoints.get("last_site")
        if f_site is None or l_site is None:
            model_sites = sorted(
                {(r.execution_order, r.site_id) for r in self.rows if r.site_id != "input"}
            )
            if not model_sites:
                model_sites = sorted({(r.execution_order, r.site_id) for r in self.rows})
            if not model_sites:
                raise ValueError("Cannot compute ratios on an empty study.")
            f_site = f_site or model_sites[0][1]
            l_site = l_site or model_sites[-1][1]
        return summarize_ratios(self.rows, first_site=f_site, last_site=l_site)

    def plot_layers(
        self,
        *,
        metric: str = "linf",
        conditions: Sequence[str] | None = None,
        scale: str = "linear",
        show_iqr: bool = True,
        replicate_agg: str = "median",
        stratum: str | None = None,
        stratum_condition: str | None = None,
        site_labels: Mapping[str, str] | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        width: int = 860,
        height: int = 430,
        engine: str = "auto",
    ):
        """Plot layer-wise perturbation medians and IQR ribbons across conditions."""
        from .figures import plot_layers as _plot_layers

        return _plot_layers(
            self,
            metric=metric,
            conditions=conditions,
            scale=scale,
            show_iqr=show_iqr,
            replicate_agg=replicate_agg,
            stratum=stratum,
            stratum_condition=stratum_condition,
            site_labels=site_labels,
            title=title,
            subtitle=subtitle,
            width=width,
            height=height,
            engine=engine,
        )

    def plot_paired_diff(
        self,
        condition_a: str,
        condition_b: str,
        *,
        metric: str = "linf",
        replicate_agg: str = "median",
        n_bootstrap: int = 0,
        ci: float = 0.95,
        seed: int | None = None,
        stratum: str | None = None,
        stratum_condition: str | None = None,
        site_labels: Mapping[str, str] | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        width: int = 860,
        height: int = 420,
        engine: str = "auto",
    ):
        """Plot within-image paired differences (``condition_a - condition_b``) across sites."""
        from .figures import plot_paired_diff as _plot_paired_diff

        return _plot_paired_diff(
            self,
            condition_a,
            condition_b,
            metric=metric,
            replicate_agg=replicate_agg,
            n_bootstrap=n_bootstrap,
            ci=ci,
            seed=seed,
            stratum=stratum,
            stratum_condition=stratum_condition,
            site_labels=site_labels,
            title=title,
            subtitle=subtitle,
            width=width,
            height=height,
            engine=engine,
        )

    def plot_outcomes(
        self,
        *,
        conditions: Sequence[str] | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        width: int = 860,
        height: int | None = None,
        engine: str = "auto",
    ):
        """Plot prediction outcomes per condition with separate flip and error denominators."""
        from .figures import plot_outcomes as _plot_outcomes

        return _plot_outcomes(
            self,
            conditions=conditions,
            title=title,
            subtitle=subtitle,
            width=width,
            height=height,
            engine=engine,
        )

    def to_report(
        self,
        *,
        default_metric: str = "linf",
        default_scale: str = "linear",
        default_pair: tuple[str, str] | None = None,
        site_labels: Mapping[str, str] | None = None,
        replicate_agg: str = "median",
        n_bootstrap: int = 0,
        seed: int | None = None,
        title: str | None = None,
        engine: str = "auto",
    ):
        """Build an interactive offline HTML ``StudyReport`` (displays inline in Jupyter)."""
        from .figures import build_study_report

        return build_study_report(
            self,
            default_metric=default_metric,
            default_scale=default_scale,
            default_pair=default_pair,
            site_labels=site_labels,
            replicate_agg=replicate_agg,
            n_bootstrap=n_bootstrap,
            seed=seed,
            title=title,
            engine=engine,
        )

    def to_html(
        self,
        path: str | Path,
        *,
        default_metric: str = "linf",
        default_scale: str = "linear",
        default_pair: tuple[str, str] | None = None,
        site_labels: Mapping[str, str] | None = None,
        replicate_agg: str = "median",
        n_bootstrap: int = 0,
        seed: int | None = None,
        title: str | None = None,
        engine: str = "auto",
    ) -> Path:
        """Write a self-contained offline interactive HTML study report to ``path``."""
        report = self.to_report(
            default_metric=default_metric,
            default_scale=default_scale,
            default_pair=default_pair,
            site_labels=site_labels,
            replicate_agg=replicate_agg,
            n_bootstrap=n_bootstrap,
            seed=seed,
            title=title,
            engine=engine,
        )
        return report.save(path)

    def _repr_html_(self) -> str:
        """Jupyter/IPython rich summary with inline vector layer figure."""
        if not self.rows:
            return "<div><strong>LayerScope StudyResult</strong> (empty)</div>"
        fig = self.plot_layers(metric="linf")
        model_name = (self.manifest.get("model") or {}).get("name") or "Model"
        n_samples = len({r.sample_id for r in self.rows})
        conds = sorted({r.condition for r in self.rows})
        return (
            "<div style='border:1px solid #ded9cd;border-radius:12px;padding:14px 16px;background:#fffefa;'>"
            f"<div style='font:600 13px \"DM Sans\",Arial,sans-serif;color:#706a60;margin-bottom:8px;'>"
            f"LayerScope StudyResult · {model_name} · {n_samples} samples · conditions: {', '.join(conds)}</div>"
            f"{fig.to_svg()}</div>"
        )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches: Iterable[PairedBatch | Mapping[str, Any]],
    layers: Sequence[str | SiteSpec],
    *,
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    model_name: str | None = None,
    weights_id: str | None = None,
    transform_description: str | None = None,
    classes: Sequence[str] | None = None,
    include_input: bool = True,
    input_space: str | None = None,
    output_selector: Callable[..., torch.Tensor] | None = None,
    logits_selector: Callable[[Any], torch.Tensor] | None = None,
    ratio_endpoints: tuple[str, str] | None = None,
    seed: int | str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> StudyResult:
    """Evaluate a model across aligned paired batches, processing one batch at a time.

    Validates strict pairing (consistent conditions, no duplicate keys, matching
    shapes, matching module call sequences), computes full-tensor float64
    distances before any reduction, separates flips from clean-correct error
    rates, and emits both tidy measurements and a reproducible run manifest.
    """
    ensure_eval_mode(model)
    specs = normalize_site_specs(model, layers)

    resolved_space = (
        input_space
        if input_space is not None
        else ("pixel" if preprocess is not None else "input")
    )
    if resolved_space not in ("pixel", "normalized", "input"):
        raise ValueError(
            f"input_space must be 'pixel', 'normalized', or 'input', got {resolved_space!r}."
        )

    rows: list[MeasurementRow] = []
    seen_keys: set[tuple[str | int, str, str | int]] = set()
    expected_conditions: tuple[str, ...] | None = None
    expected_site_ids: list[str] | None = None
    expected_labeled: bool | None = None
    site_metadata: dict[str, dict[str, Any]] = {}
    unique_samples: set[str | int] = set()
    replicates_by_cond: dict[str, set[str | int]] = defaultdict(set)
    budgets_by_cond: dict[str, set[float | None]] = defaultdict(set)
    input_norms_by_cond: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"l2": [], "linf": [], "rms": []}
    )
    n_batches = 0

    for batch_idx, raw_batch in enumerate(batches):
        batch = _coerce_batch(raw_batch)
        n_batches += 1

        clean = batch.clean
        if not isinstance(clean, torch.Tensor) or clean.ndim < 2 or clean.shape[0] < 1:
            raise ValueError(
                f"Batch {batch_idx}: clean must be a nonempty batch-first Tensor with ndim >= 2."
            )
        bsz = int(clean.shape[0])

        sample_ids = [_normalize_id(sid) for sid in batch.sample_ids]
        if len(sample_ids) != bsz:
            raise ValueError(
                f"Batch {batch_idx}: len(sample_ids)={len(sample_ids)} does not match batch size {bsz}."
            )
        if len(set(sample_ids)) != bsz:
            raise ValueError(f"Batch {batch_idx}: duplicate sample_ids within batch.")

        if not batch.conditions:
            raise ValueError(f"Batch {batch_idx}: conditions mapping must be nonempty.")
        cond_names = tuple(batch.conditions.keys())
        if expected_conditions is None:
            expected_conditions = cond_names
        elif set(cond_names) != set(expected_conditions):
            missing = sorted(set(expected_conditions) - set(cond_names))
            extra = sorted(set(cond_names) - set(expected_conditions))
            raise ValueError(
                f"Batch {batch_idx}: inconsistent conditions (missing={missing}, extra={extra})."
            )

        # Validate labels policy consistency across batches
        batch_labeled = batch.labels is not None
        if expected_labeled is None:
            expected_labeled = batch_labeled
        elif batch_labeled != expected_labeled:
            raise ValueError(
                f"Batch {batch_idx}: mixed labeled and unlabeled batches are not allowed."
            )

        labels_list: list[int] | None = None
        if batch.labels is not None:
            if isinstance(batch.labels, torch.Tensor):
                if batch.labels.ndim != 1 or batch.labels.shape[0] != bsz:
                    raise ValueError(
                        f"Batch {batch_idx}: labels tensor must have shape [{bsz}], "
                        f"got {tuple(batch.labels.shape)}."
                    )
                labels_list = [int(v) for v in batch.labels.detach().cpu().tolist()]
            else:
                labels_list = [int(v) for v in batch.labels]
                if len(labels_list) != bsz:
                    raise ValueError(
                        f"Batch {batch_idx}: len(labels)={len(labels_list)} != batch size {bsz}."
                    )

        # Validate condition tensor shapes and duplicate (sample_id, condition, replicate) keys upfront
        cond_replicates: dict[str, str | int] = {}
        cond_budgets: dict[str, float | None] = {}
        for cond_name in expected_conditions:
            pert = batch.conditions[cond_name]
            if not isinstance(pert, torch.Tensor):
                raise TypeError(
                    f"Batch {batch_idx}, condition {cond_name!r}: expected Tensor, got {type(pert).__name__}."
                )
            if pert.shape != clean.shape:
                raise ValueError(
                    f"Batch {batch_idx}, condition {cond_name!r}: shape mismatch "
                    f"{tuple(pert.shape)} vs clean {tuple(clean.shape)}."
                )
            rep = _resolve_replicate(batch.replicate, cond_name)
            cond_replicates[cond_name] = rep
            cond_budgets[cond_name] = _resolve_budget(batch.budgets, cond_name)
            for sid in sample_ids:
                key = (sid, cond_name, rep)
                if key in seen_keys:
                    raise ValueError(
                        f"Duplicate paired key (sample_id={sid!r}, condition={cond_name!r}, replicate={rep!r})."
                    )

        # Run clean pass once for this batch
        clean_pass = capture_forward(
            model,
            clean,
            specs,
            preprocess=preprocess,
            output_selector=output_selector,
            logits_selector=logits_selector,
            min_calls=1,
            max_calls=None,
            require_logits=batch_labeled,
        )
        clean_site_ids = [s.site_id for s in clean_pass.sites]
        if expected_site_ids is None:
            expected_site_ids = clean_site_ids
        elif clean_site_ids != expected_site_ids:
            raise ValueError(
                f"Batch {batch_idx}: clean pass module call sequence {clean_site_ids} "
                f"differs from previous batches {expected_site_ids}."
            )

        clean_preds: list[int] | None = None
        clean_labels_str: list[str] | None = None
        clean_scores: list[float] | None = None
        if clean_pass.logits is not None:
            probs = clean_pass.logits.to(dtype=torch.float64).softmax(dim=1)
            scores_t, preds_t = probs.max(dim=1)
            clean_preds = [int(v) for v in preds_t.tolist()]
            clean_labels_str = [
                str(classes[idx] if classes is not None else idx) for idx in clean_preds
            ]
            clean_scores = [sanitize_browser_float(v) for v in scores_t.tolist()]

        in_clean_eval = (
            preprocess(clean.clone())
            if (resolved_space == "normalized" and preprocess is not None)
            else clean
        )

        # Run each condition pass and record paired measurements
        for cond_name in expected_conditions:
            pert = batch.conditions[cond_name]
            rep = cond_replicates[cond_name]
            budget = cond_budgets[cond_name]

            pert_pass = capture_forward(
                model,
                pert,
                specs,
                preprocess=preprocess,
                output_selector=output_selector,
                logits_selector=logits_selector,
                min_calls=1,
                max_calls=None,
                require_logits=batch_labeled,
            )
            pert_site_ids = [s.site_id for s in pert_pass.sites]
            if pert_site_ids != clean_site_ids:
                raise ValueError(
                    f"Batch {batch_idx}, condition {cond_name!r}: module call sequence "
                    f"{pert_site_ids} differs from clean pass {clean_site_ids}."
                )

            in_pert_eval = (
                preprocess(pert.clone())
                if (resolved_space == "normalized" and preprocess is not None)
                else pert
            )
            in_l2, in_linf, in_rms, in_shape, in_numel = compute_batch_distances(
                in_clean_eval, in_pert_eval
            )
            in_shape_str = "x".join(str(d) for d in in_shape)

            pert_preds: list[int] | None = None
            pert_labels_str: list[str] | None = None
            pert_scores: list[float] | None = None
            if pert_pass.logits is not None and clean_preds is not None:
                p_probs = pert_pass.logits.to(dtype=torch.float64).softmax(dim=1)
                p_scores_t, p_preds_t = p_probs.max(dim=1)
                pert_preds = [int(v) for v in p_preds_t.tolist()]
                pert_labels_str = [
                    str(classes[idx] if classes is not None else idx) for idx in pert_preds
                ]
                pert_scores = [sanitize_browser_float(v) for v in p_scores_t.tolist()]

            # Mark keys as seen only after forward passes succeed
            for sid in sample_ids:
                seen_keys.add((sid, cond_name, rep))
                unique_samples.add(sid)
            replicates_by_cond[cond_name].add(rep)
            budgets_by_cond[cond_name].add(budget)
            input_norms_by_cond[cond_name]["l2"].extend(in_l2)
            input_norms_by_cond[cond_name]["linf"].extend(in_linf)
            input_norms_by_cond[cond_name]["rms"].extend(in_rms)

            # Precompute site distances across the batch
            site_batches: list[
                tuple[str, str, int, int, str, int, list[float], list[float], list[float]]
            ] = []
            if include_input:
                site_batches.append(
                    (
                        "input",
                        "__input__",
                        1,
                        0,
                        in_shape_str,
                        in_numel,
                        in_l2,
                        in_linf,
                        in_rms,
                    )
                )
                site_metadata.setdefault(
                    "input",
                    {
                        "site_id": "input",
                        "module_path": "__input__",
                        "invocation_index": 1,
                        "execution_order": 0,
                        "shape": list(in_shape),
                        "numel": in_numel,
                    },
                )

            for site_c, site_p in zip(clean_pass.sites, pert_pass.sites):
                if site_c.tensor.shape != site_p.tensor.shape:
                    raise ValueError(
                        f"Batch {batch_idx}, condition {cond_name!r}, site {site_c.site_id!r}: "
                        f"shape mismatch {tuple(site_p.tensor.shape)} vs {tuple(site_c.tensor.shape)}."
                    )
                s_l2, s_linf, s_rms, s_shape, s_numel = compute_batch_distances(
                    site_c.tensor, site_p.tensor
                )
                s_shape_str = "x".join(str(d) for d in s_shape)
                site_batches.append(
                    (
                        site_c.site_id,
                        site_c.module_path,
                        site_c.invocation_index,
                        site_c.execution_order,
                        s_shape_str,
                        s_numel,
                        s_l2,
                        s_linf,
                        s_rms,
                    )
                )
                site_metadata.setdefault(
                    site_c.site_id,
                    {
                        "site_id": site_c.site_id,
                        "module_path": site_c.module_path,
                        "invocation_index": site_c.invocation_index,
                        "execution_order": site_c.execution_order,
                        "shape": list(s_shape),
                        "numel": s_numel,
                    },
                )

            for i in range(bsz):
                sid = sample_ids[i]
                truth = labels_list[i] if labels_list is not None else None
                c_pred = clean_preds[i] if clean_preds is not None else None
                c_lbl = clean_labels_str[i] if clean_labels_str is not None else None
                c_scr = clean_scores[i] if clean_scores is not None else None
                p_pred = pert_preds[i] if pert_preds is not None else None
                p_lbl = pert_labels_str[i] if pert_labels_str is not None else None
                p_scr = pert_scores[i] if pert_scores is not None else None

                flipped = (p_pred != c_pred) if (c_pred is not None and p_pred is not None) else None
                clean_correct = (c_pred == truth) if (truth is not None and c_pred is not None) else None
                pert_correct = (p_pred == truth) if (truth is not None and p_pred is not None) else None
                became_incorrect = (
                    (clean_correct and not pert_correct)
                    if (clean_correct is not None and pert_correct is not None)
                    else None
                )
                stratum = _outcome_stratum(
                    flipped=flipped,
                    clean_correct=clean_correct,
                    perturbed_correct=pert_correct,
                )

                for (
                    site_id,
                    mod_path,
                    inv_idx,
                    exec_ord,
                    sh_str,
                    n_el,
                    l2_vals,
                    linf_vals,
                    rms_vals,
                ) in site_batches:
                    rows.append(
                        MeasurementRow(
                            sample_id=sid,
                            condition=cond_name,
                            replicate=rep,
                            site_id=site_id,
                            module_path=mod_path,
                            invocation_index=inv_idx,
                            execution_order=exec_ord,
                            shape=sh_str,
                            numel=n_el,
                            l2=l2_vals[i],
                            linf=linf_vals[i],
                            rms=rms_vals[i],
                            declared_budget=budget,
                            input_l2=in_l2[i],
                            input_linf=in_linf[i],
                            input_rms=in_rms[i],
                            input_space=resolved_space,
                            truth=truth,
                            clean_prediction=c_pred,
                            clean_label=c_lbl,
                            clean_score=c_scr,
                            prediction=p_pred,
                            predicted_label=p_lbl,
                            score=p_scr,
                            flipped=flipped,
                            clean_correct=clean_correct,
                            perturbed_correct=pert_correct,
                            became_incorrect=became_incorrect,
                            outcome_stratum=stratum,
                        )
                    )

    if n_batches == 0:
        raise ValueError("batches iterable yielded zero batches.")

    ordered_sites = sorted(
        site_metadata.values(), key=lambda m: (m["execution_order"], m["site_id"])
    )
    model_only_sites = [s["site_id"] for s in ordered_sites if s["site_id"] != "input"]
    if ratio_endpoints is not None:
        first_site, last_site = ratio_endpoints
    elif model_only_sites:
        first_site, last_site = model_only_sites[0], model_only_sites[-1]
    else:
        first_site, last_site = ordered_sites[0]["site_id"], ordered_sites[-1]["site_id"]

    ratio_stats = summarize_ratios(rows, first_site=first_site, last_site=last_site)
    outcome_stats = summarize_outcomes(rows)

    actual_input_norms: dict[str, dict[str, dict[str, float]]] = {}
    for cond_name, norm_dict in input_norms_by_cond.items():
        actual_input_norms[cond_name] = {}
        for metric_name, vals in norm_dict.items():
            arr = np.asarray(vals, dtype=np.float64)
            q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
            actual_input_norms[cond_name][metric_name] = {
                "min": float(np.min(arr)),
                "q25": float(q25),
                "median": float(med),
                "q75": float(q75),
                "max": float(np.max(arr)),
            }

    from . import __version__

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "package_versions": {
            "layerscope": __version__,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "model": {
            "name": model_name or type(model).__name__,
            "class_name": f"{type(model).__module__}.{type(model).__qualname__}",
            "weights_id": weights_id,
        },
        "transform": {
            "has_preprocess": preprocess is not None,
            "description": transform_description
            or (repr(preprocess) if preprocess is not None else "identity"),
        },
        "input_space": resolved_space,
        "include_input": include_input,
        "sites": ordered_sites,
        "conditions": list(expected_conditions or ()),
        "replicates": {
            cond: sorted(reps, key=lambda x: (isinstance(x, str), str(x)))
            for cond, reps in replicates_by_cond.items()
        },
        "declared_budgets": {
            cond: sorted([b for b in bs if b is not None])
            for cond, bs in budgets_by_cond.items()
        },
        "actual_input_norms": actual_input_norms,
        "label_policy": "labeled" if expected_labeled else "unlabeled",
        "sample_count": len(unique_samples),
        "batch_count": n_batches,
        "row_count": len(rows),
        "ratio_endpoints": {"first_site": first_site, "last_site": last_site},
        "excluded_ratios": {
            cond: {m: ratio_stats[cond][m]["n_excluded"] for m in ("l2", "linf", "rms")}
            for cond in ratio_stats
        },
        "ratios": ratio_stats,
        "outcomes": {
            cond: {
                "label_policy": o.label_policy,
                "n_pairs": o.n_pairs,
                "n_flips": o.n_flips,
                "flip_rate": o.flip_rate,
                "n_clean_correct": o.n_clean_correct,
                "n_clean_incorrect": o.n_clean_incorrect,
                "n_errors_among_clean_correct": o.n_errors_among_clean_correct,
                "error_rate_among_clean_correct": o.error_rate_among_clean_correct,
                "n_stayed_correct_among_clean_correct": o.n_stayed_correct_among_clean_correct,
                "strata_counts": o.strata_counts,
            }
            for cond, o in outcome_stats.items()
        },
        "seed": seed,
        "raw_tensors_saved": False,
    }
    if metadata:
        manifest["metadata"] = dict(metadata)

    return StudyResult(rows=rows, manifest=manifest)
