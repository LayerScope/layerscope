"""Paired statistics, replicate aggregation, outcome summaries, and tables."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from .types import (
    BootstrapCI,
    MeasurementRow,
    OutcomeSummary,
    PairedSiteComparison,
)


def _metric_value(row: MeasurementRow, metric: str) -> float:
    if metric == "l2":
        return row.l2
    if metric == "linf":
        return row.linf
    if metric == "rms":
        return row.rms
    raise ValueError(f"Unknown metric {metric!r}; expected 'l2', 'linf', or 'rms'.")


def _aggregate_replicates(values: list[float], mode: str) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if mode == "median":
        return float(np.median(arr))
    if mode == "mean":
        return float(np.mean(arr))
    raise ValueError(f"Unknown replicate_agg {mode!r}; expected 'median' or 'mean'.")


def _quartiles(arr: np.ndarray) -> tuple[float, float, float]:
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
    return float(q25), float(med), float(q75)


def summarize_site_distributions(
    rows: Sequence[MeasurementRow],
    *,
    metric: str = "linf",
    replicate_agg: str = "median",
) -> dict[tuple[str, str], dict[str, float | int]]:
    """Summarize per-(condition, site) distributions after within-image replicate aggregation."""
    grouped: dict[tuple[str, str, str | int], list[float]] = defaultdict(list)
    order: dict[str, int] = {}
    for r in rows:
        grouped[(r.condition, r.site_id, r.sample_id)].append(_metric_value(r, metric))
        order[r.site_id] = r.execution_order

    by_cond_site: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (cond, site_id, _sid), vals in grouped.items():
        by_cond_site[(cond, site_id)].append(_aggregate_replicates(vals, replicate_agg))

    summary: dict[tuple[str, str], dict[str, float | int]] = {}
    for (cond, site_id), vals in sorted(
        by_cond_site.items(), key=lambda kv: (kv[0][0], order[kv[0][1]], kv[0][1])
    ):
        arr = np.asarray(vals, dtype=np.float64)
        q25, med, q75 = _quartiles(arr)
        summary[(cond, site_id)] = {
            "n": int(arr.size),
            "min": float(np.min(arr)),
            "q25": q25,
            "median": med,
            "q75": q75,
            "max": float(np.max(arr)),
        }
    return summary


def paired_comparison(
    rows: Sequence[MeasurementRow],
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
    """Compare two conditions paired by ``sample_id`` across all captured sites.

    Aggregates repeated replicates within each ``(sample_id, condition, site_id)``
    before summarizing across images. When ``n_bootstrap > 0``, resamples image
    IDs together across conditions to compute paired percentile bootstrap CIs.

    If ``stratum`` is provided, filters to ``sample_id``s whose outcome stratum
    under ``stratum_condition`` (defaults to ``condition_a``) equals ``stratum``.
    """
    if condition_a == condition_b:
        raise ValueError("condition_a and condition_b must be distinct conditions.")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be >= 0.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must lie strictly between 0 and 1.")

    allowed_ids: set[str | int] | None = None
    if stratum is not None:
        ref_cond = stratum_condition or condition_a
        allowed_ids = {
            r.sample_id
            for r in rows
            if r.condition == ref_cond and r.outcome_stratum == stratum
        }
        if not allowed_ids:
            raise ValueError(
                f"No samples matched stratum={stratum!r} for condition={ref_cond!r}."
            )

    # Collect per-(site_id, condition, sample_id) values across replicates
    per_site: dict[str, dict[str, dict[str | int, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    site_order: dict[str, int] = {}

    for r in rows:
        if r.condition not in (condition_a, condition_b):
            continue
        if allowed_ids is not None and r.sample_id not in allowed_ids:
            continue
        site_order[r.site_id] = r.execution_order
        per_site[r.site_id][r.condition][r.sample_id].append(_metric_value(r, metric))

    if not per_site:
        raise ValueError(
            f"No rows found for conditions {condition_a!r} and {condition_b!r}."
        )

    ordered_sites = sorted(per_site.keys(), key=lambda s: (site_order[s], s))

    # Establish shared ordered sample_ids across all sites and verify strict pairing
    first_site_data = per_site[ordered_sites[0]]
    ids_a = set(first_site_data.get(condition_a, {}).keys())
    ids_b = set(first_site_data.get(condition_b, {}).keys())
    if not ids_a or not ids_b:
        raise ValueError(
            f"Missing data for one of the conditions ({condition_a!r}, {condition_b!r})."
        )
    if ids_a != ids_b:
        only_a = len(ids_a - ids_b)
        only_b = len(ids_b - ids_a)
        raise ValueError(
            f"Unpaired sample_ids between {condition_a!r} and {condition_b!r} at site "
            f"{ordered_sites[0]!r}: {only_a} only in {condition_a!r}, {only_b} only in {condition_b!r}."
        )

    common_ids = sorted(ids_a, key=lambda x: (isinstance(x, str), str(x) if isinstance(x, str) else x))
    n_pairs = len(common_ids)

    boot_indices: np.ndarray | None = None
    alpha = (1.0 - ci) / 2.0
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boot_indices = rng.integers(0, n_pairs, size=(n_bootstrap, n_pairs))

    results: list[PairedSiteComparison] = []
    for site_id in ordered_sites:
        cond_map = per_site[site_id]
        site_ids_a = set(cond_map.get(condition_a, {}).keys())
        site_ids_b = set(cond_map.get(condition_b, {}).keys())
        if site_ids_a != ids_a or site_ids_b != ids_b:
            raise ValueError(
                f"Sample pairing mismatch at site {site_id!r} compared to {ordered_sites[0]!r}."
            )

        arr_a = np.asarray(
            [_aggregate_replicates(cond_map[condition_a][sid], replicate_agg) for sid in common_ids],
            dtype=np.float64,
        )
        arr_b = np.asarray(
            [_aggregate_replicates(cond_map[condition_b][sid], replicate_agg) for sid in common_ids],
            dtype=np.float64,
        )
        diffs = arr_a - arr_b

        q25_a, med_a, q75_a = _quartiles(arr_a)
        q25_b, med_b, q75_b = _quartiles(arr_b)
        diff_q25, diff_med, diff_q75 = _quartiles(diffs)

        n_gt = int(np.sum(arr_a > arr_b))
        n_eq = int(np.sum(arr_a == arr_b))
        n_lt = int(np.sum(arr_a < arr_b))

        diff_ci = med_a_ci = med_b_ci = None
        if boot_indices is not None:
            boot_diff_meds = np.median(diffs[boot_indices], axis=1)
            boot_a_meds = np.median(arr_a[boot_indices], axis=1)
            boot_b_meds = np.median(arr_b[boot_indices], axis=1)
            lo_d, hi_d = np.quantile(boot_diff_meds, [alpha, 1.0 - alpha])
            lo_a, hi_a = np.quantile(boot_a_meds, [alpha, 1.0 - alpha])
            lo_b, hi_b = np.quantile(boot_b_meds, [alpha, 1.0 - alpha])
            diff_ci = BootstrapCI(float(lo_d), float(hi_d), ci, n_bootstrap)
            med_a_ci = BootstrapCI(float(lo_a), float(hi_a), ci, n_bootstrap)
            med_b_ci = BootstrapCI(float(lo_b), float(hi_b), ci, n_bootstrap)

        results.append(
            PairedSiteComparison(
                site_id=site_id,
                execution_order=site_order[site_id],
                metric=metric,
                condition_a=condition_a,
                condition_b=condition_b,
                n_pairs=n_pairs,
                median_a=med_a,
                q25_a=q25_a,
                q75_a=q75_a,
                median_b=med_b,
                q25_b=q25_b,
                q75_b=q75_b,
                n_a_greater_b=n_gt,
                n_equal=n_eq,
                n_b_greater_a=n_lt,
                diff_median=diff_med,
                diff_q25=diff_q25,
                diff_q75=diff_q75,
                diff_ci=diff_ci,
                median_a_ci=med_a_ci,
                median_b_ci=med_b_ci,
            )
        )

    return results


def summarize_outcomes(rows: Sequence[MeasurementRow]) -> dict[str, OutcomeSummary]:
    """Summarize prediction flips and clean-correct error rates with separate denominators.

    Without ground-truth labels, reports flips only and leaves error fields as ``None``.
    """
    # Deduplicate to one record per (condition, sample_id, replicate)
    per_pair: dict[tuple[str, str | int, str | int], MeasurementRow] = {}
    conditions_seen: list[str] = []
    for r in rows:
        key = (r.condition, r.sample_id, r.replicate)
        if r.condition not in conditions_seen:
            conditions_seen.append(r.condition)
        if key not in per_pair:
            per_pair[key] = r

    summaries: dict[str, OutcomeSummary] = {}
    for cond in conditions_seen:
        cond_rows = [r for (c, _, _), r in per_pair.items() if c == cond]
        n_pairs = len(cond_rows)
        has_preds = all(r.flipped is not None for r in cond_rows)
        has_labels = all(r.truth is not None for r in cond_rows)

        if not has_preds:
            summaries[cond] = OutcomeSummary(
                condition=cond,
                label_policy="unlabeled" if not has_labels else "labeled",
                n_pairs=n_pairs,
                n_flips=0,
                flip_rate=None,
                n_clean_correct=None,
                n_clean_incorrect=None,
                n_errors_among_clean_correct=None,
                error_rate_among_clean_correct=None,
                n_stayed_correct_among_clean_correct=None,
                strata_counts={"no_predictions": n_pairs},
            )
            continue

        n_flips = sum(1 for r in cond_rows if r.flipped)
        flip_rate = n_flips / n_pairs if n_pairs > 0 else None
        strata: dict[str, int] = defaultdict(int)
        for r in cond_rows:
            strata[r.outcome_stratum] += 1

        if has_labels:
            n_clean_correct = sum(1 for r in cond_rows if r.clean_correct)
            n_clean_incorrect = sum(1 for r in cond_rows if r.clean_correct is False)
            n_errors = sum(1 for r in cond_rows if r.became_incorrect)
            n_stayed = sum(
                1 for r in cond_rows if r.clean_correct and r.perturbed_correct
            )
            err_rate = n_errors / n_clean_correct if n_clean_correct > 0 else None
            summaries[cond] = OutcomeSummary(
                condition=cond,
                label_policy="labeled",
                n_pairs=n_pairs,
                n_flips=n_flips,
                flip_rate=flip_rate,
                n_clean_correct=n_clean_correct,
                n_clean_incorrect=n_clean_incorrect,
                n_errors_among_clean_correct=n_errors,
                error_rate_among_clean_correct=err_rate,
                n_stayed_correct_among_clean_correct=n_stayed,
                strata_counts=dict(sorted(strata.items())),
            )
        else:
            summaries[cond] = OutcomeSummary(
                condition=cond,
                label_policy="unlabeled",
                n_pairs=n_pairs,
                n_flips=n_flips,
                flip_rate=flip_rate,
                n_clean_correct=None,
                n_clean_incorrect=None,
                n_errors_among_clean_correct=None,
                error_rate_among_clean_correct=None,
                n_stayed_correct_among_clean_correct=None,
                strata_counts=dict(sorted(strata.items())),
            )

    return summaries


def summarize_ratios(
    rows: Sequence[MeasurementRow],
    *,
    first_site: str,
    last_site: str,
) -> dict[str, dict[str, dict[str, float | int | str | None]]]:
    """Compute last-to-first distance ratios per condition and metric, reporting exclusions."""
    by_pair: dict[tuple[str, str | int, str | int], dict[str, MeasurementRow]] = defaultdict(dict)
    conditions: list[str] = []
    for r in rows:
        if r.condition not in conditions:
            conditions.append(r.condition)
        if r.site_id in (first_site, last_site):
            by_pair[(r.condition, r.sample_id, r.replicate)][r.site_id] = r

    out: dict[str, dict[str, dict[str, float | int | str | None]]] = {}
    for cond in conditions:
        cond_pairs = [m for (c, _, _), m in by_pair.items() if c == cond]
        out[cond] = {}
        for metric in ("l2", "linf", "rms"):
            valid: list[float] = []
            excluded = 0
            for site_map in cond_pairs:
                if first_site not in site_map or last_site not in site_map:
                    excluded += 1
                    continue
                denom = _metric_value(site_map[first_site], metric)
                numer = _metric_value(site_map[last_site], metric)
                if denom == 0.0:
                    excluded += 1
                else:
                    valid.append(numer / denom)
            if valid:
                arr = np.asarray(valid, dtype=np.float64)
                q25, med, q75 = _quartiles(arr)
            else:
                q25 = med = q75 = None
            out[cond][metric] = {
                "first_site": first_site,
                "last_site": last_site,
                "n_total": len(cond_pairs),
                "n_valid": len(valid),
                "n_excluded": excluded,
                "median": med,
                "q25": q25,
                "q75": q75,
            }
    return out


def format_paired_table(
    comparisons: Iterable[PairedSiteComparison],
    *,
    site_labels: dict[str, str] | None = None,
    precision: int = 3,
    include_diff: bool = False,
) -> str:
    """Format paired comparison statistics as a Markdown table directly from numeric data."""
    items = list(comparisons)
    if not items:
        return ""
    first = items[0]
    metric_label = {"l2": "ℓ₂", "linf": "ℓ∞", "rms": "RMS"}.get(first.metric, first.metric)
    a_name = first.condition_a
    b_name = first.condition_b

    headers = [
        "Site",
        f"Median {a_name} {metric_label}",
        f"Median {b_name} {metric_label}",
        f"Images with larger {a_name} {metric_label}",
    ]
    align = ["---", "---:", "---:", "---:"]
    if include_diff:
        headers.append(f"Median paired diff ({a_name} − {b_name})")
        align.append("---:")

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    for row in items:
        label = site_labels.get(row.site_id, row.site_id) if site_labels else row.site_id
        cells = [
            label,
            f"{row.median_a:.{precision}f}",
            f"{row.median_b:.{precision}f}",
            f"{row.n_a_greater_b} / {row.n_pairs}",
        ]
        if include_diff:
            cells.append(f"{row.diff_median:.{precision}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
