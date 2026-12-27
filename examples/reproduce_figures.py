"""Reproduce LayerScope vector figures and offline HTML solely from saved results.

Requires NO model execution or PyTorch forward passes: only saved CSV + manifest
(and an optional saved v1 ``run.json``).

Usage:
    # 1. Generate saved measurements (once):
    .venv/bin/python examples/reproduce_digits.py --out-dir artifacts/digits_reference

    # 2. Reproduce every static SVG figure + offline interactive HTML without rerunning the model:
    .venv/bin/python examples/reproduce_figures.py \
        --csv artifacts/digits_reference/measurements.csv \
        --manifest artifacts/digits_reference/manifest.json \
        --run-json artifacts/digits_reference/sample_001_pgd_run.json \
        --out-dir artifacts/digits_figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import layerscope as ls


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate static SVG plots and offline HTML report from saved LayerScope files."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Saved tidy measurements.csv.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional saved manifest.json.")
    parser.add_argument("--run-json", type=Path, default=None, help="Optional saved v1 run.json.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/digits_figures"))
    parser.add_argument("--bootstrap", type=int, default=1000, help="Paired bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()

    study = ls.StudyResult.from_csv(args.csv, manifest_path=args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Use human-readable labels when plotting the Digits CNN sites
    site_ids = {r.site_id for r in study.rows}
    labels = ls.DIGITS_DISPLAY_LABELS if {"conv1", "maxpool", "logits"}.issubset(site_ids) else None

    conds = []
    for r in study.rows:
        if r.condition not in conds:
            conds.append(r.condition)

    outputs: list[Path] = []

    # 1. Layer-wise ℓ∞ plot (linear and log)
    outputs.append(
        study.plot_layers(metric="linf", conditions=conds, scale="linear", site_labels=labels).save(
            args.out_dir / "layers_linf_linear.svg"
        )
    )
    outputs.append(
        study.plot_layers(metric="linf", conditions=conds, scale="log", site_labels=labels).save(
            args.out_dir / "layers_linf_log.svg"
        )
    )

    # 2. Paired difference plot (all samples + stayed-correct secondary stratum if present)
    if len(conds) >= 2:
        outputs.append(
            study.plot_paired_diff(
                conds[0],
                conds[1],
                metric="linf",
                n_bootstrap=args.bootstrap,
                seed=args.seed,
                site_labels=labels,
            ).save(args.out_dir / "paired_diff_linf.svg")
        )
        strata_present = {r.outcome_stratum for r in study.rows if r.condition == conds[0]}
        if "clean_correct_stayed_correct" in strata_present:
            outputs.append(
                study.plot_paired_diff(
                    conds[0],
                    conds[1],
                    metric="linf",
                    stratum="clean_correct_stayed_correct",
                    stratum_condition=conds[0],
                    n_bootstrap=args.bootstrap,
                    seed=args.seed,
                    site_labels=labels,
                ).save(args.out_dir / "paired_diff_linf_stayed_correct.svg")
            )

    # 3. Prediction outcome breakdown with separate denominators
    outputs.append(study.plot_outcomes(conditions=conds).save(args.out_dir / "outcomes.svg"))

    # 4. Self-contained offline interactive HTML report
    outputs.append(
        study.to_html(
            args.out_dir / "study_report.html",
            default_metric="linf",
            default_pair=(conds[0], conds[1]) if len(conds) >= 2 else None,
            site_labels=labels,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )
    )

    # 5. Optional single-pair figure from saved v1 run.json
    if args.run_json is not None and args.run_json.exists():
        outputs.append(
            ls.plot_single_pair(args.run_json, metric="l2").save(
                args.out_dir / "single_pair_l2.svg"
            )
        )

    for path in outputs:
        print("Generated", path)


if __name__ == "__main__":
    main()
