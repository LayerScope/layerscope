"""End-to-end local reproduction of the LayerScope Digits CNN reference study.

Generates:
  1. A single-pair v1 browser JSON (sample #001, dataset ID 203, PGD eps=0.125)
     that can be opened directly on the existing LayerScope site (/import/).
  2. Full 360-image paired measurements CSV and machine-readable run manifest.
  3. Numerical parity verification against layerscope_digits_baseline.csv.
  4. The paired summary table regenerated solely from the saved CSV file.

Usage:
    python examples/reproduce_digits.py --out-dir artifacts/digits_reference
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import layerscope as ls


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the Digits CNN reference study.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/digits_reference"),
        help="Output directory for run.json, measurements.csv, manifest.json, and fixed inputs.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Evaluation batch size.")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Model execution precision.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Number of paired bootstrap resamples for logit difference CI (0 to disable).",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    ref_path = out_dir / "digits_reference_inputs.npz"
    study, report = ls.reproduce_digits_reference(
        dist_dir="dist",
        baseline_csv="layerscope_digits_baseline.csv",
        reference_inputs_path=ref_path,
        batch_size=args.batch_size,
        dtype=dtype,
    )

    csv_path, manifest_path = study.save(out_dir)
    study_json_path = out_dir / "digits-study.json"
    study.export_study_json(
        study_json_path,
        site_labels=ls.DIGITS_DISPLAY_LABELS,
        builtin_digits=True,
    )

    # Also export sample #001 (dataset ID 203, PGD eps=0.125) as a v1 browser JSON
    model = ls.load_digits_model("dist/model.js", dtype=dtype)
    ref_inputs = ls.DigitsReferenceInputs.load_npz(ref_path)
    clean_0 = torch.from_numpy(ref_inputs.clean[0:1].reshape(1, 1, 8, 8)).to(dtype=dtype)
    pgd_0 = torch.from_numpy(ref_inputs.conditions["pgd"][0:1].reshape(1, 1, 8, 8)).to(dtype=dtype)
    single_run = ls.compare(
        model,
        clean_0,
        pgd_0,
        layers=ls.DIGITS_SITE_SPECS,
        name="Digits CNN (PyTorch)",
        method="PGD · 12 steps · ε = 0.125",
        classes=[str(i) for i in range(10)],
        thumbnails=True,
        maps=True,
        note=f"Sample #001 (dataset ID {int(ref_inputs.sample_ids[0])}), true label {int(ref_inputs.labels[0])}.",
    )
    run_json_path = out_dir / "sample_001_pgd_run.json"
    single_run.export_json(run_json_path)

    # Reload from saved CSV to confirm summary regeneration requires no model execution
    reloaded = ls.StudyResult.from_csv(csv_path, manifest_path=manifest_path)
    table = reloaded.paired_table(
        "pgd",
        "random",
        metric="linf",
        site_labels=ls.DIGITS_DISPLAY_LABELS,
        include_diff=True,
    )
    logits_all = [
        c
        for c in reloaded.paired_summary(
            "pgd",
            "random",
            metric="linf",
            n_bootstrap=args.bootstrap,
            seed=76,
        )
        if c.site_id == "logits"
    ][0]
    logits_stayed = [
        c
        for c in reloaded.paired_summary(
            "pgd",
            "random",
            metric="linf",
            stratum="clean_correct_stayed_correct",
            stratum_condition="pgd",
        )
        if c.site_id == "logits"
    ][0]
    outcomes = reloaded.outcomes()

    print(f"Saved single-pair run JSON : {run_json_path}")
    print(f"Saved tidy measurements CSV: {csv_path}")
    print(f"Saved run manifest JSON    : {manifest_path}")
    print()
    print(
        f"Parity check ({args.dtype}): passed={report.passed} | "
        f"prediction_mismatches={report.prediction_mismatches} | "
        f"max_abs_diff={report.max_abs_diff:.3e} | max_rel_diff={report.max_rel_diff:.3e}"
    )
    print(f"Worst case: {report.worst_case}")
    print()
    print(table)
    print()
    print(
        f"Paired logit ℓ∞ difference (PGD − random): median={logits_all.diff_median:.3f} "
        f"[IQR {logits_all.diff_q25:.3f}, {logits_all.diff_q75:.3f}]"
        + (
            f", 95% paired bootstrap CI [{logits_all.diff_ci.low:.3f}, {logits_all.diff_ci.high:.3f}]"
            if logits_all.diff_ci is not None
            else ""
        )
    )
    pgd_out = outcomes["pgd"]
    rnd_out = outcomes["random"]
    print(
        f"Clean-correct samples: {pgd_out.n_clean_correct} / {pgd_out.n_pairs} | "
        f"PGD errors: {pgd_out.n_errors_among_clean_correct} | "
        f"Random errors: {rnd_out.n_errors_among_clean_correct} | "
        f"PGD stayed correct: {pgd_out.n_stayed_correct_among_clean_correct} "
        f"({logits_stayed.n_a_greater_b} / {logits_stayed.n_pairs} with larger PGD logit ℓ∞, "
        f"median paired diff {logits_stayed.diff_median:.3f})"
    )


if __name__ == "__main__":
    main()
