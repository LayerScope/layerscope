"""End-to-end numerical parity tests for the 360-image Digits CNN reference study."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import layerscope as ls
from test_compare_and_export import validate_with_site_importer

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_digits_cnn_float32_and_float64_parity_and_reference_table(tmp_path: Path):
    ref_npz = tmp_path / "digits_ref_inputs.npz"

    # 1. Float32 parity (rtol=1e-4, atol=1e-5) with variable final batch size (360 = 5*64 + 40)
    study_f32, report_f32 = ls.reproduce_digits_reference(
        dist_dir=REPO_ROOT / "dist",
        baseline_csv=REPO_ROOT / "layerscope_digits_baseline.csv",
        reference_inputs_path=ref_npz,
        batch_size=64,
        dtype=torch.float32,
        rtol=1e-4,
        atol=1e-5,
    )
    assert report_f32.n_pairs_checked == 720
    assert report_f32.n_metric_checks == 720 * 7 * 2
    assert report_f32.prediction_mismatches == 0
    assert report_f32.passed, f"Float32 parity failed: {report_f32}"

    # 2. Save CSV & manifest, then regenerate the reference table solely from saved measurements
    csv_path, manifest_path = study_f32.save(tmp_path)
    reloaded = ls.StudyResult.from_csv(csv_path, manifest_path=manifest_path)

    comparisons = reloaded.paired_summary("pgd", "random", metric="linf")
    by_site = {c.site_id: c for c in comparisons}

    expected_table = {
        "input": (0.125, 0.125, 0),
        "conv1": (0.544, 0.531, 218),
        "conv2": (0.930, 0.817, 287),
        "maxpool": (0.901, 0.730, 299),
        "conv3": (1.538, 1.114, 325),
        "dense": (3.729, 1.811, 359),
        "logits": (8.130, 3.058, 360),
    }
    for site_id, (exp_pgd, exp_rnd, exp_gt) in expected_table.items():
        c = by_site[site_id]
        assert c.n_pairs == 360
        assert round(c.median_a, 3) == exp_pgd
        assert round(c.median_b, 3) == exp_rnd
        assert c.n_a_greater_b == exp_gt

    # Median of 360 paired logit-distance differences
    assert round(by_site["logits"].diff_median, 3) == 5.081

    # Outcome separation: 354 clean-correct, 238 PGD errors, 3 random errors, 116 PGD stayed correct
    outcomes = reloaded.outcomes()
    assert outcomes["pgd"].n_pairs == 360
    assert outcomes["pgd"].n_clean_correct == 354
    assert outcomes["pgd"].n_errors_among_clean_correct == 238
    assert outcomes["pgd"].n_stayed_correct_among_clean_correct == 116
    assert outcomes["random"].n_clean_correct == 354
    assert outcomes["random"].n_errors_among_clean_correct == 3

    # Secondary stratified analysis: all 116 PGD stayed-correct cases still have larger logit linf than random
    stayed = reloaded.paired_summary(
        "pgd",
        "random",
        metric="linf",
        stratum="clean_correct_stayed_correct",
        stratum_condition="pgd",
    )
    stayed_logits = [c for c in stayed if c.site_id == "logits"][0]
    assert stayed_logits.n_pairs == 116
    assert stayed_logits.n_a_greater_b == 116

    # 3. Float64 algebraic parity (reusing saved fixed inputs without regenerating noise)
    _, report_f64 = ls.reproduce_digits_reference(
        dist_dir=REPO_ROOT / "dist",
        baseline_csv=REPO_ROOT / "layerscope_digits_baseline.csv",
        reference_inputs_path=ref_npz,
        batch_size=37,
        dtype=torch.float64,
        rtol=1e-12,
        atol=1e-12,
    )
    assert report_f64.prediction_mismatches == 0
    assert report_f64.passed, f"Float64 parity failed: {report_f64}"


def test_digits_single_pair_export_validates_in_site_importer(tmp_path: Path):
    model = ls.load_digits_model(REPO_ROOT / "dist" / "model.js", dtype=torch.float32)
    ref = ls.generate_digits_reference_inputs(REPO_ROOT / "dist", epsilon=0.125)
    assert int(ref.sample_ids[0]) == 203  # Sample #001 has dataset ID 203

    clean_0 = torch.from_numpy(ref.clean[0:1].reshape(1, 1, 8, 8)).float()
    pgd_0 = torch.from_numpy(ref.conditions["pgd"][0:1].reshape(1, 1, 8, 8)).float()

    run = ls.compare(
        model,
        clean_0,
        pgd_0,
        layers=ls.DIGITS_SITE_SPECS,
        name="Digits CNN (PyTorch)",
        method="PGD · 12 steps · ε = 0.125",
        classes=[str(i) for i in range(10)],
        thumbnails=True,
        maps=True,
        note="Sample #001 (dataset ID 203).",
    )
    assert run.predictions is not None
    assert run.predictions[0].label == "9"
    assert run.predictions[1].label == "5"
    assert run.ratio("l2").first_site == "conv1"
    assert run.ratio("l2").last_site == "logits"
    assert run.ratio("l2").value == pytest.approx(12.849921724952027 / 2.811276647148957, rel=1e-4)

    out_path = tmp_path / "digits_001.json"
    run.export_json(out_path)
    validated = validate_with_site_importer(out_path)
    assert validated["model"] == "Digits CNN (PyTorch)"
    assert validated["layer_names"] == ["conv1", "conv2", "maxpool", "conv3", "dense", "logits"]
    assert validated["has_predictions"] is True
    assert validated["has_thumbnails"] is True
