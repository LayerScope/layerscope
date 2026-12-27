"""Tests for Milestone 2: static vector figures, notebook reprs, and offline HTML reports."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
import torch
import torch.nn as nn

import layerscope as ls

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_svg(svg_text: str) -> ET.Element:
    assert svg_text.startswith("<svg ")
    assert svg_text.endswith("</svg>")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    return root


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Sequential(nn.Linear(6, 8), nn.ReLU())
        self.b = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x))


def _make_tiny_study(*, labeled: bool = True) -> ls.StudyResult:
    torch.manual_seed(99)
    model = _TinyNet().eval()
    clean = torch.randn(10, 6)
    pgd = clean + 0.6 * torch.randn_like(clean).sign()
    rnd = clean + 0.15 * torch.randn_like(clean).sign()
    with torch.no_grad():
        preds = model(clean).argmax(dim=1).tolist()
    labels = list(preds)
    labels[0] = (preds[0] + 1) % 3
    batch = ls.PairedBatch(
        sample_ids=list(range(10)),
        clean=clean,
        conditions={"pgd": pgd, "random": rnd},
        labels=labels if labeled else None,
        budgets={"pgd": 0.6, "random": 0.15},
    )
    return ls.evaluate(model, [batch], layers=["a", "b"], model_name="TinyNet")


def test_shared_charts_js_matches_dist_byte_for_byte():
    dist_js = (REPO_ROOT / "dist" / "charts.js").read_text(encoding="utf-8")
    pkg_js = ls.load_shared_charts_js()
    assert dist_js == pkg_js


@pytest.mark.parametrize("engine", ["js", "python"])
def test_all_figure_kinds_render_valid_svg_in_both_engines(engine: str, tmp_path: Path):
    study = _make_tiny_study(labeled=True)

    fig_lin = study.plot_layers(metric="linf", conditions=["pgd", "random"], scale="linear", engine=engine)
    assert fig_lin.engine == engine
    _parse_svg(fig_lin.to_svg())
    assert "pgd" in fig_lin.to_svg() and "random" in fig_lin.to_svg()
    assert "/10" in fig_lin.to_svg()

    fig_log = study.plot_layers(metric="l2", conditions=["pgd", "random"], scale="log", engine=engine)
    _parse_svg(fig_log.to_svg())
    assert "log₁₀" in fig_log.to_svg()

    fig_diff = study.plot_paired_diff(
        "pgd", "random", metric="linf", n_bootstrap=100, seed=7, engine=engine
    )
    _parse_svg(fig_diff.to_svg())
    assert "bootstrap CI" in fig_diff.to_svg()

    fig_out = study.plot_outcomes(engine=engine)
    _parse_svg(fig_out.to_svg())
    assert "Errors:" in fig_out.to_svg()
    assert "Flips:" in fig_out.to_svg()

    # Save SVG, HTML, and JSON spec
    svg_path = fig_lin.save(tmp_path / f"layers_{engine}.svg")
    html_path = fig_lin.save(tmp_path / f"layers_{engine}.html")
    spec_path = fig_lin.save(tmp_path / f"layers_{engine}.json")
    assert _parse_svg(svg_path.read_text(encoding="utf-8")) is not None
    assert "<!doctype html>" in html_path.read_text(encoding="utf-8").lower()
    assert json.loads(spec_path.read_text(encoding="utf-8"))["kind"] == "layers"


@pytest.mark.parametrize("engine", ["js", "python"])
def test_unlabeled_outcomes_and_zero_log_scale_graceful(engine: str):
    study = _make_tiny_study(labeled=False)
    fig_out = study.plot_outcomes(engine=engine)
    _parse_svg(fig_out.to_svg())
    assert "Unlabeled (flips only)" in fig_out.to_svg()
    assert "Errors:" not in fig_out.to_svg()

    # Zero distances on log scale should render a clean notice, not NaN or crash
    torch.manual_seed(7)
    model = _TinyNet().eval()
    x = torch.randn(3, 6)
    zero_study = ls.evaluate(
        model,
        [ls.PairedBatch([0, 1, 2], x, {"same": x.clone()})],
        layers=["a", "b"],
    )
    fig_zero_log = zero_study.plot_layers(metric="linf", scale="log", engine=engine)
    svg = fig_zero_log.to_svg()
    _parse_svg(svg)
    assert "Log scale requires positive values" in svg
    assert "NaN" not in svg


def test_single_pair_figure_from_comparison_run_and_saved_v1_json(tmp_path: Path):
    # From an existing precomputed website v1 example JSON (no model needed!)
    example_json = REPO_ROOT / "dist" / "examples" / "vit-china-pgd.json"
    fig_from_file = ls.plot_single_pair(example_json, metric="l2")
    svg = fig_from_file.to_svg()
    _parse_svg(svg)
    assert "ViT-B/16" in svg
    assert "heads.head / conv_proj" in svg

    # From a live ComparisonRun + notebook _repr_svg_
    torch.manual_seed(8)
    model = _TinyNet().eval()
    x = torch.randn(1, 6)
    run = ls.compare(model, x, x + 0.2, layers=["a", "b"], name="TinyNet", method="Shift")
    _parse_svg(run._repr_svg_())
    html_out = run.to_html(tmp_path / "single_pair.html", metric="linf")
    assert "TinyNet" in html_out.read_text(encoding="utf-8")


def test_notebook_reprs_and_offline_html_report_self_contained(tmp_path: Path):
    study = _make_tiny_study(labeled=True)
    fig = study.plot_layers(metric="linf", conditions=["pgd", "random"])

    # Jupyter notebook display hooks
    _parse_svg(fig._repr_svg_())
    study_html = study._repr_html_()
    assert "<svg " in study_html and "TinyNet" in study_html

    report = study.to_report(default_metric="linf", n_bootstrap=50, seed=42)
    nb_iframe = report._repr_html_()
    assert nb_iframe.startswith("<iframe ")
    assert "srcdoc=" in nb_iframe

    html_path = study.to_html(tmp_path / "report.html", default_metric="linf")
    html = html_path.read_text(encoding="utf-8")
    assert "<!doctype html>" in html.lower()
    assert "LayerScopeCharts" in html
    assert "TinyNet" in html
    # Zero external network dependencies (no http:// or https:// script/link/src tags)
    assert not re.search(r'<script[^>]+src=', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)

    # Also verify pure-Python fallback offline HTML embeds shared charts.js
    report_py = study.to_report(engine="python")
    assert "LayerScopeCharts" in report_py.to_html()


def test_reproduce_digits_figures_from_saved_csv_without_running_model(tmp_path: Path):
    # Step 1: produce saved measurements once
    study, report = ls.reproduce_digits_reference(
        dist_dir=REPO_ROOT / "dist",
        baseline_csv=REPO_ROOT / "layerscope_digits_baseline.csv",
        reference_inputs_path=tmp_path / "digits_ref.npz",
        batch_size=64,
    )
    assert report.passed
    csv_path, manifest_path = study.save(tmp_path / "saved_study")

    # Step 2: run the standalone CLI (python -m layerscope.figures) using ONLY the saved CSV + manifest
    out_dir = tmp_path / "reproduced_figs"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "layerscope.figures",
            "--csv",
            str(csv_path),
            "--manifest",
            str(manifest_path),
            "--out-dir",
            str(out_dir),
            "--metric",
            "linf",
            "--bootstrap",
            "100",
            "--seed",
            "76",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "study_report.html" in proc.stdout

    layers_svg = (out_dir / "layers_linf.svg").read_text(encoding="utf-8")
    diff_svg = (out_dir / "paired_diff_linf.svg").read_text(encoding="utf-8")
    outcomes_svg = (out_dir / "outcomes.svg").read_text(encoding="utf-8")
    report_html = (out_dir / "study_report.html").read_text(encoding="utf-8")

    _parse_svg(layers_svg)
    _parse_svg(diff_svg)
    _parse_svg(outcomes_svg)
    # Key reference statistics must appear directly from saved CSV
    assert "218/360" in layers_svg
    assert "360/360" in layers_svg
    assert "360/360" in diff_svg
    assert "238/354" in outcomes_svg
    assert "239/360" in outcomes_svg
    assert "clean_correct_stayed_correct" in report_html
    assert "Digits CNN" in report_html
