"""Tests for Milestone 3: versioned study export, Compare page importer, and static routes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess

import pytest
import torch
import torch.nn as nn

import layerscope as ls

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_compare_engine_node(js_body: str, payload: str) -> dict:
    compare_js = REPO_ROOT / "dist" / "compare.js"
    script = (
        f"const fs = require('node:fs');"
        f"const {{ engine }} = require({json.dumps(str(compare_js))});"
        f"const input = fs.readFileSync(0, 'utf8');"
        f"{js_body}"
    )
    proc = subprocess.run(
        ["node", "-e", script],
        input=payload,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node CompareEngine failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return json.loads(proc.stdout)


class _SmallModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Sequential(nn.Linear(6, 8), nn.ReLU())
        self.b = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x))


def test_node_compare_study_suite_passes():
    proc = subprocess.run(
        ["node", str(REPO_ROOT / "tests" / "compare_study.cjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"compare_study.cjs failed:\n{proc.stdout}\n{proc.stderr}"


def test_study_json_and_csv_import_parity_in_compare_engine(tmp_path: Path):
    torch.manual_seed(77)
    model = _SmallModel().eval()
    clean = torch.randn(8, 6)
    ids = [10 + i for i in range(8)]
    labels = [i % 3 for i in range(8)]

    # Two replicates per condition to verify replicate aggregation in both JSON & CSV browser importers
    batches = []
    for rep in (0, 1):
        pgd = clean + (0.4 + 0.05 * rep) * torch.randn_like(clean).sign()
        rnd = clean + (0.1 + 0.02 * rep) * torch.randn_like(clean).sign()
        batches.append(
            ls.PairedBatch(
                sample_ids=ids,
                clean=clean,
                conditions={"pgd": pgd, "random": rnd},
                labels=labels,
                replicate=rep,
                budgets={"pgd": 0.4, "random": 0.1},
            )
        )

    study = ls.evaluate(model, batches, layers=["a", "b"], model_name="SmallModel")
    json_path = tmp_path / "study.json"
    csv_path = tmp_path / "measurements.csv"
    study.export_study_json(json_path)
    study.to_csv(csv_path)

    # Validate study JSON through dist/compare.js
    js_from_json = _run_compare_engine_node(
        """
        const st = engine.validateStudy(JSON.parse(input));
        const stats = engine.computeCohortStats(st, st.samples, {metric: 'linf', condA: 'pgd', condB: 'random'});
        process.stdout.write(JSON.stringify({n: st.samples.length, paired: stats.paired}));
        """,
        json_path.read_text(encoding="utf-8"),
    )
    # Parse tidy CSV through dist/compare.js
    js_from_csv = _run_compare_engine_node(
        """
        const st = engine.parseStudyCsv(input, 'measurements.csv');
        const stats = engine.computeCohortStats(st, st.samples, {metric: 'linf', condA: 'pgd', condB: 'random'});
        process.stdout.write(JSON.stringify({n: st.samples.length, paired: stats.paired}));
        """,
        csv_path.read_text(encoding="utf-8"),
    )

    py_paired = study.paired_summary("pgd", "random", metric="linf")
    assert js_from_json["n"] == js_from_csv["n"] == 8
    for py_row, j_row, c_row in zip(py_paired, js_from_json["paired"], js_from_csv["paired"]):
        assert py_row.site_id == j_row["site_id"] == c_row["site_id"]
        assert j_row["median_a"] == pytest.approx(py_row.median_a, rel=1e-12, abs=1e-12)
        assert c_row["median_a"] == pytest.approx(py_row.median_a, rel=1e-12, abs=1e-12)
        assert j_row["diff_median"] == pytest.approx(py_row.diff_median, rel=1e-12, abs=1e-12)
        assert c_row["diff_median"] == pytest.approx(py_row.diff_median, rel=1e-12, abs=1e-12)
        assert j_row["n_a_greater_b"] == c_row["n_a_greater_b"] == py_row.n_a_greater_b


def test_bundled_digits_study_matches_baseline_csv_exactly():
    bundle = json.loads((REPO_ROOT / "dist" / "examples" / "digits-study.json").read_text(encoding="utf-8"))
    by_id = {int(s["id"]): s for s in bundle["samples"]}
    site_ids = [s["site_id"] for s in bundle["sites"]]
    assert site_ids == ["input", "conv1", "conv2", "maxpool", "conv3", "dense", "logits"]

    with (REPO_ROOT / "layerscope_digits_baseline.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 720
    for ref in rows:
        sid = int(ref["sample_id"])
        cond = ref["condition"]
        sample = by_id[sid]
        assert sample["truth"] == int(ref["truth"])
        assert sample["clean_prediction"] == int(ref["clean_prediction"])
        entry = sample["conditions"][cond]
        assert entry["prediction"] == int(ref["prediction"])
        for si, site in enumerate(site_ids):
            assert entry["l2"][si] == pytest.approx(float(ref[f"{site}_l2"]), rel=1e-12, abs=1e-12)
            assert entry["linf"][si] == pytest.approx(float(ref[f"{site}_linf"]), rel=1e-12, abs=1e-12)


def test_all_website_routes_and_compare_entry_point_exist():
    dist = REPO_ROOT / "dist"
    expected_routes = [
        "neurons",
        "trace",
        "compare",
        "guide",
        "method",
        "samples",
        "import",
        "export",
        "focus",
        "examples",
        "run",
    ]
    assert (dist / "index.html").is_file()
    for route in expected_routes:
        html_path = dist / route / "index.html"
        assert html_path.is_file(), f"Missing static route entry point: {html_path}"
        content = html_path.read_text(encoding="utf-8")
        assert "/charts.js" in content
        assert "/compare.js" in content
        assert 'id="comparePage"' in content
    assert "LayerScope · Study comparison" in (dist / "compare" / "index.html").read_text(encoding="utf-8")
