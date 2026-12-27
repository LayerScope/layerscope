"""Tests for Milestone 6: pip packaging, CLI entry point, wheel build, and website Docs route."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None

import setuptools.build_meta as build_meta

import layerscope as ls

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_metadata_and_license_present():
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        meta = tomllib.loads(raw)
        proj = meta["project"]
        assert proj["name"] == "layerscope"
        assert proj["version"] == ls.__version__
        assert proj["license"] == "MIT"
        assert proj["scripts"]["layerscope"] == "layerscope.cli:main"
    else:
        assert 'name = "layerscope"' in raw
        assert f'version = "{ls.__version__}"' in raw
        assert 'license = "MIT"' in raw
        assert 'layerscope = "layerscope.cli:main"' in raw
    assert importlib.metadata.version("layerscope") == ls.__version__
    assert (REPO_ROOT / "LICENSE").is_file()


def test_wheel_build_contains_package_assets_and_cli_entry_point(tmp_path: Path):
    out_dir = tmp_path / "wheel_out"
    out_dir.mkdir()
    whl_name = build_meta.build_wheel(str(out_dir))
    whl_path = out_dir / whl_name
    assert whl_path.is_file()

    with zipfile.ZipFile(whl_path) as zf:
        names = set(zf.namelist())
    assert "layerscope/__init__.py" in names
    assert "layerscope/cli.py" in names
    assert "layerscope/attribution.py" in names
    assert "layerscope/neurons.py" in names
    assert "layerscope/_assets/charts.js" in names
    assert any(n.endswith("/entry_points.txt") for n in names)
    assert any(n.endswith("/LICENSE") for n in names)

    # Clean up setuptools scratch directories without deleting build/candidate-wheels/
    build_dir = REPO_ROOT / "build"
    if build_dir.exists():
        for child in list(build_dir.iterdir()):
            if child.name == "lib" or child.name.startswith("bdist."):
                shutil.rmtree(child)
        if not any(build_dir.iterdir()):
            build_dir.rmdir()


def test_layerscope_cli_commands_end_to_end(tmp_path: Path):
    cli_bin = Path(sys.executable).parent / "layerscope"
    cmd_base = [str(cli_bin)] if cli_bin.exists() else [sys.executable, "-m", "layerscope.cli"]

    v = subprocess.run(cmd_base + ["--version"], capture_output=True, text=True, check=True)
    assert ls.__version__ in v.stdout

    info = subprocess.run(cmd_base + ["info"], capture_output=True, text=True, check=True)
    assert "layerscope" in info.stdout and "Conv2d" in info.stdout

    # plot-run on bundled v1 example JSON
    run_svg = tmp_path / "vit.svg"
    subprocess.run(
        cmd_base
        + [
            "plot-run",
            str(REPO_ROOT / "dist" / "examples" / "vit-china-pgd.json"),
            "--out",
            str(run_svg),
            "--metric",
            "l2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert run_svg.read_text(encoding="utf-8").startswith("<svg ")

    # summary + figures from a tiny saved CSV
    import torch, torch.nn as nn

    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 3)).eval()
    x = torch.randn(4, 4)
    st = ls.evaluate(
        net,
        [ls.PairedBatch([0, 1, 2, 3], x, {"pgd": x + 0.3, "random": x + 0.05}, labels=[0, 1, 2, 0])],
        layers=["0", "2"],
    )
    csv_p, man_p = st.save(tmp_path / "st")

    summ = subprocess.run(
        cmd_base + ["summary", "--csv", str(csv_p), "--a", "pgd", "--b", "random", "--metric", "linf"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "| Site |" in summ.stdout and "pgd:" in summ.stdout

    figs_dir = tmp_path / "figs"
    subprocess.run(
        cmd_base
        + ["figures", "--csv", str(csv_p), "--manifest", str(man_p), "--out-dir", str(figs_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (figs_dir / "layers_linf.svg").is_file()
    assert (figs_dir / "paired_diff_linf.svg").is_file()
    assert (figs_dir / "outcomes.svg").is_file()
    assert (figs_dir / "study_report.html").is_file()


def test_docs_route_and_backwards_compatible_guide_alias():
    dist = REPO_ROOT / "dist"
    docs_html = (dist / "docs" / "index.html").read_text(encoding="utf-8")
    guide_html = (dist / "guide" / "index.html").read_text(encoding="utf-8")

    assert "<title>LayerScope · Docs</title>" in docs_html
    assert "<title>LayerScope · Docs</title>" in guide_html
    assert 'href="/docs/" id="guideBtn" data-route>Docs</a>' in docs_html
    for token in (
        "pip install layerscope",
        "ls.compare(",
        "ls.evaluate(",
        "ls.evaluate_neurons(",
        "ls.attribute_paths(",
        "MultiheadAttention",
        "LayerNorm",
        "layerscope figures",
    ):
        assert token in docs_html
    assert "Reported unsupported" not in docs_html
