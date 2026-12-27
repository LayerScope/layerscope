"""Tests for Milestone 4: unit/channel rankings, ReLU switch rates, spatial maps, and concentration curves."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import torch.nn as nn

import layerscope as ls

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_svg(svg_text: str) -> ET.Element:
    assert svg_text.startswith("<svg ") and svg_text.endswith("</svg>")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    return root


class _SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 6, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.fc = nn.Linear(6 * 4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


class _TinyTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(6, 12)
        self.block = nn.TransformerEncoderLayer(
            d_model=12, nhead=3, dim_feedforward=24, dropout=0.0, batch_first=True
        )
        self.head = nn.Linear(12, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block(self.proj(x))
        return self.head(h.mean(dim=1))


def test_concentration_exact_uniform_spike_and_zero():
    # Uniform: 20 equal units -> Gini = 0, N_eff = 20, k80 = 16, top1 = 0.05
    u = ls.compute_concentration(np.ones(20, dtype=np.float64))
    assert not u.is_zero
    assert u.n_units == 20
    assert u.gini == pytest.approx(0.0, abs=1e-12)
    assert u.effective_units == pytest.approx(20.0, rel=1e-12)
    assert u.effective_fraction == pytest.approx(1.0, rel=1e-12)
    assert u.k50 == 10
    assert u.k80 == 16
    assert u.top1_share == pytest.approx(0.05, rel=1e-12)
    assert u.curve_x[0] == 0.0 and u.curve_x[-1] == 1.0
    assert u.curve_y[0] == 0.0 and u.curve_y[-1] == 1.0

    # Single-unit dominance: 1 nonzero out of 20 -> top1 = 1.0, k50=k80=k90=1, N_eff = 1, Gini = 19/20
    spike = np.zeros(20, dtype=np.float64)
    spike[7] = 9.5
    s = ls.compute_concentration(spike)
    assert not s.is_zero
    assert s.top1_share == pytest.approx(1.0, rel=1e-12)
    assert s.k50 == 1 and s.k80 == 1 and s.k90 == 1 and s.k95 == 1
    assert s.effective_units == pytest.approx(1.0, rel=1e-12)
    assert s.gini == pytest.approx(19.0 / 20.0, rel=1e-12)

    # Zero energy -> no NaN, cleanly marked is_zero=True
    z = ls.compute_concentration(np.zeros(10, dtype=np.float64))
    assert z.is_zero
    assert z.k80 is None and z.gini is None and z.effective_units is None


def test_switch_rates_exact_identities():
    clean = np.array([0.0, 1.5, 2.0, 0.0], dtype=np.float64)
    pert = np.array([0.8, 0.0, 3.0, 0.0], dtype=np.float64)
    sw = ls.compute_switch_rates(clean, pert)
    assert sw.is_nonnegative is True
    assert sw.turned_on_rate == pytest.approx(0.25)
    assert sw.turned_off_rate == pytest.approx(0.25)
    assert sw.stayed_on_rate == pytest.approx(0.25)
    assert sw.stayed_off_rate == pytest.approx(0.25)
    assert sw.switch_rate == pytest.approx(0.50)
    assert sw.active_clean_rate == pytest.approx(0.50)
    assert (
        sw.turned_on_rate + sw.turned_off_rate + sw.stayed_on_rate + sw.stayed_off_rate
        == pytest.approx(1.0)
    )


def test_evaluate_neurons_cnn_batch_invariance_rankings_and_spatial_maps(tmp_path: Path):
    torch.manual_seed(101)
    model = _SmallCNN().eval()
    n = 11
    clean = torch.rand(n, 1, 8, 8)
    cond_a = (clean + 0.3 * torch.randn_like(clean).sign()).clamp(0, 1)
    cond_b = (clean + 0.08 * torch.randn_like(clean).sign()).clamp(0, 1)

    def _batches(bs: int):
        return [
            ls.PairedBatch(
                sample_ids=list(range(i, min(n, i + bs))),
                clean=clean[i : i + bs],
                conditions={"attack": cond_a[i : i + bs], "random": cond_b[i : i + bs]},
            )
            for i in range(0, n, bs)
        ]

    res1 = ls.evaluate_neurons(model, _batches(1), layers=["relu1", "relu2", "fc"], top_k=6)
    res5 = ls.evaluate_neurons(model, _batches(5), layers=["relu1", "relu2", "fc"], top_k=6)

    # Batch-size invariance
    s1 = res1.site_summary("attack", "relu2")
    s5 = res5.site_summary("attack", "relu2")
    assert s1.unit_concentration.gini == pytest.approx(s5.unit_concentration.gini, rel=1e-5, abs=1e-6)
    assert s1.switch_rates.switch_rate == pytest.approx(s5.switch_rates.switch_rate, rel=1e-12)
    assert s1.switch_rates.is_nonnegative is True
    assert s1.spatial_map is not None
    assert s1.spatial_map.height == 8 and s1.spatial_map.width == 8
    assert np.allclose(s1.spatial_map.l2_map, s5.spatial_map.l2_map, rtol=1e-5, atol=1e-6)

    # Channel energy shares must sum to 1.0 across all 6 channels of relu2
    assert len(s1.top_channels) == 6
    assert sum(c.energy_share for c in s1.top_channels) == pytest.approx(1.0, rel=1e-12)
    assert sum(c.l1_share for c in s1.top_channels) == pytest.approx(1.0, rel=1e-12)

    # Save CSV + summary JSON cleanly
    csv_path, json_path = res5.save(tmp_path)
    assert csv_path.is_file() and json_path.is_file()
    summary_payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "attack|relu2" in summary_payload["summaries"]

    # Hook cleanup verified
    for _, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0


def test_analyze_neurons_transformer_2d_feature_slices():
    torch.manual_seed(102)
    model = _TinyTransformer().eval()
    clean = torch.randn(4, 5, 6)
    pert = clean + 0.25 * torch.randn_like(clean)

    res = ls.analyze_neurons(model, clean, {"shift": pert}, layers=["proj", "block", "head"], top_k=12)
    blk = res.site_summary("shift", "block")
    assert blk.shape == (5, 12)
    assert blk.spatial_map is None  # 2D token×dim has feature slices, not 2D spatial CHW grid
    assert blk.channel_concentration is not None
    assert len(blk.top_channels) == 12
    assert sum(c.energy_share for c in blk.top_channels) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("engine", ["js", "python"])
def test_neuron_figures_render_valid_svg_in_both_engines(engine: str):
    torch.manual_seed(103)
    model = _SmallCNN().eval()
    clean = torch.rand(5, 1, 8, 8)
    res = ls.analyze_neurons(
        model,
        clean,
        {
            "pgd": (clean + 0.25 * torch.randn_like(clean).sign()).clamp(0, 1),
            "random": (clean + 0.08 * torch.randn_like(clean).sign()).clamp(0, 1),
        },
        layers=["relu1", "relu2", "fc"],
        model_name="SmallCNN",
    )

    f_conc = res.plot_concentration("relu2", conditions=["pgd", "random"], engine=engine)
    assert f_conc.engine == engine
    _parse_svg(f_conc.to_svg())
    assert "k80=" in f_conc.to_svg()

    f_ch = res.plot_concentration("relu2", conditions=["pgd", "random"], level="channel", engine=engine)
    _parse_svg(f_ch.to_svg())

    f_rank = res.plot_channel_ranking("relu2", condition="pgd", top_k=6, engine=engine)
    _parse_svg(f_rank.to_svg())
    assert "Channel" in f_rank.to_svg()

    f_rank_1d = res.plot_channel_ranking("fc", condition="pgd", top_k=4, engine=engine)
    _parse_svg(f_rank_1d.to_svg())
    assert "Unit" in f_rank_1d.to_svg()

    f_sw = res.plot_switch_rates(conditions=["pgd", "random"], nonnegative_only=True, engine=engine)
    _parse_svg(f_sw.to_svg())
    assert "relu1" in f_sw.to_svg()

    f_sp = res.plot_spatial_map("relu2", conditions=["pgd", "random"], map_kind="l2", engine=engine)
    _parse_svg(f_sp.to_svg())
    assert "8×8" in f_sp.to_svg()


def test_js_neuron_analysis_engine_matches_python_on_digits_sample():
    # Verify dist/neuron_analysis.js computes identical k80, N_eff, Gini, and switch rates to Python
    model = ls.load_digits_model(REPO_ROOT / "dist" / "model.js", dtype=torch.float64)
    ref = ls.generate_digits_reference_inputs(REPO_ROOT / "dist", epsilon=0.125)
    clean_0 = torch.from_numpy(ref.clean[0:1].reshape(1, 1, 8, 8)).double()
    pgd_0 = torch.from_numpy(ref.conditions["pgd"][0:1].reshape(1, 1, 8, 8)).double()

    py_res = ls.analyze_neurons(
        model, clean_0, {"pgd": pgd_0}, layers=ls.DIGITS_SITE_SPECS, model_name="Digits CNN"
    )
    py_dense = py_res.site_summary("pgd", "dense")

    js_script = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const ctx = vm.createContext({{}});
vm.runInContext(fs.readFileSync({json.dumps(str(REPO_ROOT / 'dist' / 'model.js'))}, 'utf8'), ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(REPO_ROOT / 'dist' / 'network.js'))}, 'utf8'), ctx);
const {{ engine }} = require({json.dumps(str(REPO_ROOT / 'dist' / 'neuron_analysis.js'))});
vm.runInContext(`
const s = model.test[0];
const a = forward(s.x);
const b = forward(perturb(s, 0.125, 'pgd'));
globalThis.__denseA = Array.from(a.acts[4]);
globalThis.__denseB = Array.from(b.acts[4]);
`, ctx);
const out = engine.analyzeLayerActivations(ctx.__denseA, ctx.__denseB, 4);
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(["node", "-e", js_script], capture_output=True, text=True, check=True)
    js_dense = json.loads(proc.stdout)

    assert js_dense["unitConcentration"]["k80"] == py_dense.unit_concentration.k80
    assert js_dense["unitConcentration"]["effective_units"] == pytest.approx(
        py_dense.unit_concentration.effective_units, rel=1e-12
    )
    assert js_dense["unitConcentration"]["gini"] == pytest.approx(
        py_dense.unit_concentration.gini, rel=1e-12
    )
    assert js_dense["switchRates"]["switch_rate"] == pytest.approx(
        py_dense.switch_rates.switch_rate, rel=1e-12
    )
    assert js_dense["switchRates"]["turned_on_rate"] == pytest.approx(
        py_dense.switch_rates.turned_on_rate, rel=1e-12
    )
    assert js_dense["switchRates"]["turned_off_rate"] == pytest.approx(
        py_dense.switch_rates.turned_off_rate, rel=1e-12
    )
