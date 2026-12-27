"""Tests for compare(), export_pair(), hooks, inspection, and v1 website importer compatibility."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest
import torch
import torch.nn as nn

import layerscope as ls

REPO_ROOT = Path(__file__).resolve().parent.parent


def validate_with_site_importer(json_path: Path) -> dict:
    """Run the actual ``dist/records.js`` ``validate()`` function under Node.js."""
    records_js = REPO_ROOT / "dist" / "records.js"
    script = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const ctx = vm.createContext({{ console }});
const src = fs.readFileSync({json.dumps(str(records_js))}, 'utf8');
vm.runInContext(src, ctx);
const raw = JSON.parse(fs.readFileSync({json.dumps(str(json_path))}, 'utf8'));
const parsed = ctx.validate(raw);
process.stdout.write(JSON.stringify({{
  model: parsed.model,
  method: parsed.method,
  n_layers: parsed.layers.length,
  layer_names: parsed.layers.map(l => l.name),
  has_predictions: parsed.predictions !== null,
  has_thumbnails: parsed.thumbnails !== null,
}}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"dist/records.js validate() rejected {json_path}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return json.loads(proc.stdout)


def _assert_no_hooks(model: nn.Module) -> None:
    for name, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0, f"Dangling forward hook left on {name!r}"


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.ReLU())
        self.mid = nn.Sequential(nn.Conv2d(6, 8, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Linear(8 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.mid(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


class TinyTransformer(nn.Module):
    """Transformer-style model with patch embedding, custom tuple/dict outputs, and classifier head."""

    def __init__(self, d_model: int = 16, nhead: int = 4, num_classes: int = 4) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, d_model, kernel_size=4, stride=4)
        self.block1 = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=32, dropout=0.0, batch_first=True
        )
        self.block2 = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=32, dropout=0.0, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # [B, 3, 16, 16] -> [B, 16, 4, 4] -> [B, 16, d_model]
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        tokens = self.block1(tokens)
        tokens = self.block2(tokens)
        pooled = self.norm(tokens.mean(dim=1))
        logits = self.head(pooled)
        return {"logits": logits, "pooled": pooled}


class RepeatedBlockModel(nn.Module):
    """Reuses the same module three times in one forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(8, 8)
        self.shared = nn.Sequential(nn.Linear(8, 8), nn.ReLU())
        self.head = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.shared(h)
        h = self.shared(h)
        h = self.shared(h)
        return self.head(h)


class BranchingCallModel(nn.Module):
    """Conditionally invokes a module a different number of times based on input mean."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(6, 6)
        self.extra = nn.Linear(6, 6)
        self.head = nn.Linear(6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        if float(x.mean()) > 0.0:
            h = self.extra(h)
            h = self.extra(h)
        else:
            h = self.extra(h)
        return self.head(h)


class FailingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.a(x)
        if float(x.sum()) < 0:
            raise RuntimeError("boom inside forward")
        return self.b(h)


def test_package_not_shadowed_by_dist_script():
    pkg_path = Path(ls.__file__).resolve()
    dist_script = (REPO_ROOT / "dist" / "layerscope.py").resolve()
    assert dist_script.is_file()
    assert hasattr(ls, "__path__"), "layerscope should import as a package, not a single-file script"
    assert pkg_path.name == "__init__.py"
    assert pkg_path != dist_script
    for attr in ("compare", "evaluate", "evaluate_neurons", "attribute_paths", "export_pair"):
        assert hasattr(ls, attr), f"Expected public API symbol {attr!r} on layerscope package"


def test_identical_inputs_zero_distances_and_undefined_ratio(tmp_path: Path):
    torch.manual_seed(0)
    model = SmallCNN().eval()
    x = torch.rand(1, 3, 16, 16)

    run = ls.compare(
        model,
        x,
        x.clone(),
        layers=["stem", "mid", "pool", "head"],
        name="SmallCNN",
        method="Identical",
        thumbnails=True,
        maps=True,
    )
    assert run.input_l2 == 0.0
    assert run.input_linf == 0.0
    assert run.input_rms == 0.0
    for layer in run.layers:
        assert layer.l2 == 0.0
        assert layer.linf == 0.0
        assert layer.rms == 0.0

    for metric in ("l2", "linf", "rms"):
        ratio = run.ratio(metric)
        assert ratio.first_site == "stem"
        assert ratio.last_site == "head"
        assert ratio.value is None

    out = tmp_path / "identical.json"
    run.export_json(out)
    validated = validate_with_site_importer(out)
    assert validated["n_layers"] == 4
    assert validated["has_thumbnails"] is True
    assert validated["has_predictions"] is True
    _assert_no_hooks(model)


def test_repeated_modules_capture_invocation_order_and_import(tmp_path: Path):
    torch.manual_seed(1)
    model = RepeatedBlockModel().eval()
    clean = torch.randn(1, 8)
    pert = clean + 0.25 * torch.randn(1, 8)

    run = ls.compare(
        model,
        clean,
        pert,
        layers=["stem", "shared", "head"],
        name="RepeatedBlock",
        method="Gaussian",
    )
    assert [s.site_id for s in run.layers] == ["stem", "shared", "shared #2", "shared #3", "head"]
    assert [s.invocation_index for s in run.layers] == [1, 1, 2, 3, 1]
    assert [s.execution_order for s in run.layers] == [1, 2, 3, 4, 5]
    assert [s.module_path for s in run.layers] == ["stem", "shared", "shared", "shared", "head"]

    out = tmp_path / "repeated.json"
    run.export_json(out)
    validated = validate_with_site_importer(out)
    assert validated["layer_names"] == ["stem", "shared", "shared #2", "shared #3", "head"]
    _assert_no_hooks(model)


def test_mismatched_call_sequences_raise_and_clean_hooks():
    torch.manual_seed(2)
    model = BranchingCallModel().eval()
    clean = torch.full((1, 6), -1.0)
    pert = torch.full((1, 6), 1.0)

    with pytest.raises(ValueError, match="Module calls differ between passes"):
        ls.compare(model, clean, pert, layers=["stem", "extra", "head"])
    _assert_no_hooks(model)


def test_hook_cleanup_on_forward_and_preprocess_and_selector_errors():
    torch.manual_seed(3)
    model = FailingModel().eval()
    clean = torch.ones(1, 4)
    bad = -torch.ones(1, 4)

    with pytest.raises(RuntimeError, match="boom inside forward"):
        ls.compare(model, clean, bad, layers=["a", "b"])
    _assert_no_hooks(model)

    def bad_preprocess(_x: torch.Tensor) -> torch.Tensor:
        raise ValueError("bad preprocess")

    with pytest.raises(ValueError, match="bad preprocess"):
        ls.compare(model, clean, clean, layers=["a", "b"], preprocess=bad_preprocess)
    _assert_no_hooks(model)

    def bad_selector(_out):
        raise ValueError("bad selector")

    with pytest.raises(ValueError, match="bad selector"):
        ls.compare(
            model,
            clean,
            clean,
            layers=[ls.SiteSpec("a", output_selector=bad_selector), "b"],
        )
    _assert_no_hooks(model)

    with pytest.raises(RuntimeError, match="boom inside forward"):
        ls.inspect_layers(model, bad)
    _assert_no_hooks(model)


def test_transformer_model_with_custom_dict_output_and_site_import(tmp_path: Path):
    torch.manual_seed(4)
    model = TinyTransformer().eval()
    clean = torch.rand(1, 3, 16, 16)
    pert = (clean + 0.1 * torch.randn_like(clean).sign()).clamp(0, 1)
    normalize = lambda x: (x - 0.5) / 0.25

    run = ls.compare(
        model,
        clean,
        pert,
        layers=[
            "patch",
            ls.SiteSpec("block1", alias="Block 1"),
            ls.SiteSpec("block2", alias="Block 2"),
            "norm",
            "head",
        ],
        preprocess=normalize,
        logits_selector=lambda out: out["logits"],
        name="TinyViT",
        method="Random sign · ε = 0.1",
        classes=["cat", "dog", "bird", "fish"],
        thumbnails=True,
        maps=True,
    )
    assert run.input_space == "pixel"
    assert run.predictions is not None
    assert run.predictions[0].label in {"cat", "dog", "bird", "fish"}
    assert run.ratio("l2").first_site == "patch"
    assert run.ratio("l2").last_site == "head"
    assert run.ratio("l2").value is not None and run.ratio("l2").value > 0

    out = tmp_path / "transformer.json"
    run.export_json(out)
    validated = validate_with_site_importer(out)
    assert validated["layer_names"] == ["patch", "Block 1", "Block 2", "norm", "head"]
    assert validated["has_predictions"] is True
    assert validated["has_thumbnails"] is True
    _assert_no_hooks(model)


def test_export_pair_matches_standalone_dist_script(tmp_path: Path):
    torch.manual_seed(5)
    model = SmallCNN().eval()
    clean = torch.rand(1, 3, 16, 16)
    pert = (clean + 0.08 * torch.randn_like(clean)).clamp(0, 1)
    layers = ["stem", "mid", "pool", "head"]

    pkg_out = tmp_path / "pkg_run.json"
    pkg_dict = ls.export_pair(
        model,
        clean,
        pert,
        layers,
        out=pkg_out,
        name="SmallCNN",
        method="Random",
        thumbnails=True,
        maps=True,
        note="Parity check with standalone script.",
    )

    # Load dist/layerscope.py standalone without polluting sys.modules or dist/__pycache__
    import sys

    prev_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(
            "dist_layerscope_standalone", REPO_ROOT / "dist" / "layerscope.py"
        )
        assert spec is not None and spec.loader is not None
        standalone = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(standalone)
    finally:
        sys.dont_write_bytecode = prev_bytecode

    script_out = tmp_path / "script_run.json"
    script_dict = standalone.export_pair(
        model,
        clean,
        pert,
        layers,
        out=script_out,
        name="SmallCNN",
        method="Random",
        thumbnails=True,
        maps=True,
        note="Parity check with standalone script.",
    )

    for key in ("version", "model", "method", "note", "thumbnails", "layers"):
        assert pkg_dict[key] == script_dict[key]
    assert len(pkg_dict["predictions"]) == len(script_dict["predictions"]) == 2
    for p_pkg, p_scr in zip(pkg_dict["predictions"], script_dict["predictions"]):
        assert p_pkg["label"] == p_scr["label"]
        assert p_pkg["score"] == pytest.approx(p_scr["score"], abs=1e-6)
    validate_with_site_importer(pkg_out)
    validate_with_site_importer(script_out)


def test_inspect_layers_and_eval_mode_enforcement():
    model = SmallCNN()
    model.train()
    x = torch.rand(1, 3, 16, 16)

    with pytest.raises(ValueError, match="model.eval"):
        ls.compare(model, x, x, layers=["stem", "head"])
    with pytest.raises(ValueError, match="model.eval"):
        ls.inspect_layers(model, x)

    model.eval()
    infos = ls.inspect_layers(model, x)
    by_name = {i.module_path: i for i in infos}
    assert by_name["stem"].output_shape == (6, 16, 16)
    assert by_name["head"].output_shape == (5,)
    assert by_name["head"].invocations == 1
    assert "stem" in ls.list_layers(model)
    assert "head" in ls.list_layers(model, leaf_only=True)
    _assert_no_hooks(model)
