"""Tests for Milestone 5: exact cut conservation, dist/trace.js parity, DAGs, and unsupported-op reports."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import layerscope as ls

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_svg(svg_text: str) -> ET.Element:
    assert svg_text.startswith("<svg ") and svg_text.endswith("</svg>")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    return root


class ResidualCNN(nn.Module):
    """Residual skip-connection DAG with Conv2d, BatchNorm2d, ReLU, add, AvgPool2d, Linear."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, 4, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(4)
        self.relu2 = nn.ReLU()
        self.pool = nn.AvgPool2d(2)
        self.head = nn.Linear(4 * 4 * 4, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu1(self.bn1(self.stem(x)))
        out = self.relu2(self.bn2(self.conv2(h)) + h)
        return self.head(self.pool(out).flatten(1))


class MultiBranchConcatCNN(nn.Module):
    """Multi-branch DAG with torch.cat, GELU, SiLU, MaxPool2d(padding=1), AdaptiveAvgPool2d, scalar mul."""

    def __init__(self) -> None:
        super().__init__()
        self.b1_conv = nn.Conv2d(1, 3, 3, padding=1)
        self.b1_act = nn.GELU()
        self.b1_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.b2_conv = nn.Conv2d(1, 3, 3, padding=1)
        self.b2_act = nn.SiLU()
        self.b2_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.gap = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Linear(6 * 4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.b1_pool(self.b1_act(self.b1_conv(x)))
        p2 = self.b2_pool(self.b2_act(self.b2_conv(x))) * 0.5
        merged = torch.cat([p1, p2], dim=1)
        return self.head(self.gap(merged).flatten(1))


class TransformerNet(nn.Module):
    def __init__(self, *, norm_first: bool = False, activation: str = "relu") -> None:
        super().__init__()
        self.proj = nn.Linear(8, 12)
        self.ln = nn.LayerNorm(12)
        self.enc = nn.TransformerEncoderLayer(
            d_model=12,
            nhead=3,
            dim_feedforward=24,
            dropout=0.0,
            batch_first=True,
            norm_first=norm_first,
            activation=activation,
        )
        self.head = nn.Linear(12, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(self.ln(self.proj(x))).mean(dim=1))


class ExplicitMHANet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 12)
        self.mha = nn.MultiheadAttention(12, 3, dropout=0.0, batch_first=True)
        self.ln = nn.LayerNorm(12)
        self.head = nn.Linear(12, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        attn, _ = self.mha(h, h, h)
        return self.head(self.ln(h + attn).mean(dim=1))


class BilinearSoftmaxDivNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(6, 6)
        self.b = nn.Linear(6, 6)
        self.head = nn.Linear(6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.a(x)
        v = self.b(x)
        w = F.softmax(u @ v.transpose(-1, -2), dim=-1)
        gated = (w @ u) * v / (torch.sigmoid(u) + 1.5)
        return self.head(gated.mean(dim=1))


class CustomUnsupportedOp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class DynamicBranchNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(6, 6)
        self.b = nn.Linear(6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.mean() > 0:
            x = self.a(x)
        return self.b(x)


def test_digits_cnn_exact_parity_with_dist_trace_js_across_all_trace_cases():
    """Compare Python attribute_paths against dist/trace.js on all 6 cases from tests/trace.cjs."""
    cases = [
        (0, "pgd", 0.125),
        (2, "random", 0.15),
        (26, "fgsm", 0.3),
        (105, "pgd", 0.0),
        (41, "pgd", 0.015),
        (359, "pgd", 0.23),
    ]
    js_script = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const ctx = vm.createContext({{}});
for (const name of ['model', 'network', 'trace']) {{
  vm.runInContext(fs.readFileSync({json.dumps(str(REPO_ROOT / 'dist'))} + '/' + name + '.js', 'utf8'), ctx);
}}
const cases = {json.dumps(cases)};
vm.runInContext(`
const graph = TraceGraph.connect();
const out = [];
for (const [idx, kind, eps] of ${{JSON.stringify(cases)}}) {{
  const s = model.test[idx];
  const v = perturb(s, eps, kind);
  const a = forward(s.x), b = forward(v);
  graph.setPair(s.x, v, a, b);
  const targets = [];
  for (let k = 0; k < 10; k++) {{
    const {{ target, path }} = graph.trace(k);
    targets.push({{ k, delta: target.delta, bestTerm: target.bestTerm, pathLen: path.length }});
  }}
  out.push({{ idx, kind, eps, clean: Array.from(s.x), pert: Array.from(v), targets }});
}}
globalThis.__out = out;
`, ctx);
process.stdout.write(JSON.stringify(ctx.__out));
"""
    proc = subprocess.run(["node", "-e", js_script], capture_output=True, text=True, check=True)
    js_cases = json.loads(proc.stdout)

    model = ls.load_digits_model(REPO_ROOT / "dist" / "model.js", dtype=torch.float64)
    for case in js_cases:
        clean = torch.tensor(case["clean"], dtype=torch.float64).reshape(1, 1, 8, 8)
        pert = torch.tensor(case["pert"], dtype=torch.float64).reshape(1, 1, 8, 8)
        # Check multiple target logits per case (0, 5, 9) and all 10 on case 0
        check_ks = list(range(10)) if case["idx"] == 0 else [0, 5, 9]
        for k in check_ks:
            ref = case["targets"][k]
            res = ls.attribute_paths(model, clean, pert, target_class=k)
            assert res.all_cuts_conserved, f"Cut conservation failed on case {case['idx']} k={k}"
            assert res.max_cut_abs_error < 1e-11
            assert res.logit_delta == pytest.approx(ref["delta"], rel=1e-11, abs=1e-12)
            assert float(res.input_attribution.sum()) == pytest.approx(ref["delta"], rel=1e-11, abs=1e-12)
            assert res.strongest_path is not None
            assert res.strongest_path.contribution == pytest.approx(ref["bestTerm"], rel=1e-11, abs=1e-12)
            assert res.strongest_path.product_check_error < 1e-12
            if case["eps"] == 0.0:
                assert res.strongest_path.steps == []
            else:
                assert len(res.strongest_path.steps) > 0

    # Specifically verify the documented default PGD class-5 value (-0.003791 vs +8.1824)
    c0 = js_cases[0]
    res05 = ls.attribute_paths(
        model,
        torch.tensor(c0["clean"], dtype=torch.float64).reshape(1, 1, 8, 8),
        torch.tensor(c0["pert"], dtype=torch.float64).reshape(1, 1, 8, 8),
        target_class=5,
    )
    assert round(res05.logit_delta, 4) == 8.1824
    assert round(res05.strongest_path.contribution, 6) == -0.003791


def test_residual_skip_and_multibranch_concat_dags_conserve_at_every_complete_cut():
    torch.manual_seed(201)
    for net in (ResidualCNN().eval(), MultiBranchConcatCNN().eval()):
        # Give BatchNorm nontrivial running stats if present
        with torch.no_grad():
            for m in net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.running_mean.copy_(torch.randn_like(m.running_mean) * 0.3)
                    m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
                    m.weight.copy_(torch.randn_like(m.weight) * 0.5 + 1.0)
                    m.bias.copy_(torch.randn_like(m.bias) * 0.2)

        x = torch.rand(1, 1, 8, 8)
        x_pert = (x + 0.15 * torch.randn_like(x)).clamp(0, 1)
        res = ls.attribute_paths(net, x, x_pert, target_class=1)

        assert res.all_cuts_conserved
        assert res.max_cut_abs_error < 1e-12
        # Must include genuine multi-edge cuts across residual skip / parallel branches!
        multi_edge_cuts = [c for c in res.cut_checks if len(c.cut_edges) >= 2]
        assert len(multi_edge_cuts) >= 2
        for cut in res.cut_checks:
            assert cut.sum_contribution == pytest.approx(res.logit_delta, rel=1e-12, abs=1e-12)
        assert float(res.input_attribution.sum()) == pytest.approx(res.logit_delta, rel=1e-12, abs=1e-12)


def test_pool_shares_2d_exact_conservation_with_negatives_padding_and_ties():
    # Negative values + padding=1 + exact ties
    clean = torch.tensor([[[[-3.0, -3.0, -5.0], [-1.0, -2.0, -4.0], [-6.0, -2.0, -2.0]]]], dtype=torch.float64)
    pert = torch.tensor([[[[-2.0, -2.0, -1.0], [-4.0, -1.0, -2.0], [-1.0, -5.0, -2.0]]]], dtype=torch.float64)
    shares, out_shape, (kh, kw), (sh, sw), (ph, pw), (dh, dw) = ls.pool_shares_2d(
        clean, pert, kernel_size=3, stride=2, padding=1
    )
    # Every pooling window's shares sum to 1.0
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-14)
    # Exact max(b) - max(a) == sum_k share_k * (b_k - a_k)
    a_pad = F.pad(clean, (pw, pw, ph, ph), value=float("-inf"))
    b_pad = F.pad(pert, (pw, pw, ph, ph), value=float("-inf"))
    a_cols = F.unfold(a_pad, kernel_size=(kh, kw), dilation=(dh, dw), padding=0, stride=(sh, sw))[0].numpy()
    b_cols = F.unfold(b_pad, kernel_size=(kh, kw), dilation=(dh, dw), padding=0, stride=(sh, sw))[0].numpy()
    valid_cols = ~(np.isneginf(a_cols) & np.isneginf(b_cols))
    delta_cols = np.zeros_like(a_cols)
    delta_cols[valid_cols] = b_cols[valid_cols] - a_cols[valid_cols]
    reconstructed = (shares[0] * delta_cols).sum(axis=0)
    exact = (
        F.max_pool2d(pert, kernel_size=3, stride=2, padding=1)
        - F.max_pool2d(clean, kernel_size=3, stride=2, padding=1)
    ).reshape(-1).numpy()
    assert np.allclose(reconstructed, exact, atol=1e-14)


def test_transformer_mha_layernorm_softmax_matmul_mul_div_conserve_every_cut():
    torch.manual_seed(205)
    models_and_shapes = [
        (TransformerNet(norm_first=False, activation="relu").eval(), (1, 4, 8)),
        (TransformerNet(norm_first=True, activation="gelu").eval(), (1, 4, 8)),
        (ExplicitMHANet().eval(), (1, 4, 8)),
        (BilinearSoftmaxDivNet().eval(), (1, 3, 6)),
    ]
    for net, shape in models_and_shapes:
        x = torch.randn(*shape)
        xp = x + 0.15 * torch.randn_like(x)
        res = ls.attribute_paths(net, x, xp, target_class=1)
        assert res.all_cuts_conserved, f"Cut conservation failed for {type(net).__name__}: err={res.max_cut_abs_error}"
        assert res.max_cut_abs_error < 1e-11
        assert float(res.input_attribution.sum()) == pytest.approx(res.logit_delta, rel=1e-11, abs=1e-12)


def test_custom_unregistered_ops_and_dynamic_control_flow_raise_structured_reports():
    # 1. Unregistered custom function (torch.sin)
    custom = CustomUnsupportedOp().eval()
    rep_custom, _ = ls.check_attribution_support(custom)
    assert not rep_custom.supported
    assert any(o.op_kind == "sin" for o in rep_custom.unsupported_ops)
    x6 = torch.randn(1, 6)
    with pytest.raises(ls.UnsupportedOperationError) as exc_c:
        ls.attribute_paths(custom, x6, x6 + 0.1)
    assert any(o.op_kind == "sin" for o in exc_c.value.report.unsupported_ops)

    # 2. Dynamic data-dependent control flow (FX trace error reported cleanly)
    dyn_model = DynamicBranchNet().eval()
    rep_dyn, _ = ls.check_attribution_support(dyn_model)
    assert not rep_dyn.supported
    assert rep_dyn.trace_error is not None
    with pytest.raises(ls.UnsupportedOperationError) as exc_dyn:
        ls.attribute_paths(dyn_model, x6, x6 + 0.1)
    assert exc_dyn.value.report.trace_error is not None


@pytest.mark.parametrize("engine", ["js", "python"])
def test_attribution_export_json_and_cut_conservation_svg(engine: str, tmp_path: Path):
    torch.manual_seed(202)
    net = ResidualCNN().eval()
    x = torch.rand(1, 1, 8, 8)
    res = ls.attribute_paths(net, x, (x + 0.1).clamp(0, 1), target_class=0, model_name="ResidualCNN")

    json_path = res.export_json(tmp_path / "attr.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["all_cuts_conserved"] is True
    assert len(data["cut_checks"]) == len(res.cut_checks)

    fig = res.plot_cuts(engine=engine)
    assert fig.engine == engine
    _parse_svg(fig.to_svg())
    assert "ResidualCNN" in fig.to_svg()


def test_inplace_relu_and_iadd_residual_exact_conservation():
    """Verify torchvision-style inplace ReLU and += residual additions preserve exact cut conservation."""
    torch.manual_seed(11)

    class InplaceResBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 6, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(6)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(6, 6, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(6)
            self.skip = nn.Conv2d(3, 6, 1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(6, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = self.skip(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out += identity
            out = self.relu(out)
            return self.fc(torch.flatten(self.pool(out), 1))

    net = InplaceResBlock().eval()
    x = torch.randn(1, 3, 8, 8)
    xp = x + 0.15 * torch.randn_like(x)
    res = ls.attribute_paths(net, x, xp, target_class=2, compute_strongest_path=False)
    assert res.all_cuts_conserved
    assert res.max_cut_abs_error < 1e-12


def test_cls_token_expand_and_slice_exact_conservation():
    """Verify ViT-style class_token.expand, shape assertions, and CLS slicing preserve cut conservation."""
    torch.manual_seed(13)

    class MiniViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Conv2d(3, 8, kernel_size=4, stride=4)
            self.cls = nn.Parameter(torch.randn(1, 1, 8))
            self.enc = nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, activation="gelu", batch_first=True
            )
            self.ln = nn.LayerNorm(8)
            self.head = nn.Linear(8, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n, _c, h, w = x.shape
            torch._assert(h == 8, "height mismatch")
            torch._assert(w == 8, "width mismatch")
            tokens = self.proj(x).reshape(n, 8, -1).permute(0, 2, 1)
            cls_tok = self.cls.expand(n, -1, -1)
            seq = torch.cat([cls_tok, tokens], dim=1)
            seq = self.ln(self.enc(seq))
            return self.head(seq[:, 0])

    net = MiniViT().eval()
    x = torch.randn(1, 3, 8, 8)
    xp = x + 0.15 * torch.randn_like(x)
    res = ls.attribute_paths(net, x, xp, target_class=1, compute_strongest_path=False)
    assert res.all_cuts_conserved
    assert res.max_cut_abs_error < 1e-10


def test_inplace_conv_bn_relu_matches_out_of_place_and_preserves_caller():
    """Verify inplace Conv-BN-ReLU matches out-of-place control identically and leaves caller untouched."""
    import copy

    torch.manual_seed(17)
    net = nn.Sequential(
        nn.Conv2d(3, 6, 3, padding=1),
        nn.BatchNorm2d(6),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(6, 4),
    ).eval()
    ctrl = copy.deepcopy(net)
    ctrl[2].inplace = False

    x = torch.randn(1, 3, 8, 8)
    xp = x + 0.2 * torch.randn_like(x)
    x_orig = x.clone()
    xp_orig = xp.clone()

    res = ls.attribute_paths(net, x, xp, compute_strongest_path=False)
    res_ctrl = ls.attribute_paths(ctrl, x, xp, compute_strongest_path=False)

    # Caller model flags, state, dtype, and inputs must remain untouched
    assert net[2].inplace is True
    assert not net.training
    assert next(net.parameters()).dtype == torch.float32
    assert torch.equal(x, x_orig) and torch.equal(xp, xp_orig)

    # Must match out-of-place control identically
    assert res.all_cuts_conserved and res.max_cut_abs_error < 1e-13
    assert res.target_class == res_ctrl.target_class
    assert abs(res.clean_logit - res_ctrl.clean_logit) < 1e-14
    assert abs(res.perturbed_logit - res_ctrl.perturbed_logit) < 1e-14
    assert abs(res.logit_delta) > 1e-4
    np.testing.assert_allclose(res.input_attribution, res_ctrl.input_attribution, rtol=1e-12, atol=1e-13)
    assert res.edge_contributions.keys() == res_ctrl.edge_contributions.keys()
    for edge, val in res.edge_contributions.items():
        assert abs(val - res_ctrl.edge_contributions[edge]) < 1e-13


def test_aliased_inplace_mutations_are_rejected():
    """Aliased in-place ReLU, F.relu(inplace=True), add_, and aliased += must all be rejected cleanly."""
    class AliasedInplaceReLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            out = self.relu(h)  # mutates h in-place
            return self.fc2(out + h)  # reads h AFTER mutation

    class AliasedFunctionalInplaceReLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.fc2 = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            out = torch.nn.functional.relu(h, inplace=True)
            return self.fc2(out + h)

    class InplaceAddMethod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.fc2 = nn.Linear(4, 4)
            self.head = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            y = self.fc2(x)
            h.add_(y)
            return self.head(h)

    class AliasedInplacePlusEquals(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 4)
            self.fc2 = nn.Linear(4, 4)
            self.head = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            y = self.fc2(x)
            out = h
            out += y  # torch.fx traces += as operator.add, diverging from eager when h is aliased!
            return self.head(out + h)

    torch.manual_seed(31)
    x = torch.randn(1, 4)
    xp = x + 0.1 * torch.randn_like(x)

    # Statically rejected during check_attribution_support
    for cls in (AliasedInplaceReLU, AliasedFunctionalInplaceReLU, InplaceAddMethod):
        m = cls().eval()
        rep, _ = ls.check_attribution_support(m)
        assert not rep.supported
        with pytest.raises(ls.UnsupportedOperationError):
            ls.attribute_paths(m, x, xp, compute_strongest_path=False)
        if hasattr(m, "relu"):
            assert m.relu.inplace is True

    # Aliased += is caught by forward-equivalence guard against eager execution
    m_pe = AliasedInplacePlusEquals().eval()
    with pytest.raises(ls.UnsupportedOperationError, match="diverged from unmodified eager forward"):
        ls.attribute_paths(m_pe, x, xp, compute_strongest_path=False)


def test_tensor_comparisons_and_floordiv_are_rejected_while_shape_checks_pass():
    """eq/floordiv/_assert on changing tensor values must be rejected; static shape checks pass."""
    class TensorEqNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mask = (x == 0).to(x.dtype)
            return self.fc(x + mask)

    class TensorFloorDivNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x // 2)

    for cls in (TensorEqNet, TensorFloorDivNet):
        m = cls().eval()
        rep, _ = ls.check_attribution_support(m)
        assert not rep.supported
        assert any("rather than static shape metadata" in op.reason for op in rep.unsupported_ops)


def test_changing_tensor_expand_exact_broadcast_adjoint():
    """Verify Tensor.expand on a changing tensor sums adjoints back over broadcast dims exactly."""
    torch.manual_seed(23)

    class ExpandChangingNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 5)
            self.proj = nn.Linear(5, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x).unsqueeze(1).expand(-1, 3, -1)  # broadcast dim 1 from 1 -> 3
            return self.proj(h).mean(dim=1)

    net = ExpandChangingNet().eval()
    x = torch.randn(1, 4)
    xp = x + 0.25 * torch.randn_like(x)
    # Note: unsqueeze isn't needed if we use reshape(1, 1, 5)
    class ExpandReshapeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 5)
            self.w = nn.Parameter(torch.randn(1, 3, 5))
            self.proj = nn.Linear(5, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x).reshape(1, 1, 5).expand(1, 3, 5)
            return self.proj((h * self.w).sum(dim=1))

    net = ExpandReshapeNet().eval()
    res = ls.attribute_paths(net, x, xp, compute_strongest_path=False)
    assert res.all_cuts_conserved
    assert abs(res.logit_delta) > 1e-4
    assert res.max_cut_abs_error < 1e-13


def test_stock_torchvision_resnet18_and_vit_b_16_conservation():
    """Verify stock eval-mode torchvision ResNet-18 and ViT-B/16 pass conservation with untouched caller."""
    tv_models = pytest.importorskip("torchvision.models")
    import copy

    torch.manual_seed(76)
    x = torch.rand(1, 3, 224, 224)
    xp = (x + (4.0 / 255.0) * torch.randn_like(x).sign()).clamp(0.0, 1.0)

    # Stock ResNet-18 with default inplace=True ReLUs
    rn = tv_models.resnet18(weights=None).eval()
    rn_ctrl = copy.deepcopy(rn)
    for m in rn_ctrl.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False
    flags_before = [m.inplace for m in rn.modules() if isinstance(m, nn.ReLU)]
    assert all(flags_before)

    res_rn = ls.attribute_paths(rn, x, xp, compute_strongest_path=False)
    res_rn_ctrl = ls.attribute_paths(rn_ctrl, x, xp, compute_strongest_path=False)
    assert [m.inplace for m in rn.modules() if isinstance(m, nn.ReLU)] == flags_before
    assert res_rn.all_cuts_conserved
    assert abs(res_rn.logit_delta) > 1e-5
    assert res_rn.max_cut_abs_error < 1e-13
    assert abs(res_rn.clean_logit - res_rn_ctrl.clean_logit) < 1e-14
    assert abs(res_rn.perturbed_logit - res_rn_ctrl.perturbed_logit) < 1e-14
    np.testing.assert_allclose(res_rn.input_attribution, res_rn_ctrl.input_attribution, rtol=1e-11, atol=1e-13)

    # Stock ViT-B/16 with non-zero classifier head
    vit = tv_models.vit_b_16(weights=None).eval()
    torch.nn.init.normal_(vit.heads.head.weight, std=0.02)
    res_vit = ls.attribute_paths(vit, x, xp, compute_strongest_path=False)
    assert res_vit.all_cuts_conserved
    assert abs(res_vit.logit_delta) > 1e-5
    assert res_vit.max_cut_abs_error < 1e-12
    assert res_vit.uses_numerical_integration is True
    assert res_vit.quadrature_mode == "adaptive"
    assert res_vit.quadrature_points_used == 16
    assert len(res_vit.quadrature_history) == 1


def test_adaptive_vs_fixed_gauss_legendre_quadrature_escalation():
    """Verify adaptive quadrature escalates 16 -> 32 -> 64 when 16 fails, while fixed stays fixed."""
    torch.manual_seed(41)

    class SteepSoftmaxNet(nn.Module):
        """High-curvature softmax + LayerNorm model where low-order quadrature fails strict 1e-9 tol."""

        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8)
            self.ln = nn.LayerNorm(8)
            self.head = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x) * 14.0
            p = torch.softmax(h, dim=-1)
            return self.head(self.ln(p * 10.0))

    net = SteepSoftmaxNet().eval()
    x = torch.randn(1, 8)
    xp = x + 1.8 * torch.randn_like(x)

    # Fixed 16 fails strict 1e-9 conservation on this high-curvature pair
    fixed16 = ls.attribute_paths(net, x, xp, quadrature_points=16, compute_strongest_path=False)
    assert fixed16.uses_numerical_integration is True
    assert fixed16.quadrature_mode == "fixed"
    assert fixed16.quadrature_points_used == 16
    assert len(fixed16.quadrature_history) == 1
    assert not fixed16.all_cuts_conserved

    # Adaptive (default 16 -> 32 -> 64) automatically escalates and converges without modifying residuals
    adapt = ls.attribute_paths(net, x, xp, compute_strongest_path=False)
    assert adapt.uses_numerical_integration is True
    assert adapt.quadrature_mode == "adaptive"
    assert len(adapt.quadrature_history) >= 2
    assert adapt.quadrature_history[0].n_points == 16
    assert not adapt.quadrature_history[0].all_cuts_conserved
    assert adapt.quadrature_points_used in (32, 64)
    assert adapt.all_cuts_conserved
    assert adapt.max_cut_abs_error <= adapt.atol + adapt.rtol * abs(adapt.logit_delta)
    assert adapt.max_cut_rel_error == max(c.rel_error for c in adapt.cut_checks)
    d = adapt.to_dict()
    assert d["quadrature_mode"] == "adaptive"
    assert d["quadrature_points_used"] == adapt.quadrature_points_used
    assert len(d["quadrature_history"]) == len(adapt.quadrature_history)

    # Purely exact model must report exact mode with zero quadrature retries
    exact_net = nn.Sequential(nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 4)).eval()
    res_ex = ls.attribute_paths(exact_net, x, xp, compute_strongest_path=False)
    assert res_ex.uses_numerical_integration is False
    assert res_ex.quadrature_mode == "exact"
    assert res_ex.quadrature_points_used is None
    assert res_ex.quadrature_history == []
    assert res_ex.all_cuts_conserved
