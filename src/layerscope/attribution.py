"""Milestone 5: Conservation-checked path attribution over supported PyTorch FX graphs.

Implements linearized-difference flow attribution generalizing ``dist/trace.js``
from sequential CNNs to directed acyclic graphs (including residual skip
connections, concatenations, and Transformer blocks) built from explicitly
tested operations.

Key guarantees:
  1. Explicit support registry: every FX node is validated against supported ops
     and aliasing/shape-metadata rules; unsupported ops or dynamic data-dependent
     control flow produce a structured ``GraphSupportReport`` and raise
     ``UnsupportedOperationError`` instead of silently approximating.
  2. Numerically verified cut conservation: distinguishes algebraically exact
     rules (affine/linear, pooling, secant activations, MaxPool2d segment shares,
     bilinear midpoint) from Gauss-Legendre straight-line path integration
     (default 16 points) for smooth coupled operators (LayerNorm, softmax,
     MultiheadAttention, division), and checks ``abs_error <= atol + rtol*|Δz_k|``
     at every prefix cut of the traced topological order.
  3. Strongest scalar path search: computes the exact highest-|contribution| scalar
     path matching ``dist/trace.js`` (including exact linear-segment MaxPool2d
     winner shares and ReLU secant slopes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import operator
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .hooks import ensure_eval_mode


# ---------------------------------------------------------------------------
# Explicit supported-operation registry & reporting structures
# ---------------------------------------------------------------------------

SUPPORTED_MODULE_TYPES: tuple[type[nn.Module], ...] = (
    nn.Linear,
    nn.Conv2d,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.LayerNorm,
    nn.MultiheadAttention,
    nn.TransformerEncoderLayer,
    nn.TransformerEncoder,
    nn.ReLU,
    nn.LeakyReLU,
    nn.GELU,
    nn.SiLU,
    nn.Sigmoid,
    nn.Tanh,
    nn.ELU,
    nn.Identity,
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.MaxPool2d,
    nn.AvgPool2d,
    nn.AdaptiveAvgPool2d,
    nn.Flatten,
)

PATH_INTEGRAL_MODULES: tuple[type[nn.Module], ...] = (
    nn.LayerNorm,
    nn.MultiheadAttention,
    nn.TransformerEncoderLayer,
    nn.TransformerEncoder,
)

SUPPORTED_FUNCTIONS: dict[Any, str] = {
    operator.add: "add",
    operator.iadd: "add",
    torch.add: "add",
    operator.sub: "sub",
    operator.isub: "sub",
    torch.sub: "sub",
    operator.mul: "mul",
    operator.imul: "mul",
    torch.mul: "mul",
    operator.truediv: "div",
    torch.div: "div",
    operator.neg: "neg",
    torch.neg: "neg",
    operator.matmul: "matmul",
    torch.matmul: "matmul",
    torch.bmm: "bmm",
    F.softmax: "softmax",
    torch.softmax: "softmax",
    F.scaled_dot_product_attention: "sdpa",
    F.layer_norm: "layer_norm",
    F.relu: "relu",
    torch.relu: "relu",
    F.leaky_relu: "leaky_relu",
    F.gelu: "gelu",
    F.silu: "silu",
    torch.sigmoid: "sigmoid",
    F.sigmoid: "sigmoid",
    torch.tanh: "tanh",
    F.elu: "elu",
    F.linear: "linear",
    F.conv2d: "conv2d",
    F.max_pool2d: "max_pool2d",
    F.avg_pool2d: "avg_pool2d",
    F.adaptive_avg_pool2d: "adaptive_avg_pool2d",
    torch.flatten: "flatten",
    torch.reshape: "reshape",
    torch.cat: "cat",
    torch.mean: "mean",
    torch.sum: "sum",
}

SUPPORTED_METHODS: set[str] = {
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "matmul",
    "bmm",
    "softmax",
    "relu",
    "sigmoid",
    "tanh",
    "flatten",
    "reshape",
    "view",
    "permute",
    "transpose",
    "contiguous",
    "expand",
    "mean",
    "sum",
}

METADATA_METHODS: set[str] = {"size", "dim", "numel"}
METADATA_FUNCTIONS: set[Any] = {getattr, operator.getitem, len, int}
SHAPE_CHECK_FUNCTIONS: set[Any] = {
    torch._assert,
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.floordiv,
}
INPLACE_FUNCTIONS: set[Any] = {operator.iadd, operator.isub, operator.imul}
VIEW_METHODS: set[str] = {"view", "reshape", "permute", "transpose", "expand", "contiguous", "flatten"}
VIEW_FUNCTIONS: set[Any] = {torch.reshape, torch.flatten, operator.getitem}
INPLACE_ACTIVATION_FUNCTIONS: set[Any] = {F.relu, torch.relu, F.leaky_relu, F.silu, F.elu}


class _LayerScopeTracer(fx.Tracer):
    """FX tracer that keeps composite attention/norm layers as leaf modules for clean DAG cuts."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if isinstance(m, PATH_INTEGRAL_MODULES):
            return True
        return super().is_leaf_module(m, module_qualified_name)


@dataclass(frozen=True)
class GraphOpInfo:
    """One FX graph node inspected during support validation."""

    node_name: str
    fx_op: str
    op_kind: str
    supported: bool
    reason: str = ""


@dataclass(frozen=True)
class GraphSupportReport:
    """Structured compatibility report for a model's FX computation graph."""

    model_name: str
    supported: bool
    ops: list[GraphOpInfo]
    unsupported_ops: list[GraphOpInfo]
    trace_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "supported": self.supported,
            "trace_error": self.trace_error,
            "n_ops": len(self.ops),
            "n_unsupported": len(self.unsupported_ops),
            "ops": [
                {
                    "node_name": o.node_name,
                    "fx_op": o.fx_op,
                    "op_kind": o.op_kind,
                    "supported": o.supported,
                    "reason": o.reason,
                }
                for o in self.ops
            ],
            "unsupported_ops": [
                {
                    "node_name": o.node_name,
                    "fx_op": o.fx_op,
                    "op_kind": o.op_kind,
                    "reason": o.reason,
                }
                for o in self.unsupported_ops
            ],
        }


class UnsupportedOperationError(ValueError):
    """Raised when a model contains operations without tested exact attribution rules."""

    def __init__(self, report: GraphSupportReport) -> None:
        self.report = report
        if report.trace_error:
            msg = (
                f"Cannot trace {report.model_name!r} with torch.fx for exact path attribution: "
                f"{report.trace_error}"
            )
        else:
            details = "; ".join(
                f"{o.node_name} ({o.op_kind}: {o.reason})" for o in report.unsupported_ops
            )
            msg = f"Model {report.model_name!r} contains unsupported graph operation(s): {details}"
        super().__init__(msg)


@dataclass(frozen=True)
class CutConservationCheck:
    """Conservation check across one complete s-t graph cut in topological order."""

    cut_index: int
    prefix_last_node: str
    cut_edges: list[tuple[str, str]]
    sum_contribution: float
    logit_delta: float
    abs_error: float
    rel_error: float
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cut_index": self.cut_index,
            "prefix_last_node": self.prefix_last_node,
            "cut_edges": [[u, v] for u, v in self.cut_edges],
            "sum_contribution": self.sum_contribution,
            "logit_delta": self.logit_delta,
            "abs_error": self.abs_error,
            "rel_error": self.rel_error,
            "conserved": self.conserved,
        }


@dataclass(frozen=True)
class PathStep:
    """One scalar unit along the strongest contributing path."""

    node_name: str
    flat_index: int
    coords: tuple[int, ...]
    clean_value: float
    perturbed_value: float
    delta: float
    coef_from_prev: float | None
    cumulative_term: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_name": self.node_name,
            "flat_index": self.flat_index,
            "coords": list(self.coords),
            "clean_value": self.clean_value,
            "perturbed_value": self.perturbed_value,
            "delta": self.delta,
            "coef_from_prev": self.coef_from_prev,
            "cumulative_term": self.cumulative_term,
        }


@dataclass(frozen=True)
class StrongestPath:
    """Single scalar path from one input element to target logit with max |contribution|."""

    target_class: int
    contribution: float
    steps: list[PathStep]
    product_check_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_class": self.target_class,
            "contribution": self.contribution,
            "product_check_error": self.product_check_error,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class QuadratureAttempt:
    """Record of one Gauss-Legendre resolution attempted during path attribution."""

    n_points: int
    max_cut_abs_error: float
    max_cut_rel_error: float
    tolerance: float
    all_cuts_conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_points": self.n_points,
            "max_cut_abs_error": self.max_cut_abs_error,
            "max_cut_rel_error": self.max_cut_rel_error,
            "tolerance": self.tolerance,
            "all_cuts_conserved": self.all_cuts_conserved,
        }


@dataclass
class PathAttributionResult:
    """Conservation-checked path attribution result for one paired input."""

    model_name: str
    target_class: int
    target_label: str
    clean_logit: float
    perturbed_logit: float
    logit_delta: float
    all_cuts_conserved: bool
    max_cut_abs_error: float
    cut_checks: list[CutConservationCheck]
    edge_contributions: dict[tuple[str, str], float]
    node_attributions: dict[str, np.ndarray]
    input_attribution: np.ndarray
    strongest_path: StrongestPath | None
    support_report: GraphSupportReport
    rtol: float
    atol: float
    strongest_path_skipped_reason: str | None = None
    max_cut_rel_error: float = 0.0
    uses_numerical_integration: bool = False
    quadrature_mode: str = "exact"
    quadrature_points_used: int | None = None
    quadrature_history: list[QuadratureAttempt] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.1",
            "model_name": self.model_name,
            "target_class": self.target_class,
            "target_label": self.target_label,
            "clean_logit": self.clean_logit,
            "perturbed_logit": self.perturbed_logit,
            "logit_delta": self.logit_delta,
            "all_cuts_conserved": self.all_cuts_conserved,
            "max_cut_abs_error": self.max_cut_abs_error,
            "max_cut_rel_error": self.max_cut_rel_error,
            "rtol": self.rtol,
            "atol": self.atol,
            "uses_numerical_integration": self.uses_numerical_integration,
            "quadrature_mode": self.quadrature_mode,
            "quadrature_points_used": self.quadrature_points_used,
            "quadrature_history": [a.to_dict() for a in self.quadrature_history],
            "cut_checks": [c.to_dict() for c in self.cut_checks],
            "edge_contributions": [
                {"from": u, "to": v, "contribution": val}
                for (u, v), val in self.edge_contributions.items()
            ],
            "strongest_path": self.strongest_path.to_dict() if self.strongest_path else None,
            "strongest_path_skipped_reason": self.strongest_path_skipped_reason,
            "support_report": self.support_report.to_dict(),
        }

    def export_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return out

    def plot_cuts(
        self,
        *,
        title: str | None = None,
        width: int = 860,
        height: int = 390,
        engine: str = "auto",
    ):
        """Plot signed edge contribution sums across every complete s-t graph cut."""
        from .figures import plot_cut_conservation

        return plot_cut_conservation(self, title=title, width=width, height=height, engine=engine)


# ---------------------------------------------------------------------------
# Graph tracing and explicit support inspection
# ---------------------------------------------------------------------------

def _collect_all_fx_node_args(node: fx.Node) -> list[fx.Node]:
    found: list[fx.Node] = []

    def _visit(x: Any) -> None:
        if isinstance(x, fx.Node):
            found.append(x)
        elif isinstance(x, (tuple, list)):
            for item in x:
                _visit(item)
        elif isinstance(x, dict):
            for item in x.values():
                _visit(item)

    _visit(node.args)
    _visit(node.kwargs)
    return found


def _is_view_op(node: fx.Node) -> bool:
    if node.op == "call_method" and str(node.target) in VIEW_METHODS:
        return True
    if node.op == "call_function" and node.target in VIEW_FUNCTIONS:
        return True
    return False


def _find_aliased_later_users(
    mutated: fx.Node,
    mutation_node: fx.Node,
    order: dict[str, int],
) -> list[str]:
    """Return names of downstream nodes that read ``mutated`` (or a view ancestor) after ``mutation_node``."""
    mut_pos = order[mutation_node.name]
    later: list[str] = []
    seen_targets: set[str] = set()
    cur: fx.Node | None = mutated
    while cur is not None and cur.name not in seen_targets:
        seen_targets.add(cur.name)
        for user in cur.users:
            if user is not mutation_node and order[user.name] > mut_pos:
                later.append(user.name)
        if _is_view_op(cur) and cur.args and isinstance(cur.args[0], fx.Node):
            cur = cur.args[0]
        else:
            cur = None
    return sorted(set(later))


def _has_functional_inplace(node: fx.Node) -> bool:
    if node.target not in INPLACE_ACTIVATION_FUNCTIONS:
        return False
    if node.kwargs.get("inplace", False) is True:
        return True
    if node.target is F.relu and len(node.args) >= 2 and node.args[1] is True:
        return True
    if node.target in (F.leaky_relu, F.elu) and len(node.args) >= 3 and node.args[2] is True:
        return True
    if node.target is F.silu and len(node.args) >= 2 and node.args[1] is True:
        return True
    return False


def _classify_node(
    node: fx.Node,
    modules: dict[str, nn.Module],
    shape_meta_nodes: set[str],
    order: dict[str, int],
) -> GraphOpInfo:
    if node.op in ("placeholder", "output", "get_attr"):
        return GraphOpInfo(node.name, node.op, node.op, True)

    if node.op == "call_module":
        mod = modules[str(node.target)]
        mod_type = type(mod).__name__
        if isinstance(mod, SUPPORTED_MODULE_TYPES):
            if isinstance(mod, nn.MaxPool2d) and mod.return_indices:
                return GraphOpInfo(
                    node.name, node.op, mod_type, False, "MaxPool2d(return_indices=True) is unsupported."
                )
            if getattr(mod, "inplace", False) is True and node.args and isinstance(node.args[0], fx.Node):
                later = _find_aliased_later_users(node.args[0], node, order)
                if later:
                    return GraphOpInfo(
                        node.name,
                        node.op,
                        mod_type,
                        False,
                        f"Aliased in-place mutation on {node.args[0].name!r} (still read later by {later}) "
                        "cannot be safely converted to out-of-place without altering model semantics.",
                    )
            return GraphOpInfo(node.name, node.op, mod_type, True)
        return GraphOpInfo(
            node.name,
            node.op,
            mod_type,
            False,
            f"No conservation rule registered for module {mod_type}.",
        )

    if node.op == "call_function":
        fn = node.target
        fn_name = getattr(fn, "__name__", str(fn))
        if fn in SHAPE_CHECK_FUNCTIONS:
            arg_nodes = _collect_all_fx_node_args(node)
            non_meta = [a.name for a in arg_nodes if a.name not in shape_meta_nodes]
            if non_meta:
                return GraphOpInfo(
                    node.name,
                    node.op,
                    fn_name,
                    False,
                    f"Function {fn_name} operates on tensor value(s) {non_meta} rather than static shape metadata.",
                )
            shape_meta_nodes.add(node.name)
            return GraphOpInfo(node.name, node.op, fn_name, True)
        if fn in METADATA_FUNCTIONS:
            if fn in (len, int):
                shape_meta_nodes.add(node.name)
            elif fn is getattr and len(node.args) >= 2 and node.args[1] in ("shape", "ndim", "dtype", "device"):
                shape_meta_nodes.add(node.name)
            elif fn is operator.getitem and node.args and isinstance(node.args[0], fx.Node):
                if node.args[0].name in shape_meta_nodes:
                    shape_meta_nodes.add(node.name)
            return GraphOpInfo(node.name, node.op, fn_name, True)
        if fn in SUPPORTED_FUNCTIONS:
            kind = SUPPORTED_FUNCTIONS[fn]
            if (fn in INPLACE_FUNCTIONS or _has_functional_inplace(node)) and node.args and isinstance(
                node.args[0], fx.Node
            ):
                later = _find_aliased_later_users(node.args[0], node, order)
                if later:
                    return GraphOpInfo(
                        node.name,
                        node.op,
                        fn_name,
                        False,
                        f"Aliased in-place mutation on {node.args[0].name!r} (still read later by {later}) "
                        "cannot be safely converted to out-of-place without altering model semantics.",
                    )
            return GraphOpInfo(node.name, node.op, kind, True)
        return GraphOpInfo(
            node.name,
            node.op,
            fn_name,
            False,
            f"No conservation rule registered for function {fn_name}.",
        )

    if node.op == "call_method":
        meth = str(node.target)
        if meth in METADATA_METHODS:
            shape_meta_nodes.add(node.name)
            return GraphOpInfo(node.name, node.op, meth, True)
        if meth in SUPPORTED_METHODS:
            return GraphOpInfo(node.name, node.op, meth, True)
        return GraphOpInfo(
            node.name,
            node.op,
            meth,
            False,
            f"No conservation rule registered for Tensor.{meth}.",
        )

    return GraphOpInfo(node.name, node.op, str(node.target), False, f"Unsupported FX op {node.op!r}.")


def check_attribution_support(
    model: nn.Module,
    *,
    model_name: str | None = None,
) -> tuple[GraphSupportReport, fx.GraphModule | None]:
    """Symbolically trace ``model`` and inspect every operation against the supported-op registry."""
    name = model_name or type(model).__name__
    try:
        tracer = _LayerScopeTracer()
        graph = tracer.trace(model)
        gm = fx.GraphModule(model, graph)
    except Exception as exc:
        report = GraphSupportReport(
            model_name=name,
            supported=False,
            ops=[],
            unsupported_ops=[],
            trace_error=f"{type(exc).__name__}: {exc}",
        )
        return report, None

    modules = dict(gm.named_modules())
    order = {node.name: idx for idx, node in enumerate(gm.graph.nodes)}
    shape_meta_nodes: set[str] = set()
    ops = [_classify_node(node, modules, shape_meta_nodes, order) for node in gm.graph.nodes]
    unsupported = [o for o in ops if not o.supported]
    report = GraphSupportReport(
        model_name=name,
        supported=(len(unsupported) == 0),
        ops=ops,
        unsupported_ops=unsupported,
        trace_error=None,
    )
    return report, gm


# ---------------------------------------------------------------------------
# Exact linearized-difference helpers (float64)
# ---------------------------------------------------------------------------

def _pair_tuple(v: int | tuple[int, int]) -> tuple[int, int]:
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


def pool_shares_2d(
    clean_4d: torch.Tensor,
    pert_4d: torch.Tensor,
    *,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute exact linear-segment winner shares for MaxPool2d matching ``dist/trace.js::poolShares``.

    For every output position ``(c, oh, ow)`` and window candidate ``k in 0..kh*kw-1``,
    returns the exact fraction of ``t in [0, 1]`` where ``(1-t)*a_k + t*b_k`` achieves
    the window maximum, splitting ties equally. Guarantees:
        ``sum_k share[k] == 1`` and ``sum_k share[k] * (b_k - a_k) == max(b) - max(a)``.
    """
    kh, kw = _pair_tuple(kernel_size)
    sh, sw = _pair_tuple(stride if stride is not None else kernel_size)
    ph, pw = _pair_tuple(padding)
    dh, dw = _pair_tuple(dilation)

    b, c, h, w = clean_4d.shape
    assert b == 1, "Path attribution operates on batch size 1."
    a_pad = F.pad(clean_4d, (pw, pw, ph, ph), value=float("-inf"))
    b_pad = F.pad(pert_4d, (pw, pw, ph, ph), value=float("-inf"))

    # F.unfold -> [1, C*K, L] -> reshape [C, K, L]
    k_size = kh * kw
    a_cols = F.unfold(a_pad, kernel_size=(kh, kw), dilation=(dh, dw), padding=0, stride=(sh, sw))
    b_cols = F.unfold(b_pad, kernel_size=(kh, kw), dilation=(dh, dw), padding=0, stride=(sh, sw))
    n_pos = int(a_cols.shape[-1])
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    assert oh * ow == n_pos

    a_np = a_cols.reshape(c, k_size, n_pos).numpy()
    b_np = b_cols.reshape(c, k_size, n_pos).numpy()

    # Vectorized exact interval intersection across all C * n_pos windows simultaneously!
    # Flatten windows to M = C * n_pos -> shape [M, K]
    m_total = c * n_pos
    x = a_np.transpose(0, 2, 1).reshape(m_total, k_size)
    y = b_np.transpose(0, 2, 1).reshape(m_total, k_size)
    valid = ~(np.isneginf(x) & np.isneginf(y))

    shares = np.zeros((m_total, k_size), dtype=np.float64)
    for i in range(k_size):
        xi = x[:, i]
        yi = y[:, i]
        vi = valid[:, i]
        lo = np.zeros(m_total, dtype=np.float64)
        hi = np.ones(m_total, dtype=np.float64)
        ties = np.ones(m_total, dtype=np.float64)
        alive = vi.copy()

        for j in range(k_size):
            if j == i:
                continue
            vj = valid[:, j]
            active = alive & vj
            if not np.any(active):
                continue
            start = np.zeros(m_total, dtype=np.float64)
            end = np.zeros(m_total, dtype=np.float64)
            start[active] = xi[active] - x[active, j]
            end[active] = yi[active] - y[active, j]

            eq_both = active & (start == 0.0) & (end == 0.0)
            ties = np.where(eq_both, ties + 1.0, ties)

            dom = active & (~eq_both) & (start <= 0.0) & (end <= 0.0)
            alive = alive & (~dom)

            cross_up = active & (~eq_both) & (~dom) & (start < 0.0)
            if np.any(cross_up):
                t_cross = np.zeros(m_total, dtype=np.float64)
                t_cross[cross_up] = start[cross_up] / (start[cross_up] - end[cross_up])
                lo = np.where(cross_up, np.maximum(lo, t_cross), lo)

            cross_dn = active & (~eq_both) & (~dom) & (end < 0.0)
            if np.any(cross_dn):
                t_cross = np.ones(m_total, dtype=np.float64)
                t_cross[cross_dn] = start[cross_dn] / (start[cross_dn] - end[cross_dn])
                hi = np.where(cross_dn, np.minimum(hi, t_cross), hi)

        shares[:, i] = np.where(alive, np.maximum(0.0, hi - lo) / ties, 0.0)

    shares_ckl = shares.reshape(c, n_pos, k_size).transpose(0, 2, 1)  # [C, K, L]
    return shares_ckl, (1, c, oh, ow), (kh, kw), (sh, sw), (ph, pw), (dh, dw)


def _unary_secant_slope(
    fn: Callable[[torch.Tensor], torch.Tensor],
    clean: torch.Tensor,
    pert: torch.Tensor,
    *,
    is_relu: bool = False,
    negative_slope: float = 0.0,
) -> torch.Tensor:
    """Exact elementwise secant slope (f(b)-f(a))/(b-a), using f'(a) where a == b."""
    pre = pert - clean
    out_a = fn(clean)
    out_b = fn(pert)
    delta = out_b - out_a
    same = pre == 0.0

    if is_relu:
        deriv = torch.where(clean > 0.0, torch.ones_like(clean), torch.full_like(clean, negative_slope))
    else:
        with torch.enable_grad():
            z = clean.detach().clone().requires_grad_(True)
            deriv = torch.autograd.grad(fn(z).sum(), z)[0].detach()

    safe_pre = torch.where(same, torch.ones_like(pre), pre)
    return torch.where(same, deriv, delta / safe_pre)


def _linear_adjoint(
    linear_fn: Callable[[torch.Tensor], torch.Tensor],
    in_shape: tuple[int, ...],
    m_out: torch.Tensor,
) -> torch.Tensor:
    """Exact float64 adjoint L^T(m_out) for any strictly linear operator L."""
    with torch.enable_grad():
        z = torch.zeros(in_shape, dtype=torch.float64, requires_grad=True)
        out = linear_fn(z)
        return torch.autograd.grad((out * m_out).sum(), z)[0].detach()


_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gauss_legendre_nodes(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    if n_points not in _GL_CACHE:
        xs, ws = np.polynomial.legendre.leggauss(n_points)
        # Map [-1, 1] -> [0, 1]
        _GL_CACHE[n_points] = (0.5 * (xs + 1.0), 0.5 * ws)
    return _GL_CACHE[n_points]


def _gauss_legendre_adjoints(
    fn: Callable[..., torch.Tensor],
    clean_inputs: Sequence[torch.Tensor],
    pert_inputs: Sequence[torch.Tensor],
    m_out: torch.Tensor,
    *,
    n_points: int = 16,
) -> list[torch.Tensor]:
    """Straight-line path-integral adjoint via Gauss-Legendre quadrature on t in [0, 1].

    For bilinear ops (mul, matmul, bmm), ``n_points=1`` (t=0.5) is algebraically exact.
    For smooth nonlinear ops (LayerNorm, softmax, div, MultiheadAttention, TransformerEncoderLayer),
    ``n_points=16`` achieves ~1e-12 conservation accuracy along u(t) = u + t*(u' - u).
    """
    ts, ws = _gauss_legendre_nodes(n_points)
    deltas = [b - a for a, b in zip(clean_inputs, pert_inputs)]
    totals = [torch.zeros_like(a) for a in clean_inputs]

    with torch.enable_grad():
        for t_val, w_val in zip(ts.tolist(), ws.tolist()):
            zs = [
                (a + t_val * d).detach().requires_grad_(True)
                for a, d in zip(clean_inputs, deltas)
            ]
            out = fn(*zs)
            if isinstance(out, (tuple, list)):
                out = out[0]
            grads = torch.autograd.grad((out * m_out).sum(), zs, allow_unused=True)
            for idx_g, g in enumerate(grads):
                if g is not None:
                    totals[idx_g] = totals[idx_g] + w_val * g.detach()
    return totals


def _transformer_encoder_layer_adjoint(
    mod: nn.TransformerEncoderLayer,
    a_in: torch.Tensor,
    b_in: torch.Tensor,
    m_out: torch.Tensor,
    *,
    n_points: int = 16,
) -> torch.Tensor:
    """Exact conservation adjoint for nn.TransformerEncoderLayer (both ReLU & GELU, pre- & post-norm).

    Uses exact secant slope on the FFN activation (handling ReLU kinks with zero quadrature error)
    and 16-point Gauss-Legendre straight-line integration on smooth self-attention and LayerNorm.
    """
    is_relu = mod.activation is F.relu or isinstance(mod.activation, nn.ReLU)

    def _sa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return mod.self_attn(q, k, v, need_weights=False)[0]

    with torch.no_grad():
        if mod.norm_first:
            n1_a, n1_b = mod.norm1(a_in), mod.norm1(b_in)
            sa_a, sa_b = _sa(n1_a, n1_a, n1_a), _sa(n1_b, n1_b, n1_b)
            x1_a, x1_b = a_in + sa_a, b_in + sa_b
            n2_a, n2_b = mod.norm2(x1_a), mod.norm2(x1_b)
            ff1_a, ff1_b = mod.linear1(n2_a), mod.linear1(n2_b)
        else:
            sa_a, sa_b = _sa(a_in, a_in, a_in), _sa(b_in, b_in, b_in)
            h1_a, h1_b = a_in + sa_a, b_in + sa_b
            x1_a, x1_b = mod.norm1(h1_a), mod.norm1(h1_b)
            ff1_a, ff1_b = mod.linear1(x1_a), mod.linear1(x1_b)
            act_a, act_b = mod.activation(ff1_a), mod.activation(ff1_b)
            ff2_a, ff2_b = mod.linear2(act_a), mod.linear2(act_b)
            h2_a, h2_b = x1_a + ff2_a, x1_b + ff2_b

    if mod.norm_first:
        m_x1 = m_out.clone()
        m_act = m_out @ mod.linear2.weight.detach()
        m_ff1 = m_act * _unary_secant_slope(mod.activation, ff1_a, ff1_b, is_relu=is_relu)
        m_n2 = m_ff1 @ mod.linear1.weight.detach()
        m_x1 = m_x1 + _gauss_legendre_adjoints(mod.norm2, [x1_a], [x1_b], m_n2, n_points=n_points)[0]
        m_in = m_x1.clone()
        m_n1_list = _gauss_legendre_adjoints(_sa, [n1_a, n1_a, n1_a], [n1_b, n1_b, n1_b], m_x1, n_points=n_points)
        m_n1 = m_n1_list[0] + m_n1_list[1] + m_n1_list[2]
        m_in = m_in + _gauss_legendre_adjoints(mod.norm1, [a_in], [b_in], m_n1, n_points=n_points)[0]
        return m_in

    m_h2 = _gauss_legendre_adjoints(mod.norm2, [h2_a], [h2_b], m_out, n_points=n_points)[0]
    m_x1 = m_h2.clone()
    m_act = m_h2 @ mod.linear2.weight.detach()
    m_ff1 = m_act * _unary_secant_slope(mod.activation, ff1_a, ff1_b, is_relu=is_relu)
    m_x1 = m_x1 + m_ff1 @ mod.linear1.weight.detach()
    m_h1 = _gauss_legendre_adjoints(mod.norm1, [h1_a], [h1_b], m_x1, n_points=n_points)[0]
    m_sa = _gauss_legendre_adjoints(_sa, [a_in, a_in, a_in], [b_in, b_in, b_in], m_h1, n_points=n_points)
    return m_h1 + m_sa[0] + m_sa[1] + m_sa[2]


def _transformer_encoder_adjoint(
    mod: nn.TransformerEncoder,
    a_in: torch.Tensor,
    b_in: torch.Tensor,
    m_out: torch.Tensor,
    *,
    n_points: int = 16,
) -> torch.Tensor:
    xs_a = [a_in]
    xs_b = [b_in]
    with torch.no_grad():
        for layer in mod.layers:
            xs_a.append(layer(xs_a[-1]))
            xs_b.append(layer(xs_b[-1]))
    m = m_out
    if mod.norm is not None:
        m = _gauss_legendre_adjoints(mod.norm, [xs_a[-1]], [xs_b[-1]], m, n_points=n_points)[0]
    for idx in range(len(mod.layers) - 1, -1, -1):
        m = _transformer_encoder_layer_adjoint(mod.layers[idx], xs_a[idx], xs_b[idx], m, n_points=n_points)
    return m


def _resolve_args(args: Any, env: dict[str, Any]) -> Any:
    if isinstance(args, fx.Node):
        return env[args.name]
    if isinstance(args, tuple):
        return tuple(_resolve_args(a, env) for a in args)
    if isinstance(args, list):
        return [_resolve_args(a, env) for a in args]
    if isinstance(args, dict):
        return {k: _resolve_args(v, env) for k, v in args.items()}
    return args


def _collect_input_nodes(node: fx.Node, tensor_nodes: set[str]) -> list[fx.Node]:
    found: list[fx.Node] = []

    def _visit(x: Any) -> None:
        if isinstance(x, fx.Node):
            if x.name in tensor_nodes:
                found.append(x)
        elif isinstance(x, (tuple, list)):
            for item in x:
                _visit(item)
        elif isinstance(x, dict):
            for item in x.values():
                _visit(item)

    _visit(node.args)
    _visit(node.kwargs)
    return found


def _clone_model_float64(model: nn.Module, *, disable_inplace: bool = True) -> nn.Module:
    import copy

    m64 = copy.deepcopy(model).to(device="cpu", dtype=torch.float64)
    if disable_inplace:
        for mod in m64.modules():
            if hasattr(mod, "inplace") and getattr(mod, "inplace") is True:
                mod.inplace = False
    m64.eval()
    return m64


_NON_INPLACE_MAP: dict[Any, Any] = {
    operator.iadd: operator.add,
    operator.isub: operator.sub,
    operator.imul: operator.mul,
}


def _exec_node(node: fx.Node, modules: dict[str, nn.Module], env: dict[str, Any], gm: fx.GraphModule) -> Any:
    args = _resolve_args(node.args, env)
    kwargs = _resolve_args(node.kwargs, env)
    if node.op == "get_attr":
        obj: Any = gm
        for part in str(node.target).split("."):
            obj = getattr(obj, part)
        return obj
    if node.op == "call_module":
        return modules[str(node.target)](*args, **kwargs)
    if node.op == "call_function":
        if node.target in SHAPE_CHECK_FUNCTIONS:
            # Runtime guard: shape-check ops must never execute on Tensor values
            for v in list(args) + list(kwargs.values()):
                if isinstance(v, torch.Tensor):
                    raise ValueError(
                        f"Shape-metadata function {getattr(node.target, '__name__', node.target)} "
                        f"received a Tensor at runtime in node {node.name!r}."
                    )
        fn = _NON_INPLACE_MAP.get(node.target, node.target)
        if fn in INPLACE_ACTIVATION_FUNCTIONS:
            if kwargs.get("inplace", False) is True:
                kwargs = dict(kwargs)
                kwargs["inplace"] = False
            if fn is F.relu and len(args) >= 2 and args[1] is True:
                args = (args[0], False, *args[2:])
            elif fn in (F.leaky_relu, F.elu) and len(args) >= 3 and args[2] is True:
                args = (args[0], args[1], False, *args[3:])
            elif fn is F.silu and len(args) >= 2 and args[1] is True:
                args = (args[0], False, *args[2:])
        return fn(*args, **kwargs)
    if node.op == "call_method":
        return getattr(args[0], str(node.target))(*args[1:], **kwargs)
    raise RuntimeError(f"Unexpected FX op {node.op}")


def _edge_adjoints(
    node: fx.Node,
    modules: dict[str, nn.Module],
    env_a: dict[str, Any],
    env_b: dict[str, Any],
    m_out: torch.Tensor,
    tensor_inputs: list[fx.Node],
    pool_cache: dict[str, Any],
    quadrature_points: int = 16,
) -> list[torch.Tensor]:
    """Compute exact adjoint multiplier tensor for each tensor input of ``node``."""
    args_a = _resolve_args(node.args, env_a)
    kwargs_a = _resolve_args(node.kwargs, env_a)

    if node.op == "call_module":
        mod = modules[str(node.target)]
        a_in = env_a[tensor_inputs[0].name]
        b_in = env_b[tensor_inputs[0].name]

        if isinstance(mod, nn.Linear):
            return [m_out @ mod.weight.detach()]
        if isinstance(mod, nn.Conv2d):
            return [
                _linear_adjoint(
                    lambda z: F.conv2d(
                        z, mod.weight.detach(), None, mod.stride, mod.padding, mod.dilation, mod.groups
                    ),
                    tuple(a_in.shape),
                    m_out,
                )
            ]
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            scale = 1.0 / torch.sqrt(mod.running_var.detach() + mod.eps)
            if mod.affine and mod.weight is not None:
                scale = scale * mod.weight.detach()
            view_shape = [1, -1] + [1] * (a_in.ndim - 2)
            return [m_out * scale.reshape(view_shape)]
        if isinstance(mod, nn.TransformerEncoderLayer):
            return [_transformer_encoder_layer_adjoint(mod, a_in, b_in, m_out, n_points=quadrature_points)]
        if isinstance(mod, nn.TransformerEncoder):
            return [_transformer_encoder_adjoint(mod, a_in, b_in, m_out, n_points=quadrature_points)]
        if isinstance(mod, PATH_INTEGRAL_MODULES):
            clean_ins = [env_a[t.name] for t in tensor_inputs]
            pert_ins = [env_b[t.name] for t in tensor_inputs]
            # Replace each FX tensor node occurrence in node.args/kwargs with its interpolated tensor
            def _eval_mod(*zs: torch.Tensor) -> torch.Tensor:
                it = iter(zs)
                def _sub(arg: Any) -> Any:
                    if isinstance(arg, fx.Node) and arg in tensor_inputs:
                        return next(it)
                    if isinstance(arg, tuple):
                        return tuple(_sub(x) for x in arg)
                    if isinstance(arg, list):
                        return [_sub(x) for x in arg]
                    if isinstance(arg, dict):
                        return {k: _sub(v) for k, v in arg.items()}
                    return env_a[arg.name] if isinstance(arg, fx.Node) else arg

                call_args = _sub(node.args)
                call_kwargs = _sub(node.kwargs)
                return mod(*call_args, **call_kwargs)

            return _gauss_legendre_adjoints(_eval_mod, clean_ins, pert_ins, m_out, n_points=quadrature_points)
        if isinstance(mod, nn.ReLU):
            slope = _unary_secant_slope(F.relu, a_in, b_in, is_relu=True, negative_slope=0.0)
            return [m_out * slope]
        if isinstance(mod, nn.LeakyReLU):
            ns = float(mod.negative_slope)
            slope = _unary_secant_slope(
                lambda z: F.leaky_relu(z, negative_slope=ns), a_in, b_in, is_relu=True, negative_slope=ns
            )
            return [m_out * slope]
        if isinstance(mod, (nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.ELU)):
            slope = _unary_secant_slope(mod, a_in, b_in)
            return [m_out * slope]
        if isinstance(mod, (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            return [m_out.clone()]
        if isinstance(mod, nn.Flatten):
            return [m_out.reshape(a_in.shape)]
        if isinstance(mod, (nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
            return [_linear_adjoint(mod, tuple(a_in.shape), m_out)]
        if isinstance(mod, nn.MaxPool2d):
            shares_ckl, _, (kh, kw), (sh, sw), (ph, pw), (dh, dw) = pool_shares_2d(
                a_in, b_in, kernel_size=mod.kernel_size, stride=mod.stride, padding=mod.padding, dilation=mod.dilation
            )
            pool_cache[node.name] = (shares_ckl, (kh, kw), (sh, sw), (ph, pw), (dh, dw))
            c, k_size, l_pos = shares_ckl.shape
            weighted = torch.from_numpy(shares_ckl) * m_out.reshape(c, 1, l_pos)
            h_pad = a_in.shape[2] + 2 * ph
            w_pad = a_in.shape[3] + 2 * pw
            folded = F.fold(
                weighted.reshape(1, c * k_size, l_pos),
                output_size=(h_pad, w_pad),
                kernel_size=(kh, kw),
                dilation=(dh, dw),
                padding=0,
                stride=(sh, sw),
            )
            if ph > 0 or pw > 0:
                folded = folded[:, :, ph : h_pad - ph, pw : w_pad - pw]
            return [folded]
        raise RuntimeError(f"Unhandled supported module {type(mod).__name__}")

    if node.op == "call_function":
        fn = node.target
        if fn is operator.getitem:
            src = env_a[tensor_inputs[0].name]
            if isinstance(src, torch.Tensor):
                idx = args_a[1]
                return [_linear_adjoint(lambda z: z[idx], tuple(src.shape), m_out)]
            return [m_out.clone()]
        kind = SUPPORTED_FUNCTIONS.get(fn)
        if kind == "add":
            if len(tensor_inputs) == 2:
                return [m_out.clone(), m_out.clone()]
            return [m_out.clone()]
        if kind == "sub":
            if len(tensor_inputs) == 2:
                return [m_out.clone(), -m_out.clone()]
            if isinstance(node.args[0], fx.Node) and node.args[0].name == tensor_inputs[0].name:
                return [m_out.clone()]
            return [-m_out.clone()]
        if kind == "neg":
            return [-m_out.clone()]
        if kind == "mul":
            if len(tensor_inputs) == 2:
                a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
                a1, b1 = env_a[tensor_inputs[1].name], env_b[tensor_inputs[1].name]
                return _gauss_legendre_adjoints(lambda x, y: x * y, [a0, a1], [b0, b1], m_out, n_points=1)
            scalar = next(a for a in args_a if not isinstance(a, torch.Tensor))
            return [m_out * float(scalar)]
        if kind == "div":
            if len(tensor_inputs) == 2:
                a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
                a1, b1 = env_a[tensor_inputs[1].name], env_b[tensor_inputs[1].name]
                return _gauss_legendre_adjoints(lambda x, y: x / y, [a0, a1], [b0, b1], m_out, n_points=quadrature_points)
            if isinstance(node.args[0], fx.Node) and node.args[0].name == tensor_inputs[0].name:
                scalar = next(a for a in args_a if not isinstance(a, torch.Tensor))
                return [m_out / float(scalar)]
            scalar = float(args_a[0])
            a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
            return _gauss_legendre_adjoints(lambda x: scalar / x, [a0], [b0], m_out, n_points=quadrature_points)
        if kind in ("matmul", "bmm"):
            a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
            a1, b1 = env_a[tensor_inputs[1].name], env_b[tensor_inputs[1].name]
            op_fn = torch.bmm if kind == "bmm" else torch.matmul
            return _gauss_legendre_adjoints(op_fn, [a0, a1], [b0, b1], m_out, n_points=1)
        if kind in ("softmax", "layer_norm", "sdpa"):
            clean_ins = [env_a[t.name] for t in tensor_inputs]
            pert_ins = [env_b[t.name] for t in tensor_inputs]
            def _eval_fn(*zs: torch.Tensor) -> torch.Tensor:
                it = iter(zs)
                def _sub(arg: Any) -> Any:
                    if isinstance(arg, fx.Node) and arg in tensor_inputs:
                        return next(it)
                    if isinstance(arg, tuple):
                        return tuple(_sub(x) for x in arg)
                    if isinstance(arg, list):
                        return [_sub(x) for x in arg]
                    if isinstance(arg, dict):
                        return {k: _sub(v) for k, v in arg.items()}
                    return env_a[arg.name] if isinstance(arg, fx.Node) else arg

                return fn(*_sub(node.args), **_sub(node.kwargs))

            return _gauss_legendre_adjoints(_eval_fn, clean_ins, pert_ins, m_out, n_points=quadrature_points)
        if kind == "relu":
            a_in, b_in = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
            return [m_out * _unary_secant_slope(F.relu, a_in, b_in, is_relu=True)]
        if kind in ("leaky_relu", "gelu", "silu", "sigmoid", "tanh", "elu"):
            a_in, b_in = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
            extra_args = args_a[1:]
            return [m_out * _unary_secant_slope(lambda z: fn(z, *extra_args, **kwargs_a), a_in, b_in)]
        if kind in ("flatten", "reshape"):
            a_in = env_a[tensor_inputs[0].name]
            return [m_out.reshape(a_in.shape)]
        if kind == "cat":
            dim = int(kwargs_a.get("dim", args_a[1] if len(args_a) > 1 else 0))
            sizes = [int(env_a[t.name].shape[dim]) for t in tensor_inputs]
            return list(torch.split(m_out, sizes, dim=dim))
        if kind in ("linear", "conv2d", "avg_pool2d", "adaptive_avg_pool2d", "mean", "sum"):
            a_in = env_a[tensor_inputs[0].name]
            if kind == "linear":
                w = args_a[1]
                return [m_out @ w]
            if kind == "conv2d":
                w = args_a[1]
                rest = args_a[3:]
                return [
                    _linear_adjoint(lambda z: F.conv2d(z, w, None, *rest, **kwargs_a), tuple(a_in.shape), m_out)
                ]
            extra = args_a[1:]
            return [_linear_adjoint(lambda z: fn(z, *extra, **kwargs_a), tuple(a_in.shape), m_out)]
        if kind == "max_pool2d":
            a_in, b_in = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
            ks = kwargs_a.get("kernel_size", args_a[1])
            st = kwargs_a.get("stride", args_a[2] if len(args_a) > 2 else None)
            pd = kwargs_a.get("padding", args_a[3] if len(args_a) > 3 else 0)
            dl = kwargs_a.get("dilation", args_a[4] if len(args_a) > 4 else 1)
            shares_ckl, _, (kh, kw), (sh, sw), (ph, pw), (dh, dw) = pool_shares_2d(
                a_in, b_in, kernel_size=ks, stride=st, padding=pd, dilation=dl
            )
            pool_cache[node.name] = (shares_ckl, (kh, kw), (sh, sw), (ph, pw), (dh, dw))
            c, k_size, l_pos = shares_ckl.shape
            weighted = torch.from_numpy(shares_ckl) * m_out.reshape(c, 1, l_pos)
            h_pad, w_pad = a_in.shape[2] + 2 * ph, a_in.shape[3] + 2 * pw
            folded = F.fold(
                weighted.reshape(1, c * k_size, l_pos),
                output_size=(h_pad, w_pad),
                kernel_size=(kh, kw),
                dilation=(dh, dw),
                padding=0,
                stride=(sh, sw),
            )
            if ph > 0 or pw > 0:
                folded = folded[:, :, ph : h_pad - ph, pw : w_pad - pw]
            return [folded]

    if node.op == "call_method":
        meth = str(node.target)
        a_in = env_a[tensor_inputs[0].name]
        b_in = env_b[tensor_inputs[0].name]
        if meth in ("flatten", "reshape", "view", "contiguous"):
            return [m_out.reshape(a_in.shape)]
        if meth == "expand":
            extra = args_a[1:]
            return [_linear_adjoint(lambda z: z.expand(*extra), tuple(a_in.shape), m_out)]
        if meth == "permute":
            dims = args_a[1] if (len(args_a) == 2 and isinstance(args_a[1], (tuple, list))) else args_a[1:]
            inv = [0] * len(dims)
            for i, d in enumerate(dims):
                inv[d % len(dims)] = i
            return [m_out.permute(*inv).contiguous()]
        if meth == "transpose":
            return [m_out.transpose(args_a[1], args_a[2]).contiguous()]
        if meth == "add":
            return [m_out.clone(), m_out.clone()] if len(tensor_inputs) == 2 else [m_out.clone()]
        if meth == "sub":
            return [m_out.clone(), -m_out.clone()] if len(tensor_inputs) == 2 else [m_out.clone()]
        if meth == "neg":
            return [-m_out.clone()]
        if meth == "mul":
            if len(tensor_inputs) == 2:
                a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
                a1, b1 = env_a[tensor_inputs[1].name], env_b[tensor_inputs[1].name]
                return _gauss_legendre_adjoints(lambda x, y: x * y, [a0, a1], [b0, b1], m_out, n_points=1)
            return [m_out * float(args_a[1])]
        if meth == "div":
            if len(tensor_inputs) == 2:
                a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
                a1, b1 = env_a[tensor_inputs[1].name], env_b[tensor_inputs[1].name]
                return _gauss_legendre_adjoints(lambda x, y: x / y, [a0, a1], [b0, b1], m_out, n_points=quadrature_points)
            return [m_out / float(args_a[1])]
        if meth in ("matmul", "bmm"):
            a0, b0 = env_a[tensor_inputs[0].name], env_b[tensor_inputs[0].name]
            a1, b1 = env_a[tensor_inputs[1].name], env_b[tensor_inputs[1].name]
            op_fn = torch.bmm if meth == "bmm" else torch.matmul
            return _gauss_legendre_adjoints(op_fn, [a0, a1], [b0, b1], m_out, n_points=1)
        if meth == "softmax":
            extra = args_a[1:]
            return _gauss_legendre_adjoints(
                lambda z: z.softmax(*extra, **kwargs_a), [a_in], [b_in], m_out, n_points=quadrature_points
            )
        if meth == "relu":
            return [m_out * _unary_secant_slope(F.relu, a_in, b_in, is_relu=True)]
        if meth in ("sigmoid", "tanh"):
            fn = torch.sigmoid if meth == "sigmoid" else torch.tanh
            return [m_out * _unary_secant_slope(fn, a_in, b_in)]
        if meth in ("mean", "sum"):
            extra = args_a[1:]
            return [
                _linear_adjoint(lambda z: getattr(z, meth)(*extra, **kwargs_a), tuple(a_in.shape), m_out)
            ]

    raise RuntimeError(f"Unsupported adjoint dispatch for node {node.name} ({node.op}:{node.target})")


# ---------------------------------------------------------------------------
# Exact strongest scalar path DP (matches dist/trace.js::TraceGraph)
# ---------------------------------------------------------------------------

def _compute_strongest_scalar_path(
    ordered_nodes: list[fx.Node],
    modules: dict[str, nn.Module],
    env_a: dict[str, Any],
    env_b: dict[str, Any],
    tensor_inputs_map: dict[str, list[fx.Node]],
    pool_cache: dict[str, Any],
    output_node: fx.Node,
    target_class: int,
    *,
    max_scalar_edges: int = 250_000,
) -> tuple[StrongestPath | None, str | None]:
    """Run exact forward DP for the single scalar path with maximum |contribution|."""
    best_term: dict[str, np.ndarray] = {}
    best_prev_node: dict[str, list[str | None]] = {}
    best_prev_idx: dict[str, np.ndarray] = {}
    best_coef: dict[str, np.ndarray] = {}
    edge_budget_used = 0

    def _init_node(name: str, n: int) -> None:
        best_term[name] = np.zeros(n, dtype=np.float64)
        best_prev_node[name] = [None] * n
        best_prev_idx[name] = np.full(n, -1, dtype=np.int64)
        best_coef[name] = np.zeros(n, dtype=np.float64)

    def _relax_elementwise(dst: str, src: str, coefs: np.ndarray) -> None:
        src_t = best_term[src]
        cand = src_t * coefs
        cur = best_term[dst]
        better = np.abs(cand) > np.abs(cur)
        idxs = np.flatnonzero(better)
        cur[idxs] = cand[idxs]
        best_prev_idx[dst][idxs] = idxs
        best_coef[dst][idxs] = coefs[idxs]
        pn = best_prev_node[dst]
        for j in idxs.tolist():
            pn[j] = src

    for node in ordered_nodes:
        raw_a = env_a[node.name]
        raw_b = env_b[node.name]
        out_a = raw_a[0] if isinstance(raw_a, tuple) else raw_a
        out_b = raw_b[0] if isinstance(raw_b, tuple) else raw_b
        n_out = int(out_a.numel())

        if node.op == "placeholder":
            delta = (out_b - out_a).reshape(-1).numpy()
            best_term[node.name] = delta.copy()
            best_prev_node[node.name] = [None] * n_out
            best_prev_idx[node.name] = np.full(n_out, -1, dtype=np.int64)
            best_coef[node.name] = np.ones(n_out, dtype=np.float64)
            continue

        _init_node(node.name, n_out)
        t_ins = tensor_inputs_map[node.name]

        if node.op == "call_module":
            mod = modules[str(node.target)]
            src = t_ins[0].name
            a_in, b_in = env_a[src], env_b[src]

            if isinstance(mod, nn.Linear):
                if a_in.ndim != 2:
                    return None, "Strongest scalar path DP applies to 2D Linear layers (exact cut conservation still computed)."
                n_in = int(a_in.numel())
                edge_budget_used += n_in * n_out
                if edge_budget_used > max_scalar_edges:
                    return None, f"Scalar edge count exceeded max_scalar_edges={max_scalar_edges}."
                w = mod.weight.detach().numpy()  # [n_out, n_in]
                cand = w * best_term[src][None, :]  # [n_out, n_in]
                best_i = np.argmax(np.abs(cand), axis=1)
                vals = cand[np.arange(n_out), best_i]
                nz = np.abs(vals) > 0.0
                best_term[node.name][nz] = vals[nz]
                best_prev_idx[node.name][nz] = best_i[nz]
                best_coef[node.name][nz] = w[np.arange(n_out), best_i][nz]
                pn = best_prev_node[node.name]
                for j in np.flatnonzero(nz).tolist():
                    pn[j] = src
                continue

            if isinstance(mod, nn.Conv2d):
                _, c_in, h_in, w_in = a_in.shape
                _, c_out, h_out, w_out = out_a.shape
                kh, kw = _pair_tuple(mod.kernel_size)
                sh, sw = _pair_tuple(mod.stride)
                ph, pw = _pair_tuple(mod.padding)
                dh, dw = _pair_tuple(mod.dilation)
                if mod.groups != 1:
                    return None, "Grouped Conv2d scalar path search is not implemented."
                est_edges = c_out * h_out * w_out * c_in * kh * kw
                edge_budget_used += est_edges
                if edge_budget_used > max_scalar_edges:
                    return None, f"Scalar edge count exceeded max_scalar_edges={max_scalar_edges}."

                # Build input flat-index map padded with -1 and unfold to [C_in*kh*kw, h_out*w_out]
                in_idx = torch.arange(c_in * h_in * w_in, dtype=torch.int64).reshape(1, c_in, h_in, w_in)
                in_idx_pad = F.pad(in_idx.float(), (pw, pw, ph, ph), value=-1.0)
                idx_cols = (
                    F.unfold(in_idx_pad, kernel_size=(kh, kw), dilation=(dh, dw), padding=0, stride=(sh, sw))[0]
                    .long()
                    .numpy()
                )  # [K_in, L]
                src_t = best_term[src]
                src_vals = np.where(idx_cols >= 0, src_t[np.maximum(idx_cols, 0)], 0.0)  # [K_in, L]
                w_mat = mod.weight.detach().reshape(c_out, c_in * kh * kw).numpy()  # [C_out, K_in]

                pn = best_prev_node[node.name]
                bt = best_term[node.name]
                bpi = best_prev_idx[node.name]
                bc = best_coef[node.name]
                n_pos = h_out * w_out
                for co in range(c_out):
                    # [K_in, L]
                    prod = w_mat[co, :, None] * src_vals
                    arg = np.argmax(np.abs(prod), axis=0)  # [L]
                    best_v = prod[arg, np.arange(n_pos)]
                    out_indices = co * n_pos + np.arange(n_pos)
                    nz = np.abs(best_v) > 0.0
                    for pos in np.flatnonzero(nz).tolist():
                        j = int(out_indices[pos])
                        k_pick = int(arg[pos])
                        bt[j] = float(best_v[pos])
                        bpi[j] = int(idx_cols[k_pick, pos])
                        bc[j] = float(w_mat[co, k_pick])
                        pn[j] = src
                continue

            if isinstance(mod, nn.MaxPool2d):
                shares_ckl, (kh, kw), (sh, sw), (ph, pw), (dh, dw) = pool_cache[node.name]
                _, c, h_in, w_in = a_in.shape
                k_size, n_pos = shares_ckl.shape[1], shares_ckl.shape[2]
                edge_budget_used += c * k_size * n_pos
                if edge_budget_used > max_scalar_edges:
                    return None, f"Scalar edge count exceeded max_scalar_edges={max_scalar_edges}."
                in_idx = torch.arange(c * h_in * w_in, dtype=torch.int64).reshape(1, c, h_in, w_in)
                in_idx_pad = F.pad(in_idx.float(), (pw, pw, ph, ph), value=-1.0)
                idx_cols = (
                    F.unfold(in_idx_pad, kernel_size=(kh, kw), dilation=(dh, dw), padding=0, stride=(sh, sw))[0]
                    .long()
                    .reshape(c, k_size, n_pos)
                    .numpy()
                )
                src_t = best_term[src]
                src_vals = np.where(idx_cols >= 0, src_t[np.maximum(idx_cols, 0)], 0.0)
                prod = shares_ckl * src_vals  # [C, K, L]
                arg = np.argmax(np.abs(prod), axis=1)  # [C, L]
                pn = best_prev_node[node.name]
                bt = best_term[node.name]
                bpi = best_prev_idx[node.name]
                bc = best_coef[node.name]
                for ch in range(c):
                    for pos in range(n_pos):
                        k_pick = int(arg[ch, pos])
                        val = float(prod[ch, k_pick, pos])
                        if abs(val) > 0.0:
                            j = ch * n_pos + pos
                            bt[j] = val
                            bpi[j] = int(idx_cols[ch, k_pick, pos])
                            bc[j] = float(shares_ckl[ch, k_pick, pos])
                            pn[j] = src
                continue

            if isinstance(mod, nn.ReLU):
                slope = _unary_secant_slope(F.relu, a_in, b_in, is_relu=True).reshape(-1).numpy()
                _relax_elementwise(node.name, src, slope)
                continue
            if isinstance(mod, nn.LeakyReLU):
                ns = float(mod.negative_slope)
                slope = _unary_secant_slope(
                    lambda z: F.leaky_relu(z, negative_slope=ns), a_in, b_in, is_relu=True, negative_slope=ns
                ).reshape(-1).numpy()
                _relax_elementwise(node.name, src, slope)
                continue
            if isinstance(mod, (nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.ELU)):
                slope = _unary_secant_slope(mod, a_in, b_in).reshape(-1).numpy()
                _relax_elementwise(node.name, src, slope)
                continue
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                scale = 1.0 / torch.sqrt(mod.running_var.detach() + mod.eps)
                if mod.affine and mod.weight is not None:
                    scale = scale * mod.weight.detach()
                view_shape = [1, -1] + [1] * (a_in.ndim - 2)
                full_scale = scale.reshape(view_shape).expand_as(a_in).reshape(-1).numpy()
                _relax_elementwise(node.name, src, full_scale)
                continue
            if isinstance(mod, (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Flatten)):
                _relax_elementwise(node.name, src, np.ones(n_out, dtype=np.float64))
                continue

            return None, f"Strongest scalar path DP not implemented for {type(mod).__name__} (exact cut conservation still computed)."

        if node.op == "call_function":
            kind = SUPPORTED_FUNCTIONS.get(node.target)
            if kind == "add":
                for t_in in t_ins:
                    _relax_elementwise(node.name, t_in.name, np.ones(n_out, dtype=np.float64))
                continue
            if kind == "sub":
                for idx_t, t_in in enumerate(t_ins):
                    sign = 1.0 if idx_t == 0 else -1.0
                    _relax_elementwise(node.name, t_in.name, np.full(n_out, sign, dtype=np.float64))
                continue
            if kind == "neg":
                _relax_elementwise(node.name, t_ins[0].name, np.full(n_out, -1.0, dtype=np.float64))
                continue
            if kind == "relu":
                src = t_ins[0].name
                slope = _unary_secant_slope(F.relu, env_a[src], env_b[src], is_relu=True).reshape(-1).numpy()
                _relax_elementwise(node.name, src, slope)
                continue
            if kind in ("flatten", "reshape"):
                _relax_elementwise(node.name, t_ins[0].name, np.ones(n_out, dtype=np.float64))
                continue
            return None, f"Strongest scalar path DP not implemented for function {kind!r} (exact cut conservation still computed)."

        if node.op == "call_method":
            meth = str(node.target)
            if meth in ("flatten", "reshape", "view", "contiguous"):
                _relax_elementwise(node.name, t_ins[0].name, np.ones(n_out, dtype=np.float64))
                continue
            if meth == "add":
                for t_in in t_ins:
                    _relax_elementwise(node.name, t_in.name, np.ones(n_out, dtype=np.float64))
                continue
            if meth == "relu":
                src = t_ins[0].name
                slope = _unary_secant_slope(F.relu, env_a[src], env_b[src], is_relu=True).reshape(-1).numpy()
                _relax_elementwise(node.name, src, slope)
                continue
            return None, f"Strongest scalar path DP not implemented for Tensor.{meth} (exact cut conservation still computed)."

    out_name = output_node.name
    contrib = float(best_term[out_name][target_class])
    if contrib == 0.0:
        return StrongestPath(target_class=target_class, contribution=0.0, steps=[], product_check_error=0.0), None

    # Backtrack from target logit to input pixel
    raw_chain: list[tuple[str, int, float | None, float]] = []
    cur_node: str | None = out_name
    cur_idx = int(target_class)
    while cur_node is not None:
        prev_n = best_prev_node[cur_node][cur_idx]
        coef = float(best_coef[cur_node][cur_idx]) if prev_n is not None else None
        raw_chain.append((cur_node, cur_idx, coef, float(best_term[cur_node][cur_idx])))
        if prev_n is None:
            break
        cur_idx = int(best_prev_idx[cur_node][cur_idx])
        cur_node = prev_n
    raw_chain.reverse()

    steps: list[PathStep] = []
    prod = 0.0
    for step_i, (n_name, f_idx, coef, cum_t) in enumerate(raw_chain):
        a_t = env_a[n_name]
        b_t = env_b[n_name]
        sample_shape = tuple(int(d) for d in a_t.shape[1:])
        coords = tuple(int(c) for c in np.unravel_index(f_idx, sample_shape)) if sample_shape else (f_idx,)
        va = float(a_t.reshape(-1)[f_idx].item())
        vb = float(b_t.reshape(-1)[f_idx].item())
        d = vb - va
        if step_i == 0:
            prod = d
        else:
            prod *= float(coef)
        steps.append(
            PathStep(
                node_name=n_name,
                flat_index=f_idx,
                coords=coords,
                clean_value=va,
                perturbed_value=vb,
                delta=d,
                coef_from_prev=coef,
                cumulative_term=cum_t,
            )
        )

    return (
        StrongestPath(
            target_class=target_class,
            contribution=contrib,
            steps=steps,
            product_check_error=abs(contrib - prod),
        ),
        None,
    )


# ---------------------------------------------------------------------------
# Public path attribution API
# ---------------------------------------------------------------------------

def _node_uses_numerical_quadrature(
    node: fx.Node,
    modules: dict[str, nn.Module],
    tensor_inputs: list[fx.Node],
) -> bool:
    """Return True if ``node`` relies on Gauss-Legendre numerical path integration."""
    if node.op == "call_module":
        return isinstance(modules[str(node.target)], PATH_INTEGRAL_MODULES)
    if node.op == "call_function":
        kind = SUPPORTED_FUNCTIONS.get(node.target)
        if kind in ("softmax", "layer_norm", "sdpa"):
            return True
        if kind == "div":
            if len(tensor_inputs) >= 2:
                return True
            if len(tensor_inputs) == 1:
                # scalar / tensor uses numerical integration; tensor / scalar is exact linear
                return not (isinstance(node.args[0], fx.Node) and node.args[0].name == tensor_inputs[0].name)
        return False
    if node.op == "call_method":
        meth = str(node.target)
        if meth == "softmax":
            return True
        if meth == "div" and len(tensor_inputs) >= 2:
            return True
    return False


def _resolve_quadrature_plan(
    quadrature_points: int | None,
    adaptive_quadrature: bool | None,
    quadrature_schedule: Sequence[int],
) -> tuple[str, list[int]]:
    """Resolve quadrature mode ('fixed' or 'adaptive') and ordered list of n_points to try."""
    sched: list[int] = []
    for p in quadrature_schedule:
        ip = int(p)
        if ip < 1:
            raise ValueError(f"quadrature_schedule values must be >= 1, got {p!r}.")
        if ip not in sched:
            sched.append(ip)
    if not sched:
        raise ValueError("quadrature_schedule must be non-empty.")

    if quadrature_points is not None:
        qp = int(quadrature_points)
        if qp < 1:
            raise ValueError(f"quadrature_points must be >= 1, got {quadrature_points!r}.")
        if adaptive_quadrature is True:
            plan = [qp] + [p for p in sched if p > qp]
            return ("adaptive" if len(plan) > 1 else "fixed"), plan
        return "fixed", [qp]

    if adaptive_quadrature is False:
        return "fixed", [sched[0]]
    return ("adaptive" if len(sched) > 1 else "fixed"), sched


def attribute_paths(
    model: nn.Module,
    clean: torch.Tensor,
    perturbed: torch.Tensor,
    *,
    target_class: int | None = None,
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    classes: Sequence[str] | None = None,
    model_name: str | None = None,
    compute_strongest_path: bool = True,
    max_scalar_edges: int = 250_000,
    quadrature_points: int | None = None,
    adaptive_quadrature: bool | None = None,
    quadrature_schedule: Sequence[int] = (16, 32, 64),
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> PathAttributionResult:
    """Run conservation-checked path attribution from input to a target logit.

    Raises ``UnsupportedOperationError`` with a structured ``GraphSupportReport``
    if the model cannot be symbolically traced, performs aliased in-place
    mutations, or contains unsupported operations. Uses algebraically exact
    rules for affine, pooling, secant, and bilinear operations and
    Gauss-Legendre straight-line path integration for smooth coupled operators
    (LayerNorm, softmax, MultiheadAttention, tensor division).

    By default (``quadrature_points=None``, ``adaptive_quadrature=None``),
    models containing numerical-integration operations use adaptive quadrature
    starting at 16 points and automatically retrying with 32, then 64 points
    (``quadrature_schedule=(16, 32, 64)``) if any prefix cut exceeds
    ``atol + rtol * |delta_z|`` (default ``1e-9``). Pass an explicit integer
    ``quadrature_points`` (e.g. ``16`` or ``32``) to run fixed-resolution
    quadrature. Residuals are never artificially redistributed.
    """
    ensure_eval_mode(model)
    plan_mode, plan_points = _resolve_quadrature_plan(
        quadrature_points, adaptive_quadrature, quadrature_schedule
    )
    if clean.shape != perturbed.shape or clean.ndim < 2 or clean.shape[0] != 1:
        raise ValueError("Expected a matched pair with batch size 1.")

    report, gm_orig = check_attribution_support(model, model_name=model_name)
    if not report.supported or gm_orig is None:
        raise UnsupportedOperationError(report)

    # Execute attribution in float64 for numerically verified conservation checks.
    # Keep an unmodified float64 clone to verify exact forward equivalence against eager execution.
    m64_eager = _clone_model_float64(model, disable_inplace=False)
    m64 = _clone_model_float64(model, disable_inplace=True)
    _, gm = check_attribution_support(m64, model_name=model_name)
    assert gm is not None
    modules = dict(gm.named_modules())

    x_a = (preprocess(clean.clone()) if preprocess is not None else clean.clone()).detach().to(
        device="cpu", dtype=torch.float64
    )
    x_b = (preprocess(perturbed.clone()) if preprocess is not None else perturbed.clone()).detach().to(
        device="cpu", dtype=torch.float64
    )

    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != 1:
        raise ValueError(f"Expected a single-input model, found {len(placeholders)} placeholders.")
    input_node = placeholders[0]

    env_a: dict[str, Any] = {input_node.name: x_a}
    env_b: dict[str, Any] = {input_node.name: x_b}
    tensor_nodes: list[fx.Node] = [input_node]
    tensor_node_set: set[str] = {input_node.name}
    output_node: fx.Node | None = None

    with torch.no_grad():
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "output":
                out_arg = node.args[0]
                if isinstance(out_arg, fx.Node) and out_arg.name in tensor_node_set:
                    output_node = out_arg
                else:
                    raise ValueError("Model output must be a single logits tensor [1, classes].")
                continue
            val_a = _exec_node(node, modules, env_a, gm)
            val_b = _exec_node(node, modules, env_b, gm)
            env_a[node.name] = val_a
            env_b[node.name] = val_b
            # Unwrap tuple-returning modules like MultiheadAttention -> (attn_out, weights)
            t_a = val_a[0] if (isinstance(val_a, tuple) and val_a and isinstance(val_a[0], torch.Tensor)) else val_a
            t_b = val_b[0] if (isinstance(val_b, tuple) and val_b and isinstance(val_b[0], torch.Tensor)) else val_b
            if isinstance(t_a, torch.Tensor) and isinstance(t_b, torch.Tensor):
                if t_a.shape != t_b.shape:
                    raise ValueError(f"Shape mismatch at node {node.name}: {t_a.shape} vs {t_b.shape}.")
                tensor_nodes.append(node)
                tensor_node_set.add(node.name)

    if output_node is None:
        raise ValueError("Traced graph has no output node.")
    logits_a: torch.Tensor = env_a[output_node.name]
    logits_b: torch.Tensor = env_b[output_node.name]
    if logits_a.ndim != 2 or logits_a.shape[0] != 1 or logits_a.shape[1] < 2:
        raise ValueError(f"Expected logits shape [1, classes>=2], got {tuple(logits_a.shape)}.")

    # Verify exact forward equivalence between the traced out-of-place graph and unmodified eager execution
    with torch.no_grad():
        eager_a = m64_eager(x_a.clone())
        eager_b = m64_eager(x_b.clone())
        if isinstance(eager_a, tuple):
            eager_a = eager_a[0]
        if isinstance(eager_b, tuple):
            eager_b = eager_b[0]
        fwd_diff_a = float((logits_a - eager_a).abs().max().item())
        fwd_diff_b = float((logits_b - eager_b).abs().max().item())
        fwd_scale = max(float(eager_a.abs().max().item()), float(eager_b.abs().max().item()), 1.0)
        if max(fwd_diff_a, fwd_diff_b) > 1e-8 * fwd_scale:
            mismatch_op = GraphOpInfo(
                node_name=output_node.name,
                fx_op="forward_equivalence",
                op_kind="aliased_or_trace_mismatch",
                supported=False,
                reason=(
                    f"Traced out-of-place FX execution diverged from unmodified eager forward "
                    f"(max abs diff clean={fwd_diff_a:.3e}, perturbed={fwd_diff_b:.3e}), "
                    "indicating an aliased in-place mutation (e.g. aliased +=) or FX tracing discrepancy."
                ),
            )
            bad_report = GraphSupportReport(
                model_name=report.model_name,
                supported=False,
                ops=list(report.ops) + [mismatch_op],
                unsupported_ops=[mismatch_op],
                trace_error=None,
            )
            raise UnsupportedOperationError(bad_report)

    n_classes = int(logits_a.shape[1])
    if target_class is None:
        target_class = int(logits_b[0].argmax().item())
    if not (0 <= target_class < n_classes):
        raise ValueError(f"target_class={target_class} out of range [0, {n_classes - 1}].")

    clean_logit = float(logits_a[0, target_class].item())
    pert_logit = float(logits_b[0, target_class].item())
    logit_delta = pert_logit - clean_logit

    # Keep only nodes lying on a path from input_node to output_node (active s-t subgraph)
    tensor_inputs_map: dict[str, list[fx.Node]] = {
        n.name: _collect_input_nodes(n, tensor_node_set) for n in tensor_nodes
    }
    reachable_back: set[str] = {output_node.name}
    for n in reversed(tensor_nodes):
        if n.name in reachable_back:
            for src in tensor_inputs_map[n.name]:
                reachable_back.add(src.name)
    active_nodes = [n for n in tensor_nodes if n.name in reachable_back]
    active_set = {n.name for n in active_nodes}

    # Backward adjoint propagation (with adaptive quadrature retry if numerical integration is present)
    def _as_tensor(val: Any) -> torch.Tensor:
        return val[0] if isinstance(val, tuple) else val

    uses_num_quad = any(
        _node_uses_numerical_quadrature(
            n, modules, [src for src in tensor_inputs_map[n.name] if src.name in active_set]
        )
        for n in active_nodes
        if n.op != "placeholder"
    )
    effective_mode = plan_mode if uses_num_quad else "exact"
    attempt_points = plan_points if uses_num_quad else [plan_points[0]]
    tol_bound = atol + rtol * abs(logit_delta)

    quad_history: list[QuadratureAttempt] = []
    final_mult: dict[str, torch.Tensor] = {}
    final_edge_contributions: dict[tuple[str, str], float] = {}
    final_pool_cache: dict[str, Any] = {}
    final_cut_checks: list[CutConservationCheck] = []
    final_max_abs_err = 0.0
    final_max_rel_err = 0.0
    final_all_conserved = True
    points_used: int | None = None

    for n_pts in attempt_points:
        mult: dict[str, torch.Tensor] = {
            n.name: torch.zeros_like(_as_tensor(env_a[n.name])) for n in active_nodes
        }
        mult[output_node.name][0, target_class] = 1.0

        edge_list: list[tuple[str, str, int, float]] = []
        edge_contributions: dict[tuple[str, str], float] = {}
        pool_cache: dict[str, Any] = {}

        for node in reversed(active_nodes):
            if node.op == "placeholder":
                continue
            t_ins = [src for src in tensor_inputs_map[node.name] if src.name in active_set]
            if not t_ins:
                continue
            adjoints = _edge_adjoints(
                node, modules, env_a, env_b, mult[node.name], t_ins, pool_cache, quadrature_points=n_pts
            )
            for arg_idx, (src_node, m_edge) in enumerate(zip(t_ins, adjoints)):
                mult[src_node.name] = mult[src_node.name] + m_edge
                delta_src = _as_tensor(env_b[src_node.name]) - _as_tensor(env_a[src_node.name])
                contrib = float((m_edge * delta_src).sum().item())
                edge_list.append((src_node.name, node.name, arg_idx, contrib))
                pair_key = (src_node.name, node.name)
                edge_contributions[pair_key] = edge_contributions.get(pair_key, 0.0) + contrib

        # Check conservation at every prefix cut of the traced topological order
        cut_checks: list[CutConservationCheck] = []
        max_abs_err = 0.0
        max_rel_err = 0.0
        all_conserved = True
        prefix: set[str] = set()
        for cut_idx, node in enumerate(active_nodes[:-1]):
            prefix.add(node.name)
            crossing = [(u, v, val) for (u, v, _ai, val) in edge_list if u in prefix and v not in prefix]
            cut_sum = float(sum(val for _, _, val in crossing))
            abs_err = abs(cut_sum - logit_delta)
            rel_err = abs_err / max(abs(logit_delta), 1e-30)
            ok = abs_err <= tol_bound
            if not ok:
                all_conserved = False
            max_abs_err = max(max_abs_err, abs_err)
            max_rel_err = max(max_rel_err, rel_err)
            cut_checks.append(
                CutConservationCheck(
                    cut_index=cut_idx,
                    prefix_last_node=node.name,
                    cut_edges=[(u, v) for u, v, _ in crossing],
                    sum_contribution=cut_sum,
                    logit_delta=logit_delta,
                    abs_error=abs_err,
                    rel_error=rel_err,
                    conserved=ok,
                )
            )

        if uses_num_quad:
            quad_history.append(
                QuadratureAttempt(
                    n_points=n_pts,
                    max_cut_abs_error=max_abs_err,
                    max_cut_rel_error=max_rel_err,
                    tolerance=tol_bound,
                    all_cuts_conserved=all_conserved,
                )
            )
            points_used = n_pts

        final_mult = mult
        final_edge_contributions = edge_contributions
        final_pool_cache = pool_cache
        final_cut_checks = cut_checks
        final_max_abs_err = max_abs_err
        final_max_rel_err = max_rel_err
        final_all_conserved = all_conserved

        if all_conserved:
            break

    # Node-level signed attributions m_u * Δu
    node_attributions = {
        n.name: (final_mult[n.name] * (_as_tensor(env_b[n.name]) - _as_tensor(env_a[n.name])))[0].detach().numpy()
        for n in active_nodes
    }
    input_attr = node_attributions[input_node.name]

    strongest: StrongestPath | None = None
    skip_reason: str | None = None
    if compute_strongest_path:
        strongest, skip_reason = _compute_strongest_scalar_path(
            active_nodes,
            modules,
            env_a,
            env_b,
            {n.name: [s for s in tensor_inputs_map[n.name] if s.name in active_set] for n in active_nodes},
            final_pool_cache,
            output_node,
            target_class,
            max_scalar_edges=max_scalar_edges,
        )

    target_label = str(classes[target_class] if classes is not None else target_class)
    return PathAttributionResult(
        model_name=model_name or type(model).__name__,
        target_class=target_class,
        target_label=target_label,
        clean_logit=clean_logit,
        perturbed_logit=pert_logit,
        logit_delta=logit_delta,
        all_cuts_conserved=final_all_conserved,
        max_cut_abs_error=final_max_abs_err,
        cut_checks=final_cut_checks,
        edge_contributions=final_edge_contributions,
        node_attributions=node_attributions,
        input_attribution=input_attr,
        strongest_path=strongest,
        support_report=report,
        rtol=rtol,
        atol=atol,
        strongest_path_skipped_reason=skip_reason,
        max_cut_rel_error=final_max_rel_err,
        uses_numerical_integration=uses_num_quad,
        quadrature_mode=effective_mode,
        quadrature_points_used=points_used,
        quadrature_history=quad_history,
    )
