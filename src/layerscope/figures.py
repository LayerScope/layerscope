"""Static vector figures, notebook rich display, and offline HTML reports.

Uses the shared LayerScope web rendering module (``charts.js``) so static SVGs,
Jupyter notebook outputs, standalone offline HTML reports, and the web front end
share the exact same plotting code and visual conventions.

Every function in this module operates on saved measurements (``StudyResult``,
CSV + manifest, or v1 ``run.json``) with no model execution required.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from html import escape as html_escape
from importlib import resources
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .stats import (
    paired_comparison,
    summarize_outcomes,
    summarize_ratios,
    summarize_site_distributions,
)

if TYPE_CHECKING:
    from .compare import ComparisonRun
    from .evaluate import StudyResult


_THEME = {
    "paper": "#faf8f3",
    "surface": "#fffefa",
    "white": "#ffffff",
    "ink": "#28241e",
    "muted": "#706a60",
    "soft": "#8c8377",
    "line": "#ded9cd",
    "grid": "#e6dfd3",
    "accent": "#cb4819",
    "palette": ("#e33e25", "#514b62", "#285ddb", "#0e7c66", "#c97a16", "#8c3b8e"),
    "outcome_colors": {
        "clean_correct_stayed_correct": "#2a7f62",
        "clean_correct_became_incorrect": "#e33e25",
        "clean_incorrect_stayed_incorrect": "#a99f91",
        "clean_incorrect_became_correct": "#285ddb",
        "unchanged": "#2a7f62",
        "flipped": "#e33e25",
        "no_predictions": "#a99f91",
    },
    "font_sans": '"DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif',
    "font_serif": 'Fraunces, Georgia, "Times New Roman", serif',
    "font_mono": '"DM Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
}

_STRATUM_LABELS: dict[str, str] = {
    "all": "All paired samples",
    "clean_correct_stayed_correct": "Clean-correct · stayed correct",
    "clean_correct_became_incorrect": "Clean-correct · became incorrect",
    "clean_incorrect_stayed_incorrect": "Clean-incorrect · stayed incorrect",
    "clean_incorrect_became_correct": "Clean-incorrect · became correct",
    "unchanged": "Prediction unchanged",
    "flipped": "Prediction flipped",
}


def load_shared_charts_js() -> str:
    """Return the exact shared ``charts.js`` web rendering source bundled in the package."""
    asset = resources.files("layerscope._assets").joinpath("charts.js")
    return asset.read_text(encoding="utf-8")


def _node_executable() -> str | None:
    return shutil.which("node")


def _render_via_node(method_name: str, payload: dict[str, Any], *, pass_charts_src: bool = False) -> str:
    node = _node_executable()
    if node is None:
        raise RuntimeError(
            "Node.js executable ('node') not found on PATH. "
            "Install Node.js or pass engine='python' for the pure-Python SVG fallback."
        )
    charts_src = load_shared_charts_js()
    if pass_charts_src:
        runner = (
            "const fs=require('node:fs');"
            "const vm=require('node:vm');"
            "const input=JSON.parse(fs.readFileSync(0,'utf8'));"
            "const mod={exports:{}};"
            "vm.runInNewContext(input.chartsSrc,{module:mod,exports:mod.exports});"
            f"process.stdout.write(mod.exports.{method_name}(input.payload, input.chartsSrc));"
        )
        stdin_data = json.dumps({"payload": payload, "chartsSrc": charts_src})
    else:
        runner = (
            "const fs=require('node:fs');"
            "const vm=require('node:vm');"
            "const input=JSON.parse(fs.readFileSync(0,'utf8'));"
            "const mod={exports:{}};"
            "vm.runInNewContext(input.chartsSrc,{module:mod,exports:mod.exports});"
            f"process.stdout.write(mod.exports.{method_name}(input.payload));"
        )
        stdin_data = json.dumps({"payload": payload, "chartsSrc": charts_src})

    proc = subprocess.run(
        [node, "-e", runner],
        input=stdin_data,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Shared charts.js renderer failed: {proc.stderr.strip()}")
    return proc.stdout


# ---------------------------------------------------------------------------
# Pure-Python SVG fallback mirroring dist/charts.js for Node-free environments
# ---------------------------------------------------------------------------

def _esc(val: Any) -> str:
    return html_escape("" if val is None else str(val), quote=True)


def _metric_symbol(metric: str) -> str:
    return {"l2": "ℓ₂", "linf": "ℓ∞", "rms": "RMS"}.get(metric, metric)


def _fmt_num(v: float | None, precision: int = 3) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1e5 or (0 < av < 1e-3):
        return f"{v:.1e}"
    return f"{v:.{precision}f}".rstrip("0").rstrip(".")


def _shorten(text: str, max_len: int = 14) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def _cond_color(name: str, idx: int) -> str:
    low = name.lower()
    if low in ("pgd", "fgsm", "attack", "adversarial"):
        return _THEME["palette"][0]
    if low in ("random", "noise", "control"):
        return _THEME["palette"][1]
    return _THEME["palette"][idx % len(_THEME["palette"])]


def _nice_linear_ticks(min_val: float, max_val: float, target: int = 4) -> tuple[float, float, list[float]]:
    lo = min(min_val, 0.0)
    hi = max_val
    if lo == hi:
        hi = 1.0 if lo == 0.0 else lo + abs(lo) * 0.5
    raw_step = (hi - lo) / max(1, target)
    mag = 10.0 ** math.floor(math.log10(raw_step or 1.0))
    mult = next((m for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * mag >= raw_step), 10)
    step = mult * mag
    nice_lo = math.floor(lo / step) * step
    nice_hi = math.ceil(hi / step) * step
    ticks: list[float] = []
    v = nice_lo
    while v <= nice_hi + step * 1e-6:
        ticks.append(0.0 if abs(v) < step * 1e-9 else v)
        v += step
    return nice_lo, nice_hi, ticks


def _nice_log_ticks(pos_vals: Sequence[float]) -> tuple[int, int, list[float]]:
    lo_exp = math.floor(math.log10(min(pos_vals)))
    hi_exp = max(lo_exp + 1, math.ceil(math.log10(max(pos_vals))))
    stride = max(1, math.ceil((hi_exp - lo_exp) / 6))
    ticks = [10.0**e for e in range(lo_exp, hi_exp + 1, stride)]
    if ticks[-1] != 10.0**hi_exp:
        ticks.append(10.0**hi_exp)
    return lo_exp, hi_exp, ticks


def _py_svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}" '
        f"font-family='{_THEME['font_sans']}'>",
        f'<rect width="{width}" height="100%" fill="{_THEME["white"]}"/>',
        f'<text x="32" y="40" font-family=\'{_THEME["font_serif"]}\' font-size="24" '
        f'font-weight="400" fill="{_THEME["ink"]}" letter-spacing="-0.6">{_esc(title)}</text>',
    ]
    if subtitle:
        parts.append(
            f'<text x="32" y="64" font-size="13.5" fill="{_THEME["muted"]}">{_esc(subtitle)}</text>'
        )
    return parts


def _py_render_layer_plot(spec: dict[str, Any]) -> str:
    width = int(spec.get("width", 860))
    height = int(spec.get("height", 430))
    sites = spec.get("sites", [])
    series = spec.get("series", [])
    metric = spec.get("metric", "linf")
    scale = "log" if spec.get("scale") == "log" else "linear"
    show_iqr = spec.get("show_iqr", True)
    paired_counts = spec.get("paired_counts")
    title = spec.get("title") or f"Layer-wise {_metric_symbol(metric)} perturbation distance"
    subtitle = spec.get("subtitle") or ""
    footnote = (
        spec.get("footnote")
        or "Solid lines show per-site medians; shaded bands show interquartile range (Q25–Q75)."
    )

    pad_l, pad_r = 74, 34
    pad_t = 110 if subtitle else 88
    pad_b = 86 if paired_counts else 66
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    parts = _py_svg_header(width, height, title, subtitle)

    # Legend on its own row below subtitle
    leg_y = 88 if subtitle else 66
    leg_x = float(pad_l)
    for i, s in enumerate(series):
        col = s.get("color") or _cond_color(s.get("condition", ""), i)
        lbl = s.get("label") or s.get("condition", "")
        dash = ' stroke-dasharray="5 3"' if i == 1 else ""
        parts.append(
            f'<line x1="{leg_x:.1f}" y1="{leg_y}" x2="{leg_x + 22:.1f}" y2="{leg_y}" stroke="{col}" stroke-width="2.6"{dash}/>'
            f'<circle cx="{leg_x + 11:.1f}" cy="{leg_y}" r="3.8" fill="{col}" stroke="{_THEME["white"]}" stroke-width="1.3"/>'
            f'<text x="{leg_x + 29:.1f}" y="{leg_y + 4}" font-size="13" font-weight="600" fill="{_THEME["ink"]}">{_esc(lbl)}</text>'
        )
        leg_x += max(82.0, len(lbl) * 7.6 + 44.0)

    all_vals: list[float] = []
    for s in series:
        for pt in s.get("points", []):
            all_vals.append(float(pt["median"]))
            if show_iqr:
                all_vals.extend([float(pt["q25"]), float(pt["q75"])])
    pos_vals = [v for v in all_vals if v > 0]

    if not sites or not series:
        parts.append(
            f'<text x="{width / 2}" y="{pad_t + plot_h / 2}" text-anchor="middle" font-size="15" fill="{_THEME["muted"]}">No data to display.</text>'
        )
        parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
        return "".join(parts)

    if scale == "log" and not pos_vals:
        parts.append(
            f'<text x="{width / 2}" y="{pad_t + plot_h / 2}" text-anchor="middle" font-size="15" fill="{_THEME["muted"]}">All distances are zero. Log scale requires positive values.</text>'
        )
        parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
        return "".join(parts)

    def x_of(idx: int) -> float:
        return pad_l + plot_w / 2 if len(sites) == 1 else pad_l + idx * plot_w / (len(sites) - 1)

    if scale == "log":
        lo_exp, hi_exp, ticks = _nice_log_ticks(pos_vals)

        def y_of(v: float) -> float | None:
            if v <= 0:
                return None
            return pad_t + plot_h - ((math.log10(v) - lo_exp) / (hi_exp - lo_exp)) * plot_h
    else:
        lo, hi, ticks = _nice_linear_ticks(0.0, max(0.0, *all_vals) or 1.0, 4)

        def y_of(v: float) -> float | None:
            return pad_t + plot_h - ((v - lo) / (hi - lo or 1.0)) * plot_h

    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="6" fill="{_THEME["surface"]}" stroke="{_THEME["line"]}" stroke-width="1"/>'
    )
    for tv in ticks:
        py = y_of(tv)
        if py is None:
            continue
        dash = "none" if tv == 0 else "4 4"
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.2f}" x2="{pad_l + plot_w}" y2="{py:.2f}" stroke="{_THEME["grid"]}" stroke-dasharray="{dash}" stroke-width="1"/>'
            f'<text x="{pad_l - 10}" y="{py + 4:.2f}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">{_esc(_fmt_num(tv, 3))}</text>'
        )

    y_lbl = f"{_metric_symbol(metric)} distance" + (" (log₁₀)" if scale == "log" else "")
    parts.append(
        f'<text x="20" y="{pad_t + plot_h / 2}" text-anchor="middle" font-size="12.5" font-weight="600" '
        f'fill="{_THEME["muted"]}" transform="rotate(-90 20 {pad_t + plot_h / 2})">{_esc(y_lbl)}</text>'
    )

    for idx, site in enumerate(sites):
        px = x_of(idx)
        lbl = site.get("label") or site.get("site_id", "")
        parts.append(
            f'<line x1="{px:.2f}" y1="{pad_t + plot_h}" x2="{px:.2f}" y2="{pad_t + plot_h + 5}" stroke="{_THEME["muted"]}" stroke-width="1"/>'
            f'<text x="{px:.2f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-size="12.5" font-weight="600" fill="{_THEME["ink"]}">{_esc(_shorten(lbl, 14))}</text>'
        )
        if paired_counts and idx < len(paired_counts) and paired_counts[idx]:
            parts.append(
                f'<text x="{px:.2f}" y="{pad_t + plot_h + 40}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="11" fill="{_THEME["muted"]}">{_esc(paired_counts[idx])}</text>'
            )

    if show_iqr:
        for si, s in enumerate(series):
            col = s.get("color") or _cond_color(s.get("condition", ""), si)
            upper, lower = [], []
            for idx, pt in enumerate(s.get("points", [])):
                yh, yl = y_of(float(pt["q75"])), y_of(float(pt["q25"]))
                if yh is not None and yl is not None:
                    px = x_of(idx)
                    upper.append(f"{px:.2f},{yh:.2f}")
                    lower.insert(0, f"{px:.2f},{yl:.2f}")
            if len(upper) >= 2:
                parts.append(
                    f'<polygon points="{" ".join(upper + lower)}" fill="{col}" fill-opacity="0.14"/>'
                )

    for si, s in enumerate(series):
        col = s.get("color") or _cond_color(s.get("condition", ""), si)
        dash = ' stroke-dasharray="7 4"' if si == 1 else ""
        segs: list[str] = []
        pen = False
        for idx, pt in enumerate(s.get("points", [])):
            py = y_of(float(pt["median"]))
            if py is None:
                pen = False
                continue
            segs.append(f'{"L" if pen else "M"}{x_of(idx):.2f} {py:.2f}')
            pen = True
        if segs:
            parts.append(f'<path d="{" ".join(segs)}" fill="none" stroke="{col}" stroke-width="2.6"{dash}/>')
        fill_col = _THEME["white"] if si == 1 else col
        for idx, pt in enumerate(s.get("points", [])):
            py = y_of(float(pt["median"]))
            if py is None:
                continue
            px = x_of(idx)
            sname = sites[idx].get("label") or sites[idx].get("site_id", "")
            parts.append(
                f'<circle class="ls-point" cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{fill_col}" stroke="{col}" stroke-width="2.2">'
                f'<title>{_esc(s.get("label") or s.get("condition"))} · {_esc(sname)}: median {float(pt["median"]):.3f}</title></circle>'
            )

    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_paired_diff_plot(spec: dict[str, Any]) -> str:
    width = int(spec.get("width", 860))
    height = int(spec.get("height", 420))
    points = spec.get("points", [])
    metric = spec.get("metric", "linf")
    cond_a = spec.get("condition_a", "A")
    cond_b = spec.get("condition_b", "B")
    title = spec.get("title") or f"Paired {_metric_symbol(metric)} difference ({cond_a} − {cond_b})"
    n_pairs = points[0]["n_pairs"] if points else 0
    subtitle = (
        spec.get("subtitle")
        or f"Within-image differences computed before summarizing across {n_pairs} paired samples."
    )
    footnote = (
        spec.get("footnote")
        or "Markers show median paired difference; thick bars show IQR (Q25–Q75); whiskers (when shown) show paired bootstrap CI."
    )
    pad_l, pad_r, pad_t, pad_b = 74, 34, 96, 78
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    parts = _py_svg_header(width, height, title, subtitle)
    if not points:
        parts.append(
            f'<text x="{width / 2}" y="{pad_t + plot_h / 2}" text-anchor="middle" font-size="15" fill="{_THEME["muted"]}">No paired comparisons available.</text></svg>'
        )
        return "".join(parts)

    vals = [0.0]
    for p in points:
        vals.extend([float(p["diff_median"]), float(p["diff_q25"]), float(p["diff_q75"])])
        if p.get("diff_ci"):
            vals.extend([float(p["diff_ci"]["low"]), float(p["diff_ci"]["high"])])
    lo, hi, ticks = _nice_linear_ticks(min(vals), max(vals) or 1.0, 5)
    x_of = lambda idx: pad_l + plot_w / 2 if len(points) == 1 else pad_l + idx * plot_w / (len(points) - 1)
    y_of = lambda v: pad_t + plot_h - ((v - lo) / (hi - lo or 1.0)) * plot_h

    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="6" fill="{_THEME["surface"]}" stroke="{_THEME["line"]}" stroke-width="1"/>'
    )
    for tv in ticks:
        py = y_of(tv)
        is_z = tv == 0.0
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.2f}" x2="{pad_l + plot_w}" y2="{py:.2f}" '
            f'stroke="{_THEME["ink"] if is_z else _THEME["grid"]}" stroke-opacity="{"0.55" if is_z else "1"}" '
            f'stroke-dasharray="{"6 4" if is_z else "4 4"}" stroke-width="{"1.4" if is_z else "1"}"/>'
            f'<text x="{pad_l - 10}" y="{py + 4:.2f}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">{_esc(_fmt_num(tv, 3))}</text>'
        )

    line_d = " ".join(
        f'{"M" if i == 0 else "L"}{x_of(i):.2f} {y_of(float(p["diff_median"])):.2f}'
        for i, p in enumerate(points)
    )
    parts.append(f'<path d="{line_d}" fill="none" stroke="{_THEME["accent"]}" stroke-width="2.2" stroke-opacity="0.75"/>')

    for i, p in enumerate(points):
        px = x_of(i)
        ym, y25, y75 = y_of(float(p["diff_median"])), y_of(float(p["diff_q25"])), y_of(float(p["diff_q75"]))
        lbl = p.get("label") or p["site_id"]
        parts.append(
            f'<line x1="{px:.2f}" y1="{y75:.2f}" x2="{px:.2f}" y2="{y25:.2f}" stroke="{_THEME["accent"]}" stroke-opacity="0.34" stroke-width="10" stroke-linecap="round"/>'
        )
        if p.get("diff_ci"):
            ylo, yhi = y_of(float(p["diff_ci"]["low"])), y_of(float(p["diff_ci"]["high"]))
            parts.append(
                f'<line x1="{px:.2f}" y1="{yhi:.2f}" x2="{px:.2f}" y2="{ylo:.2f}" stroke="{_THEME["ink"]}" stroke-width="1.6"/>'
                f'<line x1="{px - 6:.2f}" y1="{yhi:.2f}" x2="{px + 6:.2f}" y2="{yhi:.2f}" stroke="{_THEME["ink"]}" stroke-width="1.6"/>'
                f'<line x1="{px - 6:.2f}" y1="{ylo:.2f}" x2="{px + 6:.2f}" y2="{ylo:.2f}" stroke="{_THEME["ink"]}" stroke-width="1.6"/>'
            )
        parts.append(
            f'<circle class="ls-point" cx="{px:.2f}" cy="{ym:.2f}" r="5.5" fill="{_THEME["palette"][0]}" stroke="{_THEME["white"]}" stroke-width="2"/>'
            f'<text x="{px:.2f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-size="12.5" font-weight="600" fill="{_THEME["ink"]}">{_esc(_shorten(lbl, 14))}</text>'
            f'<text x="{px:.2f}" y="{pad_t + plot_h + 40}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="11" fill="{_THEME["muted"]}">{p["n_a_greater_b"]}/{p["n_pairs"]}</text>'
        )

    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_outcome_plot(spec: dict[str, Any]) -> str:
    outcomes = spec.get("outcomes", [])
    width = int(spec.get("width", 860))
    row_h = 74
    height = int(spec.get("height") or max(250, 148 + len(outcomes) * row_h))
    title = spec.get("title") or "Prediction outcomes by condition"
    labeled = any(o.get("label_policy") == "labeled" for o in outcomes)
    subtitle = spec.get("subtitle") or (
        "Separate denominators: errors among clean-correct samples vs. flips among all paired inputs."
        if labeled
        else "Unlabeled evaluation: reports prediction flips among all paired inputs only."
    )
    footnote = spec.get("footnote") or "Unsuccessful perturbations (stayed correct) remain included in primary distance analyses."
    parts = _py_svg_header(width, height, title, subtitle)

    strata = (
        [
            ("clean_correct_stayed_correct", "Clean-correct · stayed correct"),
            ("clean_correct_became_incorrect", "Clean-correct · became incorrect"),
            ("clean_incorrect_stayed_incorrect", "Clean-incorrect · stayed incorrect"),
            ("clean_incorrect_became_correct", "Clean-incorrect · became correct"),
        ]
        if labeled
        else [("unchanged", "Prediction unchanged"), ("flipped", "Prediction flipped")]
    )
    lx, ly, legend_rows = 32.0, 90, 1
    for key, lbl in strata:
        item_w = len(lbl) * 6.8 + 42.0
        if lx > 32.0 and lx + item_w > width - 32.0:
            lx = 32.0
            ly += 22
            legend_rows += 1
        col = _THEME["outcome_colors"].get(key, _THEME["muted"])
        parts.append(
            f'<rect x="{lx:.1f}" y="{ly - 10}" width="12" height="12" rx="3" fill="{col}"/>'
            f'<text x="{lx + 18:.1f}" y="{ly}" font-size="12" fill="{_THEME["ink"]}">{_esc(lbl)}</text>'
        )
        lx += item_w

    bar_left, bar_w, start_y = 140, width - 410, 104 + legend_rows * 22
    height = int(spec.get("height") or max(250, start_y + len(outcomes) * row_h + 34))
    parts[0] = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}" '
        f"font-family='{_THEME['font_sans']}'>"
    )
    for idx, o in enumerate(outcomes):
        y = start_y + idx * row_h
        total = max(1, int(o.get("n_pairs", 0)))
        parts.append(
            f'<text x="{bar_left - 14}" y="{y + 20}" text-anchor="end" font-size="14" font-weight="700" fill="{_THEME["ink"]}">{_esc(o["condition"])}</text>'
            f'<text x="{bar_left - 14}" y="{y + 38}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">n = {o["n_pairs"]}</text>'
            f'<rect x="{bar_left}" y="{y + 4}" width="{bar_w}" height="32" rx="6" fill="{_THEME["paper"]}" stroke="{_THEME["line"]}"/>'
        )
        cursor = float(bar_left)
        sc = o.get("strata_counts") or {}
        for key, _lbl in strata:
            cnt = int(sc.get(key, 0))
            if not cnt:
                continue
            seg_w = (cnt / total) * bar_w
            col = _THEME["outcome_colors"].get(key, _THEME["muted"])
            parts.append(f'<rect x="{cursor:.2f}" y="{y + 4}" width="{seg_w:.2f}" height="32" fill="{col}"/>')
            if seg_w >= 34:
                parts.append(
                    f'<text x="{cursor + seg_w / 2:.2f}" y="{y + 24}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" font-weight="600" fill="{_THEME["white"]}">{cnt}</text>'
                )
            cursor += seg_w
        rx = bar_left + bar_w + 16
        flip_pct = f"{o['flip_rate'] * 100:.1f}%" if o.get("flip_rate") is not None else "-"
        parts.append(
            f'<text x="{rx}" y="{y + 16}" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["ink"]}">Flips: {o["n_flips"]}/{o["n_pairs"]} ({flip_pct})</text>'
        )
        if o.get("label_policy") == "labeled" and o.get("n_clean_correct") is not None:
            err_pct = f"{o['error_rate_among_clean_correct'] * 100:.1f}%" if o.get("error_rate_among_clean_correct") is not None else "-"
            parts.append(
                f'<text x="{rx}" y="{y + 34}" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["accent"]}">Errors: {o["n_errors_among_clean_correct"]}/{o["n_clean_correct"]} ({err_pct})</text>'
            )
        else:
            parts.append(
                f'<text x="{rx}" y="{y + 34}" font-size="11.5" fill="{_THEME["muted"]}">Unlabeled (flips only)</text>'
            )
    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_single_pair(spec: dict[str, Any]) -> str:
    layers = spec.get("layers", [])
    metric = spec.get("metric", "l2")
    first = layers[0] if layers else None
    last = layers[-1] if layers else None
    fv = float(first[metric]) if first else 0.0
    lv = float(last[metric]) if last else 0.0
    ratio_txt = (
        f"{lv / fv:.2f}× ({last['name']} / {first['name']})"
        if (first and last and fv > 0)
        else "undefined (zero denominator)"
    )
    preds = spec.get("predictions")
    pred_txt = (
        f"Clean: {preds[0]['label']} ({preds[0]['score'] * 100:.1f}%) → "
        f"Perturbed: {preds[1]['label']} ({preds[1]['score'] * 100:.1f}%)"
        if preds
        else ""
    )
    subtitle = "  ·  ".join(
        part for part in (f"Metric: {_metric_symbol(metric)}", f"Net ratio: {ratio_txt}", pred_txt) if part
    )
    return _py_render_layer_plot(
        {
            "width": spec.get("width", 860),
            "height": spec.get("height", 390),
            "metric": metric,
            "scale": spec.get("scale", "linear"),
            "show_iqr": False,
            "title": spec.get("title") or f"{spec.get('model', 'Model')} · {spec.get('method', 'Paired inputs')}",
            "subtitle": subtitle,
            "footnote": spec.get("footnote")
            or "Full-tensor distances computed prior to preview reduction. Tensor size and activation scale affect raw values.",
            "sites": [{"site_id": l["name"], "label": l["name"]} for l in layers],
            "series": [
                {
                    "condition": spec.get("method", "Perturbed"),
                    "label": spec.get("method", "Perturbed"),
                    "color": _THEME["palette"][0],
                    "points": [
                        {"median": float(l[metric]), "q25": float(l[metric]), "q75": float(l[metric]), "n": 1}
                        for l in layers
                    ],
                }
            ],
        }
    )


def _py_render_concentration(spec: dict[str, Any]) -> str:
    width = int(spec.get("width", 860))
    height = int(spec.get("height", 430))
    series = spec.get("series", [])
    title = spec.get("title") or "Perturbation energy concentration across units"
    subtitle = (
        spec.get("subtitle")
        or "Steeper curves indicate fewer units carry most of the squared ℓ₂ difference; dashed diagonal is uniform."
    )
    footnote = (
        spec.get("footnote")
        or "Computed on full activation tensors before any preview reduction. k80: fewest units carrying 80% of ‖Δ‖₂²."
    )
    pad_l, pad_r, pad_t, pad_b = 74, 34, 112, 64
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    parts = _py_svg_header(width, height, title, subtitle)

    leg_x, leg_y = float(pad_l), 88
    for i, s in enumerate(series):
        col = s.get("color") or _cond_color(s.get("condition", ""), i)
        dash = ' stroke-dasharray="6 3"' if i == 1 else ""
        meta = (
            f" (k80={s['k80']}/{s['n_units']}, Gini={float(s['gini']):.2f})"
            if (not s.get("is_zero") and s.get("k80") is not None)
            else (" (zero diff)" if s.get("is_zero") else "")
        )
        lbl = (s.get("label") or s.get("condition", "")) + meta
        parts.append(
            f'<line x1="{leg_x:.1f}" y1="{leg_y}" x2="{leg_x + 22:.1f}" y2="{leg_y}" stroke="{col}" stroke-width="2.6"{dash}/>'
            f'<text x="{leg_x + 28:.1f}" y="{leg_y + 4}" font-size="12.5" font-weight="600" fill="{_THEME["ink"]}">{_esc(lbl)}</text>'
        )
        leg_x += max(150.0, len(lbl) * 6.9 + 44.0)

    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="6" fill="{_THEME["surface"]}" stroke="{_THEME["line"]}"/>'
    )
    x_of = lambda f: pad_l + f * plot_w
    y_of = lambda f: pad_t + plot_h - f * plot_h
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        py, px = y_of(frac), x_of(frac)
        dash = "none" if frac == 0 else "4 4"
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.2f}" x2="{pad_l + plot_w}" y2="{py:.2f}" stroke="{_THEME["grid"]}" stroke-dasharray="{dash}"/>'
            f'<text x="{pad_l - 10}" y="{py + 4:.2f}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">{int(frac * 100)}%</text>'
            f'<text x="{px:.2f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">{int(frac * 100)}%</text>'
        )
    y80 = y_of(0.8)
    parts.append(
        f'<line x1="{pad_l}" y1="{y80:.2f}" x2="{pad_l + plot_w}" y2="{y80:.2f}" stroke="{_THEME["accent"]}" stroke-opacity="0.35" stroke-dasharray="3 3"/>'
        f'<line x1="{x_of(0):.2f}" y1="{y_of(0):.2f}" x2="{x_of(1):.2f}" y2="{y_of(1):.2f}" stroke="{_THEME["soft"]}" stroke-width="1.3" stroke-dasharray="5 5"/>'
    )
    for si, s in enumerate(series):
        col = s.get("color") or _cond_color(s.get("condition", ""), si)
        dash = ' stroke-dasharray="7 4"' if si == 1 else ""
        xs, ys = s.get("curve_x", []), s.get("curve_y", [])
        if len(xs) >= 2:
            d = " ".join(f'{"M" if i == 0 else "L"}{x_of(x):.2f} {y_of(y):.2f}' for i, (x, y) in enumerate(zip(xs, ys)))
            parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.6"{dash}/>')
        if not s.get("is_zero") and s.get("k80_fraction") is not None:
            parts.append(
                f'<circle cx="{x_of(float(s["k80_fraction"])):.2f}" cy="{y80:.2f}" r="4.8" fill="{_THEME["white"] if si == 1 else col}" stroke="{col}" stroke-width="2"/>'
            )
    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_channel_ranking(spec: dict[str, Any]) -> str:
    items = spec.get("items", [])
    width = int(spec.get("width", 860))
    row_h, start_y = 34, 100
    height = int(spec.get("height") or max(240, start_y + len(items) * row_h + 46))
    title = spec.get("title") or "Top ranked channels by share of ‖Δ‖₂²"
    subtitle = spec.get("subtitle") or ""
    footnote = spec.get("footnote") or "Ranked on full tensors by share of squared ℓ₂ perturbation energy."
    parts = _py_svg_header(width, height, title, subtitle)
    bar_l, bar_w = 148, width - 148 - 235
    max_s = max([1e-9] + [float(x.get("energy_share", 0.0)) for x in items])
    for idx, it in enumerate(items):
        y = start_y + idx * row_h
        sh = float(it.get("energy_share", 0.0))
        fw = max(2.0, (sh / max_s) * bar_w)
        parts.append(
            f'<text x="{bar_l - 12}" y="{y + 17}" text-anchor="end" font-size="12.5" font-weight="600" fill="{_THEME["ink"]}">{_esc(it["label"])}</text>'
            f'<rect x="{bar_l}" y="{y + 3}" width="{bar_w}" height="20" rx="5" fill="{_THEME["paper"]}" stroke="{_THEME["line"]}"/>'
            f'<rect x="{bar_l}" y="{y + 3}" width="{fw:.2f}" height="20" rx="5" fill="{_THEME["palette"][0]}" fill-opacity="{0.45 + 0.55 * (sh / max_s):.2f}"/>'
            f'<text x="{bar_l + bar_w + 12}" y="{y + 17}" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["ink"]}">{sh * 100:.1f}% · {_esc(it.get("detail", ""))}</text>'
        )
    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_switch_rates(spec: dict[str, Any]) -> str:
    width = int(spec.get("width", 860))
    height = int(spec.get("height", 410))
    sites, series = spec.get("sites", []), spec.get("series", [])
    title = spec.get("title") or "ReLU / positive-gate switch rates across layers"
    subtitle = spec.get("subtitle") or "Fraction of activation units flipping between inactive (≤ 0) and active (> 0)."
    footnote = spec.get("footnote") or "Switch rate = turned-on rate + turned-off rate."
    pad_l, pad_r, pad_t, pad_b = 74, 34, 110, 68
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    parts = _py_svg_header(width, height, title, subtitle)
    max_r = max([0.05] + [float(v.get("switch_rate", 0.0)) for s in series for v in s.get("values", [])])
    lo, hi, ticks = _nice_linear_ticks(0.0, min(1.0, max_r * 1.15), 4)
    y_of = lambda v: pad_t + plot_h - ((v - lo) / (hi - lo or 1.0)) * plot_h
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="6" fill="{_THEME["surface"]}" stroke="{_THEME["line"]}"/>'
    )
    for tv in ticks:
        py = y_of(tv)
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.2f}" x2="{pad_l + plot_w}" y2="{py:.2f}" stroke="{_THEME["grid"]}" stroke-dasharray="4 4"/>'
            f'<text x="{pad_l - 10}" y="{py + 4:.2f}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">{tv * 100:.0f}%</text>'
        )
    gw = plot_w / max(1, len(sites))
    nc = max(1, len(series))
    bw = min(34.0, gw * 0.68 / nc)
    for si, site in enumerate(sites):
        cx = pad_l + (si + 0.5) * gw
        tw = nc * bw + (nc - 1) * 4.0
        for ci, s in enumerate(series):
            val = float(s.get("values", [{}])[si].get("switch_rate", 0.0))
            col = s.get("color") or _cond_color(s.get("condition", ""), ci)
            bx = cx - tw / 2 + ci * (bw + 4.0)
            by = y_of(val)
            parts.append(
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="{max(0.0, pad_t + plot_h - by):.2f}" rx="4" fill="{col}"/>'
                f'<text x="{bx + bw / 2:.2f}" y="{max(pad_t + 12, by - 5):.2f}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="10.5" fill="{_THEME["ink"]}">{val * 100:.1f}%</text>'
            )
        parts.append(
            f'<text x="{cx:.2f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-size="12.5" font-weight="600" fill="{_THEME["ink"]}">{_esc(_shorten(site.get("label") or site.get("site_id", ""), 13))}</text>'
        )
    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_spatial_map(spec: dict[str, Any]) -> str:
    panels = spec.get("panels", [])
    width, height = int(spec.get("width", 860)), int(spec.get("height", 390))
    title = spec.get("title") or "Spatial perturbation difference map"
    subtitle = spec.get("subtitle") or "Shared color scale across conditions on full-resolution feature coordinates."
    footnote = spec.get("footnote") or "Black outline marks the peak spatial position in each panel."
    parts = _py_svg_header(width, height, title, subtitle)
    all_vals = [float(v) for p in panels for row in p.get("grid", []) for v in row]
    max_v = max([1e-12] + all_vals)
    n = max(1, len(panels))
    gap, top_y = 36.0, 98.0
    ms = min(220.0, (width - 64.0 - gap * (n - 1)) / n, height - top_y - 76.0)
    sx = (width - (n * ms + (n - 1) * gap)) / 2.0
    for pi, p in enumerate(panels):
        grid = p.get("grid", [])
        rows, cols = len(grid), (len(grid[0]) if grid else 0)
        ox, oy = sx + pi * (ms + gap), top_y + 20.0
        cw, ch = ms / max(1, cols), ms / max(1, rows)
        parts.append(
            f'<text x="{ox + ms / 2:.1f}" y="{top_y + 8:.1f}" text-anchor="middle" font-size="13.5" font-weight="700" fill="{_THEME["ink"]}">{_esc(p["label"])}</text>'
        )
        pr = pc = 0
        pv = -1.0
        for r in range(rows):
            for c in range(cols):
                val = float(grid[r][c])
                if val > pv:
                    pv, pr, pc = val, r, c
                t = max(0.0, min(1.0, val / max_v))
                rgb = ",".join(str(round(a + (b - a) * t)) for a, b in zip((255, 241, 232), (206, 53, 19)))
                parts.append(
                    f'<rect x="{ox + c * cw + 0.5:.2f}" y="{oy + r * ch + 0.5:.2f}" width="{max(1.0, cw - 1.0):.2f}" height="{max(1.0, ch - 1.0):.2f}" fill="rgb({rgb})"/>'
                )
        parts.append(
            f'<text x="{ox + ms / 2:.1f}" y="{oy + ms + 18:.1f}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="11" fill="{_THEME["muted"]}">peak [{pr + 1},{pc + 1}] = {pv:.3f}</text>'
        )
    parts.append(f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>')
    return "".join(parts)


def _py_render_cut_conservation(spec: dict[str, Any]) -> str:
    cuts = spec.get("cuts", [])
    width, height = int(spec.get("width", 860)), int(spec.get("height", 390))
    td = float(spec.get("logit_delta", 0.0))
    title = spec.get("title") or "Graph-cut attribution conservation check"
    subtitle = (
        spec.get("subtitle")
        or f"Target logit change Δz = {td:+.4f} · max |error| = {float(spec.get('max_abs_error', 0.0)):.1e}"
    )
    footnote = spec.get("footnote") or "Every bar sums signed edge contributions crossing a complete s-t cut."
    pad_l, pad_r, pad_t, pad_b = 74, 34, 96, 72
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    parts = _py_svg_header(width, height, title, subtitle)
    vals = [0.0, td] + [float(c.get("sum_contribution", 0.0)) for c in cuts]
    lo, hi, ticks = _nice_linear_ticks(min(vals), max(vals) or 1.0, 4)
    y_of = lambda v: pad_t + plot_h - ((v - lo) / (hi - lo or 1.0)) * plot_h
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="6" fill="{_THEME["surface"]}" stroke="{_THEME["line"]}"/>'
    )
    for tv in ticks:
        py = y_of(tv)
        parts.append(
            f'<line x1="{pad_l}" y1="{py:.2f}" x2="{pad_l + plot_w}" y2="{py:.2f}" stroke="{_THEME["grid"]}" stroke-dasharray="4 4"/>'
            f'<text x="{pad_l - 10}" y="{py + 4:.2f}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11.5" fill="{_THEME["muted"]}">{_esc(_fmt_num(tv, 3))}</text>'
        )
    y0, yt = y_of(0.0), y_of(td)
    sw = plot_w / max(1, len(cuts))
    bw = min(34.0, sw * 0.62)
    for i, c in enumerate(cuts):
        cx = pad_l + (i + 0.5) * sw
        v = float(c.get("sum_contribution", 0.0))
        yv = y_of(v)
        col = _THEME["palette"][2] if c.get("n_edges", 1) > 1 else _THEME["palette"][0]
        parts.append(
            f'<rect x="{cx - bw / 2:.2f}" y="{min(yv, y0):.2f}" width="{bw:.2f}" height="{max(2.0, abs(yv - y0)):.2f}" rx="4" fill="{col}" fill-opacity="0.78"/>'
            f'<text x="{cx:.2f}" y="{pad_t + plot_h + 20}" text-anchor="middle" font-size="11" font-weight="600" fill="{_THEME["ink"]}">{_esc(_shorten(c["prefix_last_node"], 10))}</text>'
            f'<text x="{cx:.2f}" y="{pad_t + plot_h + 36}" text-anchor="middle" font-family=\'{_THEME["font_mono"]}\' font-size="10" fill="{_THEME["muted"]}">{c.get("n_edges", 1)}e</text>'
        )
    parts.append(
        f'<line x1="{pad_l}" y1="{yt:.2f}" x2="{pad_l + plot_w}" y2="{yt:.2f}" stroke="{_THEME["ink"]}" stroke-width="1.8" stroke-dasharray="6 4"/>'
        f'<text x="{pad_l + plot_w - 6}" y="{yt - 6:.2f}" text-anchor="end" font-family=\'{_THEME["font_mono"]}\' font-size="11" font-weight="600" fill="{_THEME["ink"]}">Δz = {td:+.4f}</text>'
        f'<text x="32" y="{height - 14}" font-size="11.5" fill="{_THEME["soft"]}">{_esc(footnote)}</text></svg>'
    )
    return "".join(parts)


def _render_svg_python(spec: dict[str, Any]) -> str:
    kind = spec.get("kind", "layers")
    if kind == "layers":
        return _py_render_layer_plot(spec)
    if kind == "paired_diff":
        return _py_render_paired_diff_plot(spec)
    if kind == "outcomes":
        return _py_render_outcome_plot(spec)
    if kind == "single_pair":
        return _py_render_single_pair(spec)
    if kind == "concentration":
        return _py_render_concentration(spec)
    if kind == "channel_ranking":
        return _py_render_channel_ranking(spec)
    if kind == "switch_rates":
        return _py_render_switch_rates(spec)
    if kind == "spatial_map":
        return _py_render_spatial_map(spec)
    if kind == "cut_conservation":
        return _py_render_cut_conservation(spec)
    raise ValueError(f"Unknown figure kind: {kind!r}")


def render_svg(spec: dict[str, Any], *, engine: str = "auto") -> tuple[str, str]:
    """Render a figure specification to vector SVG using shared ``charts.js`` (or Python fallback).

    Returns ``(svg_text, engine_used)``.
    """
    if engine not in ("auto", "js", "python"):
        raise ValueError(f"engine must be 'auto', 'js', or 'python', got {engine!r}.")
    if engine == "js" or (engine == "auto" and _node_executable() is not None):
        return _render_via_node("renderFigure", spec), "js"
    return _render_svg_python(spec), "python"


# ---------------------------------------------------------------------------
# Public Figure and StudyReport classes with Jupyter rich-display hooks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Figure:
    """Reproducible static vector figure with notebook display and offline HTML export."""

    spec: dict[str, Any]
    svg: str
    engine: str

    def to_svg(self) -> str:
        return self.svg

    def to_html(self) -> str:
        """Wrap this vector figure in a self-contained offline HTML page with SVG download."""
        title = str(self.spec.get("title") or "LayerScope Figure")
        safe_svg_js = json.dumps(self.svg).replace("</", "<\\/")
        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>{_esc(title)}</title>"
            "<style>"
            "body{margin:0;background:#faf8f3;color:#28241e;font:15px/1.5 'DM Sans',Arial,sans-serif;padding:28px}"
            ".card{max-width:960px;margin:0 auto;background:#fffefa;border:1px solid #ded9cd;border-radius:16px;padding:20px 24px}"
            ".bar{display:flex;justify-content:flex-end;margin-bottom:10px}"
            "button{font:600 13px 'DM Sans',Arial,sans-serif;padding:7px 12px;border-radius:8px;border:1px solid #d5cdc0;background:#fff;cursor:pointer}"
            "button:hover{background:#f4ecdf}svg{width:100%;height:auto;display:block}"
            "</style></head><body><div class='card'>"
            "<div class='bar'><button id='dl'>Download SVG</button></div>"
            f"{self.svg}</div><script>"
            f"document.getElementById('dl').onclick=()=>{{const b=new Blob([{safe_svg_js}],{{type:'image/svg+xml'}});"
            "const u=URL.createObjectURL(b);const a=document.createElement('a');a.href=u;a.download='layerscope-figure.svg';a.click();"
            "setTimeout(()=>URL.revokeObjectURL(u),3000);};"
            "</script></body></html>"
        )

    def save(self, path: str | Path) -> Path:
        """Save as ``.svg`` (native vector), ``.html`` (offline HTML), ``.json`` (spec), or ``.pdf`` (if converter available)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()
        if suffix == ".svg":
            out.write_text(self.svg, encoding="utf-8")
            return out
        if suffix in (".html", ".htm"):
            out.write_text(self.to_html(), encoding="utf-8")
            return out
        if suffix == ".json":
            out.write_text(json.dumps(self.spec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            return out
        if suffix == ".pdf":
            rsvg = shutil.which("rsvg-convert")
            if rsvg is not None:
                subprocess.run(
                    [rsvg, "-f", "pdf", "-o", str(out)],
                    input=self.svg.encode("utf-8"),
                    check=True,
                )
                return out
            try:
                import cairosvg  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "PDF export requires either 'rsvg-convert' (librsvg) or 'cairosvg'. "
                    "Save as '.svg' directly or install cairosvg."
                ) from exc
            cairosvg.svg2pdf(bytestring=self.svg.encode("utf-8"), write_to=str(out))
            return out
        raise ValueError(f"Unsupported output extension {suffix!r}; use '.svg', '.html', '.json', or '.pdf'.")

    def _repr_svg_(self) -> str:
        """Jupyter/IPython rich vector display."""
        return self.svg


@dataclass(frozen=True)
class StudyReport:
    """Self-contained interactive offline HTML report built with shared ``charts.js``."""

    bundle: dict[str, Any]
    html: str

    def to_html(self) -> str:
        return self.html

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.html, encoding="utf-8")
        return out

    def _repr_html_(self) -> str:
        """Jupyter/IPython isolated interactive HTML display."""
        escaped = html_escape(self.html, quote=True)
        return (
            f'<iframe srcdoc="{escaped}" style="width:100%;height:760px;'
            f'border:1px solid #ded9cd;border-radius:12px;background:#faf8f3;" '
            f'sandbox="allow-scripts allow-downloads"></iframe>'
        )


# ---------------------------------------------------------------------------
# High-level study & single-pair figure builders (no model required!)
# ---------------------------------------------------------------------------

def _ordered_sites(study: StudyResult, site_labels: Mapping[str, str] | None = None) -> list[dict[str, str]]:
    seen: dict[str, int] = {}
    for r in study.rows:
        seen[r.site_id] = r.execution_order
    ordered = sorted(seen.keys(), key=lambda s: (seen[s], s))
    return [
        {"site_id": s, "label": site_labels.get(s, s) if site_labels else s}
        for s in ordered
    ]


def _available_conditions(study: StudyResult) -> list[str]:
    conds: list[str] = []
    for r in study.rows:
        if r.condition not in conds:
            conds.append(r.condition)
    return conds


def _filter_rows_by_stratum(
    study: StudyResult,
    *,
    stratum: str | None,
    stratum_condition: str | None,
) -> list[Any]:
    if stratum is None or stratum == "all":
        return list(study.rows)
    ref_cond = stratum_condition or _available_conditions(study)[0]
    allowed_ids = {
        r.sample_id
        for r in study.rows
        if r.condition == ref_cond and r.outcome_stratum == stratum
    }
    if not allowed_ids:
        raise ValueError(f"No samples matched stratum={stratum!r} for condition={ref_cond!r}.")
    return [r for r in study.rows if r.sample_id in allowed_ids]


def plot_layers(
    study: StudyResult,
    *,
    metric: str = "linf",
    conditions: Sequence[str] | None = None,
    scale: str = "linear",
    show_iqr: bool = True,
    replicate_agg: str = "median",
    stratum: str | None = None,
    stratum_condition: str | None = None,
    site_labels: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    width: int = 860,
    height: int = 430,
    engine: str = "auto",
) -> Figure:
    """Plot layer-wise perturbation distance medians and IQR bands across conditions."""
    if metric not in ("l2", "linf", "rms"):
        raise ValueError(f"Unknown metric {metric!r}; expected 'l2', 'linf', or 'rms'.")
    if scale not in ("linear", "log"):
        raise ValueError(f"scale must be 'linear' or 'log', got {scale!r}.")

    avail = _available_conditions(study)
    chosen = list(conditions) if conditions is not None else avail
    missing = [c for c in chosen if c not in avail]
    if missing:
        raise ValueError(f"Unknown conditions {missing}; available: {avail}.")

    rows = _filter_rows_by_stratum(
        study,
        stratum=stratum,
        stratum_condition=stratum_condition or (chosen[0] if chosen else None),
    )
    sites = _ordered_sites(study, site_labels)
    dists = summarize_site_distributions(rows, metric=metric, replicate_agg=replicate_agg)

    series = []
    for cond in chosen:
        pts = []
        for s in sites:
            d = dists.get((cond, s["site_id"]), {"median": 0.0, "q25": 0.0, "q75": 0.0, "n": 0})
            pts.append(
                {
                    "median": float(d["median"]),
                    "q25": float(d["q25"]),
                    "q75": float(d["q75"]),
                    "n": int(d["n"]),
                }
            )
        series.append({"condition": cond, "label": cond, "points": pts})

    paired_counts: list[str] | None = None
    if len(chosen) == 2:
        comps = paired_comparison(
            rows,
            chosen[0],
            chosen[1],
            metric=metric,
            replicate_agg=replicate_agg,
        )
        by_site = {c.site_id: c for c in comps}
        paired_counts = [
            f"{by_site[s['site_id']].n_a_greater_b}/{by_site[s['site_id']].n_pairs}"
            for s in sites
            if s["site_id"] in by_site
        ]

    model_name = (study.manifest.get("model") or {}).get("name") or "Model"
    n_shown = series[0]["points"][0]["n"] if (series and series[0]["points"]) else 0
    stratum_txt = f" · stratum: {_STRATUM_LABELS.get(stratum, stratum)}" if stratum and stratum != "all" else ""
    resolved_title = title or f"Layer-wise {_metric_symbol(metric)} distance ({' vs. '.join(chosen)})"
    resolved_subtitle = subtitle or f"{model_name} · n = {n_shown} paired samples{stratum_txt}"
    footnote = (
        f"Lines: per-site medians; bands: IQR (Q25–Q75). Bottom row: images with {chosen[0]} > {chosen[1]}."
        if paired_counts
        else "Lines: per-site medians; bands: IQR (Q25–Q75)."
    )

    spec: dict[str, Any] = {
        "kind": "layers",
        "width": width,
        "height": height,
        "metric": metric,
        "scale": scale,
        "show_iqr": show_iqr,
        "title": resolved_title,
        "subtitle": resolved_subtitle,
        "footnote": footnote,
        "sites": sites,
        "series": series,
        "paired_counts": paired_counts,
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_paired_diff(
    study: StudyResult,
    condition_a: str,
    condition_b: str,
    *,
    metric: str = "linf",
    replicate_agg: str = "median",
    n_bootstrap: int = 0,
    ci: float = 0.95,
    seed: int | None = None,
    stratum: str | None = None,
    stratum_condition: str | None = None,
    site_labels: Mapping[str, str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    width: int = 860,
    height: int = 420,
    engine: str = "auto",
) -> Figure:
    """Plot per-image paired differences (``condition_a - condition_b``) across sites."""
    comps = study.paired_summary(
        condition_a,
        condition_b,
        metric=metric,
        replicate_agg=replicate_agg,
        n_bootstrap=n_bootstrap,
        ci=ci,
        seed=seed,
        stratum=None if stratum == "all" else stratum,
        stratum_condition=stratum_condition,
    )
    points = []
    for c in comps:
        points.append(
            {
                "site_id": c.site_id,
                "label": site_labels.get(c.site_id, c.site_id) if site_labels else c.site_id,
                "n_pairs": c.n_pairs,
                "n_a_greater_b": c.n_a_greater_b,
                "n_equal": c.n_equal,
                "n_b_greater_a": c.n_b_greater_a,
                "diff_median": c.diff_median,
                "diff_q25": c.diff_q25,
                "diff_q75": c.diff_q75,
                "diff_ci": (
                    {
                        "low": c.diff_ci.low,
                        "high": c.diff_ci.high,
                        "level": c.diff_ci.level,
                        "n_bootstrap": c.diff_ci.n_bootstrap,
                    }
                    if c.diff_ci is not None
                    else None
                ),
            }
        )

    model_name = (study.manifest.get("model") or {}).get("name") or "Model"
    stratum_txt = f" · stratum: {_STRATUM_LABELS.get(stratum, stratum)}" if stratum and stratum != "all" else ""
    ci_txt = f" · {int(round(ci * 100))}% paired bootstrap CI (B={n_bootstrap})" if n_bootstrap > 0 else ""
    spec: dict[str, Any] = {
        "kind": "paired_diff",
        "width": width,
        "height": height,
        "metric": metric,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "title": title or f"Paired {_metric_symbol(metric)} difference ({condition_a} − {condition_b})",
        "subtitle": subtitle or f"{model_name} · n = {points[0]['n_pairs'] if points else 0} paired samples{stratum_txt}{ci_txt}",
        "points": points,
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_outcomes(
    study: StudyResult,
    *,
    conditions: Sequence[str] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    width: int = 860,
    height: int | None = None,
    engine: str = "auto",
) -> Figure:
    """Plot prediction outcomes per condition with separate flip and clean-correct error denominators."""
    out_map = study.outcomes()
    chosen = list(conditions) if conditions is not None else list(out_map.keys())
    items = []
    for cond in chosen:
        if cond not in out_map:
            raise ValueError(f"Unknown condition {cond!r}; available: {list(out_map.keys())}.")
        o = out_map[cond]
        items.append(
            {
                "condition": o.condition,
                "label_policy": o.label_policy,
                "n_pairs": o.n_pairs,
                "n_flips": o.n_flips,
                "flip_rate": o.flip_rate,
                "n_clean_correct": o.n_clean_correct,
                "n_clean_incorrect": o.n_clean_incorrect,
                "n_errors_among_clean_correct": o.n_errors_among_clean_correct,
                "error_rate_among_clean_correct": o.error_rate_among_clean_correct,
                "n_stayed_correct_among_clean_correct": o.n_stayed_correct_among_clean_correct,
                "strata_counts": o.strata_counts,
            }
        )
    spec: dict[str, Any] = {
        "kind": "outcomes",
        "width": width,
        "title": title or "Prediction outcomes by condition",
        "subtitle": subtitle,
        "outcomes": items,
    }
    if height is not None:
        spec["height"] = height
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_single_pair(
    run: ComparisonRun | Mapping[str, Any] | str | Path,
    *,
    metric: str = "l2",
    scale: str = "linear",
    title: str | None = None,
    width: int = 860,
    height: int = 390,
    engine: str = "auto",
) -> Figure:
    """Render a static vector figure from a ``ComparisonRun`` or saved v1 ``run.json``."""
    if metric not in ("l2", "linf", "rms"):
        raise ValueError(f"Unknown metric {metric!r}; expected 'l2', 'linf', or 'rms'.")
    if isinstance(run, (str, Path)):
        payload = json.loads(Path(run).read_text(encoding="utf-8"))
    elif isinstance(run, Mapping):
        payload = dict(run)
    else:
        payload = {
            "model": run.model,
            "method": run.method,
            "predictions": [p.to_v1_dict() for p in run.predictions] if run.predictions else None,
            "layers": [
                {"name": l.site_id, "shape": list(l.shape), "l2": l.l2, "linf": l.linf, "rms": l.rms}
                for l in run.layers
            ],
        }

    layers_out = []
    for layer in payload.get("layers", []):
        val = layer.get(metric)
        if val is None and metric == "rms":
            numel = math.prod(layer["shape"])
            val = float(layer["l2"]) / math.sqrt(numel)
        layers_out.append(
            {
                "name": layer["name"],
                "l2": float(layer["l2"]),
                "linf": float(layer["linf"]),
                "rms": float(val if metric == "rms" else float(layer["l2"]) / math.sqrt(math.prod(layer["shape"]))),
            }
        )

    spec: dict[str, Any] = {
        "kind": "single_pair",
        "width": width,
        "height": height,
        "metric": metric,
        "scale": scale,
        "model": payload.get("model", "Model"),
        "method": payload.get("method", "Paired inputs"),
        "title": title,
        "predictions": payload.get("predictions"),
        "layers": layers_out,
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def build_study_report(
    study: StudyResult,
    *,
    default_metric: str = "linf",
    default_scale: str = "linear",
    default_pair: tuple[str, str] | None = None,
    site_labels: Mapping[str, str] | None = None,
    replicate_agg: str = "median",
    n_bootstrap: int = 0,
    seed: int | None = None,
    title: str | None = None,
    engine: str = "auto",
) -> StudyReport:
    """Build a self-contained interactive offline HTML report from saved study measurements."""
    conditions = _available_conditions(study)
    sites = _ordered_sites(study, site_labels)
    primary_cond = default_pair[0] if default_pair else conditions[0]

    # Discover all non-empty strata on the primary condition
    observed_strata: list[str] = []
    for r in study.rows:
        if r.condition == primary_cond and r.outcome_stratum not in observed_strata:
            observed_strata.append(r.outcome_stratum)
    strata_entries = [{"key": "all", "label": _STRATUM_LABELS["all"]}] + [
        {"key": s, "label": f"{_STRATUM_LABELS.get(s, s)} ({primary_cond})"}
        for s in observed_strata
        if s != "no_predictions"
    ]

    distributions: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {}
    paired_tables: dict[str, list[dict[str, Any]]] = {}

    for st in strata_entries:
        st_key = st["key"]
        st_rows = _filter_rows_by_stratum(
            study,
            stratum=None if st_key == "all" else st_key,
            stratum_condition=primary_cond,
        )
        for metric in ("linf", "l2", "rms"):
            dist_raw = summarize_site_distributions(
                st_rows, metric=metric, replicate_agg=replicate_agg
            )
            nested: dict[str, dict[str, dict[str, float | int]]] = defaultdict(dict)
            for (cond, site_id), stats in dist_raw.items():
                nested[cond][site_id] = stats
            distributions[f"{metric}|{st_key}"] = dict(nested)

            for i in range(len(conditions)):
                for j in range(i + 1, len(conditions)):
                    ca, cb = conditions[i], conditions[j]
                    comps = paired_comparison(
                        st_rows,
                        ca,
                        cb,
                        metric=metric,
                        replicate_agg=replicate_agg,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                    )
                    paired_tables[f"{metric}|{st_key}|{ca}|{cb}"] = [
                        {
                            "site_id": c.site_id,
                            "label": site_labels.get(c.site_id, c.site_id) if site_labels else c.site_id,
                            "n_pairs": c.n_pairs,
                            "median_a": c.median_a,
                            "q25_a": c.q25_a,
                            "q75_a": c.q75_a,
                            "median_b": c.median_b,
                            "q25_b": c.q25_b,
                            "q75_b": c.q75_b,
                            "n_a_greater_b": c.n_a_greater_b,
                            "n_equal": c.n_equal,
                            "n_b_greater_a": c.n_b_greater_a,
                            "diff_median": c.diff_median,
                            "diff_q25": c.diff_q25,
                            "diff_q75": c.diff_q75,
                            "diff_ci": (
                                {
                                    "low": c.diff_ci.low,
                                    "high": c.diff_ci.high,
                                    "level": c.diff_ci.level,
                                    "n_bootstrap": c.diff_ci.n_bootstrap,
                                }
                                if c.diff_ci is not None
                                else None
                            ),
                        }
                        for c in comps
                    ]

    outcomes_list = [
        {
            "condition": o.condition,
            "label_policy": o.label_policy,
            "n_pairs": o.n_pairs,
            "n_flips": o.n_flips,
            "flip_rate": o.flip_rate,
            "n_clean_correct": o.n_clean_correct,
            "n_clean_incorrect": o.n_clean_incorrect,
            "n_errors_among_clean_correct": o.n_errors_among_clean_correct,
            "error_rate_among_clean_correct": o.error_rate_among_clean_correct,
            "n_stayed_correct_among_clean_correct": o.n_stayed_correct_among_clean_correct,
            "strata_counts": o.strata_counts,
        }
        for o in summarize_outcomes(study.rows).values()
    ]

    ratios = study.ratios()
    model_name = (study.manifest.get("model") or {}).get("name") or "Model"
    sample_ids = {r.sample_id for r in study.rows}
    bundle: dict[str, Any] = {
        "title": title or f"{model_name} · LayerScope Study Report",
        "model_name": model_name,
        "sample_count": len(sample_ids),
        "label_policy": study.manifest.get("label_policy")
        or (outcomes_list[0]["label_policy"] if outcomes_list else "unlabeled"),
        "input_space": study.manifest.get("input_space")
        or (study.rows[0].input_space if study.rows else "input"),
        "created_at": study.manifest.get("created_at", ""),
        "default_metric": default_metric,
        "default_scale": default_scale,
        "default_pair": list(default_pair) if default_pair else conditions[:2],
        "conditions": conditions,
        "sites": sites,
        "strata": strata_entries,
        "distributions": distributions,
        "paired_tables": paired_tables,
        "outcomes": outcomes_list,
        "ratios": ratios,
        "manifest": study.manifest,
    }

    if engine == "js" or (engine == "auto" and _node_executable() is not None):
        html = _render_via_node("buildOfflineStudyHtml", bundle, pass_charts_src=True)
    else:
        # Pure-Python fallback still embeds the exact shared charts.js renderer for browser execution.
        charts_src = load_shared_charts_js().replace("</script>", "<\\/script>")
        safe_json = json.dumps(bundle, allow_nan=False).replace("</", "<\\/")
        html = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>{_esc(bundle['title'])}</title></head><body>"
            f"<script>{charts_src}</script>"
            "<script>"
            f"document.open();document.write(window.LayerScopeCharts.buildOfflineStudyHtml({safe_json}, "
            "document.scripts[0].textContent));document.close();"
            "</script></body></html>"
        )
    return StudyReport(bundle=bundle, html=html)


def plot_concentration(
    neuron_study: Any,
    site_id: str,
    *,
    conditions: Sequence[str] | None = None,
    level: str = "unit",
    title: str | None = None,
    width: int = 860,
    height: int = 430,
    engine: str = "auto",
) -> Figure:
    """Plot unit- or channel-level concentration curves across conditions at one site."""
    if level not in ("unit", "channel"):
        raise ValueError(f"level must be 'unit' or 'channel', got {level!r}.")
    chosen = list(conditions) if conditions is not None else list(neuron_study.conditions)
    series = []
    for cond in chosen:
        summary = neuron_study.site_summary(cond, site_id)
        conc = summary.unit_concentration if level == "unit" else summary.channel_concentration
        if conc is None:
            raise ValueError(f"Site {site_id!r} has no channel-level concentration (1D shape {summary.shape}).")
        series.append(
            {
                "condition": cond,
                "label": cond,
                "n_units": conc.n_units,
                "is_zero": conc.is_zero,
                "k80": conc.k80,
                "k80_fraction": conc.k80_fraction,
                "effective_units": conc.effective_units,
                "gini": conc.gini,
                "curve_x": conc.curve_x,
                "curve_y": conc.curve_y,
            }
        )
    first_sum = neuron_study.site_summary(chosen[0], site_id)
    spec: dict[str, Any] = {
        "kind": "concentration",
        "width": width,
        "height": height,
        "level": level,
        "title": title or f"Concentration curve · {site_id} ({level}s)",
        "subtitle": f"{neuron_study.model_name} · shape {' × '.join(map(str, first_sum.shape))} · n = {first_sum.n_samples} samples",
        "series": series,
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_channel_ranking(
    neuron_study: Any,
    site_id: str,
    *,
    condition: str | None = None,
    top_k: int = 10,
    title: str | None = None,
    width: int = 860,
    height: int | None = None,
    engine: str = "auto",
) -> Figure:
    """Plot top-K channels (or scalar units for 1D layers) ranked by share of squared ℓ₂ difference."""
    cond = condition or neuron_study.conditions[0]
    summary = neuron_study.site_summary(cond, site_id)
    if summary.top_channels:
        items = [
            {
                "label": f"Channel {c.channel_index + 1}",
                "energy_share": c.energy_share,
                "detail": f"ℓ₂ {c.mean_l2:.2f} · sw {c.switch_rate * 100:.1f}%",
            }
            for c in summary.top_channels[:top_k]
        ]
        kind_label = "channels"
    else:
        items = [
            {
                "label": f"Unit {u.flat_index + 1}",
                "energy_share": u.energy_share,
                "detail": f"|Δ| {u.mean_abs_delta:.2f} · sw {u.switch_rate * 100:.1f}%",
            }
            for u in summary.top_units[:top_k]
        ]
        kind_label = "units"

    spec: dict[str, Any] = {
        "kind": "channel_ranking",
        "width": width,
        "title": title or f"Top {len(items)} {kind_label} · {site_id} ({cond})",
        "subtitle": f"{neuron_study.model_name} · shape {' × '.join(map(str, summary.shape))} · n = {summary.n_samples} samples",
        "items": items,
    }
    if height is not None:
        spec["height"] = height
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_switch_rates(
    neuron_study: Any,
    *,
    conditions: Sequence[str] | None = None,
    site_labels: Mapping[str, str] | None = None,
    nonnegative_only: bool = False,
    title: str | None = None,
    width: int = 860,
    height: int = 410,
    engine: str = "auto",
) -> Figure:
    """Plot layer-by-layer ReLU / positive-gate switch rates across conditions."""
    chosen = list(conditions) if conditions is not None else list(neuron_study.conditions)
    site_ids = [
        s
        for s in neuron_study.sites
        if (not nonnegative_only) or neuron_study.site_summary(chosen[0], s).switch_rates.is_nonnegative
    ]
    sites = [{"site_id": s, "label": site_labels.get(s, s) if site_labels else s} for s in site_ids]
    series = []
    for cond in chosen:
        vals = []
        for s in site_ids:
            sw = neuron_study.site_summary(cond, s).switch_rates
            vals.append(
                {
                    "switch_rate": sw.switch_rate,
                    "turned_on_rate": sw.turned_on_rate,
                    "turned_off_rate": sw.turned_off_rate,
                }
            )
        series.append({"condition": cond, "label": cond, "values": vals})

    n_samples = neuron_study.site_summary(chosen[0], site_ids[0]).n_samples if site_ids else 0
    spec: dict[str, Any] = {
        "kind": "switch_rates",
        "width": width,
        "height": height,
        "title": title or f"Gate switch rates across layers ({' vs. '.join(chosen)})",
        "subtitle": f"{neuron_study.model_name} · n = {n_samples} samples · fraction of units flipping 0 ↔ >0",
        "sites": sites,
        "series": series,
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_spatial_map(
    neuron_study: Any,
    site_id: str,
    *,
    conditions: Sequence[str] | None = None,
    map_kind: str = "l2",
    title: str | None = None,
    width: int = 860,
    height: int = 390,
    engine: str = "auto",
) -> Figure:
    """Plot full-resolution [H, W] spatial difference maps across conditions for a 3D CHW site."""
    field_map = {
        "l2": "l2_map",
        "linf": "linf_map",
        "mean_abs": "mean_abs_map",
        "switch_rate": "switch_rate_map",
    }
    if map_kind not in field_map:
        raise ValueError(f"map_kind must be one of {sorted(field_map)}, got {map_kind!r}.")
    chosen = list(conditions) if conditions is not None else list(neuron_study.conditions)
    panels = []
    for cond in chosen:
        summary = neuron_study.site_summary(cond, site_id)
        if summary.spatial_map is None:
            raise ValueError(f"Site {site_id!r} has shape {summary.shape}; spatial maps require 3D CHW tensors.")
        panels.append(
            {
                "condition": cond,
                "label": f"{cond} ({summary.spatial_map.height}×{summary.spatial_map.width})",
                "grid": getattr(summary.spatial_map, field_map[map_kind]),
            }
        )
    spec: dict[str, Any] = {
        "kind": "spatial_map",
        "width": width,
        "height": height,
        "title": title or f"Spatial {map_kind} map · {site_id}",
        "subtitle": f"{neuron_study.model_name} · full-resolution feature coordinates · shared color scale",
        "panels": panels,
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def plot_cut_conservation(
    attribution: Any,
    *,
    title: str | None = None,
    width: int = 860,
    height: int = 390,
    engine: str = "auto",
) -> Figure:
    """Plot signed edge contribution sums across every complete graph cut vs measured ``Δz``."""
    spec: dict[str, Any] = {
        "kind": "cut_conservation",
        "width": width,
        "height": height,
        "logit_delta": attribution.logit_delta,
        "max_abs_error": attribution.max_cut_abs_error,
        "title": title or f"Cut conservation · {attribution.model_name} (class {attribution.target_label})",
        "subtitle": (
            f"Δz = {attribution.logit_delta:+.4f} · {len(attribution.cut_checks)} complete cuts · "
            f"conserved={attribution.all_cuts_conserved} (max |err| = {attribution.max_cut_abs_error:.2e})"
        ),
        "cuts": [
            {
                "cut_index": c.cut_index,
                "prefix_last_node": c.prefix_last_node,
                "n_edges": len(c.cut_edges),
                "sum_contribution": c.sum_contribution,
                "abs_error": c.abs_error,
            }
            for c in attribution.cut_checks
        ],
    }
    svg, used = render_svg(spec, engine=engine)
    return Figure(spec=spec, svg=svg, engine=used)


def _cli() -> None:
    """Regenerate static vector figures and offline HTML report solely from saved CSV measurements."""
    from .evaluate import StudyResult

    parser = argparse.ArgumentParser(
        description="Reproduce LayerScope vector figures and offline HTML from saved CSV measurements."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to saved measurements.csv.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to manifest.json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for figures and HTML.")
    parser.add_argument("--metric", choices=("linf", "l2", "rms"), default="linf")
    parser.add_argument("--scale", choices=("linear", "log"), default="linear")
    parser.add_argument("--conditions", nargs="+", default=None, help="Conditions to include (default: all).")
    parser.add_argument("--bootstrap", type=int, default=0, help="Paired bootstrap resamples for diff CI.")
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()

    study = StudyResult.from_csv(args.csv, manifest_path=args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    conds = args.conditions or _available_conditions(study)

    layers_fig = plot_layers(study, metric=args.metric, conditions=conds, scale=args.scale)
    layers_path = layers_fig.save(args.out_dir / f"layers_{args.metric}.svg")
    print("Saved", layers_path)

    if len(conds) >= 2:
        diff_fig = plot_paired_diff(
            study, conds[0], conds[1], metric=args.metric, n_bootstrap=args.bootstrap, seed=args.seed
        )
        diff_path = diff_fig.save(args.out_dir / f"paired_diff_{args.metric}.svg")
        print("Saved", diff_path)

    out_fig = plot_outcomes(study, conditions=conds)
    out_path = out_fig.save(args.out_dir / "outcomes.svg")
    print("Saved", out_path)

    report = build_study_report(
        study,
        default_metric=args.metric,
        default_scale=args.scale,
        default_pair=(conds[0], conds[1]) if len(conds) >= 2 else None,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    html_path = report.save(args.out_dir / "study_report.html")
    print("Saved", html_path)


if __name__ == "__main__":
    _cli()
