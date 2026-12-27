"""Generate publication-grade vector PDF (and PNG preview) figures for the LayerScope paper.

Reads:
  - ``paper/figures/ui_layers.png`` and ``paper/figures/ui_trace.png`` (Figure 1: workbench)
  - ``paper/results/summary.json`` (Figure 2 & Figure 3a)
  - ``paper/results/conservation_audit.csv`` + ``paper/results/vit_quadrature_audit.json`` (Figure 3b)

Writes vector PDFs + PNG previews under ``paper/figures/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PAPER_DIR / "results"
FIGURES_DIR = PAPER_DIR / "figures"

# LayerScope publication palette
C_PGD = "#C84B28"
C_RND = "#4A6572"
C_STAY = "#2E7D32"
C_EPS2 = "#E8A07A"
C_EPS4 = "#C84B28"
C_EPS8 = "#7A1F0A"
C_GRID = "#E6E1D8"
C_INK = "#1E1B18"
C_MUTED = "#6B645C"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.titlesize": 8.7,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.9,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 6.4,
            "axes.edgecolor": "#CFC8BC",
            "axes.linewidth": 0.7,
            "grid.color": C_GRID,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="-", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def make_fig1_workbench() -> None:
    """Figure 1: Crisp, cropped 2-panel Layers + Output Trace interface screenshots."""
    layers_path = FIGURES_DIR / "ui_layers.png"
    trace_path = FIGURES_DIR / "ui_trace.png"
    if not (layers_path.exists() and trace_path.exists()):
        return

    img_l = mpimg.imread(str(layers_path))
    img_t = mpimg.imread(str(trace_path))

    # Crop top nav bar and clipped bottom edge so labels, planes, and logit values are large & readable
    hl, wl = img_l.shape[:2]
    ht, wt = img_t.shape[:2]
    crop_l = img_l[int(hl * 0.25) : int(hl * 0.975), int(wl * 0.03) : int(wl * 0.97)]
    crop_t = img_t[int(ht * 0.24) : int(ht * 0.965), int(wt * 0.03) : int(wt * 0.97)]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.30), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.06, wspace=0.04)

    for ax, img, title in (
        (axes[0], crop_l, "(a) Layers View: Clean 9 vs. PGD 5 (Sample #001)"),
        (axes[1], crop_t, "(b) Output Trace: Class-5 Logit (+8.1824) & Strongest Path"),
    ):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D6CFC4")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=7.6, fontweight="bold", pad=4)

    fig.savefig(FIGURES_DIR / "fig1_workbench.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig1_workbench.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig2_layerwise(summary: dict[str, Any]) -> None:
    """Figure 2: (a) Digits CNN Linf + matched 116-image control; (b) ResNet-18; (c) ViT-B/16."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.38), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.06)

    ax = axes[0]
    _clean_axes(ax)
    dig = summary["digits"]
    rows_all = dig["paired_linf"]
    rows_stay = dig["paired_stayed_correct_linf"]
    labels = ["In", "C1", "C2", "Pool", "C3", "Dense", "Logit"]
    xs = np.arange(len(rows_all))

    med_pgd = [r["median_a"] for r in rows_all]
    q25_pgd = [r["q25_a"] for r in rows_all]
    q75_pgd = [r["q75_a"] for r in rows_all]
    med_rnd = [r["median_b"] for r in rows_all]
    q25_rnd = [r["q25_b"] for r in rows_all]
    q75_rnd = [r["q75_b"] for r in rows_all]
    med_stay_pgd = [r["median_a"] for r in rows_stay]
    med_stay_rnd = [r["median_b"] for r in rows_stay]
    n_stay = rows_stay[0]["n_pairs"]

    ax.fill_between(xs, q25_pgd, q75_pgd, color=C_PGD, alpha=0.16, zorder=1)
    ax.plot(xs, med_pgd, color=C_PGD, lw=1.65, marker="o", ms=3.0, label="PGD all (N=360)", zorder=3)
    ax.plot(
        xs, med_stay_pgd, color=C_STAY, lw=1.35, ls="--", marker="^", ms=2.8,
        label=f"PGD stayed (n={n_stay})", zorder=4,
    )
    ax.fill_between(xs, q25_rnd, q75_rnd, color=C_RND, alpha=0.16, zorder=1)
    ax.plot(xs, med_rnd, color=C_RND, lw=1.45, marker="s", ms=2.7, label="Rnd all (N=360)", zorder=2)
    ax.plot(
        xs, med_stay_rnd, color="#1D3557", lw=1.15, ls=":", marker="v", ms=2.5,
        label=f"Rnd matched (n={n_stay})", zorder=3,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.set_ylabel(r"Median $\ell_\infty$ distance (IQR)")
    ax.set_title(r"(a) Digits CNN ($\varepsilon=0.125$)", pad=6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E6E1D8", framealpha=0.93)

    modern = summary["modern"]["models"]
    panel_specs = [
        (
            axes[1],
            modern["resnet18"],
            "(b) ResNet-18 (Imagenette)",
            ["In", "Stem", "Pool", "L1", "L2", "L3", "L4", "Avg", "Logit"],
        ),
        (
            axes[2],
            modern["vit_b_16"],
            "(c) ViT-B/16 (Imagenette)",
            ["In", "Patch", "B1", "B3", "B6", "B9", "B12", "LN", "Logit"],
        ),
    ]
    budget_styles = [
        ("2/255", C_EPS2, "o", r"$\varepsilon = 2/255$"),
        ("4/255", C_EPS4, "s", r"$\varepsilon = 4/255$"),
        ("8/255", C_EPS8, "D", r"$\varepsilon = 8/255$"),
    ]

    for ax_p, mdata, title, xlabels in panel_specs:
        _clean_axes(ax_p)
        ax_p.axhline(0.0, color=C_MUTED, lw=0.75, ls=":", zorder=1)
        for bkey, color, marker, blabel in budget_styles:
            rows = mdata["budgets"][bkey]["paired_linf"]
            xp = np.arange(len(rows))
            diff = [r["median_diff"] for r in rows]
            lo = [r["diff_ci"]["lower"] for r in rows]
            hi = [r["diff_ci"]["upper"] for r in rows]
            ax_p.fill_between(xp, lo, hi, color=color, alpha=0.16, zorder=1)
            ax_p.plot(xp, diff, color=color, lw=1.55, marker=marker, ms=3.0, label=blabel, zorder=3)
        ax_p.set_xticks(np.arange(len(xlabels)))
        ax_p.set_xticklabels(xlabels, rotation=28, ha="right")
        ax_p.set_ylabel(r"Paired median $\Delta \ell_\infty$ (PGD $-$ Rnd)")
        ax_p.set_title(title, pad=6)
        ax_p.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E6E1D8", framealpha=0.92)

    fig.savefig(FIGURES_DIR / "fig2_layerwise_divergence.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig2_layerwise_divergence.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _exact_audit_tol_ratios(csv_path: Path, model_name: str) -> tuple[float, float]:
    ratios: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == model_name and r["max_abs_error"] != "":
                err = float(r["max_abs_error"])
                tol = float(r["tolerance"])
                ratios.append(err / max(tol, 1e-30))
    return float(np.median(ratios)), float(np.max(ratios))


def make_fig3_neurons_and_conservation(summary: dict[str, Any], vit_audit: dict[str, Any]) -> None:
    """Figure 3: (a) Unit concentration curves; (b) Normalized prefix-cut tolerance ratio across modes."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.42), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.14, wspace=0.08)

    # --- Panel (a): Unit concentration curves ---
    ax = axes[0]
    _clean_axes(ax)
    ax.plot([0, 1], [0, 1], color="#BDB6AA", lw=0.9, ls=":", label="Uniform (Gini=0)")

    dig_pgd = summary["digits"]["neurons"]["pgd"]["dense"]
    rn_pgd = summary["modern"]["models"]["resnet18"]["neurons_eps4"]["pgd"]["layer4"]
    rn_rnd = summary["modern"]["models"]["resnet18"]["neurons_eps4"]["random"]["layer4"]
    vit_pgd = summary["modern"]["models"]["vit_b_16"]["neurons_eps4"]["pgd"]["block_12"]
    vit_rnd = summary["modern"]["models"]["vit_b_16"]["neurons_eps4"]["random"]["block_12"]

    curves = [
        (dig_pgd, C_STAY, "-", f"Digits Dense PGD (G={dig_pgd['gini']:.2f})"),
        (rn_pgd, C_PGD, "-", f"ResNet-18 L4 PGD (G={rn_pgd['gini']:.2f})"),
        (rn_rnd, C_PGD, "--", f"ResNet-18 L4 Rnd (G={rn_rnd['gini']:.2f})"),
        (vit_pgd, C_RND, "-", f"ViT-B/16 B12 PGD (G={vit_pgd['gini']:.2f})"),
        (vit_rnd, C_RND, "--", f"ViT-B/16 B12 Rnd (G={vit_rnd['gini']:.2f})"),
    ]
    for entry, color, ls_style, lbl in curves:
        ax.plot(entry["curve_x"], entry["curve_y"], color=color, lw=1.45, ls=ls_style, label=lbl)

    ax.axhline(0.8, color="#CFC8BC", lw=0.7, ls="-.")
    ax.text(0.98, 0.815, "80% energy", ha="right", va="bottom", fontsize=6.3, color=C_MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Fraction of ranked activation units")
    ax.set_ylabel(r"Cumulative share of $\Delta^2$ energy")
    ax.set_title("(a) Unit Concentration (PGD vs Random)", pad=6)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E6E1D8", framealpha=0.92, fontsize=6.1)

    # --- Panel (b): Normalized acceptance ratio err / (atol + rtol * |Delta z_k|) ---
    ax2 = axes[1]
    _clean_axes(ax2)

    audit_csv = RESULTS_DIR / "conservation_audit.csv"
    dig_med_r, dig_max_r = _exact_audit_tol_ratios(audit_csv, "Digits CNN")
    rn_med_r, rn_max_r = _exact_audit_tol_ratios(audit_csv, "ResNet-18")

    m16 = vit_audit["modes"]["fixed_16"]
    m32 = vit_audit["modes"]["fixed_32"]
    mad = vit_audit["modes"]["adaptive"]

    cats = [
        "Digits\n(720,\nexact)",
        "ResNet-18\n(60,\nexact)",
        f"ViT GL-16\n({m16['n_passed']}/30\npass)",
        f"ViT GL-32\n({m32['n_passed']}/30\npass)",
        f"ViT Adapt.\n({mad['n_passed']}/30\npass)",
    ]
    meds = [dig_med_r, rn_med_r, m16["median_tol_ratio"], m32["median_tol_ratio"], mad["median_tol_ratio"]]
    maxs = [dig_max_r, rn_max_r, m16["max_tol_ratio"], m32["max_tol_ratio"], mad["max_tol_ratio"]]

    x = np.arange(len(cats))
    w = 0.32
    ax2.bar(x - w / 2 - 0.015, meds, width=w, color=C_RND, label="Median ratio", zorder=3)
    b_max = ax2.bar(x + w / 2 + 0.015, maxs, width=w, color=C_PGD, label="Worst ratio", zorder=3)

    # Exact acceptance criterion: err / (atol + rtol * |Delta z|) <= 1.0
    ax2.axhline(1.0, color=C_STAY, lw=1.15, ls="--", zorder=4)
    ax2.text(
        -0.46, 1.75, r"pass: $\mathrm{err}/\tau \leq 1$",
        ha="left", va="bottom", fontsize=6.1, color=C_STAY, fontweight="bold",
    )

    for bar in b_max:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.8,
            f"{h:.1e}" if h < 0.1 else f"{h:.2g}",
            ha="center",
            va="bottom",
            fontsize=5.5,
            color=C_INK,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(1e-7, 8e2)
    ax2.set_xlim(-0.52, 4.52)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.2)
    ax2.set_ylabel(r"Normalized error $\mathrm{err}/(a_{\mathrm{tol}} + r_{\mathrm{tol}}|\Delta z_k|)$")
    ax2.set_title("(b) Prefix-Cut Conservation vs. Acceptance Criterion", pad=6)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E6E1D8", framealpha=0.92, fontsize=6.0)

    fig.savefig(FIGURES_DIR / "fig3_concentration_and_conservation.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig3_concentration_and_conservation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    make_fig1_workbench()
    make_fig2_layerwise(summary)
    vit_audit_path = RESULTS_DIR / "vit_quadrature_audit.json"
    if vit_audit_path.exists():
        vit_audit = json.loads(vit_audit_path.read_text(encoding="utf-8"))
        make_fig3_neurons_and_conservation(summary, vit_audit)
    print(f"Saved paper figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
