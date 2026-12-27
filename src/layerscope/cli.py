"""Command-line interface for LayerScope (installed as ``layerscope``)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import layerscope as ls


def _cmd_info(_args: argparse.Namespace) -> int:
    node = shutil.which("node")
    print(f"layerscope : {ls.__version__}")
    print(f"python     : {sys.version.split()[0]}")
    print(f"torch      : {torch.__version__}")
    print(f"numpy      : {np.__version__}")
    print(f"svg engine : {'shared charts.js (node)' if node else 'pure-python fallback'}")
    print(
        "attribution supported modules:",
        ", ".join(m.__name__ for m in ls.SUPPORTED_MODULE_TYPES),
    )
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    study = ls.StudyResult.from_csv(args.csv, manifest_path=args.manifest)
    conds = []
    for r in study.rows:
        if r.condition not in conds:
            conds.append(r.condition)
    cond_a = args.a or conds[0]
    cond_b = args.b or (conds[1] if len(conds) > 1 else None)
    if cond_b is None:
        raise SystemExit("Need at least two conditions to print a paired comparison table.")

    site_ids = {r.site_id for r in study.rows}
    labels = ls.DIGITS_DISPLAY_LABELS if {"conv1", "maxpool", "logits"}.issubset(site_ids) else None
    print(
        study.paired_table(
            cond_a,
            cond_b,
            metric=args.metric,
            site_labels=labels,
            include_diff=True,
            stratum=args.stratum,
            stratum_condition=cond_a,
        )
    )
    print()
    for cond, o in study.outcomes().items():
        if o.label_policy == "labeled":
            print(
                f"{cond}: flips={o.n_flips}/{o.n_pairs} | "
                f"errors_among_clean_correct={o.n_errors_among_clean_correct}/{o.n_clean_correct} | "
                f"stayed_correct={o.n_stayed_correct_among_clean_correct}/{o.n_clean_correct}"
            )
        else:
            print(f"{cond}: flips={o.n_flips}/{o.n_pairs} (unlabeled)")
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    study = ls.StudyResult.from_csv(args.csv, manifest_path=args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    conds = args.conditions
    if not conds:
        conds = []
        for r in study.rows:
            if r.condition not in conds:
                conds.append(r.condition)

    site_ids = {r.site_id for r in study.rows}
    labels = ls.DIGITS_DISPLAY_LABELS if {"conv1", "maxpool", "logits"}.issubset(site_ids) else None

    out_layers = study.plot_layers(
        metric=args.metric, conditions=conds, scale=args.scale, site_labels=labels
    ).save(args.out_dir / f"layers_{args.metric}.svg")
    print("Saved", out_layers)

    if len(conds) >= 2:
        out_diff = study.plot_paired_diff(
            conds[0],
            conds[1],
            metric=args.metric,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            site_labels=labels,
        ).save(args.out_dir / f"paired_diff_{args.metric}.svg")
        print("Saved", out_diff)

    out_outcomes = study.plot_outcomes(conditions=conds).save(args.out_dir / "outcomes.svg")
    print("Saved", out_outcomes)

    out_html = study.to_html(
        args.out_dir / "study_report.html",
        default_metric=args.metric,
        default_scale=args.scale,
        default_pair=(conds[0], conds[1]) if len(conds) >= 2 else None,
        site_labels=labels,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    print("Saved", out_html)
    return 0


def _cmd_plot_run(args: argparse.Namespace) -> int:
    out = ls.plot_single_pair(args.run_json, metric=args.metric, scale=args.scale).save(args.out)
    print("Saved", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="layerscope",
        description="LayerScope CLI for reproducing study summaries, vector figures, and offline HTML reports.",
    )
    parser.add_argument("--version", action="version", version=f"layerscope {ls.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print environment versions and supported attribution modules.")
    p_info.set_defaults(func=_cmd_info)

    p_sum = sub.add_parser("summary", help="Print paired comparison table and outcomes from saved CSV.")
    p_sum.add_argument("--csv", type=Path, required=True)
    p_sum.add_argument("--manifest", type=Path, default=None)
    p_sum.add_argument("--a", default=None, help="Primary condition name (default: first).")
    p_sum.add_argument("--b", default=None, help="Control condition name (default: second).")
    p_sum.add_argument("--metric", choices=("linf", "l2", "rms"), default="linf")
    p_sum.add_argument("--stratum", default=None, help="Optional outcome stratum filter.")
    p_sum.set_defaults(func=_cmd_summary)

    p_fig = sub.add_parser("figures", help="Regenerate static SVG plots and offline HTML from saved CSV.")
    p_fig.add_argument("--csv", type=Path, required=True)
    p_fig.add_argument("--manifest", type=Path, default=None)
    p_fig.add_argument("--out-dir", type=Path, required=True)
    p_fig.add_argument("--metric", choices=("linf", "l2", "rms"), default="linf")
    p_fig.add_argument("--scale", choices=("linear", "log"), default="linear")
    p_fig.add_argument("--conditions", nargs="+", default=None)
    p_fig.add_argument("--bootstrap", type=int, default=0)
    p_fig.add_argument("--seed", type=int, default=76)
    p_fig.set_defaults(func=_cmd_figures)

    p_run = sub.add_parser("plot-run", help="Render a static vector figure from a saved v1 run.json.")
    p_run.add_argument("run_json", type=Path)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--metric", choices=("l2", "linf", "rms"), default="l2")
    p_run.add_argument("--scale", choices=("linear", "log"), default="linear")
    p_run.set_defaults(func=_cmd_plot_run)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
