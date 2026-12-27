"""Complete 30-pair ViT-B/16 quadrature comparison: fixed 16-pt, fixed 32-pt, and adaptive (16->32->64).

Evaluates the exact 30 pre-selected ViT-B/16 pairs (indices [0, 20, 40, 60, 80] across
budgets {2/255, 4/255, 8/255} and conditions {pgd, random}, 4,680 prefix cuts per mode)
and compares attribution convergence against a 64-point Gauss-Legendre reference.

Outputs:
  - paper/results/vit_quadrature_audit.csv
  - paper/results/vit_quadrature_audit.json
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import tracemalloc
from typing import Any

PAPER_DIR = Path(__file__).resolve().parent
DATA_DIR = PAPER_DIR / "data"
TORCH_CACHE = DATA_DIR / "torch_cache"
RESULTS_DIR = PAPER_DIR / "results"
os.environ["TORCH_HOME"] = str(TORCH_CACHE)

import numpy as np
import torch
import torchvision
import torchvision.models as models

import layerscope as ls

sys.path.insert(0, str(PAPER_DIR))
from run_experiments import (
    generate_random_sign,
    imagenet_normalize,
    load_imagenette_subset,
    run_pgd_linf,
)

VIT_CSV_COLUMNS: tuple[str, ...] = (
    "mode",
    "sample_id",
    "condition",
    "budget",
    "target_index",
    "prediction_changed",
    "clean_logit",
    "perturbed_logit",
    "logit_delta",
    "n_cuts",
    "points_used",
    "attempts",
    "max_abs_error",
    "max_rel_error",
    "tolerance",
    "tol_ratio",
    "passed",
    "elapsed_sec",
)


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024


def _summarize_mode(rows: list[dict[str, Any]], elapsed_sec: float, peak_py_mb: float) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    failed = n - passed
    abs_errs = [float(r["max_abs_error"]) for r in rows]
    rel_errs = [float(r["max_rel_error"]) for r in rows]
    tol_ratios = [float(r["tol_ratio"]) for r in rows]
    res_counts: dict[str, int] = {}
    for r in rows:
        k = str(r["points_used"])
        res_counts[k] = res_counts.get(k, 0) + 1

    by_cond: dict[str, Any] = {}
    for cond in ("pgd", "random"):
        sub = [r for r in rows if r["condition"] == cond]
        sub_abs = [float(r["max_abs_error"]) for r in sub]
        sub_rel = [float(r["max_rel_error"]) for r in sub]
        sub_tr = [float(r["tol_ratio"]) for r in sub]
        by_cond[cond] = {
            "n_pairs": len(sub),
            "n_passed": sum(1 for r in sub if r["passed"]),
            "n_failed": sum(1 for r in sub if not r["passed"]),
            "median_abs_error": float(np.median(sub_abs)),
            "max_abs_error": float(np.max(sub_abs)),
            "median_rel_error": float(np.median(sub_rel)),
            "max_rel_error": float(np.max(sub_rel)),
            "median_tol_ratio": float(np.median(sub_tr)),
            "max_tol_ratio": float(np.max(sub_tr)),
        }

    failed_rows = [
        {
            "sample_id": r["sample_id"],
            "condition": r["condition"],
            "budget": r["budget"],
            "logit_delta": r["logit_delta"],
            "points_used": r["points_used"],
            "max_abs_error": r["max_abs_error"],
            "tolerance": r["tolerance"],
            "tol_ratio": r["tol_ratio"],
        }
        for r in rows
        if not r["passed"]
    ]

    return {
        "n_pairs": n,
        "n_cuts_checked": sum(int(r["n_cuts"]) for r in rows),
        "n_passed": passed,
        "n_failed": failed,
        "pass_rate": passed / n if n else 0.0,
        "median_abs_error": float(np.median(abs_errs)),
        "max_abs_error": float(np.max(abs_errs)),
        "median_rel_error": float(np.median(rel_errs)),
        "max_rel_error": float(np.max(rel_errs)),
        "median_tol_ratio": float(np.median(tol_ratios)),
        "max_tol_ratio": float(np.max(tol_ratios)),
        "points_used_counts": res_counts,
        "runtime_sec": round(elapsed_sec, 2),
        "mean_sec_per_pair": round(elapsed_sec / n, 3) if n else 0.0,
        "peak_python_alloc_mb": round(peak_py_mb, 1),
        "by_condition": by_cond,
        "failed_cases": failed_rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    sample_ids, x_clean, y_true, _ = load_imagenette_subset(n_per_class=10)
    vit_idxs = [0, 20, 40, 60, 80]
    budgets = [("2/255", 2.0 / 255.0), ("4/255", 4.0 / 255.0), ("8/255", 8.0 / 255.0)]

    print("Loading pretrained ViT-B/16 and generating the 30 pre-selected pairs...")
    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT).eval()
    device = torch.device("cpu")

    pairs: list[dict[str, Any]] = []
    for eps_label, eps_val in budgets:
        x_sub = x_clean[vit_idxs]
        y_sub = y_true[vit_idxs]
        x_pgd = run_pgd_linf(vit, x_sub, y_sub, eps=eps_val, steps=10, batch_size=5, device=device)
        x_rnd = generate_random_sign(x_clean, eps=eps_val, seed=1000 + int(round(eps_val * 255)) * 100)[vit_idxs]
        for j, idx in enumerate(vit_idxs):
            xa_n = imagenet_normalize(x_sub[j : j + 1])
            with torch.no_grad():
                pred_a = int(vit(xa_n)[0].argmax().item())
            for cond, x_var in (("pgd", x_pgd[j : j + 1]), ("random", x_rnd[j : j + 1])):
                xb_n = imagenet_normalize(x_var)
                with torch.no_grad():
                    pred_b = int(vit(xb_n)[0].argmax().item())
                pairs.append(
                    {
                        "pair_key": (int(sample_ids[idx]), cond, eps_label),
                        "sample_id": int(sample_ids[idx]),
                        "condition": cond,
                        "budget": eps_label,
                        "xa": xa_n,
                        "xb": xb_n,
                        "pred_a": pred_a,
                        "pred_b": pred_b,
                        "changed": pred_a != pred_b,
                    }
                )
    print(f"Prepared {len(pairs)} ViT-B/16 pairs.")

    modes = [
        ("fixed_16", {"quadrature_points": 16, "adaptive_quadrature": False}),
        ("fixed_32", {"quadrature_points": 32, "adaptive_quadrature": False}),
        ("adaptive", {"quadrature_points": None, "adaptive_quadrature": True, "quadrature_schedule": (16, 32, 64)}),
    ]

    all_rows: list[dict[str, Any]] = []
    mode_summaries: dict[str, Any] = {}
    stored_attrs: dict[str, dict[tuple[int, str, str], tuple[np.ndarray, dict[tuple[str, str], float]]]] = {
        m[0]: {} for m in modes
    }
    # Store 64-pt reference subset keys: hardest cases (sid=3136, sid=1525, sid=2328 at 8/255, sid=0 at 4/255 & 8/255)
    conv_keys = {
        (0, "pgd", "4/255"),
        (0, "pgd", "8/255"),
        (1525, "pgd", "4/255"),
        (2328, "pgd", "8/255"),
        (3136, "pgd", "8/255"),
        (3136, "random", "8/255"),
    }

    for mode_name, kwargs in modes:
        print(f"\n=== Running ViT-B/16 mode: {mode_name} (30 pairs, 4,680 prefix cuts) ===")
        tracemalloc.start()
        t0 = time.perf_counter()
        mode_rows: list[dict[str, Any]] = []
        for p in pairs:
            tp = time.perf_counter()
            res = ls.attribute_paths(
                vit,
                p["xa"],
                p["xb"],
                target_class=p["pred_b"],
                model_name="ViT-B/16",
                compute_strongest_path=False,
                **kwargs,
            )
            dt_p = time.perf_counter() - tp
            tol = res.atol + res.rtol * abs(res.logit_delta)
            row = {
                "mode": mode_name,
                "sample_id": p["sample_id"],
                "condition": p["condition"],
                "budget": p["budget"],
                "target_index": res.target_class,
                "prediction_changed": p["changed"],
                "clean_logit": res.clean_logit,
                "perturbed_logit": res.perturbed_logit,
                "logit_delta": res.logit_delta,
                "n_cuts": len(res.cut_checks),
                "points_used": res.quadrature_points_used,
                "attempts": ";".join(
                    f"{a.n_points}:{a.max_cut_abs_error:.2e}:{'ok' if a.all_cuts_conserved else 'fail'}"
                    for a in res.quadrature_history
                ),
                "max_abs_error": res.max_cut_abs_error,
                "max_rel_error": res.max_cut_rel_error,
                "tolerance": tol,
                "tol_ratio": res.max_cut_abs_error / max(tol, 1e-30),
                "passed": res.all_cuts_conserved,
                "elapsed_sec": round(dt_p, 3),
            }
            mode_rows.append(row)
            all_rows.append(row)
            if p["pair_key"] in conv_keys or not res.all_cuts_conserved or (res.quadrature_points_used or 0) >= 32:
                stored_attrs[mode_name][p["pair_key"]] = (
                    res.input_attribution.copy(),
                    dict(res.edge_contributions),
                )
        elapsed = time.perf_counter() - t0
        _, peak_py = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_py_mb = peak_py / (1024 * 1024)
        summ = _summarize_mode(mode_rows, elapsed, peak_py_mb)
        mode_summaries[mode_name] = summ
        print(
            f"  {mode_name:8s}: passed={summ['n_passed']}/{summ['n_pairs']} "
            f"| med_abs={summ['median_abs_error']:.2e} max_abs={summ['max_abs_error']:.2e} "
            f"| med_tol_ratio={summ['median_tol_ratio']:.2e} max_tol_ratio={summ['max_tol_ratio']:.2e} "
            f"| points={summ['points_used_counts']} | time={summ['runtime_sec']:.1f}s "
            f"| peak_py={peak_py_mb:.1f} MB"
        )

    # Higher-resolution 64-point reference convergence across the 6 difficult pairs (plus any pair that failed adaptive)
    print("\n=== Attribution convergence vs 64-point Gauss-Legendre reference ===")
    ref64_results: list[dict[str, Any]] = []
    pair_by_key = {p["pair_key"]: p for p in pairs}
    for key in sorted(conv_keys):
        p = pair_by_key[key]
        r64 = ls.attribute_paths(
            vit,
            p["xa"],
            p["xb"],
            target_class=p["pred_b"],
            model_name="ViT-B/16",
            compute_strongest_path=False,
            quadrature_points=64,
            adaptive_quadrature=False,
        )
        ref_in = r64.input_attribution
        ref_in_norm = float(np.linalg.norm(ref_in))
        edge_keys = sorted(r64.edge_contributions)
        ref_ev = np.array([r64.edge_contributions[k] for k in edge_keys], dtype=np.float64)
        ref_ev_norm = float(np.linalg.norm(ref_ev))
        entry: dict[str, Any] = {
            "sample_id": p["sample_id"],
            "condition": p["condition"],
            "budget": p["budget"],
            "logit_delta": r64.logit_delta,
            "ref64_max_abs_error": r64.max_cut_abs_error,
            "ref64_passed": r64.all_cuts_conserved,
            "vs_ref64": {},
        }
        for mode_name in ("fixed_16", "fixed_32", "adaptive"):
            in_a, ec_a = stored_attrs[mode_name][key]
            in_rel = float(np.linalg.norm(in_a - ref_in)) / max(ref_in_norm, 1e-30)
            ev = np.array([ec_a[k] for k in edge_keys], dtype=np.float64)
            ev_rel = float(np.linalg.norm(ev - ref_ev)) / max(ref_ev_norm, 1e-30)
            entry["vs_ref64"][mode_name] = {
                "input_rel_l2": in_rel,
                "edge_rel_l2": ev_rel,
            }
        ref64_results.append(entry)
        print(
            f"  sid={p['sample_id']:4d} {p['condition']:6s} {p['budget']:5s} (dz={r64.logit_delta:+7.3f}, "
            f"ref64_err={r64.max_cut_abs_error:.2e}): "
            f"f16_in={entry['vs_ref64']['fixed_16']['input_rel_l2']:.2e} "
            f"f32_in={entry['vs_ref64']['fixed_32']['input_rel_l2']:.2e} "
            f"adp_in={entry['vs_ref64']['adaptive']['input_rel_l2']:.2e}"
        )

    # Save CSV
    csv_path = RESULTS_DIR / "vit_quadrature_audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(VIT_CSV_COLUMNS))
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    overhead_vs_f16 = mode_summaries["adaptive"]["runtime_sec"] / max(mode_summaries["fixed_16"]["runtime_sec"], 1e-9)
    overhead_vs_f32 = mode_summaries["adaptive"]["runtime_sec"] / max(mode_summaries["fixed_32"]["runtime_sec"], 1e-9)

    payload = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "layerscope": ls.__version__,
            "platform": platform.platform(),
            "processor": platform.machine(),
            "precision": "float64",
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "total_runtime_sec": round(time.perf_counter() - t_all, 2),
        },
        "tolerance": {"atol": 1e-9, "rtol": 1e-9, "formula": "abs_error <= atol + rtol * |logit_delta|"},
        "modes": mode_summaries,
        "overhead": {
            "adaptive_over_fixed16_ratio": round(overhead_vs_f16, 3),
            "adaptive_over_fixed32_ratio": round(overhead_vs_f32, 3),
            "fixed32_over_fixed16_ratio": round(
                mode_summaries["fixed_32"]["runtime_sec"] / max(mode_summaries["fixed_16"]["runtime_sec"], 1e-9), 3
            ),
        },
        "convergence_vs_ref64": ref64_results,
    }
    json_path = RESULTS_DIR / "vit_quadrature_audit.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {csv_path} and {json_path} (total {payload['environment']['total_runtime_sec']:.1f}s, peak RSS {payload['environment']['peak_rss_mb']:.0f} MB)")


if __name__ == "__main__":
    main()
