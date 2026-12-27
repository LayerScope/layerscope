"""Broad cut-conservation and Gauss-Legendre quadrature convergence audit.

Saves:
  - paper/results/conservation_audit.csv      (one row per audited pair across Digits, ResNet-18, ViT-B/16)
  - paper/results/conservation_audit_summary.json (aggregate counts, timings, memory, 8/16/32-pt convergence)

Pre-selected, fixed denominators (chosen prior to inspecting any conservation errors):
  - Digits CNN : all 360 held-out samples x 2 conditions (PGD, random) = 720 pairs (7,920 prefix cuts)
  - ResNet-18  : first image of each of the 10 Imagenette classes (indices 0,10,...,90) x 3 budgets x 2 conditions = 60 pairs (4,140 prefix cuts)
  - ViT-B/16   : first image of the 5 even Imagenette classes (indices 0,20,40,60,80) x 3 budgets x 2 conditions = 30 pairs (4,680 prefix cuts)
  - Quadrature : 8 vs 16 vs 32 Gauss-Legendre points on pretrained ViT-B/16 (index 0, eps=4/255 and 8/255, PGD)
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
from typing import Any

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
DATA_DIR = PAPER_DIR / "data"
TORCH_CACHE = DATA_DIR / "torch_cache"
RESULTS_DIR = PAPER_DIR / "results"
os.environ["TORCH_HOME"] = str(TORCH_CACHE)

import numpy as np
import torch
import torchvision
import torchvision.models as models

import layerscope as ls
from layerscope.digits import generate_digits_reference_inputs, load_digits_model

sys.path.insert(0, str(PAPER_DIR))
from run_experiments import (
    generate_random_sign,
    imagenet_normalize,
    load_imagenette_subset,
    run_pgd_linf,
)

AUDIT_COLUMNS: tuple[str, ...] = (
    "model",
    "sample_id",
    "condition",
    "replicate",
    "budget",
    "target_index",
    "clean_prediction",
    "perturbed_prediction",
    "prediction_changed",
    "clean_logit",
    "perturbed_logit",
    "logit_delta",
    "n_cuts",
    "worst_cut_index",
    "worst_cut_node",
    "max_abs_error",
    "tolerance",
    "status",
    "error_message",
)


def _audit_one_pair(
    model: torch.nn.Module,
    model_name: str,
    x_clean: torch.Tensor,
    x_pert: torch.Tensor,
    *,
    sample_id: int,
    condition: str,
    replicate: int,
    budget: str,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    quadrature_points: int = 16,
) -> dict[str, Any]:
    with torch.no_grad():
        logits_a = model(x_clean)
        logits_b = model(x_pert)
        pred_a = int(logits_a[0].argmax().item())
        pred_b = int(logits_b[0].argmax().item())
        target = pred_b
    try:
        res = ls.attribute_paths(
            model,
            x_clean,
            x_pert,
            target_class=target,
            model_name=model_name,
            compute_strongest_path=False,
            quadrature_points=quadrature_points,
            rtol=rtol,
            atol=atol,
        )
        worst = max(res.cut_checks, key=lambda c: c.abs_error)
        tol = atol + rtol * abs(res.logit_delta)
        return {
            "model": model_name,
            "sample_id": sample_id,
            "condition": condition,
            "replicate": replicate,
            "budget": budget,
            "target_index": target,
            "clean_prediction": pred_a,
            "perturbed_prediction": pred_b,
            "prediction_changed": pred_a != pred_b,
            "clean_logit": res.clean_logit,
            "perturbed_logit": res.perturbed_logit,
            "logit_delta": res.logit_delta,
            "n_cuts": len(res.cut_checks),
            "worst_cut_index": worst.cut_index,
            "worst_cut_node": worst.prefix_last_node,
            "max_abs_error": res.max_cut_abs_error,
            "tolerance": tol,
            "status": "passed" if res.all_cuts_conserved else "failed",
            "error_message": "",
        }
    except ls.UnsupportedOperationError as exc:
        return {
            "model": model_name,
            "sample_id": sample_id,
            "condition": condition,
            "replicate": replicate,
            "budget": budget,
            "target_index": target,
            "clean_prediction": pred_a,
            "perturbed_prediction": pred_b,
            "prediction_changed": pred_a != pred_b,
            "clean_logit": "",
            "perturbed_logit": "",
            "logit_delta": "",
            "n_cuts": 0,
            "worst_cut_index": "",
            "worst_cut_node": "",
            "max_abs_error": "",
            "tolerance": "",
            "status": "unsupported",
            "error_message": str(exc)[:300],
        }
    except Exception as exc:
        return {
            "model": model_name,
            "sample_id": sample_id,
            "condition": condition,
            "replicate": replicate,
            "budget": budget,
            "target_index": target,
            "clean_prediction": pred_a,
            "perturbed_prediction": pred_b,
            "prediction_changed": pred_a != pred_b,
            "clean_logit": "",
            "perturbed_logit": "",
            "logit_delta": "",
            "n_cuts": 0,
            "worst_cut_index": "",
            "worst_cut_node": "",
            "max_abs_error": "",
            "tolerance": "",
            "status": "error",
            "error_message": f"{type(exc).__name__}: {exc}"[:300],
        }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(rows)
    n_passed = sum(1 for r in rows if r["status"] == "passed")
    n_failed = sum(1 for r in rows if r["status"] == "failed")
    n_unsupported = sum(1 for r in rows if r["status"] == "unsupported")
    n_error = sum(1 for r in rows if r["status"] == "error")
    n_unchanged = sum(1 for r in rows if not r["prediction_changed"])
    cuts_total = sum(int(r["n_cuts"]) for r in rows)
    errs = [float(r["max_abs_error"]) for r in rows if r["max_abs_error"] != ""]
    deltas = [abs(float(r["logit_delta"])) for r in rows if r["logit_delta"] != ""]
    return {
        "n_pairs": n_total,
        "n_cuts_checked": cuts_total,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_unsupported": n_unsupported,
        "n_error": n_error,
        "n_unchanged_prediction": n_unchanged,
        "min_abs_logit_delta": min(deltas) if deltas else None,
        "median_max_cut_error": float(np.median(errs)) if errs else None,
        "worst_max_cut_error": float(np.max(errs)) if errs else None,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    timings: dict[str, float] = {}

    # 1. Digits CNN: all 360 x 2 = 720 pairs (7,920 prefix cuts)
    print("=== Audit 1: Digits CNN (720 pairs, 7,920 prefix cuts) ===")
    t0 = time.perf_counter()
    digits_model = load_digits_model(REPO_ROOT / "dist" / "model.js", dtype=torch.float64)
    ref = generate_digits_reference_inputs(REPO_ROOT / "dist", epsilon=0.125, conditions=("pgd", "random"))
    digits_rows: list[dict[str, Any]] = []
    for cond in ("pgd", "random"):
        for i, sid in enumerate(ref.sample_ids):
            xa = torch.as_tensor(ref.clean[i], dtype=torch.float64).reshape(1, 1, 8, 8)
            xb = torch.as_tensor(ref.conditions[cond][i], dtype=torch.float64).reshape(1, 1, 8, 8)
            digits_rows.append(
                _audit_one_pair(
                    digits_model, "Digits CNN", xa, xb, sample_id=int(sid), condition=cond, replicate=0, budget="0.125"
                )
            )
    timings["digits_sec"] = time.perf_counter() - t0
    all_rows.extend(digits_rows)
    for cond in ("pgd", "random"):
        sub = [r for r in digits_rows if r["condition"] == cond]
        print(f"  Digits {cond:6s}:", _summarize_rows(sub))

    # Load fixed Imagenette subset (same 100 images as paper/run_experiments.py)
    sample_ids, x_clean, y_true, _ = load_imagenette_subset(n_per_class=10)
    budgets = [("2/255", 2.0 / 255.0), ("4/255", 4.0 / 255.0), ("8/255", 8.0 / 255.0)]
    device = torch.device("cpu")

    # 2. Pretrained ResNet-18: fixed indices [0,10,20,30,40,50,60,70,80,90] (10 classes x 3 budgets x 2 conds = 60 pairs)
    print("\n=== Audit 2: Pretrained ResNet-18 (60 pairs, 4,140 prefix cuts) ===")
    t0 = time.perf_counter()
    rn_idxs = list(range(0, 100, 10))
    rn_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval()
    rn_rows: list[dict[str, Any]] = []
    for eps_label, eps_val in budgets:
        x_sub = x_clean[rn_idxs]
        y_sub = y_true[rn_idxs]
        x_pgd = run_pgd_linf(rn_model, x_sub, y_sub, eps=eps_val, steps=10, batch_size=10, device=device)
        x_rnd = generate_random_sign(x_clean, eps=eps_val, seed=1000 + int(round(eps_val * 255)) * 100)[rn_idxs]
        for j, idx in enumerate(rn_idxs):
            xa_n = imagenet_normalize(x_sub[j : j + 1])
            for cond, x_var in (("pgd", x_pgd[j : j + 1]), ("random", x_rnd[j : j + 1])):
                xb_n = imagenet_normalize(x_var)
                rn_rows.append(
                    _audit_one_pair(
                        rn_model,
                        "ResNet-18",
                        xa_n,
                        xb_n,
                        sample_id=int(sample_ids[idx]),
                        condition=cond,
                        replicate=0,
                        budget=eps_label,
                    )
                )
    timings["resnet18_sec"] = time.perf_counter() - t0
    all_rows.extend(rn_rows)
    print("  ResNet-18 overall:", _summarize_rows(rn_rows))

    # 3. Pretrained ViT-B/16: fixed indices [0,20,40,60,80] (5 even classes x 3 budgets x 2 conds = 30 pairs)
    print("\n=== Audit 3: Pretrained ViT-B/16 (30 pairs, 4,680 prefix cuts) ===")
    t0 = time.perf_counter()
    vit_idxs = [0, 20, 40, 60, 80]
    vit_model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT).eval()
    vit_rows: list[dict[str, Any]] = []
    vit_pgd_cache: dict[str, torch.Tensor] = {}
    for eps_label, eps_val in budgets:
        x_sub = x_clean[vit_idxs]
        y_sub = y_true[vit_idxs]
        x_pgd = run_pgd_linf(vit_model, x_sub, y_sub, eps=eps_val, steps=10, batch_size=5, device=device)
        vit_pgd_cache[eps_label] = x_pgd
        x_rnd = generate_random_sign(x_clean, eps=eps_val, seed=1000 + int(round(eps_val * 255)) * 100)[vit_idxs]
        for j, idx in enumerate(vit_idxs):
            xa_n = imagenet_normalize(x_sub[j : j + 1])
            for cond, x_var in (("pgd", x_pgd[j : j + 1]), ("random", x_rnd[j : j + 1])):
                xb_n = imagenet_normalize(x_var)
                vit_rows.append(
                    _audit_one_pair(
                        vit_model,
                        "ViT-B/16",
                        xa_n,
                        xb_n,
                        sample_id=int(sample_ids[idx]),
                        condition=cond,
                        replicate=0,
                        budget=eps_label,
                    )
                )
    timings["vit_b_16_sec"] = time.perf_counter() - t0
    all_rows.extend(vit_rows)
    print("  ViT-B/16 overall:", _summarize_rows(vit_rows))

    # 4. Quadrature convergence study: 8 vs 16 vs 32 Gauss-Legendre points on pretrained ViT-B/16 (index 0, eps=4/255 and 8/255)
    print("\n=== Audit 4: Gauss-Legendre Quadrature Convergence (8 vs 16 vs 32 pts on ViT-B/16) ===")
    t0 = time.perf_counter()
    quad_results: dict[str, Any] = {}
    xa_0 = imagenet_normalize(x_clean[0:1])
    for eps_label in ("4/255", "8/255"):
        xb_0 = imagenet_normalize(vit_pgd_cache[eps_label][0:1])
        with torch.no_grad():
            target = int(vit_model(xb_0)[0].argmax().item())
        by_n: dict[int, ls.PathAttributionResult] = {}
        for npts in (8, 16, 32):
            by_n[npts] = ls.attribute_paths(
                vit_model,
                xa_0,
                xb_0,
                target_class=target,
                model_name="ViT-B/16",
                compute_strongest_path=False,
                quadrature_points=npts,
            )
        ref_in = by_n[32].input_attribution
        ref_in_norm = float(np.linalg.norm(ref_in))
        ref_edges = by_n[32].edge_contributions
        ref_edge_vec = np.array([ref_edges[k] for k in sorted(ref_edges)], dtype=np.float64)
        ref_edge_norm = float(np.linalg.norm(ref_edge_vec))

        entry: dict[str, Any] = {
            "sample_id": int(sample_ids[0]),
            "budget": eps_label,
            "target_class": target,
            "logit_delta": by_n[32].logit_delta,
            "n_cuts": len(by_n[32].cut_checks),
            "points": {},
        }
        for npts in (8, 16, 32):
            r = by_n[npts]
            in_diff = float(np.linalg.norm(r.input_attribution - ref_in)) / max(ref_in_norm, 1e-30)
            e_vec = np.array([r.edge_contributions[k] for k in sorted(ref_edges)], dtype=np.float64)
            edge_diff = float(np.linalg.norm(e_vec - ref_edge_vec)) / max(ref_edge_norm, 1e-30)
            entry["points"][str(npts)] = {
                "max_cut_abs_error": r.max_cut_abs_error,
                "rel_cut_error": r.max_cut_abs_error / max(abs(r.logit_delta), 1e-30),
                "all_cuts_conserved": r.all_cuts_conserved,
                "input_attr_rel_l2_vs_32": in_diff,
                "edge_contrib_rel_l2_vs_32": edge_diff,
            }
        quad_results[eps_label] = entry
        print(f"  ViT-B/16 eps={eps_label} (dz={by_n[32].logit_delta:+.3f}):")
        for npts in (8, 16, 32):
            p = entry["points"][str(npts)]
            print(
                f"    n={npts:2d}: max_cut_err={p['max_cut_abs_error']:.2e} "
                f"(rel={p['rel_cut_error']:.2e}, pass={p['all_cuts_conserved']}) | "
                f"input_rel_vs_32={p['input_attr_rel_l2_vs_32']:.2e} | "
                f"edge_rel_vs_32={p['edge_contrib_rel_l2_vs_32']:.2e}"
            )
    timings["quadrature_sec"] = time.perf_counter() - t0
    timings["total_sec"] = time.perf_counter() - t_start

    # Write per-pair CSV
    csv_path = RESULTS_DIR / "conservation_audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(AUDIT_COLUMNS))
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    # Peak RSS in MB (macOS ru_maxrss is in bytes; Linux is KiB)
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024

    summary = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "layerscope": ls.__version__,
            "platform": platform.platform(),
            "processor": platform.machine(),
            "precision": "float64",
            "peak_rss_mb": round(peak_rss_mb, 1),
        },
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
        "digits_pgd": _summarize_rows([r for r in digits_rows if r["condition"] == "pgd"]),
        "digits_random": _summarize_rows([r for r in digits_rows if r["condition"] == "random"]),
        "resnet18": _summarize_rows(rn_rows),
        "resnet18_by_condition": {
            c: _summarize_rows([r for r in rn_rows if r["condition"] == c]) for c in ("pgd", "random")
        },
        "vit_b_16": _summarize_rows(vit_rows),
        "vit_b_16_by_condition": {
            c: _summarize_rows([r for r in vit_rows if r["condition"] == c]) for c in ("pgd", "random")
        },
        "quadrature_convergence": quad_results,
    }
    json_path = RESULTS_DIR / "conservation_audit_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nConservation audit complete in {timings['total_sec']:.1f}s (peak RSS {peak_rss_mb:.0f} MB)")
    print(f"Saved: {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
