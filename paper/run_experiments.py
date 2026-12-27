"""Reproducible experiment runner for the LayerScope 3-page technical paper.

Runs and saves all numerical results under ``paper/results/``:
  1. Worked example: Digits CNN (N=360, eps=0.125, PGD vs matched-Linf random)
     - Exact parity verification against layerscope_digits_baseline.csv
     - Paired layerwise statistics (Linf, L2, RMS) with 2,000-sample paired bootstrap
     - Outcome stratification (stayed-correct vs became-incorrect)
     - Unit/channel concentration (k80, N_eff, Gini) & ReLU sign-switch rates
     - Exact cut-conserving path attribution on sample #001 (ID 203)
  2. Modern architectures: ImageNet-pretrained ResNet-18 & ViT-B/16 on Imagenette
     - Balanced N=100 validation images (10 per class, ImageNet-1k labels)
     - 3 Linf budgets: eps in {2/255, 4/255, 8/255}
     - 10-step clean-start Linf PGD vs 3 seeded matched-Linf random-sign draws
     - Paired within-image replicate aggregation + 2,000-sample paired bootstrap
     - Unit/channel concentration comparison at eps=4/255
     - Exact cut-conserving path attribution across ALL 69 cuts (ResNet-18)
       and ALL 156 cuts (ViT-B/16) on real pretrained weights
"""

from __future__ import annotations

import json
import os
from pathlib import Path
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
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as ds
import torchvision.models as models
import torchvision.transforms as T

import layerscope as ls
from layerscope.digits import (
    DIGITS_SITE_SPECS,
    generate_digits_reference_inputs,
    load_digits_model,
    reproduce_digits_reference,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(device=x.device, dtype=x.dtype)
    std = IMAGENET_STD.to(device=x.device, dtype=x.dtype)
    return (x - mean) / std


def run_pgd_linf(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    eps: float,
    steps: int = 10,
    batch_size: int = 25,
    device: torch.device,
) -> torch.Tensor:
    """Clean-start untargeted Linf PGD in pixel space [0, 1] with step size eps/4."""
    model = model.to(device).eval()
    alpha = eps / 4.0
    outs: list[torch.Tensor] = []
    n = x.shape[0]
    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size].to(device)
        yb = y[start : start + batch_size].to(device)
        adv = xb.clone().detach()
        for _ in range(steps):
            adv.requires_grad_(True)
            logits = model(imagenet_normalize(adv))
            loss = F.cross_entropy(logits, yb, reduction="sum")
            grad = torch.autograd.grad(loss, adv)[0]
            with torch.no_grad():
                adv = adv + alpha * grad.sign()
                adv = torch.max(torch.min(adv, xb + eps), xb - eps)
                adv = adv.clamp(0.0, 1.0)
        outs.append(adv.detach().cpu())
    model.to("cpu").eval()
    return torch.cat(outs, dim=0)


def generate_random_sign(x: torch.Tensor, *, eps: float, seed: int) -> torch.Tensor:
    """Matched-Linf Rademacher +/-eps sign perturbation clipped to [0, 1]."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.where(torch.rand(x.shape, generator=gen) < 0.5, -1.0, 1.0)
    return (x + eps * signs).clamp(0.0, 1.0)


def _comparison_to_dict(c: ls.PairedSiteComparison) -> dict[str, Any]:
    return {
        "site_id": c.site_id,
        "execution_order": c.execution_order,
        "n_pairs": c.n_pairs,
        "median_a": c.median_a,
        "q25_a": c.q25_a,
        "q75_a": c.q75_a,
        "median_b": c.median_b,
        "q25_b": c.q25_b,
        "q75_b": c.q75_b,
        "median_diff": c.diff_median,
        "q25_diff": c.diff_q25,
        "q75_diff": c.diff_q75,
        "count_a_greater": c.n_a_greater_b,
        "count_b_greater": c.n_b_greater_a,
        "count_equal": c.n_equal,
        "fraction_a_greater": c.n_a_greater_b / c.n_pairs if c.n_pairs else 0.0,
        "diff_ci": (
            {"lower": c.diff_ci.low, "upper": c.diff_ci.high, "level": c.diff_ci.level}
            if c.diff_ci is not None
            else None
        ),
    }


def _outcome_to_dict(o: ls.OutcomeSummary) -> dict[str, Any]:
    return {
        "condition": o.condition,
        "n_samples": o.n_pairs,
        "n_flips": o.n_flips,
        "flip_rate": o.flip_rate,
        "n_clean_correct": o.n_clean_correct,
        "n_became_incorrect": o.n_errors_among_clean_correct,
        "error_rate_given_clean_correct": o.error_rate_among_clean_correct,
        "n_stayed_correct": o.n_stayed_correct_among_clean_correct,
        "n_initially_incorrect": o.n_clean_incorrect,
    }


def run_digits_study() -> dict[str, Any]:
    print("\n=== Study 1: Digits CNN (N=360, eps=0.125) ===")
    t0 = time.perf_counter()
    study, parity = reproduce_digits_reference(
        dist_dir=REPO_ROOT / "dist",
        baseline_csv=REPO_ROOT / "layerscope_digits_baseline.csv",
        dtype=torch.float64,
        rtol=1e-12,
        atol=1e-12,
    )
    assert parity.passed, f"Digits parity failed: {parity}"
    study.save(RESULTS_DIR / "digits_study")

    paired_linf = ls.paired_comparison(
        study.rows, "pgd", "random", metric="linf", n_bootstrap=2000, seed=76
    )
    paired_l2 = ls.paired_comparison(
        study.rows, "pgd", "random", metric="l2", n_bootstrap=2000, seed=76
    )
    paired_rms = ls.paired_comparison(
        study.rows, "pgd", "random", metric="rms", n_bootstrap=2000, seed=76
    )
    paired_stayed = ls.paired_comparison(
        study.rows,
        "pgd",
        "random",
        metric="linf",
        stratum="clean_correct_stayed_correct",
        stratum_condition="pgd",
        n_bootstrap=2000,
        seed=76,
    )
    paired_flipped = ls.paired_comparison(
        study.rows,
        "pgd",
        "random",
        metric="linf",
        stratum="clean_correct_became_incorrect",
        stratum_condition="pgd",
        n_bootstrap=2000,
        seed=76,
    )
    outcomes = ls.summarize_outcomes(study.rows)

    # Neuron & channel concentration on Digits CNN
    model = load_digits_model(REPO_ROOT / "dist" / "model.js", dtype=torch.float64)
    ref = generate_digits_reference_inputs(
        REPO_ROOT / "dist", epsilon=0.125, conditions=("pgd", "random")
    )
    neuron_study = ls.evaluate_neurons(
        model,
        ref.to_batches(batch_size=64, dtype=torch.float64),
        layers=DIGITS_SITE_SPECS,
        model_name="Digits CNN",
    )
    neuron_summary: dict[str, dict[str, Any]] = {}
    for cond in ("pgd", "random"):
        neuron_summary[cond] = {}
        for site in ("conv1", "conv2", "maxpool", "conv3", "dense", "logits"):
            s = neuron_study.site_summary(cond, site)
            neuron_summary[cond][site] = {
                "n_units": s.unit_concentration.n_units,
                "k50": s.unit_concentration.k50,
                "k80": s.unit_concentration.k80,
                "k80_fraction": s.unit_concentration.k80_fraction,
                "effective_units": s.unit_concentration.effective_units,
                "effective_fraction": s.unit_concentration.effective_fraction,
                "gini": s.unit_concentration.gini,
                "curve_x": s.unit_concentration.curve_x,
                "curve_y": s.unit_concentration.curve_y,
                "switch_rate": s.switch_rates.switch_rate,
                "turned_on_rate": s.switch_rates.turned_on_rate,
                "turned_off_rate": s.switch_rates.turned_off_rate,
            }

    # Path attribution on sample #001 (sample_id=203, true=9, pgd pred=5)
    idx0 = list(ref.sample_ids).index(203)
    x_clean = torch.from_numpy(ref.clean[idx0 : idx0 + 1]).reshape(1, 1, 8, 8).to(torch.float64)
    x_pgd = torch.from_numpy(ref.conditions["pgd"][idx0 : idx0 + 1]).reshape(1, 1, 8, 8).to(torch.float64)
    x_rnd = torch.from_numpy(ref.conditions["random"][idx0 : idx0 + 1]).reshape(1, 1, 8, 8).to(torch.float64)

    attr_pgd = ls.attribute_paths(model, x_clean, x_pgd, target_class=5, model_name="Digits CNN")
    attr_rnd = ls.attribute_paths(model, x_clean, x_rnd, target_class=5, model_name="Digits CNN")

    dt = time.perf_counter() - t0
    print(
        f"Digits done in {dt:.1f}s | parity max_abs={parity.max_abs_diff:.2e} | "
        f"path cuts={len(attr_pgd.cut_checks)} max_err={attr_pgd.max_cut_abs_error:.2e}"
    )

    return {
        "n_samples": 360,
        "epsilon": 0.125,
        "parity": {
            "n_metric_checks": parity.n_metric_checks,
            "prediction_mismatches": parity.prediction_mismatches,
            "max_abs_diff": parity.max_abs_diff,
            "passed": parity.passed,
        },
        "outcomes": {k: _outcome_to_dict(v) for k, v in outcomes.items()},
        "paired_linf": [_comparison_to_dict(c) for c in paired_linf],
        "paired_l2": [_comparison_to_dict(c) for c in paired_l2],
        "paired_rms": [_comparison_to_dict(c) for c in paired_rms],
        "paired_stayed_correct_linf": [_comparison_to_dict(c) for c in paired_stayed],
        "paired_became_incorrect_linf": [_comparison_to_dict(c) for c in paired_flipped],
        "neurons": neuron_summary,
        "attribution_sample_203": {
            "sample_id": 203,
            "truth": int(ref.labels[idx0]),
            "target_class": 5,
            "pgd": {
                "n_cuts": len(attr_pgd.cut_checks),
                "all_cuts_conserved": attr_pgd.all_cuts_conserved,
                "max_cut_abs_error": attr_pgd.max_cut_abs_error,
                "clean_logit": attr_pgd.clean_logit,
                "perturbed_logit": attr_pgd.perturbed_logit,
                "logit_delta": attr_pgd.logit_delta,
                "strongest_path_contrib": (
                    attr_pgd.strongest_path.contribution if attr_pgd.strongest_path else None
                ),
            },
            "random": {
                "n_cuts": len(attr_rnd.cut_checks),
                "all_cuts_conserved": attr_rnd.all_cuts_conserved,
                "max_cut_abs_error": attr_rnd.max_cut_abs_error,
                "clean_logit": attr_rnd.clean_logit,
                "perturbed_logit": attr_rnd.perturbed_logit,
                "logit_delta": attr_rnd.logit_delta,
                "strongest_path_contrib": (
                    attr_rnd.strongest_path.contribution if attr_rnd.strongest_path else None
                ),
            },
        },
    }


def load_imagenette_subset(n_per_class: int = 10) -> tuple[list[int], torch.Tensor, torch.Tensor, list[str]]:
    """Load deterministic balanced subset of Imagenette val with exact ImageNet-1k labels."""
    transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
    dataset = ds.Imagenette(root=str(DATA_DIR), split="val", size="320px", download=False, transform=transform)
    imagenet_categories = models.ResNet18_Weights.DEFAULT.meta["categories"]
    cat_to_idx = {name.lower(): idx for idx, name in enumerate(imagenet_categories)}

    # Map each Imagenette class tuple -> exact ImageNet-1k index
    local_to_in1k: dict[int, int] = {}
    for local_idx, names in enumerate(dataset.classes):
        matched = None
        for alias in names:
            if alias.lower() in cat_to_idx:
                matched = cat_to_idx[alias.lower()]
                break
        if matched is None:
            raise KeyError(f"Could not match Imagenette class {names} to ImageNet-1k categories.")
        local_to_in1k[local_idx] = matched

    counts = {c: 0 for c in range(len(dataset.classes))}
    sample_ids: list[int] = []
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for ds_idx in range(len(dataset)):
        # dataset._samples holds (path, local_label) without loading image
        _, local_label = dataset._samples[ds_idx]
        if counts[local_label] < n_per_class:
            img, lbl = dataset[ds_idx]
            assert lbl == local_label
            sample_ids.append(ds_idx)
            xs.append(img)
            ys.append(local_to_in1k[local_label])
            counts[local_label] += 1
        if all(v >= n_per_class for v in counts.values()):
            break

    return sample_ids, torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long), list(imagenet_categories)


def run_modern_studies() -> dict[str, Any]:
    print("\n=== Study 2: Pretrained ResNet-18 & ViT-B/16 on Imagenette (N=100, 3 budgets x 3 seeds) ===")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device for PGD generation: {device}")

    sample_ids, x_clean, y_true, categories = load_imagenette_subset(n_per_class=10)
    print(f"Loaded Imagenette balanced subset: N={len(sample_ids)}, shape={tuple(x_clean.shape)}")

    budgets: list[tuple[str, float]] = [
        ("2/255", 2.0 / 255.0),
        ("4/255", 4.0 / 255.0),
        ("8/255", 8.0 / 255.0),
    ]
    seeds = (0, 1, 2)

    model_configs: list[dict[str, Any]] = [
        {
            "key": "resnet18",
            "name": "ResNet-18",
            "weights_id": "torchvision.models.ResNet18_Weights.IMAGENET1K_V1",
            "factory": lambda: models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval(),
            "sites": [
                ls.SiteSpec("relu", alias="stem"),
                ls.SiteSpec("maxpool", alias="maxpool"),
                ls.SiteSpec("layer1", alias="layer1"),
                ls.SiteSpec("layer2", alias="layer2"),
                ls.SiteSpec("layer3", alias="layer3"),
                ls.SiteSpec("layer4", alias="layer4"),
                ls.SiteSpec("avgpool", alias="avgpool"),
                ls.SiteSpec("fc", alias="logits"),
            ],
            "neuron_sites": [
                ls.SiteSpec("layer1", alias="layer1"),
                ls.SiteSpec("layer2", alias="layer2"),
                ls.SiteSpec("layer3", alias="layer3"),
                ls.SiteSpec("layer4", alias="layer4"),
                ls.SiteSpec("fc", alias="logits"),
            ],
        },
        {
            "key": "vit_b_16",
            "name": "ViT-B/16",
            "weights_id": "torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1",
            "factory": lambda: models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT).eval(),
            "sites": [
                ls.SiteSpec("conv_proj", alias="patch_embed"),
                ls.SiteSpec("encoder.layers.encoder_layer_0", alias="block_1"),
                ls.SiteSpec("encoder.layers.encoder_layer_2", alias="block_3"),
                ls.SiteSpec("encoder.layers.encoder_layer_5", alias="block_6"),
                ls.SiteSpec("encoder.layers.encoder_layer_8", alias="block_9"),
                ls.SiteSpec("encoder.layers.encoder_layer_11", alias="block_12"),
                ls.SiteSpec("encoder.ln", alias="final_ln"),
                ls.SiteSpec("heads.head", alias="logits"),
            ],
            "neuron_sites": [
                ls.SiteSpec("encoder.layers.encoder_layer_0", alias="block_1"),
                ls.SiteSpec("encoder.layers.encoder_layer_5", alias="block_6"),
                ls.SiteSpec("encoder.layers.encoder_layer_11", alias="block_12"),
                ls.SiteSpec("encoder.ln", alias="final_ln"),
                ls.SiteSpec("heads.head", alias="logits"),
            ],
        },
    ]

    # Pre-generate shared random draws per (budget, seed) so ResNet-18 and ViT-B/16 see identical controls
    random_draws: dict[str, dict[int, torch.Tensor]] = {}
    for eps_label, eps_val in budgets:
        random_draws[eps_label] = {
            s: generate_random_sign(x_clean, eps=eps_val, seed=1000 + int(round(eps_val * 255)) * 100 + s)
            for s in seeds
        }

    out_models: dict[str, Any] = {}
    saved_pgd_eps4: dict[str, torch.Tensor] = {}

    for cfg in model_configs:
        mkey = cfg["key"]
        mname = cfg["name"]
        print(f"\n--- Evaluating {mname} ---")
        model = cfg["factory"]()
        out_models[mkey] = {
            "name": mname,
            "weights_id": cfg["weights_id"],
            "budgets": {},
            "neurons_eps4": {},
            "attribution_eps4": {},
        }

        for eps_label, eps_val in budgets:
            t0 = time.perf_counter()
            x_pgd = run_pgd_linf(model, x_clean, y_true, eps=eps_val, steps=10, batch_size=25, device=device)
            if eps_label == "4/255":
                saved_pgd_eps4[mkey] = x_pgd

            # Build paired batches across 3 replicates (random varies by seed; PGD is deterministic per image)
            batches: list[ls.PairedBatch] = []
            for s in seeds:
                x_rnd = random_draws[eps_label][s]
                for start in range(0, len(sample_ids), 25):
                    sl = slice(start, start + 25)
                    batches.append(
                        ls.PairedBatch(
                            sample_ids=sample_ids[sl],
                            clean=x_clean[sl],
                            conditions={"pgd": x_pgd[sl], "random": x_rnd[sl]},
                            labels=y_true[sl],
                            replicate=s,
                            budgets=eps_val,
                        )
                    )

            study = ls.evaluate(
                model,
                batches,
                layers=cfg["sites"],
                preprocess=imagenet_normalize,
                classes=categories,
                model_name=mname,
                weights_id=cfg["weights_id"],
                transform_description="Resize(256), CenterCrop(224), ImageNet RGB normalization",
                input_space="pixel",
                include_input=True,
                seed="0,1,2",
                metadata={"dataset": "Imagenette val (N=100)", "epsilon": eps_label, "pgd_steps": 10},
            )
            eps_tag = eps_label.replace("/", "of")
            study.save(RESULTS_DIR / f"{mkey}_eps{eps_tag}")

            paired_linf = ls.paired_comparison(
                study.rows, "pgd", "random", metric="linf", replicate_agg="median", n_bootstrap=2000, seed=76
            )
            paired_l2 = ls.paired_comparison(
                study.rows, "pgd", "random", metric="l2", replicate_agg="median", n_bootstrap=2000, seed=76
            )
            paired_rms = ls.paired_comparison(
                study.rows, "pgd", "random", metric="rms", replicate_agg="median", n_bootstrap=2000, seed=76
            )
            outcomes = ls.summarize_outcomes(study.rows)

            # Outcome-stratified stayed-correct comparison (if at least 1 stayed-correct sample exists)
            stayed_linf = None
            if (outcomes["pgd"].n_stayed_correct_among_clean_correct or 0) > 0:
                stayed_linf = [
                    _comparison_to_dict(c)
                    for c in ls.paired_comparison(
                        study.rows,
                        "pgd",
                        "random",
                        metric="linf",
                        replicate_agg="median",
                        stratum="clean_correct_stayed_correct",
                        stratum_condition="pgd",
                        n_bootstrap=2000,
                        seed=76,
                    )
                ]

            dt = time.perf_counter() - t0
            logit_cmp = paired_linf[-1]
            print(
                f"  eps={eps_label:5s} ({dt:5.1f}s) | clean_acc={outcomes['pgd'].n_clean_correct}/{outcomes['pgd'].n_pairs} | "
                f"PGD err={outcomes['pgd'].n_errors_among_clean_correct}/{outcomes['pgd'].n_clean_correct} "
                f"(stayed={outcomes['pgd'].n_stayed_correct_among_clean_correct}) | "
                f"Rnd err={outcomes['random'].n_errors_among_clean_correct}/{outcomes['random'].n_clean_correct} | "
                f"logit Linf med PGD={logit_cmp.median_a:.2f} vs Rnd={logit_cmp.median_b:.2f} "
                f"(PGD>Rnd: {logit_cmp.n_a_greater_b}/{logit_cmp.n_pairs})"
            )

            out_models[mkey]["budgets"][eps_label] = {
                "epsilon": eps_val,
                "outcomes": {k: _outcome_to_dict(v) for k, v in outcomes.items()},
                "paired_linf": [_comparison_to_dict(c) for c in paired_linf],
                "paired_l2": [_comparison_to_dict(c) for c in paired_l2],
                "paired_rms": [_comparison_to_dict(c) for c in paired_rms],
                "paired_stayed_correct_linf": stayed_linf,
            }

        # Neuron concentration analysis at eps=4/255 (seed 0 random control vs PGD)
        t_n = time.perf_counter()
        nbatches = [
            ls.PairedBatch(
                sample_ids=sample_ids[start : start + 25],
                clean=x_clean[start : start + 25],
                conditions={
                    "pgd": saved_pgd_eps4[mkey][start : start + 25],
                    "random": random_draws["4/255"][0][start : start + 25],
                },
                labels=y_true[start : start + 25],
                replicate=0,
                budgets=4.0 / 255.0,
            )
            for start in range(0, len(sample_ids), 25)
        ]
        nstudy = ls.evaluate_neurons(
            model,
            nbatches,
            layers=cfg["neuron_sites"],
            preprocess=imagenet_normalize,
            model_name=mname,
        )
        for cond in ("pgd", "random"):
            out_models[mkey]["neurons_eps4"][cond] = {}
            for spec in cfg["neuron_sites"]:
                site = spec.alias or spec.module_path
                s = nstudy.site_summary(cond, site)
                out_models[mkey]["neurons_eps4"][cond][site] = {
                    "n_units": s.unit_concentration.n_units,
                    "k50": s.unit_concentration.k50,
                    "k80": s.unit_concentration.k80,
                    "k80_fraction": s.unit_concentration.k80_fraction,
                    "effective_units": s.unit_concentration.effective_units,
                    "effective_fraction": s.unit_concentration.effective_fraction,
                    "gini": s.unit_concentration.gini,
                    "curve_x": s.unit_concentration.curve_x,
                    "curve_y": s.unit_concentration.curve_y,
                    "switch_rate": s.switch_rates.switch_rate,
                }
        print(f"  Neuron analysis (eps=4/255) done in {time.perf_counter() - t_n:.1f}s")

        # Exact cut-conserving path attribution on 1 representative flipped image at eps=4/255
        t_a = time.perf_counter()
        with torch.no_grad():
            clean_preds = model(imagenet_normalize(x_clean)).argmax(dim=1)
            pgd_preds = model(imagenet_normalize(saved_pgd_eps4[mkey])).argmax(dim=1)
        flipped_idxs = [
            i for i in range(len(sample_ids)) if clean_preds[i] == y_true[i] and pgd_preds[i] != y_true[i]
        ]
        pick = flipped_idxs[0] if flipped_idxs else 0
        target_cls = int(pgd_preds[pick].item())
        xa_norm = imagenet_normalize(x_clean[pick : pick + 1])
        xp_norm = imagenet_normalize(saved_pgd_eps4[mkey][pick : pick + 1])
        xr_norm = imagenet_normalize(random_draws["4/255"][0][pick : pick + 1])

        tr_pgd = ls.attribute_paths(
            model,
            xa_norm,
            xp_norm,
            target_class=target_cls,
            classes=categories,
            model_name=mname,
            compute_strongest_path=False,
        )
        tr_rnd = ls.attribute_paths(
            model,
            xa_norm,
            xr_norm,
            target_class=target_cls,
            classes=categories,
            model_name=mname,
            compute_strongest_path=False,
        )
        out_models[mkey]["attribution_eps4"] = {
            "sample_index": pick,
            "dataset_sample_id": int(sample_ids[pick]),
            "truth_class": int(y_true[pick].item()),
            "truth_label": categories[int(y_true[pick].item())],
            "target_class": target_cls,
            "target_label": categories[target_cls],
            "pgd": {
                "n_cuts": len(tr_pgd.cut_checks),
                "all_cuts_conserved": tr_pgd.all_cuts_conserved,
                "max_cut_abs_error": tr_pgd.max_cut_abs_error,
                "clean_logit": tr_pgd.clean_logit,
                "perturbed_logit": tr_pgd.perturbed_logit,
                "logit_delta": tr_pgd.logit_delta,
            },
            "random": {
                "n_cuts": len(tr_rnd.cut_checks),
                "all_cuts_conserved": tr_rnd.all_cuts_conserved,
                "max_cut_abs_error": tr_rnd.max_cut_abs_error,
                "clean_logit": tr_rnd.clean_logit,
                "perturbed_logit": tr_rnd.perturbed_logit,
                "logit_delta": tr_rnd.logit_delta,
            },
        }
        print(
            f"  Path attribution (eps=4/255, {time.perf_counter() - t_a:.1f}s) | "
            f"{len(tr_pgd.cut_checks)} cuts | PGD conserved={tr_pgd.all_cuts_conserved} "
            f"(max_err={tr_pgd.max_cut_abs_error:.2e}, dz={tr_pgd.logit_delta:+.3f}) | "
            f"Rnd conserved={tr_rnd.all_cuts_conserved} "
            f"(max_err={tr_rnd.max_cut_abs_error:.2e}, dz={tr_rnd.logit_delta:+.3f})"
        )

    return {
        "dataset": "Imagenette (val, 320px, balanced 10/class)",
        "n_samples": len(sample_ids),
        "n_random_seeds": len(seeds),
        "budgets": [b[0] for b in budgets],
        "models": out_models,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    summary = {
        "digits": run_digits_study(),
        "modern": run_modern_studies(),
    }
    out_path = RESULTS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll experiments completed in {time.perf_counter() - t_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
