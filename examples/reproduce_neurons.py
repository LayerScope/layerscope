"""Reproduce Milestone 4 neuron-level analysis on the 360-image Digits CNN study.

Computes on full activation tensors (never pooled previews):
  - Unit & channel rankings (exact share of squared ℓ₂ difference)
  - ReLU gate switch rates (turned on / turned off across layers)
  - Full-resolution [H, W] spatial ℓ₂ / ℓ∞ / switch-rate maps
  - Concentration curves (k80, effective units N_eff, Gini index)

Usage:
    .venv/bin/python examples/reproduce_neurons.py --out-dir artifacts/digits_neurons
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import layerscope as ls


def main() -> None:
    parser = argparse.ArgumentParser(description="Digits CNN Milestone 4 neuron analysis.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/digits_neurons"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = ls.load_digits_model("dist/model.js", dtype=torch.float32)
    ref_path = out_dir / "digits_reference_inputs.npz"
    if ref_path.exists():
        ref_inputs = ls.DigitsReferenceInputs.load_npz(ref_path)
    else:
        ref_inputs = ls.generate_digits_reference_inputs("dist", epsilon=0.125, save_path=ref_path)

    batches = ref_inputs.to_batches(batch_size=args.batch_size, dtype=torch.float32)
    neurons = ls.evaluate_neurons(
        model,
        batches,
        layers=ls.DIGITS_SITE_SPECS,
        model_name="Digits CNN",
        top_k=10,
    )
    csv_path, json_path = neurons.save(out_dir)

    # Save static vector figures
    outputs = [
        neurons.plot_concentration("dense", conditions=["pgd", "random"]).save(
            out_dir / "concentration_dense.svg"
        ),
        neurons.plot_concentration("conv3", conditions=["pgd", "random"], level="channel").save(
            out_dir / "concentration_conv3_channels.svg"
        ),
        neurons.plot_channel_ranking("conv3", condition="pgd", top_k=10).save(
            out_dir / "ranking_conv3_pgd.svg"
        ),
        neurons.plot_switch_rates(
            conditions=["pgd", "random"],
            site_labels=ls.DIGITS_DISPLAY_LABELS,
            nonnegative_only=True,
        ).save(out_dir / "relu_switch_rates.svg"),
        neurons.plot_spatial_map("conv2", conditions=["pgd", "random"], map_kind="l2").save(
            out_dir / "spatial_conv2_l2.svg"
        ),
    ]

    print("Saved CSV    :", csv_path)
    print("Saved summary:", json_path)
    for p in outputs:
        print("Generated SVG:", p)

    print("\nPaired ReLU switch-rate comparison (PGD vs. random across 360 images):")
    for row in neurons.paired_neuron_summary("pgd", "random", metric="switch_rate"):
        if row["site_id"] == "logits":
            continue
        print(
            f"  {row['site_id']:8s}  PGD med={row['median_a'] * 100:5.2f}%  "
            f"random med={row['median_b'] * 100:5.2f}%  "
            f"PGD>random: {row['n_a_greater_b']}/{row['n_pairs']}"
        )

    print("\nPaired unit concentration (Gini index, PGD vs. random):")
    for row in neurons.paired_neuron_summary("pgd", "random", metric="gini"):
        print(
            f"  {row['site_id']:8s}  PGD Gini={row['median_a']:.3f}  "
            f"random Gini={row['median_b']:.3f}  "
            f"PGD>random: {row['n_a_greater_b']}/{row['n_pairs']}"
        )


if __name__ == "__main__":
    main()
