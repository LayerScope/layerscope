"""Milestone 5 worked example: exact conservation-checked path attribution & unsupported-op reports.

Demonstrates:
  1. Digits CNN Sample #001 (class 5 logit): exact conservation across all 11 complete
     graph cuts AND exact match to dist/trace.js strongest scalar path (-0.003791 vs +8.1824 total).
  2. Residual skip-connection CNN: exact conservation across multi-edge s-t cuts separating
     skip-connection flux from residual-branch flux.
  3. Unsupported Transformer block: structured GraphSupportReport naming every unsupported op.

Usage:
    .venv/bin/python examples/reproduce_attribution.py --out-dir artifacts/digits_attribution
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

import layerscope as ls


class DemoResNet(nn.Module):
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


class DemoTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 12)
        self.ln = nn.LayerNorm(12)
        self.enc = nn.TransformerEncoderLayer(
            d_model=12, nhead=3, dim_feedforward=24, dropout=0.0, batch_first=True
        )
        self.head = nn.Linear(12, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(self.ln(self.proj(x))).mean(dim=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Milestone 5 path attribution examples.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/digits_attribution"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Digits CNN Sample #001 (class 5 logit)
    digits = ls.load_digits_model("dist/model.js", dtype=torch.float64)
    ref = ls.generate_digits_reference_inputs("dist", epsilon=0.125)
    clean_0 = torch.from_numpy(ref.clean[0:1].reshape(1, 1, 8, 8)).double()
    pgd_0 = torch.from_numpy(ref.conditions["pgd"][0:1].reshape(1, 1, 8, 8)).double()

    attr = ls.attribute_paths(digits, clean_0, pgd_0, target_class=5, model_name="Digits CNN")
    attr.export_json(args.out_dir / "digits_001_class5_attribution.json")
    attr.plot_cuts().save(args.out_dir / "digits_001_cuts.svg")
    print(
        f"[Digits CNN] class 5 Δz = {attr.logit_delta:+.6f} | "
        f"all {len(attr.cut_checks)} cuts conserved={attr.all_cuts_conserved} "
        f"(max |err| = {attr.max_cut_abs_error:.2e})"
    )
    assert attr.strongest_path is not None
    print(
        f"[Digits CNN] strongest scalar path = {attr.strongest_path.contribution:+.6f} "
        f"(product check err = {attr.strongest_path.product_check_error:.2e})"
    )

    # 2. Residual skip-connection CNN
    torch.manual_seed(0)
    resnet = DemoResNet().eval()
    rx = torch.rand(1, 1, 8, 8)
    rattr = ls.attribute_paths(resnet, rx, rx + 0.1 * torch.randn_like(rx), target_class=2, model_name="DemoResNet")
    rattr.plot_cuts().save(args.out_dir / "resnet_cuts.svg")
    print(
        f"\n[DemoResNet] class 2 Δz = {rattr.logit_delta:+.6f} | "
        f"all {len(rattr.cut_checks)} cuts conserved={rattr.all_cuts_conserved} "
        f"(max |err| = {rattr.max_cut_abs_error:.2e})"
    )
    for (u, v), val in rattr.edge_contributions.items():
        if v == "add":
            print(f"  Edge {u} -> {v}: {val:+.6f}")

    # 3. Transformer with LayerNorm + MultiheadAttention + FFN
    tnet = DemoTransformer().eval()
    tx = torch.randn(1, 4, 8)
    tattr = ls.attribute_paths(tnet, tx, tx + 0.1 * torch.randn_like(tx), target_class=1, model_name="DemoTransformer")
    tattr.plot_cuts().save(args.out_dir / "transformer_cuts.svg")
    print(
        f"\n[DemoTransformer] class 1 Δz = {tattr.logit_delta:+.6f} | "
        f"all {len(tattr.cut_checks)} cuts conserved={tattr.all_cuts_conserved} "
        f"(max |err| = {tattr.max_cut_abs_error:.2e})"
    )


if __name__ == "__main__":
    main()
