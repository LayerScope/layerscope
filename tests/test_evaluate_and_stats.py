"""Tests for paired evaluation, pairing validation, batch invariance, outcomes, and statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import layerscope as ls


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 6, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.fc = nn.Linear(6 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


class SmallTransformer(nn.Module):
    def __init__(self, d_model: int = 12, nhead: int = 3, num_classes: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(8, d_model)
        self.enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=24, dropout=0.0, batch_first=True
        )
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 4, 8]
        h = self.proj(x)
        h = self.enc(h)
        return self.head(h.mean(dim=1))


def _make_batches(
    clean: torch.Tensor,
    cond_a: torch.Tensor,
    cond_b: torch.Tensor,
    batch_size: int,
    *,
    labels: list[int] | None = None,
) -> list[ls.PairedBatch]:
    n = clean.shape[0]
    batches: list[ls.PairedBatch] = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batches.append(
            ls.PairedBatch(
                sample_ids=list(range(100 + start, 100 + end)),
                clean=clean[start:end],
                conditions={"attack": cond_a[start:end], "random": cond_b[start:end]},
                labels=labels[start:end] if labels is not None else None,
                budgets={"attack": 0.1, "random": 0.1},
            )
        )
    return batches


@pytest.mark.parametrize("arch", ["cnn", "transformer"])
def test_batch_size_invariance_with_variable_final_batches(arch: str):
    torch.manual_seed(11)
    n = 17  # Prime count guarantees variable final batch sizes for 7 and 13
    if arch == "cnn":
        model = SmallCNN().eval()
        clean = torch.rand(n, 1, 8, 8)
        layers = ["relu1", "relu2", "fc"]
    else:
        model = SmallTransformer().eval()
        clean = torch.randn(n, 4, 8)
        layers = ["proj", "enc", "head"]

    cond_a = clean + 0.2 * torch.randn_like(clean)
    cond_b = clean + 0.05 * torch.randn_like(clean)
    labels = [i % 4 for i in range(n)]

    studies = [
        ls.evaluate(model, _make_batches(clean, cond_a, cond_b, bs, labels=labels), layers=layers)
        for bs in (1, 7, 13)
    ]

    ref = {(r.sample_id, r.condition, r.site_id): r for r in studies[0].rows}
    for st in studies[1:]:
        assert len(st.rows) == len(studies[0].rows)
        for r in st.rows:
            base = ref[(r.sample_id, r.condition, r.site_id)]
            assert r.clean_prediction == base.clean_prediction
            assert r.prediction == base.prediction
            assert r.l2 == pytest.approx(base.l2, rel=1e-5, abs=1e-6)
            assert r.linf == pytest.approx(base.linf, rel=1e-5, abs=1e-6)
            assert r.rms == pytest.approx(base.rms, rel=1e-5, abs=1e-6)


def test_labeled_vs_unlabeled_outcomes_and_separate_denominators():
    torch.manual_seed(21)
    model = SmallCNN().eval()
    n = 12
    clean = torch.rand(n, 1, 8, 8)
    with torch.no_grad():
        clean_preds = model(clean).argmax(dim=1).tolist()

    # Construct ground truth so exactly 10 of 12 are clean-correct and 2 are clean-incorrect
    labels = list(clean_preds)
    labels[0] = (clean_preds[0] + 1) % 4
    labels[1] = (clean_preds[1] + 1) % 4

    strong = clean + 3.0 * torch.randn_like(clean)
    tiny = clean + 1e-4 * torch.randn_like(clean)

    labeled_study = ls.evaluate(
        model,
        _make_batches(clean, strong, tiny, batch_size=5, labels=labels),
        layers=["relu1", "relu2", "fc"],
    )
    unlabeled_study = ls.evaluate(
        model,
        _make_batches(clean, strong, tiny, batch_size=5, labels=None),
        layers=["relu1", "relu2", "fc"],
    )

    assert labeled_study.manifest["label_policy"] == "labeled"
    assert unlabeled_study.manifest["label_policy"] == "unlabeled"

    lab_out = labeled_study.outcomes()["attack"]
    unlab_out = unlabeled_study.outcomes()["attack"]
    assert lab_out.n_pairs == n
    assert lab_out.n_clean_correct == 10
    assert lab_out.n_clean_incorrect == 2
    assert lab_out.n_flips == unlab_out.n_flips
    assert lab_out.flip_rate == unlab_out.flip_rate
    assert lab_out.error_rate_among_clean_correct == (
        lab_out.n_errors_among_clean_correct / lab_out.n_clean_correct
    )

    # Unlabeled reports flips only
    assert unlab_out.n_clean_correct is None
    assert unlab_out.n_errors_among_clean_correct is None
    assert unlab_out.error_rate_among_clean_correct is None
    assert set(unlab_out.strata_counts.keys()).issubset({"flipped", "unchanged"})


def test_pairing_validation_rejects_missing_conditions_duplicates_and_shape_mismatches():
    torch.manual_seed(31)
    model = SmallCNN().eval()
    c1 = torch.rand(3, 1, 8, 8)
    c2 = torch.rand(2, 1, 8, 8)

    # Missing condition in second batch
    b1 = ls.PairedBatch([1, 2, 3], c1, {"pgd": c1 + 0.1, "random": c1 - 0.1})
    b2_missing = ls.PairedBatch([4, 5], c2, {"pgd": c2 + 0.1})
    with pytest.raises(ValueError, match="inconsistent conditions"):
        ls.evaluate(model, [b1, b2_missing], layers=["relu1", "fc"])

    # Duplicate (sample_id, condition, replicate) across batches
    b2_dup = ls.PairedBatch([3, 4], c2, {"pgd": c2 + 0.1, "random": c2 - 0.1})
    with pytest.raises(ValueError, match="Duplicate paired key"):
        ls.evaluate(model, [b1, b2_dup], layers=["relu1", "fc"])

    # Mismatched tensor shape
    b_shape = ls.PairedBatch([1, 2, 3], c1, {"pgd": c1[:, :, :4, :4], "random": c1})
    with pytest.raises(ValueError, match="shape mismatch"):
        ls.evaluate(model, [b_shape], layers=["relu1", "fc"])

    # Mixed labeled and unlabeled batches
    b_lab = ls.PairedBatch([1, 2, 3], c1, {"pgd": c1}, labels=[0, 1, 2])
    b_unlab = ls.PairedBatch([4, 5], c2, {"pgd": c2}, labels=None)
    with pytest.raises(ValueError, match="mixed labeled and unlabeled"):
        ls.evaluate(model, [b_lab, b_unlab], layers=["relu1", "fc"])

    # Verify zero dangling hooks after all errors
    for _, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0


def test_input_space_and_excluded_zero_ratios():
    torch.manual_seed(41)
    model = SmallCNN().eval()
    clean = torch.rand(4, 1, 8, 8)
    # 2 identical inputs (zero denominator) + 2 perturbed inputs
    pert = clean.clone()
    pert[2:] = (pert[2:] + 0.1).clamp(0, 1)
    scale = lambda x: x * 2.0

    st_pixel = ls.evaluate(
        model,
        [ls.PairedBatch([0, 1, 2, 3], clean, {"pert": pert})],
        layers=["relu1", "fc"],
        preprocess=scale,
        input_space="pixel",
    )
    st_norm = ls.evaluate(
        model,
        [ls.PairedBatch([0, 1, 2, 3], clean, {"pert": pert})],
        layers=["relu1", "fc"],
        preprocess=scale,
        input_space="normalized",
    )

    assert st_pixel.manifest["input_space"] == "pixel"
    assert st_norm.manifest["input_space"] == "normalized"
    # Normalized input distance should be 2x pixel input distance
    p_in = [r.input_linf for r in st_pixel.rows if r.site_id == "input" and r.sample_id == 2][0]
    n_in = [r.input_linf for r in st_norm.rows if r.site_id == "input" and r.sample_id == 2][0]
    assert n_in == pytest.approx(2.0 * p_in, rel=1e-5)

    # Identical samples have zero relu1 distance -> excluded from last/first ratio
    ratios = st_pixel.ratios()
    assert ratios["pert"]["l2"]["first_site"] == "relu1"
    assert ratios["pert"]["l2"]["last_site"] == "fc"
    assert ratios["pert"]["l2"]["n_total"] == 4
    assert ratios["pert"]["l2"]["n_excluded"] == 2
    assert ratios["pert"]["l2"]["n_valid"] == 2
    assert st_pixel.manifest["excluded_ratios"]["pert"]["l2"] == 2


def test_replicate_aggregation_within_image_and_paired_bootstrap(tmp_path: Path):
    torch.manual_seed(51)
    model = SmallCNN().eval()
    n = 10
    clean = torch.rand(n, 1, 8, 8)
    ids = list(range(n))

    # 3 random replicates for "random", 1 replicate for "pgd" (same tensor repeated or distinct)
    batches = []
    pgd_x = (clean + 0.25 * torch.randn_like(clean).sign()).clamp(0, 1)
    for rep in range(3):
        rnd_x = (clean + (0.04 + 0.02 * rep) * torch.randn_like(clean).sign()).clamp(0, 1)
        batches.append(
            ls.PairedBatch(
                sample_ids=ids,
                clean=clean,
                conditions={"pgd": pgd_x, "random": rnd_x},
                replicate=rep,
            )
        )

    study = ls.evaluate(model, batches, layers=["relu1", "relu2", "fc"], seed=51)
    assert len(study.rows) == n * 2 * 3 * 4  # 10 samples * 2 conds * 3 reps * 4 sites (incl input)

    # Save & reload from CSV without rerunning model
    csv_path, manifest_path = study.save(tmp_path)
    reloaded = ls.StudyResult.from_csv(csv_path, manifest_path=manifest_path)

    comp1 = reloaded.paired_summary("pgd", "random", metric="linf", n_bootstrap=200, seed=76)
    comp2 = reloaded.paired_summary("pgd", "random", metric="linf", n_bootstrap=200, seed=76)
    assert comp1 == comp2  # Deterministic seeded paired bootstrap

    fc_comp = [c for c in comp1 if c.site_id == "fc"][0]
    assert fc_comp.n_pairs == n  # Aggregated within each of the 10 images before summarizing!
    assert fc_comp.diff_ci is not None
    assert fc_comp.diff_ci.low <= fc_comp.diff_median <= fc_comp.diff_ci.high
    assert fc_comp.diff_median > 0

    table = reloaded.paired_table("pgd", "random", metric="linf", include_diff=True)
    assert "| fc |" in table
    assert f"/ {n}" in table
