"""Milestone 4: Neuron analysis (unit/channel rankings, ReLU switch rates, spatial maps, and concentration curves).

All quantities are computed on full activation tensors in float64 prior to any
downsampling or preview reduction. Never derives neuron rankings, switch rates,
or spatial maps from pooled previews.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .evaluate import _coerce_batch, _normalize_id, _resolve_replicate
from .hooks import capture_forward, ensure_eval_mode, normalize_site_specs
from .metrics import compute_batch_distances
from .types import PairedBatch, SiteSpec


@dataclass(frozen=True)
class ConcentrationSummary:
    """Concentration and dominance statistics for a nonnegative per-unit energy vector."""

    n_units: int
    is_zero: bool
    top1_share: float | None
    top5_share: float | None
    top10_share: float | None
    top10pct_share: float | None
    k50: int | None
    k80: int | None
    k90: int | None
    k95: int | None
    k80_fraction: float | None
    effective_units: float | None
    effective_fraction: float | None
    gini: float | None
    curve_x: list[float]
    curve_y: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_units": self.n_units,
            "is_zero": self.is_zero,
            "top1_share": self.top1_share,
            "top5_share": self.top5_share,
            "top10_share": self.top10_share,
            "top10pct_share": self.top10pct_share,
            "k50": self.k50,
            "k80": self.k80,
            "k90": self.k90,
            "k95": self.k95,
            "k80_fraction": self.k80_fraction,
            "effective_units": self.effective_units,
            "effective_fraction": self.effective_fraction,
            "gini": self.gini,
            "curve_x": self.curve_x,
            "curve_y": self.curve_y,
        }


@dataclass(frozen=True)
class SwitchRateSummary:
    """ReLU / positive-gate state transition rates between clean and perturbed passes."""

    n_units: int
    is_nonnegative: bool
    switch_rate: float
    turned_on_rate: float
    turned_off_rate: float
    stayed_on_rate: float
    stayed_off_rate: float
    active_clean_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_units": self.n_units,
            "is_nonnegative": self.is_nonnegative,
            "switch_rate": self.switch_rate,
            "turned_on_rate": self.turned_on_rate,
            "turned_off_rate": self.turned_off_rate,
            "stayed_on_rate": self.stayed_on_rate,
            "stayed_off_rate": self.stayed_off_rate,
            "active_clean_rate": self.active_clean_rate,
        }


@dataclass(frozen=True)
class UnitRankEntry:
    """One ranked scalar activation unit within a site."""

    rank: int
    flat_index: int
    coords: tuple[int, ...]
    energy_share: float
    mean_abs_delta: float
    max_abs_delta: float
    mean_signed_delta: float
    switch_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "flat_index": self.flat_index,
            "coords": list(self.coords),
            "energy_share": self.energy_share,
            "mean_abs_delta": self.mean_abs_delta,
            "max_abs_delta": self.max_abs_delta,
            "mean_signed_delta": self.mean_signed_delta,
            "switch_rate": self.switch_rate,
        }


@dataclass(frozen=True)
class ChannelRankEntry:
    """One ranked channel (CHW axis 0) or feature slice (TD axis -1)."""

    rank: int
    channel_index: int
    energy_share: float
    l1_share: float
    mean_l2: float
    mean_linf: float
    switch_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "channel_index": self.channel_index,
            "energy_share": self.energy_share,
            "l1_share": self.l1_share,
            "mean_l2": self.mean_l2,
            "mean_linf": self.mean_linf,
            "switch_rate": self.switch_rate,
        }


@dataclass(frozen=True)
class SpatialMapSummary:
    """Full-resolution [H, W] spatial difference maps for 3D CHW convolutional sites."""

    height: int
    width: int
    l2_map: list[list[float]]
    linf_map: list[list[float]]
    mean_abs_map: list[list[float]]
    switch_rate_map: list[list[float]]
    peak_l2_coords: tuple[int, int]
    peak_linf_coords: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "width": self.width,
            "l2_map": self.l2_map,
            "linf_map": self.linf_map,
            "mean_abs_map": self.mean_abs_map,
            "switch_rate_map": self.switch_rate_map,
            "peak_l2_coords": list(self.peak_l2_coords),
            "peak_linf_coords": list(self.peak_linf_coords),
        }


@dataclass(frozen=True)
class SiteNeuronSummary:
    """Aggregated neuron-level analysis for one (condition, site_id)."""

    condition: str
    site_id: str
    module_path: str
    execution_order: int
    shape: tuple[int, ...]
    numel: int
    n_samples: int
    unit_concentration: ConcentrationSummary
    channel_concentration: ConcentrationSummary | None
    switch_rates: SwitchRateSummary
    top_units: list[UnitRankEntry]
    top_channels: list[ChannelRankEntry]
    spatial_map: SpatialMapSummary | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "site_id": self.site_id,
            "module_path": self.module_path,
            "execution_order": self.execution_order,
            "shape": list(self.shape),
            "numel": self.numel,
            "n_samples": self.n_samples,
            "unit_concentration": self.unit_concentration.to_dict(),
            "channel_concentration": (
                self.channel_concentration.to_dict() if self.channel_concentration is not None else None
            ),
            "switch_rates": self.switch_rates.to_dict(),
            "top_units": [u.to_dict() for u in self.top_units],
            "top_channels": [c.to_dict() for c in self.top_channels],
            "spatial_map": self.spatial_map.to_dict() if self.spatial_map is not None else None,
        }


@dataclass(frozen=True)
class NeuronSampleRow:
    """Per-sample tidy neuron-level concentration and ReLU switching record."""

    sample_id: str | int
    condition: str
    replicate: str | int
    site_id: str
    execution_order: int
    numel: int
    l2: float
    linf: float
    rms: float
    top1_share: float | None
    top5_share: float | None
    top10_share: float | None
    top10pct_share: float | None
    k50: int | None
    k80: int | None
    k90: int | None
    k80_fraction: float | None
    effective_units: float | None
    effective_fraction: float | None
    gini: float | None
    switch_rate: float
    turned_on_rate: float
    turned_off_rate: float
    stayed_on_rate: float
    stayed_off_rate: float
    is_nonnegative: bool

    def to_csv_dict(self) -> dict[str, Any]:
        def _opt(v: Any) -> Any:
            return "" if v is None else repr(v) if isinstance(v, float) else v

        return {
            "sample_id": self.sample_id,
            "condition": self.condition,
            "replicate": self.replicate,
            "site_id": self.site_id,
            "execution_order": self.execution_order,
            "numel": self.numel,
            "l2": repr(self.l2),
            "linf": repr(self.linf),
            "rms": repr(self.rms),
            "top1_share": _opt(self.top1_share),
            "top5_share": _opt(self.top5_share),
            "top10_share": _opt(self.top10_share),
            "top10pct_share": _opt(self.top10pct_share),
            "k50": _opt(self.k50),
            "k80": _opt(self.k80),
            "k90": _opt(self.k90),
            "k80_fraction": _opt(self.k80_fraction),
            "effective_units": _opt(self.effective_units),
            "effective_fraction": _opt(self.effective_fraction),
            "gini": _opt(self.gini),
            "switch_rate": repr(self.switch_rate),
            "turned_on_rate": repr(self.turned_on_rate),
            "turned_off_rate": repr(self.turned_off_rate),
            "stayed_on_rate": repr(self.stayed_on_rate),
            "stayed_off_rate": repr(self.stayed_off_rate),
            "is_nonnegative": "true" if self.is_nonnegative else "false",
        }


NEURON_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "condition",
    "replicate",
    "site_id",
    "execution_order",
    "numel",
    "l2",
    "linf",
    "rms",
    "top1_share",
    "top5_share",
    "top10_share",
    "top10pct_share",
    "k50",
    "k80",
    "k90",
    "k80_fraction",
    "effective_units",
    "effective_fraction",
    "gini",
    "switch_rate",
    "turned_on_rate",
    "turned_off_rate",
    "stayed_on_rate",
    "stayed_off_rate",
    "is_nonnegative",
)


def compute_concentration(energies: np.ndarray, *, max_curve_points: int = 65) -> ConcentrationSummary:
    """Compute dominance & concentration metrics on nonnegative per-unit contributions (e.g. Δ²).

    Handles zero-energy inputs cleanly by setting ``is_zero=True`` and dominance
    scalars to ``None`` rather than dividing by zero.
    """
    arr = np.asarray(energies, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        raise ValueError("energies must be nonempty.")
    if np.any(arr < 0):
        raise ValueError("energies must be nonnegative.")

    total = float(arr.sum())
    if total == 0.0:
        return ConcentrationSummary(
            n_units=n,
            is_zero=True,
            top1_share=None,
            top5_share=None,
            top10_share=None,
            top10pct_share=None,
            k50=None,
            k80=None,
            k90=None,
            k95=None,
            k80_fraction=None,
            effective_units=None,
            effective_fraction=None,
            gini=None,
            curve_x=[0.0, 1.0],
            curve_y=[0.0, 0.0],
        )

    desc = np.sort(arr)[::-1]
    shares = desc / total
    cum = np.cumsum(desc) / total
    cum[-1] = 1.0

    def _k_for(threshold: float) -> int:
        idx = int(np.searchsorted(cum, threshold - 1e-12, side="left"))
        return min(n, idx + 1)

    top1 = float(cum[0])
    top5 = float(cum[min(5, n) - 1])
    top10 = float(cum[min(10, n) - 1])
    top10pct = float(cum[max(1, math.ceil(0.10 * n)) - 1])
    k50 = _k_for(0.50)
    k80 = _k_for(0.80)
    k90 = _k_for(0.90)
    k95 = _k_for(0.95)

    eff = float(1.0 / float(np.sum(shares * shares)))
    eff = max(1.0, min(float(n), eff))
    eff_frac = eff / float(n)

    # Exact discrete Gini on ascending sorted values: 0 for uniform, (n-1)/n for 1-hot
    asc = desc[::-1]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * ranks - n - 1.0) * asc) / (n * total))
    gini = max(0.0, min(1.0, gini))

    # Downsample cumulative curve cleanly while preserving exact start, k=1, and end
    if n <= max_curve_points:
        ks = np.arange(1, n + 1, dtype=np.int64)
    else:
        grid = np.unique(
            np.concatenate(
                [
                    np.asarray([1, n], dtype=np.int64),
                    np.rint(np.linspace(1, n, max_curve_points)).astype(np.int64),
                ]
            )
        )
        ks = grid

    curve_x = [0.0] + [float(k / n) for k in ks]
    curve_y = [0.0] + [float(cum[k - 1]) for k in ks]

    return ConcentrationSummary(
        n_units=n,
        is_zero=False,
        top1_share=top1,
        top5_share=top5,
        top10_share=top10,
        top10pct_share=top10pct,
        k50=k50,
        k80=k80,
        k90=k90,
        k95=k95,
        k80_fraction=float(k80 / n),
        effective_units=eff,
        effective_fraction=eff_frac,
        gini=gini,
        curve_x=curve_x,
        curve_y=curve_y,
    )


def compute_switch_rates(
    clean: np.ndarray,
    perturbed: np.ndarray,
    *,
    tol: float = 0.0,
) -> SwitchRateSummary:
    """Compute ReLU / positive-gate switch rates for a single activation tensor pair."""
    a = np.asarray(clean, dtype=np.float64).reshape(-1)
    b = np.asarray(perturbed, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("clean and perturbed must have the same nonempty shape.")
    n = int(a.size)
    c_on = a > tol
    p_on = b > tol
    turned_on = float(np.sum((~c_on) & p_on)) / n
    turned_off = float(np.sum(c_on & (~p_on))) / n
    stayed_on = float(np.sum(c_on & p_on)) / n
    stayed_off = float(np.sum((~c_on) & (~p_on))) / n
    return SwitchRateSummary(
        n_units=n,
        is_nonnegative=bool(float(a.min()) >= 0.0 and float(b.min()) >= 0.0),
        switch_rate=turned_on + turned_off,
        turned_on_rate=turned_on,
        turned_off_rate=turned_off,
        stayed_on_rate=stayed_on,
        stayed_off_rate=stayed_off,
        active_clean_rate=float(np.sum(c_on)) / n,
    )


class _SiteAccumulator:
    """Memory-efficient float64 running accumulator for one (condition, site_id)."""

    def __init__(
        self,
        condition: str,
        site_id: str,
        module_path: str,
        execution_order: int,
        shape: tuple[int, ...],
    ) -> None:
        self.condition = condition
        self.site_id = site_id
        self.module_path = module_path
        self.execution_order = execution_order
        self.shape = shape
        self.numel = math.prod(shape)
        self.n_samples = 0

        self.sum_abs = np.zeros(shape, dtype=np.float64)
        self.sum_sq = np.zeros(shape, dtype=np.float64)
        self.sum_signed = np.zeros(shape, dtype=np.float64)
        self.max_abs = np.zeros(shape, dtype=np.float64)
        self.sum_turned_on = np.zeros(shape, dtype=np.int64)
        self.sum_turned_off = np.zeros(shape, dtype=np.int64)
        self.sum_stayed_on = np.zeros(shape, dtype=np.int64)
        self.sum_stayed_off = np.zeros(shape, dtype=np.int64)
        self.min_value = float("inf")

        # Channel-level running sums (axis 0 for CHW, axis -1 for TD, None for 1D)
        if len(shape) == 3:
            self.n_channels: int | None = shape[0]
            self.channel_axis: int | None = 0
            self.spatial_sum_l2: np.ndarray | None = np.zeros((shape[1], shape[2]), dtype=np.float64)
            self.spatial_sum_linf: np.ndarray | None = np.zeros((shape[1], shape[2]), dtype=np.float64)
            self.spatial_sum_mean_abs: np.ndarray | None = np.zeros((shape[1], shape[2]), dtype=np.float64)
            self.spatial_sum_switch: np.ndarray | None = np.zeros((shape[1], shape[2]), dtype=np.float64)
        elif len(shape) == 2:
            self.n_channels = shape[1]
            self.channel_axis = 1
            self.spatial_sum_l2 = None
            self.spatial_sum_linf = None
            self.spatial_sum_mean_abs = None
            self.spatial_sum_switch = None
        else:
            self.n_channels = None
            self.channel_axis = None
            self.spatial_sum_l2 = None
            self.spatial_sum_linf = None
            self.spatial_sum_mean_abs = None
            self.spatial_sum_switch = None

        self.ch_sum_l2 = np.zeros(self.n_channels, dtype=np.float64) if self.n_channels else None
        self.ch_sum_linf = np.zeros(self.n_channels, dtype=np.float64) if self.n_channels else None

    def update(self, clean_batch: np.ndarray, pert_batch: np.ndarray, *, tol: float = 0.0) -> None:
        bsz = int(clean_batch.shape[0])
        self.n_samples += bsz
        diff = pert_batch - clean_batch
        abs_diff = np.abs(diff)
        sq_diff = diff * diff

        self.sum_abs += abs_diff.sum(axis=0)
        self.sum_sq += sq_diff.sum(axis=0)
        self.sum_signed += diff.sum(axis=0)
        self.max_abs = np.maximum(self.max_abs, abs_diff.max(axis=0))

        c_on = clean_batch > tol
        p_on = pert_batch > tol
        t_on = (~c_on) & p_on
        t_off = c_on & (~p_on)
        s_on = c_on & p_on
        s_off = (~c_on) & (~p_on)

        self.sum_turned_on += t_on.sum(axis=0)
        self.sum_turned_off += t_off.sum(axis=0)
        self.sum_stayed_on += s_on.sum(axis=0)
        self.sum_stayed_off += s_off.sum(axis=0)
        self.min_value = min(self.min_value, float(clean_batch.min()), float(pert_batch.min()))

        if len(self.shape) == 3 and self.ch_sum_l2 is not None and self.ch_sum_linf is not None:
            # clean_batch: [B, C, H, W]
            self.ch_sum_l2 += np.sqrt(sq_diff.sum(axis=(2, 3))).sum(axis=0)
            self.ch_sum_linf += abs_diff.max(axis=(2, 3)).sum(axis=0)
            assert self.spatial_sum_l2 is not None
            assert self.spatial_sum_linf is not None
            assert self.spatial_sum_mean_abs is not None
            assert self.spatial_sum_switch is not None
            self.spatial_sum_l2 += np.sqrt(sq_diff.sum(axis=1)).sum(axis=0)
            self.spatial_sum_linf += abs_diff.max(axis=1).sum(axis=0)
            self.spatial_sum_mean_abs += abs_diff.mean(axis=1).sum(axis=0)
            self.spatial_sum_switch += (t_on | t_off).mean(axis=1).sum(axis=0)
        elif len(self.shape) == 2 and self.ch_sum_l2 is not None and self.ch_sum_linf is not None:
            # clean_batch: [B, T, D] -> channel_axis=1 (feature dim D)
            self.ch_sum_l2 += np.sqrt(sq_diff.sum(axis=1)).sum(axis=0)
            self.ch_sum_linf += abs_diff.max(axis=1).sum(axis=0)

    def finalize(self, *, top_k: int = 10) -> SiteNeuronSummary:
        n = max(1, self.n_samples)
        flat_sq = self.sum_sq.reshape(-1)
        flat_abs = self.sum_abs.reshape(-1)
        flat_signed = self.sum_signed.reshape(-1)
        flat_max = self.max_abs.reshape(-1)
        flat_sw = (self.sum_turned_on + self.sum_turned_off).reshape(-1) / float(n)

        unit_conc = compute_concentration(flat_sq)
        total_sq = float(flat_sq.sum())
        order = np.argsort(-flat_sq, kind="stable")[: min(top_k, self.numel)]
        top_units: list[UnitRankEntry] = []
        for rank_idx, flat_i in enumerate(order.tolist(), start=1):
            coords = tuple(int(c) for c in np.unravel_index(flat_i, self.shape))
            share = float(flat_sq[flat_i] / total_sq) if total_sq > 0.0 else 0.0
            top_units.append(
                UnitRankEntry(
                    rank=rank_idx,
                    flat_index=int(flat_i),
                    coords=coords,
                    energy_share=share,
                    mean_abs_delta=float(flat_abs[flat_i] / n),
                    max_abs_delta=float(flat_max[flat_i]),
                    mean_signed_delta=float(flat_signed[flat_i] / n),
                    switch_rate=float(flat_sw[flat_i]),
                )
            )

        # Channel / feature-slice ranking & concentration
        top_channels: list[ChannelRankEntry] = []
        channel_conc: ConcentrationSummary | None = None
        if self.n_channels is not None and self.ch_sum_l2 is not None and self.ch_sum_linf is not None:
            if len(self.shape) == 3:
                ch_sq = self.sum_sq.sum(axis=(1, 2))
                ch_abs = self.sum_abs.sum(axis=(1, 2))
                ch_sw = (self.sum_turned_on + self.sum_turned_off).mean(axis=(1, 2)) / float(n)
            else:
                ch_sq = self.sum_sq.sum(axis=0)
                ch_abs = self.sum_abs.sum(axis=0)
                ch_sw = (self.sum_turned_on + self.sum_turned_off).mean(axis=0) / float(n)

            channel_conc = compute_concentration(ch_sq)
            total_abs = float(ch_abs.sum())
            ch_order = np.argsort(-ch_sq, kind="stable")[: min(top_k, self.n_channels)]
            for rank_idx, ch_i in enumerate(ch_order.tolist(), start=1):
                top_channels.append(
                    ChannelRankEntry(
                        rank=rank_idx,
                        channel_index=int(ch_i),
                        energy_share=float(ch_sq[ch_i] / total_sq) if total_sq > 0.0 else 0.0,
                        l1_share=float(ch_abs[ch_i] / total_abs) if total_abs > 0.0 else 0.0,
                        mean_l2=float(self.ch_sum_l2[ch_i] / n),
                        mean_linf=float(self.ch_sum_linf[ch_i] / n),
                        switch_rate=float(ch_sw[ch_i]),
                    )
                )

        # Spatial maps for 3D CHW layers
        spatial_map: SpatialMapSummary | None = None
        if (
            len(self.shape) == 3
            and self.spatial_sum_l2 is not None
            and self.spatial_sum_linf is not None
            and self.spatial_sum_mean_abs is not None
            and self.spatial_sum_switch is not None
        ):
            l2_m = self.spatial_sum_l2 / float(n)
            linf_m = self.spatial_sum_linf / float(n)
            abs_m = self.spatial_sum_mean_abs / float(n)
            sw_m = self.spatial_sum_switch / float(n)
            pk_l2 = tuple(int(c) for c in np.unravel_index(int(np.argmax(l2_m)), l2_m.shape))
            pk_linf = tuple(int(c) for c in np.unravel_index(int(np.argmax(linf_m)), linf_m.shape))
            spatial_map = SpatialMapSummary(
                height=int(self.shape[1]),
                width=int(self.shape[2]),
                l2_map=l2_m.tolist(),
                linf_map=linf_m.tolist(),
                mean_abs_map=abs_m.tolist(),
                switch_rate_map=sw_m.tolist(),
                peak_l2_coords=(pk_l2[0], pk_l2[1]),
                peak_linf_coords=(pk_linf[0], pk_linf[1]),
            )

        denom = float(n * self.numel)
        t_on_r = float(self.sum_turned_on.sum()) / denom
        t_off_r = float(self.sum_turned_off.sum()) / denom
        s_on_r = float(self.sum_stayed_on.sum()) / denom
        s_off_r = float(self.sum_stayed_off.sum()) / denom
        sw_summary = SwitchRateSummary(
            n_units=self.numel,
            is_nonnegative=bool(self.min_value >= 0.0),
            switch_rate=t_on_r + t_off_r,
            turned_on_rate=t_on_r,
            turned_off_rate=t_off_r,
            stayed_on_rate=s_on_r,
            stayed_off_rate=s_off_r,
            active_clean_rate=t_off_r + s_on_r,
        )

        return SiteNeuronSummary(
            condition=self.condition,
            site_id=self.site_id,
            module_path=self.module_path,
            execution_order=self.execution_order,
            shape=self.shape,
            numel=self.numel,
            n_samples=self.n_samples,
            unit_concentration=unit_conc,
            channel_concentration=channel_conc,
            switch_rates=sw_summary,
            top_units=top_units,
            top_channels=top_channels,
            spatial_map=spatial_map,
        )


@dataclass
class NeuronStudyResult:
    """Dataset- or single-pair neuron-level analysis result with plotting & serialization."""

    model_name: str
    conditions: list[str]
    sites: list[str]
    summaries: dict[tuple[str, str], SiteNeuronSummary]
    sample_rows: list[NeuronSampleRow]

    def site_summary(self, condition: str, site_id: str) -> SiteNeuronSummary:
        key = (condition, site_id)
        if key not in self.summaries:
            raise KeyError(f"Unknown (condition, site_id)={key!r}.")
        return self.summaries[key]

    def to_csv(self, path: str | Path) -> Path:
        """Write tidy per-sample neuron concentration & switch-rate measurements."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(NEURON_CSV_COLUMNS))
            writer.writeheader()
            for row in self.sample_rows:
                writer.writerow(row.to_csv_dict())
        return out

    def to_summary_json(self, path: str | Path) -> Path:
        """Write full aggregated unit/channel rankings, switch rates, spatial maps, and curves."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "model_name": self.model_name,
            "conditions": self.conditions,
            "sites": self.sites,
            "summaries": {
                f"{cond}|{site}": s.to_dict() for (cond, site), s in self.summaries.items()
            },
        }
        out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return out

    def save(
        self,
        directory: str | Path,
        *,
        csv_name: str = "neuron_measurements.csv",
        summary_name: str = "neuron_summary.json",
    ) -> tuple[Path, Path]:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        return self.to_csv(root / csv_name), self.to_summary_json(root / summary_name)

    def paired_neuron_summary(
        self,
        condition_a: str,
        condition_b: str,
        *,
        metric: str = "switch_rate",
    ) -> list[dict[str, Any]]:
        """Compare per-sample neuron metrics (e.g. ``switch_rate``, ``gini``, ``k80_fraction``, ``effective_fraction``) paired by sample_id."""
        valid_metrics = {
            "switch_rate",
            "turned_on_rate",
            "turned_off_rate",
            "top1_share",
            "top10pct_share",
            "k80_fraction",
            "effective_fraction",
            "gini",
        }
        if metric not in valid_metrics:
            raise ValueError(f"Unknown neuron metric {metric!r}; choose from {sorted(valid_metrics)}.")

        per_site: dict[str, dict[str, dict[str | int, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        for r in self.sample_rows:
            if r.condition not in (condition_a, condition_b):
                continue
            val = getattr(r, metric)
            if val is None:
                continue
            per_site[r.site_id][r.condition][r.sample_id].append(float(val))

        results: list[dict[str, Any]] = []
        for site_id in self.sites:
            cmap = per_site.get(site_id, {})
            ids = sorted(
                set(cmap.get(condition_a, {}).keys()) & set(cmap.get(condition_b, {}).keys()),
                key=lambda x: (isinstance(x, str), str(x)),
            )
            if not ids:
                continue
            arr_a = np.asarray([np.median(cmap[condition_a][i]) for i in ids], dtype=np.float64)
            arr_b = np.asarray([np.median(cmap[condition_b][i]) for i in ids], dtype=np.float64)
            diffs = arr_a - arr_b
            results.append(
                {
                    "site_id": site_id,
                    "metric": metric,
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "n_pairs": len(ids),
                    "median_a": float(np.median(arr_a)),
                    "median_b": float(np.median(arr_b)),
                    "diff_median": float(np.median(diffs)),
                    "n_a_greater_b": int(np.sum(arr_a > arr_b)),
                }
            )
        return results

    def plot_concentration(
        self,
        site_id: str,
        *,
        conditions: Sequence[str] | None = None,
        level: str = "unit",
        title: str | None = None,
        width: int = 860,
        height: int = 420,
        engine: str = "auto",
    ):
        """Plot cumulative concentration curve(s) showing whether a few or many units dominate."""
        from .figures import plot_concentration as _plot_concentration

        return _plot_concentration(
            self,
            site_id,
            conditions=conditions,
            level=level,
            title=title,
            width=width,
            height=height,
            engine=engine,
        )

    def plot_channel_ranking(
        self,
        site_id: str,
        *,
        condition: str | None = None,
        top_k: int = 10,
        title: str | None = None,
        width: int = 860,
        height: int | None = None,
        engine: str = "auto",
    ):
        """Plot top-K channels (or units for 1D layers) ranked by share of squared ℓ₂ difference."""
        from .figures import plot_channel_ranking as _plot_channel_ranking

        return _plot_channel_ranking(
            self,
            site_id,
            condition=condition or self.conditions[0],
            top_k=top_k,
            title=title,
            width=width,
            height=height,
            engine=engine,
        )

    def plot_switch_rates(
        self,
        *,
        conditions: Sequence[str] | None = None,
        site_labels: Mapping[str, str] | None = None,
        nonnegative_only: bool = False,
        title: str | None = None,
        width: int = 860,
        height: int = 410,
        engine: str = "auto",
    ):
        """Plot layer-by-layer ReLU gate switch rates across conditions."""
        from .figures import plot_switch_rates as _plot_switch_rates

        return _plot_switch_rates(
            self,
            conditions=conditions,
            site_labels=site_labels,
            nonnegative_only=nonnegative_only,
            title=title,
            width=width,
            height=height,
            engine=engine,
        )

    def plot_spatial_map(
        self,
        site_id: str,
        *,
        conditions: Sequence[str] | None = None,
        map_kind: str = "l2",
        title: str | None = None,
        width: int = 860,
        height: int = 390,
        engine: str = "auto",
    ):
        """Plot full-resolution [H, W] spatial maps across conditions for a 3D CHW conv site."""
        from .figures import plot_spatial_map as _plot_spatial_map

        return _plot_spatial_map(
            self,
            site_id,
            conditions=conditions,
            map_kind=map_kind,
            title=title,
            width=width,
            height=height,
            engine=engine,
        )


@torch.no_grad()
def evaluate_neurons(
    model: nn.Module,
    batches: Iterable[PairedBatch | Mapping[str, Any]],
    layers: Sequence[str | SiteSpec],
    *,
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    model_name: str | None = None,
    top_k: int = 10,
    relu_tol: float = 0.0,
    output_selector: Callable[..., torch.Tensor] | None = None,
) -> NeuronStudyResult:
    """Evaluate unit/channel rankings, ReLU switch rates, spatial maps, and concentration curves.

    Processes one aligned batch at a time with guaranteed hook cleanup on errors,
    computing every statistic on full activation tensors in float64.
    """
    ensure_eval_mode(model)
    specs = normalize_site_specs(model, layers)

    accumulators: dict[tuple[str, str], _SiteAccumulator] = {}
    sample_rows: list[NeuronSampleRow] = []
    seen_keys: set[tuple[str | int, str, str | int]] = set()
    expected_conditions: tuple[str, ...] | None = None
    expected_site_ids: list[str] | None = None
    n_batches = 0

    for batch_idx, raw_batch in enumerate(batches):
        batch = _coerce_batch(raw_batch)
        n_batches += 1
        clean = batch.clean
        if not isinstance(clean, torch.Tensor) or clean.ndim < 2 or clean.shape[0] < 1:
            raise ValueError(f"Batch {batch_idx}: clean must be a nonempty batch-first Tensor.")
        bsz = int(clean.shape[0])
        sample_ids = [_normalize_id(sid) for sid in batch.sample_ids]
        if len(sample_ids) != bsz or len(set(sample_ids)) != bsz:
            raise ValueError(f"Batch {batch_idx}: sample_ids must have {bsz} unique entries.")

        if not batch.conditions:
            raise ValueError(f"Batch {batch_idx}: conditions mapping must be nonempty.")
        cond_names = tuple(batch.conditions.keys())
        if expected_conditions is None:
            expected_conditions = cond_names
        elif set(cond_names) != set(expected_conditions):
            raise ValueError(f"Batch {batch_idx}: inconsistent conditions.")

        cond_reps: dict[str, str | int] = {}
        for cond_name in expected_conditions:
            pert = batch.conditions[cond_name]
            if not isinstance(pert, torch.Tensor) or pert.shape != clean.shape:
                raise ValueError(f"Batch {batch_idx}, condition {cond_name!r}: shape mismatch.")
            rep = _resolve_replicate(batch.replicate, cond_name)
            cond_reps[cond_name] = rep
            for sid in sample_ids:
                if (sid, cond_name, rep) in seen_keys:
                    raise ValueError(f"Duplicate paired key ({sid!r}, {cond_name!r}, {rep!r}).")

        clean_pass = capture_forward(
            model,
            clean,
            specs,
            preprocess=preprocess,
            output_selector=output_selector,
            min_calls=1,
            max_calls=None,
            require_logits=False,
        )
        clean_site_ids = [s.site_id for s in clean_pass.sites]
        if expected_site_ids is None:
            expected_site_ids = clean_site_ids
        elif clean_site_ids != expected_site_ids:
            raise ValueError(f"Batch {batch_idx}: clean module call sequence changed.")

        for cond_name in expected_conditions:
            pert = batch.conditions[cond_name]
            rep = cond_reps[cond_name]
            pert_pass = capture_forward(
                model,
                pert,
                specs,
                preprocess=preprocess,
                output_selector=output_selector,
                min_calls=1,
                max_calls=None,
                require_logits=False,
            )
            if [s.site_id for s in pert_pass.sites] != clean_site_ids:
                raise ValueError(
                    f"Batch {batch_idx}, condition {cond_name!r}: module call sequence differs from clean pass."
                )

            for sid in sample_ids:
                seen_keys.add((sid, cond_name, rep))

            for site_c, site_p in zip(clean_pass.sites, pert_pass.sites):
                if site_c.tensor.shape != site_p.tensor.shape:
                    raise ValueError(f"Shape mismatch at site {site_c.site_id!r}.")
                a_np = site_c.tensor.to(dtype=torch.float64).numpy()
                b_np = site_p.tensor.to(dtype=torch.float64).numpy()
                sample_shape = tuple(int(d) for d in a_np.shape[1:])
                key = (cond_name, site_c.site_id)
                if key not in accumulators:
                    accumulators[key] = _SiteAccumulator(
                        condition=cond_name,
                        site_id=site_c.site_id,
                        module_path=site_c.module_path,
                        execution_order=site_c.execution_order,
                        shape=sample_shape,
                    )
                accumulators[key].update(a_np, b_np, tol=relu_tol)

                l2s, linfs, rmss, _, numel = compute_batch_distances(site_c.tensor, site_p.tensor)
                for i in range(bsz):
                    diff_i = b_np[i] - a_np[i]
                    conc_i = compute_concentration(diff_i * diff_i)
                    sw_i = compute_switch_rates(a_np[i], b_np[i], tol=relu_tol)
                    sample_rows.append(
                        NeuronSampleRow(
                            sample_id=sample_ids[i],
                            condition=cond_name,
                            replicate=rep,
                            site_id=site_c.site_id,
                            execution_order=site_c.execution_order,
                            numel=numel,
                            l2=l2s[i],
                            linf=linfs[i],
                            rms=rmss[i],
                            top1_share=conc_i.top1_share,
                            top5_share=conc_i.top5_share,
                            top10_share=conc_i.top10_share,
                            top10pct_share=conc_i.top10pct_share,
                            k50=conc_i.k50,
                            k80=conc_i.k80,
                            k90=conc_i.k90,
                            k80_fraction=conc_i.k80_fraction,
                            effective_units=conc_i.effective_units,
                            effective_fraction=conc_i.effective_fraction,
                            gini=conc_i.gini,
                            switch_rate=sw_i.switch_rate,
                            turned_on_rate=sw_i.turned_on_rate,
                            turned_off_rate=sw_i.turned_off_rate,
                            stayed_on_rate=sw_i.stayed_on_rate,
                            stayed_off_rate=sw_i.stayed_off_rate,
                            is_nonnegative=sw_i.is_nonnegative,
                        )
                    )

    if n_batches == 0:
        raise ValueError("batches iterable yielded zero batches.")

    summaries = {key: acc.finalize(top_k=top_k) for key, acc in accumulators.items()}
    return NeuronStudyResult(
        model_name=model_name or type(model).__name__,
        conditions=list(expected_conditions or ()),
        sites=list(expected_site_ids or ()),
        summaries=summaries,
        sample_rows=sample_rows,
    )


@torch.no_grad()
def analyze_neurons(
    model: nn.Module,
    clean: torch.Tensor,
    perturbed: torch.Tensor | Mapping[str, torch.Tensor],
    layers: Sequence[str | SiteSpec],
    *,
    condition_name: str = "perturbed",
    preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    model_name: str | None = None,
    top_k: int = 10,
    relu_tol: float = 0.0,
    output_selector: Callable[..., torch.Tensor] | None = None,
) -> NeuronStudyResult:
    """Convenience wrapper for single-pair (or single-batch) neuron analysis."""
    cond_map = (
        dict(perturbed)
        if isinstance(perturbed, Mapping)
        else {condition_name: perturbed}
    )
    bsz = int(clean.shape[0])
    batch = PairedBatch(
        sample_ids=list(range(bsz)),
        clean=clean,
        conditions=cond_map,
    )
    return evaluate_neurons(
        model,
        [batch],
        layers,
        preprocess=preprocess,
        model_name=model_name,
        top_k=top_k,
        relu_tol=relu_tol,
        output_selector=output_selector,
    )
