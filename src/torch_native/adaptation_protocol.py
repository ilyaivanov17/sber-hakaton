"""Leakage-safe helpers for P7 M0–M5 transfer modes.

These helpers deliberately separate calibration selection (labels allowed only
for the explicitly selected calibration subset), label-free target-batch
statistics, and evaluation metrics. No function that computes alignment stats or
fits an affine map accepts evaluation labels. No production preprocessing or
checkpoint code is changed.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import torch

from src.torch_native.contracts import CLASS_NAMES, SIGNAL_ROWS
from src.torch_native.normalization import NormalizerState, fit_normalizer

CALIBRATION_CLASSES_ALL = tuple(CLASS_NAMES)
CALIBRATION_ANALYTES = tuple(name for name in CLASS_NAMES if name != "air")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")


def select_other_packs(evaluated_pack: str, packs: Sequence[str] = PACKS) -> tuple[str, ...]:
    """M1 must never use the evaluated Pack for fitting its cross-Pack map."""
    if evaluated_pack not in packs:
        raise ValueError(f"Evaluated Pack {evaluated_pack!r} is not in {tuple(packs)}.")
    return tuple(pack for pack in packs if pack != evaluated_pack)


@dataclass(frozen=True)
class CalibrationSplit:
    calibration_pool_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]


@dataclass(frozen=True)
class AffineMap:
    slope: torch.Tensor  # [36], float32
    intercept: torch.Tensor  # [36], float32
    valid_rows: tuple[bool, ...]  # fitted per signal row


def select_calibration_pool(
    sample_ids: Sequence[str],
    class_labels: Sequence[str],
    *,
    k_max: int,
    seed: int,
) -> CalibrationSplit:
    """Reserve up to k_max rows per class for calibration; return disjoint eval IDs.

    The evaluation cohort is the complement of the reserved pool and is kept
    constant across M3/M4/M5 budgets for a given repeat. Labels are used only to
    stratify this pool; they are not passed to target-batch statistics.
    """
    if len(sample_ids) != len(class_labels):
        raise ValueError("sample_ids and class_labels must have equal length.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique.")
    if k_max <= 0:
        raise ValueError("k_max must be positive.")
    groups: dict[str, list[str]] = defaultdict(list)
    for sample_id, label in zip(sample_ids, class_labels):
        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown class label {label!r}.")
        groups[label].append(sample_id)
    for class_name in CLASS_NAMES:
        if len(groups[class_name]) <= k_max:
            raise ValueError(
                f"Class {class_name!r} has {len(groups[class_name])} rows; "
                f"need more than k_max={k_max} to keep a non-empty evaluation cohort."
            )
    rng = random.Random(seed)
    pool: list[str] = []
    for class_name in CLASS_NAMES:
        shuffled = list(groups[class_name])
        rng.shuffle(shuffled)
        pool.extend(shuffled[:k_max])
    pool_set = set(pool)
    evaluation = tuple(sample_id for sample_id in sample_ids if sample_id not in pool_set)
    # Preserve pool ordering by class/rank for nested K subsets.
    pool_ordered = []
    for class_name in CLASS_NAMES:
        pool_ordered.extend(
            sample_id for sample_id in pool if sample_id in groups[class_name]
        )
    if not evaluation:
        raise ValueError("Calibration pool leaves an empty evaluation cohort.")
    return CalibrationSplit(
        calibration_pool_ids=tuple(pool_ordered),
        evaluation_ids=evaluation,
    )


def select_calibration_budget(
    pool_ids: Sequence[str],
    class_labels: Sequence[str],
    *,
    classes: Sequence[str],
    k: int,
) -> tuple[str, ...]:
    """Take the first k pool rows per requested class (nested K subsets)."""
    if k <= 0:
        raise ValueError("k must be positive.")
    allowed = set(classes)
    if not allowed or not allowed.issubset(set(CLASS_NAMES)):
        raise ValueError(f"classes must be a non-empty subset of {CLASS_NAMES}.")
    label_by_id = dict(zip(pool_ids, class_labels))
    selected: list[str] = []
    for class_name in CLASS_NAMES:
        if class_name not in allowed:
            continue
        class_rows = [sample_id for sample_id in pool_ids if label_by_id[sample_id] == class_name]
        if len(class_rows) < k:
            raise ValueError(
                f"Calibration pool has {len(class_rows)} rows for {class_name!r}; cannot select k={k}."
            )
        selected.extend(class_rows[:k])
    return tuple(selected)


def sample_channel_means(features: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Per-sample per-signal-row mean over mask-true points; NaN when unsupported."""
    if features.ndim != 3 or masks.ndim != 4:
        raise ValueError("features must be [N,36,100] and masks [N,2,17,100].")
    n = features.shape[0]
    means = torch.full((n, features.shape[1]), float("nan"), dtype=torch.float64)
    for row in SIGNAL_ROWS:
        direction = 0 if row < 17 else 1
        channel = row if row < 17 else row - 18
        valid = masks[:, direction, channel, :]
        counts = valid.sum(dim=1)
        selected = torch.where(valid, features[:, row, :].double(), torch.zeros_like(features[:, row, :], dtype=torch.float64))
        sums = selected.sum(dim=1)
        supported = counts > 0
        means[supported, row] = sums[supported] / counts[supported].double()
    return means


def fit_affine_target_to_source(
    source_sample_means: torch.Tensor,
    target_sample_means: torch.Tensor,
    *,
    min_pairs: int = 5,
) -> AffineMap:
    """Fit per-row source ≈ slope * target + intercept from paired sample means."""
    if source_sample_means.shape != target_sample_means.shape:
        raise ValueError("source and target sample-mean matrices must have equal shape.")
    if source_sample_means.shape[1] != 36:
        raise ValueError("sample-mean matrices must have 36 rows.")
    slope = torch.ones(36, dtype=torch.float32)
    intercept = torch.zeros(36, dtype=torch.float32)
    valid_rows: list[bool] = [False] * 36
    src = source_sample_means.detach().double().cpu()
    tgt = target_sample_means.detach().double().cpu()
    for row in SIGNAL_ROWS:
        mask = torch.isfinite(src[:, row]) & torch.isfinite(tgt[:, row])
        if int(mask.sum().item()) < min_pairs:
            continue
        t = tgt[mask, row]
        s = src[mask, row]
        t_mean = float(t.mean().item())
        s_mean = float(s.mean().item())
        centered_t = t - t_mean
        denominator = float((centered_t * centered_t).sum().item())
        if denominator < 1e-15:
            continue
        a = float((centered_t * (s - s_mean)).sum().item() / denominator)
        b = s_mean - a * t_mean
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a) < 1e-12:
            continue
        slope[row] = torch.tensor(a, dtype=torch.float32)
        intercept[row] = torch.tensor(b, dtype=torch.float32)
        valid_rows[row] = True
    return AffineMap(slope=slope, intercept=intercept, valid_rows=tuple(valid_rows))


def apply_affine_target_to_source(
    features: torch.Tensor,
    masks: torch.Tensor,
    affine: AffineMap,
) -> torch.Tensor:
    """Apply target→source affine map; keep mask rows and sentinels intact."""
    if features.ndim != 3 or masks.ndim != 4:
        raise ValueError("features must be [N,36,100] and masks [N,2,17,100].")
    out = features.clone()
    for row in SIGNAL_ROWS:
        if not affine.valid_rows[row]:
            continue
        direction = 0 if row < 17 else 1
        channel = row if row < 17 else row - 18
        valid = masks[:, direction, channel, :]
        slope = float(affine.slope[row])
        intercept = float(affine.intercept[row])
        transformed = slope * features[:, row, :] + intercept
        out[:, row, :] = torch.where(valid, transformed, torch.zeros_like(transformed))
    return out


def target_batch_statistics(
    features: torch.Tensor,
    masks: torch.Tensor,
    indices: Sequence[int],
) -> NormalizerState:
    """Fit target-batch per-row stats from features/masks only (no labels/metadata)."""
    if not indices:
        raise ValueError("indices must be non-empty.")
    index_tensor = torch.tensor(list(indices), dtype=torch.long, device=features.device)
    selected_features = features.index_select(0, index_tensor)
    selected_masks = masks.index_select(0, index_tensor)
    if not bool(selected_masks.any().item()):
        raise ValueError("Selected target batch has no feature support.")
    return fit_normalizer(selected_features, feature_mask=selected_masks)


def align_target_to_source(
    features: torch.Tensor,
    masks: torch.Tensor,
    target_stats: NormalizerState,
    source_normalizer: NormalizerState,
) -> torch.Tensor:
    """Map each target signal row to source mean/scale (target-batch z-score)."""
    out = features.clone()
    for row in SIGNAL_ROWS:
        if int(target_stats.valid_counts[row].item()) == 0:
            continue
        if int(source_normalizer.valid_counts[row].item()) == 0:
            continue
        direction = 0 if row < 17 else 1
        channel = row if row < 17 else row - 18
        valid = masks[:, direction, channel, :]
        target_mean = float(target_stats.means[row])
        target_scale = float(target_stats.scales[row])
        source_mean = float(source_normalizer.means[row])
        source_scale = float(source_normalizer.scales[row])
        transformed = (features[:, row, :] - target_mean) / target_scale * source_scale + source_mean
        out[:, row, :] = torch.where(valid, transformed, torch.zeros_like(transformed))
    return out


def select_label_free_batch_indices(
    target_coverage: Sequence[float],
    *,
    batch_size: int,
    composition: str,
    seed: int,
) -> tuple[int, ...]:
    """Select label-free batch-statistics rows for M2 sensitivity.

    composition='random' uses a seeded random subset; 'support_low'/'support_high'
    select by per-sample target M_feature coverage (features only; no labels or
    metadata). The whole evaluation cohort remains the scoring cohort.
    """
    n = len(target_coverage)
    if batch_size <= 0 or batch_size > n:
        raise ValueError(f"batch_size must be in [1, {n}].")
    if composition == "random":
        rng = random.Random(seed)
        indices = list(range(n))
        rng.shuffle(indices)
        return tuple(indices[:batch_size])
    if composition in {"support_low", "support_high"}:
        order = sorted(range(n), key=lambda index: (float(target_coverage[index]), index))
        return tuple(order[:batch_size] if composition == "support_low" else order[-batch_size:])
    raise ValueError("composition must be random, support_low, or support_high.")
