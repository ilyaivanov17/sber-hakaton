"""M9.4 one-analyte calibration helpers (research only; torch-only).

All correction fits receive only (a) source reference features for the chosen
analyte and (b) target calibration features for that same analyte. Evaluation
features are passed only to the corresponding ``apply_*`` functions at
prediction time; evaluation labels are never an argument.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch

from src.torch_native.contracts import COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS

ANALYTES = ("Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


@dataclass(frozen=True)
class M94Config:
    ns: tuple[int, ...] = (1, 2, 3, 5, 10)
    draw_size: int = 10
    max_draws: int = 5
    calibration_seed: int = 20261222
    scale_shrinkage: float = 5.0
    scale_min: float = 0.5
    scale_max: float = 2.0


def chosen_analyte_ids(
    sample_ids: Sequence[str], label_by_id: Mapping[str, str], analyte: str
) -> tuple[str, ...]:
    """Target IDs of the chosen analyte only; other labels are not inspected."""
    if analyte not in ANALYTES:
        raise ValueError(f"analyte must be one of {ANALYTES}.")
    return tuple(sample_id for sample_id in sample_ids if label_by_id.get(sample_id) == analyte)


def partition_nested_draws(
    analyte_ids: Sequence[str],
    *,
    draw_size: int = 10,
    max_draws: int = 5,
    seed: int = 20261222,
) -> list[tuple[str, ...]]:
    """Disjoint draws of ``draw_size`` chosen-analyte samples, shuffled by seed.

    Each draw is ordered; prefixes give nested n=1,2,3,5,10 calibration subsets.
    Draws are disjoint so calibration choices are independent across draws.
    """
    if draw_size <= 0 or max_draws <= 0:
        raise ValueError("draw_size and max_draws must be positive.")
    if len(set(analyte_ids)) != len(analyte_ids):
        raise ValueError("analyte_ids must be unique.")
    available = len(analyte_ids) // draw_size
    draw_count = min(max_draws, available)
    if draw_count < 1:
        raise ValueError(f"Need at least {draw_size} samples of the chosen analyte.")
    rng = random.Random(int(seed))
    shuffled = list(analyte_ids)
    rng.shuffle(shuffled)
    return [tuple(shuffled[i * draw_size : (i + 1) * draw_size]) for i in range(draw_count)]


def nested_calibration_subsets(
    ordered_draw: Sequence[str], ns: Sequence[int] = (1, 2, 3, 5, 10)
) -> dict[int, tuple[str, ...]]:
    """Return nested prefixes n=1,2,3,5,10; validate monotone/prefix nesting."""
    ordered_ns = sorted(set(int(n) for n in ns))
    if not ordered_ns or ordered_ns[0] < 1:
        raise ValueError("ns must contain positive values.")
    if ordered_ns[-1] > len(ordered_draw):
        raise ValueError("calibration n exceeds draw size.")
    subsets: dict[int, tuple[str, ...]] = {}
    previous: tuple[str, ...] = ()
    for n in ordered_ns:
        current = tuple(ordered_draw[:n])
        if previous and current[: len(previous)] != previous:
            raise AssertionError("calibration subsets are not nested.")
        subsets[n] = current
        previous = current
    return subsets


def validate_calibration_eval_split(
    all_target_ids: Sequence[str],
    calibration_ids: Sequence[str],
    evaluation_ids: Sequence[str],
) -> None:
    """Require exact complement, non-empty evaluation, and zero ID overlap."""
    all_set = set(all_target_ids)
    calibration = set(calibration_ids)
    evaluation = set(evaluation_ids)
    if not calibration or not evaluation:
        raise ValueError("Calibration and evaluation must both be non-empty.")
    if calibration & evaluation:
        raise ValueError("Calibration/evaluation sample-ID overlap.")
    if not calibration <= all_set or not evaluation <= all_set:
        raise ValueError("Calibration/evaluation contains unknown sample IDs.")
    if evaluation != all_set - calibration:
        raise ValueError("Evaluation must be the exact complement of calibration.")


def _row_index(direction: int, channel: int) -> int:
    return channel if direction == 0 else 18 + channel


def _supported_values(
    features: torch.Tensor, masks: torch.Tensor, direction: int, channel: int
) -> torch.Tensor:
    row = _row_index(direction, channel)
    support = masks[:, direction, channel, :].bool()
    return features[:, row, :][support]


def _collect_rows(
    features: torch.Tensor, masks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row supported mean/std/count for cooling/heating channels (34 rows)."""
    means, stds, counts = [], [], []
    for direction in (0, 1):
        for channel in range(17):
            values = _supported_values(features, masks, direction, channel)
            count = int(values.numel())
            counts.append(torch.tensor(float(count)))
            if count == 0:
                means.append(torch.tensor(0.0))
                stds.append(torch.tensor(0.0))
            else:
                means.append(values.mean())
                stds.append(values.std(unbiased=True) if count > 1 else torch.tensor(0.0))
    return torch.stack(means), torch.stack(stds), torch.stack(counts)


def _all_supported_values(features: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    chunks = []
    for direction in (0, 1):
        for channel in range(17):
            values = _supported_values(features, masks, direction, channel)
            if values.numel():
                chunks.append(values)
    if not chunks:
        raise ValueError("No supported signal cells in calibration/reference set.")
    return torch.cat(chunks)


def _apply_row_correction(
    features: torch.Tensor,
    masks: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
) -> torch.Tensor:
    out = features.clone()
    for direction in (0, 1):
        for channel in range(17):
            index = direction * 17 + channel
            row = _row_index(direction, channel)
            support = masks[:, direction, channel, :].bool()
            corrected = features[:, row, :] * scales[index] + biases[index]
            out[:, row, :] = torch.where(support, corrected, torch.zeros_like(corrected))
    return out


def fit_global_bias(
    source_reference_features: torch.Tensor,
    source_reference_masks: torch.Tensor,
    calibration_features: torch.Tensor,
    calibration_masks: torch.Tensor,
) -> dict:
    """One scalar additive offset: b = mean(source ref) - mean(target calibration)."""
    source = _all_supported_values(source_reference_features, source_reference_masks)
    target = _all_supported_values(calibration_features, calibration_masks)
    return {"kind": "global_bias", "bias": source.mean() - target.mean()}


def apply_global_bias(features: torch.Tensor, masks: torch.Tensor, state: dict) -> torch.Tensor:
    bias = state["bias"]
    out = features.clone()
    for direction, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
        support = masks[:, direction].bool()
        row_list = list(rows)
        corrected = features[:, row_list, :] + bias
        out[:, row_list, :] = torch.where(support, corrected, torch.zeros_like(corrected))
    return out


def fit_channel_bias(
    source_reference_features: torch.Tensor,
    source_reference_masks: torch.Tensor,
    calibration_features: torch.Tensor,
    calibration_masks: torch.Tensor,
) -> dict:
    """One additive offset per direction/channel row (34 compact parameters)."""
    source_mean, _, _ = _collect_rows(source_reference_features, source_reference_masks)
    target_mean, _, _ = _collect_rows(calibration_features, calibration_masks)
    return {"kind": "channel_bias", "biases": source_mean - target_mean}


def apply_channel_bias(features: torch.Tensor, masks: torch.Tensor, state: dict) -> torch.Tensor:
    return _apply_row_correction(
        features, masks, torch.ones_like(state["biases"]), state["biases"]
    )


def _shrink_scale(raw_scale: torch.Tensor, n: int, config: M94Config) -> torch.Tensor:
    if n <= 1:
        return torch.ones_like(raw_scale)
    alpha = float(n) / float(n + config.scale_shrinkage)
    scale = 1.0 + alpha * (raw_scale - 1.0)
    return torch.clamp(scale, config.scale_min, config.scale_max)


def fit_global_affine(
    source_reference_features: torch.Tensor,
    source_reference_masks: torch.Tensor,
    calibration_features: torch.Tensor,
    calibration_masks: torch.Tensor,
    *,
    n_calibration: int,
    config: M94Config,
) -> dict:
    """Global scalar scale+shift: x' = s*x + b, s shrunk toward 1; n=1 -> s=1."""
    source = _all_supported_values(source_reference_features, source_reference_masks)
    target = _all_supported_values(calibration_features, calibration_masks)
    source_std = source.std(unbiased=True) if source.numel() > 1 else torch.tensor(1.0)
    target_std = target.std(unbiased=True) if target.numel() > 1 else torch.tensor(1.0)
    raw_scale = source_std / torch.clamp(target_std, min=1e-8)
    scale = _shrink_scale(raw_scale, n_calibration, config)
    bias = source.mean() - scale * target.mean()
    return {"kind": "global_affine", "scale": scale, "bias": bias, "n_calibration": n_calibration}


def apply_global_affine(features: torch.Tensor, masks: torch.Tensor, state: dict) -> torch.Tensor:
    scale, bias = state["scale"], state["bias"]
    out = features.clone()
    for direction, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
        support = masks[:, direction].bool()
        row_list = list(rows)
        corrected = features[:, row_list, :] * scale + bias
        out[:, row_list, :] = torch.where(support, corrected, torch.zeros_like(corrected))
    return out


def fit_channel_affine(
    source_reference_features: torch.Tensor,
    source_reference_masks: torch.Tensor,
    calibration_features: torch.Tensor,
    calibration_masks: torch.Tensor,
    *,
    n_calibration: int,
    config: M94Config,
) -> dict:
    """Per direction/channel scale+bias; scale shrunk toward 1; n=1 -> bias-only."""
    source_mean, source_std, source_count = _collect_rows(source_reference_features, source_reference_masks)
    target_mean, target_std, target_count = _collect_rows(calibration_features, calibration_masks)
    valid = (target_count > 1) & (source_count > 1)
    raw_scale = torch.where(
        valid & (target_std > 1e-8), source_std / torch.clamp(target_std, min=1e-8), torch.ones_like(target_std)
    )
    scale = _shrink_scale(raw_scale, n_calibration, config)
    bias = source_mean - scale * target_mean
    return {"kind": "channel_affine", "scales": scale, "biases": bias, "n_calibration": n_calibration}


def apply_channel_affine(features: torch.Tensor, masks: torch.Tensor, state: dict) -> torch.Tensor:
    return _apply_row_correction(features, masks, state["scales"], state["biases"])


def fit_latent_bias(
    source_reference_embeddings: torch.Tensor, calibration_embeddings: torch.Tensor
) -> dict:
    """Compact 64-d latent-space additive shift: mean(source ref) - mean(target cal)."""
    return {
        "kind": "latent_bias",
        "shift": source_reference_embeddings.mean(dim=0) - calibration_embeddings.mean(dim=0),
    }


def apply_latent_bias(embeddings: torch.Tensor, state: dict) -> torch.Tensor:
    return embeddings + state["shift"]


__all__ = [
    "ANALYTES",
    "M94Config",
    "apply_channel_affine",
    "apply_channel_bias",
    "apply_global_affine",
    "apply_global_bias",
    "apply_latent_bias",
    "chosen_analyte_ids",
    "fit_channel_affine",
    "fit_channel_bias",
    "fit_global_affine",
    "fit_global_bias",
    "fit_latent_bias",
    "nested_calibration_subsets",
    "partition_nested_draws",
    "validate_calibration_eval_split",
]
