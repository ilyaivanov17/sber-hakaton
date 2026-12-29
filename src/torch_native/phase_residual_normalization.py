"""Source-TRAIN-only normalization for phase-residual tensors.

This module is deliberately separate from the M0/PT-004 normalizer. It never
fits on validation or target data; applying a state only transforms features
and intersects their masks with positions observed in source TRAIN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from src.torch_native.phase_residual import (
    PHASE_RESIDUAL_SHAPE,
    validate_phase_residual_batch,
)


@dataclass(frozen=True)
class PhaseResidualNormalizerState:
    """Per-block/per-position statistics fitted on Source TRAIN only."""

    means: torch.Tensor
    scales: torch.Tensor
    valid_counts: torch.Tensor
    source_train_count: int


def _validate_scale_epsilon(scale_epsilon: float) -> float:
    if isinstance(scale_epsilon, bool) or not isinstance(scale_epsilon, (int, float)):
        raise TypeError("scale_epsilon must be a positive finite number.")
    epsilon = float(scale_epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("scale_epsilon must be a positive finite number.")
    return epsilon


def fit_phase_residual_normalizer(
    source_train_features: torch.Tensor,
    source_train_mask: torch.Tensor,
    *,
    scale_epsilon: float = 1e-8,
) -> PhaseResidualNormalizerState:
    """Fit masked population mean/std using only Source TRAIN observations.

    Statistics are computed independently for every residual block,
    cooling/heating direction, channel and temperature-grid position.
    Invalid cells are not counted. Empty positions retain neutral statistics
    and are excluded by apply_phase_residual_normalizer.
    """
    validate_phase_residual_batch(
        source_train_features,
        source_train_mask,
    )
    epsilon = _validate_scale_epsilon(scale_epsilon)

    values64 = source_train_features.to(dtype=torch.float64)
    valid = source_train_mask
    counts = valid.sum(dim=0, dtype=torch.int64)
    counts64 = counts.to(dtype=torch.float64)
    safe_counts = counts64.clamp_min(1.0)

    selected = torch.where(valid, values64, torch.zeros_like(values64))
    means64 = selected.sum(dim=0) / safe_counts
    means64 = torch.where(counts > 0, means64, torch.zeros_like(means64))

    centered = torch.where(
        valid,
        values64 - means64.unsqueeze(0),
        torch.zeros_like(values64),
    )
    variance64 = centered.square().sum(dim=0) / safe_counts
    std64 = torch.sqrt(torch.clamp(variance64, min=0.0))
    usable_scale = (counts > 0) & torch.isfinite(std64) & (std64 > epsilon)
    scales64 = torch.where(
        usable_scale,
        std64,
        torch.ones_like(std64),
    )

    state = PhaseResidualNormalizerState(
        means=means64.to(dtype=torch.float32),
        scales=scales64.to(dtype=torch.float32),
        valid_counts=counts,
        source_train_count=int(source_train_features.shape[0]),
    )
    _validate_phase_residual_normalizer_state(
        state,
        expected_device=source_train_features.device,
    )
    return state


def _validate_phase_residual_normalizer_state(
    state: PhaseResidualNormalizerState,
    *,
    expected_device: torch.device,
) -> None:
    if not isinstance(state, PhaseResidualNormalizerState):
        raise TypeError("state must be a PhaseResidualNormalizerState.")
    if (
        isinstance(state.source_train_count, bool)
        or not isinstance(state.source_train_count, int)
        or state.source_train_count < 1
    ):
        raise ValueError("source_train_count must be a positive integer.")

    for name, value in (
        ("means", state.means),
        ("scales", state.scales),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Normalizer {name} must be a torch.Tensor.")
        if tuple(value.shape) != PHASE_RESIDUAL_SHAPE:
            raise ValueError(
                f"Normalizer {name} must have shape {PHASE_RESIDUAL_SHAPE}."
            )
        if value.dtype != torch.float32:
            raise TypeError(f"Normalizer {name} must have dtype torch.float32.")
        if value.device != expected_device:
            raise ValueError(f"Normalizer {name} must share the feature device.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Normalizer {name} contains NaN or infinity.")

    if bool((state.scales <= 0).any().item()):
        raise ValueError("Normalizer scales must be strictly positive.")

    counts = state.valid_counts
    if not isinstance(counts, torch.Tensor):
        raise TypeError("Normalizer valid_counts must be a torch.Tensor.")
    if tuple(counts.shape) != PHASE_RESIDUAL_SHAPE:
        raise ValueError(
            f"Normalizer valid_counts must have shape {PHASE_RESIDUAL_SHAPE}."
        )
    if counts.dtype != torch.int64:
        raise TypeError("Normalizer valid_counts must have dtype torch.int64.")
    if counts.device != expected_device:
        raise ValueError("Normalizer valid_counts must share the feature device.")
    if bool((counts < 0).any().item()):
        raise ValueError("Normalizer valid_counts cannot be negative.")
    if bool((counts > state.source_train_count).any().item()):
        raise ValueError("Normalizer valid_counts cannot exceed Source TRAIN size.")
    if not bool((counts > 0).any().item()):
        raise ValueError("Normalizer state has no Source TRAIN feature support.")

    unsupported = counts == 0
    if bool((state.means[unsupported].abs() > 1e-6).any().item()):
        raise ValueError("Unsupported normalizer positions must have zero means.")
    if bool((state.scales[unsupported] != 1.0).any().item()):
        raise ValueError("Unsupported normalizer positions must have unit scales.")


def apply_phase_residual_normalizer(
    features: torch.Tensor,
    feature_mask: torch.Tensor,
    state: PhaseResidualNormalizerState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply fixed Source-TRAIN statistics; never refit on the input batch.

    Returned masks are intersected with the support observed during source
    fitting. Any target-only temperature/channel position is therefore
    excluded rather than using target-batch statistics.
    """
    validate_phase_residual_batch(features, feature_mask)
    _validate_phase_residual_normalizer_state(
        state,
        expected_device=features.device,
    )

    source_support = state.valid_counts > 0
    usable_mask = feature_mask & source_support.unsqueeze(0)
    supported = usable_mask.flatten(start_dim=1).any(dim=1)
    if not bool(supported.all().item()):
        bad_indices = (
            torch.nonzero(~supported, as_tuple=False).flatten().tolist()
        )
        raise ValueError(
            "Measurements have no overlap with Source TRAIN normalizer support: "
            f"{bad_indices}."
        )

    normalized = (
        features - state.means.unsqueeze(0)
    ) / state.scales.unsqueeze(0)
    normalized = torch.where(
        usable_mask,
        normalized,
        torch.zeros_like(normalized),
    )
    if not bool(torch.isfinite(normalized).all().item()):
        raise FloatingPointError("Normalized phase-residual features are non-finite.")
    validate_phase_residual_batch(normalized, usable_mask)
    return normalized, usable_mask


__all__ = [
    "PhaseResidualNormalizerState",
    "apply_phase_residual_normalizer",
    "fit_phase_residual_normalizer",
]
