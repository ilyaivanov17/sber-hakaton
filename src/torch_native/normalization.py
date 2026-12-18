"""Source-TRAIN-only feature normalization implemented entirely with PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.torch_native.contracts import (
    MASK_ROWS,
    SIGNAL_ROWS,
    validate_feature_batch,
    validate_feature_sample,
)


@dataclass(frozen=True)
class NormalizerState:
    """Per-row statistics fitted on valid positions of source TRAIN only."""

    means: torch.Tensor
    scales: torch.Tensor
    valid_counts: torch.Tensor


def fit_normalizer(
    source_train: torch.Tensor,
    scale_epsilon: float = 1e-8,
) -> NormalizerState:
    """Fit population mean/std on valid source-TRAIN signal points only.

    Reductions are performed in float64 to match the historical EXP-012
    calculation as closely as possible. The persisted state is float32.
    """
    validate_feature_batch(source_train)
    if not scale_epsilon > 0:
        raise ValueError("scale_epsilon must be positive.")

    device = source_train.device
    means = torch.zeros(36, dtype=torch.float32, device=device)
    scales = torch.ones(36, dtype=torch.float32, device=device)
    valid_counts = torch.zeros(36, dtype=torch.int64, device=device)

    values64 = source_train.to(dtype=torch.float64)
    for row in SIGNAL_ROWS:
        mask_row = MASK_ROWS[0] if row < 17 else MASK_ROWS[1]
        valid = source_train[:, mask_row, :] > 0.5
        selected = values64[:, row, :][valid]
        if selected.numel() == 0:
            raise ValueError(f"No valid source TRAIN values for signal row {row}.")

        mean64 = selected.mean()
        std64 = selected.std(unbiased=False)
        usable_std = torch.isfinite(std64) & (std64 > scale_epsilon)
        scale64 = torch.where(usable_std, std64, torch.ones_like(std64))

        means[row] = mean64.to(dtype=torch.float32)
        scales[row] = scale64.to(dtype=torch.float32)
        valid_counts[row] = selected.numel()

    return NormalizerState(means=means, scales=scales, valid_counts=valid_counts)


def _validate_state(state: NormalizerState, device: torch.device) -> None:
    if not isinstance(state, NormalizerState):
        raise TypeError("state must be a NormalizerState.")
    for name, value in (
        ("means", state.means),
        ("scales", state.scales),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Normalizer {name} must be a torch.Tensor.")
        if value.shape != (36,) or value.dtype != torch.float32:
            raise ValueError(f"Normalizer {name} must be float32 with shape [36].")
        if value.device != device:
            raise ValueError(f"Normalizer {name} and feature tensors must be on the same device.")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Normalizer {name} contains NaN or infinity.")

    if bool((state.scales <= 0).any().item()):
        raise ValueError("Normalizer scales must be strictly positive.")
    if not isinstance(state.valid_counts, torch.Tensor):
        raise TypeError("Normalizer valid_counts must be a torch.Tensor.")
    if state.valid_counts.shape != (36,) or state.valid_counts.dtype != torch.int64:
        raise ValueError("Normalizer valid_counts must be int64 with shape [36].")
    if state.valid_counts.device != device:
        raise ValueError("Normalizer valid_counts and feature tensors must share a device.")
    if bool((state.valid_counts < 0).any().item()):
        raise ValueError("Normalizer valid_counts cannot be negative.")
    signal_counts = state.valid_counts[list(SIGNAL_ROWS)]
    if bool((signal_counts == 0).any().item()):
        raise ValueError("Normalizer state has a signal row with no valid source TRAIN points.")


def apply_normalizer(
    features: torch.Tensor,
    state: NormalizerState,
) -> torch.Tensor:
    """Apply fixed source-TRAIN statistics without mutating input or refitting."""
    is_sample = features.ndim == 2 if isinstance(features, torch.Tensor) else False
    data = features.unsqueeze(0) if is_sample else features
    validate_feature_batch(data)
    _validate_state(state, data.device)

    output = data.clone()
    for row in SIGNAL_ROWS:
        mask_row = MASK_ROWS[0] if row < 17 else MASK_ROWS[1]
        valid = data[:, mask_row, :] > 0.5
        normalized = (data[:, row, :] - state.means[row]) / state.scales[row]
        output[:, row, :] = torch.where(
            valid,
            normalized,
            torch.zeros_like(normalized),
        )

    # Validity-mask rows are never standardized.
    if not bool(torch.isfinite(output).all().item()):
        raise ValueError("Normalized features contain NaN or infinity.")
    if is_sample:
        return output[0]
    return output
