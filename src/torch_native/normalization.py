"""Source-TRAIN-only feature normalization implemented entirely with PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.torch_native.contracts import (
    MASK_ROWS,
    SIGNAL_ROWS,
    validate_feature_batch,
    validate_feature_mask,
    validate_feature_mask_batch,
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
    *,
    feature_mask: torch.Tensor | None = None,
) -> NormalizerState:
    """Fit population mean/std on valid source-TRAIN signal points only.

    Reductions are performed in float64 to match the historical EXP-012
    calculation as closely as possible. The persisted state is float32.

    When feature_mask [N,2,17,100] is supplied, statistics use only positions
    where M_feature is true; zeros at masked-out positions are never counted as
    measurements. A canonical channel with no support at all receives neutral
    statistics (mean=0, scale=1, count=0) and remains masked. Legacy callers
    without a mask keep the earlier shared-mask-row behavior.
    """
    validate_feature_batch(source_train)
    if not scale_epsilon > 0:
        raise ValueError("scale_epsilon must be positive.")
    if feature_mask is not None:
        validate_feature_mask_batch(feature_mask, features=source_train)

    device = source_train.device
    means = torch.zeros(36, dtype=torch.float32, device=device)
    scales = torch.ones(36, dtype=torch.float32, device=device)
    valid_counts = torch.zeros(36, dtype=torch.int64, device=device)

    values64 = source_train.to(dtype=torch.float64)
    for row in SIGNAL_ROWS:
        mask_row = MASK_ROWS[0] if row < 17 else MASK_ROWS[1]
        if feature_mask is None:
            valid = source_train[:, mask_row, :] > 0.5
        else:
            direction = 0 if row < 17 else 1
            channel = row if row < 17 else row - 18
            valid = feature_mask[:, direction, channel, :]
        selected = values64[:, row, :][valid]
        if selected.numel() == 0:
            if feature_mask is None:
                raise ValueError(f"No valid source TRAIN values for signal row {row}.")
            # Canonical empty channel: keep its position with neutral stats.
            continue

        mean64 = selected.mean()
        std64 = selected.std(unbiased=False)
        usable_std = torch.isfinite(std64) & (std64 > scale_epsilon)
        scale64 = torch.where(usable_std, std64, torch.ones_like(std64))

        means[row] = mean64.to(dtype=torch.float32)
        scales[row] = scale64.to(dtype=torch.float32)
        valid_counts[row] = selected.numel()

    if feature_mask is not None and not bool(
        (valid_counts[list(SIGNAL_ROWS)] > 0).any().item()
    ):
        raise ValueError("No valid source TRAIN values exist for any signal row.")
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
    if not bool((signal_counts > 0).any().item()):
        raise ValueError("Normalizer state has no supported signal row.")
    unsupported = signal_counts == 0
    if bool(unsupported.any().item()):
        if bool((state.means[list(SIGNAL_ROWS)][unsupported].abs() > 1e-6).any().item()):
            raise ValueError("Normalizer unsupported signal rows must keep zero means.")
        if bool((state.scales[list(SIGNAL_ROWS)][unsupported] != 1).any().item()):
            raise ValueError("Normalizer unsupported signal rows must keep unit scales.")
    mask_counts = state.valid_counts[list(MASK_ROWS)]
    if bool((mask_counts != 0).any().item()):
        raise ValueError("Normalizer mask rows must have zero valid_counts.")
    if bool((state.means[list(MASK_ROWS)].abs() > 1e-6).any().item()):
        raise ValueError("Normalizer mask-row means must remain zero.")
    if bool((state.scales[list(MASK_ROWS)] != 1).any().item()):
        raise ValueError("Normalizer mask-row scales must remain one.")


def apply_normalizer(
    features: torch.Tensor,
    state: NormalizerState,
    *,
    feature_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply fixed source-TRAIN statistics without mutating input or refitting.

    With feature_mask, only M_feature-true signal positions are standardized;
    every masked-out position is written as the deterministic zero sentinel.
    Mask rows are preserved unchanged and never standardized.
    """
    is_sample = features.ndim == 2 if isinstance(features, torch.Tensor) else False
    data = features.unsqueeze(0) if is_sample else features
    validate_feature_batch(data)
    if feature_mask is not None:
        if is_sample:
            validate_feature_mask(feature_mask, features=features)
            mask = feature_mask.unsqueeze(0)
        else:
            validate_feature_mask_batch(feature_mask, features=features)
            mask = feature_mask
    else:
        mask = None
    _validate_state(state, data.device)

    output = data.clone()
    for row in SIGNAL_ROWS:
        mask_row = MASK_ROWS[0] if row < 17 else MASK_ROWS[1]
        if mask is None:
            valid = data[:, mask_row, :] > 0.5
        else:
            direction = 0 if row < 17 else 1
            channel = row if row < 17 else row - 18
            valid = mask[:, direction, channel, :]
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
