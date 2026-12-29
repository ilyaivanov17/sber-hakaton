"""Research-only phase-residual representation and its isolated MLP.

Semantic phase order is purge -> analyte -> air. The representation retains
three views so the official baseline compensation can be reconstructed
exactly on common support. It does not read data, fit transforms, train a
model, or authorize Target use. M0/PT-004 contracts remain unchanged.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.torch_native.contracts import CLASS_COUNT, CLASS_NAMES


HIDDEN_FEATURES = (128, 64)
DEFAULT_DROPOUT = 0.20
PHASE_COUNT = 3
DIRECTION_COUNT = 2
CHANNEL_COUNT = 17
GRID_POINTS = 100

# Input/output phase order:
# raw phases [purge, analyte, air]
# residual blocks [purge reference, analyte-purge, air-purge]
PHASE_RESIDUAL_SHAPE = (
    PHASE_COUNT,
    DIRECTION_COUNT,
    CHANNEL_COUNT,
    GRID_POINTS,
)
PHASE_RESIDUAL_VALUE_COUNT = math.prod(PHASE_RESIDUAL_SHAPE)
PHASE_RESIDUAL_MASK_COUNT = PHASE_RESIDUAL_VALUE_COUNT
PHASE_RESIDUAL_MODEL_INPUT_COUNT = (
    PHASE_RESIDUAL_VALUE_COUNT + PHASE_RESIDUAL_MASK_COUNT
)
PHASE_RESIDUAL_MODEL_ARCHITECTURE = (
    "phase_residual_mlp_20400_128_64_7_gelu"
)
MASK_ATOL = 1e-6

if CLASS_COUNT != 7 or len(CLASS_NAMES) != 7:
    raise RuntimeError("The phase-residual candidate requires the seven-class task contract.")


def _validate_raw_phase_batch(
    phase_curves: torch.Tensor,
    phase_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate raw semantic phase curves and their channel-support masks."""
    if not isinstance(phase_curves, torch.Tensor):
        raise TypeError("phase_curves must be a torch.Tensor.")
    expected_shape = (PHASE_COUNT, DIRECTION_COUNT, CHANNEL_COUNT, GRID_POINTS)
    if phase_curves.ndim != 5 or tuple(phase_curves.shape[1:]) != expected_shape:
        raise ValueError(
            "Expected raw phase curves [N, 3, 2, 17, 100], "
            f"got {tuple(phase_curves.shape)}."
        )
    if phase_curves.shape[0] == 0:
        raise ValueError("Raw phase-curve batch must not be empty.")
    if phase_curves.dtype != torch.float32:
        raise TypeError(
            f"Raw phase curves must be float32, got {phase_curves.dtype}."
        )
    if not bool(torch.isfinite(phase_curves).all().item()):
        raise ValueError("Raw phase curves contain NaN or infinity.")

    if not isinstance(phase_masks, torch.Tensor):
        raise TypeError("phase_masks must be a torch.Tensor.")
    if tuple(phase_masks.shape) != tuple(phase_curves.shape):
        raise ValueError(
            "phase_masks shape must match phase_curves; "
            f"got {tuple(phase_masks.shape)} vs {tuple(phase_curves.shape)}."
        )
    if phase_masks.dtype != torch.bool:
        raise TypeError("phase_masks must have dtype torch.bool.")
    if phase_masks.device != phase_curves.device:
        raise ValueError("phase_curves and phase_masks must share a device.")
    return phase_curves, phase_masks


def validate_phase_residual_batch(
    features: torch.Tensor,
    feature_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a batch of three-block phase-residual features and masks."""
    if not isinstance(features, torch.Tensor):
        raise TypeError("features must be a torch.Tensor.")
    if features.ndim != 5 or tuple(features.shape[1:]) != PHASE_RESIDUAL_SHAPE:
        raise ValueError(
            "Expected phase-residual feature shape "
            f"[N, {PHASE_RESIDUAL_SHAPE}], got {tuple(features.shape)}."
        )
    if features.shape[0] == 0:
        raise ValueError("Phase-residual feature batch must not be empty.")
    if features.dtype != torch.float32:
        raise TypeError(
            f"Phase-residual features must be float32, got {features.dtype}."
        )
    if not bool(torch.isfinite(features).all().item()):
        raise ValueError("Phase-residual features contain NaN or infinity.")

    if not isinstance(feature_mask, torch.Tensor):
        raise TypeError("feature_mask must be a torch.Tensor.")
    if tuple(feature_mask.shape) != tuple(features.shape):
        raise ValueError(
            "feature_mask shape must match phase-residual features; "
            f"got {tuple(feature_mask.shape)} vs {tuple(features.shape)}."
        )
    if feature_mask.dtype != torch.bool:
        raise TypeError("Phase-residual feature_mask must have dtype torch.bool.")
    if feature_mask.device != features.device:
        raise ValueError("features and feature_mask must share a device.")

    # Response and recovery are differences against the purge reference.
    # Neither can be valid where the reference itself is unsupported.
    reference_mask = feature_mask[:, :1]
    if bool((feature_mask[:, 1:] & ~reference_mask).any().item()):
        raise ValueError(
            "Response/recovery masks cannot be true outside purge-reference support."
        )

    unsupported_values = features.masked_select(~feature_mask)
    if unsupported_values.numel() and bool(
        (unsupported_values.abs() > MASK_ATOL).any().item()
    ):
        raise ValueError(
            "Unsupported phase-residual values must use the zero sentinel."
        )

    supported_per_sample = feature_mask.flatten(start_dim=1).any(dim=1)
    if not bool(supported_per_sample.all().item()):
        bad_index = int(
            torch.nonzero(~supported_per_sample, as_tuple=False)[0, 0].item()
        )
        raise ValueError(
            f"Sample {bad_index} has no usable phase-residual feature support."
        )
    return features, feature_mask


def build_phase_residual_representation(
    phase_curves: torch.Tensor,
    phase_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build reference, analyte-response and recovery-residual blocks.

    Inputs use semantic order [purge, analyte, air] and shape
    [N, 3, 2, 17, 100]. Output uses [purge, analyte-purge, air-purge].
    Values outside independently intersected output masks are zero sentinels.
    """
    phase_curves, phase_masks = _validate_raw_phase_batch(
        phase_curves,
        phase_masks,
    )
    purge = phase_curves[:, 0]
    analyte = phase_curves[:, 1]
    post_air = phase_curves[:, 2]

    purge_mask = phase_masks[:, 0]
    analyte_mask = purge_mask & phase_masks[:, 1]
    recovery_mask = purge_mask & phase_masks[:, 2]

    reference = torch.where(
        purge_mask, purge, torch.zeros_like(purge)
    )
    analyte_response = torch.where(
        analyte_mask, analyte - purge, torch.zeros_like(purge)
    )
    recovery_residual = torch.where(
        recovery_mask, post_air - purge, torch.zeros_like(purge)
    )

    features = torch.stack(
        (reference, analyte_response, recovery_residual), dim=1
    )
    feature_mask = torch.stack(
        (purge_mask, analyte_mask, recovery_mask), dim=1
    )
    return validate_phase_residual_batch(features, feature_mask)


def derive_official_baseline_compensation(
    phase_curves: torch.Tensor,
    phase_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct official baseline (purge + air)/2 - analyte on common support.

    Returns values and mask with shape [N, 2, 17, 100]. This is a parity
    reference, not an additional model input. The sign matches the detailed
    baseline pipeline: air - analyte after the averaged air background.
    """
    phase_curves, phase_masks = _validate_raw_phase_batch(
        phase_curves,
        phase_masks,
    )
    purge = phase_curves[:, 0]
    analyte = phase_curves[:, 1]
    post_air = phase_curves[:, 2]

    common_mask = (
        phase_masks[:, 0]
        & phase_masks[:, 1]
        & phase_masks[:, 2]
    )
    compensation = 0.5 * (purge + post_air) - analyte
    compensation = torch.where(
        common_mask,
        compensation,
        torch.zeros_like(compensation),
    )
    return compensation, common_mask


class PhaseResidualMLP(nn.Module):
    """Isolated MLP for the 20,400-wide phase-residual representation.

    Keeps the baseline family (128/64, GELU, dropout 0.20) while replacing
    only the input representation. It is not wired into the production
    trainer, normalizer, checkpoint or inference path.
    """

    def __init__(self, dropout: float = DEFAULT_DROPOUT) -> None:
        super().__init__()
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a real number in the interval [0, 1).")
        dropout = float(dropout)
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be finite and in the interval [0, 1).")

        self.dropout_probability = dropout
        self.network = nn.Sequential(
            nn.Linear(PHASE_RESIDUAL_MODEL_INPUT_COUNT, HIDDEN_FEATURES[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_FEATURES[0], HIDDEN_FEATURES[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_FEATURES[1], CLASS_COUNT),
        )

    @property
    def architecture(self) -> str:
        return PHASE_RESIDUAL_MODEL_ARCHITECTURE

    def forward(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return seven logits after validating support and mask semantics."""
        validate_phase_residual_batch(features, feature_mask)
        masked_values = torch.where(
            feature_mask, features, torch.zeros_like(features)
        )
        model_input = torch.cat(
            (
                masked_values.flatten(start_dim=1),
                feature_mask.to(dtype=features.dtype).flatten(start_dim=1),
            ),
            dim=1,
        )
        logits = self.network(model_input)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("PhaseResidualMLP produced non-finite logits.")
        return logits


__all__ = [
    "DEFAULT_DROPOUT",
    "HIDDEN_FEATURES",
    "PHASE_RESIDUAL_MODEL_ARCHITECTURE",
    "PHASE_RESIDUAL_MODEL_INPUT_COUNT",
    "PHASE_RESIDUAL_SHAPE",
    "PHASE_RESIDUAL_VALUE_COUNT",
    "PhaseResidualMLP",
    "build_phase_residual_representation",
    "derive_official_baseline_compensation",
    "validate_phase_residual_batch",
]
