"""Compact single-sensor MLP classifier implemented with PyTorch only."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.torch_native.contracts import (
    CLASS_COUNT,
    COOLING_SIGNAL_ROWS,
    FEATURE_MASK_SHAPE,
    HEATING_SIGNAL_ROWS,
    INPUT_SHAPE,
    validate_feature_batch,
    validate_feature_mask_batch,
)


INPUT_FEATURE_COUNT = INPUT_SHAPE[0] * INPUT_SHAPE[1]
MASK_FEATURE_COUNT = FEATURE_MASK_SHAPE[0] * FEATURE_MASK_SHAPE[1] * FEATURE_MASK_SHAPE[2]
MASK_AWARE_INPUT_FEATURE_COUNT = INPUT_FEATURE_COUNT + MASK_FEATURE_COUNT
HIDDEN_FEATURES = (128, 64)
DEFAULT_DROPOUT = 0.20
MODEL_ARCHITECTURE = "mlp_3600_128_64_7_gelu"
MASK_AWARE_MODEL_ARCHITECTURE = "mlp_7000_128_64_7_gelu"
CNN_MODEL_ARCHITECTURE = "cnn1d_70_32_16_7_gelu"


class MLPClassifier(nn.Module):
    """Single-sensor MLP with optional explicit per-channel feature mask input.

    The legacy 3600-input model consumes X[36,100] only. A model constructed
    with use_feature_mask=True consumes X and M_feature[2,17,100] separately:
    masked-out signal cells are zeroed and the flattened mask is appended to
    the flattened features (7000 inputs). The model never accepts paired A/B
    inputs and never performs normalization; source-TRAIN normalization must
    be applied by the caller before forward().
    """

    def __init__(
        self,
        dropout: float = DEFAULT_DROPOUT,
        *,
        use_feature_mask: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(use_feature_mask, bool):
            raise TypeError("use_feature_mask must be a bool.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a real number in the interval [0, 1).")
        dropout = float(dropout)
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be finite and in the interval [0, 1).")

        self.use_feature_mask = use_feature_mask
        self.dropout_probability = dropout
        input_feature_count = (
            MASK_AWARE_INPUT_FEATURE_COUNT if use_feature_mask else INPUT_FEATURE_COUNT
        )
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(input_feature_count, HIDDEN_FEATURES[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_FEATURES[0], HIDDEN_FEATURES[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_FEATURES[1], CLASS_COUNT),
        )

    @property
    def architecture(self) -> str:
        return (
            MASK_AWARE_MODEL_ARCHITECTURE
            if self.use_feature_mask
            else MODEL_ARCHITECTURE
        )

    def forward(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return seven class logits for a validated [N,36,100] batch.

        Mask-aware models require M_feature [N,2,17,100]; legacy models reject
        an unexpected mask rather than silently ignoring it.
        """
        validate_feature_batch(features)
        if self.use_feature_mask:
            if feature_mask is None:
                raise ValueError(
                    "feature_mask is required for a mask-aware MLPClassifier."
                )
            validate_feature_mask_batch(
                feature_mask,
                features=features,
                require_support=True,
            )
            mask_float = feature_mask.to(dtype=features.dtype)
            masked_signal = features.clone()
            for direction, signal_rows in (
                (0, COOLING_SIGNAL_ROWS),
                (1, HEATING_SIGNAL_ROWS),
            ):
                rows = list(signal_rows)
                masked_signal[:, rows, :] = features[:, rows, :] * mask_float[
                    :, direction
                ]
            model_input = torch.cat(
                (
                    masked_signal.flatten(start_dim=1),
                    mask_float.flatten(start_dim=1),
                ),
                dim=1,
            )
            logits = self.network(model_input)
        else:
            if feature_mask is not None:
                raise ValueError(
                    "Legacy MLPClassifier does not consume feature_mask; "
                    "construct it with use_feature_mask=True."
                )
            logits = self.network(features)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("MLP produced non-finite logits.")
        return logits


class MaskedCNN1D(nn.Module):
    """Compact mask-aware 1D CNN over the temperature grid (36 X rows + 34 mask rows).

    Input is X[N,36,100] plus M_feature[N,2,17,100]. Masked signal rows are
    zeroed; the two 17x100 masks are appended as channels, giving 70 channels
    over the 100-point temperature grid. Global mean+max pooling feeds a small
    classifier. No paired-sensor input or normalization is performed here.
    """

    def __init__(self, dropout: float = DEFAULT_DROPOUT) -> None:
        super().__init__()
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a real number in the interval [0, 1).")
        dropout = float(dropout)
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be finite and in the interval [0, 1).")
        self.use_feature_mask = True
        self.dropout_probability = dropout
        self.encoder = nn.Sequential(
            nn.Conv1d(36 + 2 * 17, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Linear(16 * 2, CLASS_COUNT)

    @property
    def architecture(self) -> str:
        return CNN_MODEL_ARCHITECTURE

    def forward(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        validate_feature_batch(features)
        if feature_mask is None:
            raise ValueError("feature_mask is required for a mask-aware MaskedCNN1D.")
        validate_feature_mask_batch(feature_mask, features=features, require_support=True)
        mask_float = feature_mask.to(dtype=features.dtype)
        masked_signal = features.clone()
        for direction, signal_rows in (
            (0, COOLING_SIGNAL_ROWS),
            (1, HEATING_SIGNAL_ROWS),
        ):
            rows = list(signal_rows)
            masked_signal[:, rows, :] = features[:, rows, :] * mask_float[:, direction]
        mask_channels = mask_float.flatten(start_dim=1).view(
            features.shape[0], 2 * 17, features.shape[2]
        )
        encoded = self.encoder(torch.cat((masked_signal, mask_channels), dim=1))
        pooled = torch.cat(
            (self.avg_pool(encoded).flatten(start_dim=1), self.max_pool(encoded).flatten(start_dim=1)),
            dim=1,
        )
        logits = self.classifier(pooled)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("MaskedCNN1D produced non-finite logits.")
        return logits


@torch.inference_mode()
def predict_classes(
    model: MLPClassifier | MaskedCNN1D,
    features: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Predict class indices from one sensor batch without consuming labels.

    The model's original training/evaluation mode is restored before returning.
    Input tensors must already be on the same device as the model parameters.
    A mask-aware model requires the per-channel M_feature batch.
    """
    if not isinstance(model, (MLPClassifier, MaskedCNN1D)):
        raise TypeError("model must be an MLPClassifier or MaskedCNN1D.")
    if not isinstance(features, torch.Tensor):
        raise TypeError("features must be a torch.Tensor.")

    try:
        model_device = next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("MLP model has no parameters.") from exc
    if features.device != model_device:
        raise ValueError(
            f"features are on {features.device}, but model parameters are on {model_device}."
        )

    was_training = model.training
    model.eval()
    try:
        return model(features, feature_mask=feature_mask).argmax(dim=1)
    finally:
        model.train(was_training)
