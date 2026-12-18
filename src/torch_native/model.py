"""Compact single-sensor MLP classifier implemented with PyTorch only."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.torch_native.contracts import CLASS_COUNT, INPUT_SHAPE, validate_feature_batch


INPUT_FEATURE_COUNT = INPUT_SHAPE[0] * INPUT_SHAPE[1]
HIDDEN_FEATURES = (128, 64)
DEFAULT_DROPOUT = 0.20


class MLPClassifier(nn.Module):
    """Fixed 3600 -> 128 -> 64 -> 7 MLP for one sensor's feature batch.

    The model receives exactly one sensor tensor with shape [N, 36, 100].
    It does not accept paired A/B inputs and does not perform normalization.
    Source-TRAIN normalization must be applied by the caller before forward().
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
            nn.Flatten(start_dim=1),
            nn.Linear(INPUT_FEATURE_COUNT, HIDDEN_FEATURES[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_FEATURES[0], HIDDEN_FEATURES[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_FEATURES[1], CLASS_COUNT),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return seven class logits for a validated [N, 36, 100] batch."""
        validate_feature_batch(features)
        logits = self.network(features)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("MLP produced non-finite logits.")
        return logits


@torch.inference_mode()
def predict_classes(model: MLPClassifier, features: torch.Tensor) -> torch.Tensor:
    """Predict class indices from one sensor batch without consuming labels.

    The model's original training/evaluation mode is restored before returning.
    Input tensors must already be on the same device as the model parameters.
    """
    if not isinstance(model, MLPClassifier):
        raise TypeError("model must be an MLPClassifier.")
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
        return model(features).argmax(dim=1)
    finally:
        model.train(was_training)
