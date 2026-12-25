# -*- coding: utf-8 -*-
"""M21: source-only sample-wise humidity modality dropout on the M20 model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from src.torch_native.contracts import (
    CLASS_COUNT,
    COOLING_SIGNAL_ROWS,
    HEATING_SIGNAL_ROWS,
    validate_feature_batch,
    validate_feature_mask_batch,
)
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.normalization import apply_normalizer, fit_normalizer
from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURES,
    HUMIDITY_FEATURE_SCHEMA_VERSION,
    class_weight_tensor,
    fit_humidity_scaler,
    humidity_tensor,
)
from src.torch_native.m20_residual_humidity import M20_GATE_INITIAL_BIAS


M21_ARCHITECTURE = (
    "m21_mask_aware_mlp_7000_128_64_humidity32_16_residual_gate_"
    "sample_modality_dropout_0p20_7_gelu"
)
M21_CHECKPOINT_SCHEMA = "m21_humidity_modality_dropout_checkpoint_v1_m18_schema_v2"
M21_HUMIDITY_MODALITY_DROPOUT = 0.20


def validate_m21_modality_dropout_probability(value: float) -> float:
    """Validate the one pre-registered modality-dropout probability."""
    if isinstance(value, bool):
        raise ValueError("modality_dropout_probability must be a finite number in [0, 1).")
    try:
        probability = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            "modality_dropout_probability must be a finite number in [0, 1)."
        ) from None
    if not math.isfinite(probability) or not 0.0 <= probability < 1.0:
        raise ValueError("modality_dropout_probability must be a finite number in [0, 1).")
    return probability


def validate_m21_checkpoint_metadata(checkpoint: dict) -> None:
    """Fail closed unless a checkpoint matches the M21 feature/model contract."""
    if checkpoint.get("schema") != M21_CHECKPOINT_SCHEMA:
        raise ValueError("M21 checkpoint schema mismatch; retraining is required.")
    if checkpoint.get("humidity_feature_schema_version") != HUMIDITY_FEATURE_SCHEMA_VERSION:
        raise ValueError("M21 checkpoint humidity feature schema mismatch.")
    if checkpoint.get("humidity_features") != HUMIDITY_FEATURES:
        raise ValueError("M21 checkpoint humidity feature order mismatch.")
    if checkpoint.get("architecture") != M21_ARCHITECTURE:
        raise ValueError("M21 checkpoint architecture mismatch.")
    stored_probability = checkpoint.get("humidity_modality_dropout_probability")
    if stored_probability is None or abs(
        validate_m21_modality_dropout_probability(stored_probability)
        - M21_HUMIDITY_MODALITY_DROPOUT
    ) > 1e-12:
        raise ValueError("M21 checkpoint modality-dropout probability mismatch.")


class HumidityModalityDropoutGateMLP(nn.Module):
    """M20 residual gate with one shared Bernoulli mask per sample and modality.

    During training, the mask is shared by the 16-d humidity embedding and its
    64-d projected residual. Dropped samples supply a zero humidity embedding
    to the gate and exactly zero residual to fusion. Retained residuals use
    inverted-dropout scaling. Eval/inference always uses the complete branch.
    """

    def __init__(
        self,
        dropout: float = 0.2,
        modality_dropout_probability: float = M21_HUMIDITY_MODALITY_DROPOUT,
    ) -> None:
        super().__init__()
        probability = validate_m21_modality_dropout_probability(
            modality_dropout_probability
        )
        self.modality_dropout_probability = probability
        self.dropout_probability = dropout
        self.use_feature_mask = True

        # Keep the exact M20 layer structure and parameter names so that the
        # only architectural behavior difference is train-time modality dropout.
        self.fc1 = nn.Linear(7000, 128)
        self.fc2 = nn.Linear(128, 64)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.hum1 = nn.Linear(len(HUMIDITY_FEATURES), 32)
        self.hum2 = nn.Linear(32, 16)
        self.hum_drop = nn.Dropout(dropout)
        self.humidity_projection = nn.Linear(16, 64)
        self.gate = nn.Linear(80, 1)
        self.head = nn.Linear(64, CLASS_COUNT)

        # Use precisely the same initialization as M20.
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, M20_GATE_INITIAL_BIAS)
        nn.init.xavier_uniform_(self.humidity_projection.weight, gain=0.25)
        nn.init.zeros_(self.humidity_projection.bias)

    @property
    def architecture(self) -> str:
        return M21_ARCHITECTURE

    def forward(
        self,
        features: torch.Tensor,
        humidity: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        *,
        return_gate: bool = False,
        return_keep_mask: bool = False,
    ):
        if feature_mask is None:
            raise ValueError("feature_mask is required")
        validate_feature_batch(features)
        validate_feature_mask_batch(feature_mask, features=features, require_support=True)
        if (
            humidity.ndim != 2
            or humidity.shape[0] != features.shape[0]
            or humidity.shape[1] != len(HUMIDITY_FEATURES)
            or not bool(torch.isfinite(humidity).all().item())
        ):
            raise ValueError(
                f"humidity must be finite [{features.shape[0]},{len(HUMIDITY_FEATURES)}]"
            )

        mask_float = feature_mask.to(dtype=features.dtype)
        masked_features = features.clone()
        for direction, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
            row_indices = list(rows)
            masked_features[:, row_indices, :] = (
                features[:, row_indices, :] * mask_float[:, direction]
            )
        mox_input = torch.cat(
            (masked_features.flatten(start_dim=1), mask_float.flatten(start_dim=1)),
            dim=1,
        )
        mox_embedding = self.drop2(
            F.gelu(self.fc2(self.drop1(F.gelu(self.fc1(mox_input)))))
        )
        humidity_embedding = self.hum_drop(F.gelu(self.hum1(humidity)))
        humidity_embedding = F.gelu(self.hum2(humidity_embedding))

        if self.training and self.modality_dropout_probability > 0.0:
            keep_probability = 1.0 - self.modality_dropout_probability
            keep_mask = (
                torch.rand(
                    (features.shape[0], 1),
                    device=humidity_embedding.device,
                    dtype=humidity_embedding.dtype,
                ) < keep_probability
            )
            keep_scale = keep_mask.to(dtype=humidity_embedding.dtype)
        else:
            keep_probability = 1.0
            keep_mask = torch.ones(
                (features.shape[0], 1),
                dtype=torch.bool,
                device=humidity_embedding.device,
            )
            keep_scale = keep_mask.to(dtype=humidity_embedding.dtype)

        gate_humidity = humidity_embedding * keep_scale
        gate_input = torch.cat((mox_embedding, gate_humidity), dim=1)
        gate_value = torch.sigmoid(self.gate(gate_input))

        humidity_residual = self.humidity_projection(humidity_embedding)
        if self.training and self.modality_dropout_probability > 0.0:
            humidity_residual = (
                humidity_residual
                * keep_scale
                / (1.0 - self.modality_dropout_probability)
            )
        else:
            humidity_residual = humidity_residual * keep_scale

        fused_embedding = mox_embedding + gate_value * humidity_residual
        logits = self.head(fused_embedding)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite logits")

        if return_keep_mask:
            return logits, gate_value.squeeze(1), keep_mask.squeeze(1)
        if return_gate:
            return logits, gate_value.squeeze(1)
        return logits


@dataclass
class M21Result:
    model: HumidityModalityDropoutGateMLP
    normalizer: Any
    hum_means: list[float]
    hum_scales: list[float]
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None
    best_validation_predictions: list[int] | None
    best_validation_gate_values: list[float] | None
    best_validation_metrics: dict | None


def _validation_metric_payload(
    labels: torch.Tensor,
    predictions: torch.Tensor,
) -> dict:
    metrics = compute_classification_metrics(
        labels, predictions, require_all_true_classes=True
    )
    precision = metrics.per_class_precision.double()
    recall = metrics.per_class_recall.double()
    f1 = 2.0 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    confusion = metrics.confusion_matrix
    total = int(confusion.sum().item())
    accuracy = float(torch.diagonal(confusion).sum().item()) / max(1, total)
    return {
        "n": int(labels.numel()),
        "balanced_accuracy": float(metrics.balanced_accuracy.item()),
        "accuracy": accuracy,
        "macro_f1": float(f1.mean().item()),
        "per_class_precision": [float(value) for value in precision.tolist()],
        "per_class_recall": [float(value) for value in recall.tolist()],
        "per_class_f1": [float(value) for value in f1.tolist()],
        "per_class_support": [
            int(value) for value in confusion.sum(dim=1).tolist()
        ],
        "confusion_matrix": confusion.tolist(),
    }


def train_m21(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    hum_rows: list[list[float | None]],
    *,
    seed: int,
    max_epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    wd: float = 1e-4,
    dropout: float = 0.2,
    modality_dropout_probability: float = M21_HUMIDITY_MODALITY_DROPOUT,
    patience: int = 6,
    validation: dict | None = None,
) -> M21Result:
    """Fit all transforms and parameters on the supplied source TRAIN only."""
    probability = validate_m21_modality_dropout_probability(
        modality_dropout_probability
    )
    if len(hum_rows) != int(x.shape[0]):
        raise ValueError("humidity rows must match the source training sample count")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("source labels must have shape [N] matching features")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if max_epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("max_epochs, batch_size and patience must be positive")

    norm = fit_normalizer(x, feature_mask=mask)
    x_normalized = apply_normalizer(x, norm, feature_mask=mask)
    hum_means, hum_scales = fit_humidity_scaler(hum_rows)
    humidity_normalized = humidity_tensor(hum_rows, hum_means, hum_scales)

    val_x = val_mask = val_y = val_humidity = None
    if validation is not None:
        if len(validation.get("humidity", [])) != int(validation["x"].shape[0]):
            raise ValueError("validation humidity rows must match validation sample count")
        val_x = apply_normalizer(
            validation["x"], norm, feature_mask=validation["mask"]
        )
        val_mask = validation["mask"]
        val_y = validation["y"]
        val_humidity = humidity_tensor(
            validation["humidity"], hum_means, hum_scales
        )

    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    model = HumidityModalityDropoutGateMLP(
        dropout=dropout,
        modality_dropout_probability=probability,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    history: list[dict] = []
    best_ba: float | None = None
    best_epoch = 0
    best_state = None
    best_validation_predictions = None
    best_validation_gate_values = None
    best_validation_metrics = None
    no_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(x_normalized.shape[0], generator=generator)
        loss_sum = 0.0
        processed = 0
        gate_sum = 0.0
        keep_sum = 0
        kept_gate_sum = 0.0
        kept_count = 0

        for start in range(0, x_normalized.shape[0], batch_size):
            indices = order[start : start + batch_size]
            batch_x = x_normalized.index_select(0, indices)
            batch_y = y.index_select(0, indices)
            batch_mask = mask.index_select(0, indices)
            batch_humidity = humidity_normalized.index_select(0, indices)

            optimizer.zero_grad(set_to_none=True)
            logits, gate_values, keep_mask = model(
                batch_x,
                batch_humidity,
                feature_mask=batch_mask,
                return_keep_mask=True,
            )
            loss = criterion(logits, batch_y)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise FloatingPointError("non-finite gradient")
            optimizer.step()

            actual_batch = int(batch_y.numel())
            processed += actual_batch
            loss_sum += float(loss.detach().item()) * actual_batch
            gate_sum += float(gate_values.detach().sum().item())
            keep_sum += int(keep_mask.sum().item())
            if bool(keep_mask.any().item()):
                kept_gate_sum += float(gate_values[keep_mask].detach().sum().item())
                kept_count += int(keep_mask.sum().item())

        validation_ba = None
        validation_gate_mean = None
        validation_metrics = None
        if val_x is not None:
            model.eval()
            with torch.inference_mode():
                val_logits, val_gate = model(
                    val_x,
                    val_humidity,
                    feature_mask=val_mask,
                    return_gate=True,
                )
                predictions = val_logits.argmax(dim=1)
                payload = _validation_metric_payload(val_y, predictions)
                validation_ba = payload["balanced_accuracy"]
                validation_gate_mean = float(val_gate.mean().item())
            if best_ba is None or validation_ba > best_ba:
                best_ba = validation_ba
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                best_validation_predictions = predictions.cpu().tolist()
                best_validation_gate_values = val_gate.cpu().tolist()
                best_validation_metrics = payload
                no_improvement = 0
            else:
                no_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(loss_sum / max(1, processed), 6),
                "validation_balanced_accuracy": (
                    None if validation_ba is None else round(validation_ba, 6)
                ),
                "train_mean_gate": round(gate_sum / max(1, processed), 6),
                "train_mean_gate_kept_samples": (
                    round(kept_gate_sum / kept_count, 6) if kept_count else None
                ),
                "train_humidity_keep_fraction": round(
                    keep_sum / max(1, processed), 6
                ),
                "validation_mean_gate": (
                    None if validation_gate_mean is None
                    else round(validation_gate_mean, 6)
                ),
            }
        )
        if val_x is not None and no_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    model.eval()
    return M21Result(
        model=model,
        normalizer=norm,
        hum_means=hum_means,
        hum_scales=hum_scales,
        history=history,
        best_epoch=best_epoch,
        best_validation_balanced_accuracy=best_ba,
        best_validation_predictions=best_validation_predictions,
        best_validation_gate_values=best_validation_gate_values,
        best_validation_metrics=best_validation_metrics,
    )


@torch.inference_mode()
def predict_m21(
    result: M21Result,
    x: torch.Tensor,
    mask: torch.Tensor,
    hum_rows: list[list[float | None]],
    *,
    return_gate: bool = False,
):
    """Run frozen inference with modality dropout disabled."""
    x_normalized = apply_normalizer(x, result.normalizer, feature_mask=mask)
    humidity_normalized = humidity_tensor(
        hum_rows, result.hum_means, result.hum_scales
    )
    logits, gate_values = result.model(
        x_normalized,
        humidity_normalized,
        feature_mask=mask,
        return_gate=True,
    )
    predictions = logits.argmax(dim=1).cpu().tolist()
    if return_gate:
        return predictions, gate_values.cpu().tolist()
    return predictions
