# -*- coding: utf-8 -*-
"""M20 research module: source-trained sample-wise residual gating for M18 humidity features."""
from __future__ import annotations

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
    class_weight_tensor,
    fit_humidity_scaler,
    humidity_tensor,
)


M20_ARCHITECTURE = "m20_mask_aware_mlp_7000_128_64_humidity32_16_residual_gate_7_gelu"
M20_CHECKPOINT_SCHEMA = "m20_residual_humidity_checkpoint_v1_m18_schema_v2"
M20_GATE_INITIAL_BIAS = -1.0


def validate_m20_checkpoint_metadata(checkpoint: dict) -> None:
    """Fail closed unless a checkpoint matches the M20 feature and architecture contract."""
    from src.torch_native.m18_humidity import HUMIDITY_FEATURE_SCHEMA_VERSION

    if checkpoint.get("schema") != M20_CHECKPOINT_SCHEMA:
        raise ValueError("M20 checkpoint schema mismatch; retraining is required.")
    if checkpoint.get("humidity_feature_schema_version") != HUMIDITY_FEATURE_SCHEMA_VERSION:
        raise ValueError("M20 checkpoint humidity feature schema mismatch.")
    if checkpoint.get("humidity_features") != HUMIDITY_FEATURES:
        raise ValueError("M20 checkpoint humidity feature order mismatch.")
    if checkpoint.get("architecture") != M20_ARCHITECTURE:
        raise ValueError("M20 checkpoint architecture mismatch.")


class ResidualHumidityGateMLP(nn.Module):
    """M18-sized humidity encoder with a sample-wise gated residual into MOX embedding."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.dropout_probability = dropout
        self.use_feature_mask = True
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
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, M20_GATE_INITIAL_BIAS)
        nn.init.xavier_uniform_(self.humidity_projection.weight, gain=0.25)
        nn.init.zeros_(self.humidity_projection.bias)

    @property
    def architecture(self) -> str:
        return M20_ARCHITECTURE

    def forward(
        self,
        features: torch.Tensor,
        humidity: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        *,
        return_gate: bool = False,
    ):
        if feature_mask is None:
            raise ValueError("feature_mask is required")
        validate_feature_batch(features)
        validate_feature_mask_batch(feature_mask, features=features, require_support=True)
        if (
            humidity.ndim != 2
            or humidity.shape[1] != len(HUMIDITY_FEATURES)
            or not bool(torch.isfinite(humidity).all().item())
        ):
            raise ValueError(f"humidity must be finite [N,{len(HUMIDITY_FEATURES)}]")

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
        gate_input = torch.cat((mox_embedding, humidity_embedding), dim=1)
        gate_value = torch.sigmoid(self.gate(gate_input))
        humidity_residual = self.humidity_projection(humidity_embedding)
        fused_embedding = mox_embedding + gate_value * humidity_residual
        logits = self.head(fused_embedding)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite logits")
        if return_gate:
            return logits, gate_value.squeeze(1)
        return logits


@dataclass
class M20Result:
    model: ResidualHumidityGateMLP
    normalizer: Any
    hum_means: list[float]
    hum_scales: list[float]
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None


def train_m20(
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
    patience: int = 6,
    validation: dict | None = None,
) -> M20Result:
    """Fit normalizers, gate and classifier on the supplied source TRAIN only."""
    if len(hum_rows) != int(x.shape[0]):
        raise ValueError("humidity rows must match the source training sample count")
    norm = fit_normalizer(x, feature_mask=mask)
    x_normalized = apply_normalizer(x, norm, feature_mask=mask)
    hum_means, hum_scales = fit_humidity_scaler(hum_rows)
    humidity_normalized = humidity_tensor(hum_rows, hum_means, hum_scales)

    val_x = val_mask = val_y = val_humidity = None
    if validation is not None:
        val_x = apply_normalizer(
            validation["x"], norm, feature_mask=validation["mask"]
        )
        val_mask = validation["mask"]
        val_y = validation["y"]
        val_humidity = humidity_tensor(validation["humidity"], hum_means, hum_scales)

    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    model = ResidualHumidityGateMLP(dropout=dropout)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    history: list[dict] = []
    best_ba: float | None = None
    best_epoch = 0
    best_state = None
    no_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(x_normalized.shape[0], generator=generator)
        loss_sum = 0.0
        processed = 0
        gate_sum = 0.0
        for start in range(0, x_normalized.shape[0], batch_size):
            indices = order[start : start + batch_size]
            batch_x = x_normalized.index_select(0, indices)
            batch_y = y.index_select(0, indices)
            batch_mask = mask.index_select(0, indices)
            batch_humidity = humidity_normalized.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            logits, gate_values = model(
                batch_x, batch_humidity, feature_mask=batch_mask, return_gate=True
            )
            loss = criterion(logits, batch_y)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
                    raise FloatingPointError("non-finite gradient")
            optimizer.step()
            batch_size_actual = int(batch_y.numel())
            processed += batch_size_actual
            loss_sum += float(loss.detach().item()) * batch_size_actual
            gate_sum += float(gate_values.detach().sum().item())

        validation_ba = None
        validation_gate_mean = None
        if val_x is not None:
            model.eval()
            with torch.inference_mode():
                val_logits, val_gate = model(
                    val_x, val_humidity, feature_mask=val_mask, return_gate=True
                )
                predictions = val_logits.argmax(dim=1)
                metrics = compute_classification_metrics(
                    val_y, predictions, require_all_true_classes=True
                )
                validation_ba = float(metrics.balanced_accuracy.item())
                validation_gate_mean = float(val_gate.mean().item())
            if best_ba is None or validation_ba > best_ba:
                best_ba = validation_ba
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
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
    return M20Result(
        model=model,
        normalizer=norm,
        hum_means=hum_means,
        hum_scales=hum_scales,
        history=history,
        best_epoch=best_epoch,
        best_validation_balanced_accuracy=best_ba,
    )


@torch.inference_mode()
def predict_m20(
    result: M20Result,
    x: torch.Tensor,
    mask: torch.Tensor,
    hum_rows: list[list[float | None]],
    *,
    return_gate: bool = False,
):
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
