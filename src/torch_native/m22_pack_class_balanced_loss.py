# -*- coding: utf-8 -*-
"""M22 source-only square-root Pack-by-class loss weighting.

Pack metadata is used only to calculate TRAIN-partition sample weights. It is
never passed to the predictive model or inference path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.torch_native.contracts import CLASS_COUNT
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.normalization import apply_normalizer, fit_normalizer
from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURES,
    fit_humidity_scaler,
    humidity_tensor,
)
from src.torch_native.m20_residual_humidity import (
    M20_ARCHITECTURE,
    ResidualHumidityGateMLP,
)

M22_ARCHITECTURE = M20_ARCHITECTURE
M22_OBJECTIVE = "sqrt_pack_class_balanced_cross_entropy_alpha_0p5"
M22_CHECKPOINT_SCHEMA = "m22_sqrt_pack_class_balanced_loss_checkpoint_v1_m18_schema_v2"
M22_PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
M22_ALPHA = 0.5
M22Model = ResidualHumidityGateMLP


def pack_balanced_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Per-sample CE weighted by TRAIN-derived weights, with an ordinary mean."""
    if logits.ndim != 2 or logits.shape[1] != CLASS_COUNT:
        raise ValueError(f"logits must have shape [N,{CLASS_COUNT}]")
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must have shape [N] matching logits")
    if sample_weights.ndim != 1 or sample_weights.shape[0] != logits.shape[0]:
        raise ValueError("sample_weights must have shape [N] matching logits")
    if not bool(torch.isfinite(sample_weights).all().item()) or bool((sample_weights <= 0).any().item()):
        raise ValueError("sample_weights must be finite and strictly positive")
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    loss = (per_sample * sample_weights.to(device=logits.device, dtype=logits.dtype)).mean()
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("weighted cross-entropy returned a non-finite loss")
    return loss


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool):
        raise ValueError("alpha must be the fixed preregistered value 0.5")
    try:
        value = float(alpha)
    except (TypeError, ValueError):
        raise ValueError("alpha must be the fixed preregistered value 0.5") from None
    if not math.isfinite(value) or abs(value - M22_ALPHA) > 1e-12:
        raise ValueError("M22 alpha is frozen at 0.5; alpha sweeps are forbidden")
    return M22_ALPHA


def pack_class_sample_weights(
    labels: torch.Tensor,
    pack_ids: Sequence[str],
    *,
    alpha: float = M22_ALPHA,
) -> tuple[torch.Tensor, dict]:
    """Build source-TRAIN-only sample weights with class mass exactly N/7.

    For class c, the mass assigned to Pack p is proportional to
    n[p,c]**(1-alpha). With preregistered alpha=0.5 this is sqrt(n[p,c]).
    Packs absent from a class in this TRAIN partition are excluded from that
    class's active Pack set. All seven global classes must remain present.
    """
    _validate_alpha(alpha)
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional torch.Tensor")
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("labels must use an integer dtype")
    n = int(labels.numel())
    if n <= 0:
        raise ValueError("source TRAIN labels must be non-empty")
    if len(pack_ids) != n:
        raise ValueError("pack_ids must match the source TRAIN sample count")

    normalized_packs = []
    for pack in pack_ids:
        if not isinstance(pack, str) or pack not in M22_PACKS:
            raise ValueError(f"unknown source Pack id: {pack!r}")
        normalized_packs.append(pack)

    y = labels.detach().to(device="cpu", dtype=torch.long)
    if bool(((y < 0) | (y >= CLASS_COUNT)).any().item()):
        raise ValueError("labels must be canonical class indices in [0, 6]")
    # Use an explicit Torch-native count reduction. This is equivalent to
    # bincount for the validated integer labels, while keeping the runtime
    # dependency policy free of banned bincount/NumPy bridge calls.
    class_counts = torch.zeros(CLASS_COUNT, dtype=torch.long)
    class_counts.scatter_add_(0, y, torch.ones_like(y, dtype=torch.long))
    if bool((class_counts == 0).any().item()):
        missing = [
            index for index, count in enumerate(class_counts.tolist()) if count == 0
        ]
        raise ValueError(f"source TRAIN is missing canonical classes: {missing}")

    pack_index = {pack: index for index, pack in enumerate(M22_PACKS)}
    cell_counts = [[0 for _ in range(CLASS_COUNT)] for _ in M22_PACKS]
    for pack, class_id in zip(normalized_packs, y.tolist()):
        cell_counts[pack_index[pack]][class_id] += 1

    active_packs_by_class = {
        class_id: [
            pack for pack in M22_PACKS
            if cell_counts[pack_index[pack]][class_id] > 0
        ]
        for class_id in range(CLASS_COUNT)
    }
    active_counts = {
        class_id: len(active_packs_by_class[class_id])
        for class_id in range(CLASS_COUNT)
    }
    if any(value <= 0 for value in active_counts.values()):
        raise ValueError("each canonical class must have at least one active Pack in source TRAIN")

    denominators = {
        class_id: sum(
            cell_counts[pack_index[pack]][class_id] ** (1.0 - M22_ALPHA)
            for pack in active_packs_by_class[class_id]
        )
        for class_id in range(CLASS_COUNT)
    }
    weights = torch.empty(n, dtype=torch.float32)
    per_class_mass = [0.0 for _ in range(CLASS_COUNT)]
    per_cell_mass = [[0.0 for _ in range(CLASS_COUNT)] for _ in M22_PACKS]

    for sample_index, (pack, class_id) in enumerate(zip(normalized_packs, y.tolist())):
        cell_n = cell_counts[pack_index[pack]][class_id]
        weight = (
            (n / CLASS_COUNT)
            * (cell_n ** (-M22_ALPHA))
            / denominators[class_id]
        )
        if not math.isfinite(weight) or weight <= 0:
            raise FloatingPointError("M22 source TRAIN produced a non-finite/non-positive sample weight")
        weights[sample_index] = float(weight)
        per_class_mass[class_id] += float(weight)
        per_cell_mass[pack_index[pack]][class_id] += float(weight)

    weight_sum = float(weights.double().sum().item())
    weight_mean = weight_sum / n
    expected_class_mass = n / CLASS_COUNT
    max_class_mass_error = max(
        abs(value - expected_class_mass) for value in per_class_mass
    )
    if abs(weight_mean - 1.0) > 1e-6:
        raise RuntimeError(f"M22 normalized mean sample weight is {weight_mean}, expected 1.")
    if max_class_mass_error > max(1e-6, expected_class_mass * 1e-6):
        raise RuntimeError(
            f"M22 class weight mass invariant failed: {per_class_mass}; "
            f"expected {expected_class_mass} per class."
        )
    if not bool(torch.isfinite(weights).all().item()) or bool((weights <= 0).any().item()):
        raise FloatingPointError("M22 sample weights must be finite and strictly positive")

    cell_weight_mass = {
        pack: {
            f"class_{class_id}": per_cell_mass[pack_index[pack]][class_id]
            for class_id in range(CLASS_COUNT)
        }
        for pack in M22_PACKS
    }
    diagnostics = {
        "n_train": n,
        "alpha": M22_ALPHA,
        "mean_sample_weight": weight_mean,
        "sum_sample_weights": weight_sum,
        "sample_weight_min": float(weights.min().item()),
        "sample_weight_max": float(weights.max().item()),
        "sample_weight_max_to_min": float(weights.max().item() / weights.min().item()),
        "class_total_weight_mass": {
            str(class_id): per_class_mass[class_id]
            for class_id in range(CLASS_COUNT)
        },
        "expected_class_total_weight_mass": expected_class_mass,
        "max_class_mass_absolute_error": max_class_mass_error,
        "class_counts": {
            str(class_id): int(class_counts[class_id].item())
            for class_id in range(CLASS_COUNT)
        },
        "pack_class_counts": {
            pack: {
                str(class_id): cell_counts[pack_index[pack]][class_id]
                for class_id in range(CLASS_COUNT)
            }
            for pack in M22_PACKS
        },
        "active_pack_count_by_class": {
            str(class_id): active_counts[class_id]
            for class_id in range(CLASS_COUNT)
        },
        "active_packs_by_class": {
            str(class_id): active_packs_by_class[class_id]
            for class_id in range(CLASS_COUNT)
        },
        "pack_class_weight_mass": cell_weight_mass,
    }
    return weights, diagnostics


def validate_m22_checkpoint_metadata(checkpoint: dict) -> None:
    """Fail closed unless a checkpoint is explicitly M22 and M18-schema compatible."""
    from src.torch_native.m18_humidity import HUMIDITY_FEATURE_SCHEMA_VERSION

    if checkpoint.get("schema") != M22_CHECKPOINT_SCHEMA:
        raise ValueError("M22 checkpoint schema mismatch; retraining is required.")
    if checkpoint.get("humidity_feature_schema_version") != HUMIDITY_FEATURE_SCHEMA_VERSION:
        raise ValueError("M22 checkpoint humidity feature schema mismatch.")
    if checkpoint.get("humidity_features") != HUMIDITY_FEATURES:
        raise ValueError("M22 checkpoint humidity feature order mismatch.")
    if checkpoint.get("architecture") != M22_ARCHITECTURE:
        raise ValueError("M22 checkpoint architecture mismatch.")
    if checkpoint.get("training_objective") != M22_OBJECTIVE:
        raise ValueError("M22 checkpoint objective mismatch; retraining is required.")
    try:
        alpha = float(checkpoint.get("pack_balance_alpha", -1.0))
    except (TypeError, ValueError):
        raise ValueError("M22 checkpoint alpha is malformed.") from None
    if not math.isfinite(alpha) or abs(alpha - M22_ALPHA) > 1e-12:
        raise ValueError("M22 checkpoint alpha mismatch; retraining is required.")


@dataclass
class M22Result:
    model: ResidualHumidityGateMLP
    normalizer: Any
    hum_means: list[float]
    hum_scales: list[float]
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None
    best_validation_predictions: list[int] | None
    best_validation_gate_values: list[float] | None
    best_validation_metrics: dict | None
    train_weight_diagnostics: dict


def _metric_payload(labels: torch.Tensor, predictions: torch.Tensor) -> dict:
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


def train_m22(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    hum_rows: list[list[float | None]],
    pack_ids: Sequence[str],
    *,
    alpha: float = M22_ALPHA,
    seed: int,
    max_epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    wd: float = 1e-4,
    dropout: float = 0.2,
    patience: int = 6,
    validation: dict | None = None,
) -> M22Result:
    """Fit transforms/model/weights on this source TRAIN partition only."""
    if len(hum_rows) != int(x.shape[0]):
        raise ValueError("humidity rows must match the source training sample count")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("source TRAIN labels must match feature sample count")
    if seed < 0 or max_epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("seed must be non-negative and epochs/batch/patience positive")

    train_weights, weight_diagnostics = pack_class_sample_weights(
        y, pack_ids, alpha=alpha
    )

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
    model = M22Model(dropout=dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    history: list[dict] = []
    best_ba: float | None = None
    best_epoch = 0
    best_state = None
    best_predictions = None
    best_gate_values = None
    best_metrics = None
    no_improvement = 0
    weights = train_weights.to(dtype=torch.float32)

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
            batch_weights = weights.index_select(0, indices)

            optimizer.zero_grad(set_to_none=True)
            logits, gate_values = model(
                batch_x, batch_humidity, feature_mask=batch_mask, return_gate=True
            )
            loss = pack_balanced_cross_entropy(logits, batch_y, batch_weights)
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise FloatingPointError("non-finite M22 gradient")
            optimizer.step()

            actual_batch = int(batch_y.numel())
            processed += actual_batch
            loss_sum += float(loss.detach().item()) * actual_batch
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
                payload = _metric_payload(val_y, predictions)
                validation_ba = payload["balanced_accuracy"]
                validation_gate_mean = float(val_gate.mean().item())
            if best_ba is None or validation_ba > best_ba:
                best_ba = validation_ba
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                best_predictions = predictions.cpu().tolist()
                best_gate_values = val_gate.cpu().tolist()
                best_metrics = payload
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
                "train_weight_mean": round(weight_diagnostics["mean_sample_weight"], 8),
                "train_weight_min": round(weight_diagnostics["sample_weight_min"], 8),
                "train_weight_max": round(weight_diagnostics["sample_weight_max"], 8),
                "validation_mean_gate": (
                    None if validation_gate_mean is None else round(validation_gate_mean, 6)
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
    return M22Result(
        model=model,
        normalizer=norm,
        hum_means=hum_means,
        hum_scales=hum_scales,
        history=history,
        best_epoch=best_epoch,
        best_validation_balanced_accuracy=best_ba,
        best_validation_predictions=best_predictions,
        best_validation_gate_values=best_gate_values,
        best_validation_metrics=best_metrics,
        train_weight_diagnostics=weight_diagnostics,
    )


@torch.inference_mode()
def predict_m22(
    result: M22Result,
    x: torch.Tensor,
    mask: torch.Tensor,
    hum_rows: list[list[float | None]],
    *,
    return_gate: bool = False,
):
    """Frozen inference matches M20; Pack metadata is not needed at inference."""
    x_normalized = apply_normalizer(x, result.normalizer, feature_mask=mask)
    humidity_normalized = humidity_tensor(
        hum_rows, result.hum_means, result.hum_scales
    )
    logits, gate_values = result.model(
        x_normalized, humidity_normalized, feature_mask=mask, return_gate=True
    )
    predictions = logits.argmax(dim=1).cpu().tolist()
    if return_gate:
        return predictions, gate_values.cpu().tolist()
    return predictions
