"""Source-only training adapter for the phase-residual MLP candidate.

This is a separate research path. It accepts Source TRAIN and optional
Source-inner-validation tensors only; it has no outer TEST or Target arguments.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from src.torch_native.contracts import (
    CLASS_COUNT,
    pack_class_order,
    validate_label_tensor,
)
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.phase_residual import (
    PhaseResidualMLP,
    validate_phase_residual_batch,
)
from src.torch_native.phase_residual_normalization import (
    PhaseResidualNormalizerState,
    apply_phase_residual_normalizer,
    fit_phase_residual_normalizer,
)
from src.torch_native.training import EpochRecord, TrainingConfig


@dataclass(frozen=True)
class PhaseResidualTrainingResult:
    """Trained phase-residual model with Source-only fitted preprocessing."""

    model: PhaseResidualMLP
    normalizer: PhaseResidualNormalizerState
    pack: str
    class_order: tuple[str, ...]
    sensor: str
    preprocessing_version: str
    config: TrainingConfig
    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_validation_balanced_accuracy: float | None


def _validate_identity(
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
) -> tuple[str, tuple[str, ...], str, str]:
    for name, value in (
        ("pack", pack),
        ("sensor", sensor),
        ("preprocessing_version", preprocessing_version),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
    pack_value = pack.strip()
    sensor_value = sensor.strip().upper()
    preprocessing_value = preprocessing_version.strip()
    if sensor_value not in {"A", "B"}:
        raise ValueError("sensor must be 'A' or 'B'.")

    if isinstance(class_order, (str, bytes)):
        raise TypeError("class_order must be a sequence of Pack-scoped class names.")
    canonical = tuple(str(value).strip() for value in class_order)
    if len(canonical) != CLASS_COUNT or len(set(canonical)) != CLASS_COUNT:
        raise ValueError(f"class_order must contain {CLASS_COUNT} unique labels.")
    if canonical != pack_class_order(pack_value):
        raise ValueError(
            "class_order must be Pack-scoped and ordered air, Analyte_1..Analyte_6."
        )
    return pack_value, canonical, sensor_value, preprocessing_value


def _class_weights(labels: torch.Tensor) -> torch.Tensor:
    class_indices = torch.arange(
        CLASS_COUNT,
        dtype=torch.int64,
        device=labels.device,
    )
    counts = (labels.unsqueeze(1) == class_indices.unsqueeze(0)).sum(
        dim=0,
        dtype=torch.int64,
    )
    if bool((counts == 0).any().item()):
        missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"Source TRAIN is missing classes: {missing}.")
    counts_float = counts.to(dtype=torch.float32)
    return counts_float.sum() / (CLASS_COUNT * counts_float)


def train_phase_residual_model(
    source_train_features: torch.Tensor,
    source_train_mask: torch.Tensor,
    source_train_labels: torch.Tensor,
    *,
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
    config: TrainingConfig = TrainingConfig(),
    source_validation_features: torch.Tensor | None = None,
    source_validation_mask: torch.Tensor | None = None,
    source_validation_labels: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> PhaseResidualTrainingResult:
    """Fit one Pack/sensor model using Source TRAIN only.

    Optional early stopping accepts Source-inner-validation tensors only.
    No Target or outer TEST argument exists in this API. The phase normalizer
    is fitted on Source TRAIN, then applied unchanged to validation.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig.")
    pack, class_order, sensor, preprocessing_version = _validate_identity(
        pack,
        class_order,
        sensor,
        preprocessing_version,
    )
    validate_phase_residual_batch(
        source_train_features,
        source_train_mask,
    )
    validate_label_tensor(
        source_train_labels,
        class_count=CLASS_COUNT,
        expected_count=source_train_features.shape[0],
        require_all_classes=True,
    )

    validation_args = (
        source_validation_features,
        source_validation_mask,
        source_validation_labels,
    )
    supplied = tuple(value is not None for value in validation_args)
    if any(supplied) and not all(supplied):
        raise ValueError(
            "Source validation features, mask and labels must be supplied together."
        )

    target_device = torch.device(
        device if device is not None else source_train_features.device
    )
    train_x_raw = source_train_features.to(device=target_device)
    train_mask_raw = source_train_mask.to(device=target_device)
    train_y = source_train_labels.to(device=target_device)

    if all(supplied):
        assert source_validation_features is not None
        assert source_validation_mask is not None
        assert source_validation_labels is not None
        validate_phase_residual_batch(
            source_validation_features,
            source_validation_mask,
        )
        validate_label_tensor(
            source_validation_labels,
            class_count=CLASS_COUNT,
            expected_count=source_validation_features.shape[0],
            require_all_classes=True,
        )
        valid_x_raw = source_validation_features.to(device=target_device)
        valid_mask_raw = source_validation_mask.to(device=target_device)
        valid_y = source_validation_labels.to(device=target_device)
    else:
        valid_x_raw = None
        valid_mask_raw = None
        valid_y = None

    # These are the only tensors used to estimate preprocessing statistics.
    normalizer = fit_phase_residual_normalizer(
        train_x_raw,
        train_mask_raw,
    )
    train_x, train_mask = apply_phase_residual_normalizer(
        train_x_raw,
        train_mask_raw,
        normalizer,
    )
    if valid_x_raw is not None and valid_mask_raw is not None:
        valid_x, valid_mask = apply_phase_residual_normalizer(
            valid_x_raw,
            valid_mask_raw,
            normalizer,
        )
    else:
        valid_x = None
        valid_mask = None

    # Match the existing PyTorch baseline's seeding and CPU batch-order policy.
    torch.manual_seed(config.seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)

    model = PhaseResidualMLP(dropout=config.dropout).to(target_device)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_y))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    history: list[EpochRecord] = []
    best_epoch = 0
    best_validation_ba: float | None = None
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(train_x.shape[0], generator=generator)
        total_loss = 0.0
        processed = 0

        for start in range(0, train_x.shape[0], config.batch_size):
            batch_indices = order[start : start + config.batch_size].to(
                device=target_device
            )
            batch_x = train_x.index_select(0, batch_indices)
            batch_mask = train_mask.index_select(0, batch_indices)
            batch_y = train_y.index_select(0, batch_indices)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, batch_mask)
            loss = criterion(logits, batch_y)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(
                    f"Non-finite phase-residual training loss at epoch {epoch}."
                )
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise FloatingPointError(
                        f"Non-finite phase-residual gradient at epoch {epoch}."
                    )
            optimizer.step()

            batch_size = batch_y.numel()
            total_loss += float(loss.detach().item()) * batch_size
            processed += batch_size

        train_loss = total_loss / processed
        validation_ba: float | None = None

        if valid_x is not None and valid_mask is not None and valid_y is not None:
            model.eval()
            with torch.inference_mode():
                validation_logits = model(valid_x, valid_mask)
                validation_predictions = validation_logits.argmax(dim=1)
                metrics = compute_classification_metrics(
                    valid_y,
                    validation_predictions,
                    require_all_true_classes=True,
                )
                validation_ba = float(metrics.balanced_accuracy.item())

            improved = (
                best_validation_ba is None
                or validation_ba > best_validation_ba + config.min_delta
            )
            if improved:
                best_validation_ba = validation_ba
                best_epoch = epoch
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        history.append(
            EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                validation_balanced_accuracy=validation_ba,
            )
        )
        if valid_x is not None and epochs_without_improvement >= config.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)

    model.eval()
    return PhaseResidualTrainingResult(
        model=model,
        normalizer=normalizer,
        pack=pack,
        class_order=class_order,
        sensor=sensor,
        preprocessing_version=preprocessing_version,
        config=config,
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_balanced_accuracy=best_validation_ba,
    )


__all__ = [
    "PhaseResidualTrainingResult",
    "train_phase_residual_model",
]
