"""Source-only MLP training loop using PyTorch tensors exclusively."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable, Sequence

import torch
from torch import nn

from src.torch_native.contracts import (
    CLASS_COUNT,
    pack_class_order,
    validate_feature_batch,
    validate_feature_mask_batch,
    validate_label_tensor,
)
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.model import DEFAULT_DROPOUT, MaskedCNN1D, MLPClassifier
from src.torch_native.normalization import NormalizerState, apply_normalizer, fit_normalizer


@dataclass(frozen=True)
class TrainingConfig:
    """Predeclared training settings for one source-sensor model fit."""

    max_epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = DEFAULT_DROPOUT
    patience: int = 6
    min_delta: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        for name, value in (
            ("max_epochs", self.max_epochs),
            ("batch_size", self.batch_size),
            ("patience", self.patience),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        for name, value in (
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
            ("dropout", self.dropout),
            ("min_delta", self.min_delta),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.min_delta < 0:
            raise ValueError("min_delta cannot be negative.")


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    validation_balanced_accuracy: float | None


@dataclass(frozen=True)
class TrainingResult:
    model: MLPClassifier | MaskedCNN1D
    normalizer: NormalizerState
    pack: str
    class_order: tuple[str, ...]
    sensor: str
    preprocessing_version: str
    config: TrainingConfig
    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_validation_balanced_accuracy: float | None


def _validate_run_identity(
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
) -> tuple[str, tuple[str, ...], str, str]:
    values = (("pack", pack), ("sensor", sensor), ("preprocessing_version", preprocessing_version))
    for name, value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
    pack = pack.strip()
    sensor = sensor.strip().upper()
    preprocessing_version = preprocessing_version.strip()
    if sensor not in {"A", "B"}:
        raise ValueError("sensor must be 'A' or 'B'.")
    if len(class_order) != CLASS_COUNT:
        raise ValueError(f"class_order must contain exactly {CLASS_COUNT} labels.")
    canonical_classes = tuple(str(value).strip() for value in class_order)
    if any(not value for value in canonical_classes):
        raise ValueError("class_order entries must be non-empty strings.")
    if len(set(canonical_classes)) != CLASS_COUNT:
        raise ValueError(f"class_order must contain {CLASS_COUNT} unique labels.")
    if any(not value.startswith(f"{pack}::") for value in canonical_classes):
        raise ValueError("Every class_order label must be scoped to the selected Pack.")
    if canonical_classes != pack_class_order(pack):
        raise ValueError("class_order must be air followed by Analyte_1 through Analyte_6.")
    return pack, canonical_classes, sensor, preprocessing_version


def _class_weights(labels: torch.Tensor) -> torch.Tensor:
    class_indices = torch.arange(CLASS_COUNT, dtype=torch.int64, device=labels.device)
    counts = (labels.unsqueeze(1) == class_indices.unsqueeze(0)).sum(
        dim=0,
        dtype=torch.int64,
    )
    if bool((counts == 0).any().item()):
        missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"Source TRAIN is missing classes: {missing}.")
    counts_float = counts.to(dtype=torch.float32)
    return counts_float.sum() / (CLASS_COUNT * counts_float)


def train_source_model(
    source_train_features: torch.Tensor,
    source_train_labels: torch.Tensor,
    *,
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
    config: TrainingConfig = TrainingConfig(),
    validation_features: torch.Tensor | None = None,
    validation_labels: torch.Tensor | None = None,
    feature_mask: torch.Tensor | None = None,
    validation_feature_mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    model_factory: Callable[[], nn.Module] | None = None,
) -> TrainingResult:
    """Fit one model using source TRAIN only, optionally early-stopping on inner validation.

    No outer TEST tensor or label is accepted by this API. The normalizer and
    class weights are fitted exclusively from source_train_features/labels.
    If validation data is supplied, all seven classes must be represented there
    because early stopping uses seven-class balanced accuracy. Without validation,
    exactly config.max_epochs are run.

    When feature_mask [N,2,17,100] is supplied, it is required to be paired with
    validation_feature_mask when validation is used. Mask-invalid sentinel cells
    are excluded from normalizer statistics and from model input; the model is
    constructed as mask-aware. Every source/validation sample must have at least
    one true M_feature position (no-feature-support measurements belong in
    diagnostics, not training batches). ``model_factory`` is an optional
    predeclared candidate factory; the default is the mask-aware MLP baseline.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig.")
    pack, class_order, sensor, preprocessing_version = _validate_run_identity(
        pack, class_order, sensor, preprocessing_version
    )

    validate_feature_batch(source_train_features)
    validate_label_tensor(
        source_train_labels,
        class_count=CLASS_COUNT,
        expected_count=source_train_features.shape[0],
        require_all_classes=True,
    )
    if (validation_features is None) != (validation_labels is None):
        raise ValueError("validation_features and validation_labels must be supplied together.")
    if feature_mask is None and validation_feature_mask is not None:
        raise ValueError(
            "validation_feature_mask requires a source feature_mask."
        )
    if feature_mask is not None:
        validate_feature_mask_batch(
            feature_mask,
            features=source_train_features,
            require_support=True,
        )
    if validation_features is not None and feature_mask is not None:
        if validation_feature_mask is None:
            raise ValueError(
                "validation_feature_mask is required when feature_mask is used with validation."
            )
        validate_feature_mask_batch(
            validation_feature_mask,
            features=validation_features,
            require_support=True,
        )
    elif validation_feature_mask is not None:
        raise ValueError("validation_feature_mask requires validation_features.")

    target_device = torch.device(
        device if device is not None else source_train_features.device
    )
    train_x_raw = source_train_features.to(device=target_device)
    train_y = source_train_labels.to(device=target_device)
    train_mask = (
        feature_mask.to(device=target_device)
        if feature_mask is not None
        else None
    )
    if validation_features is not None:
        validate_feature_batch(validation_features)
        validate_label_tensor(
            validation_labels,
            class_count=CLASS_COUNT,
            expected_count=validation_features.shape[0],
            require_all_classes=True,
        )
        valid_x_raw = validation_features.to(device=target_device)
        valid_y = validation_labels.to(device=target_device)
        valid_mask = (
            validation_feature_mask.to(device=target_device)
            if validation_feature_mask is not None
            else None
        )
    else:
        valid_x_raw = None
        valid_y = None
        valid_mask = None

    normalizer = fit_normalizer(train_x_raw, feature_mask=train_mask)
    train_x = apply_normalizer(train_x_raw, normalizer, feature_mask=train_mask)
    valid_x = (
        apply_normalizer(valid_x_raw, normalizer, feature_mask=valid_mask)
        if valid_x_raw is not None
        else None
    )

    # Seed model initialization, dropout and a dedicated CPU batch-order generator.
    torch.manual_seed(config.seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)

    if model_factory is None:
        model: nn.Module = MLPClassifier(
            dropout=config.dropout,
            use_feature_mask=train_mask is not None,
        )
    else:
        if not callable(model_factory):
            raise TypeError("model_factory must be callable.")
        model = model_factory()
        if not isinstance(model, (MLPClassifier, MaskedCNN1D)):
            raise TypeError("model_factory must return MLPClassifier or MaskedCNN1D.")
        if train_mask is not None and not getattr(model, "use_feature_mask", False):
            raise ValueError("Mask-aware training requires a mask-aware model.")
    model = model.to(target_device)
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
            batch_y = train_y.index_select(0, batch_indices)
            batch_mask = (
                train_mask.index_select(0, batch_indices)
                if train_mask is not None
                else None
            )

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, feature_mask=batch_mask)
            loss = criterion(logits, batch_y)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise FloatingPointError(
                        f"Non-finite model gradient at epoch {epoch}."
                    )
            optimizer.step()

            batch_size = batch_y.numel()
            total_loss += float(loss.detach().item()) * batch_size
            processed += batch_size

        train_loss = total_loss / processed
        validation_ba: float | None = None

        if valid_x is not None and valid_y is not None:
            model.eval()
            with torch.inference_mode():
                validation_logits = model(valid_x, feature_mask=valid_mask)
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
    return TrainingResult(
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
