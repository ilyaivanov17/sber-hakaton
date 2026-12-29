"""Stage 3 adaptation adapters for the isolated Phase-Residual MLP.

Research-only, synthetic-testable training adapters. They reuse the existing
PhaseResidualMLP, Source-TRAIN normalizer and generic loss primitives; they do
not create a new feature builder, read real data, fit Target labels, or
authorize a real-data experiment. Target calibration tensors are unlabeled and
are used only as unlabeled adaptation examples under an explicitly separate
research mode.

Modes implemented here:
- Deep CORAL covariance alignment;
- multi-kernel MMD alignment;
- DANN gradient-reversal domain adversarial training;
- synchronized-pair contrastive alignment (InfoNCE).

Zero-shot M0 is not implemented by this module; the caller must keep a separate
frozen Source-only model/checkpoint as the reference.
"""

from __future__ import annotations

import hashlib
import json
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
from src.torch_native.domain_losses import (
    multi_kernel_mmd_loss,
    paired_sensor_info_nce_loss,
)
from src.torch_native.m9_uda import (
    DomainDiscriminator,
    coral_loss,
    gradient_reverse,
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

ALLOWED_METHODS = ("coral", "mmd", "dann", "paired_contrastive")


@dataclass(frozen=True)
class PhaseResidualAdaptationConfig:
    """Bounded synthetic/research training settings; no Target selection."""

    method: str = "coral"
    max_epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.20
    adaptation_weight: float = 1.0
    seed: int = 42
    min_delta: float = 0.0
    patience: int = 5
    mmd_kernel_mul: float = 2.0
    mmd_kernel_num: int = 5
    mmd_fix_sigma: float | None = None
    dann_warmup_epochs: int = 3
    dann_hidden: int = 32
    dann_dropout: float = 0.1
    paired_temperature: float = 0.1

    def __post_init__(self) -> None:
        if self.method not in ALLOWED_METHODS:
            raise ValueError(f"method must be one of {ALLOWED_METHODS}.")
        for name, value in (
            ("max_epochs", self.max_epochs),
            ("batch_size", self.batch_size),
            ("patience", self.patience),
            ("mmd_kernel_num", self.mmd_kernel_num),
            ("dann_warmup_epochs", self.dann_warmup_epochs),
            ("dann_hidden", self.dann_hidden),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name, value in (
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
            ("dropout", self.dropout),
            ("adaptation_weight", self.adaptation_weight),
            ("min_delta", self.min_delta),
            ("mmd_kernel_mul", self.mmd_kernel_mul),
            ("dann_dropout", self.dann_dropout),
            ("paired_temperature", self.paired_temperature),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 <= self.dann_dropout < 1.0:
            raise ValueError("dropout values must be in [0, 1).")
        if self.adaptation_weight < 0 or self.min_delta < 0:
            raise ValueError("adaptation_weight and min_delta cannot be negative.")
        if self.mmd_kernel_mul <= 1.0:
            raise ValueError("mmd_kernel_mul must be greater than 1.")
        if self.mmd_fix_sigma is not None and (
            isinstance(self.mmd_fix_sigma, bool)
            or not isinstance(self.mmd_fix_sigma, (int, float))
            or not math.isfinite(float(self.mmd_fix_sigma))
            or float(self.mmd_fix_sigma) <= 0.0
        ):
            raise ValueError("mmd_fix_sigma must be a finite positive number or None.")
        if self.paired_temperature <= 0:
            raise ValueError("paired_temperature must be positive.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")


@dataclass(frozen=True)
class PhaseResidualAdaptationResult:
    """Adapted model plus Source-fitted normalization and provenance digests."""

    model: PhaseResidualMLP
    normalizer: PhaseResidualNormalizerState
    method: str
    pack: str
    class_order: tuple[str, ...]
    sensor: str
    preprocessing_version: str
    config: PhaseResidualAdaptationConfig
    history: tuple[dict[str, object], ...]
    best_epoch: int
    best_validation_balanced_accuracy: float | None
    source_train_count: int
    target_calibration_count: int
    target_calibration_roster_sha256: str
    evaluation_overlap_checked: bool


def _identity(pack: str, class_order: Sequence[str], sensor: str, preprocessing_version: str) -> tuple[str, tuple[str, ...], str, str]:
    for name, value in (("pack", pack), ("sensor", sensor), ("preprocessing_version", preprocessing_version)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
    canonical = tuple(str(value).strip() for value in class_order)
    if len(canonical) != CLASS_COUNT or len(set(canonical)) != CLASS_COUNT:
        raise ValueError("class_order must contain seven unique Pack-scoped labels.")
    if canonical != pack_class_order(pack):
        raise ValueError("class_order must be Pack-scoped air, Analyte_1..Analyte_6.")
    sensor_value = sensor.strip().upper()
    if sensor_value not in {"A", "B"}:
        raise ValueError("sensor must be 'A' or 'B'.")
    return pack.strip(), canonical, sensor_value, preprocessing_version.strip()


def _roster_digest(ids: Sequence[str]) -> str:
    payload = json.dumps(list(ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_ids(ids: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(ids, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings, not a single string.")
    values = tuple(str(value) for value in ids)
    if not values:
        raise ValueError(f"{name} must be non-empty.")
    if any(not value.strip() for value in values):
        raise ValueError(f"{name} must contain non-empty strings.")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique IDs.")
    return values


def _check_evaluation_overlap(roster: Sequence[str], evaluation_ids: Sequence[str] | None, name: str) -> None:
    if evaluation_ids is None:
        return
    evaluation = set(_validate_ids(evaluation_ids, "evaluation_ids"))
    overlap = sorted(set(roster) & evaluation)
    if overlap:
        raise ValueError(f"{name} overlaps evaluation IDs: {overlap[:5]}.")


def _class_weights(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.tensor([(labels == i).sum().item() for i in range(CLASS_COUNT)], dtype=torch.float32)
    if bool((counts == 0).any().item()):
        raise ValueError("Source TRAIN is missing one or more classes.")
    return counts.sum() / (CLASS_COUNT * counts)


def _embedding_and_logits(model: PhaseResidualMLP, features: torch.Tensor, feature_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return penultimate embedding and logits without modifying PhaseResidualMLP."""
    validate_phase_residual_batch(features, feature_mask)
    masked = torch.where(feature_mask, features, torch.zeros_like(features))
    model_input = torch.cat((masked.flatten(start_dim=1), feature_mask.to(dtype=features.dtype).flatten(start_dim=1)), dim=1)
    network = model.network
    embedding = network[:-1](model_input)
    logits = network[-1](embedding)
    if not bool(torch.isfinite(embedding).all().item()) or not bool(torch.isfinite(logits).all().item()):
        raise FloatingPointError("Phase-Residual embeddings/logits are non-finite.")
    return embedding, logits


def _source_validation(
    model: PhaseResidualMLP,
    features: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    model.eval()
    with torch.inference_mode():
        logits = model(features, mask)
        metrics = compute_classification_metrics(labels, logits.argmax(dim=1), require_all_true_classes=True)
        return float(metrics.balanced_accuracy.item())


def _validate_validation_args(features, mask, labels):
    supplied = (features is not None, mask is not None, labels is not None)
    if any(supplied) and not all(supplied):
        raise ValueError("Source validation features, mask and labels must be supplied together.")
    return all(supplied)


def train_phase_residual_adaptation(
    source_train_features: torch.Tensor,
    source_train_mask: torch.Tensor,
    source_train_labels: torch.Tensor,
    target_calibration_features: torch.Tensor,
    target_calibration_mask: torch.Tensor,
    *,
    target_calibration_ids: Sequence[str],
    evaluation_ids: Sequence[str] | None = None,
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
    config: PhaseResidualAdaptationConfig = PhaseResidualAdaptationConfig(),
    source_validation_features: torch.Tensor | None = None,
    source_validation_mask: torch.Tensor | None = None,
    source_validation_labels: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> PhaseResidualAdaptationResult:
    """Train a Source-CE + unlabeled adaptation model for CORAL/MMD/DANN.

    The target calibration tensors have no label argument. They may be used
    only in a declared M2/target-calibration research mode, never as strict
    zero-shot. No outer evaluation or Target scoring exists in this API.
    """
    if config.method not in ("coral", "mmd", "dann"):
        raise ValueError("Use train_phase_residual_paired_contrastive for paired_contrastive.")
    pack_v, class_v, sensor_v, preprocessing_v = _identity(pack, class_order, sensor, preprocessing_version)
    validate_phase_residual_batch(source_train_features, source_train_mask)
    validate_phase_residual_batch(target_calibration_features, target_calibration_mask)
    validate_label_tensor(source_train_labels, class_count=CLASS_COUNT, expected_count=source_train_features.shape[0], require_all_classes=True)
    target_ids = _validate_ids(target_calibration_ids, "target_calibration_ids")
    if len(target_ids) != target_calibration_features.shape[0]:
        raise ValueError("target_calibration_ids count must match target calibration rows.")
    _check_evaluation_overlap(target_ids, evaluation_ids, "target_calibration_ids")
    has_validation = _validate_validation_args(source_validation_features, source_validation_mask, source_validation_labels)
    if target_calibration_features.shape[0] < 2:
        raise ValueError("Adaptation requires at least two unlabeled target-calibration rows.")
    if has_validation:
        validate_phase_residual_batch(source_validation_features, source_validation_mask)
        validate_label_tensor(source_validation_labels, class_count=CLASS_COUNT, expected_count=source_validation_features.shape[0], require_all_classes=True)

    target_device = torch.device(device if device is not None else source_train_features.device)
    normalizer = fit_phase_residual_normalizer(source_train_features, source_train_mask)
    train_x, train_mask = apply_phase_residual_normalizer(source_train_features, source_train_mask, normalizer)
    target_x, target_mask = apply_phase_residual_normalizer(target_calibration_features, target_calibration_mask, normalizer)
    train_y = source_train_labels.to(device=target_device)

    if has_validation:
        assert source_validation_features is not None and source_validation_mask is not None and source_validation_labels is not None
        valid_x, valid_mask = apply_phase_residual_normalizer(source_validation_features, source_validation_mask, normalizer)
        valid_y = source_validation_labels.to(target_device)
        validation_tuple = (valid_x.to(target_device), valid_mask.to(target_device), valid_y)
    else:
        validation_tuple = None

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    source_generator = torch.Generator(device="cpu"); source_generator.manual_seed(config.seed)
    target_generator = torch.Generator(device="cpu"); target_generator.manual_seed(config.seed + 1)

    model = PhaseResidualMLP(dropout=config.dropout).to(target_device)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_y).to(target_device))
    parameters = list(model.parameters())
    discriminator = None
    if config.method == "dann":
        discriminator = DomainDiscriminator(feature_dim=64, hidden=config.dann_hidden, dropout=config.dann_dropout).to(target_device)
        parameters.extend(discriminator.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=float(config.learning_rate), weight_decay=float(config.weight_decay))
    history: list[dict[str, object]] = []
    best_ba: float | None = None
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        if discriminator is not None:
            discriminator.train()
        order = torch.randperm(train_x.shape[0], generator=source_generator)
        total_loss = total_ce = total_adapt = 0.0
        processed = 0
        for start in range(0, train_x.shape[0], config.batch_size):
            raw_indices = order[start:start + config.batch_size]
            if raw_indices.numel() < 2:
                continue
            batch_indices = raw_indices.to(target_device)
            bx = train_x.index_select(0, batch_indices).to(target_device)
            bm = train_mask.index_select(0, batch_indices).to(target_device)
            by = train_y.index_select(0, batch_indices)
            t_indices = torch.randint(0, target_x.shape[0], (min(config.batch_size, target_x.shape[0]),), generator=target_generator).to(target_device)
            tx = target_x.index_select(0, t_indices).to(target_device)
            tm = target_mask.index_select(0, t_indices).to(target_device)
            optimizer.zero_grad(set_to_none=True)
            source_embedding, source_logits = _embedding_and_logits(model, bx, bm)
            class_loss = criterion(source_logits, by)
            if config.method == "coral":
                target_embedding, _ = _embedding_and_logits(model, tx, tm)
                adapt_loss = coral_loss(source_embedding, target_embedding)
            else:
                target_embedding, _ = _embedding_and_logits(model, tx, tm)
                if config.method == "mmd":
                    adapt_loss = multi_kernel_mmd_loss(source_embedding, target_embedding, kernel_mul=config.mmd_kernel_mul, kernel_num=config.mmd_kernel_num, fix_sigma=config.mmd_fix_sigma)
                else:
                    assert discriminator is not None
                    ramp = min(1.0, float(epoch) / float(config.dann_warmup_epochs))
                    source_domain = discriminator(gradient_reverse(source_embedding, ramp))
                    target_domain = discriminator(gradient_reverse(target_embedding, ramp))
                    adapt_loss = 0.5 * (
                        nn.functional.binary_cross_entropy_with_logits(source_domain, torch.ones_like(source_domain))
                        + nn.functional.binary_cross_entropy_with_logits(target_domain, torch.zeros_like(target_domain))
                    )
            loss = class_loss + float(config.adaptation_weight) * adapt_loss
            if not bool(torch.isfinite(loss).item()) or not bool(torch.isfinite(class_loss).item()) or not bool(torch.isfinite(adapt_loss).item()):
                raise FloatingPointError(f"Non-finite adaptation loss at epoch {epoch}.")
            loss.backward()
            for parameter in parameters:
                if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
                    raise FloatingPointError(f"Non-finite adaptation gradient at epoch {epoch}.")
            optimizer.step()
            count = by.numel()
            total_loss += float(loss.detach().item()) * count
            total_ce += float(class_loss.detach().item()) * count
            total_adapt += float(adapt_loss.detach().item()) * count
            processed += count

        validation_ba: float | None = None
        if validation_tuple is not None:
            validation_ba = _source_validation(model, *validation_tuple)
            improved = best_ba is None or validation_ba > best_ba + config.min_delta
            if improved:
                best_ba = validation_ba
                best_epoch = epoch
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / processed, 6),
            "source_ce_loss": round(total_ce / processed, 6),
            "adaptation_loss": round(total_adapt / processed, 6),
            "validation_balanced_accuracy": validation_ba,
        })
        if validation_tuple is not None and epochs_without_improvement >= config.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    model.eval()
    return PhaseResidualAdaptationResult(
        model=model,
        normalizer=normalizer,
        method=config.method,
        pack=pack_v,
        class_order=class_v,
        sensor=sensor_v,
        preprocessing_version=preprocessing_v,
        config=config,
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_balanced_accuracy=best_ba,
        source_train_count=int(source_train_features.shape[0]),
        target_calibration_count=int(target_calibration_features.shape[0]),
        target_calibration_roster_sha256=_roster_digest(target_ids),
        evaluation_overlap_checked=evaluation_ids is not None,
    )


def train_phase_residual_paired_contrastive(
    source_pair_features: torch.Tensor,
    source_pair_mask: torch.Tensor,
    source_pair_labels: torch.Tensor,
    source_pair_ids: Sequence[str],
    target_pair_features: torch.Tensor,
    target_pair_mask: torch.Tensor,
    target_pair_ids: Sequence[str],
    *,
    evaluation_ids: Sequence[str] | None = None,
    pack: str,
    class_order: Sequence[str],
    sensor: str,
    preprocessing_version: str,
    config: PhaseResidualAdaptationConfig = PhaseResidualAdaptationConfig(method="paired_contrastive"),
    device: torch.device | str | None = None,
) -> PhaseResidualAdaptationResult:
    """Train synchronized-pair source-CE + InfoNCE; target labels are absent.

    Pair-ID sets must match exactly. This is a separate M5/synchronized-pair
    research regime, not a strict zero-shot or label-only few-shot method.
    """
    if config.method != "paired_contrastive":
        raise ValueError("config.method must be 'paired_contrastive' for paired training.")
    pack_v, class_v, sensor_v, preprocessing_v = _identity(pack, class_order, sensor, preprocessing_version)
    validate_phase_residual_batch(source_pair_features, source_pair_mask)
    validate_phase_residual_batch(target_pair_features, target_pair_mask)
    validate_label_tensor(source_pair_labels, class_count=CLASS_COUNT, expected_count=source_pair_features.shape[0], require_all_classes=True)
    if source_pair_features.shape[0] != target_pair_features.shape[0] or source_pair_features.shape[0] < 2:
        raise ValueError("Paired contrastive training requires at least two synchronized pairs of equal count.")
    source_ids = _validate_ids(source_pair_ids, "source_pair_ids")
    target_ids = _validate_ids(target_pair_ids, "target_pair_ids")
    if len(source_ids) != source_pair_features.shape[0] or len(target_ids) != target_pair_features.shape[0]:
        raise ValueError("Pair-ID counts must match feature rows.")
    if set(source_ids) != set(target_ids):
        raise ValueError("Source and target pair-ID sets must match exactly.")
    _check_evaluation_overlap(source_ids, evaluation_ids, "pair IDs")
    target_device = torch.device(device if device is not None else source_pair_features.device)
    normalizer = fit_phase_residual_normalizer(source_pair_features, source_pair_mask)
    train_x, train_mask = apply_phase_residual_normalizer(source_pair_features, source_pair_mask, normalizer)
    target_x, target_mask = apply_phase_residual_normalizer(target_pair_features, target_pair_mask, normalizer)
    train_y = source_pair_labels.to(target_device)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    generator = torch.Generator(device="cpu"); generator.manual_seed(config.seed)
    model = PhaseResidualMLP(dropout=config.dropout).to(target_device)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_y).to(target_device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.learning_rate), weight_decay=float(config.weight_decay))
    history: list[dict[str, object]] = []
    target_index = {pair_id: i for i, pair_id in enumerate(target_ids)}
    target_order = [target_index[pair_id] for pair_id in source_ids]
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(source_pair_features.shape[0], generator=generator)
        total_loss = total_ce = total_pair = 0.0
        processed = 0
        for start in range(0, source_pair_features.shape[0], config.batch_size):
            batch_indices = order[start:start + config.batch_size]
            if batch_indices.numel() < 2:
                continue
            source_indices = batch_indices.to(target_device)
            target_indices = torch.tensor([target_order[int(i)] for i in batch_indices.tolist()], dtype=torch.long).to(target_device)
            bx = train_x.index_select(0, source_indices).to(target_device)
            bm = train_mask.index_select(0, source_indices).to(target_device)
            by = train_y.index_select(0, source_indices)
            tx = target_x.index_select(0, target_indices).to(target_device)
            tm = target_mask.index_select(0, target_indices).to(target_device)
            optimizer.zero_grad(set_to_none=True)
            source_embedding, source_logits = _embedding_and_logits(model, bx, bm)
            target_embedding, _ = _embedding_and_logits(model, tx, tm)
            class_loss = criterion(source_logits, by)
            pair_loss = paired_sensor_info_nce_loss(
                source_embedding,
                target_embedding,
                [source_ids[int(i)] for i in batch_indices.tolist()],
                [source_ids[int(i)] for i in batch_indices.tolist()],
                temperature=config.paired_temperature,
            )
            loss = class_loss + float(config.adaptation_weight) * pair_loss
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite paired-contrastive loss at epoch {epoch}.")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
                    raise FloatingPointError(f"Non-finite paired-contrastive gradient at epoch {epoch}.")
            optimizer.step()
            count = by.numel()
            total_loss += float(loss.detach().item()) * count
            total_ce += float(class_loss.detach().item()) * count
            total_pair += float(pair_loss.detach().item()) * count
            processed += count
        if processed == 0:
            raise ValueError("No paired batch of at least two pairs could be formed.")
        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / processed, 6),
            "source_ce_loss": round(total_ce / processed, 6),
            "paired_contrastive_loss": round(total_pair / processed, 6),
        })
    model.eval()
    return PhaseResidualAdaptationResult(
        model=model,
        normalizer=normalizer,
        method=config.method,
        pack=pack_v,
        class_order=class_v,
        sensor=sensor_v,
        preprocessing_version=preprocessing_v,
        config=config,
        history=tuple(history),
        best_epoch=len(history),
        best_validation_balanced_accuracy=None,
        source_train_count=int(source_pair_features.shape[0]),
        target_calibration_count=int(target_pair_features.shape[0]),
        target_calibration_roster_sha256=_roster_digest(target_ids),
        evaluation_overlap_checked=evaluation_ids is not None,
    )


@torch.inference_mode()
def predict_phase_residual_adapted(
    result: PhaseResidualAdaptationResult,
    features: torch.Tensor,
    feature_mask: torch.Tensor,
) -> list[int]:
    """Label-free prediction with the Source-fitted normalizer."""
    validate_phase_residual_batch(features, feature_mask)
    normalized, usable_mask = apply_phase_residual_normalizer(features, feature_mask, result.normalizer)
    result.model.eval()
    return result.model(normalized, usable_mask).argmax(dim=1).cpu().tolist()


__all__ = [
    "ALLOWED_METHODS",
    "PhaseResidualAdaptationConfig",
    "PhaseResidualAdaptationResult",
    "predict_phase_residual_adapted",
    "train_phase_residual_adaptation",
    "train_phase_residual_paired_contrastive",
]
