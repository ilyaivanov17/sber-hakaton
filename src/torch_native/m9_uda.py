"""M9.2 controlled unsupervised domain adaptation (research only; torch-only).

Protocol guard:
* calibration is selected from label-free measurement timestamps only;
* evaluation sample IDs are disjoint from calibration sample IDs;
* training functions receive source labels and target calibration features/masks
  only; they never accept target calibration labels or evaluation features;
* evaluation labels are loaded by the caller only after predictions.

M2 implementation here uses target-batch statistics from the unlabeled
calibration subset only (not from the evaluation cohort, unlike the old P7 M2).
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_native.contracts import COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS
from src.torch_native.domain_losses import multi_kernel_mmd_loss
from src.torch_native.normalization import NormalizerState, apply_normalizer


@dataclass(frozen=True)
class UDAConfig:
    calibration_size: int = 70
    epochs: int = 20
    source_batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    coral_weight: float = 1.0
    mmd_weight: float = 1.0
    mmd_kernel_mul: float = 2.0
    mmd_kernel_num: int = 5
    mmd_fix_sigma: float | None = None
    dann_domain_weight: float = 0.5
    dann_warmup_epochs: int = 3
    discriminator_hidden: int = 32
    seed: int = 42


def select_label_free_calibration(
    sample_ids: Sequence[str],
    measurement_keys: Sequence[str],
    *,
    calibration_size: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Select calibration rows using measurement timestamps only.

    The selection key is a SHA-256 digest of the timestamp string. It does not
    read target labels, target features, sample class names, or a label-stratified
    pool. Evaluation is the exact complement.
    """
    if len(sample_ids) != len(measurement_keys):
        raise ValueError("sample_ids and measurement_keys must have the same length.")
    n = len(sample_ids)
    if calibration_size <= 0 or calibration_size >= n:
        raise ValueError("calibration_size must be positive and smaller than the cohort.")
    if len(set(sample_ids)) != n:
        raise ValueError("sample_ids must be unique.")
    keyed = []
    for sample_id, key in zip(sample_ids, measurement_keys):
        digest = hashlib.sha256(f"m9.2|{key}".encode("utf-8")).hexdigest()
        keyed.append((digest, sample_id))
    keyed.sort(key=lambda item: (item[0], item[1]))
    calibration = tuple(sorted(item[1] for item in keyed[:calibration_size]))
    calibration_set = set(calibration)
    evaluation = tuple(sorted(sample_id for sample_id in sample_ids if sample_id not in calibration_set))
    if calibration_set & set(evaluation):
        raise AssertionError("Label-free calibration/evaluation overlap.")
    return calibration, evaluation


def validate_uda_split(calibration_ids: Sequence[str], evaluation_ids: Sequence[str]) -> None:
    """Fail closed if calibration and evaluation sample IDs overlap or are empty."""
    calibration = set(calibration_ids)
    evaluation = set(evaluation_ids)
    if not calibration or not evaluation:
        raise ValueError("Calibration and evaluation must both be non-empty.")
    overlap = calibration & evaluation
    if overlap:
        raise ValueError(f"Calibration/evaluation sample-ID overlap: {len(overlap)} IDs.")


def calibration_metadata(
    sample_ids: Sequence[str],
    measurement_keys: Sequence[str],
    calibration_ids: Sequence[str],
    evaluation_ids: Sequence[str],
) -> dict:
    """Return only label-free split metadata (for audit/output)."""
    validate_uda_split(calibration_ids, evaluation_ids)
    key_by_id = dict(zip(sample_ids, measurement_keys))
    calibration = set(calibration_ids)
    evaluation = set(evaluation_ids)
    return {
        "n_calibration": len(calibration),
        "n_evaluation": len(evaluation),
        "calibration_dates": sorted({key_by_id[s].split("|", 1)[0] for s in calibration}),
        "evaluation_dates": sorted({key_by_id[s].split("|", 1)[0] for s in evaluation}),
        "common_dates": sorted(
            {key_by_id[s].split("|", 1)[0] for s in calibration}
            & {key_by_id[s].split("|", 1)[0] for s in evaluation}
        ),
        "sample_id_overlap": len(calibration & evaluation),
        "selection": "sha256(measurement_date|measurement_time); no labels/features",
    }


def build_mask_aware_input(features: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
    """Build the 7000-d MLP input exactly as MLPClassifier.forward does."""
    mask_float = feature_mask.to(dtype=features.dtype)
    masked_signal = features.clone()
    for direction, signal_rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
        rows = list(signal_rows)
        masked_signal[:, rows, :] = features[:, rows, :] * mask_float[:, direction]
    return torch.cat((masked_signal.flatten(start_dim=1), mask_float.flatten(start_dim=1)), dim=1)


class MLPFeatureClassifier(nn.Module):
    """Expose the existing checkpoint MLP as feature extractor + classifier head."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        if not hasattr(model, "network"):
            raise TypeError("Expected the existing mask-aware MLPClassifier checkpoint.")
        modules = list(model.network)
        if not modules or not isinstance(modules[-1], nn.Linear):
            raise TypeError("MLP checkpoint network must end with a Linear classifier.")
        self.feature_net = nn.Sequential(*modules[:-1])
        self.classifier = modules[-1]

    def embed(self, features: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
        return self.feature_net(build_mask_aware_input(features, feature_mask))

    def forward(self, features: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(features, feature_mask))


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coefficient * grad_output, None


def gradient_reverse(inputs: torch.Tensor, coefficient: float) -> torch.Tensor:
    return _GradientReversal.apply(inputs, coefficient)


class DomainDiscriminator(nn.Module):
    def __init__(self, feature_dim: int, hidden: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings).squeeze(1)


def coral_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    """Deep CORAL covariance discrepancy between source and target embeddings."""
    if source_features.ndim != 2 or target_features.ndim != 2:
        raise ValueError("CORAL expects [N, D] features.")
    if source_features.shape[1] != target_features.shape[1]:
        raise ValueError("CORAL feature dimensions must match.")
    if source_features.shape[0] < 2 or target_features.shape[0] < 2:
        raise ValueError("CORAL needs at least two rows per domain.")
    d = source_features.shape[1]
    source_centered = source_features - source_features.mean(dim=0, keepdim=True)
    target_centered = target_features - target_features.mean(dim=0, keepdim=True)
    source_cov = source_centered.T @ source_centered / (source_features.shape[0] - 1)
    target_cov = target_centered.T @ target_centered / (target_features.shape[0] - 1)
    return torch.mean((source_cov - target_cov) ** 2)


def _balanced_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    recalls = []
    for class_index in range(7):
        mask = labels == class_index
        if bool(mask.any().item()):
            recalls.append(float((predictions[mask] == class_index).float().mean().item()))
    return float(sum(recalls) / len(recalls)) if recalls else 0.0


def _normalized_batch(
    features: torch.Tensor, masks: torch.Tensor, normalizer: NormalizerState
) -> torch.Tensor:
    return apply_normalizer(features, normalizer, feature_mask=masks)


def m2_align_eval(
    calibration_features: torch.Tensor,
    calibration_masks: torch.Tensor,
    evaluation_features: torch.Tensor,
    evaluation_masks: torch.Tensor,
    normalizer: NormalizerState,
) -> torch.Tensor:
    """M2-style target alignment: stats from calibration only; eval features not used in stats."""
    from src.torch_native.adaptation_protocol import align_target_to_source, target_batch_statistics

    indices = list(range(calibration_features.shape[0]))
    stats = target_batch_statistics(calibration_features, calibration_masks, indices)
    aligned = align_target_to_source(
        evaluation_features, evaluation_masks, stats, normalizer
    )
    return apply_normalizer(aligned, normalizer, feature_mask=evaluation_masks)


def train_coral(
    model: nn.Module,
    *,
    normalized_source_features: torch.Tensor,
    source_masks: torch.Tensor,
    source_labels: torch.Tensor,
    normalized_target_calibration_features: torch.Tensor,
    target_calibration_masks: torch.Tensor,
    config: UDAConfig,
    seed: int | None = None,
) -> tuple[MLPFeatureClassifier, list[dict]]:
    """Train source-CE + Deep CORAL covariance using unlabeled calibration only."""
    torch.manual_seed(int(config.seed if seed is None else seed))
    wrapper = MLPFeatureClassifier(model)
    wrapper.train()
    optimizer = torch.optim.Adam(wrapper.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    generator = torch.Generator().manual_seed(int(config.seed if seed is None else seed))
    n_source = int(normalized_source_features.shape[0])
    history = []
    for epoch in range(config.epochs):
        order = torch.randperm(n_source, generator=generator)
        epoch_loss, epoch_class, epoch_coral = 0.0, 0.0, 0.0
        steps = 0
        for start in range(0, n_source, config.source_batch_size):
            indices = order[start : start + config.source_batch_size]
            if indices.numel() < 2:
                continue
            source_batch = normalized_source_features.index_select(0, indices)
            source_mask_batch = source_masks.index_select(0, indices)
            label_batch = source_labels.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            source_embedding = wrapper.embed(source_batch, source_mask_batch)
            target_embedding = wrapper.embed(
                normalized_target_calibration_features, target_calibration_masks
            )
            class_loss = F.cross_entropy(wrapper.classifier(source_embedding), label_batch)
            coral = coral_loss(source_embedding, target_embedding)
            loss = class_loss + config.coral_weight * coral
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            epoch_class += float(class_loss.item())
            epoch_coral += float(coral.item())
            steps += 1
        history.append({
            "method": "Deep_CORAL", "epoch": epoch + 1,
            "loss_total": epoch_loss / max(1, steps),
            "loss_class": epoch_class / max(1, steps),
            "loss_coral": epoch_coral / max(1, steps),
            "source_balanced_accuracy": _balanced_accuracy(
                wrapper(normalized_source_features, source_masks), source_labels
            ),
            "domain_discriminator_accuracy": "",
        })
    wrapper.eval()
    return wrapper, history




def train_mmd(
    model: nn.Module,
    *,
    normalized_source_features: torch.Tensor,
    source_masks: torch.Tensor,
    source_labels: torch.Tensor,
    normalized_target_calibration_features: torch.Tensor,
    target_calibration_masks: torch.Tensor,
    config: UDAConfig,
    seed: int | None = None,
) -> tuple[MLPFeatureClassifier, list[dict]]:
    """Train source CE + multi-kernel MMD using unlabeled calibration only."""
    torch.manual_seed(int(config.seed if seed is None else seed))
    wrapper = MLPFeatureClassifier(model)
    wrapper.train()
    optimizer = torch.optim.Adam(
        wrapper.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(int(config.seed if seed is None else seed))
    n_source = int(normalized_source_features.shape[0])
    history = []
    for epoch in range(config.epochs):
        order = torch.randperm(n_source, generator=generator)
        epoch_loss, epoch_class, epoch_mmd = 0.0, 0.0, 0.0
        steps = 0
        for start in range(0, n_source, config.source_batch_size):
            indices = order[start : start + config.source_batch_size]
            if indices.numel() < 2:
                continue
            source_batch = normalized_source_features.index_select(0, indices)
            source_mask_batch = source_masks.index_select(0, indices)
            label_batch = source_labels.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            source_embedding = wrapper.embed(source_batch, source_mask_batch)
            target_embedding = wrapper.embed(
                normalized_target_calibration_features, target_calibration_masks
            )
            class_loss = F.cross_entropy(wrapper.classifier(source_embedding), label_batch)
            mmd = multi_kernel_mmd_loss(
                source_embedding,
                target_embedding,
                kernel_mul=config.mmd_kernel_mul,
                kernel_num=config.mmd_kernel_num,
                fix_sigma=config.mmd_fix_sigma,
            )
            loss = class_loss + config.mmd_weight * mmd
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            epoch_class += float(class_loss.item())
            epoch_mmd += float(mmd.item())
            steps += 1
        history.append({
            "method": "MMD",
            "epoch": epoch + 1,
            "loss_total": epoch_loss / max(1, steps),
            "loss_class": epoch_class / max(1, steps),
            "loss_mmd": epoch_mmd / max(1, steps),
            "source_balanced_accuracy": _balanced_accuracy(
                wrapper(normalized_source_features, source_masks), source_labels
            ),
            "domain_discriminator_accuracy": "",
        })
    wrapper.eval()
    return wrapper, history


def train_dann(
    model: nn.Module,
    *,
    normalized_source_features: torch.Tensor,
    source_masks: torch.Tensor,
    source_labels: torch.Tensor,
    normalized_target_calibration_features: torch.Tensor,
    target_calibration_masks: torch.Tensor,
    config: UDAConfig,
    seed: int | None = None,
) -> tuple[MLPFeatureClassifier, list[dict], DomainDiscriminator]:
    """Train source-CE + DANN domain-adversarial loss using unlabeled calibration only."""
    torch.manual_seed(int(config.seed if seed is None else seed))
    wrapper = MLPFeatureClassifier(model)
    wrapper.train()
    discriminator = DomainDiscriminator(wrapper.classifier.in_features, config.discriminator_hidden)
    discriminator.train()
    optimizer = torch.optim.Adam(
        list(wrapper.parameters()) + list(discriminator.parameters()),
        lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    generator = torch.Generator().manual_seed(int(config.seed if seed is None else seed))
    n_source = int(normalized_source_features.shape[0])
    history = []
    for epoch in range(config.epochs):
        order = torch.randperm(n_source, generator=generator)
        ramp = min(1.0, float(epoch + 1) / max(1.0, float(config.dann_warmup_epochs)))
        epoch_loss, epoch_class, epoch_domain, epoch_domain_acc = 0.0, 0.0, 0.0, 0.0
        steps = 0
        for start in range(0, n_source, config.source_batch_size):
            indices = order[start : start + config.source_batch_size]
            if indices.numel() < 2:
                continue
            source_batch = normalized_source_features.index_select(0, indices)
            source_mask_batch = source_masks.index_select(0, indices)
            label_batch = source_labels.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            source_embedding = wrapper.embed(source_batch, source_mask_batch)
            target_embedding = wrapper.embed(
                normalized_target_calibration_features, target_calibration_masks
            )
            class_loss = F.cross_entropy(wrapper.classifier(source_embedding), label_batch)
            source_domain = discriminator(gradient_reverse(source_embedding, ramp))
            target_domain = discriminator(gradient_reverse(target_embedding, ramp))
            domain_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(source_domain, torch.zeros_like(source_domain))
                + F.binary_cross_entropy_with_logits(target_domain, torch.ones_like(target_domain))
            )
            loss = class_loss + config.dann_domain_weight * domain_loss
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                domain_acc = 0.5 * (
                    (source_domain < 0).float().mean()
                    + (target_domain > 0).float().mean()
                )
            epoch_loss += float(loss.item())
            epoch_class += float(class_loss.item())
            epoch_domain += float(domain_loss.item())
            epoch_domain_acc += float(domain_acc.item())
            steps += 1
        history.append({
            "method": "DANN", "epoch": epoch + 1,
            "loss_total": epoch_loss / max(1, steps),
            "loss_class": epoch_class / max(1, steps),
            "loss_coral": "",
            "loss_domain": epoch_domain / max(1, steps),
            "source_balanced_accuracy": _balanced_accuracy(
                wrapper(normalized_source_features, source_masks), source_labels
            ),
            "domain_discriminator_accuracy": epoch_domain_acc / max(1, steps),
        })
    wrapper.eval()
    discriminator.eval()
    return wrapper, history, discriminator


@torch.no_grad()
def predict_uda(
    model: nn.Module,
    normalized_features: torch.Tensor,
    feature_masks: torch.Tensor,
) -> torch.Tensor:
    """Predict with a feature/classifier wrapper or checkpoint model; no labels."""
    was_training = model.training
    model.eval()
    try:
        if isinstance(model, MLPFeatureClassifier):
            logits = model(normalized_features, feature_masks)
        else:
            logits = model(normalized_features, feature_mask=feature_masks)
        return logits.argmax(dim=1).cpu()
    finally:
        model.train(was_training)


@torch.no_grad()
def embed_uda(
    model: MLPFeatureClassifier,
    normalized_features: torch.Tensor,
    feature_masks: torch.Tensor,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    try:
        return model.embed(normalized_features, feature_masks).cpu()
    finally:
        model.train(was_training)


__all__ = [
    "DomainDiscriminator",
    "MLPFeatureClassifier",
    "UDAConfig",
    "calibration_metadata",
    "coral_loss",
    "embed_uda",
    "gradient_reverse",
    "m2_align_eval",
    "predict_uda",
    "select_label_free_calibration",
    "train_coral",
    "train_mmd",
    "train_dann",
    "validate_uda_split",
]
