"""M6 supervised few-shot adaptation helpers (torch-only, no NumPy).

Three fixed variants:
  * frozen feature extractor + classifier-head fine-tuning;
  * regularized fine-tuning of the last block + head (L2-SP anchor to source);
  * class prototypes from source embeddings and target calibration embeddings.

Calibration/evaluation separation is enforced by the caller: these helpers
receive only target calibration rows for fitting and target evaluation rows for
inference. Evaluation labels are never passed to fitting functions.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_native.model import MLPClassifier, MaskedCNN1D, predict_classes

CLASS_COUNT = 7


@dataclass(frozen=True)
class M6Config:
    source_per_class: int = 20
    head_epochs: int = 60
    head_lr: float = 5e-3
    head_weight_decay: float = 1e-4
    head_anchor: float = 1e-2
    last_block_epochs: int = 10
    last_block_lr: float = 2e-4
    last_block_weight_decay: float = 1e-4
    last_block_anchor: float = 1e-2
    source_domain_weight: float = 0.5


def head_module(model: nn.Module) -> nn.Module:
    if isinstance(model, MLPClassifier):
        return model.network[-1]
    if isinstance(model, MaskedCNN1D):
        return model.classifier
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Linear):
        # M7 compact representation models expose a standard classifier head.
        return classifier
    raise TypeError(f"Unsupported M6 model type: {type(model).__name__}")


def _model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def extract_embeddings(
    model: nn.Module,
    normalized_features: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return penultimate embeddings by capturing the classifier-head input."""
    head = head_module(model)
    captured: list[torch.Tensor] = []

    def hook(_module, inputs, _output):
        captured.append(inputs[0].detach().cpu())

    handle = head.register_forward_hook(hook)
    was_training = model.training
    device = _model_device(model)
    try:
        model.eval()
        with torch.no_grad():
            model(
                normalized_features.to(device=device),
                feature_mask=(
                    feature_mask.to(device=device) if feature_mask is not None else None
                ),
            )
    finally:
        handle.remove()
        model.train(was_training)
    if len(captured) != 1:
        raise RuntimeError(f"Expected one captured head input, got {len(captured)}.")
    return captured[0]


def select_source_indices(labels: torch.Tensor, *, per_class: int) -> torch.Tensor:
    """Deterministic source subset: first `per_class` rows per class."""
    selected: list[int] = []
    for class_index in range(CLASS_COUNT):
        rows = torch.nonzero(labels == class_index, as_tuple=False).flatten().tolist()
        selected.extend(rows[: max(0, int(per_class))])
    if not selected:
        raise ValueError("Source subset is empty.")
    return torch.tensor(selected, dtype=torch.long)


def domain_weights(n_source: int, n_target: int, *, source_weight: float = 0.5) -> torch.Tensor:
    if n_source < 1 or n_target < 1:
        raise ValueError("Both source and target calibration sets must be non-empty.")
    target_weight = 1.0 - float(source_weight)
    return torch.cat(
        (
            torch.full((n_source,), float(source_weight) / n_source, dtype=torch.float32),
            torch.full((n_target,), target_weight / n_target, dtype=torch.float32),
        )
    )


def _init_head_from(model: nn.Module, device: torch.device) -> nn.Linear:
    source_head = head_module(model)
    if not isinstance(source_head, nn.Linear):
        raise TypeError("M6 classifier head must be torch.nn.Linear.")
    head = nn.Linear(source_head.in_features, source_head.out_features).to(device)
    head.load_state_dict(source_head.state_dict())
    return head


def _weighted_ce(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    return (per_sample * weights.to(device=logits.device)).sum()


def train_head(
    source_embeddings: torch.Tensor,
    source_labels: torch.Tensor,
    target_embeddings: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    base_model: nn.Module,
    config: M6Config,
    seed: int = 42,
) -> nn.Linear:
    """Frozen extractor; head initialized from source and fit on source + target calibration."""
    device = _model_device(base_model)
    head = _init_head_from(base_model, device)
    anchor = {name: parameter.detach().clone() for name, parameter in head.named_parameters()}
    embeddings = torch.cat((source_embeddings, target_embeddings), dim=0).to(device)
    labels = torch.cat((source_labels, target_labels), dim=0).to(device)
    weights = domain_weights(
        int(source_embeddings.shape[0]),
        int(target_embeddings.shape[0]),
        source_weight=config.source_domain_weight,
    ).to(device)
    optimizer = torch.optim.Adam(
        head.parameters(), lr=config.head_lr, weight_decay=config.head_weight_decay
    )
    torch.manual_seed(seed)
    head.train()
    for _epoch in range(config.head_epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = head(embeddings)
        loss = _weighted_ce(logits, labels, weights)
        loss = loss + config.head_anchor * sum(
            ((parameter - anchor[name]) ** 2).sum() for name, parameter in head.named_parameters()
        )
        loss.backward()
        optimizer.step()
    head.eval()
    return head


def train_last_block(
    normalized_source_features: torch.Tensor,
    source_feature_mask: torch.Tensor,
    source_labels: torch.Tensor,
    normalized_target_features: torch.Tensor,
    target_feature_mask: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    base_model: nn.Module,
    config: M6Config,
    seed: int = 42,
) -> nn.Module:
    """L2-SP-regularized fine-tuning of the last block + head on source + target calibration."""
    model = copy.deepcopy(base_model)
    device = _model_device(model)
    for parameter in model.parameters():
        parameter.requires_grad = False
    if isinstance(model, MLPClassifier):
        trainable_modules: Sequence[nn.Module] = (model.network[4:],)
    elif isinstance(model, MaskedCNN1D):
        trainable_modules = (model.encoder[-2:], model.classifier)
    else:
        raise TypeError(f"Unsupported M6 model type: {type(model).__name__}")
    for module in trainable_modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters for the last-block variant.")
    anchor = {name: parameter.detach().clone() for name, parameter in trainable}
    features = torch.cat((normalized_source_features, normalized_target_features), dim=0).to(device)
    masks = torch.cat((source_feature_mask, target_feature_mask), dim=0).to(device)
    labels = torch.cat((source_labels, target_labels), dim=0).to(device)
    weights = domain_weights(
        int(normalized_source_features.shape[0]),
        int(normalized_target_features.shape[0]),
        source_weight=config.source_domain_weight,
    ).to(device)
    optimizer = torch.optim.Adam(
        [parameter for _, parameter in trainable],
        lr=config.last_block_lr,
        weight_decay=config.last_block_weight_decay,
    )
    torch.manual_seed(seed)
    model.train()
    for _epoch in range(config.last_block_epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, feature_mask=masks)
        loss = _weighted_ce(logits, labels, weights)
        loss = loss + config.last_block_anchor * sum(
            ((parameter - anchor[name]) ** 2).sum() for name, parameter in trainable
        )
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def predict_head(head: nn.Linear, embeddings: torch.Tensor) -> torch.Tensor:
    head.eval()
    with torch.no_grad():
        logits = head(embeddings.to(device=_model_device(head)))
        return logits.argmax(dim=1).detach().cpu()


@torch.no_grad()
def prototype_predict(
    source_embeddings: torch.Tensor,
    source_labels: torch.Tensor,
    target_calibration_embeddings: torch.Tensor,
    target_calibration_labels: torch.Tensor,
    target_eval_embeddings: torch.Tensor,
    *,
    source_weight: float = 0.5,
) -> torch.Tensor:
    """Cosine class prototypes combining source and target-calibration examples."""
    if source_embeddings.shape[0] < 1 or target_calibration_embeddings.shape[0] < 1:
        raise ValueError("Prototype variant needs source and target-calibration examples.")
    source_embeddings = F.normalize(source_embeddings.float(), p=2, dim=1)
    target_embeddings = F.normalize(target_calibration_embeddings.float(), p=2, dim=1)
    eval_embeddings = F.normalize(target_eval_embeddings.float(), p=2, dim=1)
    source_prototypes = []
    target_prototypes = []
    for class_index in range(CLASS_COUNT):
        source_rows = source_embeddings[source_labels == class_index]
        target_rows = target_embeddings[target_calibration_labels == class_index]
        if source_rows.numel() == 0 or target_rows.numel() == 0:
            raise ValueError(f"Missing class {class_index} in source or target calibration.")
        source_prototypes.append(source_rows.mean(dim=0))
        target_prototypes.append(target_rows.mean(dim=0))
    source_prototypes_tensor = F.normalize(torch.stack(source_prototypes), p=2, dim=1)
    target_prototypes_tensor = F.normalize(torch.stack(target_prototypes), p=2, dim=1)
    combined = F.normalize(
        float(source_weight) * source_prototypes_tensor
        + (1.0 - float(source_weight)) * target_prototypes_tensor,
        p=2,
        dim=1,
    )
    return (eval_embeddings @ combined.T).argmax(dim=1)


def predict_model(
    model: nn.Module,
    normalized_features: torch.Tensor,
    feature_mask: torch.Tensor,
) -> torch.Tensor:
    return predict_classes(model, normalized_features, feature_mask=feature_mask).detach().cpu()


__all__ = [
    "M6Config",
    "domain_weights",
    "extract_embeddings",
    "head_module",
    "predict_head",
    "predict_model",
    "prototype_predict",
    "select_source_indices",
    "train_head",
    "train_last_block",
]
