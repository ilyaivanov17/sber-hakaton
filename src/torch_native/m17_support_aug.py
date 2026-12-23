# -*- coding: utf-8 -*-
"""M17 research module: training-only structured channel dropout with mask-correct exclusion.

M13 architecture, class-weighted CE, optimizer, schedule and evaluation are unchanged.
Augmentation is applied only to training batches; validation/target inputs are untouched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from src.torch_native.contracts import CLASS_COUNT, validate_feature_batch, validate_feature_mask_batch
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.model import MLPClassifier
from src.torch_native.normalization import apply_normalizer, fit_normalizer

SIGNAL_ROWS = list(range(17)) + list(range(18, 35))


def available_channels(mask: torch.Tensor) -> torch.Tensor:
    """Return [N,17] bool: channel has at least one mask-true cell in either direction."""
    if mask.ndim != 4 or mask.shape[1:] != (2, 17, 100):
        raise ValueError("mask must be [N,2,17,100]")
    return mask.any(dim=1).any(dim=2)


def drop_channel_inplace(features: torch.Tensor, mask: torch.Tensor, index: int, channel: int) -> None:
    """Drop channel c for sample index: zero signal rows (cooling c, heating 18+c), mask false; shared rows untouched."""
    if channel < 0 or channel >= 17:
        raise ValueError("channel must be 0..16")
    features[index, channel, :] = 0.0
    features[index, 18 + channel, :] = 0.0
    mask[index, :, channel, :] = False


def structured_channel_dropout(features: torch.Tensor, mask: torch.Tensor, p: float = 0.2, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Training-only augmentation: with prob p hide exactly one available channel if >=2 are available."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0,1]")
    validate_feature_batch(features)
    validate_feature_mask_batch(mask, features=features, require_support=True)
    n = features.shape[0]
    a = features.clone(); m = mask.clone()
    avail = available_channels(m)
    avail_count = avail.sum(dim=1)
    stats = {"samples": n, "samples_augmented": 0, "samples_skipped_single_channel": 0, "samples_unchanged": 0,
             "original_support": [float(m[i].float().mean().item()) for i in range(n)],
             "channel_drops": [0] * 17, "dropped_channels": []}
    for i in range(n):
        n_avail = int(avail_count[i].item())
        if n_avail < 2:
            stats["samples_skipped_single_channel"] += 1
            continue
        u = float(torch.rand(1, generator=generator).item())
        if u >= p:
            stats["samples_unchanged"] += 1
            continue
        candidates = torch.nonzero(avail[i], as_tuple=False).flatten().tolist()
        pick = int(torch.randint(len(candidates), (1,), generator=generator).item())
        c = int(candidates[pick])
        drop_channel_inplace(a, m, i, c)
        stats["samples_augmented"] += 1; stats["channel_drops"][c] += 1; stats["dropped_channels"].append(c)
    stats["augmented_support"] = [float(m[i].float().mean().item()) for i in range(n)]
    stats["original_support_mean"] = round(sum(stats["original_support"]) / max(1, n), 6)
    stats["augmented_support_mean"] = round(sum(stats["augmented_support"]) / max(1, n), 6)
    stats["augmented_fraction"] = round(stats["samples_augmented"] / max(1, n), 6)
    # Validate final tensors; ensures mask semantics and no mask-false non-sentinel.
    validate_feature_batch(a)
    validate_feature_mask_batch(m, features=a, require_support=True)
    if not bool(torch.isfinite(a).all().item()):
        raise FloatingPointError("non-finite features after augmentation")
    return a, m, stats


def class_weight_tensor(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.tensor([(labels == i).sum().item() for i in range(CLASS_COUNT)], dtype=torch.float32)
    if bool((counts == 0).any().item()):
        raise ValueError("missing source class")
    return counts.sum() / (CLASS_COUNT * counts)


@dataclass
class M17Result:
    model: MLPClassifier
    normalizer: Any
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None
    p: float


def train_m17(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, *, seed: int, p: float = 0.2, max_epochs: int = 30, batch_size: int = 128, lr: float = 1e-3, wd: float = 1e-4, dropout: float = 0.2, patience: int = 6, validation: dict | None = None) -> M17Result:
    norm = fit_normalizer(x, feature_mask=mask); x_n = apply_normalizer(x, norm, feature_mask=mask)
    val_x_n = val_mask = val_y = None
    if validation is not None:
        val_x_n = apply_normalizer(validation["x"], norm, feature_mask=validation["mask"])
        val_mask = validation["mask"]; val_y = validation["y"]
    torch.manual_seed(seed)
    perm_gen = torch.Generator(device="cpu"); perm_gen.manual_seed(seed)
    aug_gen = torch.Generator(device="cpu"); aug_gen.manual_seed(seed * 1000003 + 17)
    model = MLPClassifier(dropout=dropout, use_feature_mask=True)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(y))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    history = []; best_ba = None; best_epoch = 0; best_state = None; no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train(); order = torch.randperm(x_n.shape[0], generator=perm_gen)
        loss_sum = 0.0; processed = 0; n_batches = 0; augmented = 0; skipped = 0; dropped = [0] * 17; orig_sup = []; aug_sup = []
        for start in range(0, x_n.shape[0], batch_size):
            idx = order[start:start + batch_size]
            bx = x_n.index_select(0, idx); by = y.index_select(0, idx); bm = mask.index_select(0, idx)
            bx_aug, bm_aug, st = structured_channel_dropout(bx, bm, p=p, generator=aug_gen)
            opt.zero_grad(set_to_none=True)
            logits = model(bx_aug, feature_mask=bm_aug)
            loss = criterion(logits, by)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            for par in model.parameters():
                if par.grad is not None and not bool(torch.isfinite(par.grad).all().item()):
                    raise FloatingPointError("non-finite gradient")
            opt.step()
            bs = by.numel(); processed += bs; n_batches += 1; loss_sum += float(loss.detach().item()) * bs
            augmented += st["samples_augmented"]; skipped += st["samples_skipped_single_channel"]
            dropped = [a + b for a, b in zip(dropped, st["channel_drops"])]; orig_sup.append(st["original_support_mean"]); aug_sup.append(st["augmented_support_mean"])
        train_loss = loss_sum / processed
        val_ba = None; val_recall = None
        if val_x_n is not None:
            model.eval()
            with torch.inference_mode():
                logits = model(val_x_n, feature_mask=val_mask); pred = logits.argmax(dim=1)
                m = compute_classification_metrics(val_y, pred, require_all_true_classes=True)
                val_ba = float(m.balanced_accuracy.item()); val_recall = [round(float(v), 6) for v in m.per_class_recall.tolist()]
            if best_ba is None or val_ba > best_ba:
                best_ba = val_ba; best_epoch = epoch; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6), "validation_balanced_accuracy": val_ba, "validation_per_class_recall": val_recall,
                        "augmented_samples": augmented, "skipped_single_channel": skipped, "augmented_fraction": round(augmented / max(1, processed), 6),
                        "channel_drop_counts": {f"R{i+1}": dropped[i] for i in range(17) if dropped[i]}, "original_support_mean": round(sum(orig_sup) / max(1, len(orig_sup)), 6), "augmented_support_mean": round(sum(aug_sup) / max(1, len(aug_sup)), 6)})
        if val_x_n is not None and no_improve >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    model.eval()
    return M17Result(model=model, normalizer=norm, history=history, best_epoch=best_epoch, best_validation_balanced_accuracy=best_ba, p=p)


@torch.inference_mode()
def predict_m17(model: MLPClassifier, x: torch.Tensor, mask: torch.Tensor, normalizer) -> list[int]:
    xn = apply_normalizer(x, normalizer, feature_mask=mask)
    return model(xn, feature_mask=mask).argmax(dim=1).cpu().tolist()
