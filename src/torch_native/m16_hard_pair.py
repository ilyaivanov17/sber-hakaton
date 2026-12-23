# -*- coding: utf-8 -*-
"""M16 research module: mask-aware MLP exposing the 64-d embedding and a hard-pair centroid margin loss.

M13 architecture, normalizer, class-weighted CE and training schedule are preserved;
the only change is an optional source-only hard-pair margin term. No production code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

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
from src.torch_native.normalization import fit_normalizer, apply_normalizer

HARD_PAIRS_DEFAULT: tuple[tuple[str, str], ...] = (
    ("Analyte_2", "Analyte_4"),
    ("Analyte_2", "Analyte_5"),
    ("Analyte_4", "Analyte_5"),
    ("Analyte_5", "Analyte_6"),
    ("Analyte_4", "Analyte_6"),
)
M16_ARCH = "m16_mask_aware_mlp_7000_128_64_7_gelu_hardpair"


def masked_model_input(features: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
    validate_feature_batch(features)
    validate_feature_mask_batch(feature_mask, features=features, require_support=True)
    mf = feature_mask.to(dtype=features.dtype)
    masked = features.clone()
    for direction, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
        rr = list(rows)
        masked[:, rr, :] = features[:, rr, :] * mf[:, direction]
    return torch.cat((masked.flatten(start_dim=1), mf.flatten(start_dim=1)), dim=1)


class HardPairMLP(nn.Module):
    """M13-equivalent mask-aware MLP; forward exposes the 64-d penultimate embedding."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.dropout_probability = dropout
        self.use_feature_mask = True
        # Same layer creation order/shapes as M13 MLPClassifier.network (Linear 7000->128, 128->64, 64->7).
        self.fc1 = nn.Linear(7000, 128)
        self.fc2 = nn.Linear(128, 64)
        self.head = nn.Linear(64, CLASS_COUNT)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    @property
    def architecture(self) -> str:
        return M16_ARCH

    def forward(self, features: torch.Tensor, feature_mask: torch.Tensor | None = None, return_embedding: bool = False):
        if feature_mask is None:
            raise ValueError("feature_mask is required")
        inp = masked_model_input(features, feature_mask)
        h = self.drop1(F.gelu(self.fc1(inp)))
        emb = self.drop2(F.gelu(self.fc2(h)))
        logits = self.head(emb)
        if not bool(torch.isfinite(emb).all().item()) or not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite embedding/logits")
        if return_embedding:
            return logits, emb
        return logits


def hard_pair_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.5, pairs: Sequence[tuple[int, int]] | None = None) -> tuple[torch.Tensor, int]:
    """Mean squared hinge over present class pairs; centroids of L2-normalized embeddings, normalized."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be [N,D]")
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError("labels must be [N]")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive finite")
    if pairs is None:
        from src.torch_native.contracts import CLASS_NAMES
        pairs = tuple((CLASS_NAMES.index(a), CLASS_NAMES.index(b)) for a, b in HARD_PAIRS_DEFAULT)
    z = F.normalize(embeddings, p=2, dim=1, eps=1e-8)
    centroids: dict[int, torch.Tensor] = {}
    for c in {int(v) for v in labels.tolist()}:
        idx = labels == c
        if int(idx.sum().item()) == 0:
            continue
        centroids[c] = F.normalize(z[idx].mean(dim=0), p=2, dim=0, eps=1e-8)
    losses = []
    for a, b in pairs:
        if a in centroids and b in centroids:
            d = torch.linalg.vector_norm(centroids[a] - centroids[b])
            losses.append(torch.clamp(margin - d, min=0.0) ** 2)
    if not losses:
        return embeddings.sum() * 0.0, 0
    return torch.stack(losses).mean(), len(losses)


def class_weight_tensor(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.tensor([(labels == i).sum().item() for i in range(CLASS_COUNT)], dtype=torch.float32)
    if bool((counts == 0).any().item()):
        raise ValueError("source train is missing a class")
    return counts.sum() / (CLASS_COUNT * counts)


@dataclass
class M16Result:
    model: HardPairMLP
    normalizer: object
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None
    lam: float
    margin: float


def train_m16(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    *,
    seed: int,
    lam: float,
    margin: float = 0.5,
    max_epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    wd: float = 1e-4,
    dropout: float = 0.2,
    patience: int = 6,
    validation: dict | None = None,
) -> M16Result:
    """Source-only training; M13 recipe; diagnostic hard-pair loss tracked every batch."""
    if lam < 0 or not math.isfinite(lam):
        raise ValueError("lambda must be non-negative finite")
    norm = fit_normalizer(x, feature_mask=mask)
    x_n = apply_normalizer(x, norm, feature_mask=mask)
    val_x_n = val_mask = val_y = None
    if validation is not None:
        val_x_n = apply_normalizer(validation["x"], norm, feature_mask=validation["mask"])
        val_mask = validation["mask"]; val_y = validation["y"]
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    model = HardPairMLP(dropout=dropout)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(y))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    history = []; best_ba = None; best_epoch = 0; best_state = None; no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train(); order = torch.randperm(x_n.shape[0], generator=gen)
        ce_sum = hard_sum = total_sum = 0.0; processed = 0; active_batches = 0; pair_count_sum = 0; grad_norm_sum = 0.0; n_batches = 0
        for start in range(0, x_n.shape[0], batch_size):
            idx = order[start:start + batch_size]
            bx = x_n.index_select(0, idx); by = y.index_select(0, idx); bm = mask.index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            logits, emb = model(bx, feature_mask=bm, return_embedding=True)
            ce = criterion(logits, by)
            hard, active = hard_pair_loss(emb, by, margin=margin)
            total = ce + lam * hard
            if not (bool(torch.isfinite(ce).item()) and bool(torch.isfinite(hard).item()) and bool(torch.isfinite(total).item())):
                raise FloatingPointError("non-finite loss")
            total.backward()
            gn = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    if not bool(torch.isfinite(p.grad).all().item()):
                        raise FloatingPointError("non-finite gradient")
                    gn += float(p.grad.detach().pow(2).sum().item())
            opt.step()
            bs = by.numel(); processed += bs; n_batches += 1
            ce_sum += float(ce.detach().item()) * bs; hard_sum += float(hard.detach().item()) * bs; total_sum += float(total.detach().item()) * bs
            if active > 0:
                active_batches += 1
            pair_count_sum += active; grad_norm_sum += math.sqrt(gn)
        train_ce = ce_sum / processed; train_hard = hard_sum / processed; train_total = total_sum / processed
        val_ba = None
        if val_x_n is not None:
            model.eval()
            with torch.inference_mode():
                logits = model(val_x_n, feature_mask=val_mask)
                pred = logits.argmax(dim=1)
                m = compute_classification_metrics(val_y, pred, require_all_true_classes=True)
                val_ba = float(m.balanced_accuracy.item())
            if best_ba is None or val_ba > best_ba:
                best_ba = val_ba; best_epoch = epoch; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
        history.append({
            "epoch": epoch, "ce_loss": round(train_ce, 6), "hard_pair_loss": round(train_hard, 6), "total_loss": round(train_total, 6),
            "active_batches": active_batches, "n_batches": n_batches, "active_batch_fraction": round(active_batches / max(1, n_batches), 6),
            "mean_active_pairs": round(pair_count_sum / max(1, n_batches), 6), "mean_grad_norm": round(grad_norm_sum / max(1, n_batches), 6),
            "validation_balanced_accuracy": val_ba,
        })
        if val_x_n is not None and no_improve >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    model.eval()
    return M16Result(model=model, normalizer=norm, history=history, best_epoch=best_epoch, best_validation_balanced_accuracy=best_ba, lam=lam, margin=margin)


@torch.inference_mode()
def predict_m16(model: HardPairMLP, x: torch.Tensor, mask: torch.Tensor, normalizer) -> tuple[list[int], torch.Tensor]:
    xn = apply_normalizer(x, normalizer, feature_mask=mask)
    logits, emb = model(xn, feature_mask=mask, return_embedding=True)
    return logits.argmax(dim=1).cpu().tolist(), F.normalize(emb, p=2, dim=1, eps=1e-8).cpu()
