# -*- coding: utf-8 -*-
"""M19 research module: candidate humidity feature subsets on the M18/M13 architecture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from src.torch_native.contracts import CLASS_COUNT, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS, validate_feature_batch, validate_feature_mask_batch
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.model import MLPClassifier
from src.torch_native.normalization import apply_normalizer, fit_normalizer

FULL_FEATURES = ["h_delta", "h_air_baseline", "h_analyte", "h_pre_air", "h_post_air", "h_pre_post_diff", "h_within_analyte_std", "h_within_air_std", "h_purge_coverage", "h_analyte_coverage", "h_air_coverage", "h_overall_coverage", "h_reliability", "h_available"]
DELTA_FEATURES = ["h_delta", "h_available", "h_reliability"]
ABSOLUTE_FEATURES = ["h_air_baseline", "h_analyte", "h_pre_air", "h_post_air", "h_within_analyte_std", "h_within_air_std", "h_purge_coverage", "h_analyte_coverage", "h_air_coverage", "h_overall_coverage", "h_reliability", "h_available"]
CANDIDATE_FEATURES = {"M13": [], "M18": FULL_FEATURES, "Delta-only": DELTA_FEATURES, "Absolute-H-control": ABSOLUTE_FEATURES}


class M19MLP(nn.Module):
    def __init__(self, humidity_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.humidity_dim = humidity_dim; self.dropout_probability = dropout; self.use_feature_mask = True
        self.fc1 = nn.Linear(7000, 128); self.fc2 = nn.Linear(128, 64)
        self.drop1 = nn.Dropout(dropout); self.drop2 = nn.Dropout(dropout)
        if humidity_dim > 0:
            self.hum1 = nn.Linear(humidity_dim, 32); self.hum2 = nn.Linear(32, 16); self.hdrop = nn.Dropout(dropout)
            self.head = nn.Linear(80, CLASS_COUNT)
        else:
            self.head = nn.Linear(64, CLASS_COUNT)

    @property
    def architecture(self) -> str:
        return "m19_mask_aware_mlp_7000_128_64" + ("_humidity32_16" if self.humidity_dim > 0 else "") + "_7_gelu"

    def forward(self, features: torch.Tensor, humidity: torch.Tensor | None = None, feature_mask: torch.Tensor | None = None):
        if feature_mask is None: raise ValueError("feature_mask required")
        validate_feature_batch(features); validate_feature_mask_batch(feature_mask, features=features, require_support=True)
        mf = feature_mask.to(dtype=features.dtype); masked = features.clone()
        for d, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
            rr = list(rows); masked[:, rr, :] = features[:, rr, :] * mf[:, d]
        inp = torch.cat((masked.flatten(start_dim=1), mf.flatten(start_dim=1)), dim=1)
        h = self.drop2(F.gelu(self.fc2(self.drop1(F.gelu(self.fc1(inp))))))
        if self.humidity_dim > 0:
            if humidity is None or humidity.ndim != 2 or humidity.shape[1] != self.humidity_dim or not bool(torch.isfinite(humidity).all().item()):
                raise ValueError("humidity must be finite [N,D]")
            hu = self.hdrop(F.gelu(self.hum1(humidity))); hu = F.gelu(self.hum2(hu)); logits = self.head(torch.cat((h, hu), dim=1))
        else:
            logits = self.head(h)
        if not bool(torch.isfinite(logits).all().item()): raise FloatingPointError("non-finite logits")
        return logits


def fit_h_scaler(rows, dim):
    means, scales = [], []
    for j in range(dim):
        vals = [float(r[j]) for r in rows if r[j] is not None and __import__("math").isfinite(float(r[j]))]
        m = sum(vals) / len(vals) if vals else 0.0; s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 if vals else 0.0
        means.append(m); scales.append(s if s > 1e-8 else 1.0)
    return means, scales


def h_tensor(rows, means, scales):
    import math
    return torch.tensor([[((float(r[j]) - means[j]) / scales[j]) if r[j] is not None and math.isfinite(float(r[j])) else 0.0 for j in range(len(means))] for r in rows], dtype=torch.float32)


def class_weights(labels):
    counts = torch.tensor([(labels == i).sum().item() for i in range(CLASS_COUNT)], dtype=torch.float32)
    if bool((counts == 0).any().item()): raise ValueError("missing class")
    return counts.sum() / (CLASS_COUNT * counts)


@dataclass
class M19Result:
    model: M19MLP
    normalizer: Any
    h_means: list[float]
    h_scales: list[float]
    dim: int
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None
    candidate: str


def train_m19(x, y, mask, hrows, dim, *, candidate, seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None) -> M19Result:
    norm = fit_normalizer(x, feature_mask=mask); x_n = apply_normalizer(x, norm, feature_mask=mask)
    hm, hs = fit_h_scaler(hrows, dim) if dim > 0 else ([], []); hn = h_tensor(hrows, hm, hs) if dim > 0 else None
    vx = vm = vy = vh = None
    if validation is not None:
        vx = apply_normalizer(validation["x"], norm, feature_mask=validation["mask"]); vm = validation["mask"]; vy = validation["y"]
        if dim > 0: vh = h_tensor(validation["humidity"], hm, hs)
    torch.manual_seed(seed); gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    model = M19MLP(dim, dropout); crit = nn.CrossEntropyLoss(weight=class_weights(y)); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    history = []; best = None; best_epoch = 0; best_state = None; no_imp = 0
    for ep in range(1, max_epochs + 1):
        model.train(); order = torch.randperm(x_n.shape[0], generator=gen); ls = 0.0; n = 0
        for st in range(0, x_n.shape[0], batch_size):
            idx = order[st:st + batch_size]; bx = x_n.index_select(0, idx); by = y.index_select(0, idx); bm = mask.index_select(0, idx); bh = hn.index_select(0, idx) if hn is not None else None
            opt.zero_grad(set_to_none=True); logits = model(bx, bh, feature_mask=bm); loss = crit(logits, by)
            if not bool(torch.isfinite(loss).item()): raise FloatingPointError("non-finite loss")
            loss.backward(); opt.step(); ls += float(loss.detach().item()) * by.numel(); n += by.numel()
        vba = None
        if vx is not None:
            model.eval()
            with torch.inference_mode():
                logits = model(vx, vh, feature_mask=vm); pred = logits.argmax(dim=1); m = compute_classification_metrics(vy, pred, require_all_true_classes=True); vba = float(m.balanced_accuracy.item())
            if best is None or vba > best:
                best = vba; best_epoch = ep; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; no_imp = 0
            else: no_imp += 1
        history.append({"epoch": ep, "train_loss": round(ls / n, 6), "validation_balanced_accuracy": vba})
        if vx is not None and no_imp >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    else: best_epoch = len(history)
    model.eval()
    return M19Result(model=model, normalizer=norm, h_means=hm, h_scales=hs, dim=dim, history=history, best_epoch=best_epoch, best_validation_balanced_accuracy=best, candidate=candidate)


@torch.inference_mode()
def predict_m19(res: M19Result, x, mask, hrows) -> list[int]:
    xn = apply_normalizer(x, res.normalizer, feature_mask=mask); hn = h_tensor(hrows, res.h_means, res.h_scales) if res.dim > 0 else None
    return res.model(xn, hn, feature_mask=mask).argmax(dim=1).cpu().tolist()


def load_m13(direction, seed, m13_dir):
    ck = torch.load(m13_dir / f"checkpoints/M13_{direction}_seed{seed}.pt", map_location="cpu")
    from src.torch_native.normalization import NormalizerState
    model = MLPClassifier(dropout=0.2, use_feature_mask=True); model.load_state_dict(ck["model_state"]); model.eval(); ns = ck["normalizer_state"]
    return model, NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])


@torch.inference_mode()
def predict_m13(model, x, mask, norm):
    xn = apply_normalizer(x, norm, feature_mask=mask)
    return model(xn, feature_mask=mask).argmax(dim=1).cpu().tolist()
