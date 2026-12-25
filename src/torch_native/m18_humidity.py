# -*- coding: utf-8 -*-
"""M18 research module: optional BME688_H humidity-aware MLP with M13 fallback support."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from src.torch_native.contracts import CLASS_COUNT, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS, validate_feature_batch, validate_feature_mask_batch
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.model import MLPClassifier
from src.torch_native.normalization import apply_normalizer, fit_normalizer

HUMIDITY_FEATURES = ["h_delta", "h_air_baseline", "h_analyte", "h_pre_air", "h_post_air", "h_pre_post_diff",
                     "h_within_analyte_std", "h_within_air_std", "h_purge_coverage", "h_analyte_coverage", "h_air_coverage",
                     "h_overall_coverage", "h_reliability", "h_available"]
HUMIDITY_RELIABILITY_FALLBACK_THRESHOLD = 0.5
HUMIDITY_FEATURE_SCHEMA_VERSION = "m18_humidity_feature_schema_v2_h_available_contract"
M18_CHECKPOINT_SCHEMA = "m18_optional_humidity_checkpoint_v3_feature_schema_v2"
M18_ARCHITECTURE = "m18_mask_aware_mlp_7000_128_64_humidity32_16_7_gelu"


def validate_humidity_feature_schema(payload: Mapping[str, Any]) -> None:
    """Fail closed unless feature order and h_available semantics are versioned."""
    if payload.get("schema_version") != HUMIDITY_FEATURE_SCHEMA_VERSION:
        raise ValueError(
            "M18 humidity feature schema version mismatch: expected "
            f"{HUMIDITY_FEATURE_SCHEMA_VERSION!r}; rebuild humidity_features.csv "
            "and humidity_feature_definitions.json with the current builder."
        )
    if payload.get("features") != HUMIDITY_FEATURES:
        raise ValueError(
            "M18 humidity feature schema mismatch: feature order/names differ "
            "from the versioned 14-feature contract."
        )
    definitions = payload.get("definitions")
    if not isinstance(definitions, Mapping) or not isinstance(definitions.get("h_available"), str):
        raise ValueError("M18 humidity feature schema is missing the h_available definition.")


def validate_m18_checkpoint_metadata(checkpoint: Mapping[str, Any]) -> None:
    """Reject historical M18 weights trained before the h_available contract."""
    if checkpoint.get("schema") != M18_CHECKPOINT_SCHEMA:
        raise ValueError(
            "Incompatible M18 checkpoint schema: historical/unversioned checkpoints "
            "are not reusable after the h_available input-semantic correction; "
            "train a new checkpoint with the current humidity feature schema."
        )
    if checkpoint.get("humidity_feature_schema_version") != HUMIDITY_FEATURE_SCHEMA_VERSION:
        raise ValueError("M18 checkpoint humidity feature schema version mismatch.")
    if checkpoint.get("humidity_features") != HUMIDITY_FEATURES:
        raise ValueError("M18 checkpoint humidity feature order/names mismatch.")
    if checkpoint.get("architecture") != M18_ARCHITECTURE:
        raise ValueError("M18 checkpoint architecture mismatch.")


def humidity_values_from_row(row: Mapping[str, Any]) -> list[float | None]:
    """Parse one serialized M18 humidity row using the canonical 14-feature order.

    The CSV contract carries both the model feature (h_available) and the
    existing availability metadata flag (humidity_available). They must be
    present, binary, and agree; this rejects stale or malformed feature files
    instead of silently turning the final model feature into zero.
    """
    if "h_available" not in row:
        raise ValueError(
            "M18 humidity CSV schema mismatch: missing required 'h_available'; "
            "rebuild humidity_features.csv"
        )
    if "humidity_available" not in row:
        raise ValueError(
            "M18 humidity CSV schema mismatch: missing required 'humidity_available'"
        )

    def binary_flag(name: str) -> int:
        try:
            value = float(row.get(name))
        except (TypeError, ValueError):
            raise ValueError(f"M18 humidity CSV field '{name}' must be 0 or 1") from None
        if not math.isfinite(value) or value not in (0.0, 1.0):
            raise ValueError(f"M18 humidity CSV field '{name}' must be 0 or 1")
        return int(value)

    feature_available = binary_flag("h_available")
    metadata_available = binary_flag("humidity_available")
    if feature_available != metadata_available:
        raise ValueError(
            "M18 humidity CSV contract mismatch: 'h_available' and "
            "'humidity_available' disagree"
        )

    values: list[float | None] = []
    for feature in HUMIDITY_FEATURES:
        if feature == "h_available":
            values.append(float(feature_available))
            continue
        raw = row.get(feature)
        if raw is None or raw == "":
            values.append(None)
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            values.append(None)
            continue
        values.append(value if math.isfinite(value) else None)
    return values


class HumidityAwareMLP(nn.Module):
    """M13 MOX encoder preserved; small optional humidity branch fused before the 7-class head."""

    def __init__(self, dropout: float = 0.2, humidity_dim: int = len(HUMIDITY_FEATURES)) -> None:
        super().__init__()
        self.dropout_probability = dropout
        self.use_feature_mask = True
        self.fc1 = nn.Linear(7000, 128); self.fc2 = nn.Linear(128, 64); self.head = nn.Linear(80, CLASS_COUNT)
        self.drop1 = nn.Dropout(dropout); self.drop2 = nn.Dropout(dropout)
        self.hum1 = nn.Linear(humidity_dim, 32); self.hum2 = nn.Linear(32, 16); self.hum_drop = nn.Dropout(dropout)

    @property
    def architecture(self) -> str:
        return "m18_mask_aware_mlp_7000_128_64_humidity32_16_7_gelu"

    def forward(self, features: torch.Tensor, humidity: torch.Tensor, feature_mask: torch.Tensor | None = None, return_embedding: bool = False):
        if feature_mask is None:
            raise ValueError("feature_mask is required")
        validate_feature_batch(features)
        validate_feature_mask_batch(feature_mask, features=features, require_support=True)
        if humidity.ndim != 2 or humidity.shape[1] != len(HUMIDITY_FEATURES) or not bool(torch.isfinite(humidity).all().item()):
            raise ValueError("humidity must be finite [N,14]")
        mf = feature_mask.to(dtype=features.dtype); masked = features.clone()
        for direction, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
            rr = list(rows); masked[:, rr, :] = features[:, rr, :] * mf[:, direction]
        inp = torch.cat((masked.flatten(start_dim=1), mf.flatten(start_dim=1)), dim=1)
        h = self.drop2(F.gelu(self.fc2(self.drop1(F.gelu(self.fc1(inp))))))
        hu = self.hum_drop(F.gelu(self.hum1(humidity)))
        hu = F.gelu(self.hum2(hu))
        fused = torch.cat((h, hu), dim=1)
        logits = self.head(fused)
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite logits")
        if return_embedding:
            return logits, h, hu, fused
        return logits


def humidity_usable(available: bool, reliability: float | None, threshold: float = HUMIDITY_RELIABILITY_FALLBACK_THRESHOLD) -> bool:
    """Primary fallback trigger: use humidity branch only if available and reliable enough."""
    return bool(available and reliability is not None and reliability >= threshold)


def fit_humidity_scaler(rows: list[list[float | None]]) -> tuple[list[float], list[float]]:
    means, scales = [], []
    for j in range(len(HUMIDITY_FEATURES)):
        vals = [float(r[j]) for r in rows if r[j] is not None and math.isfinite(float(r[j]))]
        m = sum(vals) / len(vals) if vals else 0.0
        s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 if vals else 0.0
        means.append(m); scales.append(s if s > 1e-8 else 1.0)
    return means, scales


def humidity_tensor(rows: list[list[float | None]], means: list[float], scales: list[float]) -> torch.Tensor:
    out = []
    for row in rows:
        out.append([((float(row[j]) - means[j]) / scales[j]) if row[j] is not None and math.isfinite(float(row[j])) else 0.0 for j in range(len(means))])
    return torch.tensor(out, dtype=torch.float32)


def class_weight_tensor(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.tensor([(labels == i).sum().item() for i in range(CLASS_COUNT)], dtype=torch.float32)
    if bool((counts == 0).any().item()):
        raise ValueError("missing source class")
    return counts.sum() / (CLASS_COUNT * counts)


@dataclass
class M18Result:
    model: HumidityAwareMLP
    normalizer: Any
    hum_means: list[float]
    hum_scales: list[float]
    history: list[dict]
    best_epoch: int
    best_validation_balanced_accuracy: float | None


def train_m18(x, y, mask, hum_rows, *, seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None) -> M18Result:
    norm = fit_normalizer(x, feature_mask=mask); x_n = apply_normalizer(x, norm, feature_mask=mask)
    hum_means, hum_scales = fit_humidity_scaler(hum_rows); hum_n = humidity_tensor(hum_rows, hum_means, hum_scales)
    val_x_n = val_mask = val_y = val_hum_n = None
    if validation is not None:
        val_x_n = apply_normalizer(validation["x"], norm, feature_mask=validation["mask"])
        val_mask = validation["mask"]; val_y = validation["y"]; val_hum_n = humidity_tensor(validation["humidity"], hum_means, hum_scales)
    torch.manual_seed(seed); gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    model = HumidityAwareMLP(dropout=dropout)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(y))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    history = []; best_ba = None; best_epoch = 0; best_state = None; no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train(); order = torch.randperm(x_n.shape[0], generator=gen); loss_sum = 0.0; processed = 0; avail_count = 0
        for start in range(0, x_n.shape[0], batch_size):
            idx = order[start:start + batch_size]
            bx = x_n.index_select(0, idx); by = y.index_select(0, idx); bm = mask.index_select(0, idx); bh = hum_n.index_select(0, idx)
            opt.zero_grad(set_to_none=True); logits = model(bx, bh, feature_mask=bm); loss = criterion(logits, by)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            for par in model.parameters():
                if par.grad is not None and not bool(torch.isfinite(par.grad).all().item()):
                    raise FloatingPointError("non-finite gradient")
            opt.step(); bs = by.numel(); processed += bs; loss_sum += float(loss.detach().item()) * bs
            # Availability is metadata, not a standardized model-space value.
            # Count the raw h_available flag before humidity scaling; otherwise
            # an all-available source cohort centers to zero and is misreported.
            avail_count += sum(
                1
                for position in idx.tolist()
                if hum_rows[position][-1] is not None
                and math.isfinite(float(hum_rows[position][-1]))
                and float(hum_rows[position][-1]) > 0.5
            )
        train_loss = loss_sum / processed; val_ba = None; val_rec = None
        if val_x_n is not None:
            model.eval()
            with torch.inference_mode():
                logits = model(val_x_n, val_hum_n, feature_mask=val_mask); pred = logits.argmax(dim=1)
                m = compute_classification_metrics(val_y, pred, require_all_true_classes=True)
                val_ba = float(m.balanced_accuracy.item()); val_rec = [round(float(v), 6) for v in m.per_class_recall.tolist()]
            if best_ba is None or val_ba > best_ba:
                best_ba = val_ba; best_epoch = epoch; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6), "validation_balanced_accuracy": val_ba, "validation_per_class_recall": val_rec, "train_humidity_available_fraction": round(avail_count / max(1, processed), 6)})
        if val_x_n is not None and no_improve >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    model.eval()
    return M18Result(model=model, normalizer=norm, hum_means=hum_means, hum_scales=hum_scales, history=history, best_epoch=best_epoch, best_validation_balanced_accuracy=best_ba)


@torch.inference_mode()
def predict_m18(model: HumidityAwareMLP, x, mask, hum_rows, normalizer, hum_means, hum_scales) -> list[int]:
    xn = apply_normalizer(x, normalizer, feature_mask=mask); hn = humidity_tensor(hum_rows, hum_means, hum_scales)
    return model(xn, hn, feature_mask=mask).argmax(dim=1).cpu().tolist()


def load_m13_fallback(direction: str, seed: int, m13_dir: Path) -> tuple[MLPClassifier, Any]:
    ck = torch.load(m13_dir / f"checkpoints/M13_{direction}_seed{seed}.pt", map_location="cpu")
    model = MLPClassifier(dropout=0.2, use_feature_mask=True); model.load_state_dict(ck["model_state"]); model.eval()
    from src.torch_native.normalization import NormalizerState
    ns = ck["normalizer_state"]; norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])
    return model, norm


@torch.inference_mode()
def predict_m13(model: MLPClassifier, x, mask, normalizer) -> list[int]:
    xn = apply_normalizer(x, normalizer, feature_mask=mask)
    return model(xn, feature_mask=mask).argmax(dim=1).cpu().tolist()
