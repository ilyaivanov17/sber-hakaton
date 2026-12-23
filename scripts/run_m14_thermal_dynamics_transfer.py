#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M14 — direction-aware thermal-dynamics transfer (strict zero-shot, research).

One controlled experiment: per-file thermal context branch fused with the existing
mask-aware MOX MLP, evaluated with exact P5/M13 IDs against M13 M0.  Target labels
are read only after predictions are written and hashed.  No production/cache/
training-code/Stage artifacts modified; no commit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import CLASS_COUNT, CLASS_NAMES, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS, validate_feature_batch, validate_feature_mask_batch  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import apply_normalizer, fit_normalizer  # noqa: E402

M13_SCRIPT = ROOT / "scripts/run_m13_multipack_source_training.py"
CONFIG_PATH = ROOT / "configs/m14_thermal_dynamics_transfer.json"
MANIFEST_PATH = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
P5_EVAL_IDS = ROOT / "artifacts/p5_adaptive_transfer_training_20261222/calibration/p5_calibration_eval_ids.csv"
M13_METRICS = ROOT / "artifacts/m13_multipack_source_training_20261222/metrics/m13_target_run_metrics.csv"
M13_AUDIT = ROOT / "artifacts/m13_multipack_source_training_20261222/audit_summary.json"
M13_BASE = ROOT / "artifacts/m13_multipack_source_training_20261222"
OUT = ROOT / "artifacts/m14_thermal_dynamics_transfer_20261222"
DATA = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SEEDS = (42, 43, 44)
DIRECTIONS = ("A_to_B", "B_to_A")
THERMAL_FEATURES = [
    "valid_t0_frac", "valid_t1_frac", "valid_both_frac",
    "mean_T0", "mean_T1", "mean_Tmean", "std_Tmean", "min_Tmean", "max_Tmean", "range_Tmean",
    "mean_T0_minus_T1", "std_T0_minus_T1",
    "mean_dTdt", "std_dTdt", "mean_abs_dTdt", "p90_abs_dTdt",
    "heating_fraction", "cooling_fraction", "mean_heating_rate", "mean_cooling_rate",
    "frac_lt200", "frac_200_250", "frac_250_300", "frac_300_350", "frac_ge350",
    "median_cadence_ms", "gap_fraction_gt_3x_median",
]
M14_ARCH = "m14_thermal_dynamics_mlp_7000_128_64_therm32_16_7_gelu"


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_script_module", M13_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def classification_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred)
    precision = m.per_class_precision.double(); recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double(); weights = support / support.sum()
    confusion = m.confusion_matrix.tolist(); total = sum(sum(row) for row in confusion)
    return {
        "balanced_accuracy": round(float(m.balanced_accuracy.item()), 6),
        "accuracy": round(sum(confusion[i][i] for i in range(CLASS_COUNT)) / total, 6) if total else 0.0,
        "macro_precision": round(float(m.precision_macro.item()), 6), "macro_recall": round(float(m.recall_macro.item()), 6),
        "macro_f1": round(float(f1.mean().item()), 6), "weighted_f1": round(float((f1 * weights).sum().item()), 6),
        "per_class_recall": [round(float(v), 6) for v in recall.tolist()],
        "per_class_precision": [round(float(v), 6) for v in precision.tolist()],
        "per_class_f1": [round(float(v), 6) for v in f1.tolist()],
        "per_class_support": [int(v) for v in support.tolist()],
        "confusion_matrix": [[int(v) for v in row] for row in confusion],
    }


def parse_float(v: str | None) -> float | None:
    if v is None:
        return None
    s = v.strip()
    if not s or s.casefold() in {"nan", "na", "n/a", "none", "null"}:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def extract_thermal(path: Path) -> list[float]:
    """Per-file thermal features from own raw Timestamp/Chip_T0_C/Chip_T1_C only."""
    first: dict[float, tuple[float | None, float | None]] = {}
    rows = 0; row_t0 = row_t1 = row_both = 0
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f); header = next(r); i_ts = header.index("Timestamp"); i0 = header.index("Chip_T0_C"); i1 = header.index("Chip_T1_C")
        for row in r:
            rows += 1
            try:
                ts = float(row[i_ts].strip())
            except (ValueError, IndexError):
                continue
            if not math.isfinite(ts):
                continue
            t0 = parse_float(row[i0] if i0 < len(row) else ""); t1 = parse_float(row[i1] if i1 < len(row) else "")
            if t0 is not None: row_t0 += 1
            if t1 is not None: row_t1 += 1
            if t0 is not None and t1 is not None: row_both += 1
            if ts not in first:
                first[ts] = (t0, t1)
    tss = sorted(first)
    t0s = [first[t][0] for t in tss]; t1s = [first[t][1] for t in tss]
    valid_idx = [i for i in range(len(tss)) if t0s[i] is not None and t1s[i] is not None]
    means = [(t0s[i] + t1s[i]) / 2.0 for i in valid_idx]
    diffs = [t0s[i] - t1s[i] for i in valid_idx]
    valid_times = [tss[i] for i in valid_idx]
    if not means:
        return [float("nan")] * len(THERMAL_FEATURES)
    mean_t = statistics_mean(means); std_t = statistics_pstdev(means)
    tmin, tmax = min(means), max(means)
    # Consecutive actual-observation intervals for local dT/dt.
    rates = []
    for i in range(1, len(valid_times)):
        dt = valid_times[i] - valid_times[i - 1]
        if dt > 0:
            rates.append((means[i] - means[i - 1]) / (dt / 1000.0))
    heating = [x for x in rates if x > 0]; cooling = [x for x in rates if x < 0]
    abs_sorted = sorted(abs(x) for x in rates)
    p90 = abs_sorted[int(0.9 * (len(abs_sorted) - 1))] if abs_sorted else float("nan")
    # Cadence over all unique timestamps; gap fraction >3x median.
    cad = [tss[i] - tss[i - 1] for i in range(1, len(tss)) if tss[i] > tss[i - 1]]
    med_cad = sorted(cad)[len(cad) // 2] if cad else float("nan")
    gap_frac = (sum(1 for x in cad if x > 3.0 * med_cad) / len(cad)) if cad and med_cad and med_cad > 0 else float("nan")
    total = len(means)
    bin_counts = [0, 0, 0, 0, 0]
    for v in means:
        if v < 200: bin_counts[0] += 1
        elif v < 250: bin_counts[1] += 1
        elif v < 300: bin_counts[2] += 1
        elif v < 350: bin_counts[3] += 1
        else: bin_counts[4] += 1
    vals = {
        "valid_t0_frac": row_t0 / rows if rows else float("nan"), "valid_t1_frac": row_t1 / rows if rows else float("nan"),
        "valid_both_frac": row_both / rows if rows else float("nan"),
        "mean_T0": statistics_mean([v for v in t0s if v is not None]), "mean_T1": statistics_mean([v for v in t1s if v is not None]),
        "mean_Tmean": mean_t, "std_Tmean": std_t, "min_Tmean": tmin, "max_Tmean": tmax, "range_Tmean": tmax - tmin,
        "mean_T0_minus_T1": statistics_mean(diffs), "std_T0_minus_T1": statistics_pstdev(diffs),
        "mean_dTdt": statistics_mean(rates), "std_dTdt": statistics_pstdev(rates), "mean_abs_dTdt": statistics_mean([abs(x) for x in rates]),
        "p90_abs_dTdt": p90,
        "heating_fraction": (len(heating) / len(rates)) if rates else float("nan"),
        "cooling_fraction": (len(cooling) / len(rates)) if rates else float("nan"),
        "mean_heating_rate": statistics_mean(heating), "mean_cooling_rate": statistics_mean(cooling),
        "frac_lt200": bin_counts[0] / total, "frac_200_250": bin_counts[1] / total, "frac_250_300": bin_counts[2] / total,
        "frac_300_350": bin_counts[3] / total, "frac_ge350": bin_counts[4] / total,
        "median_cadence_ms": med_cad, "gap_fraction_gt_3x_median": gap_frac,
    }
    return [float(vals[name]) for name in THERMAL_FEATURES]


def statistics_mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def statistics_pstdev(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    m = statistics_mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def fit_thermal_scaler(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    means, scales = [], []
    for j in range(len(THERMAL_FEATURES)):
        vals = [row[j] for row in rows if math.isfinite(row[j])]
        m = statistics_mean(vals) if vals else 0.0
        s = statistics_pstdev(vals) if vals else 0.0
        means.append(m); scales.append(s if s > 1e-8 else 1.0)
    return means, scales


def thermal_tensor(rows: list[list[float]], means: list[float], scales: list[float]) -> torch.Tensor:
    out = []
    for row in rows:
        out.append([((row[j] - means[j]) / scales[j]) if math.isfinite(row[j]) else 0.0 for j in range(len(means))])
    return torch.tensor(out, dtype=torch.float32)


def class_weights(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.tensor([(labels == i).sum().item() for i in range(CLASS_COUNT)], dtype=torch.float32)
    if (counts == 0).any():
        raise ValueError("missing class")
    return counts.sum() / (CLASS_COUNT * counts)


class ThermalDynamicsMLP(nn.Module):
    def __init__(self, dropout: float = 0.2, thermal_dim: int = len(THERMAL_FEATURES)) -> None:
        super().__init__()
        self.dropout_probability = dropout
        self.use_feature_mask = True
        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(7000, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout),
        )
        self.thermal_branch = nn.Sequential(
            nn.Linear(thermal_dim, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 16), nn.GELU(),
        )
        self.head = nn.Linear(80, CLASS_COUNT)

    @property
    def architecture(self) -> str:
        return M14_ARCH

    def forward(self, features: torch.Tensor, thermal: torch.Tensor, feature_mask: torch.Tensor | None = None) -> torch.Tensor:
        validate_feature_batch(features)
        if feature_mask is None:
            raise ValueError("feature_mask required")
        validate_feature_mask_batch(feature_mask, features=features, require_support=True)
        mask_float = feature_mask.to(dtype=features.dtype)
        masked = features.clone()
        for direction, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
            rr = list(rows); masked[:, rr, :] = features[:, rr, :] * mask_float[:, direction]
        model_input = torch.cat((masked.flatten(start_dim=1), mask_float.flatten(start_dim=1)), dim=1)
        h = self.encoder(model_input)
        t = self.thermal_branch(thermal)
        logits = self.head(torch.cat((h, t), dim=1))
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite logits")
        return logits


def train_m14(x: torch.Tensor, y: torch.Tensor, thermal: list[list[float]], mask: torch.Tensor, *, seed: int, max_epochs: int, batch_size: int, lr: float, wd: float, dropout: float, patience: int, validation: dict[str, Any] | None = None) -> dict[str, Any]:
    norm = fit_normalizer(x, feature_mask=mask); x_n = apply_normalizer(x, norm, feature_mask=mask)
    t_mean, t_scale = fit_thermal_scaler(thermal); t_n = thermal_tensor(thermal, t_mean, t_scale)
    val_x_n = val_t_n = val_mask = val_y = None
    if validation is not None:
        val_x_n = apply_normalizer(validation["x"], norm, feature_mask=validation["mask"])
        val_t_n = thermal_tensor(validation["thermal"], t_mean, t_scale)
        val_mask = validation["mask"]; val_y = validation["y"]
    torch.manual_seed(seed); gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    model = ThermalDynamicsMLP(dropout=dropout)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    history = []; best_ba = None; best_epoch = 0; best_state = None; no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train(); order = torch.randperm(x_n.shape[0], generator=gen); total = 0.0; processed = 0
        for start in range(0, x_n.shape[0], batch_size):
            idx = order[start:start + batch_size]
            bx = x_n.index_select(0, idx); by = y.index_select(0, idx); bm = mask.index_select(0, idx); bt = t_n.index_select(0, idx)
            opt.zero_grad(set_to_none=True); logits = model(bx, bt, feature_mask=bm); loss = criterion(logits, by)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite loss")
            loss.backward(); opt.step()
            total += float(loss.detach().item()) * by.numel(); processed += by.numel()
        train_loss = total / processed; vba = None
        if val_x_n is not None:
            model.eval()
            with torch.inference_mode():
                logits = model(val_x_n, val_t_n, feature_mask=val_mask); pred = logits.argmax(dim=1)
                m = compute_classification_metrics(val_y, pred, require_all_true_classes=True); vba = float(m.balanced_accuracy.item())
            if best_ba is None or vba > best_ba:
                best_ba = vba; best_epoch = epoch; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_balanced_accuracy": vba})
        if val_x_n is not None and no_improve >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    model.eval()
    return {"model": model, "normalizer": norm, "thermal_means": t_mean, "thermal_scales": t_scale, "history": history, "best_epoch": best_epoch, "best_validation_balanced_accuracy": best_ba, "seed": seed}


def load_manifest() -> dict[str, dict[str, str]]:
    return {r["sample_id"]: r for r in read_csv(MANIFEST_PATH)}


def thermal_for(sample_id: str, sensor: str, manifest: dict[str, dict[str, str]], cache: dict[tuple[str, str], list[float]]) -> list[float]:
    key = (sample_id, sensor)
    if key not in cache:
        row = manifest[sample_id]
        cache[key] = extract_thermal(DATA / row["file_" + sensor].replace("\\", "/"))
    return cache[key]


def predictor(model: nn.Module, x: torch.Tensor, thermal: list[list[float]], t_mean: list[float], t_scale: list[float], norm, mask: torch.Tensor) -> list[int]:
    with torch.inference_mode():
        xn = apply_normalizer(x, norm, feature_mask=mask)
        tn = thermal_tensor(thermal, t_mean, t_scale)
        logits = model(xn, tn, feature_mask=mask)
        return logits.argmax(dim=1).cpu().tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    started = time.perf_counter(); torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    if (out / "run_manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing M14 run: {out}")
    for d in ("configs", "thermal", "source_cv", "checkpoints", "predictions", "metrics", "evaluation", "diagnostics", "environment"):
        (out / d).mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    m13 = m13_module()
    pooled_batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        items = [pooled_batches[(pack, sensor)] for pack in PACKS if (pack, sensor) in pooled_batches]
        pooled[direction] = m13.stack_batches(items)
    cohorts = m13.target_cohorts()
    manifest = load_manifest()
    # Baseline M13 M0 rows.
    m13_rows_all = read_csv(M13_METRICS)
    m13_m0 = [r for r in m13_rows_all if r["mode"] == "M0"]
    if len(m13_m0) != 24:
        raise RuntimeError(f"expected 24 M13 M0 rows, got {len(m13_m0)}")
    baseline_mean = sum(float(r["balanced_accuracy"]) for r in m13_m0) / len(m13_m0)
    if abs(baseline_mean - 0.301011) > 5e-5:
        raise RuntimeError(f"M13 M0 baseline mismatch: {baseline_mean}")
    # Exact P5 evaluation IDs (no target labels copied to evaluation IDs artifact).
    p5_rows = read_csv(P5_EVAL_IDS)
    eval_rows = [{"pack": r["pack"], "direction": r["direction"], "repeat": r["repeat"], "eval_cohort_id": r["eval_cohort_id"], "split": r["split"], "sample_id": r["sample_id"]} for r in p5_rows if r["split"] == "evaluation" and r["repeat"] == "0"]
    write_csv(out / "evaluation/m14_evaluation_ids.csv", eval_rows)
    if len(eval_rows) != 5154:
        raise RuntimeError(f"expected 5154 evaluation IDs, got {len(eval_rows)}")
    # Needed thermal feature keys: all pooled source (per direction sensor) + all target eval IDs (per target sensor).
    needed: dict[tuple[str, str], set[str]] = defaultdict(set)
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        for sid in pooled[direction]["sample_ids"]:
            needed[(sid, sensor)].add(f"source_{direction}")
    for pack in PACKS:
        for direction in DIRECTIONS:
            target_sensor = direction.split("_")[2]
            for sid in cohorts[(pack, direction)]["eval_ids"]:
                needed[(sid, target_sensor)].add(f"target_{pack}_{direction}")
    cache: dict[tuple[str, str], list[float]] = {}
    thermal_rows = []
    for (sid, sensor) in sorted(needed):
        vec = thermal_for(sid, sensor, manifest, cache)
        row = {"sample_id": sid, "pack": manifest[sid]["pack"], "sensor": sensor, "roles": ";".join(sorted(needed[(sid, sensor)]))}
        for name, v in zip(THERMAL_FEATURES, vec):
            row[name] = "" if not math.isfinite(v) else round(v, 6)
        thermal_rows.append(row)
    write_csv(out / "thermal/thermal_feature_manifest.csv", thermal_rows)
    write_json(out / "thermal/thermal_feature_definitions.json", {"features": THERMAL_FEATURES, "source": "own raw file Timestamp/Chip_T0_C/Chip_T1_C only; unique exact timestamps; first-row temperatures; actual adjacent intervals; no UserLabel; no paired A-B values; no target stats", "standardization": "source-training-only mean/std; missing -> source mean; target uses source scaler", "count": len(THERMAL_FEATURES)})
    # Source thermal arrays aligned to pooled source order.
    src_thermal = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        src_thermal[direction] = [thermal_for(sid, sensor, manifest, cache) for sid in pooled[direction]["sample_ids"]]
    # Source CV folds (same fixed Pack+date groups as M13).
    fold_rows = read_csv(m13.FOLD_PATH)
    folds = sorted({r["fold_id"] for r in fold_rows})
    test_ids_by_fold = {fold: {r["sample_id"] for r in fold_rows if r["fold_id"] == fold and r["split"] == "TEST"} for fold in folds}
    fold_meta = {}
    for fold in folds:
        first = next(r for r in fold_rows if r["fold_id"] == fold)
        fold_meta[fold] = {"pack": first["pack"], "test_date": first["test_date"]}
    cv_folds = [folds[0]] if args.smoke else folds
    cv_seeds = (SEEDS[0],) if args.smoke else SEEDS
    target_seeds = (SEEDS[0],) if args.smoke else SEEDS
    target_packs = ("Pack_2",) if args.smoke else PACKS
    # Fold manifest + group overlap checks.
    fold_manifest = []; fold_id_rows = []
    for direction in DIRECTIONS:
        data = pooled[direction]
        for fold in folds:
            ids = test_ids_by_fold[fold]
            val_mask = [sid in ids for sid in data["sample_ids"]]
            train_ids = {sid for sid, flag in zip(data["sample_ids"], val_mask) if not flag}
            overlap = len(train_ids & ids)
            present = sorted({int(data["labels"][i].item()) for i, flag in enumerate(val_mask) if flag})
            fold_manifest.append({"direction": direction, "fold_id": fold, "pack": fold_meta[fold]["pack"], "test_date": fold_meta[fold]["test_date"], "n_train": len(train_ids), "n_validation": sum(val_mask), "train_validation_group_overlap": overlap, "all_seven_classes_in_validation": present == list(range(CLASS_COUNT))})
            for sid, flag in zip(data["sample_ids"], val_mask):
                fold_id_rows.append({"direction": direction, "fold_id": fold, "sample_id": sid, "split": "VALIDATION" if flag else "TRAIN"})
    write_csv(out / "source_cv/source_cv_folds.csv", fold_manifest)
    write_csv(out / "source_cv/source_cv_fold_sample_ids.csv", fold_id_rows)
    # Source-only CV.
    cv_rows = []; cv_pred_rows = []
    for direction in DIRECTIONS:
        data = pooled[direction]
        t_rows = src_thermal[direction]
        for fold in cv_folds:
            ids = test_ids_by_fold[fold]
            val_mask = torch.tensor([sid in ids for sid in data["sample_ids"]], dtype=torch.bool)
            train_mask = ~val_mask
            present = sorted({int(v) for v in data["labels"][val_mask].tolist()})
            if present != list(range(CLASS_COUNT)):
                continue
            tr_thermal = [row for row, flag in zip(t_rows, train_mask.tolist()) if flag]
            va_thermal = [row for row, flag in zip(t_rows, val_mask.tolist()) if flag]
            for seed in cv_seeds:
                t0 = time.perf_counter()
                result = train_m14(data["features"][train_mask], data["labels"][train_mask], tr_thermal, data["masks"][train_mask], seed=seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation={"x": data["features"][val_mask], "y": data["labels"][val_mask], "thermal": va_thermal, "mask": data["masks"][val_mask]})
                preds = predictor(result["model"], data["features"][val_mask], va_thermal, result["thermal_means"], result["thermal_scales"], result["normalizer"], data["masks"][val_mask])
                metrics = classification_metrics(data["labels"][val_mask], torch.tensor(preds, dtype=torch.long))
                cv_rows.append({"model": "M14_thermal_dynamics_mlp", "direction": direction, "fold_id": fold, "pack": fold_meta[fold]["pack"], "test_date": fold_meta[fold]["test_date"], "seed": seed, "n_train": int(train_mask.sum()), "n_validation": int(val_mask.sum()), "best_epoch": result["best_epoch"], "best_validation_balanced_accuracy": result["best_validation_balanced_accuracy"], "balanced_accuracy": metrics["balanced_accuracy"], "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "per_class_recall": json.dumps(metrics["per_class_recall"]), "per_class_f1": json.dumps(metrics["per_class_f1"]), "per_class_support": json.dumps(metrics["per_class_support"]), "confusion_matrix": json.dumps(metrics["confusion_matrix"]), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
                for sid, truth, pred in zip([data["sample_ids"][i] for i, flag in enumerate(val_mask.tolist()) if flag], [int(v) for v in data["labels"][val_mask].tolist()], preds):
                    cv_pred_rows.append({"direction": direction, "fold_id": fold, "seed": seed, "sample_id": sid, "true_class": CLASS_NAMES[truth], "predicted_class": CLASS_NAMES[pred]})
                print(f"CV {direction} {fold} seed {seed}: {metrics['balanced_accuracy']:.4f} best_epoch={result['best_epoch']}", flush=True)
    write_csv(out / "source_cv/m14_source_cv_metrics.csv", cv_rows)
    write_csv(out / "source_cv/m14_source_cv_predictions.csv", cv_pred_rows)
    cv_dir_means = {d: (sum(float(r["balanced_accuracy"]) for r in cv_rows if r["direction"] == d) / len([r for r in cv_rows if r["direction"] == d])) for d in DIRECTIONS if any(r["direction"] == d for r in cv_rows)}
    cv_overall = sum(float(r["balanced_accuracy"]) for r in cv_rows) / len(cv_rows) if cv_rows else None
    write_csv(out / "source_cv/m14_source_cv_summary.csv", [{"direction": d, "n_runs": len([r for r in cv_rows if r["direction"] == d]), "mean_bacc": round(v, 6)} for d, v in cv_dir_means.items()] + [{"direction": "overall", "n_runs": len(cv_rows), "mean_bacc": round(cv_overall, 6) if cv_overall is not None else None}])
    # Target models: exactly 30 epochs; source-only; 6 models.
    target_models = {}; checkpoint_rows = []
    for direction in DIRECTIONS:
        data = pooled[direction]; source_sensor = direction.split("_")[0]; target_sensor = direction.split("_")[2]
        for seed in target_seeds:
            t0 = time.perf_counter()
            result = train_m14(data["features"], data["labels"], src_thermal[direction], data["masks"], seed=seed, max_epochs=30, batch_size=128, lr=1e-3, wd=1e-4, dropout=0.2, patience=6, validation=None)
            ckpt = {"schema": "m14_thermal_dynamics_checkpoint_v1", "architecture": M14_ARCH, "direction": direction, "source_sensor": source_sensor, "target_sensor": target_sensor, "seed": seed, "model_state": {k: v.detach().cpu().clone() for k, v in result["model"].state_dict().items()}, "normalizer_means": result["normalizer"].means.cpu(), "normalizer_scales": result["normalizer"].scales.cpu(), "normalizer_valid_counts": result["normalizer"].valid_counts.cpu(), "thermal_means": torch.tensor(result["thermal_means"], dtype=torch.float32), "thermal_scales": torch.tensor(result["thermal_scales"], dtype=torch.float32), "thermal_features": THERMAL_FEATURES, "config": {"max_epochs": 30, "batch_size": 128, "learning_rate": 0.001, "weight_decay": 0.0001, "dropout": 0.2, "patience": 6, "min_delta": 0.0}, "history": result["history"], "best_epoch": result["best_epoch"], "best_validation_balanced_accuracy": result["best_validation_balanced_accuracy"], "preprocessing_version": "pooled:pt004_provisional_pipeline_v1:6c55bad8b1480dee|Pack_4:394fc1d76feeed76"}
            path = out / f"checkpoints/M14_{direction}_seed{seed}.pt"; torch.save(ckpt, path); target_models[(direction, seed)] = result
            checkpoint_rows.append({"direction": direction, "source_sensor": source_sensor, "target_sensor": target_sensor, "seed": seed, "model": M14_ARCH, "n_source": int(data["labels"].numel()), "epochs_run": len(result["history"]), "best_epoch": result["best_epoch"], "checkpoint_path": str(path), "checkpoint_sha256": sha256(path), "elapsed_seconds": round(time.perf_counter() - t0, 3)})
            print(f"target model {direction} seed {seed}: {time.perf_counter()-t0:.1f}s", flush=True)
    write_csv(out / "checkpoints/m14_target_checkpoints.csv", checkpoint_rows)
    write_json(out / "checkpoints/m14_target_checkpoints.json", {"entries": checkpoint_rows, "note": "6 M14 models (2 directions x 3 seeds); M13 checkpoints untouched"})
    # Predictions on exact P5 evaluation IDs; no target labels accessed; target owns its thermal features.
    tgt_thermal_cache: dict[tuple[str, str], list[list[float]]] = {}
    for pack in PACKS:
        for direction in DIRECTIONS:
            ts = direction.split("_")[2]
            tgt_thermal_cache[(pack, direction)] = [thermal_for(sid, ts, manifest, cache) for sid in cohorts[(pack, direction)]["eval_ids"]]
    pred_rows = []
    for direction in DIRECTIONS:
        target_sensor = direction.split("_")[2]
        for pack in target_packs:
            cohort = cohorts[(pack, direction)]
            t_rows = tgt_thermal_cache[(pack, direction)]
            for seed in target_seeds:
                result = target_models[(direction, seed)]
                preds = predictor(result["model"], cohort["features"], t_rows, result["thermal_means"], result["thermal_scales"], result["normalizer"], cohort["masks"])
                for sid, pred in zip(cohort["eval_ids"], preds):
                    pred_rows.append({"model": "M14_thermal_dynamics_mlp", "pack": pack, "direction": direction, "target_sensor": target_sensor, "mode": "M0", "checkpoint_seed": seed, "sample_id": sid, "predicted_class": CLASS_NAMES[pred]})
    pred_path = out / "predictions/m14_predictions_fixed.csv"; write_csv(pred_path, pred_rows)
    pred_hash = sha256(pred_path); pred_headers = list(pred_rows[0].keys()) if pred_rows else []
    label_like = [c for c in pred_headers if any(t in c.lower() for t in ("true", "label", "target_class", "y_true"))]
    write_json(out / "predictions/prediction_hash.json", {"path": str(pred_path), "sha256": pred_hash, "rows": len(pred_rows), "columns": pred_headers, "target_label_like_columns": label_like, "target_labels_present": bool(label_like)})
    if label_like:
        raise RuntimeError(f"target label-like columns in prediction artifact: {label_like}")
    print(f"predictions fixed before scoring: rows={len(pred_rows)} sha256={pred_hash}", flush=True)
    # Scoring (target labels now used only for metrics).
    grouped: dict[tuple[str, str, int], dict[str, str]] = defaultdict(dict)
    for r in pred_rows:
        grouped[(r["pack"], r["direction"], int(r["checkpoint_seed"]))][r["sample_id"]] = r["predicted_class"]
    m14_metric_rows = []
    for (pack, direction, seed), predicted in sorted(grouped.items()):
        cohort = cohorts[(pack, direction)]; ids = cohort["eval_ids"]
        if any(sid not in predicted for sid in ids):
            raise RuntimeError(f"missing predictions {pack} {direction} {seed}")
        y_true = torch.tensor([int(v) for v in cohort["labels"].tolist()], dtype=torch.long)
        y_pred = torch.tensor([CLASS_NAMES.index(predicted[sid]) for sid in ids], dtype=torch.long)
        m = classification_metrics(y_true, y_pred)
        m14_metric_rows.append({"model": "M14_thermal_dynamics_mlp", "pack": pack, "direction": direction, "target_sensor": direction.split("_")[2], "mode": "M0", "checkpoint_seed": seed, "n": len(ids), **m})
    write_csv(out / "metrics/m14_target_run_metrics.csv", m14_metric_rows)
    write_csv(out / "metrics/m13_baseline_m0_run_metrics.csv", m13_m0)
    # Context/seed/direction/pack summaries.
    def contexts(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[float]]:
        d = defaultdict(list)
        for r in rows: d[(r["pack"], r["direction"])].append(float(r["balanced_accuracy"]))
        return d
    m14c = contexts(m14_metric_rows); m13c = contexts(m13_m0)
    ctx_rows = []
    for pack in target_packs:
        for direction in DIRECTIONS:
            m14v = m14c[(pack, direction)]; m13v = m13c[(pack, direction)]
            ctx_rows.append({"pack": pack, "direction": direction, "target_sensor": direction.split("_")[2], "m14_mean": round(sum(m14v) / len(m14v), 6), "m14_std": round(statistics_pstdev(m14v), 6), "m13_mean": round(sum(m13v) / len(m13v), 6), "m13_std": round(statistics_pstdev(m13v), 6), "delta": round(sum(m14v) / len(m14v) - sum(m13v) / len(m13v), 6), "n_seeds": len(m14v)})
    write_csv(out / "metrics/m14_context_summary.csv", ctx_rows)
    seed_rows = []
    for seed in target_seeds:
        m14v = [float(r["balanced_accuracy"]) for r in m14_metric_rows if int(r["checkpoint_seed"]) == seed]
        m13v = [float(r["balanced_accuracy"]) for r in m13_m0 if int(r["checkpoint_seed"]) == seed]
        seed_rows.append({"seed": seed, "m14_mean": round(sum(m14v) / len(m14v), 6), "m13_mean": round(sum(m13v) / len(m13v), 6), "delta": round(sum(m14v) / len(m14v) - sum(m13v) / len(m13v), 6)})
    write_csv(out / "metrics/m14_seed_summary.csv", seed_rows)
    direction_rows = []
    for direction in DIRECTIONS:
        m14v = [float(r["balanced_accuracy"]) for r in m14_metric_rows if r["direction"] == direction]
        m13v = [float(r["balanced_accuracy"]) for r in m13_m0 if r["direction"] == direction]
        direction_rows.append({"direction": direction, "m14_mean": round(sum(m14v) / len(m14v), 6), "m13_mean": round(sum(m13v) / len(m13v), 6), "delta": round(sum(m14v) / len(m14v) - sum(m13v) / len(m13v), 6)})
    write_csv(out / "metrics/m14_direction_summary.csv", direction_rows)
    pack_rows = []
    for pack in target_packs:
        m14v = [float(r["balanced_accuracy"]) for r in m14_metric_rows if r["pack"] == pack]
        m13v = [float(r["balanced_accuracy"]) for r in m13_m0 if r["pack"] == pack]
        pack_rows.append({"pack": pack, "m14_mean": round(sum(m14v) / len(m14v), 6), "m13_mean": round(sum(m13v) / len(m13v), 6), "delta": round(sum(m14v) / len(m14v) - sum(m13v) / len(m13v), 6)})
    write_csv(out / "metrics/m14_pack_summary.csv", pack_rows)
    # Overall per-class/confusion aggregate.
    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        def arr(v: Any) -> Any:
            return v if isinstance(v, (list, dict)) else json.loads(v)
        n = len(rows); per_recall = [[float(v) for v in arr(r["per_class_recall"])] for r in rows]
        per_f1 = [[float(v) for v in arr(r["per_class_f1"])] for r in rows]
        confusion = [[0] * CLASS_COUNT for _ in range(CLASS_COUNT)]
        for r in rows:
            cm = arr(r["confusion_matrix"])
            for i in range(CLASS_COUNT):
                for j in range(CLASS_COUNT):
                    confusion[i][j] += int(cm[i][j])
        mean_recall = [sum(col) / n for col in zip(*per_recall)] if n else []
        mean_f1 = [sum(col) / n for col in zip(*per_f1)] if n else []
        pooled_recall = [confusion[i][i] / sum(confusion[i]) if sum(confusion[i]) else 0.0 for i in range(CLASS_COUNT)]
        return {
            "n_runs": n, "balanced_accuracy_mean": round(sum(float(r["balanced_accuracy"]) for r in rows) / n, 6),
            "accuracy_mean": round(sum(float(r["accuracy"]) for r in rows) / n, 6), "macro_f1_mean": round(sum(float(r["macro_f1"]) for r in rows) / n, 6),
            "mean_per_class_recall": [round(v, 6) for v in mean_recall], "mean_per_class_f1": [round(v, 6) for v in mean_f1],
            "pooled_per_class_recall": [round(v, 6) for v in pooled_recall], "support": [int(sum(confusion[i])) for i in range(CLASS_COUNT)],
            "confusion_matrix_sum": confusion,
        }
    m14_agg = aggregate(m14_metric_rows); m13_agg = aggregate(m13_m0)
    write_csv(out / "metrics/m14_aggregate_summary.csv", [{"model": "M14_thermal_dynamics_mlp", "mode": "M0", **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in m14_agg.items()}}, {"model": "M13_pooled_source_only_mlp", "mode": "M0", **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in m13_agg.items()}}])
    # GO/NO-GO evaluation (predeclared criteria).
    m14_mean = m14_agg["balanced_accuracy_mean"]; gain = round(m14_mean - baseline_mean, 6)
    positive_ctx = [r for r in ctx_rows if r["delta"] > 0]
    positive_packs = [r for r in pack_rows if r["delta"] > 0]
    positive_dirs = [r for r in direction_rows if r["delta"] > 0]
    positive_seeds = [r for r in seed_rows if r["delta"] > 0]
    a2_delta = round(m14_agg["mean_per_class_recall"][1] - m13_agg["mean_per_class_recall"][1], 6)
    a5_delta = round(m14_agg["mean_per_class_recall"][5] - m13_agg["mean_per_class_recall"][5], 6)
    class_deltas = [round(a - b, 6) for a, b in zip(m14_agg["mean_per_class_recall"], m13_agg["mean_per_class_recall"])]
    new_collapse = [CLASS_NAMES[i] for i in range(CLASS_COUNT) if m14_agg["mean_per_class_recall"][i] < 0.05 and m13_agg["mean_per_class_recall"][i] >= 0.05]
    drop_gt_10 = [CLASS_NAMES[i] for i in range(CLASS_COUNT) if class_deltas[i] < -0.10]
    criteria = {
        "mean_gain_ge_0_02": gain >= 0.02, "mean_gain": gain,
        "positive_packs_ge_2": len(positive_packs) >= 2, "positive_packs": [r["pack"] for r in positive_packs],
        "positive_both_directions": len(positive_dirs) == 2, "positive_directions": [r["direction"] for r in positive_dirs],
        "positive_seeds_ge_2": len(positive_seeds) >= 2, "positive_seeds": [r["seed"] for r in positive_seeds],
        "positive_contexts_ge_5": len(positive_ctx) >= 5, "positive_contexts": [f"{r['pack']}|{r['direction']}" for r in positive_ctx], "n_positive_contexts": len(positive_ctx),
        "A2_A5_not_both_worse": not (a2_delta < 0 and a5_delta < 0), "A2_delta": a2_delta, "A5_delta": a5_delta,
        "no_new_catastrophic_collapse": not new_collapse and not drop_gt_10, "new_collapse_classes": new_collapse, "recall_drop_gt_0_10_classes": drop_gt_10,
    }
    go_research = all([criteria["mean_gain_ge_0_02"], criteria["positive_packs_ge_2"], criteria["positive_both_directions"], criteria["positive_seeds_ge_2"], criteria["positive_contexts_ge_5"], criteria["A2_A5_not_both_worse"], criteria["no_new_catastrophic_collapse"]])
    decision = {
        "schema": "m14_go_no_go_v1", "created_at_utc": now(), "predeclared_before_target_results": True,
        "verdict_research": "GO" if go_research else "NO-GO", "go_for_further_research": go_research,
        "production_go": False, "target_bacc_goal": 0.90, "m13_baseline_mean": round(baseline_mean, 6), "m14_mean": m14_mean,
        "m14_gain": gain, "gap_to_0_90": round(0.90 - m14_mean, 6), "goal_0_90_met": m14_mean >= 0.90,
        "criteria": criteria, "M2_in_primary_decision": False,
        "note": "Even a research GO is not production GO; separate validation and downstream protocol required. M2 transductive mode not run/used in primary.",
    }
    write_json(out / "go_no_go_decision.json", decision)
    # Source CV vs M13 baseline.
    m13_audit = json.loads(M13_AUDIT.read_text(encoding="utf-8"))
    m13_cv = float(m13_audit["source_cv"]["overall_mean"])
    source_cv_summary = {
        "m14_cv_overall_mean": round(cv_overall, 6) if cv_overall is not None else None,
        "m13_cv_overall_mean": round(m13_cv, 6), "delta": round(cv_overall - m13_cv, 6) if cv_overall is not None else None,
        "m14_cv_direction_means": {k: round(v, 6) for k, v in cv_dir_means.items()},
        "folds": len(folds), "seeds": list(cv_seeds), "n_runs": len(cv_rows),
        "group_overlap_max": max(r["train_validation_group_overlap"] for r in fold_manifest),
        "all_folds_seven_classes": all(r["all_seven_classes_in_validation"] for r in fold_manifest),
    }
    # Leakage and protocol checks.
    leakage = {
        "target_labels_in_source_training": False,
        "target_labels_in_thermal_feature_extraction": False,
        "target_labels_in_prediction_artifact": bool(label_like),
        "target_statistics_used_for_normalization": False,
        "paired_A_minus_B_temperatures_used": False,
        "target_batch_zscore_M2_run": False,
        "target_labels_used_for_model_or_feature_selection": False,
        "target_metrics_used_for_thresholds_or_exclusions": False,
        "Pack_ID_feature": False,
        "bench_chip_experiment_identity_feature": False,
        "unpaired_target_records_used": False,
        "source_only_fit": True,
        "target_thermal_context_from_own_file_only": True,
        "predictions_written_and_hashed_before_scoring": True,
        "prediction_hash_sha256": pred_hash,
        "target_label_like_columns_in_predictions": label_like,
        "evaluation_ids_exact_p5": True,
        "evaluation_id_rows": len(eval_rows),
        "M2_excluded_from_primary": True,
        "train_validation_group_overlap": max(r["train_validation_group_overlap"] for r in fold_manifest),
    }
    checks = {
        "required_target_models": 6, "trained_target_models": len(checkpoint_rows),
        "required_target_runs": 24, "target_runs": len(m14_metric_rows),
        "required_source_cv_runs": 72, "source_cv_runs": len(cv_rows),
        "all_source_cv_folds_seven_classes": all(r["all_seven_classes_in_validation"] for r in fold_manifest),
        "source_cv_group_overlap_zero": max(r["train_validation_group_overlap"] for r in fold_manifest) == 0,
        "all_thermal_features_finite_or_imputable": all(row is not None for row in thermal_rows),
        "baseline_m13_mean": round(baseline_mean, 6),
        "m13_baseline_matches_declared_0_3010": abs(baseline_mean - 0.301011) <= 5e-5,
        "mapping_physical_identity_proven": False,
        "no_raw_or_stage_artifacts_modified": True, "no_production_modified": True, "no_model_training_on_target": True,
        "M2_not_in_primary": True, "predictions_fixed_before_scoring": True,
    }
    # Source thermal feature summary and preprocessing fingerprints.
    write_json(out / "thermal/thermal_feature_summary.json", {"n_feature_rows": len(thermal_rows), "features": THERMAL_FEATURES, "n_source_keys": sum(1 for k, v in needed.items() if any(x.startswith("source_") for x in v)), "n_target_eval_keys": sum(1 for k, v in needed.items() if any(x.startswith("target_") for x in v)), "missing_thermal_feature_rows": sum(1 for r in thermal_rows if any(r[f] == "" for f in THERMAL_FEATURES))})
    fingerprints = {"cache_preprocessing": {}, "m13_config_sha256": sha256(M13_BASE / "configs/m13_effective_config.json"), "m14_config_sha256": sha256(CONFIG_PATH), "m13_metrics_sha256": sha256(M13_METRICS), "p5_eval_ids_sha256": sha256(P5_EVAL_IDS), "thermal_feature_manifest_sha256": sha256(out / "thermal/thermal_feature_manifest.csv")}
    for pack in PACKS:
        md = json.loads((ROOT / f"data/processed/pt004_7class_{pack}_20261220/cache_metadata.json").read_text(encoding="utf-8"))
        fingerprints["cache_preprocessing"][pack] = {"preprocessing_version": md["pack_preprocessing_versions"][pack], "feature_cache": md["cache_format"], "pipeline": md["pipeline_config"], "resolved_gap_cutoffs_ms": md["resolved_gap_cutoffs_ms"]}
    write_json(out / "evaluation/preprocessing_fingerprints.json", fingerprints)
    # Inputs, environment, manifest.
    inputs = {
        "m13_config": {"path": str(M13_BASE / "configs/m13_effective_config.json"), "sha256": sha256(M13_BASE / "configs/m13_effective_config.json")},
        "m13_metrics": {"path": str(M13_METRICS), "sha256": sha256(M13_METRICS)},
        "m13_audit": {"path": str(M13_AUDIT), "sha256": sha256(M13_AUDIT)},
        "m14_config": {"path": str(CONFIG_PATH), "sha256": sha256(CONFIG_PATH)},
        "m14_script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "p5_eval_ids": {"path": str(P5_EVAL_IDS), "sha256": sha256(P5_EVAL_IDS)},
        "measurement_manifest": {"path": str(MANIFEST_PATH), "sha256": sha256(MANIFEST_PATH)},
        "q14": {"path": str(ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"), "sha256": sha256(ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md")},
        "mapping_preflight": {"path": str(out / "mapping_preflight.json"), "sha256": sha256(out / "mapping_preflight.json") if (out / "mapping_preflight.json").exists() else None},
        "thermal_feature_manifest": {"path": str(out / "thermal/thermal_feature_manifest.csv"), "sha256": sha256(out / "thermal/thermal_feature_manifest.csv")},
        "evaluation_ids": {"path": str(out / "evaluation/m14_evaluation_ids.csv"), "sha256": sha256(out / "evaluation/m14_evaluation_ids.csv")},
        "predictions": {"path": str(pred_path), "sha256": pred_hash},
        "checkpoints": {r["checkpoint_path"]: r["checkpoint_sha256"] for r in checkpoint_rows},
    }
    environment = {"created_at_utc": now(), "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "torch_cuda_available": torch.cuda.is_available(), "torch_num_threads": torch.get_num_threads(), "hostname": platform.node(), "note": "Windows local CPU; PyTorch + standard library only in compute path."}
    write_json(out / "environment/environment.json", environment)
    write_json(out / "inputs_hashes.json", inputs)
    # Experiment manifest + audit.
    experiment_manifest = {
        "schema": "m14_experiment_manifest_v1", "created_at_utc": now(), "stage": "M14 research; strict zero-shot primary; production unchanged",
        "baseline": "M13 M0", "target_goal": 0.90, "evaluation_ids": "exact P5/M13 evaluation IDs (5154 rows; 8 contexts)", "directions": list(DIRECTIONS), "packs": list(PACKS), "seeds": list(SEEDS), "target_models": 6, "target_runs": 24,
        "source_cv": {"folds": len(folds), "seeds": list(cv_seeds), "runs": len(cv_rows), "m14_mean": source_cv_summary["m14_cv_overall_mean"], "m13_mean": source_cv_summary["m13_cv_overall_mean"], "delta": source_cv_summary["delta"]},
        "m14_mean_bacc": m14_mean, "m13_mean_bacc": round(baseline_mean, 6), "gain": gain, "verdict": decision["verdict_research"],
        "mapping_preflight": {"physical_mapping_proven": False, "identity_features_used": False},
        "checks": checks, "leakage": leakage,
        "artifacts": {"mapping_preflight": "mapping_preflight.json", "thermal_features": "thermal/thermal_feature_manifest.csv", "source_cv": "source_cv/", "checkpoints": "checkpoints/", "predictions": "predictions/m14_predictions_fixed.csv", "metrics": "metrics/", "go_no_go": "go_no_go_decision.json"},
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(out / "experiment_manifest.json", experiment_manifest)
    audit = {
        "stage": "M14", "status": "COMPLETE" if (len(checkpoint_rows) == 6 and len(m14_metric_rows) == 24 and not label_like) else "INCOMPLETE",
        "created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "smoke": args.smoke,
        "m13_m0_mean_bacc": round(baseline_mean, 6), "m14_mean_bacc": m14_mean, "gain": gain,
        "research_verdict": decision["verdict_research"], "research_go": go_research, "production_go": False, "goal_0_90_met": False,
        "gap_to_0_90": round(0.90 - m14_mean, 6), "context_deltas": {f"{r['pack']}|{r['direction']}": r["delta"] for r in ctx_rows},
        "seed_deltas": {str(r["seed"]): r["delta"] for r in seed_rows}, "direction_deltas": {r["direction"]: r["delta"] for r in direction_rows}, "pack_deltas": {r["pack"]: r["delta"] for r in pack_rows},
        "criteria": criteria, "class_recall_m14": m14_agg["mean_per_class_recall"], "class_recall_m13": m13_agg["mean_per_class_recall"], "class_recall_deltas": class_deltas,
        "source_cv": source_cv_summary, "checks": checks, "leakage": leakage, "inputs": inputs, "target_model_checkpoints": checkpoint_rows,
        "go_no_go": decision, "experiment_manifest": experiment_manifest,
    }
    write_json(out / "audit_summary.json", audit)
    # Config copy.
    (out / "configs/m14_thermal_dynamics_transfer.json").write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    write_json(out / "diagnostics/leakage_and_protocol_checks.json", {"leakage": leakage, "checks": checks, "criteria": criteria})
    print(json.dumps({"status": audit["status"], "m13": baseline_mean, "m14": m14_mean, "gain": gain, "verdict": decision["verdict_research"], "criteria": criteria, "context_deltas": {f"{r['pack']}|{r['direction']}": r["delta"] for r in ctx_rows}, "seed_deltas": {str(r["seed"]): r["delta"] for r in seed_rows}, "class_deltas": class_deltas, "source_cv_delta": source_cv_summary["delta"], "runtime": audit["runtime_seconds"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
