#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-012: source-only PyTorch MLP for date-blocked MOX sensor transfer."""
from __future__ import annotations

import argparse
import csv
import json
import os

# Must be set before CUDA is initialized for deterministic cuBLAS workspaces.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import platform
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


CLASS_COUNT = 6
INPUT_SHAPE = (36, 100)
INPUT_FEATURES = 36 * 100
MASK_ROWS = {17: 17, 35: 35}
SIGNAL_ROWS = tuple(range(17)) + tuple(range(18, 35))
SENSOR_INDEX = {"A": 0, "B": 1}
CANDIDATE_CONFIGS = (
    {"name": "mlp_dropout_020", "hidden_1": 128, "hidden_2": 64, "dropout": 0.20,
     "learning_rate": 1e-3, "weight_decay": 1e-4},
    {"name": "mlp_dropout_035", "hidden_1": 128, "hidden_2": 64, "dropout": 0.35,
     "learning_rate": 1e-3, "weight_decay": 1e-4},
)
FALLBACK_CONFIG = CANDIDATE_CONFIGS[0]


def measurement_date_from_id(sample_id: str) -> str:
    """Extract YYYY-MM-DD from the stable sample_id timestamp suffix."""
    match = re.search(r"__(\d{8})(?:_|$)", str(sample_id))
    if not match:
        raise ValueError(f"Cannot extract acquisition date from sample_id={sample_id!r}")
    value = match.group(1)
    return f"{value[:4]}-{value[4:6]}-{value[6:8]}"


def date_group_splits(sample_ids: list[str]) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Leave one acquisition date out, using sample IDs only for grouping."""
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Inner-CV sample IDs must be unique.")
    groups = np.asarray([measurement_date_from_id(item) for item in sample_ids], dtype=str)
    dates = sorted(np.unique(groups).tolist())
    if len(dates) < 2:
        return [], len(dates)
    indices = np.arange(len(sample_ids), dtype=np.int64)
    splits = []
    for date in dates:
        valid_idx = indices[groups == date]
        train_idx = indices[groups != date]
        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise RuntimeError("Invalid date-grouped split.")
        splits.append((train_idx, valid_idx))
    return splits, len(dates)


def validate_feature_tensor(tensor: np.ndarray, sample_id: str, sensor: str) -> None:
    if tensor.shape != INPUT_SHAPE:
        raise ValueError(f"{sample_id}/{sensor}: expected {INPUT_SHAPE}, got {tensor.shape}.")
    if not np.isfinite(tensor).all():
        raise ValueError(f"{sample_id}/{sensor}: feature tensor contains NaN or infinity.")
    for mask_row in (17, 35):
        mask = tensor[mask_row]
        is_binary = np.isclose(mask, 0.0, atol=1e-6) | np.isclose(mask, 1.0, atol=1e-6)
        if not bool(np.all(is_binary)):
            raise ValueError(f"{sample_id}/{sensor}: mask row {mask_row} is not binary.")
        

def fit_normalizer(source_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-signal-channel statistics on source TRAIN valid points only."""
    data = np.asarray(source_train, dtype=np.float32)
    if data.ndim != 3 or tuple(data.shape[1:]) != INPUT_SHAPE:
        raise ValueError(f"Expected source_train with shape (N,{INPUT_SHAPE}), got {data.shape}.")
    if len(data) == 0 or not np.isfinite(data).all():
        raise ValueError("Source TRAIN must be non-empty and finite.")

    means = np.zeros(36, dtype=np.float32)
    scales = np.ones(36, dtype=np.float32)
    for row in SIGNAL_ROWS:
        mask_row = 17 if row < 17 else 35
        valid = data[:, mask_row, :] > 0.5
        values = data[:, row, :][valid].astype(np.float64, copy=False)
        if values.size == 0:
            raise ValueError(f"No valid source TRAIN values for signal row {row}.")
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        means[row] = mean
        scales[row] = std if np.isfinite(std) and std > 1e-8 else 1.0
    return means, scales


def apply_normalizer(
    features: np.ndarray, means: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    """Apply source TRAIN statistics; preserve masks and zero invalid signal positions."""
    data = np.asarray(features, dtype=np.float32)
    if data.ndim != 3 or tuple(data.shape[1:]) != INPUT_SHAPE:
        raise ValueError(f"Expected features with shape (N,{INPUT_SHAPE}), got {data.shape}.")
    means = np.asarray(means, dtype=np.float32)
    scales = np.asarray(scales, dtype=np.float32)
    if means.shape != (36,) or scales.shape != (36,) or np.any(scales <= 0):
        raise ValueError("Normalizer statistics must be 36-element vectors with positive scales.")
    if not np.isfinite(data).all():
        raise ValueError("Features contain NaN or infinity.")

    output = data.copy()
    for row in SIGNAL_ROWS:
        mask_row = 17 if row < 17 else 35
        valid = data[:, mask_row, :] > 0.5
        normalized = (data[:, row, :] - means[row]) / scales[row]
        output[:, row, :] = np.where(valid, normalized, 0.0)
    # Mask rows 17 and 35 are intentionally left unchanged and are never standardized.
    return np.ascontiguousarray(output, dtype=np.float32)


class MLPClassifier(nn.Module):
    """Compact 3600 -> 128 -> 64 -> 6 classifier."""
    def __init__(self, dropout: float = 0.20):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(INPUT_FEATURES, 128),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, CLASS_COUNT),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or tuple(inputs.shape[1:]) != INPUT_SHAPE:
            raise ValueError(f"Model expects (N,{INPUT_SHAPE}), received {tuple(inputs.shape)}.")
        return self.network(inputs)


def set_reproducibility(seed: int, cpu_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, int(cpu_threads)))
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False


def encode_labels(labels: list[str], class_order: list[str]) -> np.ndarray:
    mapping = {label: index for index, label in enumerate(class_order)}
    unknown = sorted(set(labels) - set(mapping))
    if unknown:
        raise ValueError(f"Labels outside Pack-scoped class order: {unknown}")
    return np.asarray([mapping[label] for label in labels], dtype=np.int64)


def macro_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_count: int = CLASS_COUNT) -> tuple[float, float, float, np.ndarray]:
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape or true.ndim != 1 or len(true) == 0:
        raise ValueError("y_true and y_pred must be non-empty vectors of equal shape.")
    if np.any((true < 0) | (true >= class_count)) or np.any((pred < 0) | (pred >= class_count)):
        raise ValueError("Class indices are outside the configured range.")
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (true, pred), 1)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(
        np.diag(matrix), support, out=np.zeros(class_count, dtype=np.float64), where=support > 0
    )
    precision = np.divide(
        np.diag(matrix), predicted, out=np.zeros(class_count, dtype=np.float64), where=predicted > 0
    )
    return float(recall.mean()), float(precision.mean()), float(recall.mean()), matrix


def _tensor_on_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    contiguous = np.ascontiguousarray(array, dtype=np.float32)
    return torch.from_numpy(contiguous).to(device=device)


def predict_indices(model: MLPClassifier, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        inputs = _tensor_on_device(features, device)
        logits = model(inputs)
        return logits.argmax(dim=1).detach().cpu().numpy().astype(np.int64)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    x_valid: np.ndarray | None = None,
    y_valid: np.ndarray | None = None,
    fixed_epochs: int | None = None,
) -> dict[str, Any]:
    """Fit one MLP. Validation, when supplied, is used only for early stopping."""
    if len(x_train) != len(y_train) or len(y_train) == 0:
        raise ValueError("Training feature/label counts must match and be non-empty.")
    if (x_valid is None) != (y_valid is None):
        raise ValueError("Validation features and labels must be supplied together.")
    set_reproducibility(seed)
    model = MLPClassifier(dropout=float(config["dropout"])).to(device)

    x_tensor = _tensor_on_device(x_train, device)
    y_values = np.asarray(y_train, dtype=np.int64)
    class_counts = np.bincount(y_values, minlength=CLASS_COUNT)
    if class_counts.shape != (CLASS_COUNT,) or np.any(class_counts <= 0):
        raise ValueError("Every Pack-scoped class must occur in source TRAIN.")
    y_tensor = torch.as_tensor(y_values, device=device)
    counts = torch.as_tensor(class_counts, dtype=torch.float32, device=device)
    weights = counts.sum() / (CLASS_COUNT * counts)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    validation_x = None if x_valid is None else _tensor_on_device(x_valid, device)
    validation_y = None if y_valid is None else np.asarray(y_valid, dtype=np.int64)
    epochs_to_run = int(fixed_epochs if fixed_epochs is not None else max_epochs)
    if epochs_to_run < 1:
        raise ValueError("Epoch count must be at least one.")
    use_early_stopping = validation_x is not None and fixed_epochs is None
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) + 17)

    best_score = -1.0
    best_epoch = epochs_to_run
    best_state: dict[str, torch.Tensor] | None = None
    best_train_loss = float("nan")
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs_to_run + 1):
        model.train()
        order = torch.randperm(len(x_tensor), generator=generator, device=device)
        total_loss = 0.0
        seen = 0
        for start in range(0, len(order), max(1, int(batch_size))):
            batch_indices = order[start:start + max(1, int(batch_size))]
            batch_x = x_tensor.index_select(0, batch_indices)
            batch_y = y_tensor.index_select(0, batch_indices)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            count = int(len(batch_indices))
            total_loss += float(loss.detach().item()) * count
            seen += count
        mean_loss = total_loss / max(1, seen)
        valid_score = None

        if validation_x is not None and validation_y is not None:
            model.eval()
            with torch.no_grad():
                valid_pred = model(validation_x).argmax(dim=1).cpu().numpy().astype(np.int64)
            valid_score = macro_metrics(validation_y, valid_pred)[0]
            improved = valid_score > best_score + 1e-12
            if improved:
                best_score = valid_score
                best_epoch = epoch
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                best_train_loss = mean_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
        else:
            best_epoch = epoch
            best_train_loss = mean_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

        history.append({
            "epoch": epoch,
            "train_loss": mean_loss,
            "validation_macro_recall": "" if valid_score is None else valid_score,
        })
        if use_early_stopping and stale_epochs >= max(1, int(patience)):
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a model state.")
    model.load_state_dict(best_state)
    return {
        "model": model,
        "best_epoch": int(best_epoch),
        "best_validation_macro_recall": None if best_score < 0 else float(best_score),
        "best_train_loss": float(best_train_loss),
        "history": history,
    }


def inner_tune(
    sample_ids: list[str],
    x_train_raw: np.ndarray,
    y_train: np.ndarray,
    class_order: list[str],
    device: torch.device,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
) -> dict[str, Any]:
    """Select dropout by complete inner leave-one-date-out CV within outer TRAIN."""
    splits, n_dates = date_group_splits(sample_ids)
    fallback = {
        "config": FALLBACK_CONFIG,
        "epochs": max_epochs,
        "status": "fallback_no_valid_inner_date_cv",
        "n_inner_folds": 0,
        "records": [],
        "history": [],
        "mean_macro_recall": None,
    }
    if not splits:
        fallback["status"] = "fallback_fewer_than_two_train_dates"
        return fallback

    for train_idx, valid_idx in splits:
        if set(y_train[train_idx].tolist()) != set(range(len(class_order))):
            fallback["status"] = "fallback_inner_train_missing_class"
            return fallback
        if set(y_train[valid_idx].tolist()) != set(range(len(class_order))):
            fallback["status"] = "fallback_inner_validation_missing_class"
            return fallback

    candidate_results = []
    tuning_records: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []
    for candidate_index, config in enumerate(CANDIDATE_CONFIGS):
        scores: list[float] = []
        best_epochs: list[int] = []
        for inner_index, (train_idx, valid_idx) in enumerate(splits):
            inner_train_raw = x_train_raw[train_idx]
            inner_valid_raw = x_train_raw[valid_idx]
            means, scales = fit_normalizer(inner_train_raw)
            inner_train = apply_normalizer(inner_train_raw, means, scales)
            inner_valid = apply_normalizer(inner_valid_raw, means, scales)
            result = train_model(
                inner_train, y_train[train_idx], config, device,
                seed + candidate_index * 10000 + inner_index * 100,
                max_epochs, patience, batch_size,
                x_valid=inner_valid, y_valid=y_train[valid_idx],
            )
            score = float(result["best_validation_macro_recall"])
            scores.append(score)
            best_epochs.append(int(result["best_epoch"]))
            date_train = sorted({measurement_date_from_id(sample_ids[int(i)]) for i in train_idx})
            date_valid = sorted({measurement_date_from_id(sample_ids[int(i)]) for i in valid_idx})
            tuning_records.append({
                "candidate": config["name"],
                "candidate_index": candidate_index,
                "inner_fold": inner_index + 1,
                "inner_train_dates": ";".join(date_train),
                "inner_validation_dates": ";".join(date_valid),
                "macro_recall": score,
                "best_epoch": int(result["best_epoch"]),
                "status": "ok",
            })
            for item in result["history"]:
                all_history.append({
                    "phase": "inner",
                    "candidate": config["name"],
                    "inner_fold": inner_index + 1,
                    **item,
                })
        candidate_results.append({
            "config": config,
            "mean_macro_recall": float(np.mean(scores)),
            "median_best_epoch": int(np.median(best_epochs)),
        })

    # Stable tie-break: keep the first predeclared candidate.
    candidate_results.sort(key=lambda item: -item["mean_macro_recall"])
    best = candidate_results[0]
    return {
        "config": best["config"],
        "epochs": max(1, int(best["median_best_epoch"])),
        "status": "tuned_inner_date_grouped_cv",
        "n_inner_folds": len(splits),
        "records": tuning_records,
        "history": all_history,
        "mean_macro_recall": best["mean_macro_recall"],
    }


def read_csv_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def load_metadata(
    feature_dir: Path, manifest_path: Path, folds_path: Path
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    manifest_rows = read_csv_rows(
        manifest_path, {"sample_id", "pack", "class_label", "feature_file", "status"}
    )
    manifest: dict[str, dict[str, str]] = {}
    for row in manifest_rows:
        if row["status"] not in {"ok", "cached"}:
            continue
        sample_id = row["sample_id"]
        if sample_id in manifest:
            raise ValueError(f"Duplicate sample_id in feature manifest: {sample_id}")
        manifest[sample_id] = row

    folds = read_csv_rows(
        folds_path, {"sample_id", "pack", "class_label", "fold_id", "test_date", "split"}
    )
    test_ids: set[str] = set()
    for row in folds:
        row["split"] = row["split"].strip().upper()
        if row["split"] not in {"TRAIN", "TEST"}:
            raise ValueError(f"Unknown split value: {row['split']}")
        sample_id = row["sample_id"]
        if sample_id not in manifest:
            raise ValueError(f"Missing feature cache entry for sample_id={sample_id}")
        entry = manifest[sample_id]
        if entry["pack"] != row["pack"] or entry["class_label"] != row["class_label"]:
            raise ValueError(f"Manifest/fold metadata mismatch for sample_id={sample_id}")
        if row["split"] == "TEST":
            if sample_id in test_ids:
                raise ValueError(f"Measurement appears in more than one outer TEST fold: {sample_id}")
            test_ids.add(sample_id)
            if measurement_date_from_id(sample_id) != row["test_date"]:
                raise ValueError(f"TEST date mismatch for sample_id={sample_id}")
    if not folds:
        raise ValueError("Fold assignment file is empty.")

    # Confirm that every referenced NPZ exists before starting any model fit.
    missing_files = []
    for sample_id in {row["sample_id"] for row in folds}:
        relative = manifest[sample_id]["feature_file"].replace("\\", "/")
        if not (feature_dir / Path(relative)).is_file():
            missing_files.append(sample_id)
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} referenced feature files are missing; examples={missing_files[:5]}"
        )
    return manifest, folds


def load_feature_tensor(
    feature_dir: Path, relative_path: str, sample_id: str, sensor: str
) -> np.ndarray:
    """Load only the requested sensor tensor from one paired NPZ archive."""
    if sensor not in SENSOR_INDEX:
        raise ValueError(f"Unknown sensor: {sensor}")
    path = feature_dir / Path(relative_path.replace("\\", "/"))
    key = f"X_{sensor}"
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive:
            raise ValueError(f"{sample_id}: NPZ does not contain {key}.")
        tensor = np.asarray(archive[key], dtype=np.float32)
    validate_feature_tensor(tensor, sample_id, sensor)
    return tensor


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_metric_row(
    pack: str, fold_id: str, test_date: str, source_sensor: str,
    target_sensor: str, y_true: np.ndarray, y_pred: np.ndarray,
    n_train: int, best_epoch: int, tuning: dict[str, Any],
    class_order: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ba, precision_macro, recall_macro, matrix = macro_metrics(y_true, y_pred, len(class_order))
    direction = f"{source_sensor}_to_{target_sensor}"
    row = {
        "pack": pack,
        "fold_id": fold_id,
        "test_date": test_date,
        "direction": direction,
        "source_sensor": source_sensor,
        "target_sensor": target_sensor,
        "variant": "baseline_full",
        "model": "MLP_128_64",
        "n_train": int(n_train),
        "n_test": int(len(y_true)),
        "n_features": INPUT_FEATURES,
        "balanced_accuracy": ba,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "best_epoch": int(best_epoch),
        "inner_folds": int(tuning["n_inner_folds"]),
        "tuning_status": tuning["status"],
        "selected_config": tuning["config"]["name"],
    }
    confusion = []
    for true_index, true_label in enumerate(class_order):
        for pred_index, pred_label in enumerate(class_order):
            confusion.append({
                "pack": pack, "fold_id": fold_id, "direction": direction,
                "true_label": true_label, "predicted_label": pred_label,
                "count": int(matrix[true_index, pred_index]),
            })
    return row, confusion


def build_report(
    metrics: list[dict[str, Any]], errors: list[dict[str, Any]],
    tuning: list[dict[str, Any]], metadata: dict[str, Any],
) -> str:
    lines = [
        "# EXP-012 — PyTorch source-only MLP",
        "",
        f"- Metric rows: **{len(metrics)}**",
        f"- Fold errors: **{len(errors)}**",
        f"- Tuning records: **{len(tuning)}**",
        f"- Device: **{metadata['device']}**",
        f"- PyTorch: **{metadata['torch_version']}**",
        f"- NumPy: **{metadata['numpy_version']}**",
        "",
        "## Protocol",
        "",
        "- Source-only: target TEST features are transformed with source TRAIN statistics; they are never used to fit normalization or model weights.",
        "- No target TRAIN measurements, target calibration, or target labels are used for fitting.",
        "- Normalization is fitted per signal channel on valid source TRAIN grid points only; mask rows 17 and 35 remain binary and unscaled.",
        "- Inner validation leaves one acquisition date out from outer TRAIN; it is disabled when any inner split lacks one or more classes.",
        "- Dropout is selected from two predeclared candidates by mean inner-date macro recall. Final training uses the median inner best epoch.",
        "- Fallback uses the first predeclared candidate and the fixed configured epoch count; it does not split samples randomly.",
        "- A_to_B and B_to_A are transfer metrics. A_to_A and B_to_B are diagnostic same-sensor controls.",
        "- Outer TEST labels are read for metrics only after model fitting and prediction.",
        "- Inputs are reconstructed local 36x100 features. Official preprocessing/notebook and hidden-test rules remain unconfirmed; results are exploratory.",
        "",
        "## Aggregate Balanced Accuracy",
        "",
        "| Pack | Direction | Folds | Mean BA | SD BA |",
        "|---|---|---:|---:|---:|",
    ]
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in metrics:
        grouped[(str(row["pack"]), str(row["direction"]))].append(float(row["balanced_accuracy"]))
    for (pack, direction), scores in sorted(grouped.items()):
        mean = float(np.mean(scores))
        sd = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        lines.append(f"| {pack} | {direction} | {len(scores)} | {mean:.4f} | {sd:.4f} |")
    if not grouped:
        lines.append("| — | — | 0 | — | — |")
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- This is an internal research evaluation, not the organizer's official score.",
        "- Packs and their six class labels remain separate; do not pool classes across Packs.",
        "- Transfer directions are reported separately. Same-sensor controls are not transfer results.",
        "- A model that improves one direction or Pack is not automatically a universal transfer solution.",
        "- Raw CSVs, NPZ feature cache, sample-level predictions, and checkpoints must remain local.",
        "",
    ]
    return "\n".join(lines)


def run_experiment(args: argparse.Namespace) -> int:
    feature_dir = Path(args.feature_dir).expanduser().resolve()
    manifest_path = feature_dir / "feature_manifest.csv"
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")
    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    class_names = list(config_data.get("classes", []))
    if len(class_names) != CLASS_COUNT:
        raise ValueError(f"Expected exactly {CLASS_COUNT} configured class names.")
    seed = int(args.seed if args.seed is not None else config_data.get("seed", 42))
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    device = torch.device(device_name)

    manifest, folds = load_metadata(feature_dir, manifest_path, folds_path)
    fold_ids = sorted({row["fold_id"] for row in folds})
    if args.max_folds < 0:
        raise ValueError("--max-folds must be non-negative.")
    if args.max_folds:
        fold_ids = fold_ids[:args.max_folds]
    if not fold_ids:
        raise ValueError("No outer folds selected.")

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []

    feature_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_feature(sample_id: str, sensor: str) -> np.ndarray:
        key = (sample_id, sensor)
        if key not in feature_cache:
            relative = manifest[sample_id]["feature_file"]
            feature_cache[key] = load_feature_tensor(
                feature_dir, relative, sample_id, sensor
            )
        return feature_cache[key]

    for fold_number, fold_id in enumerate(fold_ids, start=1):
        fold_rows = [row for row in folds if row["fold_id"] == fold_id]
        current_pack = ""
        try:
            packs = sorted({row["pack"] for row in fold_rows})
            test_dates = sorted({row["test_date"] for row in fold_rows if row["split"] == "TEST"})
            if len(packs) != 1 or len(test_dates) != 1:
                raise ValueError(f"Fold must contain one Pack and one TEST date; got {packs}/{test_dates}.")
            pack, test_date = packs[0], test_dates[0]
            current_pack = pack
            train_rows = [row for row in fold_rows if row["split"] == "TRAIN"]
            test_rows = [row for row in fold_rows if row["split"] == "TEST"]
            if not train_rows or not test_rows:
                raise ValueError("Outer fold has an empty TRAIN or TEST partition.")
            train_ids = [row["sample_id"] for row in train_rows]
            test_ids = [row["sample_id"] for row in test_rows]
            if len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
                raise ValueError("Duplicate sample IDs found within an outer partition.")
            if set(train_ids) & set(test_ids):
                raise ValueError("Outer TRAIN/TEST sample overlap.")
            if any(measurement_date_from_id(item) == test_date for item in train_ids):
                raise ValueError("Outer TEST acquisition date appears in TRAIN.")
            class_order = [f"{pack}::{name}" for name in class_names]
            y_train_text = [row["class_label"] for row in train_rows]
            y_test_text = [row["class_label"] for row in test_rows]
            if set(y_train_text) != set(class_order) or set(y_test_text) != set(class_order):
                raise ValueError("Outer TRAIN and TEST must both contain all six Pack-scoped classes.")
            y_train = encode_labels(y_train_text, class_order)
            y_test = encode_labels(y_test_text, class_order)

            for source_sensor in ("A", "B"):
                source_index = SENSOR_INDEX[source_sensor]
                target_sensor = "B" if source_sensor == "A" else "A"
                # TRAIN reads only the source sensor. The opposite sensor is loaded only for outer TEST inference.
                source_train_raw = np.stack([
                    get_feature(sample_id, source_sensor) for sample_id in train_ids
                ]).astype(np.float32)
                source_test_raw = np.stack([
                    get_feature(sample_id, source_sensor) for sample_id in test_ids
                ]).astype(np.float32)
                target_test_raw = np.stack([
                    get_feature(sample_id, target_sensor) for sample_id in test_ids
                ]).astype(np.float32)

                tuning = inner_tune(
                    train_ids, source_train_raw, y_train, class_order, device,
                    seed + fold_number * 1000 + source_index * 100,
                    args.max_epochs, args.patience, args.batch_size,
                )
                tuning_rows.extend([
                    {"pack": pack, "fold_id": fold_id, "source_sensor": source_sensor, **record}
                    for record in tuning["records"]
                ])
                for item in tuning["history"]:
                    history_rows.append({
                        "pack": pack, "fold_id": fold_id, "source_sensor": source_sensor,
                        **item,
                    })

                means, scales = fit_normalizer(source_train_raw)
                source_train = apply_normalizer(source_train_raw, means, scales)
                source_test = apply_normalizer(source_test_raw, means, scales)
                target_test = apply_normalizer(target_test_raw, means, scales)

                final = train_model(
                    source_train, y_train, tuning["config"], device,
                    seed + fold_number * 1000 + source_index * 100 + 90000,
                    args.max_epochs, args.patience, args.batch_size,
                    fixed_epochs=int(tuning["epochs"]),
                )
                for item in final["history"]:
                    history_rows.append({
                        "pack": pack, "fold_id": fold_id, "source_sensor": source_sensor,
                        "phase": "outer_fit", "candidate": tuning["config"]["name"],
                        "inner_fold": "", **item,
                    })

                # Score target transfer and same-sensor diagnostic only after fitting.
                for evaluated_sensor, evaluated_features in (
                    (target_sensor, target_test),
                    (source_sensor, source_test),
                ):
                    y_pred = predict_indices(final["model"], evaluated_features, device)
                    metric, confusion = make_metric_row(
                        pack, fold_id, test_date, source_sensor, evaluated_sensor,
                        y_test, y_pred, len(train_ids), final["best_epoch"], tuning, class_order,
                    )
                    metric["seed"] = seed
                    metric["device"] = str(device)
                    metric["normalization_scope"] = "source_train_valid_points_only"
                    metrics_rows.append(metric)
                    confusion_rows.extend(confusion)
                    direction = f"{source_sensor}_to_{evaluated_sensor}"
                    for sample_id, true_index, pred_index in zip(test_ids, y_test, y_pred):
                        prediction_rows.append({
                            "pack": pack, "fold_id": fold_id, "direction": direction,
                            "sample_id": sample_id,
                            "true_label": class_order[int(true_index)],
                            "predicted_label": class_order[int(pred_index)],
                        })

                print(
                    f"[{fold_number}/{len(fold_ids)}] {fold_id} {source_sensor}: "
                    f"config={tuning['config']['name']} epochs={final['best_epoch']} "
                    f"inner={tuning['status']} device={device}",
                    flush=True,
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            error_rows.append({
                "fold_id": fold_id,
                "pack": current_pack,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"ERROR {fold_id}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    # Write all results even when a fold fails, so failures remain auditable.
    metric_fields = [
        "pack", "fold_id", "test_date", "direction", "source_sensor", "target_sensor",
        "variant", "model", "n_train", "n_test", "n_features", "balanced_accuracy",
        "precision_macro", "recall_macro", "best_epoch", "inner_folds", "tuning_status",
        "selected_config", "seed", "device", "normalization_scope",
    ]
    write_csv(out_dir / "metrics_by_fold.csv", metrics_rows, metric_fields)
    write_csv(out_dir / "confusion_matrix.csv", confusion_rows, [
        "pack", "fold_id", "direction", "true_label", "predicted_label", "count"
    ])
    write_csv(out_dir / "predictions.csv", prediction_rows, [
        "pack", "fold_id", "direction", "sample_id", "true_label", "predicted_label"
    ])
    write_csv(out_dir / "tuning_by_fold.csv", tuning_rows, [
        "pack", "fold_id", "source_sensor", "candidate", "candidate_index", "inner_fold",
        "inner_train_dates", "inner_validation_dates", "macro_recall", "best_epoch", "status"
    ])
    write_csv(out_dir / "training_history.csv", history_rows, [
        "pack", "fold_id", "source_sensor", "phase", "candidate", "inner_fold",
        "epoch", "train_loss", "validation_macro_recall"
    ])
    write_csv(out_dir / "fold_errors.csv", error_rows, ["fold_id", "pack", "error"])

    summary: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in metrics_rows:
        summary[(row["pack"], row["direction"])].append(float(row["balanced_accuracy"]))
    summary_rows = []
    for (pack, direction), scores in sorted(summary.items()):
        summary_rows.append({
            "pack": pack, "direction": direction, "folds": len(scores),
            "mean_balanced_accuracy": float(np.mean(scores)),
            "sd_balanced_accuracy": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        })
    write_csv(out_dir / "metrics_summary.csv", summary_rows, [
        "pack", "direction", "folds", "mean_balanced_accuracy", "sd_balanced_accuracy"
    ])

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
        "seed": seed,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "optimizer": "AdamW",
        "architecture": "3600->128->64->6/GELU",
        "candidate_configs": CANDIDATE_CONFIGS,
        "fallback_config": FALLBACK_CONFIG,
        "folds_selected": fold_ids,
        "folds_completed": sorted({row["fold_id"] for row in metrics_rows}),
        "fold_error_count": len(error_rows),
        "feature_manifest_entries": len(manifest),
        "fold_assignment_rows": len(folds),
        "source_only": True,
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        build_report(metrics_rows, error_rows, tuning_rows, {
            "device": str(device), "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
        }),
        encoding="utf-8",
    )
    print(
        f"Finished: metric_rows={len(metrics_rows)}, fold_errors={len(error_rows)}, "
        f"outputs={out_dir}",
        flush=True,
    )
    return 0 if not error_rows else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run EXP-012 source-only PyTorch MLP.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--out", default="reports/exp012_pytorch_source_only")
    parser.add_argument("--max-folds", type=int, default=0, help="Smoke-test limit; 0 runs all folds.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("--max-epochs, --patience, and --batch-size must be positive.")
    try:
        return run_experiment(args)
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
