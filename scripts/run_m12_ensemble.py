#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M12 heterogeneous ensemble benchmark (seed 42; strict zero-shot only).

Experts: M0 original mask-aware MLP, M7 compact representation (shape+relative+
mask), M10 physics-aware R1/R2 shrinkage LDA. Common evaluation IDs are the
intersection of the three saved prediction manifests (M7 repeat-0 evaluation
cohort; M0/M10 full-cohort predictions restricted to those IDs by sample_id).

No backbone training, no production changes. Soft voting uses M0 checkpoint
softmax and M10 source-OOF temperature-scaled LDA probabilities; M7 model
checkpoints/probabilities were not saved, so M7 enters soft voting as a
one-hot pseudo-probability (uncalibrated diagnostic); hard voting uses classes.
Global weights are not fitted because source-side OOF probabilities are absent
for M0/M7 and retraining is prohibited; equal weights only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.torch_native.checkpoint import load_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEED = 42
M7_REPEAT = 0
MODEL_KEYS = ("M0", "M7", "M10")
MODEL_LABELS = {"M0": "M0_original_MLP", "M7": "M7_compact_MLP", "M10": "M10_R1R2_LDA_shrinkage"}
SUBSETS = (
    ("M0",), ("M7",), ("M10",),
    ("M0", "M7"), ("M0", "M10"), ("M7", "M10"),
    ("M0", "M7", "M10"),
)


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def simple_class(value: str) -> str:
    return value.split("::")[-1]


def class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = compute_classification_metrics(
        torch.tensor(y_true, dtype=torch.long), torch.tensor(y_pred, dtype=torch.long), class_count=7
    )
    recall = result.per_class_recall.numpy()
    support = result.confusion_matrix.sum(dim=1).numpy()
    return {
        "balanced_accuracy": float(result.balanced_accuracy),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": result.confusion_matrix.tolist(),
        "support": [int(v) for v in support],
    }


def softmax_scores(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = scores / max(float(temperature), 1e-8)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def validate_probability_matrix(
    probabilities: np.ndarray,
    *,
    expected_rows: int | None = None,
    expected_classes: int | None = None,
    name: str = "probabilities",
) -> np.ndarray:
    """Fail closed on malformed probability matrices before fusion or audit."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"{name} must be 2-D; got shape={values.shape}.")
    if expected_rows is not None and values.shape[0] != expected_rows:
        raise ValueError(f"{name} row count {values.shape[0]} != expected {expected_rows}.")
    if expected_classes is not None and values.shape[1] != expected_classes:
        raise ValueError(f"{name} class count {values.shape[1]} != expected {expected_classes}.")
    if values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError(f"{name} must contain at least one row and two classes.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    if (values < -1e-10).any():
        raise ValueError(f"{name} contains negative probabilities.")
    row_sums = values.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-6):
        bad = np.flatnonzero(np.abs(row_sums - 1.0) > 1e-6)[:5].tolist()
        raise ValueError(f"{name} rows do not sum to 1.0; first bad rows={bad}.")
    return values


def unique_index(rows: list[dict], key_fields: tuple[str, ...], source_name: str) -> dict:
    """Index dictionaries while rejecting duplicate keys instead of overwriting."""
    indexed = {}
    for row_number, row in enumerate(rows, start=2):
        try:
            key = tuple(str(row[field]).strip() for field in key_fields)
        except KeyError as exc:
            raise KeyError(f"{source_name} is missing key field {exc.args[0]!r}.") from exc
        if any(not part for part in key):
            raise ValueError(f"{source_name} has an empty key at CSV row {row_number}: {key}.")
        if key in indexed:
            raise ValueError(f"{source_name} contains duplicate key {key} (CSV row {row_number}).")
        indexed[key] = row
    return indexed


def build_complete_oof_scores(
    x_source: np.ndarray,
    y_source: np.ndarray,
    source_dates: np.ndarray,
    test_dates: list[str] | tuple[str, ...],
) -> tuple[np.ndarray, dict]:
    """Build date-grouped OOF scores and require exactly-once source-row coverage."""
    x = np.asarray(x_source, dtype=np.float64)
    y = np.asarray(y_source, dtype=int)
    dates = np.asarray([str(value).strip() for value in source_dates], dtype=str)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Source features must be a non-empty 2-D matrix; got {x.shape}.")
    if not np.isfinite(x).all():
        raise ValueError("Source features contain NaN or infinite values.")
    if y.ndim != 1 or len(y) != len(x) or len(dates) != len(x):
        raise ValueError("Source feature, label, and date row counts do not match.")
    if (dates == "").any():
        raise ValueError("Source date metadata contains empty values.")
    expected_classes = set(range(len(CLASS_NAMES)))
    observed_classes = set(np.unique(y).tolist())
    if observed_classes != expected_classes:
        raise ValueError(
            f"Source labels do not cover the seven expected classes: observed={sorted(observed_classes)}."
        )

    fold_dates = sorted({str(value).strip() for value in test_dates if str(value).strip()})
    if not fold_dates:
        raise ValueError("No date-grouped fold dates were provided for OOF scoring.")
    source_date_set = set(np.unique(dates).tolist())
    missing_dates = sorted(source_date_set - set(fold_dates))
    if missing_dates:
        raise ValueError(f"OOF folds do not cover source dates: {missing_dates}.")

    scores = np.full((len(y), len(CLASS_NAMES)), np.nan, dtype=np.float64)
    coverage = np.zeros(len(y), dtype=np.int16)
    fold_summary = []
    for test_date in fold_dates:
        eval_mask = dates == test_date
        if not bool(eval_mask.any()):
            continue
        train_mask = ~eval_mask
        train_classes = set(np.unique(y[train_mask]).tolist())
        if train_classes != expected_classes:
            missing_classes = sorted(expected_classes - train_classes)
            raise ValueError(
                f"OOF fold {test_date!r} leaves classes absent from source training: {missing_classes}."
            )
        fold_scores = fit_lda_scores(x[train_mask], y[train_mask], x[eval_mask])
        if fold_scores.shape != (int(eval_mask.sum()), len(CLASS_NAMES)) or not np.isfinite(fold_scores).all():
            raise ValueError(f"OOF fold {test_date!r} produced malformed or non-finite scores.")
        scores[eval_mask] = fold_scores
        coverage[eval_mask] += 1
        fold_summary.append({"date": test_date, "n_eval": int(eval_mask.sum()), "n_train": int(train_mask.sum())})

    if not np.all(coverage == 1):
        bad = np.flatnonzero(coverage != 1)[:10].tolist()
        raise ValueError(
            "OOF source rows must be scored exactly once; "
            f"coverage_counts={dict(Counter(coverage.tolist()))}, first_bad_rows={bad}."
        )
    if not np.isfinite(scores).all():
        raise ValueError("OOF score matrix contains unfilled or non-finite values.")
    return scores, {
        "status": "complete",
        "source_rows": int(len(y)),
        "source_dates": int(len(source_date_set)),
        "folds_scored": int(len(fold_summary)),
        "coverage_min": int(coverage.min()),
        "coverage_max": int(coverage.max()),
        "folds": fold_summary,
    }


def nested_date_temperature_calibration(
    x_source: np.ndarray,
    y_source: np.ndarray,
    source_dates: np.ndarray,
) -> dict:
    """Estimate calibration on outer held-out dates with inner date-grouped calibration.

    For each outer date, both the classifier producing calibration scores and the
    temperature fit exclude that outer date. This is deliberately separate from
    the final temperature, which is fitted on all source OOF scores for target use.
    """
    x = np.asarray(x_source, dtype=np.float64)
    y = np.asarray(y_source, dtype=int)
    dates = np.asarray([str(value).strip() for value in source_dates], dtype=str)
    unique_dates = sorted(set(dates.tolist()))
    if len(unique_dates) < 3:
        return {
            "status": "not_estimable",
            "reason": f"nested date calibration requires at least 3 dates; found {len(unique_dates)}",
            "coverage": 0,
            "n_dates": len(unique_dates),
        }

    required_classes = set(range(len(CLASS_NAMES)))
    nested_probs = np.full((len(y), len(CLASS_NAMES)), np.nan, dtype=np.float64)
    coverage = np.zeros(len(y), dtype=np.int16)
    outer_temperatures = []
    for outer_date in unique_dates:
        outer_eval = dates == outer_date
        outer_train = ~outer_eval
        inner_dates = sorted(set(dates[outer_train].tolist()))
        if len(inner_dates) < 2:
            return {
                "status": "not_estimable",
                "reason": f"outer date {outer_date!r} leaves fewer than 2 inner dates",
                "coverage": int(coverage.sum()),
                "n_dates": len(unique_dates),
            }
        inner_scores = np.full((int(outer_train.sum()), len(CLASS_NAMES)), np.nan, dtype=np.float64)
        inner_y = y[outer_train]
        inner_date_values = dates[outer_train]
        inner_coverage = np.zeros(len(inner_y), dtype=np.int16)
        x_outer_train = x[outer_train]
        for inner_date in inner_dates:
            inner_eval = inner_date_values == inner_date
            inner_train_mask = ~inner_eval
            available_classes = set(np.unique(inner_y[inner_train_mask]).tolist())
            if available_classes != required_classes:
                missing = sorted(required_classes - available_classes)
                return {
                    "status": "not_estimable",
                    "reason": f"nested fold outer={outer_date!r}, inner={inner_date!r} lacks classes {missing}",
                    "coverage": int(coverage.sum()),
                    "n_dates": len(unique_dates),
                }
            inner_scores[inner_eval] = fit_lda_scores(
                x_outer_train[inner_train_mask], inner_y[inner_train_mask], x_outer_train[inner_eval]
            )
            inner_coverage[inner_eval] += 1
        if not np.all(inner_coverage == 1) or not np.isfinite(inner_scores).all():
            return {
                "status": "not_estimable",
                "reason": f"inner OOF score coverage failed for outer date {outer_date!r}",
                "coverage": int(coverage.sum()),
                "n_dates": len(unique_dates),
            }
        temperature = fit_temperature(inner_scores, inner_y)
        outer_scores = fit_lda_scores(x_outer_train, inner_y, x[outer_eval])
        if not np.isfinite(outer_scores).all():
            raise ValueError(f"Nested outer fold {outer_date!r} produced non-finite scores.")
        nested_probs[outer_eval] = softmax_scores(outer_scores, temperature)
        coverage[outer_eval] += 1
        outer_temperatures.append({"date": outer_date, "temperature": float(temperature)})

    if not np.all(coverage == 1) or not np.isfinite(nested_probs).all():
        return {
            "status": "not_estimable",
            "reason": "outer date calibration did not score every source row exactly once",
            "coverage": int(coverage.sum()),
            "n_dates": len(unique_dates),
        }
    metrics = reliability_metrics(nested_probs, y)
    return {
        "status": "complete",
        "reason": "outer held-out-date calibration; inner date OOF fit excludes outer date",
        "coverage": int(coverage.sum()),
        "n_dates": len(unique_dates),
        "ece": float(metrics["ece"]),
        "nll": float(metrics["nll"]),
        "brier": float(metrics["brier"]),
        "outer_temperatures": outer_temperatures,
    }


def fit_temperature(scores: np.ndarray, labels: np.ndarray) -> float:
    """Temperature minimizing NLL on complete source-side OOF scores; no target labels."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if scores.ndim != 2 or scores.shape[0] != len(labels) or not len(labels):
        raise ValueError("Temperature calibration scores and labels have incompatible shapes.")
    if not np.isfinite(scores).all():
        raise ValueError("Temperature calibration scores contain NaN or infinite values.")
    if (labels < 0).any() or (labels >= scores.shape[1]).any():
        raise ValueError("Temperature calibration labels are outside the score class range.")
    best_t, best_nll = 1.0, float("inf")
    for temperature in np.linspace(0.2, 5.0, 97):
        probs = softmax_scores(scores, float(temperature))
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None))))
        if nll < best_nll:
            best_t, best_nll = float(temperature), nll
    return best_t


def fit_lda_scores(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Multiclass LDA scores; same fixed config as M10 shrinkage LDA."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    xtr = (x_train - mean) / std
    xev = (x_eval - mean) / std
    d = xtr.shape[1]
    means = np.stack([xtr[y_train == c].mean(axis=0) if np.any(y_train == c) else np.zeros(d) for c in range(7)])
    pooled = np.zeros((d, d), dtype=np.float64)
    total = 0
    for c in range(7):
        rows = xtr[y_train == c]
        if rows.shape[0] > 1:
            centered = rows - rows.mean(axis=0)
            pooled += centered.T @ centered
            total += rows.shape[0] - 1
    pooled = pooled / max(1, total)
    covariance = 0.8 * pooled + 0.2 * np.diag(np.diag(pooled)) + np.eye(d) * 1e-4
    inverse = np.linalg.inv(covariance)
    scores = xev @ inverse @ means.T - 0.5 * np.sum(means @ inverse * means, axis=1)
    return scores.astype(np.float64)


def reliability_metrics(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> dict:
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == labels).astype(float)
    ece = 0.0
    rows = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        if count == 0:
            rows.append({"bin_low": round(float(lower), 2), "bin_high": round(float(upper), 2), "n": 0, "accuracy": "", "confidence": ""})
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        ece += count / len(labels) * abs(accuracy - mean_confidence)
        rows.append({"bin_low": round(float(lower), 2), "bin_high": round(float(upper), 2), "n": count, "accuracy": round(accuracy, 6), "confidence": round(mean_confidence, 6)})
    nll = float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))
    onehot = np.eye(7)[labels]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return {"ece": float(ece), "nll": nll, "brier": brier, "reliability": rows}


def hard_vote(predictions: dict[str, np.ndarray], subset: tuple[str, ...]) -> np.ndarray:
    if not subset:
        raise ValueError("Hard vote subset must not be empty.")
    arrays = {name: np.asarray(predictions[name], dtype=int) for name in subset}
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"Hard vote prediction lengths differ: {sorted(lengths)}.")
    n = lengths.pop()
    if any(values.ndim != 1 for values in arrays.values()):
        raise ValueError("Hard vote predictions must be one-dimensional.")
    priority = [arrays[name] for name in ("M0", "M10", "M7") if name in subset]
    out = np.empty(n, dtype=int)
    for index in range(n):
        votes = [int(arrays[name][index]) for name in subset]
        counts = Counter(votes)
        best = max(counts.values())
        candidates = [value for value in votes if counts[value] == best]
        for chosen in [int(values[index]) for values in priority]:
            if chosen in candidates:
                out[index] = chosen
                break
    return out


def soft_vote(probabilities: dict[str, np.ndarray], subset: tuple[str, ...]) -> np.ndarray:
    if not subset:
        raise ValueError("Soft vote subset must not be empty.")
    matrices = [validate_probability_matrix(probabilities[name], name=f"{name} probabilities") for name in subset]
    shapes = {matrix.shape for matrix in matrices}
    if len(shapes) != 1:
        raise ValueError(f"Soft vote probability shapes differ: {sorted(shapes)}.")
    average = np.mean(matrices, axis=0)
    return average.argmax(axis=1)


def hard_prediction_selector_oracle(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    priority: tuple[str, ...] = ("M0", "M7", "M10"),
) -> np.ndarray:
    """Label-aware ceiling for selecting among experts' existing hard argmax outputs only."""
    y = np.asarray(labels, dtype=int)
    if not priority:
        raise ValueError("Oracle selector priority must not be empty.")
    arrays = {name: np.asarray(predictions[name], dtype=int) for name in priority}
    if any(values.ndim != 1 or len(values) != len(y) for values in arrays.values()):
        raise ValueError("Oracle selector labels and prediction arrays have incompatible shapes.")
    selected = arrays[priority[0]].copy()
    resolved = np.zeros(len(y), dtype=bool)
    for name in priority:
        correct = arrays[name] == y
        take = ~resolved & correct
        selected[take] = arrays[name][take]
        resolved |= correct
    return selected


def build_sample_audit_rows(
    pack: str,
    direction: str,
    sample_ids: list[str],
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    probabilities: dict[str, np.ndarray],
) -> list[dict]:
    """Create a local-only, sample-ID-level audit; M7 probabilities remain unavailable."""
    y = np.asarray(labels, dtype=int)
    n = len(sample_ids)
    if len(set(sample_ids)) != n:
        raise ValueError(f"Duplicate sample IDs in sample audit for {pack}/{direction}.")
    if y.shape != (n,):
        raise ValueError("Sample audit labels do not align with sample IDs.")
    for name in MODEL_KEYS:
        values = np.asarray(predictions[name], dtype=int)
        if values.shape != (n,):
            raise ValueError(f"Sample audit predictions for {name} do not align with sample IDs.")
    probability_names = ("M0", "M10", "M10_raw")
    validated_probs = {
        name: validate_probability_matrix(probabilities[name], expected_rows=n, expected_classes=len(CLASS_NAMES), name=f"{name} audit probabilities")
        for name in probability_names
    }
    hard_predictions_by_subset = {
        "+".join(subset): hard_vote(predictions, subset) for subset in SUBSETS
    }
    soft_predictions_by_subset = {
        "+".join(subset): soft_vote(probabilities, subset) for subset in SUBSETS
    }
    audit_rows = []
    for index, sample_id in enumerate(sample_ids):
        row = {
            "pack": pack,
            "direction": direction,
            "sample_id": sample_id,
            "true_class": CLASS_NAMES[int(y[index])],
            "M7_probability_status": "unavailable_not_saved",
        }
        for model_name in MODEL_KEYS:
            predicted = int(predictions[model_name][index])
            row[f"{model_name}_predicted_class"] = CLASS_NAMES[predicted]
            row[f"{model_name}_correct"] = int(predicted == int(y[index]))
        for model_name, matrix in validated_probs.items():
            for class_index, class_name in enumerate(CLASS_NAMES):
                row[f"{model_name}_p_{class_name}"] = float(matrix[index, class_index])
        for subset in SUBSETS:
            subset_label = "+".join(subset)
            row[f"hard_{subset_label}_predicted_class"] = CLASS_NAMES[int(hard_predictions_by_subset[subset_label][index])]
            row[f"soft_{subset_label}_predicted_class"] = CLASS_NAMES[int(soft_predictions_by_subset[subset_label][index])]
        audit_rows.append(row)
    return audit_rows


def main() -> int:
    # Lazy import keeps the calculation helpers unit-testable without loading the P7 CLI.
    try:
        from run_p7_adaptation_modes import CHECKPOINT_DIRS, _load_context_batches
    except ImportError as exc:
        raise RuntimeError(
            "M12 execution requires scripts/run_p7_adaptation_modes.py and its project dependencies."
        ) from exc

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-dir", default=str(PROJECT_ROOT / "data/processed/m11_physics_r12_20261222"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M12 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    manifest_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    manifest_index = unique_index(manifest_rows, ("pack", "sample_id"), "measurement_manifest.csv")
    manifest = {key: row for key, row in manifest_index.items()}
    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in PACKS:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    # Saved M0 predictions (full paired cohort).
    m0_rows = [
        row for row in read_csv(PROJECT_ROOT / "reports/competition_transfer_7class_eval_20261220/transfer_predictions.csv")
        if row["model"] == "mask_aware_mlp_7000_128_64_7_gelu" and row["variant"] == "primary_paired"
    ]
    m0_index = unique_index(m0_rows, ("pack", "direction", "sample_id"), "M0 transfer_predictions.csv")
    m0_pred_by_id = {key: simple_class(row["predicted_class"]) for key, row in m0_index.items()}
    # Saved M7 strict-zero-shot predictions: seed42, repeat 0 (predeclared; repeat selects evaluation IDs).
    m7_all = read_csv(PROJECT_ROOT / "reports/m7_representation_20261221/transfer_all/m7_transfer_predictions.csv")
    m7_rows = [
        row for row in m7_all
        if row["variant"] == "M0_strict_zero_shot" and row["checkpoint_seed"] == "42" and row["repeat"] == str(M7_REPEAT)
    ]
    m7_index = unique_index(m7_rows, ("pack", "direction", "sample_id"), "M7 transfer predictions")
    m7_pred_by_id = {key: row["predicted_class"] for key, row in m7_index.items()}
    m7_ids_by_ctx = defaultdict(list)
    for row in m7_rows:
        m7_ids_by_ctx[(row["pack"], row["direction"])].append(str(row["sample_id"]).strip())

    # M0 probabilities from seed-42 checkpoints; audit argmax vs saved predictions.
    checkpoint_manifest = json.loads((CHECKPOINT_DIRS[SEED] / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    checkpoint_entries = {
        (entry["pack"], entry["direction"], entry["model"], entry["variant"]): entry
        for entry in checkpoint_manifest["checkpoints"]
        if entry["model"] == "mask_aware_mlp_7000_128_64_7_gelu" and entry["variant"] == "primary_paired"
    }
    m0_probs_by_id = {}
    m0_source_reliability = []
    m0_argmax_mismatches = 0
    m10_oof_coverage_by_ctx = {}
    m10_nested_calibration_by_ctx = {}
    for pack in PACKS:
        cache_root = PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            entry = checkpoint_entries[(pack, direction, "mask_aware_mlp_7000_128_64_7_gelu", "primary_paired")]
            result = load_training_checkpoint(
                CHECKPOINT_DIRS[SEED] / entry["checkpoint_file"], expected_pack=pack,
                expected_class_order=tuple(f"{pack}::{name}" for name in CLASS_NAMES),
                expected_sensor=source_sensor, expected_preprocessing_version=entry["preprocessing_version"], device="cpu",
            )
            context = _load_context_batches(cache_root, feature_rows, pack, source_sensor, target_sensor)
            target = context["target"]
            target_norm = apply_normalizer(target.features.float(), result.normalizer, feature_mask=target.feature_masks.bool())
            with torch.no_grad():
                logits = result.model(target_norm, feature_mask=target.feature_masks.bool())
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            validate_probability_matrix(probs, expected_rows=len(target.sample_ids), expected_classes=len(CLASS_NAMES), name=f"M0 {pack}/{direction} probabilities")
            target_ids = [str(value).strip() for value in target.sample_ids]
            if len(set(target_ids)) != len(target_ids):
                raise ValueError(f"Duplicate M0 checkpoint target sample IDs for {pack}/{direction}.")
            for sample_id, prob in zip(target_ids, probs):
                key = (pack, direction, str(sample_id))
                if key in m0_probs_by_id:
                    raise ValueError(f"Duplicate M0 checkpoint prediction key: {key}.")
                m0_probs_by_id[key] = prob
                saved = m0_pred_by_id[key]
                if CLASS_NAMES[int(np.argmax(prob))] != saved:
                    m0_argmax_mismatches += 1
            # Source-train reliability only (source OOF checkpoint probabilities are not saved).
            source = context["source"]
            source_norm = apply_normalizer(source.features.float(), result.normalizer, feature_mask=source.feature_masks.bool())
            with torch.no_grad():
                source_probs = torch.softmax(result.model(source_norm, feature_mask=source.feature_masks.bool()), dim=1).cpu().numpy()
            m0_source_reliability.append({"pack": pack, "direction": direction, **reliability_metrics(source_probs, source.labels.numpy().astype(int))})
    if m0_argmax_mismatches:
        raise AssertionError(f"M0 checkpoint argmax mismatch vs saved predictions: {m0_argmax_mismatches}")

    # M10 R1/R2 LDA: deterministic scores, source-OOF temperature scaling, predictions/probabilities.
    features = {
        (pack, sensor): torch.load(Path(args.feature_dir) / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
        for pack in PACKS for sensor in ("A", "B")
    }
    m10_pred_by_id = {}
    m10_probs_by_id = {}
    m10_raw_probs_by_id = {}
    m10_source_oof_rows = []
    m10_calibration_rows = []
    m10_source_train_reliability = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            source = features[(pack, source_sensor)]
            target = features[(pack, target_sensor)]
            source_ids = [str(value).strip() for value in source["sample_ids"]]
            target_ids = [str(value).strip() for value in target["sample_ids"]]
            if len(set(source_ids)) != len(source_ids):
                raise ValueError(f"Duplicate M10 source sample IDs for {pack}/{source_sensor}.")
            if len(set(target_ids)) != len(target_ids):
                raise ValueError(f"Duplicate M10 target sample IDs for {pack}/{target_sensor}.")
            x_source = source["features"].numpy().astype(np.float32)
            y_source = source["labels"].numpy().astype(int)
            x_target = target["features"].numpy().astype(np.float32)
            # Complete source-only date OOF scores: every source row must be scored exactly once.
            source_dates = np.asarray(source["dates"])
            oof_scores, oof_coverage = build_complete_oof_scores(
                x_source, y_source, source_dates, test_dates_by_pack[pack]
            )
            m10_oof_coverage_by_ctx[f"{pack}|{direction}"] = oof_coverage
            source_oof = reliability_metrics(softmax_scores(oof_scores, 1.0), y_source)
            # This final temperature is fitted on all source OOF rows for target inference.
            temperature = fit_temperature(oof_scores, y_source)
            source_oof_cal_apparent = reliability_metrics(softmax_scores(oof_scores, temperature), y_source)
            # Independent source calibration diagnostic: nested outer dates are excluded
            # from both inner temperature fitting and the outer classifier fit.
            nested_cal = nested_date_temperature_calibration(x_source, y_source, source_dates)
            m10_nested_calibration_by_ctx[f"{pack}|{direction}"] = nested_cal
            m10_source_oof_rows.append({
                "pack": pack, "direction": direction, "temperature_final_for_target": round(temperature, 6),
                "source_oof_ece_raw": round(source_oof["ece"], 6),
                "source_oof_ece_cal_apparent": round(source_oof_cal_apparent["ece"], 6),
                "source_oof_nll_raw": round(source_oof["nll"], 6),
                "source_oof_nll_cal_apparent": round(source_oof_cal_apparent["nll"], 6),
                "source_oof_brier_raw": round(source_oof["brier"], 6),
                "source_oof_brier_cal_apparent": round(source_oof_cal_apparent["brier"], 6),
                "nested_calibration_status": nested_cal["status"],
                "nested_calibration_reason": nested_cal.get("reason", ""),
                "nested_source_oof_ece": round(nested_cal["ece"], 6) if nested_cal.get("status") == "complete" else "",
                "nested_source_oof_nll": round(nested_cal["nll"], 6) if nested_cal.get("status") == "complete" else "",
                "nested_source_oof_brier": round(nested_cal["brier"], 6) if nested_cal.get("status") == "complete" else "",
            })
            target_scores = fit_lda_scores(x_source, y_source, x_target)
            raw_probs = softmax_scores(target_scores, 1.0)
            cal_probs = softmax_scores(target_scores, temperature)
            validate_probability_matrix(raw_probs, expected_rows=len(target["sample_ids"]), expected_classes=len(CLASS_NAMES), name=f"M10 raw {pack}/{direction} probabilities")
            validate_probability_matrix(cal_probs, expected_rows=len(target["sample_ids"]), expected_classes=len(CLASS_NAMES), name=f"M10 calibrated {pack}/{direction} probabilities")
            m10_calibration_rows.append({"pack": pack, "direction": direction, "temperature": round(temperature, 6)})
            source_train = fit_lda_scores(x_source, y_source, x_source)
            m10_source_train_reliability.append({"pack": pack, "direction": direction, **reliability_metrics(softmax_scores(source_train, temperature), y_source)})
            for sample_id, prob, raw_prob in zip(target_ids, cal_probs, raw_probs):
                key = (pack, direction, str(sample_id))
                if key in m10_probs_by_id:
                    raise ValueError(f"Duplicate M10 target prediction key: {key}.")
                m10_probs_by_id[key] = prob
                m10_raw_probs_by_id[key] = raw_prob
                m10_pred_by_id[key] = CLASS_NAMES[int(np.argmax(prob))]

    # M7 repeat-0 defines the common evaluation cohort; M0 and M10 must cover it fully.
    context_ids = {}
    for pack in PACKS:
        for direction in DIRECTIONS:
            ctx = (pack, direction)
            m7_ids = set(m7_ids_by_ctx[ctx])
            m0_ids = {sample_id for (p, d, sample_id) in m0_pred_by_id if p == pack and d == direction}
            m10_ids = {sample_id for (p, d, sample_id) in m10_pred_by_id if p == pack and d == direction}
            missing_m0 = sorted(m7_ids - m0_ids)
            missing_m10 = sorted(m7_ids - m10_ids)
            if missing_m0 or missing_m10:
                raise ValueError(
                    f"M7 repeat-0 cohort is not fully covered for {pack}/{direction}: "
                    f"missing_M0={len(missing_m0)} {missing_m0[:5]}, "
                    f"missing_M10={len(missing_m10)} {missing_m10[:5]}."
                )
            ids = sorted(m7_ids)
            if not ids:
                raise AssertionError(f"Empty M7 repeat-0 evaluation cohort for {pack}/{direction}.")
            missing_manifest = [sample_id for sample_id in ids if (pack, sample_id) not in manifest]
            if missing_manifest:
                raise ValueError(f"Evaluation IDs missing from measurement manifest for {pack}: {missing_manifest[:5]}.")
            context_ids[ctx] = ids

    prediction_rows = []
    complementarity_rows = []
    calibration_rows = []
    reliability_rows = []
    hard_rows = []
    soft_rows = []
    oracle_rows = []
    sample_audit_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            ids = context_ids[(pack, direction)]
            y = np.array([CLASS_NAMES.index(simple_class(manifest[(pack, sample_id)]["class_label"])) for sample_id in ids], dtype=int)
            if set(np.unique(y).tolist()) != set(range(len(CLASS_NAMES))):
                raise ValueError(f"Common evaluation cohort for {pack}/{direction} does not contain all seven classes.")
            preds = {
                "M0": np.array([CLASS_NAMES.index(m0_pred_by_id[(pack, direction, s)]) for s in ids]),
                "M7": np.array([CLASS_NAMES.index(m7_pred_by_id[(pack, direction, s)]) for s in ids]),
                "M10": np.array([CLASS_NAMES.index(m10_pred_by_id[(pack, direction, s)]) for s in ids]),
            }
            probs = {
                "M0": np.stack([m0_probs_by_id[(pack, direction, sample_id)] for sample_id in ids]),
                "M7": np.eye(len(CLASS_NAMES))[preds["M7"]],
                "M10": np.stack([m10_probs_by_id[(pack, direction, sample_id)] for sample_id in ids]),
                "M10_raw": np.stack([m10_raw_probs_by_id[(pack, direction, sample_id)] for sample_id in ids]),
            }
            for model_name in ("M0", "M10"):
                validate_probability_matrix(probs[model_name], expected_rows=len(ids), expected_classes=len(CLASS_NAMES), name=f"{model_name} common-cohort {pack}/{direction}")
            sample_audit_rows.extend(build_sample_audit_rows(pack, direction, ids, y, preds, probs))
            for model_name in MODEL_KEYS:
                m = class_metrics(y, preds[model_name])
                prediction_rows.append({
                    "pack": pack, "direction": direction, "model": model_name, "n": len(ids),
                    "balanced_accuracy": round(m["balanced_accuracy"], 6),
                    "per_class_recall": json.dumps([round(v, 6) for v in m["per_class_recall"]]),
                    "confusion_matrix": json.dumps(m["confusion_matrix"]),
                    "support": json.dumps(m["support"]),
                })
                # Target reliability is diagnostic only; calibration fit was source-side.
                rel = reliability_metrics(probs[model_name], y)
                for bin_row in rel["reliability"]:
                    reliability_rows.append({"pack": pack, "direction": direction, "model": model_name, "probability": "one_hot" if model_name == "M7" else ("M10_calibrated" if model_name == "M10" else "M0_raw"), **bin_row})
                calibration_rows.append({
                    "pack": pack, "direction": direction, "model": model_name,
                    "target_ece": round(rel["ece"], 6), "target_nll": round(rel["nll"], 6), "target_brier": round(rel["brier"], 6),
                    "source_calibration": "M0 source-train only; M7 one-hot/unavailable; M10 source-OOF temperature-scaled",
                })
            # Error complementarity.
            correct = {name: preds[name] == y for name in MODEL_KEYS}
            patterns = {
                "only_M0": int((correct["M0"] & ~correct["M7"] & ~correct["M10"]).sum()),
                "only_M7": int((correct["M7"] & ~correct["M0"] & ~correct["M10"]).sum()),
                "only_M10": int((correct["M10"] & ~correct["M0"] & ~correct["M7"]).sum()),
                "M0_and_M7_only": int((correct["M0"] & correct["M7"] & ~correct["M10"]).sum()),
                "M0_and_M10_only": int((correct["M0"] & correct["M10"] & ~correct["M7"]).sum()),
                "M7_and_M10_only": int((correct["M7"] & correct["M10"] & ~correct["M0"]).sum()),
                "all_three": int((correct["M0"] & correct["M7"] & correct["M10"]).sum()),
                "none": int((~correct["M0"] & ~correct["M7"] & ~correct["M10"]).sum()),
            }
            complementarity_rows.append({"pack": pack, "direction": direction, "n": len(ids), **patterns})
            # Hard/soft voting for all 7 subsets.
            for subset in SUBSETS:
                label = "+".join(subset)
                hard_pred = hard_vote(preds, subset)
                soft_pred = soft_vote(probs, subset)
                for method, votes in (("hard", hard_pred), ("soft", soft_pred)):
                    m = class_metrics(y, votes)
                    row = {
                        "pack": pack, "direction": direction, "subset": label, "method": method, "n": len(ids),
                        "balanced_accuracy": round(m["balanced_accuracy"], 6),
                        "per_class_recall": json.dumps([round(v, 6) for v in m["per_class_recall"]]),
                        "confusion_matrix": json.dumps(m["confusion_matrix"]),
                        "support": json.dumps(m["support"]),
                        "M7_probability": "one_hot_unavailable" if "M7" in subset else "",
                    }
                    (hard_rows if method == "hard" else soft_rows).append(row)
            # Label-aware selector ceiling applies only to choosing among the experts' hard argmax outputs.
            hard_selector = hard_prediction_selector_oracle(y, preds, priority=("M0", "M7", "M10"))
            selector_metrics = class_metrics(y, hard_selector)
            oracle_rows.append({
                "pack": pack, "direction": direction, "n": len(ids),
                "oracle_accuracy": round(float(np.mean(hard_selector == y)), 6),
                "oracle_bacc": round(selector_metrics["balanced_accuracy"], 6),
                "oracle_scope": "hard_argmax_selector_only",
                "note": (
                    "Label-aware ceiling for selecting among existing M0/M7/M10 argmax predictions only; "
                    "not an upper bound for soft probability fusion, new models, or predictions outside the experts' argmax set."
                ),
            })

    write_csv(out / "m12_pairwise_predictions.csv", prediction_rows)
    write_csv(out / "m12_error_complementarity.csv", complementarity_rows)
    write_csv(out / "m12_hard_voting_results.csv", hard_rows)
    write_csv(out / "m12_soft_voting_results.csv", soft_rows)
    write_csv(out / "m12_oracle_results.csv", oracle_rows)
    write_csv(out / "m12_sample_audit_LOCAL_ONLY.csv", sample_audit_rows)
    write_csv(out / "m12_target_calibration.csv", calibration_rows)
    write_csv(out / "m12_reliability_bins.csv", reliability_rows)
    write_csv(out / "m12_source_calibration.csv", [{"model": "M0", "source": "source-train in-sample only; OOF checkpoint probs unavailable", **r} for r in m0_source_reliability] + [{"model": "M10", "source": "complete source-date OOF; full-OOF post-fit metrics are apparent; nested outer-held-date metrics independent when estimable", **r} for r in m10_source_oof_rows] + [{"model": "M10", "source": "source-train in-sample (diagnostic)", **r} for r in m10_source_train_reliability])
    write_csv(out / "m12_m10_temperatures.csv", m10_calibration_rows)

    # Summaries over 8 contexts; deltas vs M0; class drops.
    def summarize(rows, label):
        grouped = defaultdict(list)
        for row in rows:
            grouped[(row.get("subset", row.get("model", "")), row.get("method", "single"))].append(row)
        output = []
        for (name, method), items in sorted(grouped.items()):
            bacc = [float(r["balanced_accuracy"]) for r in items]
            recalls = np.array([json.loads(r["per_class_recall"]) for r in items])
            output.append({
                "ensemble": name, "method": method, "n_contexts": len(items),
                "mean_bacc": round(float(np.mean(bacc)), 6),
                "sd_contexts": round(float(np.std(bacc, ddof=1)) if len(bacc) > 1 else 0.0, 6),
                "air_mean_recall": round(float(recalls[:, 0].mean()), 6),
                "A5_mean_recall": round(float(recalls[:, 5].mean()), 6),
                "A3_mean_recall": round(float(recalls[:, 3].mean()), 6),
                "A6_mean_recall": round(float(recalls[:, 6].mean()), 6),
                "per_class_mean": json.dumps([round(float(recalls[:, i].mean()), 6) for i in range(7)]),
            })
        return output
    single_rows = [{"pack": r["pack"], "direction": r["direction"], "subset": r["model"], "method": "single", **{k: r[k] for k in ("n", "balanced_accuracy", "per_class_recall", "confusion_matrix", "support")}} for r in prediction_rows]
    all_votes = single_rows + hard_rows + soft_rows
    summary = summarize(all_votes, "all")
    write_csv(out / "m12_ensemble_summary.csv", summary)
    # M0 reference on common IDs for deltas.
    m0_by_ctx = {(r["pack"], r["direction"]): r for r in prediction_rows if r["model"] == "M0"}
    comparison = []
    for row in all_votes:
        m0 = m0_by_ctx[(row["pack"], row["direction"])]
        delta = float(row["balanced_accuracy"]) - float(m0["balanced_accuracy"])
        rec = np.array(json.loads(row["per_class_recall"])); rec0 = np.array(json.loads(m0["per_class_recall"]))
        comparison.append({
            "pack": row["pack"], "direction": row["direction"], "ensemble": row["subset"], "method": row["method"],
            "balanced_accuracy": row["balanced_accuracy"], "delta_vs_M0_common": round(delta, 6),
            "air_delta": round(float(rec[0] - rec0[0]), 6), "A5_delta": round(float(rec[5] - rec0[5]), 6),
            "A3_delta": round(float(rec[3] - rec0[3]), 6), "A6_delta": round(float(rec[6] - rec0[6]), 6),
        })
    write_csv(out / "m12_comparison_vs_M0.csv", comparison)
    # Go/no-go per ensemble/method.
    go = []
    for (ens, method), items in sorted(defaultdict(list, {k: [r for r in comparison if (r["ensemble"], r["method"]) == k] for k in set((r["ensemble"], r["method"]) for r in comparison)}).items()):
        mean_delta = float(np.mean([r["delta_vs_M0_common"] for r in items]))
        improved = sum(1 for r in items if r["delta_vs_M0_common"] > 0)
        go.append({
            "ensemble": ens, "method": method, "mean_delta_vs_M0": round(mean_delta, 6),
            "contexts_improved": improved, "n_contexts": len(items),
            "mean_air_delta": round(float(np.mean([r["air_delta"] for r in items])), 6),
            "mean_A5_delta": round(float(np.mean([r["A5_delta"] for r in items])), 6),
            "mean_A3_delta": round(float(np.mean([r["A3_delta"] for r in items])), 6),
            "go_criteria": "mean_delta>=.03 and >=6/8 improved and air/A5/A3 drops <=.05 and not driven by one Pack",
        })
    write_csv(out / "m12_go_no_go.csv", go)
    checks = {
        "seed": SEED,
        "m7_repeat": M7_REPEAT,
        "packs": list(PACKS),
        "directions": list(DIRECTIONS),
        "common_ids_by_context": {f"{k[0]}|{k[1]}": len(v) for k, v in context_ids.items()},
        "id_alignment": "sample_id intersection; M0/M10 full-cohort predictions restricted to M7 repeat-0 evaluation IDs; no array-index alignment",
        "m0_checkpoint_argmax_mismatches": m0_argmax_mismatches,
        "m0_probabilities": "seed42 p4 checkpoints, target inference only",
        "m10_probabilities": "R1/R2 LDA scores; final temperature fitted on complete source-date OOF only; no target labels",
        "m10_oof_coverage_by_context": m10_oof_coverage_by_ctx,
        "m10_nested_calibration_by_context": m10_nested_calibration_by_ctx,
        "m10_calibration_metric_caveat": (
            "source_oof_*_cal_apparent uses the same complete OOF scores to fit and assess the final target temperature; "
            "nested_source_oof_* is the separate outer-held-date estimate when estimable"
        ),
        "m7_probabilities": "UNAVAILABLE: source compact model checkpoints were not saved; M7 enters soft voting as one-hot pseudo-probability (uncalibrated diagnostic); hard voting uses classes",
        "global_weights": "NOT fitted: source-side OOF probabilities unavailable for M0/M7; retraining prohibited; equal weights only; no target-label tuning",
        "few_shot": "not included; no M6 training; strict zero-shot only",
        "target_labels": "scoring only; the hard-argmax selector oracle uses labels for analysis only and is not a bound for soft probability fusion",
        "oracle_scope": "hard_argmax_selector_only; label-aware selection among existing M0/M7/M10 argmax outputs",
        "sample_level_audit": {
            "file": "m12_sample_audit_LOCAL_ONLY.csv",
            "rows": len(sample_audit_rows),
            "scope": "local-only sample IDs, labels, predictions, and M0/M10 probabilities",
            "public_repository_policy": "DO_NOT_COMMIT_OR_PUBLISH",
        },
        "production_changed": False,
    }
    (out / "m12_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "schema": "m12_ensemble_v1.1",
        "experts": {"M0": "original mask-aware MLP checkpoint seed42; softmax probabilities", "M7": "compact shape+relative+mask MLP predictions; probabilities unavailable; one-hot fallback", "M10": "R1/R2 physics LDA shrinkage; source-OOF temperature-scaled probabilities"},
        "common_eval_ids": "M7 repeat-0 evaluation IDs (N-35 per context); M0/M10 restricted by sample_id",
        "methods": ["single", "hard voting", "soft voting equal weight"],
        "oracle_scope": "hard_argmax_selector_only; not an upper bound for probability fusion",
        "sample_audit": "m12_sample_audit_LOCAL_ONLY.csv; never publish sample-level IDs/labels/probabilities",
        "oof_contract": "source rows scored exactly once; fold dates must cover source dates; nested held-date calibration reported separately when estimable",
        "fusion_weights": "equal only; no target-label weights; source OOF weights not feasible for all experts without retraining",
        "seed": SEED, "m7_repeat": M7_REPEAT,
        "production_changed": False,
    }
    (out / "m12_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "summaries": len(summary),
        "checks": len(checks),
        "sample_audit_rows": len(sample_audit_rows),
        "sample_audit_file": "m12_sample_audit_LOCAL_ONLY.csv",
        "production_changed": False,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
