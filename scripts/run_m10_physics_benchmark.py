#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M10 physics-aware compact feature benchmark (research only).

Features: M10 signed log-resistance differentials relative to pre-purge
(analyte and post residual), compact amplitudes/areas/shapes/temperature/
hysteresis/channel interactions/masks. Classifiers: existing compact MLP,
L2 multinomial logistic, RBF-SVM (RFF approximation), shrinkage LDA, kNN.
Splits: same-sensor date-grouped OOF and strict paired same-date M0 transfer
(all 4 Packs x both sensors/directions), seeds 42/43/44. Standardization is fit
on training/source rows only; no target labels, no target calibration, no
evaluation-feature fitting, no feature selection/tuning.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.m7_features import (  # noqa: E402
    CompactConfig,
    apply_feature_stats,
    fit_feature_stats,
    predict_compact_model,
    train_compact_model,
)

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
MODELS = ("MLP_compact", "Linear_L2", "RBF_SVM_RFF", "LDA_shrinkage", "kNN")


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


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    matrix = np.zeros((7, 7), dtype=np.int64)
    for true, pred in zip(y_true.astype(int), y_pred.astype(int)):
        matrix[true, pred] += 1
    support = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(7, dtype=float), where=support > 0)
    return {
        "balanced_accuracy": float(recall.mean()),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": matrix.tolist(),
        "support": support.astype(int).tolist(),
    }


def _standardize(x_train: np.ndarray, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (x_train - mean) / std, (x_eval - mean) / std


def fit_predict_linear(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, seed: int) -> np.ndarray:
    xtr, xev = _standardize(x_train, x_eval)
    torch.manual_seed(seed)
    xtr_t = torch.tensor(xtr, dtype=torch.float32)
    ytr_t = torch.tensor(y_train, dtype=torch.long)
    xev_t = torch.tensor(xev, dtype=torch.float32)
    counts = np.bincount(y_train, minlength=7).astype(float)
    weights = np.where(counts > 0, len(y_train) / (7.0 * np.maximum(counts, 1.0)), 0.0)
    model = nn.Linear(xtr.shape[1], 7)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=0.01)
    for _ in range(400):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xtr_t), ytr_t, weight=torch.tensor(weights, dtype=torch.float32))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model(xev_t).argmax(dim=1).numpy()


def _rff_features(x_train: np.ndarray, x_eval: np.ndarray, *, dim: int = 256, gamma: float, seed: int):
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, math.sqrt(2.0 * gamma), size=(x_train.shape[1], dim)).astype(np.float32)
    bias = rng.uniform(0.0, 2.0 * math.pi, size=(dim,)).astype(np.float32)
    scale = math.sqrt(2.0 / dim)
    train = (np.cos(x_train @ weights + bias) * scale).astype(np.float32)
    evaluation = (np.cos(x_eval @ weights + bias) * scale).astype(np.float32)
    return train, evaluation


def fit_predict_rbf_svm(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, seed: int) -> np.ndarray:
    """RBF-SVM approximation: RFF map + one-vs-rest linear hinge-loss SVM."""
    xtr, xev = _standardize(x_train, x_eval)
    gamma = 1.0 / (2.0 * max(1, xtr.shape[1]))
    train_rff, eval_rff = _rff_features(xtr, xev, gamma=gamma, seed=seed)
    torch.manual_seed(seed)
    xtr_t = torch.tensor(train_rff, dtype=torch.float32)
    xev_t = torch.tensor(eval_rff, dtype=torch.float32)
    scores = torch.zeros(xev_t.shape[0], 7)
    for class_index in range(7):
        y_bin = np.where(y_train == class_index, 1.0, -1.0).astype(np.float32)
        pos = max(1.0, float((y_train == class_index).sum()))
        neg = max(1.0, float((y_train != class_index).sum()))
        sample_weight = torch.tensor(np.where(y_bin > 0, len(y_train) / (2.0 * pos), len(y_train) / (2.0 * neg)), dtype=torch.float32)
        linear = nn.Linear(xtr_t.shape[1], 1)
        optimizer = torch.optim.Adam(linear.parameters(), lr=0.05, weight_decay=0.001)
        y_t = torch.tensor(y_bin, dtype=torch.float32)
        for _ in range(300):
            optimizer.zero_grad(set_to_none=True)
            logits = linear(xtr_t).squeeze(1)
            loss = (sample_weight * F.relu(1.0 - y_t * logits)).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores[:, class_index] = linear(xev_t).squeeze(1)
    return scores.argmax(dim=1).numpy()


def fit_predict_lda(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, seed: int) -> np.ndarray:
    xtr, xev = _standardize(x_train, x_eval)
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
    diagonal = np.diag(np.diag(pooled))
    covariance = 0.8 * pooled + 0.2 * diagonal
    covariance += np.eye(d) * 1e-4
    inverse = np.linalg.inv(covariance)
    scores = xev @ inverse @ means.T - 0.5 * np.sum(means @ inverse * means, axis=1)
    return scores.argmax(axis=1)


def fit_predict_knn(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, seed: int) -> np.ndarray:
    xtr, xev = _standardize(x_train, x_eval)
    predictions = np.empty(xev.shape[0], dtype=int)
    train_norms = np.sum(xtr * xtr, axis=1)
    for start in range(0, xev.shape[0], 128):
        chunk = xev[start : start + 128]
        dist2 = np.sum(chunk * chunk, axis=1)[:, None] + train_norms[None, :] - 2.0 * chunk @ xtr.T
        dist2 = np.maximum(dist2, 0.0)
        k = min(5, xtr.shape[0])
        nearest = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
        nearest_dist = np.take_along_axis(dist2, nearest, axis=1)
        weights = 1.0 / (np.sqrt(nearest_dist) + 1e-6)
        scores = np.zeros((chunk.shape[0], 7), dtype=float)
        for row_index in range(chunk.shape[0]):
            for neighbor, weight in zip(nearest[row_index], weights[row_index]):
                scores[row_index, int(y_train[neighbor])] += weight
        predictions[start : start + 128] = scores.argmax(axis=1)
    return predictions


def fit_predict(model_name: str, x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, seed: int) -> np.ndarray:
    if model_name == "MLP_compact":
        mean, std = fit_feature_stats(torch.tensor(x_train, dtype=torch.float32))
        x_train_norm = apply_feature_stats(torch.tensor(x_train, dtype=torch.float32), mean, std)
        x_eval_norm = apply_feature_stats(torch.tensor(x_eval, dtype=torch.float32), mean, std)
        config = CompactConfig(epochs=30, batch_size=128, learning_rate=1e-3, weight_decay=1e-4, dropout=0.20, seed=seed)
        model = train_compact_model(x_train_norm, torch.tensor(y_train, dtype=torch.long), config=config, seed=seed)
        return predict_compact_model(model, x_eval_norm).numpy()
    if model_name == "Linear_L2":
        return fit_predict_linear(x_train, y_train, x_eval, seed)
    if model_name == "RBF_SVM_RFF":
        return fit_predict_rbf_svm(x_train, y_train, x_eval, seed)
    if model_name == "LDA_shrinkage":
        return fit_predict_lda(x_train, y_train, x_eval, seed)
    if model_name == "kNN":
        return fit_predict_knn(x_train, y_train, x_eval, seed)
    raise ValueError(f"Unknown model: {model_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-dir", default=str(PROJECT_ROOT / "data/processed/m10_physics_20261222"))
    parser.add_argument("--packs", nargs="+", default=list(PACKS))
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M10 benchmark output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    feature_dir = Path(args.feature_dir)
    data = {}
    for pack in args.packs:
        for sensor in SENSORS:
            payload = torch.load(feature_dir / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
            data[(pack, sensor)] = payload
    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in args.packs:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    same_rows, same_predictions, cross_rows, cross_predictions = [], [], [], []
    fold_checks, cross_checks = [], []
    for seed in args.seeds:
        for model_name in args.models:
            print(f"[M10] seed={seed} model={model_name}", flush=True)
            for pack in args.packs:
                test_dates = test_dates_by_pack[pack]
                for sensor in SENSORS:
                    payload = data[(pack, sensor)]
                    features = payload["features"].numpy().astype(np.float32)
                    labels = payload["labels"].numpy().astype(int)
                    dates = np.asarray(payload["dates"])
                    sample_ids = list(payload["sample_ids"])
                    oof = np.full(len(labels), -1, dtype=int)
                    for test_date in test_dates:
                        eval_mask = dates == test_date
                        train_mask = ~eval_mask
                        train_ids = {sample_ids[i] for i in np.where(train_mask)[0]}
                        eval_ids = {sample_ids[i] for i in np.where(eval_mask)[0]}
                        if train_ids & eval_ids:
                            raise AssertionError("Same-sensor fold sample-ID leakage.")
                        fold_checks.append({
                            "pack": pack, "sensor": sensor, "seed": seed, "model": model_name,
                            "test_date": test_date, "n_train": int(train_mask.sum()), "n_eval": int(eval_mask.sum()),
                            "sample_id_overlap": len(train_ids & eval_ids),
                        })
                        pred = fit_predict(model_name, features[train_mask], labels[train_mask], features[eval_mask], seed + int(pack.split("_")[1]) * 100 + (0 if sensor == "A" else 10))
                        oof[eval_mask] = pred
                    if (oof < 0).any():
                        raise AssertionError("Unpredicted same-sensor rows.")
                    metric = metrics(labels, oof)
                    same_rows.append({
                        "pack": pack, "sensor": sensor, "seed": seed, "model": model_name,
                        "n": len(labels), "balanced_accuracy": round(metric["balanced_accuracy"], 6),
                        "per_class_recall": json.dumps([round(v, 6) for v in metric["per_class_recall"]]),
                        "confusion_matrix": json.dumps(metric["confusion_matrix"]),
                        "support": json.dumps(metric["support"]),
                    })
                    for sample_id, true_label, pred_label in zip(sample_ids, labels, oof):
                        same_predictions.append({
                            "pack": pack, "sensor": sensor, "seed": seed, "model": model_name,
                            "sample_id": sample_id, "true_class": CLASSES[int(true_label)],
                            "predicted_class": CLASSES[int(pred_label)],
                        })
            for pack in args.packs:
                for direction in DIRECTIONS:
                    source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
                    source = data[(pack, source_sensor)]
                    target = data[(pack, target_sensor)]
                    if list(source["sample_ids"]) != list(target["sample_ids"]):
                        raise AssertionError("Source/target sample order mismatch.")
                    x_train = source["features"].numpy().astype(np.float32)
                    y_train = source["labels"].numpy().astype(int)
                    x_eval = target["features"].numpy().astype(np.float32)
                    y_eval = target["labels"].numpy().astype(int)
                    pred = fit_predict(model_name, x_train, y_train, x_eval, seed + int(pack.split("_")[1]) * 100 + (0 if direction == "A_to_B" else 10))
                    metric = metrics(y_eval, pred)
                    cross_rows.append({
                        "pack": pack, "direction": direction, "seed": seed, "model": model_name,
                        "n_train": len(y_train), "n_eval": len(y_eval),
                        "balanced_accuracy": round(metric["balanced_accuracy"], 6),
                        "per_class_recall": json.dumps([round(v, 6) for v in metric["per_class_recall"]]),
                        "confusion_matrix": json.dumps(metric["confusion_matrix"]),
                        "support": json.dumps(metric["support"]),
                    })
                    cross_checks.append({
                        "pack": pack, "direction": direction, "seed": seed, "model": model_name,
                        "n_train": len(y_train), "n_eval": len(y_eval),
                        "paired_sample_id_overlap_train_eval": len(set(source["sample_ids"]) & set(target["sample_ids"])),
                        "target_labels_used_in_training": False,
                        "target_calibration_used": False,
                        "target_features_used_in_fit": False,
                    })
                    for sample_id, true_label, pred_label in zip(target["sample_ids"], y_eval, pred):
                        cross_predictions.append({
                            "pack": pack, "direction": direction, "seed": seed, "model": model_name,
                            "sample_id": sample_id, "true_class": CLASSES[int(true_label)],
                            "predicted_class": CLASSES[int(pred_label)],
                        })

    write_csv(out / "m10_same_sensor_metrics.csv", same_rows)
    write_csv(out / "m10_cross_sensor_metrics.csv", cross_rows)
    write_csv(out / "m10_same_sensor_oof_predictions.csv", same_predictions)
    write_csv(out / "m10_cross_sensor_predictions.csv", cross_predictions)
    write_csv(out / "m10_same_sensor_fold_checks.csv", fold_checks)
    write_csv(out / "m10_cross_sensor_checks.csv", cross_checks)

    # Summaries across seeds; same-sensor mean over 8 Pack/sensor contexts; cross mean over 8 Pack/direction contexts.
    def summarize(rows, keys):
        grouped = defaultdict(list)
        for row in rows:
            grouped[tuple(row[key] for key in keys)].append(row)
        output = []
        for key, items in sorted(grouped.items()):
            bacc = [float(r["balanced_accuracy"]) for r in items]
            recalls = [json.loads(r["per_class_recall"]) for r in items]
            output.append({
                **{k: v for k, v in zip(keys, key)},
                "n_runs": len(items),
                "mean_bacc": round(float(np.mean(bacc)), 6),
                "sd_bacc": round(float(np.std(bacc, ddof=1)) if len(bacc) > 1 else 0.0, 6),
                "mean_per_class_recall": json.dumps([round(float(np.mean([recall[i] for recall in recalls])), 6) for i in range(7)]),
            })
        return output
    same_summary = summarize(same_rows, ("pack", "sensor", "model"))
    cross_summary = summarize(cross_rows, ("pack", "direction", "model"))
    write_csv(out / "m10_same_sensor_summary.csv", same_summary)
    write_csv(out / "m10_cross_sensor_summary.csv", cross_summary)
    overall = []
    for model_name in args.models:
        same = [r for r in same_summary if r["model"] == model_name]
        cross = [r for r in cross_summary if r["model"] == model_name]
        paired = [r for r in cross_rows if r["model"] == model_name]
        # Mean over all runs (paired same-date transfer) and over Pack/sensor contexts.
        overall.append({
            "model": model_name,
            "same_sensor_mean_bacc": round(float(np.mean([float(r["mean_bacc"]) for r in same])), 6),
            "same_sensor_sd_contexts": round(float(np.std([float(r["mean_bacc"]) for r in same], ddof=1)) if len(same) > 1 else 0.0, 6),
            "cross_sensor_mean_bacc": round(float(np.mean([float(r["mean_bacc"]) for r in cross])), 6),
            "cross_sensor_sd_contexts": round(float(np.std([float(r["mean_bacc"]) for r in cross], ddof=1)) if len(cross) > 1 else 0.0, 6),
            "cross_sensor_pooled_mean": round(float(np.mean([float(r["balanced_accuracy"]) for r in paired])), 6),
        })
    write_csv(out / "m10_overall.csv", overall)
    metadata = {
        "schema": "m10_physics_benchmark_v1",
        "feature_dir": str(feature_dir),
        "feature_dim": int(next(iter(data.values()))["features"].shape[1]),
        "models": list(args.models),
        "seeds": list(args.seeds),
        "same_sensor_protocol": "existing source-CV leave-one-date-out; all 4 Packs x both sensors; M0 vs M10 separate from transfer",
        "cross_sensor_protocol": "strict paired same-date M0: source sensor train -> target sensor eval; target labels scoring only; no calibration",
        "references": {"M7_same_sensor_mean": 0.4705, "M7_strict_M0_mean": 0.2067, "P7_M0_MLP_mean": 0.2553},
        "standardization": "fit on training rows only",
        "feature_selection_or_tuning": "none; fixed features/models; no evaluation-label tuning",
        "sklearn_available": False,
        "tree_baseline": "ExtraTrees not run: sklearn not installed; kNN used as compact tabular baseline; RBF-SVM via RFF approximation",
        "bme688": "not included; no BME fields in phase caches; optional ablation not run; never mandatory",
        "production_changed": False,
    }
    (out / "m10_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checks = {
        "same_sensor_fold_sample_id_overlap_total": sum(int(r["sample_id_overlap"]) for r in fold_checks),
        "cross_sensor_target_labels_in_training": False,
        "cross_sensor_target_calibration_used": False,
        "cross_sensor_target_features_in_fit": False,
        "paired_sample_id_overlap_note": "same paired IDs across source/target are the official Q3 protocol; they are not target calibration",
        "same_sensor_runs": len(same_rows),
        "cross_sensor_runs": len(cross_rows),
        "production_changed": False,
    }
    (out / "m10_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "overall": overall}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
