#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M7: same-sensor date-grouped validation of compact engineered representation.

Builds shape/relative/mask groups from existing cache X/M only; trains a fixed
small PyTorch MLP on source-sensor train dates and evaluates held-out dates.
Group-disjoint folds follow the existing date fold assignments; no sample-ID
overlap; no target labels; no production change.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import load_sensor_feature_record, read_feature_manifest  # noqa: E402
from src.torch_native.m7_features import (  # noqa: E402
    CompactConfig,
    apply_feature_stats,
    extract_m7_features,
    fit_feature_stats,
    predict_compact_model,
    train_compact_model,
)

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
VARIANTS = ("shape", "relative", "mask", "all")
CACHE_ROOT = PROJECT_ROOT / "data" / "processed"
FEATURE_CACHE_DIR = CACHE_ROOT / "m7_engineered_20261221"
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float32)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metrics(pairs: list[tuple[str, str]]) -> dict:
    matrix = np.zeros((7, 7), dtype=np.int64)
    for true_label, predicted_label in pairs:
        matrix[CLASS_NAMES.index(true_label), CLASS_NAMES.index(predicted_label)] += 1
    support = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(7), where=support > 0)
    return {
        "pooled_ba": float(recall.mean()),
        "recall": recall,
        "matrix": matrix,
        "support": support,
    }


def build_pack_sensor_features(pack: str, sensor: str, force: bool = False) -> dict:
    cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
    feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
    target = FEATURE_CACHE_DIR / f"{pack}_{sensor}.pt"
    if target.is_file() and not force:
        return torch.load(target, map_location="cpu", weights_only=False)
    features_list = []
    masks_list = []
    ids = []
    labels = []
    dates = []
    for row in feature_rows:
        if row["status"] != "ok":
            continue
        x, m = load_sensor_feature_record(cache_dir, row, sensor)
        features_list.append(x)
        masks_list.append(m)
        ids.append(row["sample_id"])
        labels.append(CLASS_NAMES.index(row["class_label"].split("::", 1)[1]))
        dates.append(row["measurement_date"])
    features = torch.stack(features_list, dim=0).float()
    masks = torch.stack(masks_list, dim=0).bool()
    groups = extract_m7_features(features, masks, GRID)
    payload = {
        "pack": pack,
        "sensor": sensor,
        "sample_ids": ids,
        "labels": torch.tensor(labels, dtype=torch.long),
        "dates": dates,
        "groups": {name: tensor.cpu() for name, tensor in groups.items()},
    }
    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    print(f"[features] {pack}/{sensor}: n={len(ids)} dims={ {k: int(v.shape[1]) for k, v in groups.items()} }", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    config = CompactConfig(epochs=args.epochs, seed=42)

    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack: dict[str, list[str]] = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in PACKS:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    oof_predictions: list[dict] = []
    metric_rows: list[dict] = []
    recall_rows: list[dict] = []
    confusion_rows: list[dict] = []
    check_rows: list[dict] = []
    fields = ("pack", "sensor", "model", "fold_id", "test_date", "variant", "sample_id",
              "true_class", "predicted_class")
    for pack in PACKS:
        for sensor in SENSORS:
            data = build_pack_sensor_features(pack, sensor, force=args.force_features)
            ids = data["sample_ids"]
            labels = data["labels"].numpy()
            dates = np.asarray(data["dates"])
            index_by_id = {sample_id: i for i, sample_id in enumerate(ids)}
            test_dates = [date for date in test_dates_by_pack[pack] if bool((dates == date).any())]
            if not test_dates:
                raise ValueError(f"No fold test dates available for {pack}/{sensor}.")
            for test_date in test_dates:
                eval_mask = dates == test_date
                train_mask = ~eval_mask
                eval_idx = np.where(eval_mask)[0]
                train_idx = np.where(train_mask)[0]
                if len(eval_idx) == 0 or len(train_idx) == 0:
                    raise ValueError(f"Empty train/eval for {pack}/{sensor}/{test_date}.")
                train_eval_overlap = set(ids[i] for i in train_idx) & set(ids[i] for i in eval_idx)
                if train_eval_overlap:
                    raise AssertionError("Sample-ID leakage in M7 date fold.")
                check_rows.append({
                    "pack": pack, "sensor": sensor, "fold_id": f"{pack}_leave_date_{test_date}",
                    "test_date": test_date, "n_train": int(len(train_idx)), "n_eval": int(len(eval_idx)),
                    "sample_id_overlap": len(train_eval_overlap),
                    "train_dates": ";".join(sorted(set(dates[train_idx]))),
                })
                train_ids_tensor = torch.tensor(train_idx, dtype=torch.long)
                eval_ids_tensor = torch.tensor(eval_idx, dtype=torch.long)
                for variant in VARIANTS:
                    x_all = data["groups"][variant]
                    train_x = x_all.index_select(0, train_ids_tensor)
                    eval_x = x_all.index_select(0, eval_ids_tensor)
                    mean, std = fit_feature_stats(train_x)
                    train_x_norm = apply_feature_stats(train_x, mean, std)
                    eval_x_norm = apply_feature_stats(eval_x, mean, std)
                    train_y = data["labels"].index_select(0, train_ids_tensor)
                    model = train_compact_model(
                        train_x_norm, train_y, config=config,
                        seed=42 + PACKS.index(pack) * 100 + SENSORS.index(sensor) * 10,
                    )
                    predicted = predict_compact_model(model, eval_x_norm)
                    pairs = [
                        (CLASS_NAMES[int(labels[i])], CLASS_NAMES[int(p)])
                        for i, p in zip(eval_idx.tolist(), predicted.tolist())
                    ]
                    fold_result = metrics(pairs)
                    fold_id = f"{pack}_leave_date_{test_date}"
                    for (true_label, predicted_label), i in zip(pairs, eval_idx.tolist()):
                        oof_predictions.append({
                            "pack": pack, "sensor": sensor, "model": "m7_compact_mlp",
                            "fold_id": fold_id, "test_date": test_date, "variant": variant,
                            "sample_id": ids[i], "true_class": true_label,
                            "predicted_class": predicted_label,
                        })
                    metric_rows.append({
                        "pack": pack, "sensor": sensor, "variant": variant, "fold_id": fold_id,
                        "test_date": test_date, "n_train": int(len(train_idx)),
                        "n_eval": int(len(eval_idx)), "balanced_accuracy": round(fold_result["pooled_ba"], 6),
                    })

    # Aggregate OOF predictions per pack/sensor/variant.
    grouped = defaultdict(list)
    for row in oof_predictions:
        grouped[(row["pack"], row["sensor"], row["variant"])].append(
            (row["true_class"], row["predicted_class"])
        )
    fold_ba = defaultdict(list)
    for row in metric_rows:
        fold_ba[(row["pack"], row["sensor"], row["variant"])].append(float(row["balanced_accuracy"]))
    for (pack, sensor, variant), pairs in sorted(grouped.items()):
        result = metrics(pairs)
        conf = result["matrix"]
        confusion_rows.append({
            "pack": pack, "sensor": sensor, "variant": variant,
            "model": "m7_compact_mlp", "n": len(pairs),
            "pooled_oof_BA": round(result["pooled_ba"], 6),
            "fold_mean_BA": round(float(np.mean(fold_ba[(pack, sensor, variant)])), 6),
            "fold_sd_BA": round(float(np.std(fold_ba[(pack, sensor, variant)])), 6),
            "per_class_recall": json.dumps([round(float(x), 6) for x in result["recall"]]),
            "confusion_matrix": json.dumps(conf.tolist()),
        })
        for class_index, class_name in enumerate(CLASS_NAMES):
            recall_rows.append({
                "pack": pack, "sensor": sensor, "variant": variant, "class": class_name,
                "recall": round(float(result["recall"][class_index]), 6),
                "support": int(result["support"][class_index]),
            })

    # Aggregate variant summary vs Stage-1 same-sensor baseline.
    baseline = {}
    baseline_path = PROJECT_ROOT / "reports/m6_supervised_fewshot_20261221/ceiling/same_sensor_metrics.csv"
    if baseline_path.is_file():
        for row in read_csv(baseline_path):
            baseline[(row["pack"], row["sensor"], row["model"])] = row
    summary_rows = []
    for variant in VARIANTS:
        rows = [r for r in confusion_rows if r["variant"] == variant]
        pack4 = [r for r in rows if r["pack"] == "Pack_4"]
        recalls = np.array([json.loads(r["per_class_recall"]) for r in rows], dtype=float)
        summary_rows.append({
            "variant": variant,
            "n_pack_sensor": len(rows),
            "mean_pooled_oof_BA": round(float(np.mean([float(r["pooled_oof_BA"]) for r in rows])), 6),
            "pack4_mean_pooled_oof_BA": round(float(np.mean([float(r["pooled_oof_BA"]) for r in pack4])), 6),
            "analyte5_mean_recall": round(float(recalls[:, CLASS_NAMES.index("Analyte_5")].mean()), 6),
            "air_mean_recall": round(float(recalls[:, CLASS_NAMES.index("air")].mean()), 6),
            "best_pack_sensor_BA": round(float(max(float(r["pooled_oof_BA"]) for r in rows)), 6),
        })
    if baseline:
        mlp = [v for k, v in baseline.items() if k[2] == "mask_aware_mlp_7000_128_64_7_gelu"]
        cnn = [v for k, v in baseline.items() if k[2] == "cnn1d_70_32_16_7_gelu"]
        print(json.dumps({
            "baseline_mlp_mean": round(float(np.mean([float(r["pooled_oof_BA"]) for r in mlp])), 6),
            "baseline_cnn_mean": round(float(np.mean([float(r["pooled_oof_BA"]) for r in cnn])), 6),
            "baseline_mlp_pack4": round(float(np.mean([float(r["pooled_oof_BA"]) for r in mlp if r["pack"] == "Pack_4"])), 6),
        }, ensure_ascii=False))

    write_csv(out / "m7_same_sensor_metrics.csv", metric_rows)
    write_csv(out / "m7_same_sensor_oof_predictions.csv", oof_predictions)
    write_csv(out / "m7_same_sensor_per_class_recall.csv", recall_rows)
    write_csv(out / "m7_same_sensor_confusion_matrices.csv", confusion_rows)
    write_csv(out / "m7_same_sensor_summary.csv", summary_rows)
    write_csv(out / "m7_same_sensor_fold_checks.csv", check_rows)
    (out / "m7_same_sensor_metadata.json").write_text(
        json.dumps({
            "schema": "m7_same_sensor_v1",
            "description": "same-sensor leave-one-date-out validation of compact engineered representation",
            "packs": list(PACKS), "sensors": list(SENSORS), "variants": list(VARIANTS),
            "feature_groups": {"shape": 96, "relative": 86, "mask": 68, "all": 250},
            "model": "CompactMLP d-128-64-7 GELU dropout 0.2; 30 epochs; batch 128; Adam lr 1e-3",
            "fold_source": "existing reports/competition_transfer_7class/fold_assignments.csv test dates",
            "cohort": "paired feature_manifest rows per Pack/sensor",
            "target_labels_used": False,
            "no_production_change": True,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "metric_rows": len(metric_rows), "summary_rows": len(summary_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
