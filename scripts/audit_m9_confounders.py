#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Priority-1 read-only confounder/leakage audit (M9 audit).

Checks (no production/preprocessing/M0-M8 changes; no new model sweep):
  1. metadata-only / baseline / temperature predictability under date-grouped
     folds (single fixed logistic diagnostic; chance = 1/7);
  2. exact and metadata-normalized content duplicates across raw CSV files;
  3. paired A/B integrity and split assignments;
  4. temporal-holdout coverage of existing protocols.

Raw CSV scan reads each paired file once (full hash, sensor-content hash,
temperature statistics, purge-phase baseline statistics, within-file repeats).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
CLASS_NAMES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
ACTIVE = ("R1", "R2", "R11", "R12")
ADC_MIN, ADC_MAX = 1.0, 10_400_000.0
CHANCE = 1.0 / 7.0
FEATURE_SETS = (
    "date",
    "order",
    "batch_session",
    "metadata_all",
    "temperature",
    "baseline",
    "baseline_temperature",
    "all_confounders",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _phase(label: str) -> str | None:
    if not label:
        return None
    token = label.split(",", 1)[0].split("[", 1)[0].strip().lower()
    if "продув" in token:
        return "purge"
    if "аналит" in token:
        return "analyte"
    if "воздух" in token:
        return "air"
    return None


def _float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def scan_one(task: tuple[str, str, str, str, str, str]) -> dict:
    """Read one raw CSV; return hashes and baseline/temperature features."""
    pack, sensor, sample_id, class_name, date, raw_path = task
    path = Path(raw_path)
    row = {"pack": pack, "sensor": sensor, "sample_id": sample_id, "class": class_name,
           "date": date, "raw_path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return row
    raw_bytes = path.read_bytes()
    row["full_hash"] = hashlib.sha256(raw_bytes).hexdigest()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, [])
        idx = {name: headers.index(name) for name in headers}
        r_cols = [idx[f"R{i}"] for i in range(1, 18)]
        t0_col = idx.get("Chip_T0_C")
        t1_col = idx.get("Chip_T1_C")
        label_col = idx.get("UserLabel")
        ts_col = idx.get("Timestamp")
        active_cols = {name: idx[name] for name in ACTIVE}
        full_rows = Counter()
        sensor_hash = hashlib.sha256()
        gas_hash = hashlib.sha256()
        rows = 0
        purge_rows = 0
        analyte_rows = 0
        air_rows = 0
        t1_values: list[float] = []
        t0_values: list[float] = []
        stage_temp: dict[str, list[float]] = defaultdict(list)
        purge_g: dict[str, list[float]] = {name: [] for name in ACTIVE}
        purge_temp: list[float] = []
        timestamps: list[float] = []
        previous_phase = None
        for values in reader:
            rows += 1
            numeric = [values[i].strip() if i < len(values) else "" for i in r_cols]
            t0 = _float(values[t0_col]) if t0_col is not None else None
            t1 = _float(values[t1_col]) if t1_col is not None else None
            full_rows[tuple(numeric + [values[t0_col] if t0_col is not None else "", values[t1_col] if t1_col is not None else ""])] += 1
            sensor_hash.update(("|".join(numeric + [values[t0_col] if t0_col is not None else "", values[t1_col] if t1_col is not None else ""]) + "\n").encode("utf-8"))
            gas_hash.update(("|".join(numeric) + "\n").encode("utf-8"))
            if t1 is not None:
                t1_values.append(t1)
            if t0 is not None:
                t0_values.append(t0)
            if ts_col is not None:
                parsed_ts = _float(values[ts_col])
                if parsed_ts is not None:
                    timestamps.append(parsed_ts)
            label = values[label_col] if label_col is not None and label_col < len(values) else ""
            phase = _phase(label or "")
            if phase:
                if phase == "purge":
                    purge_rows += 1
                elif phase == "analyte":
                    analyte_rows += 1
                elif phase == "air":
                    air_rows += 1
                if t1 is not None:
                    stage_temp[phase].append(t1)
                if phase == "purge":
                    for name in ACTIVE:
                        rv = _float(values[active_cols[name]])
                        if rv is not None and ADC_MIN <= rv <= ADC_MAX:
                            purge_g[name].append(1.0 / rv)
                    if t1 is not None:
                        purge_temp.append(t1)
        row.update({
            "rows": rows,
            "purge_rows": purge_rows,
            "analyte_rows": analyte_rows,
            "air_rows": air_rows,
            "n_phases": len(stage_temp),
            "duplicate_sensor_rows_within_file": int(sum(count - 1 for count in full_rows.values() if count > 1)),
            "sensor_hash": sensor_hash.hexdigest(),
            "gas_hash": gas_hash.hexdigest(),
            "duration_sec": (max(timestamps) - min(timestamps)) / 1000.0 if len(timestamps) > 1 and max(timestamps) > 1e9 else (max(timestamps) - min(timestamps) if len(timestamps) > 1 else None),
        })
        # duration: Timestamp units vary; use raw span only if plausible; otherwise count rows.
        if row["duration_sec"] is not None and not (0.0 < row["duration_sec"] < 1e6):
            row["duration_sec"] = None
        def stats(values):
            if not values:
                return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
            arr = np.asarray(values, dtype=np.float64)
            return {"mean": float(arr.mean()), "std": float(arr.std()), "min": float(arr.min()), "max": float(arr.max())}
        for name in ACTIVE:
            g = purge_g[name]
            st = stats(g)
            row[f"purge_{name}_mean"] = st["mean"]
            row[f"purge_{name}_std"] = st["std"]
            row[f"purge_{name}_min"] = st["min"]
            row[f"purge_{name}_max"] = st["max"]
            if len(g) >= 2:
                half = len(g) // 2
                row[f"purge_{name}_drift"] = float(np.mean(g[half:]) - np.mean(g[:half]))
            else:
                row[f"purge_{name}_drift"] = 0.0
        for prefix, values in (("t1", t1_values), ("t0", t0_values), ("purge", purge_temp),
                               ("analyte", stage_temp.get("analyte", [])), ("air", stage_temp.get("air", []))):
            st = stats(values)
            row[f"{prefix}_mean"] = st["mean"]
            row[f"{prefix}_std"] = st["std"]
            row[f"{prefix}_min"] = st["min"]
            row[f"{prefix}_max"] = st["max"]
        row["t1_start"] = float(t1_values[0]) if t1_values else 0.0
        row["t1_end"] = float(t1_values[-1]) if t1_values else 0.0
        row["t1_range"] = float(max(t1_values) - min(t1_values)) if t1_values else 0.0
    return row


def _one_hot(label: str) -> list[float]:
    return [1.0 if label == name else 0.0 for name in CLASS_NAMES]


def build_sample_table(pack: str, manifest_rows: dict[str, dict], raw_rows: dict[tuple[str, str], dict], sensor: str):
    """One row per paired sample for a given Pack/sensor; metadata + raw-derived features."""
    items = []
    for sample_id, m in manifest_rows.items():
        raw = raw_rows[(sample_id, sensor)]
        items.append((sample_id, m, raw))
    # Within-date order from measurement_time only (not sample_id / class).
    by_date: dict[str, list] = defaultdict(list)
    for sample_id, m, raw in items:
        by_date[m["measurement_date"]].append((sample_id, m, raw))
    for date, rows in by_date.items():
        rows.sort(key=lambda item: (item[1].get("measurement_time", ""), item[1].get("measurement_time", "")))
        for rank, (sample_id, m, raw) in enumerate(rows):
            m["_order_rank"] = rank
            m["_order_count"] = len(rows)
    date0 = datetime(2026, 10, 1)
    X: list[dict[str, float]] = []
    y: list[int] = []
    dates: list[str] = []
    out_rows = []
    for sample_id, m, raw in items:
        d = datetime.fromisoformat(m["measurement_date"])
        time_parts = m.get("measurement_time", "00:00:00").split(":")
        time_sec = int(time_parts[0]) * 3600 + int(time_parts[1]) * 60 + int(time_parts[2]) if len(time_parts) == 3 else 0.0
        flags = m.get("quality_flags", "")
        feats: dict[str, float] = {
            "date_ordinal": float((d - date0).days),
            "day_of_week": float(d.weekday()),
            "time_sec": float(time_sec),
            "order_rank": float(m["_order_rank"]),
            "order_frac": float(m["_order_rank"]) / max(1.0, float(m["_order_count"] - 1)),
            "rows": float(m.get(f"rows_{sensor}") or 0),
            "coverage_pct": float(m.get(f"coverage_{sensor}_pct") or 0),
            "matched_rows": float(m.get("matched_rows_1to1") or 0),
            "phase_equal_pct": float(m.get("phase_equal_pct") or 0),
            "cycle_equal_pct": float(m.get("cycle_equal_pct") or 0),
            "row_delta_p50": float(m.get("row_delta_abs_p50_sec") or 0),
            "row_delta_p95": float(m.get("row_delta_abs_p95_sec") or 0),
            "row_delta_max": float(m.get("row_delta_abs_max_sec") or 0),
            "flag_phase": float("phase_agreement_below_threshold" in flags),
            "flag_coverage": float("coverage_below_threshold" in flags),
            "flag_cycle": float("cycle_agreement_below_threshold" in flags),
            "exp_numeric": float("".join(ch for ch in m.get(f"exp_{sensor}", "") if ch.isdigit()) or 0),
            "raw_rows": float(raw.get("rows", 0) or 0),
            "purge_rows": float(raw.get("purge_rows", 0) or 0),
            "analyte_rows": float(raw.get("analyte_rows", 0) or 0),
            "air_rows": float(raw.get("air_rows", 0) or 0),
            "duration_sec": float(raw.get("duration_sec") or 0),
            "t1_range": float(raw.get("t1_range") or 0),
        }
        for prefix in ("t1", "t0", "purge", "analyte", "air"):
            for stat in ("mean", "std", "min", "max"):
                key = f"{prefix}_{stat}"
                feats[key] = float(raw.get(key, 0.0) or 0.0)
        for name in ACTIVE:
            for suffix in ("mean", "std", "min", "max", "drift"):
                key = f"purge_{name}_{suffix}"
                feats[key] = float(raw.get(key, 0.0) or 0.0)
        feats["t1_start"] = float(raw.get("t1_start", 0.0) or 0.0)
        feats["t1_end"] = float(raw.get("t1_end", 0.0) or 0.0)
        X.append(feats)
        y.append(CLASS_NAMES.index(m["class_label"].split("::", 1)[1]))
        dates.append(m["measurement_date"])
    return X, np.asarray(y, dtype=np.int64), dates


def feature_columns(feats: dict[str, float], name: str) -> list[float]:
    date_cols = ["date_ordinal", "day_of_week", "time_sec"]
    order_cols = ["order_rank", "order_frac", "time_sec"]
    batch_cols = [
        "rows", "coverage_pct", "matched_rows", "phase_equal_pct", "cycle_equal_pct",
        "row_delta_p50", "row_delta_p95", "row_delta_max", "flag_phase", "flag_coverage",
        "flag_cycle", "exp_numeric",
    ]
    temp_cols = ["raw_rows", "duration_sec", "t1_range"] + [
        f"{prefix}_{stat}" for prefix in ("t1", "t0", "purge", "analyte", "air")
        for stat in ("mean", "std", "min", "max")
    ] + ["t1_start", "t1_end"]
    baseline_cols = [f"purge_{name}_{suffix}" for name in ACTIVE for suffix in ("mean", "std", "min", "max", "drift")]
    if name == "date":
        cols = date_cols
    elif name == "order":
        cols = order_cols
    elif name == "batch_session":
        cols = batch_cols
    elif name == "metadata_all":
        cols = date_cols + [c for c in order_cols if c not in date_cols] + batch_cols
    elif name == "temperature":
        cols = temp_cols
    elif name == "baseline":
        cols = baseline_cols
    elif name == "baseline_temperature":
        cols = baseline_cols + temp_cols
    elif name == "all_confounders":
        cols = date_cols + [c for c in order_cols if c not in date_cols] + batch_cols + baseline_cols + temp_cols
    else:
        raise ValueError(name)
    return [float(feats.get(col, 0.0)) for col in cols]


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Fixed diagnostic multinomial logistic regression (torch, no tuning)."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    xtr = (x_train - mean) / std
    xev = (x_eval - mean) / std
    class_counts = np.bincount(y_train, minlength=7).astype(np.float64)
    weights = np.where(class_counts > 0, len(y_train) / (7.0 * np.maximum(class_counts, 1)), 0.0)
    weight_t = torch.tensor(weights, dtype=torch.float32)
    torch.manual_seed(42)
    xtr_t = torch.tensor(xtr, dtype=torch.float32)
    ytr_t = torch.tensor(y_train, dtype=torch.long)
    xev_t = torch.tensor(xev, dtype=torch.float32)
    linear = torch.nn.Linear(xtr.shape[1], 7)
    optimizer = torch.optim.Adam(linear.parameters(), lr=0.05, weight_decay=0.01)
    for _epoch in range(300):
        optimizer.zero_grad(set_to_none=True)
        logits = linear(xtr_t)
        loss = torch.nn.functional.cross_entropy(logits, ytr_t, weight=weight_t)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return linear(xev_t).argmax(dim=1).cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit output: {out}")
    out.mkdir(parents=True)
    data_root = Path(args.data_root)
    manifest = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    manifest_by_id = {row["sample_id"]: row for row in manifest}

    # Paired eligible cohort: same sample IDs used by Stage-1/M6/M7/M8.
    paired_ids: dict[str, list[str]] = {}
    for pack in PACKS:
        rows = read_csv(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220/feature_manifest.csv")
        paired_ids[pack] = [row["sample_id"] for row in rows]
    tasks = []
    for pack in PACKS:
        for sensor in SENSORS:
            for sample_id in paired_ids[pack]:
                m = manifest_by_id[sample_id]
                raw_path = data_root / m[f"file_{sensor}"].replace("\\", "/")
                tasks.append((pack, sensor, sample_id, m["class_label"].split("::", 1)[1], m["measurement_date"], str(raw_path)))
    print(f"[audit] scanning {len(tasks)} raw files with {args.workers} workers", flush=True)
    raw_rows: dict[tuple[str, str], dict] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for index, result in enumerate(pool.map(scan_one, tasks, chunksize=16), start=1):
            raw_rows[(result["sample_id"], result["sensor"])] = result
            if index % 500 == 0 or index == len(tasks):
                print(f"[audit] scanned {index}/{len(tasks)}", flush=True)
    write_csv(out / "raw_scan.csv", [raw_rows[key] for key in sorted(raw_rows)])

    # Metadata/baseline/temperature predictability under date-grouped folds.
    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack: dict[str, list[str]] = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in PACKS:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    predict_rows, summary_rows, fold_checks = [], [], []
    for pack in PACKS:
        manifest_pack = {sample_id: manifest_by_id[sample_id] for sample_id in paired_ids[pack]}
        for sensor in SENSORS:
            feats, labels, dates = build_sample_table(pack, manifest_pack, raw_rows, sensor)
            dates_arr = np.asarray(dates)
            test_dates = [date for date in test_dates_by_pack[pack] if bool((dates_arr == date).any())]
            for feature_set in FEATURE_SETS:
                x = np.asarray([feature_columns(f, feature_set) for f in feats], dtype=np.float64)
                oof_pred = np.full(len(labels), -1, dtype=np.int64)
                fold_ba = []
                for test_date in test_dates:
                    eval_mask = dates_arr == test_date
                    train_mask = ~eval_mask
                    train_ids = set(paired_ids[pack][i] for i in np.where(train_mask)[0])
                    eval_ids = set(paired_ids[pack][i] for i in np.where(eval_mask)[0])
                    if train_ids & eval_ids:
                        raise AssertionError("Sample-ID leakage in M9 date fold.")
                    fold_checks.append({
                        "pack": pack, "sensor": sensor, "test_date": test_date,
                        "n_train": int(train_mask.sum()), "n_eval": int(eval_mask.sum()),
                        "sample_id_overlap": len(train_ids & eval_ids),
                    })
                    predictions = fit_logistic(x[train_mask], labels[train_mask], x[eval_mask])
                    oof_pred[eval_mask] = predictions
                    support = np.bincount(labels[eval_mask], minlength=7)
                    correct = np.bincount(labels[eval_mask][labels[eval_mask] == predictions], minlength=7)
                    recalls = np.divide(correct, support, out=np.zeros(7), where=support > 0)
                    fold_ba.append(float(recalls.mean()))
                    predict_rows.append({
                        "pack": pack, "sensor": sensor, "feature_set": feature_set,
                        "test_date": test_date, "n_train": int(train_mask.sum()),
                        "n_eval": int(eval_mask.sum()),
                        "balanced_accuracy": round(float(recalls.mean()), 6),
                    })
                if (oof_pred < 0).any():
                    raise AssertionError("Unpredicted OOF rows in M9 audit.")
                matrix = np.zeros((7, 7), dtype=np.int64)
                for true_label, pred in zip(labels, oof_pred):
                    matrix[true_label, pred] += 1
                support = matrix.sum(axis=1)
                recall = np.divide(np.diag(matrix), support, out=np.zeros(7), where=support > 0)
                summary_rows.append({
                    "pack": pack, "sensor": sensor, "feature_set": feature_set,
                    "n_samples": len(labels), "n_features": int(x.shape[1]),
                    "n_folds": len(fold_ba), "mean_fold_BA": round(float(np.mean(fold_ba)), 6),
                    "fold_sd_BA": round(float(np.std(fold_ba)), 6),
                    "pooled_oof_BA": round(float(recall.mean()), 6),
                    "chance_1_of_7": round(CHANCE, 6),
                    "delta_vs_chance": round(float(recall.mean() - CHANCE), 6),
                    "per_class_recall": json.dumps([round(float(v), 6) for v in recall]),
                    "confusion_matrix": json.dumps(matrix.tolist()),
                })
    write_csv(out / "predictability_by_fold.csv", predict_rows)
    write_csv(out / "predictability_summary.csv", summary_rows)
    write_csv(out / "fold_checks.csv", fold_checks)

    # Duplicate hashes across all scanned files.
    by_full = defaultdict(list)
    by_sensor_hash = defaultdict(list)
    by_gas_hash = defaultdict(list)
    for (_, _), row in raw_rows.items():
        by_full[row.get("full_hash", "")].append(row)
        by_sensor_hash[row.get("sensor_hash", "")].append(row)
        by_gas_hash[row.get("gas_hash", "")].append(row)

    def duplicate_groups(groups, hash_type, hash_key):
        rows = []
        for digest, items in groups.items():
            if not digest or len(items) < 2:
                continue
            rows.append({
                "hash_type": hash_type, "hash": digest, "n_files": len(items),
                "sample_ids": ";".join(sorted(item["sample_id"] for item in items)),
                "packs": ";".join(sorted(set(item["pack"] for item in items))),
                "sensors": ";".join(sorted(set(item["sensor"] for item in items))),
                "classes": ";".join(sorted(set(item["class"] for item in items))),
                "dates": ";".join(sorted(set(item["date"] for item in items))),
                "n_distinct_sample_ids": len(set(item["sample_id"] for item in items)),
            })
        return rows
    duplicate_rows = (
        duplicate_groups(by_full, "exact_full_file", "full_hash")
        + duplicate_groups(by_sensor_hash, "metadata_normalized_sensor_content", "sensor_hash")
        + duplicate_groups(by_gas_hash, "gas_only_content", "gas_hash")
    )
    write_csv(out / "duplicate_groups.csv", duplicate_rows)

    # Cross-set duplicate checks for existing protocols.
    # M7/M6 transfer split (same split file; pool=35, K split is calibration subset).
    m7_split_path = PROJECT_ROOT / "reports/m7_representation_20261221/transfer_all/m7_transfer_calibration_eval_ids.csv"
    m7_splits = read_csv(m7_split_path) if m7_split_path.is_file() else []
    split_groups = defaultdict(lambda: {"calibration_pool": set(), "evaluation": set()})
    for row in m7_splits:
        key = (row["pack"], row["direction"], row["repeat"])
        split_groups[key][row["split"]].add(row["sample_id"])
    dup_cross_rows = []
    # Same-sensor date-fold duplicates: train dates vs test-date evaluation.
    for pack in PACKS:
        for sensor in SENSORS:
            rows_sensor = [row for (sample_id, s), row in raw_rows.items() if s == sensor and row["pack"] == pack]
            for test_date in test_dates_by_pack[pack]:
                eval_set = {row["sample_id"] for row in rows_sensor if row["date"] == test_date}
                train_set = {row["sample_id"] for row in rows_sensor if row["date"] != test_date}
                for hash_type, groups, key in (
                    ("exact_full_file", by_full, "full_hash"),
                    ("metadata_normalized_sensor_content", by_sensor_hash, "sensor_hash"),
                    ("gas_only_content", by_gas_hash, "gas_hash"),
                ):
                    hits = 0
                    hit_files = []
                    for digest, items in groups.items():
                        if not digest or len(items) < 2:
                            continue
                        ids = {item["sample_id"] for item in items if item["pack"] == pack and item["sensor"] == sensor}
                        if ids & train_set and ids & eval_set:
                            hits += 1
                            hit_files.extend(sorted(ids & eval_set))
                    if hits:
                        dup_cross_rows.append({
                            "check": "same_sensor_date_fold", "pack": pack, "sensor": sensor,
                            "direction": sensor, "repeat": "", "hash_type": hash_type,
                            "n_cross_groups": hits, "n_eval_files": len(set(hit_files)),
                            "eval_sample_ids": ";".join(sorted(set(hit_files))[:20]),
                        })
    # Transfer splits: target calibration vs target evaluation; source train vs target evaluation.
    for key, sets in sorted(split_groups.items()):
        pack, direction, repeat = key
        source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
        eval_set = sets["evaluation"]
        pool_set = sets["calibration_pool"]
        source_train_set = set(paired_ids[pack])
        for hash_type, groups in (
            ("exact_full_file", by_full),
            ("metadata_normalized_sensor_content", by_sensor_hash),
            ("gas_only_content", by_gas_hash),
        ):
            for check_name, target_ids, other_ids, other_sensor in (
                ("target_calibration_vs_target_eval", eval_set, pool_set, target_sensor),
                ("source_train_vs_target_eval", eval_set, source_train_set, source_sensor),
            ):
                groups_hit = 0
                files_hit = set()
                for digest, items in groups.items():
                    if not digest or len(items) < 2:
                        continue
                    target_items = {item["sample_id"] for item in items if item["pack"] == pack and item["sensor"] == target_sensor and item["sample_id"] in target_ids}
                    other_items = {item["sample_id"] for item in items if item["pack"] == pack and item["sensor"] == other_sensor and item["sample_id"] in other_ids}
                    if target_items and other_items:
                        groups_hit += 1
                        files_hit |= target_items
                if groups_hit:
                    dup_cross_rows.append({
                        "check": check_name, "pack": pack, "sensor": target_sensor,
                        "direction": direction, "repeat": repeat, "hash_type": hash_type,
                        "n_cross_groups": groups_hit, "n_eval_files": len(files_hit),
                        "eval_sample_ids": ";".join(sorted(files_hit)[:20]),
                    })
    write_csv(out / "duplicate_cross_split.csv", dup_cross_rows)

    # Paired A/B integrity: represent the existing protocol boundaries explicitly.
    paired_rows = []
    cv_fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    fold_pairs = defaultdict(lambda: {"TRAIN": set(), "TEST": set()})
    for row in cv_fold_rows:
        fold_pairs[row["fold_id"]][row["split"]].add(row["sample_id"])
    for pack in PACKS:
        ids = set(paired_ids[pack])
        manifest_pack = {sample_id: manifest_by_id[sample_id] for sample_id in ids}
        date_equal = sum(1 for m in manifest_pack.values() if m["measurement_date"] == m["measurement_date"])
        paired_rows.append({
            "pack": pack, "check": "paired_cohort", "direction": "",
            "n_pairs": len(ids), "n_source_train": len(ids), "n_target_eval": len(ids),
            "n_calibration_pool": 0, "n_eval": len(ids),
            "source_train_target_eval_pair_overlap": len(ids),
            "calibration_eval_overlap": 0,
            "note": "M0/paired protocol: source sensor counterpart of each target test ID is in source training (Q3); by design, not a random split.",
        })
        for fold_id, sets in sorted(fold_pairs.items()):
            train = sets["TRAIN"] & ids
            test = sets["TEST"] & ids
            if train or test:
                paired_rows.append({
                    "pack": pack, "check": "source_cv_date_fold", "direction": fold_id,
                    "n_pairs": len(ids), "n_source_train": len(train), "n_target_eval": len(test),
                    "n_calibration_pool": 0, "n_eval": len(test),
                    "source_train_target_eval_pair_overlap": len(train & test),
                    "calibration_eval_overlap": 0,
                    "note": "same-sensor date LODO: target sensor is the same sensor; A/B pair dates are identical, so pairs stay in one fold.",
                })
    transfer_summary = []
    for key, sets in sorted(split_groups.items()):
        pack, direction, repeat = key
        eval_set = sets["evaluation"]
        pool_set = sets["calibration_pool"]
        source_train = set(paired_ids[pack])
        transfer_summary.append({
            "pack": pack, "direction": direction, "repeat": repeat,
            "n_source_train": len(source_train), "n_target_eval": len(eval_set),
            "n_calibration_pool": len(pool_set),
            "source_train_target_eval_pair_overlap": len(source_train & eval_set),
            "source_train_calibration_pair_overlap": len(source_train & pool_set),
            "calibration_eval_overlap": len(pool_set & eval_set),
            "target_eval_pairs_with_source_counterpart_in_train": len(eval_set & source_train),
        })
    write_csv(out / "paired_integrity.csv", paired_rows)
    write_csv(out / "transfer_pair_boundaries.csv", transfer_summary)

    # Temporal holdout coverage.
    temporal_rows = []
    for pack in PACKS:
        ids = paired_ids[pack]
        dates = np.asarray([manifest_by_id[s]["measurement_date"] for s in ids])
        date_set = set(dates.tolist())
        temporal_rows.append({
            "protocol": "source_cv_same_sensor_A_to_A_B_to_B", "pack": pack,
            "date_holdout": True, "n_folds": len(test_dates_by_pack[pack]),
            "detail": "leave-one-date-out on paired cohort; sample-ID overlap 0; A/B dates identical.",
        })
        temporal_rows.append({
            "protocol": "M0_cross_sensor_A_to_B_B_to_A", "pack": pack,
            "date_holdout": False, "n_folds": 1,
            "detail": "source train covers all source dates; target eval covers all target dates; synchronized pairs share dates; no temporal holdout.",
        })
    for key, sets in sorted(split_groups.items()):
        pack, direction, repeat = key
        eval_dates = {manifest_by_id[s]["measurement_date"] for s in sets["evaluation"]}
        cal_dates = {manifest_by_id[s]["measurement_date"] for s in sets["calibration_pool"]}
        temporal_rows.append({
            "protocol": "M6_M7_transfer_calibration_eval", "pack": pack, "direction": direction,
            "repeat": repeat, "date_holdout": False,
            "n_eval_dates": len(eval_dates), "n_calibration_dates": len(cal_dates),
            "eval_dates_in_calibration_dates": len(eval_dates & cal_dates),
            "detail": "class-stratified calibration/evaluation split; sample IDs disjoint, dates overlap; no temporal holdout.",
        })
    for pack in PACKS:
        temporal_rows.append({
            "protocol": "M7_M8_same_sensor_date_fold", "pack": pack,
            "date_holdout": True, "n_folds": len(test_dates_by_pack[pack]),
            "detail": "date-grouped OOF; sample-ID overlap 0 (Stage1/M7/M8 artifacts).",
        })
    write_csv(out / "temporal_holdout.csv", temporal_rows)

    # Compact machine-readable summary.
    metadata_summary = {}
    for row in summary_rows:
        metadata_summary.setdefault(row["feature_set"], {})[f"{row['pack']}/{row['sensor']}"] = {
            "mean_fold_BA": row["mean_fold_BA"], "pooled_oof_BA": row["pooled_oof_BA"],
            "delta_vs_chance": row["delta_vs_chance"],
        }
    checks = {
        "schema": "m9_confounders_v1",
        "analysis": "read-only audit; no production/preprocessing/M0-M8 change; no neural sweep",
        "raw_files_scanned": len(tasks),
        "paired_ids": {pack: len(ids) for pack, ids in paired_ids.items()},
        "date_folds": {pack: test_dates_by_pack[pack] for pack in PACKS},
        "feature_sets": list(FEATURE_SETS),
        "chance_1_of_7": CHANCE,
        "fold_sample_id_overlap_total": sum(row["sample_id_overlap"] for row in fold_checks),
        "duplicate_groups": {
            "exact_full_file": sum(1 for row in duplicate_rows if row["hash_type"] == "exact_full_file"),
            "metadata_normalized_sensor_content": sum(1 for row in duplicate_rows if row["hash_type"] == "metadata_normalized_sensor_content"),
            "gas_only_content": sum(1 for row in duplicate_rows if row["hash_type"] == "gas_only_content"),
        },
        "cross_split_duplicate_rows": len(dup_cross_rows),
        "paired_source_cv_folds": len([r for r in paired_rows if r["check"] == "source_cv_date_fold"]),
        "transfer_boundary_rows": len(transfer_summary),
        "temporal_rows": len(temporal_rows),
    }
    (out / "audit_metadata.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
