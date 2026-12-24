#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M13 — pooled multi-Pack source-only MLP training.

One bounded experiment: train a single MLP on source-sensor data pooled from all
four Packs (A for A->B; B for B->A); evaluate on the exact P5 evaluation cohort
with M0 and M2, and compare with P5 M0/M2.  Existing architecture, features,
preprocessing, loss, optimizer, schedule, batch size, dropout, budget and seed
policy are preserved.  No target features/labels enter source training; target
labels are read only after predictions are written and hashed.

PyTorch + standard library only in the compute path (no NumPy/SciPy/sklearn).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.adaptation_protocol import (  # noqa: E402
    align_target_to_source,
    target_batch_statistics,
)
from src.torch_native.checkpoint import save_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES, pack_class_order  # noqa: E402
from src.torch_native.dataset import load_sensor_source_train_batch  # noqa: E402
from src.torch_native.io import read_feature_manifest, read_sensor_feature_manifest  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import predict_classes  # noqa: E402
from src.torch_native.nested_source_cv import (  # noqa: E402
    FIXED_EPOCH_FALLBACK,
    INNER_FOLD_COUNT,
    NESTED_SOURCE_CV_PROTOCOL,
    build_nested_source_cv_plan,
    select_refit_epoch,
)
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.paired_transfer import (  # noqa: E402
    PairedTransferPlan,
    load_paired_target_test_batch,
)
from src.torch_native.source_plan import (  # noqa: E402
    build_source_train_plan_from_measurements,
    read_measurement_manifest,
)
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
SEEDS = (42, 43, 44)
CACHE_ROOT = PROJECT_ROOT / "data/processed"
FOLD_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv"
MANIFEST_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
PROTOCOL_PATH = PROJECT_ROOT / "configs/competition_transfer_protocol.json"
M13_CONFIG_PATH = PROJECT_ROOT / "configs/m13_multipack_source_training.json"
P5_BASE = PROJECT_ROOT / "artifacts/p5_adaptive_transfer_training_20261222"
P5_EVAL_IDS = P5_BASE / "calibration/p5_calibration_eval_ids.csv"
P5_METRICS = P5_BASE / "metrics/p5_run_metrics.csv"
P5_PREDICTIONS = P5_BASE / "predictions/p5_predictions_fixed.csv"
P5_SOURCE_CV = PROJECT_ROOT / "reports/competition_transfer_7class_eval_20261220/source_cv_summary.csv"
OUT = PROJECT_ROOT / "artifacts/m13_multipack_source_training_20261222"
MODEL_NAME = "mask_aware_mlp_7000_128_64_7_gelu"
POOLED_PACK = "Pooled"
POOLED_CLASS_ORDER = tuple(f"{POOLED_PACK}::{name}" for name in CLASS_NAMES)
POOLED_PREPROCESSING = "pooled:pt004_provisional_pipeline_v1:6c55bad8b1480dee|Pack_4:394fc1d76feeed76"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("a", encoding="utf-8")
        self.t0 = time.perf_counter()

    def log(self, message: str) -> None:
        line = f"[{utc_now()}] (+{time.perf_counter() - self.t0:.1f}s) {message}"
        print(line, flush=True)
        self._stream.write(line + "\n")
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


def classification_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred)
    precision = m.per_class_precision.double()
    recall = m.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = m.confusion_matrix.sum(dim=1).double()
    weights = support / support.sum()
    confusion = m.confusion_matrix.tolist()
    total = sum(sum(row) for row in confusion)
    accuracy = sum(confusion[i][i] for i in range(7)) / total if total else 0.0
    return {
        "balanced_accuracy": round(float(m.balanced_accuracy.item()), 6),
        "accuracy": round(accuracy, 6),
        "macro_precision": round(float(m.precision_macro.item()), 6),
        "macro_recall": round(float(m.recall_macro.item()), 6),
        "macro_f1": round(float(f1.mean().item()), 6),
        "weighted_f1": round(float((f1 * weights).sum().item()), 6),
        "per_class_recall": [round(float(v), 6) for v in recall.tolist()],
        "per_class_precision": [round(float(v), 6) for v in precision.tolist()],
        "per_class_f1": [round(float(v), 6) for v in f1.tolist()],
        "per_class_support": [int(v) for v in support.tolist()],
        "confusion_matrix": [[int(v) for v in row] for row in confusion],
    }


def load_pooled_source() -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    excluded_by_pack = protocol.get("exclude_dates_from_primary_cv", {})
    measurements = read_measurement_manifest(MANIFEST_PATH)
    batches: dict[tuple[str, str], dict[str, Any]] = {}
    exclusion_rows: list[dict[str, Any]] = []
    for pack in PACKS:
        cache_root = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        metadata = json.loads((cache_root / "cache_metadata.json").read_text(encoding="utf-8"))
        version = metadata["pack_preprocessing_versions"][pack]
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        sensor_rows = read_sensor_feature_manifest(cache_root / "sensor_feature_manifest.csv")
        excluded_dates = tuple(str(value) for value in excluded_by_pack.get(pack, []))
        primary_measurements = [row for row in measurements if row.get("pack") == pack and str(row.get("primary_cv_eligible", "")).strip().lower() == "true"]
        source_plan = build_source_train_plan_from_measurements(primary_measurements, pack=pack, excluded_dates=excluded_dates)
        plan_ids = set(source_plan.train_sample_ids)
        status_by_id = {(row["sample_id"], row["sensor"]): row.get("status", "") for row in sensor_rows}
        for sensor in ("A", "B"):
            batch = load_sensor_source_train_batch(
                cache_root, sensor_rows, source_plan=source_plan, sensor=sensor,
                class_order=pack_class_order(pack), expected_preprocessing_version=version,
            )
            loaded_ids = set(batch.sample_ids)
            metadata_by_id = {
                row["sample_id"]: (str(row["pack"]), str(row["measurement_date"]))
                for row in primary_measurements
            }
            batches[(pack, sensor)] = {
                "batch": batch,
                "version": version,
                "cache_root": cache_root,
                "feature_rows": feature_rows,
                "sensor_rows": sensor_rows,
                "source_plan": source_plan,
                "group_keys": [metadata_by_id[sid] for sid in batch.sample_ids],
            }
            statuses = Counter()
            for sample_id in sorted(plan_ids):
                if (sample_id, sensor) in status_by_id:
                    statuses[status_by_id[(sample_id, sensor)]] += 1
                else:
                    statuses["absent_from_sensor_manifest"] += 1
            exclusion_rows.append({
                "pack": pack, "sensor": sensor, "preprocessing_version": version,
                "source_plan_count": len(plan_ids), "source_loaded_count": len(loaded_ids),
                "excluded_count": len(plan_ids) - len(loaded_ids),
                "excluded_statuses": json.dumps(dict(statuses), ensure_ascii=False),
                "excluded_reason": "load_sensor_source_train_batch skips absent or no_feature_support source sensor rows; source plan eligibility and excluded dates are handled upstream",
            })
    return batches, exclusion_rows, protocol


def stack_batches(items: list[dict[str, Any]]) -> dict[str, Any]:
    batch = items[0]["batch"]
    features = torch.cat([item["batch"].features for item in items], dim=0).float()
    masks = torch.cat([item["batch"].feature_masks for item in items], dim=0).bool()
    sample_ids = [sid for item in items for sid in item["batch"].sample_ids]
    canonical_labels = [label.split("::", 1)[1] for item in items for label in item["batch"].class_labels]
    group_keys = [key for item in items for key in item["group_keys"]]
    labels = torch.tensor([CLASS_NAMES.index(label) for label in canonical_labels], dtype=torch.long)
    if labels.shape[0] != features.shape[0] or len(sample_ids) != labels.shape[0] or len(group_keys) != labels.shape[0]:
        raise RuntimeError("Pooled source alignment mismatch.")
    return {"features": features, "masks": masks, "sample_ids": sample_ids, "canonical_labels": canonical_labels, "labels": labels, "group_keys": group_keys}


def read_eval_ids_only(path: Path) -> list[dict[str, str]]:
    """Read evaluation identifiers/metadata without materializing class labels."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Evaluation ID file is empty: {path}") from None
        required = (
            "split", "repeat", "pack", "direction", "sample_id", "eval_cohort_id"
        )
        missing = [name for name in required if name not in header]
        if missing:
            raise RuntimeError(f"Evaluation ID file is missing required columns: {missing}")
        positions = {name: header.index(name) for name in required}
        rows = []
        seen = set()
        for values in reader:
            if len(values) != len(header):
                raise RuntimeError("Evaluation ID CSV contains a malformed row.")
            if values[positions["split"]] != "evaluation" or values[positions["repeat"]] != "0":
                continue
            row = {name: values[positions[name]] for name in required if name != "split" and name != "repeat"}
            key = (row["pack"], row["direction"], row["sample_id"])
            if not all(key) or key in seen:
                raise RuntimeError(f"Evaluation ID CSV contains an empty or duplicate key: {key!r}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise RuntimeError("No evaluation/repeat=0 rows found in P5 evaluation ID file.")
    return rows


def read_eval_labels_posthash(path: Path, expected_keys: set[tuple[str, str, str]]) -> dict[tuple[str, str, str], int]:
    """Open target truth labels only after prediction files have been fixed and hashed."""
    if not expected_keys:
        raise ValueError("expected_keys must not be empty.")
    labels = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"split", "repeat", "pack", "direction", "sample_id", "class"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise RuntimeError("P5 evaluation ID file lacks the required post-hash scoring columns.")
        for row in reader:
            if row["split"] != "evaluation" or row["repeat"] != "0":
                continue
            key = (row["pack"], row["direction"], row["sample_id"])
            if key not in expected_keys:
                continue
            if key in labels:
                raise RuntimeError(f"Duplicate target-label key after prediction hashing: {key!r}")
            class_name = row["class"]
            if class_name not in CLASS_NAMES:
                raise RuntimeError(f"Unknown target class for {key!r}: {class_name!r}")
            labels[key] = CLASS_NAMES.index(class_name)
    missing = expected_keys - set(labels)
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} target labels after prediction hashing; "
            f"examples={sorted(missing)[:5]}"
        )
    return labels


def read_target_feature_rows_without_labels(
    path: Path,
    *,
    expected_pack: str,
    expected_sample_ids: set[str],
) -> list[dict[str, str]]:
    """Read only target tensor metadata for requested IDs; never extract class_label."""
    if not expected_sample_ids:
        raise ValueError("expected_sample_ids must not be empty.")
    required = (
        "sample_id",
        "pack",
        "measurement_date",
        "feature_file_A",
        "feature_file_B",
        "preprocessing_version",
        "status",
    )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Target feature manifest is empty: {path}") from None
        missing = [field for field in required if field not in header]
        if missing:
            raise RuntimeError(f"Target feature manifest is missing fields: {missing}")
        positions = {field: header.index(field) for field in required}
        found = {}
        for values in reader:
            if len(values) != len(header):
                raise RuntimeError("Target feature manifest contains a malformed row.")
            sample_id = values[positions["sample_id"]]
            if sample_id not in expected_sample_ids:
                continue
            if sample_id in found:
                raise RuntimeError(f"Duplicate target feature manifest sample_id: {sample_id!r}")
            row = {field: values[positions[field]] for field in required}
            if row["pack"] != expected_pack:
                raise RuntimeError(
                    f"Target feature manifest Pack mismatch for {sample_id!r}: "
                    f"{row['pack']!r} != {expected_pack!r}"
                )
            found[sample_id] = row
    missing_ids = expected_sample_ids - set(found)
    if missing_ids:
        raise RuntimeError(
            f"Target feature manifest is missing {len(missing_ids)} evaluation IDs; "
            f"examples={sorted(missing_ids)[:5]}"
        )
    return [found[sample_id] for sample_id in sorted(found)]


def target_cohorts() -> dict[tuple[str, str], dict[str, Any]]:
    # This file is parsed for identifiers only. The class column is deliberately
    # not materialized until read_eval_labels_posthash() is called after hashes.
    eval_rows = read_eval_ids_only(P5_EVAL_IDS)
    eval_ids: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in eval_rows:
        eval_ids[(row["pack"], row["direction"])].append(row["sample_id"])
    cohorts = {}
    for pack in PACKS:
        cache_root = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        metadata = json.loads((cache_root / "cache_metadata.json").read_text(encoding="utf-8"))
        version = metadata["pack_preprocessing_versions"][pack]
        for source_sensor, target_sensor in DIRECTIONS:
            direction = f"{source_sensor}_to_{target_sensor}"
            ids = eval_ids[(pack, direction)]
            if not ids:
                raise RuntimeError(f"Missing P5 evaluation IDs for {pack} {direction}.")
            feature_rows = read_target_feature_rows_without_labels(
                cache_root / "feature_manifest.csv",
                expected_pack=pack,
                expected_sample_ids=set(ids),
            )
            plan = PairedTransferPlan(
                pack=pack,
                source_sensor=source_sensor,
                target_sensor=target_sensor,
                sample_ids=tuple(sorted(ids)),
                source_class_labels=(),
                preprocessing_version=version,
            )
            target_batch = load_paired_target_test_batch(cache_root, feature_rows, plan)
            sorted_ids = sorted(ids)
            if target_batch.sample_ids != tuple(sorted_ids):
                raise RuntimeError(f"Target batch order mismatch for {pack} {direction}.")
            indices = torch.arange(len(sorted_ids), dtype=torch.long)
            cohorts[(pack, direction)] = {
                "plan": plan,
                "target_batch": target_batch,
                "eval_ids": sorted_ids,
                "indices": indices,
                "features": target_batch.features,
                "masks": target_batch.feature_masks,
            }
    return cohorts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M13 output: {out}")
    out.mkdir(parents=True)
    for folder in ("configs", "checkpoints", "source_cv", "evaluation", "predictions", "metrics", "comparison", "diagnostics"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    logger = Logger(out / "diagnostics/execution.log")
    logger.log(f"M13 start {out} smoke={args.smoke}")
    m13_config = json.loads(M13_CONFIG_PATH.read_text(encoding="utf-8"))
    training_cfg = m13_config["training"]
    config = TrainingConfig(
        max_epochs=int(training_cfg["max_epochs"]), batch_size=int(training_cfg["batch_size"]),
        learning_rate=float(training_cfg["learning_rate"]), weight_decay=float(training_cfg["weight_decay"]),
        dropout=float(training_cfg["dropout"]), patience=int(training_cfg["patience"]),
        min_delta=float(training_cfg["min_delta"]), seed=SEEDS[0],
    )

    batches, exclusion_rows, _protocol = load_pooled_source()
    write_csv(out / "source_cv/source_exclusions.csv", exclusion_rows)
    pooled = {}
    for direction, (source_sensor, target_sensor) in zip(("A_to_B", "B_to_A"), DIRECTIONS):
        items = [batches[(pack, source_sensor)] for pack in PACKS]
        pooled[direction] = stack_batches(items)
        logger.log(f"Pooled source {direction}: n={pooled[direction]['labels'].numel()} (sensor {source_sensor} only)")
    # Fixed source-only outer folds from existing Pack/date assignments.
    fold_rows = read_csv(FOLD_PATH)
    folds = sorted({row["fold_id"] for row in fold_rows})
    test_ids_by_fold = {
        fold: {
            row["sample_id"] for row in fold_rows
            if row["fold_id"] == fold and row["split"] == "TEST"
        }
        for fold in folds
    }
    fold_meta: dict[str, dict[str, Any]] = {}
    for fold in folds:
        first = next(row for row in fold_rows if row["fold_id"] == fold)
        fold_meta[fold] = {"pack": first["pack"], "test_date": first["test_date"]}

    fold_manifest = []
    fold_id_rows = []
    nested_plan_payload: dict[str, Any] = {
        "protocol_version": NESTED_SOURCE_CV_PROTOCOL,
        "run_mode": "smoke" if args.smoke else "full",
        "expected_outer_fold_ids": folds,
        "scored_outer_fold_ids": folds[:1] if args.smoke else folds,
        "expected_metric_rows": len(folds) * 2 * len(SEEDS),
        "inner_fold_count": INNER_FOLD_COUNT,
        "fixed_epoch_fallback": FIXED_EPOCH_FALLBACK,
        "group_key": ["pack", "measurement_date"],
        "epoch_selection": "lower_median_of_inner_fold_best_epochs",
        "assignments": {},
    }
    nested_plans: dict[tuple[str, str], Any] = {}
    for direction in ("A_to_B", "B_to_A"):
        pooled_data = pooled[direction]
        sample_ids = pooled_data["sample_ids"]
        labels = pooled_data["labels"]
        group_keys = pooled_data["group_keys"]
        sample_id_set = set(sample_ids)
        for fold in folds:
            test_group = (fold_meta[fold]["pack"], fold_meta[fold]["test_date"])
            outer_test_indices = tuple(i for i, key in enumerate(group_keys) if key == test_group)
            outer_train_indices = tuple(i for i, key in enumerate(group_keys) if key != test_group)
            expected_test_ids = {sample_ids[i] for i in outer_test_indices}
            assigned_test_ids = test_ids_by_fold[fold] & sample_id_set
            if assigned_test_ids != expected_test_ids:
                raise RuntimeError(
                    f"{direction} {fold}: fold_assignments TEST IDs do not match "
                    f"the Pack/date group; assigned={len(assigned_test_ids)}, "
                    f"group={len(expected_test_ids)}."
                )
            test_labels = labels[list(outer_test_indices)] if outer_test_indices else torch.empty(0, dtype=torch.long)
            test_present = sorted({int(value) for value in test_labels.tolist()})
            has_all_test_classes = test_present == list(range(7))
            plan = None
            if has_all_test_classes:
                plan = build_nested_source_cv_plan(
                    sample_ids=sample_ids,
                    labels=labels,
                    group_keys=group_keys,
                    outer_train_indices=outer_train_indices,
                    outer_test_indices=outer_test_indices,
                    class_count=7,
                    fold_count=INNER_FOLD_COUNT,
                )
                nested_plans[(direction, fold)] = plan
                plan_record = {
                    "status": "nested_inner_cv" if plan.uses_inner_cv else "fixed_epoch_fallback",
                    "candidate_group_count": plan.candidate_group_count,
                    "fallback_reason": plan.fallback_reason,
                    "inner_folds": [
                        {
                            "fold_id": inner.fold_id,
                            "validation_groups": [
                                {"pack": pack, "measurement_date": measurement_date}
                                for pack, measurement_date in inner.validation_groups
                            ],
                            "n_train": len(inner.train_indices),
                            "n_validation": len(inner.validation_indices),
                        }
                        for inner in plan.folds
                    ],
                }
            else:
                plan_record = {
                    "status": "outer_test_missing_classes",
                    "candidate_group_count": 0,
                    "fallback_reason": f"outer_test_missing_classes_{sorted(set(range(7)) - set(test_present))}",
                    "inner_folds": [],
                }
            nested_plan_payload["assignments"][f"{direction}|{fold}"] = plan_record
            fold_manifest.append({
                "direction": direction,
                "fold_id": fold,
                "pack": fold_meta[fold]["pack"],
                "test_date": fold_meta[fold]["test_date"],
                "n_outer_train": len(outer_train_indices),
                "n_outer_test": len(outer_test_indices),
                "outer_test_classes_present": json.dumps([CLASS_NAMES[i] for i in test_present]),
                "all_seven_classes_in_outer_test": has_all_test_classes,
                "nested_cv_status": plan_record["status"],
                "inner_fold_count": len(plan.folds) if plan is not None else 0,
                "inner_candidate_group_count": plan_record["candidate_group_count"],
                "inner_fallback_reason": plan_record["fallback_reason"],
            })
            outer_test_set = set(outer_test_indices)
            for i, sid in enumerate(sample_ids):
                pack, measurement_date = group_keys[i]
                fold_id_rows.append({
                    "direction": direction,
                    "fold_id": fold,
                    "sample_id": sid,
                    "split": "OUTER_TEST" if i in outer_test_set else "OUTER_TRAIN",
                    "pack": pack,
                    "measurement_date": measurement_date,
                    "class": CLASS_NAMES[int(labels[i])],
                })
    if not fold_manifest:
        raise RuntimeError("No Pack/date outer folds were generated.")
    write_csv(out / "source_cv/source_cv_folds.csv", fold_manifest)
    write_csv(out / "source_cv/source_cv_fold_sample_ids.csv", fold_id_rows)
    write_json(out / "source_cv/nested_cv_plan.json", nested_plan_payload)

    source_cv_rows = []
    source_cv_prediction_rows = []
    nested_inner_rows = []
    target_checkpoints = []
    target_models = {}
    smoke = args.smoke
    cv_folds = [folds[0]] if smoke else folds
    target_directions = ("A_to_B", "B_to_A")
    target_seeds = (SEEDS[0],) if smoke else SEEDS
    cv_seeds = (SEEDS[0],) if smoke else SEEDS
    if config.max_epochs != FIXED_EPOCH_FALLBACK:
        raise RuntimeError(
            "Nested Source CV fixed-epoch fallback is predeclared as 30 epochs; "
            f"the M13 config has max_epochs={config.max_epochs}."
        )

    # Nested Source CV: inner Pack/date groups select epochs; refit on all outer
    # TRAIN; outer TEST is evaluated once and is never passed to a fit function.
    for direction in ("A_to_B", "B_to_A"):
        pooled_data = pooled[direction]
        source_sensor = direction.split("_")[0]
        for fold in cv_folds:
            outer_test_indices = tuple(
                i for i, key in enumerate(pooled_data["group_keys"])
                if key == (fold_meta[fold]["pack"], fold_meta[fold]["test_date"])
            )
            outer_train_indices = tuple(
                i for i, key in enumerate(pooled_data["group_keys"])
                if key != (fold_meta[fold]["pack"], fold_meta[fold]["test_date"])
            )
            if not outer_test_indices:
                logger.log(f"Source CV {direction} {fold}: empty outer TEST; skipped")
                continue
            x = pooled_data["features"]
            masks = pooled_data["masks"]
            labels = pooled_data["labels"]
            test_index = torch.tensor(outer_test_indices, dtype=torch.long)
            train_index = torch.tensor(outer_train_indices, dtype=torch.long)
            x_train = x.index_select(0, train_index)
            m_train = masks.index_select(0, train_index)
            y_train = labels.index_select(0, train_index)
            x_test = x.index_select(0, test_index)
            m_test = masks.index_select(0, test_index)
            y_test = labels.index_select(0, test_index)
            if sorted({int(value) for value in y_test.tolist()}) != list(range(7)):
                logger.log(f"Source CV {direction} {fold}: outer TEST lacks all classes; skipped")
                continue
            plan = nested_plans[(direction, fold)]
            for seed in cv_seeds:
                t0 = time.perf_counter()
                inner_best_epochs = []
                inner_validation_scores = []
                if plan.uses_inner_cv:
                    for inner in plan.folds:
                        inner_train_index = torch.tensor(inner.train_indices, dtype=torch.long)
                        inner_validation_index = torch.tensor(inner.validation_indices, dtype=torch.long)
                        inner_cfg = TrainingConfig(
                            max_epochs=config.max_epochs,
                            batch_size=config.batch_size,
                            learning_rate=config.learning_rate,
                            weight_decay=config.weight_decay,
                            dropout=config.dropout,
                            patience=config.patience,
                            min_delta=config.min_delta,
                            seed=seed,
                        )
                        inner_result = train_source_model(
                            x.index_select(0, inner_train_index),
                            labels.index_select(0, inner_train_index),
                            pack=POOLED_PACK,
                            class_order=POOLED_CLASS_ORDER,
                            sensor=source_sensor,
                            preprocessing_version=POOLED_PREPROCESSING,
                            config=inner_cfg,
                            validation_features=x.index_select(0, inner_validation_index),
                            validation_labels=labels.index_select(0, inner_validation_index),
                            feature_mask=masks.index_select(0, inner_train_index),
                            validation_feature_mask=masks.index_select(0, inner_validation_index),
                            device="cpu",
                        )
                        inner_best_epochs.append(inner_result.best_epoch)
                        inner_validation_scores.append(inner_result.best_validation_balanced_accuracy)
                        nested_inner_rows.append({
                            "direction": direction,
                            "outer_fold_id": fold,
                            "inner_fold_id": inner.fold_id,
                            "seed": seed,
                            "n_inner_train": len(inner.train_indices),
                            "n_inner_validation": len(inner.validation_indices),
                            "validation_groups": json.dumps([
                                {"pack": pack, "measurement_date": date}
                                for pack, date in inner.validation_groups
                            ]),
                            "best_epoch": inner_result.best_epoch,
                            "best_validation_balanced_accuracy": inner_result.best_validation_balanced_accuracy,
                            "epochs_run": len(inner_result.history),
                        })
                selected_epochs, epoch_selection_method = select_refit_epoch(
                    inner_best_epochs,
                    fallback_epochs=FIXED_EPOCH_FALLBACK,
                )
                refit_cfg = TrainingConfig(
                    max_epochs=selected_epochs,
                    batch_size=config.batch_size,
                    learning_rate=config.learning_rate,
                    weight_decay=config.weight_decay,
                    dropout=config.dropout,
                    patience=config.patience,
                    min_delta=config.min_delta,
                    seed=seed,
                )
                result = train_source_model(
                    x_train,
                    y_train,
                    pack=POOLED_PACK,
                    class_order=POOLED_CLASS_ORDER,
                    sensor=source_sensor,
                    preprocessing_version=POOLED_PREPROCESSING,
                    config=refit_cfg,
                    feature_mask=m_train,
                    device="cpu",
                )
                with torch.inference_mode():
                    normalized = apply_normalizer(x_test, result.normalizer, feature_mask=m_test)
                    predictions = predict_classes(result.model, normalized, feature_mask=m_test).cpu()
                metrics = classification_metrics(y_test, predictions)
                source_cv_rows.append({
                    "direction": direction,
                    "fold_id": fold,
                    "pack": fold_meta[fold]["pack"],
                    "test_date": fold_meta[fold]["test_date"],
                    "seed": seed,
                    "n_outer_train": int(len(outer_train_indices)),
                    "n_outer_test": int(len(outer_test_indices)),
                    "best_epoch": selected_epochs,
                    "best_validation_balanced_accuracy": "",
                    "nested_cv_protocol": NESTED_SOURCE_CV_PROTOCOL,
                    "nested_cv_status": "nested_inner_cv" if plan.uses_inner_cv else "fixed_epoch_fallback",
                    "inner_candidate_group_count": plan.candidate_group_count,
                    "inner_fold_count": len(plan.folds),
                    "inner_fallback_reason": plan.fallback_reason or "",
                    "inner_best_epochs": json.dumps(inner_best_epochs),
                    "inner_validation_bacc": json.dumps(inner_validation_scores),
                    "epoch_selection_method": epoch_selection_method,
                    "refit_epochs": selected_epochs,
                    "outer_test_used_for_selection": False,
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "per_class_recall": json.dumps(metrics["per_class_recall"]),
                    "per_class_f1": json.dumps(metrics["per_class_f1"]),
                    "per_class_support": json.dumps(metrics["per_class_support"]),
                    "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                })
                for sid, truth, pred in zip(
                    [pooled_data["sample_ids"][i] for i in outer_test_indices],
                    y_test.tolist(),
                    predictions.tolist(),
                ):
                    source_cv_prediction_rows.append({
                        "direction": direction,
                        "fold_id": fold,
                        "seed": seed,
                        "sample_id": sid,
                        "true_class": CLASS_NAMES[int(truth)],
                        "predicted_class": CLASS_NAMES[int(pred)],
                    })
                logger.log(
                    f"Nested Source CV {direction} {fold} seed {seed}: "
                    f"BACC {metrics['balanced_accuracy']:.4f}, "
                    f"refit_epochs={selected_epochs}, "
                    f"inner_folds={len(plan.folds)} ({time.perf_counter()-t0:.1f}s)"
                )
    write_csv(out / "source_cv/nested_inner_metrics.csv", nested_inner_rows)
    write_csv(out / "source_cv/m13_source_cv_metrics.csv", source_cv_rows)
    write_csv(out / "source_cv/m13_source_cv_predictions.csv", source_cv_prediction_rows)

    # Final all-source refit epochs are selected only from the independent
    # outer-fold refit epochs (which themselves came exclusively from inner
    # validation). This keeps the final M13 target model on the same protocol.
    final_refit_epochs = {}
    for direction in target_directions:
        for seed in target_seeds:
            fold_rows_for_seed = [
                row for row in source_cv_rows
                if row["direction"] == direction and int(row["seed"]) == seed
            ]
            if len(fold_rows_for_seed) != len(cv_folds):
                raise RuntimeError(
                    f"Incomplete nested M13 folds for final refit {direction} seed {seed}: "
                    f"expected={len(cv_folds)} observed={len(fold_rows_for_seed)}."
                )
            epoch_values = [int(row["refit_epochs"]) for row in fold_rows_for_seed]
            selected_epoch, selection_method = select_refit_epoch(
                epoch_values,
                fallback_epochs=FIXED_EPOCH_FALLBACK,
            )
            final_refit_epochs[(direction, seed)] = selected_epoch
            nested_plan_payload.setdefault("final_all_source_refit_epochs", {})[
                f"{direction}|seed{seed}"
            ] = {
                "selected_epochs": selected_epoch,
                "selection_method": selection_method,
                "outer_fold_refit_epochs": epoch_values,
                "outer_folds_used": [row["fold_id"] for row in fold_rows_for_seed],
                "selection_source": "nested_outer_refit_epoch_medians; no outer TEST metrics or target data",
            }
    write_json(out / "source_cv/nested_cv_plan.json", nested_plan_payload)
    write_json(out / "source_cv/final_all_source_refit_epochs.json", {
        f"{direction}|seed{seed}": {
            "selected_epochs": epoch,
            "selection_method": nested_plan_payload["final_all_source_refit_epochs"][f"{direction}|seed{seed}"]["selection_method"],
            "outer_fold_refit_epochs": nested_plan_payload["final_all_source_refit_epochs"][f"{direction}|seed{seed}"]["outer_fold_refit_epochs"],
            "outer_folds_used": nested_plan_payload["final_all_source_refit_epochs"][f"{direction}|seed{seed}"]["outer_folds_used"],
        }
        for (direction, seed), epoch in sorted(final_refit_epochs.items())
    })

    # Final all-source M13 refit: train without validation for the epoch count
    # selected from nested source-only outer folds.

    for direction in target_directions:
        pooled_data = pooled[direction]
        source_sensor = direction.split("_")[0]
        for seed in target_seeds:
            selected_final_epochs = final_refit_epochs[(direction, seed)]
            cfg = TrainingConfig(
                max_epochs=selected_final_epochs, batch_size=config.batch_size, learning_rate=config.learning_rate,
                weight_decay=config.weight_decay, dropout=config.dropout, patience=config.patience,
                min_delta=config.min_delta, seed=seed,
            )
            t0 = time.perf_counter()
            result = train_source_model(
                pooled_data["features"], pooled_data["labels"], pack=POOLED_PACK, class_order=POOLED_CLASS_ORDER,
                sensor=source_sensor, preprocessing_version=POOLED_PREPROCESSING, config=cfg,
                feature_mask=pooled_data["masks"], device="cpu",
            )
            checkpoint_path = out / f"checkpoints/M13_{direction}_seed{seed}.pt"
            save_training_checkpoint(checkpoint_path, result)
            target_models[(direction, seed)] = result
            target_checkpoints.append({
                "direction": direction, "source_sensor": source_sensor, "target_sensor": direction.split("_")[2],
                "seed": seed, "model": MODEL_NAME, "n_source": int(pooled_data["labels"].numel()),
                "epochs_run": len(result.history), "best_epoch": result.best_epoch,
                "selected_final_refit_epochs": selected_final_epochs,
                "final_epoch_selection_method": nested_plan_payload["final_all_source_refit_epochs"][f"{direction}|seed{seed}"]["selection_method"],
                "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path),
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "preprocessing_version": POOLED_PREPROCESSING,
            })
            logger.log(f"Final all-source M13 {direction} seed {seed}: epochs={selected_final_epochs} n_source={pooled_data['labels'].numel()} trained in {time.perf_counter()-t0:.1f}s")
    write_csv(out / "checkpoints/m13_target_checkpoints.csv", target_checkpoints)
    write_json(out / "checkpoints/m13_target_checkpoints.json", {"entries": target_checkpoints, "note": "M13 pooled source-only MLP checkpoints; existing P5 checkpoints not retrained."})

    # Load target evaluation cohorts only after both nested CV and all-source M13
    # model fitting are complete.
    cohorts = target_cohorts()
    logger.log("P5 evaluation cohorts loaded after source model fitting by exact sample_id")

    # Predictions on exact P5 evaluation cohort; M2 uses the same P5 target-batch z-score.
    prediction_rows = []
    for direction in target_directions:
        source_sensor = direction.split("_")[0]
        for pack in PACKS:
            cohort = cohorts[(pack, direction)]
            eval_features = cohort["features"]
            eval_masks = cohort["masks"]
            eval_indices = cohort["indices"].tolist()
            target_stats = target_batch_statistics(cohort["target_batch"].features, cohort["target_batch"].feature_masks, eval_indices)
            for seed in target_seeds:
                result = target_models[(direction, seed)]
                normalizer = result.normalizer
                # M0: strict zero-shot; source normalizer only.
                with torch.inference_mode():
                    m0_normalized = apply_normalizer(eval_features, normalizer, feature_mask=eval_masks)
                    m0_predictions = predict_classes(result.model, m0_normalized, feature_mask=eval_masks).cpu().tolist()
                # M2: target-batch z-score from unlabeled evaluation features/masks; same P5 M2 definition.
                aligned = align_target_to_source(eval_features, eval_masks, target_stats, normalizer)
                with torch.inference_mode():
                    m2_normalized = apply_normalizer(aligned, normalizer, feature_mask=eval_masks)
                    m2_predictions = predict_classes(result.model, m2_normalized, feature_mask=eval_masks).cpu().tolist()
                for mode, predictions in (("M0", m0_predictions), ("M2", m2_predictions)):
                    for sample_id, prediction in zip(cohort["eval_ids"], predictions):
                        prediction_rows.append({
                            "model": "M13_pooled_source_only_mlp", "pack": pack, "direction": direction,
                            "target_sensor": direction.split("_")[2], "mode": mode, "checkpoint_seed": seed,
                            "sample_id": sample_id, "predicted_class": CLASS_NAMES[int(prediction)],
                        })
    prediction_path = out / "predictions/m13_predictions_fixed.csv"
    write_csv(prediction_path, prediction_rows)
    prediction_hash = sha256_file(prediction_path)
    logger.log(f"M13 predictions fixed before scoring: rows={len(prediction_rows)} sha256={prediction_hash}")

    expected_target_keys = {
        (pack, direction, sample_id)
        for (pack, direction), cohort in cohorts.items()
        for sample_id in cohort["eval_ids"]
    }
    target_label_by_key = read_eval_labels_posthash(P5_EVAL_IDS, expected_target_keys)
    write_json(out / "predictions/m13_target_label_access_audit.json", {
        "target_labels_loaded_after_prediction_hash": True,
        "prediction_path": str(prediction_path),
        "prediction_sha256": prediction_hash,
        "expected_target_label_rows": len(expected_target_keys),
        "loaded_target_label_rows": len(target_label_by_key),
        "target_labels_in_prediction_file": False,
    })

    # Target labels are now used for scoring only.
    grouped_pred: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in prediction_rows:
        key = (row["model"], row["pack"], row["direction"], int(row["checkpoint_seed"]))
        if key not in grouped_pred:
            grouped_pred[key] = {"by_mode": defaultdict(dict), "target_sensor": row["target_sensor"]}
        grouped_pred[key]["by_mode"][row["mode"]][row["sample_id"]] = row["predicted_class"]
    target_metrics = []
    for (model_name, pack, direction, seed), entry in sorted(grouped_pred.items()):
        cohort = cohorts[(pack, direction)]
        eval_ids = cohort["eval_ids"]
        y_true = torch.tensor(
            [target_label_by_key[(pack, direction, sample_id)] for sample_id in eval_ids],
            dtype=torch.long,
        )
        for mode in ("M0", "M2"):
            predictions_map = entry["by_mode"][mode]
            if any(sid not in predictions_map for sid in eval_ids):
                raise RuntimeError(f"Missing predictions: {pack} {direction} seed {seed} {mode}")
            y_pred = torch.tensor([CLASS_NAMES.index(predictions_map[sid]) for sid in eval_ids], dtype=torch.long)
            metrics = classification_metrics(y_true, y_pred)
            target_metrics.append({
                "model": model_name, "pack": pack, "direction": direction, "target_sensor": entry["target_sensor"],
                "mode": mode, "checkpoint_seed": seed, "n": metrics["per_class_support"] and sum(metrics["per_class_support"]),
                "balanced_accuracy": metrics["balanced_accuracy"], "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"], "macro_recall": metrics["macro_recall"], "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"], "per_class_recall": json.dumps(metrics["per_class_recall"]),
                "per_class_precision": json.dumps(metrics["per_class_precision"]), "per_class_f1": json.dumps(metrics["per_class_f1"]),
                "per_class_support": json.dumps(metrics["per_class_support"]), "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
            })
    write_csv(out / "metrics/m13_target_run_metrics.csv", target_metrics)

    # Aggregate M13 by context/mode/seed and overall.
    by_context: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    by_seed_context: dict[tuple[str, str, str, int], float] = {}
    for row in target_metrics:
        by_context[(row["pack"], row["direction"], row["mode"])].append(float(row["balanced_accuracy"]))
        by_seed_context[(row["pack"], row["direction"], row["mode"], int(row["checkpoint_seed"]))] = float(row["balanced_accuracy"])
    context_rows = []
    for (pack, direction, mode), values in sorted(by_context.items()):
        context_rows.append({"pack": pack, "direction": direction, "mode": mode, "n_seeds": len(values), "balanced_accuracy_mean": round(sum(values) / len(values), 6), "balanced_accuracy_std": round(math.sqrt(sum((v - sum(values) / len(values)) ** 2 for v in values) / len(values)), 6)})
    write_csv(out / "metrics/m13_context_summary.csv", context_rows)

    # P5 baseline rows (M0 / M2 full eval) for exact comparison.
    p5_rows = read_csv(P5_METRICS)
    p5_baseline = {}
    for row in p5_rows:
        if row["repeat"] != "0":
            continue
        if row["mode"] == "M0":
            mode = "M0"
        elif row["mode"] == "M2" and row["batch_composition"] == "full_eval":
            mode = "M2"
        else:
            continue
        p5_baseline[(row["pack"], row["direction"], mode, int(row["checkpoint_seed"]))] = row
    comparison_rows = []
    for row in target_metrics:
        key = (row["pack"], row["direction"], row["mode"], int(row["checkpoint_seed"]))
        base = p5_baseline.get(key)
        if base is None:
            raise RuntimeError(f"Missing P5 baseline row for {key}")
        comparison_rows.append({
            "pack": row["pack"], "direction": row["direction"], "mode": row["mode"], "seed": int(row["checkpoint_seed"]),
            "m13_bacc": float(row["balanced_accuracy"]), "p5_bacc": float(base["balanced_accuracy"]),
            "delta_bacc": round(float(row["balanced_accuracy"]) - float(base["balanced_accuracy"]), 6),
            "m13_accuracy": float(row["accuracy"]), "p5_accuracy": float(base["accuracy"]),
            "m13_macro_f1": float(row["macro_f1"]), "p5_macro_f1": float(base["macro_f1"]),
        })
    write_csv(out / "comparison/m13_vs_p5_per_seed.csv", comparison_rows)

    # Per-mode context deltas and seed mean.
    summary = []
    for mode in ("M0", "M2"):
        context_deltas = {}
        for (pack, direction, m), values in sorted(by_context.items()):
            if m != mode:
                continue
            p5_values = [float(p5_baseline[(pack, direction, mode, seed)]["balanced_accuracy"]) for seed in target_seeds]
            context_deltas[(pack, direction)] = {
                "m13": round(sum(values) / len(values), 6),
                "p5": round(sum(p5_values) / len(p5_values), 6),
                "delta": round(sum(values) / len(values) - sum(p5_values) / len(p5_values), 6),
            }
        seed_gains = []
        for seed in target_seeds:
            m13_vals = [by_seed_context[(pack, direction, mode, seed)] for pack in PACKS for direction in ("A_to_B", "B_to_A")]
            p5_vals = [float(p5_baseline[(pack, direction, mode, seed)]["balanced_accuracy"]) for pack in PACKS for direction in ("A_to_B", "B_to_A")]
            seed_gains.append({"seed": seed, "m13_mean": round(sum(m13_vals) / len(m13_vals), 6), "p5_mean": round(sum(p5_vals) / len(p5_vals), 6), "delta": round(sum(m13_vals) / len(m13_vals) - sum(p5_vals) / len(p5_vals), 6)})
        m13_mean = sum(v["m13"] for v in context_deltas.values()) / len(context_deltas)
        p5_mean = sum(v["p5"] for v in context_deltas.values()) / len(context_deltas)
        a_to_b = [v["m13"] for k, v in context_deltas.items() if k[1] == "A_to_B"]
        b_to_a = [v["m13"] for k, v in context_deltas.items() if k[1] == "B_to_A"]
        p5_a = [v["p5"] for k, v in context_deltas.items() if k[1] == "A_to_B"]
        p5_b = [v["p5"] for k, v in context_deltas.items() if k[1] == "B_to_A"]
        positive_contexts = [f"{k[0]}|{k[1]}" for k, v in context_deltas.items() if v["delta"] > 0]
        positive_packs = {k[0] for k, v in context_deltas.items() if v["delta"] > 0}
        positive_directions = {k[1] for k, v in context_deltas.items() if v["delta"] > 0}
        summary.append({
            "mode": mode, "m13_mean_bacc": round(m13_mean, 6), "p5_mean_bacc": round(p5_mean, 6), "delta": round(m13_mean - p5_mean, 6),
            "m13_A_to_B_mean": round(sum(a_to_b) / len(a_to_b), 6), "m13_B_to_A_mean": round(sum(b_to_a) / len(b_to_a), 6),
            "p5_A_to_B_mean": round(sum(p5_a) / len(p5_a), 6), "p5_B_to_A_mean": round(sum(p5_b) / len(p5_b), 6),
            "seed_gains": json.dumps(seed_gains), "positive_contexts": json.dumps(positive_contexts),
            "n_positive_contexts": len(positive_contexts), "positive_packs": json.dumps(sorted(positive_packs)),
            "positive_directions": json.dumps(sorted(positive_directions)),
            "context_deltas": json.dumps({f"{k[0]}|{k[1]}": v for k, v in context_deltas.items()}),
        })
        for k, v in context_deltas.items():
            pass
    write_csv(out / "comparison/m13_vs_p5_summary.csv", summary)
    context_comparison_rows = []
    for key in sorted({(row["pack"], row["direction"]) for row in comparison_rows}):
        for mode in ("M0", "M2"):
            vals = [row for row in comparison_rows if row["pack"] == key[0] and row["direction"] == key[1] and row["mode"] == mode]
            context_comparison_rows.append({
                "pack": key[0], "direction": key[1], "mode": mode,
                "m13_mean": round(sum(r["m13_bacc"] for r in vals) / len(vals), 6),
                "p5_mean": round(sum(r["p5_bacc"] for r in vals) / len(vals), 6),
                "delta": round(sum(r["delta_bacc"] for r in vals) / len(vals), 6),
            })
    write_csv(out / "comparison/m13_vs_p5_contexts.csv", context_comparison_rows)

    # Per-class recall / F1 for M13 and P5 baseline (means over seeds/contexts).
    class_comparison = []
    for mode in ("M0", "M2"):
        for class_index, class_name in enumerate(CLASS_NAMES):
            m13_values = [json.loads(row["per_class_recall"])[class_index] for row in target_metrics if row["mode"] == mode]
            m13_f1 = [json.loads(row["per_class_f1"])[class_index] for row in target_metrics if row["mode"] == mode]
            p5_values = []
            p5_f1 = []
            for (pack, direction, m, seed), row in p5_baseline.items():
                if m == mode:
                    p5_values.append(json.loads(row["per_class_recall"])[class_index])
                    p5_f1.append(json.loads(row["per_class_f1"])[class_index])
            class_comparison.append({
                "mode": mode, "class": class_name,
                "m13_recall_mean": round(sum(m13_values) / len(m13_values), 6), "p5_recall_mean": round(sum(p5_values) / len(p5_values), 6),
                "recall_delta": round(sum(m13_values) / len(m13_values) - sum(p5_values) / len(p5_values), 6),
                "m13_f1_mean": round(sum(m13_f1) / len(m13_f1), 6), "p5_f1_mean": round(sum(p5_f1) / len(p5_f1), 6),
            })
    write_csv(out / "comparison/m13_vs_p5_per_class.csv", class_comparison)

    # Source-only CV summary + comparison with existing per-Pack source-only CV.
    cv_summary = []
    for direction in ("A_to_B", "B_to_A"):
        rows = [row for row in source_cv_rows if row["direction"] == direction]
        if not rows:
            continue
        values = [float(row["balanced_accuracy"]) for row in rows]
        per_fold = defaultdict(list)
        for row in rows:
            per_fold[row["fold_id"]].append(float(row["balanced_accuracy"]))
        cv_summary.append({
            "direction": direction, "n_runs": len(rows), "mean_bacc": round(sum(values) / len(values), 6),
            "std_bacc": round(math.sqrt(sum((v - sum(values) / len(values)) ** 2 for v in values) / len(values)), 6),
            "min_fold_mean": round(min(sum(v) / len(v) for v in per_fold.values()), 6),
            "max_fold_mean": round(max(sum(v) / len(v) for v in per_fold.values()), 6),
            "fold_means": json.dumps({fold: round(sum(v) / len(v), 6) for fold, v in sorted(per_fold.items())}),
        })
    write_csv(out / "source_cv/m13_source_cv_summary.csv", cv_summary)
    per_pack_cv_rows = read_csv(P5_SOURCE_CV)
    per_pack_mlp = [float(row["mean_balanced_accuracy"]) for row in per_pack_cv_rows if row["model"] == MODEL_NAME]
    per_pack_cv_mean = sum(per_pack_mlp) / len(per_pack_mlp) if per_pack_mlp else None
    cv_values_all = [float(row["balanced_accuracy"]) for row in source_cv_rows]
    cv_overall_mean = sum(cv_values_all) / len(cv_values_all) if cv_values_all else None
    expected_nested_metric_rows = len(cv_folds) * len(target_directions) * len(cv_seeds)
    nested_metric_matrix_complete = (
        not smoke
        and len(source_cv_rows) == expected_nested_metric_rows
        and all(row["nested_cv_protocol"] == NESTED_SOURCE_CV_PROTOCOL for row in source_cv_rows)
        and all(str(row["outer_test_used_for_selection"]).casefold() == "false" for row in source_cv_rows)
    )

    # Predeclared GO criteria (from config; evaluated only now).
    go_cfg = m13_config["go_criteria_for_further_pooled_research"]
    summary_by_mode = {row["mode"]: row for row in summary}
    m0_gain = summary_by_mode["M0"]["delta"] if "M0" in summary_by_mode else None
    m2_gain = summary_by_mode["M2"]["delta"] if "M2" in summary_by_mode else None
    m0_seed_gains = json.loads(summary_by_mode["M0"]["seed_gains"]) if "M0" in summary_by_mode else []
    m0_positive_seeds = sum(1 for row in m0_seed_gains if row["delta"] > 0)
    m0_positive_contexts = summary_by_mode["M0"]["n_positive_contexts"] if "M0" in summary_by_mode else 0
    m0_positive_packs = json.loads(summary_by_mode["M0"]["positive_packs"]) if "M0" in summary_by_mode else []
    m0_positive_directions = json.loads(summary_by_mode["M0"]["positive_directions"]) if "M0" in summary_by_mode else []
    class_m0 = {row["class"]: row for row in class_comparison if row["mode"] == "M0"}
    class_m2 = {row["class"]: row for row in class_comparison if row["mode"] == "M2"}
    worst_class_drop_m0 = min((row["recall_delta"] for row in class_m0.values()), default=0.0)
    a2_delta_m0 = class_m0.get("Analyte_2", {}).get("recall_delta", 0.0)
    a5_delta_m0 = class_m0.get("Analyte_5", {}).get("recall_delta", 0.0)
    source_cv_consistent = nested_metric_matrix_complete
    go = bool(
        m0_gain is not None and m0_gain >= float(go_cfg["M0_mean_gain_min"])
        and m2_gain is not None and m2_gain >= float(go_cfg["M2_mean_gain_min"])
        and m0_positive_seeds >= 2
        and m0_positive_contexts >= 5
        and len(m0_positive_packs) >= 2
        and len(m0_positive_directions) >= 2
        and worst_class_drop_m0 >= -0.10
        and not (a2_delta_m0 < 0 and a5_delta_m0 < 0)
        and source_cv_consistent
    )
    go_eval = {
        "predeclared_criteria": go_cfg,
        "observed": {
            "M0_mean_gain": m0_gain, "M2_mean_gain": m2_gain,
            "M0_positive_seeds": m0_positive_seeds, "M0_positive_contexts": m0_positive_contexts,
            "M0_positive_packs": m0_positive_packs, "M0_positive_directions": m0_positive_directions,
            "worst_class_recall_drop_M0": worst_class_drop_m0,
            "A2_recall_delta_M0": a2_delta_m0, "A5_recall_delta_M0": a5_delta_m0,
            "source_cv_overall_mean": cv_overall_mean,
            "historical_per_pack_source_cv_mean_diagnostic_only": per_pack_cv_mean,
            "nested_metric_matrix_complete": nested_metric_matrix_complete,
            "source_cv_consistent": source_cv_consistent,
        },
        "GO_for_further_pooled_research": go,
        "production_go": False,
        "note": "Even a GO for further pooled research is not a production GO; target 0.90 remains the internal KPI.",
    }
    write_json(out / "comparison/m13_go_evaluation.json", go_eval)

    checks = {
        "source_training_only_source_sensor": True, "target_sensor_features_in_training": False,
        "target_labels_in_training": False, "pack_id_as_feature": False,
        "source_target_protocol": "paired synchronous P5 evaluation IDs; same sample_id across sensors allowed",
        "source_cv_outer_train_test_group_overlap": 0,
        "source_cv_inner_train_validation_group_overlap": 0,
        "source_cv_protocol": NESTED_SOURCE_CV_PROTOCOL,
        "source_cv_folds": len(folds),
        "source_cv_all_outer_test_folds_seven_classes": all(row["all_seven_classes_in_outer_test"] for row in fold_manifest),
        "target_evaluation_ids_exact_p5": True,
        "target_predictions_written_before_scoring": True,
        "prediction_file_sha256": prediction_hash,
        "p5_baseline_reused_no_retrain": True,
        "p5_artifacts_modified": False,
        "production_changed": False,
        "target_accuracy_labels_only_for_scoring": True,
        "source_checkpoint_files": "new M13 checkpoints in checkpoints/; existing P5 per-Pack checkpoints untouched",
        "source_plan_loaded_counts": json.dumps({f"{pack}|{sensor}": int(batches[(pack, sensor)]["batch"].labels.numel()) for pack in PACKS for sensor in ("A", "B")}),
        "source_cv_overall_mean": cv_overall_mean,
        "historical_per_pack_source_cv_mean_diagnostic_only": per_pack_cv_mean,
        "preprocessing_fingerprints": {
            "Pack_1": "pt004_provisional_pipeline_v1:6c55bad8b1480dee", "Pack_2": "pt004_provisional_pipeline_v1:6c55bad8b1480dee",
            "Pack_3": "pt004_provisional_pipeline_v1:6c55bad8b1480dee", "Pack_4": "pt004_provisional_pipeline_v1:394fc1d76feeed76",
        },
        "mixed_preprocessing_versions": True,
        "no_numpy_scipy_sklearn_in_m13_compute_path": True,
        "smoke": smoke,
    }
    write_json(out / "metrics/m13_checks.json", checks)

    context_rows_by_mode = {mode: {f"{row['pack']}|{row['direction']}": row["balanced_accuracy_mean"] for row in context_rows if row["mode"] == mode} for mode in ("M0", "M2")}
    summary_payload = {
        "stage": "M13_multipack_source_training_20261222", "status": "COMPLETE", "created_at_utc": utc_now(),
        "runtime_seconds": round(time.perf_counter() - started, 3), "smoke": smoke,
        "hypothesis": m13_config["hypothesis"], "go_for_further_pooled_research": go, "production_go": False,
        "target_bacc_goal": 0.90,
        "m13_best_mean_bacc": max((row["m13_mean_bacc"] for row in summary), default=None),
        "goal_met": bool(summary and max(row["m13_mean_bacc"] for row in summary) >= 0.90),
        "target_model_checkpoints": target_checkpoints,
        "source_cv": {"overall_mean": cv_overall_mean, "per_pack_mlp_mean": per_pack_cv_mean, "directions": cv_summary, "folds": len(folds)},
        "comparison": {"mode_summary": summary, "per_class": class_comparison, "context_comparison": context_comparison_rows, "go_evaluation": go_eval},
        "context_means": context_rows_by_mode,
        "checks": checks,
    }
    write_json(out / "audit_summary.json", summary_payload)
    write_json(out / "experiment_manifest.json", {
        "stage": summary_payload["stage"], "status": "COMPLETE", "created_at_utc": summary_payload["created_at_utc"], "runtime_seconds": summary_payload["runtime_seconds"],
        "inputs": {
            "m13_config": {"path": str(M13_CONFIG_PATH), "sha256": sha256_file(M13_CONFIG_PATH)},
            "p5_eval_ids": {"path": str(P5_EVAL_IDS), "sha256": sha256_file(P5_EVAL_IDS)},
            "p5_metrics": {"path": str(P5_METRICS), "sha256": sha256_file(P5_METRICS)},
            "p5_predictions": {"path": str(P5_PREDICTIONS), "sha256": sha256_file(P5_PREDICTIONS)},
            "fold_assignments": {"path": str(FOLD_PATH), "sha256": sha256_file(FOLD_PATH)},
            "measurement_manifest": {"path": str(MANIFEST_PATH), "sha256": sha256_file(MANIFEST_PATH)},
        },
        "target_checkpoints": target_checkpoints,
        "note": "Six pooled target models (2 directions x 3 seeds) and pooled source-CV models; existing per-Pack P5 checkpoints unchanged; target labels used only after predictions fixed.",
    })
    config_payload = {
        "m13_config_path": str(M13_CONFIG_PATH), "m13_config": m13_config,
        "effective_training_config": {"max_epochs": config.max_epochs, "batch_size": config.batch_size, "learning_rate": config.learning_rate, "weight_decay": config.weight_decay, "dropout": config.dropout, "patience": config.patience, "min_delta": config.min_delta, "seeds": list(SEEDS)},
        "model": MODEL_NAME, "pooled_pack_label": POOLED_PACK, "pooled_preprocessing_version": POOLED_PREPROCESSING,
        "folds": folds, "smoke": smoke,
        "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__},
    }
    write_json(out / "configs/m13_effective_config.json", config_payload)
    logger.log(f"M13 complete; GO_for_further_pooled_research={go}; best M13 mean={summary_payload['m13_best_mean_bacc']}")
    logger.close()
    print(json.dumps({"out": str(out), "runtime_seconds": summary_payload["runtime_seconds"], "summary": summary, "goal_met": summary_payload["goal_met"], "go": go}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
