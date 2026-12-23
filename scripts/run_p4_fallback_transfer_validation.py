#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4 — one-shot strict transfer validation of the frozen P3 fallback.

Only two directions:
  A -> B: train A old 485 supported; test B 146 recovered-pair samples.
  B -> A: train B old 485 supported; test A 146 recovered-pair samples.

The classifier is the unchanged existing M10 LDA (fit_predict_lda), source-only
standardization, fixed parameters.  Fallback features are the frozen P3 joint
sweep selection (min 30 groups, span >=20 C, R1/R2 accepted >=0.90).  For a
target sensor that was already supported, production features are used; only
previously unsupported target sensors use joint fallback.  Recovered samples
never enter source training.  Target labels are read only after predictions are
written and fixed.

No production changes, no cache rebuild, no raw audit, no new classifier.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_p2_support_discriminability as p2  # noqa: E402
import audit_p3_joint_sweep_acquisition as p3  # noqa: E402
from run_m10_physics_benchmark import fit_predict_lda  # noqa: E402
from src.torch_native.m10_physics_features import extract_m10_features  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import _build_phase_curve, load_feature_pipeline_config  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

PACK = "Pack_4"
SENSORS = ("A", "B")
CLASSES = p2.CLASSES
PACKAGE = PROJECT_ROOT / "artifacts/p4_fallback_transfer_validation_20261222"
P3_BASE = PROJECT_ROOT / "artifacts/p3_joint_sweep_acquisition_audit_20261222"
MANIFEST_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
M10_METRICS_PATH = PROJECT_ROOT / "reports/m10_physics_features_20261222/m10_cross_sensor_metrics.csv"
M10_FEATURE_DIR = PROJECT_ROOT / "data/processed/m10_physics_20261222"
FALLBACK_CONSTRAINTS = dict(p3.PRIMARY)  # frozen: min 30 groups, span 20 C, R1/R2 >=0.90


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor, dtype: torch.dtype = torch.float32) -> str:
    import hashlib
    data = tensor.detach().to("cpu", dtype=dtype).contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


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
        self.path = path
        self._stream = path.open("a", encoding="utf-8")
        self.t0 = time.perf_counter()

    def log(self, message: str) -> None:
        line = f"[{utc_now()}] (+{time.perf_counter() - self.t0:.1f}s) {message}"
        print(line, flush=True)
        self._stream.write(line + "\n")
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


def accuracy_from_metrics(metrics: dict[str, Any]) -> float:
    confusion = metrics["confusion_matrix"]
    total = sum(sum(row) for row in confusion)
    correct = sum(confusion[i][i] for i in range(len(confusion)))
    return correct / total if total else 0.0


def production_target_features(sample_id: str, sensor: str, data_root: Path, manifest_by_id: dict[str, dict[str, str]], config, expected_feature_names: list[str], logger: Logger) -> tuple[torch.Tensor, dict[str, Any]]:
    measurement = manifest_by_id[sample_id]
    source_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
    grouped = normalize_timestamp_groups_csv(source_path, encoding="utf-8-sig", repair_policy=config.spec.csv_repair_policy)
    segmented = segment_timestamp_groups(
        grouped, tie_break_policy=config.spec.sweep_tie_break_policy,
        threshold_c=config.spec.direction_threshold_c, max_timestamp_gap_ms=config.max_timestamp_gap_ms,
    )
    if not segmented.feature_ready:
        raise RuntimeError(f"Supported target counterpart is not feature_ready: {sample_id} {sensor}")
    segments = {segment.phase: segment for segment in segmented.segments}
    curves = torch.zeros((3, 2, 4, 100), dtype=torch.float32)
    masks = torch.zeros((3, 2, 4, 100), dtype=torch.bool)
    for phase_index, phase in enumerate(("purge", "analyte", "air")):
        segment = segments[phase]
        for direction_index, direction in enumerate(("cooling", "heating")):
            curve = _build_phase_curve(segment, direction, config)
            for active_index, channel_index in enumerate((0, 1, 10, 11)):
                curves[phase_index, direction_index, active_index] = curve.values[channel_index].float()
                masks[phase_index, direction_index, active_index] = curve.feature_mask[channel_index]
    common = masks[0, 0, 0] & masks[1, 0, 0] & masks[2, 0, 0] & masks[0, 1, 0] & masks[1, 1, 0] & masks[2, 1, 0] & masks[0, 0, 1] & masks[1, 0, 1] & masks[2, 0, 1] & masks[0, 1, 1] & masks[1, 1, 1] & masks[2, 1, 1]
    features, names, _ = extract_m10_features(curves[None, ...], masks[None, ...])
    if list(names) != expected_feature_names:
        raise RuntimeError("Production target feature-name order does not match M10.")
    features = features[0].float()
    if features.shape[0] != 255 or not bool(torch.isfinite(features).all()):
        raise RuntimeError(f"Invalid production target feature vector: {sample_id} {sensor}")
    return features, {"feature_source": "production_supported", "common_support": int(common.sum().item()), "feature_sha256": tensor_sha256(features)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=r"C:\Users\User\Desktop\Датасеты для хакатона")
    parser.add_argument("--out", default=str(PACKAGE))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    data_root = Path(args.data_root).expanduser().resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing P4 output: {out}")
    out.mkdir(parents=True)
    for folder in ("checks", "features", "predictions", "metrics", "diagnostics"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    logger = Logger(out / "diagnostics/execution.log")
    logger.log(f"P4 one-shot fallback transfer validation start {out}")
    manifest_by_id = {row["sample_id"]: row for row in p2.read_csv(MANIFEST_PATH)}
    base_config = load_feature_pipeline_config(str(PROJECT_ROOT / "configs/pt004_provisional_pipeline.json"))
    config = base_config.resolve_for_pack(PACK)
    sensor_status = {(row["sample_id"], row["sensor"]): row["status"] for row in p2.read_csv(PROJECT_ROOT / "data/processed/pt004_7class_Pack_4_20261220/sensor_feature_manifest.csv")}
    p3_pairs = [row for row in p2.read_csv(P3_BASE / "pack4_support/recovery/pair_retention_joint.csv") if row["coverage_mode"] == "strict_both_directions" and row["pair_recovered"] == "True"]
    p3_recovered = p2.read_csv(P3_BASE / "pack4_support/recovery/joint_recovery_rows.csv")
    target_ids = sorted(row["sample_id"] for row in p3_pairs)
    if len(target_ids) != 146:
        raise RuntimeError(f"Expected 146 recovered pairs, got {len(target_ids)}")
    recovered_sensor_set = {(row["sample_id"], row["sensor"]) for row in p3_recovered}
    if not all(sid in target_ids for sid, _ in recovered_sensor_set):
        raise RuntimeError("P3 recovered sensor is outside the 146 target pairs.")

    # Source caches: old 485 supported samples; read-only, hash and provenance.
    source_cache = {sensor: p2.load_m10_features(PACK, sensor) for sensor in SENSORS}
    expected_feature_names = list(source_cache["A"]["feature_names"])
    source_ids = {sensor: list(source_cache[sensor]["sample_ids"]) for sensor in SENSORS}
    source_labels = {sensor: source_cache[sensor]["labels"].long() for sensor in SENSORS}
    source_features = {sensor: source_cache[sensor]["features"].float() for sensor in SENSORS}
    if set(source_ids["A"]) != set(source_ids["B"]) or len(source_ids["A"]) != 485:
        raise RuntimeError("Old 485 source cohort mismatch between sensors.")
    if set(source_ids["A"]) & set(target_ids):
        raise RuntimeError("Source old-485 sample IDs overlap target 146 recovered pairs.")
    if any(len(source_features[s]) != 485 for s in SENSORS):
        raise RuntimeError("Source feature count is not 485.")
    source_hashes = {sensor: tensor_sha256(source_features[sensor]) for sensor in SENSORS}
    old_metrics = {}
    for row in p2.read_csv(M10_METRICS_PATH):
        if row["pack"] == PACK and row["model"] == "LDA_shrinkage" and row["seed"] == "42":
            old_metrics[row["direction"]] = row

    # Recompute frozen P3 fallback features for the 152 recovered sensors only.
    target_feature_dict: dict[tuple[str, str], torch.Tensor] = {}
    target_feature_meta: dict[tuple[str, str], dict[str, Any]] = {}
    recovered_counter = 0
    for row in p3_recovered:
        sample_id, sensor = row["sample_id"], row["sensor"]
        record = {"sample_id": sample_id, "sensor": sensor, "class_label": row["class_label"]}
        result = p3.extract_joint_record(record, data_root, manifest_by_id, config, FALLBACK_CONSTRAINTS, logger)
        if not result["ok"] or result.get("features") is None or not result["recovered_both"]:
            raise RuntimeError(f"Frozen P3 fallback failed on recovered sensor: {sample_id} {sensor}")
        feature = result["features"][0].float() if result["features"].ndim > 1 else result["features"].float()
        if feature.shape[0] != 255 or not bool(torch.isfinite(feature).all()):
            raise RuntimeError(f"Invalid P3 fallback feature vector: {sample_id} {sensor}")
        target_feature_dict[(sample_id, sensor)] = feature
        target_feature_meta[(sample_id, sensor)] = {"feature_source": "p3_joint_fallback", "common_support_cooling": result["common_support_by_direction"][0], "common_support_heating": result["common_support_by_direction"][1], "feature_sha256": tensor_sha256(feature)}
        recovered_counter += 1
    if recovered_counter != 152:
        raise RuntimeError(f"Expected 152 P3 fallback sensors, got {recovered_counter}")
    logger.log(f"Recomputed frozen P3 fallback features: {recovered_counter} sensor records")

    # Target sensor feature for each of the 146 pairs: fallback if unsupported, production if supported.
    needed_counters = Counter()
    for sample_id in target_ids:
        for sensor in SENSORS:
            if (sample_id, sensor) in target_feature_dict:
                needed_counters["p3_joint_fallback"] += 1
                continue
            if sensor_status.get((sample_id, sensor)) != "ok":
                raise RuntimeError(f"Target sensor neither recovered fallback nor supported counterpart: {sample_id} {sensor}")
            feature, meta = production_target_features(sample_id, sensor, data_root, manifest_by_id, config, expected_feature_names, logger)
            target_feature_dict[(sample_id, sensor)] = feature
            target_feature_meta[(sample_id, sensor)] = meta
            needed_counters["production_supported"] += 1
    if needed_counters["p3_joint_fallback"] != 152 or needed_counters["production_supported"] != 140:
        raise RuntimeError(f"Unexpected target feature composition: {dict(needed_counters)}")
    if len(target_feature_dict) != 292:
        raise RuntimeError("Target feature dict must contain 292 sensor records (146 pairs x 2).")
    logger.log(f"Target feature composition: {dict(needed_counters)}; 292 sensor records for 146 pairs")

    # Check that production extraction matches existing M10 features for old supported samples.
    compatibility = []
    for sensor in SENSORS:
        old_row = next(row for row in p2.read_csv(MANIFEST_PATH) if row["sample_id"] == source_ids[sensor][0])
        prod_feature, prod_meta = production_target_features(old_row["sample_id"], sensor, data_root, manifest_by_id, config, expected_feature_names, logger)
        expected = source_features[sensor][0]
        max_abs = float((prod_feature - expected).abs().max().item())
        compatibility.append({"sample_id": old_row["sample_id"], "sensor": sensor, "production_rebuild_max_abs_diff_vs_m10": max_abs, "production_sha256": prod_meta["feature_sha256"], "m10_sha256": tensor_sha256(expected), "exact_match": max_abs < 1e-6})
    if not all(item["exact_match"] for item in compatibility):
        raise RuntimeError(f"Production feature extraction does not reproduce M10: {compatibility}")

    # Fixed predictions BEFORE any target label access.
    predictions_fixed = []
    target_feature_rows = []
    for direction, source_sensor, target_sensor in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        x_train = source_features[source_sensor].numpy().astype("float64")
        y_train = source_labels[source_sensor].numpy().astype("int64")
        if x_train.shape != (485, 255):
            raise RuntimeError(f"Unexpected source matrix for {direction}: {x_train.shape}")
        target_matrix = torch.stack([target_feature_dict[(sample_id, target_sensor)] for sample_id in target_ids], dim=0)
        if target_matrix.shape != (146, 255) or not bool(torch.isfinite(target_matrix).all()):
            raise RuntimeError(f"Unexpected target matrix for {direction}: {target_matrix.shape}")
        # Existing unchanged M10 LDA; source-only standardization; no target labels used.
        y_pred = fit_predict_lda(x_train, y_train, target_matrix.numpy().astype("float64"), seed=42)
        if len(y_pred) != 146:
            raise RuntimeError("Prediction length mismatch.")
        for sample_id, predicted in zip(target_ids, y_pred.tolist()):
            predictions_fixed.append({
                "direction": direction, "source_sensor": source_sensor, "target_sensor": target_sensor,
                "sample_id": sample_id, "predicted_class_index": int(predicted), "predicted_class": CLASSES[int(predicted)],
                "target_feature_source": target_feature_meta[(sample_id, target_sensor)]["feature_source"],
            })
            target_feature_rows.append({
                "direction": direction, "target_sensor": target_sensor, "sample_id": sample_id,
                "target_feature_source": target_feature_meta[(sample_id, target_sensor)]["feature_source"],
                "common_support_cooling": target_feature_meta[(sample_id, target_sensor)].get("common_support_cooling"),
                "common_support_heating": target_feature_meta[(sample_id, target_sensor)].get("common_support_heating"),
                "feature_sha256": target_feature_meta[(sample_id, target_sensor)]["feature_sha256"],
            })
    write_csv(out / "predictions/predictions_fixed.csv", predictions_fixed)
    write_csv(out / "features/target_feature_manifest.csv", target_feature_rows)
    logger.log("Predictions fixed and written before target-label scoring")

    # Target labels only now, for final scoring.
    target_labels = torch.tensor([p2.class_index(manifest_by_id[sample_id]["class_label"]) for sample_id in target_ids], dtype=torch.long)
    target_label_name = [manifest_by_id[sample_id]["class_label"] for sample_id in target_ids]
    if len(set(target_label_name)) != 7:
        raise RuntimeError("Target 146 pairs do not cover all 7 classes.")
    target_support = Counter(target_labels.tolist())

    metrics_rows = []
    confusion_rows = []
    prediction_rows = []
    for direction in ("A_to_B", "B_to_A"):
        rows = [row for row in predictions_fixed if row["direction"] == direction]
        pred = torch.tensor([row["predicted_class_index"] for row in rows], dtype=torch.long)
        if [row["sample_id"] for row in rows] != target_ids:
            raise RuntimeError("Prediction order mismatch.")
        m = p2.classification_metrics(target_labels, pred)
        m["accuracy"] = accuracy_from_metrics(m)
        metrics_rows.append({
            "direction": direction, "n": m["n"], "balanced_accuracy": round(m["balanced_accuracy"], 6), "accuracy": round(m["accuracy"], 6),
            "macro_f1": round(m["macro_f1"], 6), "per_class_recall": json.dumps([round(v, 6) for v in m["per_class_recall"]]),
            "per_class_f1": json.dumps([round(v, 6) for v in m["per_class_f1"]]), "support": json.dumps(m["support"]),
            "confusion_matrix": json.dumps(m["confusion_matrix"]),
            "feature_sources": json.dumps(dict(Counter(row["target_feature_source"] for row in rows))),
        })
        for true_index, row in enumerate(m["confusion_matrix"]):
            confusion_rows.append({"direction": direction, "true_index": true_index, "true_class": CLASSES[true_index], "counts": json.dumps(row), **{f"pred_{CLASSES[j]}": row[j] for j in range(7)}})
        for sample_id, truth, prediction, row in zip(target_ids, target_labels.tolist(), pred.tolist(), rows):
            prediction_rows.append({"direction": direction, "sample_id": sample_id, "target_sensor": row["target_sensor"], "true_class": CLASSES[int(truth)], "predicted_class": CLASSES[int(prediction)], "correct": int(truth) == int(prediction), "target_feature_source": row["target_feature_source"]})
    write_csv(out / "metrics/p4_transfer_metrics.csv", metrics_rows)
    write_csv(out / "metrics/p4_confusion_by_direction.csv", confusion_rows)
    write_csv(out / "metrics/p4_per_sample_scored.csv", prediction_rows)

    baseline = {}
    for direction in ("A_to_B", "B_to_A"):
        row = old_metrics.get(direction)
        if row is None:
            raise RuntimeError(f"Missing historical M10 baseline: {direction}")
        baseline[direction] = {
            "balanced_accuracy": float(row["balanced_accuracy"]),
            "per_class_recall": json.loads(row["per_class_recall"]),
            "support": json.loads(row["support"]),
            "confusion_matrix": json.loads(row["confusion_matrix"]),
            "n_train": int(row["n_train"]), "n_eval": int(row["n_eval"]),
            "note": "historical Pack_4 M10 LDA strict transfer on old 485-pair target cohort; not the same target IDs as P4 146 recovered pairs",
        }
    checks = {
        "source_old_485_ids": {sensor: len(source_ids[sensor]) for sensor in SENSORS},
        "source_old_485_feature_sha256": source_hashes,
        "source_old_485_feature_unchanged_check": "read-only M10 cache; hashes recorded; production rebuild of first source sample per sensor matches M10 exactly",
        "production_rebuild_compatibility": compatibility,
        "source_target_sample_id_overlap": len(set(source_ids["A"]) & set(target_ids)),
        "target_pair_count": len(target_ids),
        "target_sensor_feature_composition": dict(needed_counters),
        "target_feature_count": len(target_feature_dict),
        "target_feature_dim": 255,
        "expected_feature_names_match": True,
        "target_feature_finite": True,
        "target_labels_accessed_before_predictions_fixed": False,
        "target_labels_used_for_fit": False,
        "target_features_used_for_fit": False,
        "target_calibration_used": False,
        "recovered_used_in_source_training": False,
        "classifier": "existing M10 fit_predict_lda (LDA_shrinkage), seed=42, source-only standardization, unchanged",
        "fallback_constraints": FALLBACK_CONSTRAINTS,
        "fallback_feature_source": "frozen P3 joint sweep selection (recomputed from P3 recovery rows because P3 artifacts did not persist tensor features)",
        "target_label_column_used_only_for_final_scoring": True,
        "old_485_preserved": True,
        "production_changed": False,
        "new_classifier": False,
    }
    write_json(out / "checks/p4_checks.json", checks)
    summary = {
        "audit": "p4_fallback_transfer_validation_20261222",
        "status": "COMPLETE",
        "created_at_utc": utc_now(),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "branch": None, "head": None,
        "protocol": "one-shot strict transfer: A old 485 -> B 146 recovered-pair targets; B old 485 -> A 146 recovered-pair targets; source-only training; unchanged M10 LDA; target labels only after predictions fixed",
        "target_cohort": {"n_pairs": 146, "n_sensors": 292, "class_support_canonical": [int(target_support.get(i, 0)) for i in range(7)], "note": "146 pairs recovered in P3 strict both-directions; different class support/IDs than historical 485-pair target cohort"},
        "fallback_constraints": FALLBACK_CONSTRAINTS,
        "checks": checks,
        "historical_m10_baseline": baseline,
        "p4_metrics": metrics_rows,
        "limitations": [
            "P4 target cohort (146 recovered pairs) differs from the historical M10 baseline target cohort (old 485 pairs); the historical .24235/.153707 are contextual, not same-ID paired comparisons.",
            "P4 target features for supported counterpart sensors use production features; only previously unsupported target sensors use joint fallback. This follows the frozen P3 fallback branch.",
            "146 pairs were selected by P3 source-only support recovery, not by target labels; target labels were used only for final metrics.",
            "No target labels/features entered fit or selection; source training used only A/B old 485 respectively.",
        ],
    }
    write_json(out / "audit_summary.json", summary)
    write_json(out / "experiment_manifest.json", {
        "audit": summary["audit"], "status": "COMPLETE", "created_at_utc": summary["created_at_utc"], "runtime_seconds": summary["runtime_seconds"],
        "inputs": {
            "p3_report": str(PROJECT_ROOT / "reports/p3_joint_sweep_acquisition_audit_20261222.md"),
            "p3_pair_retention": {"path": str(P3_BASE / "pack4_support/recovery/pair_retention_joint.csv"), "sha256": sha256_file(P3_BASE / "pack4_support/recovery/pair_retention_joint.csv")},
            "p3_recovery_rows": {"path": str(P3_BASE / "pack4_support/recovery/joint_recovery_rows.csv"), "sha256": sha256_file(P3_BASE / "pack4_support/recovery/joint_recovery_rows.csv")},
            "m10_metrics": {"path": str(M10_METRICS_PATH), "sha256": sha256_file(M10_METRICS_PATH)},
            "manifest": {"path": str(MANIFEST_PATH), "sha256": sha256_file(MANIFEST_PATH)},
            "m10_pack4_features": {sensor: {"path": str(M10_FEATURE_DIR / f"Pack_4_{sensor}.pt"), "sha256": sha256_file(M10_FEATURE_DIR / f"Pack_4_{sensor}.pt")} for sensor in SENSORS},
        },
        "fallback_constraints": FALLBACK_CONSTRAINTS,
        "notes": "Frozen P3 fallback features recomputed for recovered target sensors only; old 485 source features read-only. No production changes; no commit/push.",
    })
    logger.log("P4 validation complete; status=COMPLETE")
    print(json.dumps({"out": str(out), "runtime_seconds": summary["runtime_seconds"]}, ensure_ascii=False))
    logger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
