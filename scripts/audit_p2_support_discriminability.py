#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 — Pack_4 support recovery & A2/A5/A6 class separability audit.

Read-only research audit. It reuses existing M10 caches, phase caches, OOF
predictions and fixed date folds. It does not change production preprocessing,
raw data, caches, configs or models and does not train neural networks.

Track A: exact taxonomy of Pack_4 no_feature_support from the existing census;
bounded nearest-temperature matching on selected production sweeps (no
extrapolation, fixed grid-step tolerances); source-only Pack_4 OOF impact.

Track B: confusion/date/sensor diagnostics and controlled M10 feature-group
ablations plus an unused-channel (X[36,100]) summary-feature ablation and
feature-level effect-size/date-drift analysis for A2/A5/A6.

No NumPy/SciPy/sklearn in the compute path. Target labels/features are never
used for fitting or variant selection; source-only OOF is used for diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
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

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.m10_physics_features import extract_m10_features  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import (  # noqa: E402
    _CurveFailure,
    _build_phase_curve,
    load_feature_pipeline_config,
)
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
FOCUS = ("Analyte_2", "Analyte_5", "Analyte_6")
PACK4 = "Pack_4"
EXPECTED_PAIRS = 415
SEEDS = (42, 43, 44)
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float32)
GRID_STEP_C = float((GRID[-1] - GRID[0]) / (GRID.numel() - 1))
TOLERANCES = (1, 2, 3)  # grid steps; primary tolerance is 2 (~4.6 C)
PRIMARY_TOLERANCE = 2
M10_FEATURE_DIR = PROJECT_ROOT / "data/processed/m10_physics_20261222"
M10_PHASE_DIR = PROJECT_ROOT / "data/processed/m10_phase_20261222"
M8_PHASE_DIR = PROJECT_ROOT / "data/processed/m8_phase_20261221"
MANIFEST_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
FOLD_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv"
CENSUS_PATH = PROJECT_ROOT / "reports/p6_pack4_no_support_census_20261221.json"
M10_OOF_PATH = PROJECT_ROOT / "reports/m10_physics_features_20261222/m10_same_sensor_oof_predictions.csv"
M10_METRICS_PATH = PROJECT_ROOT / "reports/m10_physics_features_20261222/m10_same_sensor_metrics.csv"
P1_BASE = PROJECT_ROOT / "artifacts/phase_label_ceiling_audit_20261222"
NATURE = "P2 research audit; production unchanged; strict zero-shot context; target labels/features not used for fit or selection."


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    import hashlib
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


def class_index(value: str) -> int:
    return CLASSES.index(value.split("::")[-1])


def classification_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, Any]:
    y_true = y_true.to(torch.long).cpu()
    y_pred = y_pred.to(torch.long).cpu()
    confusion = torch.zeros((7, 7), dtype=torch.long)
    for truth, predicted in zip(y_true.tolist(), y_pred.tolist()):
        confusion[int(truth), int(predicted)] += 1
    support = confusion.sum(dim=1)
    recall = torch.where(support > 0, confusion.diagonal().float() / support.clamp(min=1).float(), torch.zeros(7))
    precision = torch.where(confusion.sum(dim=0) > 0, confusion.diagonal().float() / confusion.sum(dim=0).clamp(min=1).float(), torch.zeros(7))
    f1 = torch.where((precision + recall) > 0, 2 * precision * recall / (precision + recall).clamp(min=1e-9), torch.zeros(7))
    return {
        "n": int(y_true.numel()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_recall": [float(v) for v in recall.tolist()],
        "per_class_f1": [float(v) for v in f1.tolist()],
        "support": [int(v) for v in support.tolist()],
        "confusion_matrix": [[int(v) for v in row] for row in confusion.tolist()],
    }


def lda_predict_torch(x_train: torch.Tensor, y_train: torch.Tensor, x_eval: torch.Tensor) -> torch.Tensor:
    xtr = x_train.to(torch.float64)
    xev = x_eval.to(torch.float64)
    mean = xtr.mean(dim=0)
    std = xtr.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    xtr = (xtr - mean) / std
    xev = (xev - mean) / std
    dim = xtr.shape[1]
    means = torch.zeros((7, dim), dtype=torch.float64)
    pooled = torch.zeros((dim, dim), dtype=torch.float64)
    total = 0
    for class_id in range(7):
        rows = xtr[y_train == class_id]
        if rows.shape[0] > 0:
            means[class_id] = rows.mean(dim=0)
        if rows.shape[0] > 1:
            centered = rows - rows.mean(dim=0, keepdim=True)
            pooled += centered.T @ centered
            total += rows.shape[0] - 1
    pooled = pooled / max(1, total)
    covariance = 0.8 * pooled + 0.2 * torch.diag(torch.diag(pooled)) + torch.eye(dim, dtype=torch.float64) * 1e-4
    inverse = torch.linalg.inv(covariance)
    scores = xev @ inverse @ means.T - 0.5 * torch.sum(means @ inverse * means, dim=1)
    return scores.argmax(dim=1).to(torch.long)


def oof_predict(features: torch.Tensor, labels: torch.Tensor, dates: list[str], test_dates: list[str]) -> torch.Tensor:
    predicted = torch.full_like(labels, -1)
    for test_date in test_dates:
        eval_mask = torch.tensor([date == test_date for date in dates], dtype=torch.bool)
        train_mask = ~eval_mask
        if not bool(eval_mask.any()) or not bool(train_mask.any()):
            continue
        predicted[eval_mask] = lda_predict_torch(features[train_mask], labels[train_mask], features[eval_mask])
    if bool((predicted < 0).any()):
        raise RuntimeError("Some source samples were not predicted by OOF folds.")
    return predicted


def load_phase_cache(pack: str, sensor: str) -> dict[str, Any]:
    path = (M8_PHASE_DIR if pack == PACK4 else M10_PHASE_DIR) / f"{pack}_{sensor}.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def load_m10_features(pack: str, sensor: str) -> dict[str, Any]:
    return torch.load(M10_FEATURE_DIR / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)


def test_dates_by_pack(fold_rows: list[dict[str, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for row in fold_rows:
        if row["test_date"] not in out[row["pack"]]:
            out[row["pack"]].append(row["test_date"])
    for pack in PACKS:
        out[pack] = sorted(out[pack])
    return out


# ---------------------------------------------------------------------------
# Track A: Pack_4 support recovery
# ---------------------------------------------------------------------------

def extract_nosupport_phase_curves(record: dict[str, Any], data_root: Path, manifest_by_id: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Extract selected-sweep phase curves for one no-support sensor record."""
    base_config = load_feature_pipeline_config(str(PROJECT_ROOT / "configs/pt004_provisional_pipeline.json"))
    config = base_config.resolve_for_pack(PACK4)
    sample_id = record["sample_id"]
    sensor = record["sensor"]
    measurement = manifest_by_id[sample_id]
    source_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
    grouped = normalize_timestamp_groups_csv(
        source_path,
        encoding="utf-8-sig",
        repair_policy=config.spec.csv_repair_policy,
    )
    segmented = segment_timestamp_groups(
        grouped,
        tie_break_policy=config.spec.sweep_tie_break_policy,
        threshold_c=config.spec.direction_threshold_c,
        max_timestamp_gap_ms=config.max_timestamp_gap_ms,
    )
    if not segmented.feature_ready:
        return {"ok": False, "reason": "segmentation_not_feature_ready", "curves": None, "masks": None}
    by_phase = {segment.phase: segment for segment in segmented.segments}
    active = (0, 1, 10, 11)  # R1, R2, R11, R12, same order as phase caches
    curves = torch.zeros((3, 2, 4, 100), dtype=torch.float32)
    masks = torch.zeros((3, 2, 4, 100), dtype=torch.bool)
    for phase_index, phase in enumerate(("purge", "analyte", "air")):
        for direction_index, direction in enumerate(("cooling", "heating")):
            try:
                curve = _build_phase_curve(by_phase[phase], direction, config)
            except _CurveFailure as exc:
                return {"ok": False, "reason": f"curve_failure:{phase}:{direction}:{exc.status.value}", "curves": None, "masks": None}
            for active_index, channel_index in enumerate(active):
                curves[phase_index, direction_index, active_index] = curve.values[channel_index].float()
                masks[phase_index, direction_index, active_index] = curve.feature_mask[channel_index]
    return {"ok": True, "reason": "ok", "curves": curves, "masks": masks}


def nearest_matched_curves(curves: torch.Tensor, masks: torch.Tensor, tolerance_steps: int) -> dict[str, Any]:
    """Bounded nearest-temperature matching on the canonical grid; no extrapolation."""
    n_phases, n_dirs, n_channels, n_grid = curves.shape
    out_curves = torch.zeros_like(curves)
    out_masks = torch.zeros_like(masks)
    common_by_direction = []
    for direction in range(n_dirs):
        for phase in range(n_phases):
            r1r2_support = masks[phase, direction, 0] & masks[phase, direction, 1]
            valid_indices = torch.nonzero(r1r2_support, as_tuple=False).flatten()
            if valid_indices.numel() == 0:
                continue
            positions = torch.arange(n_grid)
            distance = (positions[:, None] - valid_indices[None, :]).abs()
            nearest_pos = distance.argmin(dim=1)
            nearest_index = valid_indices[nearest_pos]
            within = distance.min(dim=1).values <= tolerance_steps
            for channel_index in range(n_channels):
                channel_available = masks[phase, direction, channel_index, nearest_index] & within
                out_curves[phase, direction, channel_index, channel_available] = curves[phase, direction, channel_index, nearest_index[channel_available]]
                out_masks[phase, direction, channel_index] = channel_available
        common_r1 = out_masks[0, direction, 0] & out_masks[1, direction, 0] & out_masks[2, direction, 0]
        common_r2 = out_masks[0, direction, 1] & out_masks[1, direction, 1] & out_masks[2, direction, 1]
        common_by_direction.append(int((common_r1 & common_r2).sum().item()))
    both_directions = all(value > 0 for value in common_by_direction)
    any_direction = any(value > 0 for value in common_by_direction)
    return {
        "curves": out_curves, "masks": out_masks,
        "common_support_by_direction": common_by_direction,
        "recovered_both_directions": both_directions,
        "recovered_any_direction": any_direction,
    }


def track_a(out: Path, data_root: Path, manifest_by_id: dict[str, dict[str, str]], logger: Logger) -> dict[str, Any]:
    census = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
    records = census["records"]
    fold_rows = read_csv(FOLD_PATH)
    folds = test_dates_by_pack(fold_rows)
    p4_test_dates = folds[PACK4]

    # Sensor/direction taxonomy from existing census (no raw reread).
    taxonomy_rows = []
    for record in records:
        for direction, detail in record["directions"].items():
            summary = detail["summary"]
            phases = detail["phases"]
            ranges = {phase: phases[phase]["kept_range"] for phase in ("purge", "analyte", "air")}
            gaps = {}
            for left, right in (("purge", "analyte"), ("purge", "air"), ("analyte", "air")):
                gaps[f"{left}_{right}_gap_c"] = round(max(0.0, max(ranges[left][0], ranges[right][0]) - min(ranges[left][1], ranges[right][1])), 4)
            channel_status = {}
            for channel in ("R1", "R2", "R11", "R12"):
                info = phases["purge"]["channels"].get(channel)
                if info is None:
                    channel_status[channel] = "absent"
                else:
                    channel_status[channel] = f"valid={info['raw_status_counts'].get('valid', 0)},grid={info['grid_support_count']}"
            taxonomy_rows.append({
                "sample_id": record["sample_id"], "sensor": record["sensor"], "class_label": record["class_label"],
                "direction": direction, "loss_stage": summary["loss_stage"],
                "phase_support_counts": json.dumps(summary["phase_temperature_support_counts"]),
                "pairwise_temperature_intersections": json.dumps(summary["pairwise_temperature_intersections"]),
                "common_temperature_support_count": summary["common_temperature_support_count"],
                "purge_kept_range": json.dumps(ranges["purge"]), "analyte_kept_range": json.dumps(ranges["analyte"]), "air_kept_range": json.dumps(ranges["air"]),
                "purge_support_count": phases["purge"]["temperature_grid_support_count"],
                "analyte_support_count": phases["analyte"]["temperature_grid_support_count"],
                "air_support_count": phases["air"]["temperature_grid_support_count"],
                "R1_support_direction": summary["R1_feature_support_count"],
                "R2_support_direction": summary["R2_feature_support_count"],
                "R1_R2_channel_status": json.dumps(channel_status),
                **gaps,
            })
    write_csv(out / "pack4_support/failure_taxonomy/no_support_sensor_directions.csv", taxonomy_rows)
    # Pair-level taxonomy.
    pair_map: dict[str, dict[str, Any]] = {}
    for record in records:
        entry = pair_map.setdefault(record["sample_id"], {"sample_id": record["sample_id"], "class_label": record["class_label"], "no_support_sensors": [], "classes": set()})
        entry["no_support_sensors"].append(record["sensor"])
    pair_rows = []
    for sample_id in sorted(pair_map):
        entry = pair_map[sample_id]
        pair_rows.append({
            "sample_id": sample_id, "class_label": entry["class_label"],
            "no_support_sensors": "|".join(sorted(entry["no_support_sensors"])),
            "both_sensors": len(entry["no_support_sensors"]) == 2,
            "n_no_support_sensors": len(entry["no_support_sensors"]),
        })
    write_csv(out / "pack4_support/failure_taxonomy/no_support_pairs.csv", pair_rows)
    by_sensor = Counter((row["sensor"], row["direction"], row["loss_stage"]) for row in taxonomy_rows)
    pairwise_any = Counter()
    for row in taxonomy_rows:
        pairwise = json.loads(row["pairwise_temperature_intersections"])
        pairwise_any[(row["sensor"], row["direction"], sum(1 for v in pairwise.values() if v > 0))] += 1
    taxonomy_summary = {
        "census_sensor_records": len(records),
        "unique_no_support_pairs": len(pair_rows),
        "sensor_records_by_sensor": dict(Counter(row["sensor"] for row in records)),
        "samples_with_both_sensors_no_support": sum(1 for row in pair_rows if row["both_sensors"]),
        "samples_with_one_sensor_no_support": sum(1 for row in pair_rows if not row["both_sensors"]),
        "all_segmentation_feature_ready": all(record["segmentation"]["feature_ready"] for record in records),
        "all_three_phases_present": all(record["segmentation"]["phase_sequence"] == ["purge", "analyte", "air"] for record in records),
        "loss_stage_by_sensor_direction": {f"{sensor}|{direction}|{stage}": count for (sensor, direction, stage), count in sorted(by_sensor.items())},
        "pairwise_nonzero_by_sensor_direction": {f"{sensor}|{direction}|n={n}": count for (sensor, direction, n), count in sorted(pairwise_any.items())},
        "causes": {
            "confirmed": "empty triple intersection of the production selected-sweep temperature masks (common_temperature_support_count=0 in all 155 no-support sensor directions); all 155 records are feature-ready with three phases, one cycle, no missing phases",
            "A_vs_B": "both sensors show the same failure mode; A is affected in 137 vs B 18 sensor records; B has 18 cooling + 18 heating empty common supports (one heating classified 'other' only because no pairwise intersection count >0); A has 137+137 empty common supports; 6 samples have both sensors no-support, 143 one sensor",
            "excluded": "channel mask impossibility was not the cause: R1/R2 have valid raw data and per-phase grid support; the common temperature intersection is already empty before channel masking",
            "selection_cause": "the production segmentation chooses the longest directional run per phase/direction; selected sweeps can sit at different temperature sub-ranges (e.g. purge 300-350 C vs analyte 213-271 C for Pack_4 A), so the canonical-grid masks are disjoint even though each phase has data; this is a sweep-selection/temperature-alignment interaction, not missing phase data",
        },
        "limitations": [
            *census.get("limitations", []),
            "census does not contain raw temperatures for unselected runs; bounded raw extraction was used only for candidate recovery",
        ],
    }
    write_json(out / "pack4_support/failure_taxonomy/support_taxonomy_summary.json", taxonomy_summary)
    logger.log(f"Track A taxonomy: records={len(records)} pairs={len(pair_rows)}; A/B=" + json.dumps(taxonomy_summary["sensor_records_by_sensor"]))

    # Bounded raw extraction for all no-support sensor records; smoke first 8 explicitly.
    logger.log("Track A raw extraction smoke: first 8 no-support sensor records")
    for record in records[:8]:
        result = extract_nosupport_phase_curves(record, data_root, manifest_by_id)
        logger.log(f"smoke {record['sample_id']} {record['sensor']} ok={result['ok']} reason={result['reason']}")
    raw_records: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        raw_records[f"{record['sample_id']}|{record['sensor']}"] = extract_nosupport_phase_curves(record, data_root, manifest_by_id)
        if index % 20 == 0 or index == len(records):
            logger.log(f"Track A raw extraction {index}/{len(records)}")
    raw_failures = {key: value["reason"] for key, value in raw_records.items() if not value["ok"]}
    if raw_failures:
        logger.log(f"Track A raw extraction failures: {json.dumps(raw_failures, ensure_ascii=False)}")

    # Old supported Pack_4 M10 features and labels/dates.
    supported: dict[str, dict[str, Any]] = {}
    for sensor in SENSORS:
        cache = load_m10_features(PACK4, sensor)
        supported[sensor] = {
            "sample_ids": list(cache["sample_ids"]), "labels": cache["labels"].long(),
            "dates": list(cache["dates"]), "features": cache["features"].float(),
        }
    old_ids = set(supported["A"]["sample_ids"])
    if old_ids != set(supported["B"]["sample_ids"]):
        raise RuntimeError("Pack_4 A/B supported sample IDs differ.")
    # Candidate recovery counts and features.
    recovery_rows = []
    recovered_features: dict[int, dict[str, dict[str, Any]]] = {tol: {sensor: {} for sensor in SENSORS} for tol in TOLERANCES}
    recovered_any_features: dict[int, dict[str, dict[str, Any]]] = {tol: {sensor: {} for sensor in SENSORS} for tol in TOLERANCES}
    for tolerance in TOLERANCES:
        sensor_recovered = defaultdict(set)
        sensor_any = defaultdict(set)
        direction_counts = defaultdict(int)
        for key, result in raw_records.items():
            if not result["ok"]:
                continue
            sample_id, sensor = key.split("|")
            matched = nearest_matched_curves(result["curves"], result["masks"], tolerance)
            if matched["recovered_any_direction"]:
                sensor_any[sensor].add(sample_id)
                features, _, _ = extract_m10_features(matched["curves"][None, ...], matched["masks"][None, ...])
                recovered_any_features[tolerance][sensor][sample_id] = features[0]
                if matched["recovered_both_directions"]:
                    sensor_recovered[sensor].add(sample_id)
                    recovered_features[tolerance][sensor][sample_id] = features[0]
                    direction_counts[tuple(matched["common_support_by_direction"])] += 1
        for sensor in SENSORS:
            for sample_id in sorted(sensor_any[sensor]):
                recovery_rows.append({"tolerance_steps": tolerance, "tolerance_c": round(tolerance * GRID_STEP_C, 3), "sample_id": sample_id, "sensor": sensor, "recovered_both_directions": sample_id in sensor_recovered[sensor], "recovered_any_direction": True})
        # pair recovery: all no-support sensors in the pair must be recovered; the counterpart must be supported.
        pair_recovered = 0
        for sample_id in pair_map:
            no_support = set(pair_map[sample_id]["no_support_sensors"])
            counterpart = [sensor for sensor in SENSORS if sensor not in no_support]
            ok = all(sample_id in sensor_recovered[sensor] for sensor in no_support)
            if counterpart:
                ok = ok and all(sample_id in old_ids for sensor in counterpart)
            if ok:
                pair_recovered += 1
        logger.log(f"Track A tolerance {tolerance} steps ({tolerance * GRID_STEP_C:.2f} C): strict-both A={len(sensor_recovered['A'])}/137 B={len(sensor_recovered['B'])}/18 pairs={pair_recovered}/149; any-direction A={len(sensor_any['A'])} B={len(sensor_any['B'])}")
    write_csv(out / "pack4_support/candidates/nearest_matching_recovery_rows.csv", recovery_rows)
    # Pair retention table and direction support details from raw records (adaptive baseline = 0).
    sensor_status = {}
    for row in read_csv(PROJECT_ROOT / "data/processed/pt004_7class_Pack_4_20261220/sensor_feature_manifest.csv"):
        sensor_status[(row["sample_id"], row["sensor"])] = row["status"]
    pair_retention_rows = []
    for coverage_mode in ("strict_both_directions", "any_direction"):
        for tolerance in TOLERANCES:
            sensor_recovered = defaultdict(set)
            for row in recovery_rows:
                if row["tolerance_steps"] == tolerance and (coverage_mode == "any_direction" or row["recovered_both_directions"]):
                    sensor_recovered[row["sensor"]].add(row["sample_id"])
            for sample_id in sorted(pair_map):
                no_support = set(pair_map[sample_id]["no_support_sensors"])
                counterpart = [sensor for sensor in SENSORS if sensor not in no_support]
                counterpart_ok = all(sensor_status.get((sample_id, sensor)) == "ok" for sensor in counterpart)
                ok = all(sample_id in sensor_recovered[sensor] for sensor in no_support) and counterpart_ok
                pair_retention_rows.append({"coverage_mode": coverage_mode, "tolerance_steps": tolerance, "sample_id": sample_id, "no_support_sensors": "|".join(sorted(no_support)), "pair_recovered": bool(ok), "counterpart_supported": counterpart_ok})
    write_csv(out / "pack4_support/candidates/pair_retention_by_tolerance.csv", pair_retention_rows)

    # Source-only Pack_4 OOF impact.
    evaluation_rows = []
    for tolerance in (0,) + TOLERANCES:
        modes = ("strict_both_directions",) if tolerance == 0 else ("strict_both_directions", "any_direction")
        for coverage_mode in modes:
            if tolerance == 0:
                recovered = {sensor: {} for sensor in SENSORS}
            elif coverage_mode == "strict_both_directions":
                recovered = recovered_features[tolerance]
            else:
                recovered = recovered_any_features[tolerance]
            for sensor in SENSORS:
                old = supported[sensor]
                old_features = old["features"].float()
                old_labels = old["labels"].long()
                old_dates = old["dates"]
                old_ids_list = old["sample_ids"]
                # fixed-contract old baseline (old train -> old eval)
                old_pred = oof_predict(old_features, old_labels, old_dates, p4_test_dates)
                old_metrics = classification_metrics(old_labels, old_pred)
                # expanded cohort
                rec_ids = sorted(recovered[sensor])
                if rec_ids:
                    rec_features = torch.stack([recovered[sensor][sid] for sid in rec_ids], dim=0)
                    rec_labels = torch.tensor([class_index(manifest_by_id[sid]["class_label"]) for sid in rec_ids], dtype=torch.long)
                    rec_dates = [manifest_by_id[sid]["measurement_date"] for sid in rec_ids]
                    all_features = torch.cat((old_features, rec_features), dim=0)
                    all_labels = torch.cat((old_labels, rec_labels), dim=0)
                    all_dates = list(old_dates) + rec_dates
                    expanded_pred = oof_predict(all_features, all_labels, all_dates, p4_test_dates)
                    expanded_metrics = classification_metrics(all_labels, expanded_pred)
                    old_under_pred = expanded_pred[:len(old_ids_list)]
                    old_under_metrics = classification_metrics(old_labels, old_under_pred)
                    rec_pred = expanded_pred[len(old_ids_list):]
                    rec_metrics = classification_metrics(rec_labels, rec_pred)
                else:
                    expanded_metrics = old_metrics
                    old_under_metrics = old_metrics
                    rec_metrics = None
                for cohort, metrics in (("old_fixed_train_old", old_metrics), ("old_under_expanded_train", old_under_metrics), ("expanded_all", expanded_metrics), ("recovered_only", rec_metrics)):
                    if metrics is None:
                        continue
                    evaluation_rows.append({
                        "coverage_mode": coverage_mode, "tolerance_steps": tolerance, "tolerance_c": round(tolerance * GRID_STEP_C, 3), "pack": PACK4, "sensor": sensor,
                        "cohort": cohort, "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
                        "macro_f1": round(metrics["macro_f1"], 6), "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]),
                        "A2_recall": round(metrics["per_class_recall"][2], 6), "A5_recall": round(metrics["per_class_recall"][5], 6), "A6_recall": round(metrics["per_class_recall"][6], 6),
                        "support": json.dumps(metrics["support"]),
                    })
    write_csv(out / "pack4_support/evaluation/source_only_oof_recovery.csv", evaluation_rows)
    evaluation_summary = []
    for tolerance in (0,) + TOLERANCES:
        for coverage_mode in (("strict_both_directions",) if tolerance == 0 else ("strict_both_directions", "any_direction")):
            subset = [row for row in evaluation_rows if row["tolerance_steps"] == tolerance and row["coverage_mode"] == coverage_mode]
            for cohort in ("old_fixed_train_old", "old_under_expanded_train", "expanded_all", "recovered_only"):
                rows = [row for row in subset if row["cohort"] == cohort]
                if not rows:
                    continue
                evaluation_summary.append({
                    "coverage_mode": coverage_mode, "tolerance_steps": tolerance, "tolerance_c": round(tolerance * GRID_STEP_C, 3), "cohort": cohort,
                    "n_total": sum(row["n"] for row in rows),
                    "mean_bacc_A_B": round(statistics.fmean([row["balanced_accuracy"] for row in rows]), 6),
                    "A2_mean_recall": round(statistics.fmean([row["A2_recall"] for row in rows]), 6),
                    "A5_mean_recall": round(statistics.fmean([row["A5_recall"] for row in rows]), 6),
                    "A6_mean_recall": round(statistics.fmean([row["A6_recall"] for row in rows]), 6),
                })
    write_csv(out / "pack4_support/evaluation/source_only_oof_recovery_summary.csv", evaluation_summary)
    # Recovery feature distribution summary vs old supported.
    dist_rows = []
    for tolerance in TOLERANCES:
        for sensor in SENSORS:
            rec = recovered_features[tolerance][sensor]
            if not rec:
                continue
            rec_tensor = torch.stack([rec[sid] for sid in sorted(rec)], dim=0)
            old_tensor = supported[sensor]["features"]
            mean_diff = (rec_tensor.mean(dim=0) - old_tensor.mean(dim=0)).abs()
            dist_rows.append({
                "tolerance_steps": tolerance, "sensor": sensor, "n_recovered": len(rec),
                "old_feature_mean_abs": round(float(old_tensor.abs().mean()), 6),
                "recovered_feature_mean_abs": round(float(rec_tensor.abs().mean()), 6),
                "mean_abs_feature_mean_difference": round(float(mean_diff.mean()), 6),
                "max_abs_feature_mean_difference": round(float(mean_diff.max()), 6),
                "recovered_feature_mean_l2": round(float(rec_tensor.mean(dim=0).norm()), 6),
                "old_feature_mean_l2": round(float(old_tensor.mean(dim=0).norm()), 6),
            })
    write_csv(out / "pack4_support/evaluation/recovered_feature_distribution_summary.csv", dist_rows)
    # Summary.
    t2 = [row for row in recovery_rows if row["tolerance_steps"] == PRIMARY_TOLERANCE and row["recovered_both_directions"]]
    t2_any = [row for row in recovery_rows if row["tolerance_steps"] == PRIMARY_TOLERANCE]
    t2_pairs_strict = [row for row in pair_retention_rows if row["coverage_mode"] == "strict_both_directions" and row["tolerance_steps"] == PRIMARY_TOLERANCE and row["pair_recovered"]]
    t2_pairs_any = [row for row in pair_retention_rows if row["coverage_mode"] == "any_direction" and row["tolerance_steps"] == PRIMARY_TOLERANCE and row["pair_recovered"]]
    summary = {
        "taxonomy": taxonomy_summary,
        "raw_extraction": {"total_nosupport_sensor_records": len(records), "successful": sum(1 for value in raw_records.values() if value["ok"]), "failures": raw_failures},
        "recovery": {
            f"tolerance_{tol}_steps": {
                "tolerance_c": round(tol * GRID_STEP_C, 3),
                "strict_both_directions": {"A": sum(1 for row in recovery_rows if row["tolerance_steps"] == tol and row["sensor"] == "A" and row["recovered_both_directions"]), "B": sum(1 for row in recovery_rows if row["tolerance_steps"] == tol and row["sensor"] == "B" and row["recovered_both_directions"])},
                "any_direction": {"A": sum(1 for row in recovery_rows if row["tolerance_steps"] == tol and row["sensor"] == "A"), "B": sum(1 for row in recovery_rows if row["tolerance_steps"] == tol and row["sensor"] == "B")},
                "pairs_recovered_strict": sum(1 for row in pair_retention_rows if row["coverage_mode"] == "strict_both_directions" and row["tolerance_steps"] == tol and row["pair_recovered"]),
                "pairs_recovered_any": sum(1 for row in pair_retention_rows if row["coverage_mode"] == "any_direction" and row["tolerance_steps"] == tol and row["pair_recovered"]),
            } for tol in TOLERANCES
        },
        "primary_tolerance": {
            "steps": PRIMARY_TOLERANCE, "c": round(PRIMARY_TOLERANCE * GRID_STEP_C, 3),
            "strict_both_directions_sensor_records": len(t2), "any_direction_sensor_records": len(t2_any),
            "pairs_recovered_strict": len(t2_pairs_strict), "pairs_recovered_any": len(t2_pairs_any),
        },
        "evaluation": evaluation_summary,
        "candidate_assessment": "see source_only_oof_recovery_summary.csv; expanded-cohort metrics include recovered samples and are not directly comparable to old-only metrics; old-under-expanded quantifies degradation of old supported pairs",
        "constraints": "no extrapolation; nearest grid support only; tolerance fixed in grid steps; strict recovery requires R1/R2 support in both directions; any-direction mode is a partial-support diagnostic; no target labels/features; no production change",
    }
    write_json(out / "pack4_support/evaluation/support_recovery_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Track B: A2/A5/A6 separability
# ---------------------------------------------------------------------------

def x_channel_summary_features(x: torch.Tensor, mask: torch.Tensor, channels: tuple[int, ...]) -> torch.Tensor:
    """Simple per-channel/direction summary features from X[36,100] + M_feature."""
    rows = []
    grid = GRID
    for direction in range(2):
        t = grid
        for channel in channels:
            values = x[direction * 18 + channel].float()
            valid = mask[direction, channel].bool() & torch.isfinite(values)
            count = int(valid.sum())
            if count == 0:
                rows.extend([0.0] * 10)
                continue
            v = values[valid]
            tv = t[valid]
            mean = float(v.mean())
            std = float(v.std(unbiased=False))
            abs_mean = float(v.abs().mean())
            maximum = float(v.max())
            minimum = float(v.min())
            absmax = float(v.abs().max())
            t_mean = float(tv.mean())
            t_var = float(tv.var(unbiased=False))
            slope = float(((tv - t_mean) * (v - mean)).mean() / t_var) if t_var > 1e-12 else 0.0
            endpoint = float(v[-1] - v[0]) if count > 1 else 0.0
            rows.extend([mean, std, abs_mean, maximum, minimum, absmax, slope, endpoint, count / 100.0, float(tv.max() - tv.min())])
    return torch.tensor(rows, dtype=torch.float32)


def track_b(out: Path, manifest_by_id: dict[str, dict[str, str]], logger: Logger) -> dict[str, Any]:
    fold_rows = read_csv(FOLD_PATH)
    folds = test_dates_by_pack(fold_rows)
    feature_caches = {(pack, sensor): load_m10_features(pack, sensor) for pack in PACKS for sensor in SENSORS}
    # Existing M10 OOF confusion / per-date / seed diagnostics (reuse saved predictions).
    oof_rows = [row for row in read_csv(M10_OOF_PATH) if row["model"] == "LDA_shrinkage"]
    oof = defaultdict(dict)
    for row in oof_rows:
        oof[(row["pack"], row["sensor"], row["seed"])][row["sample_id"]] = (row["true_class"], row["predicted_class"])
    confusion_rows = []
    pairwise_rows = []
    a5_date_rows = []
    for pack in PACKS:
        for sensor in SENSORS:
            mapping = oof[(pack, sensor, "42")]
            phase = load_phase_cache(pack, sensor)
            y_true = torch.tensor([CLASSES.index(mapping[sid][0]) for sid in phase["sample_ids"]], dtype=torch.long)
            y_pred = torch.tensor([CLASSES.index(mapping[sid][1]) for sid in phase["sample_ids"]], dtype=torch.long)
            metrics = classification_metrics(y_true, y_pred)
            confusion_rows.append({"pack": pack, "sensor": sensor, "seed": 42, "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6), "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]), "confusion_matrix": json.dumps(metrics["confusion_matrix"])})
            cm = torch.tensor(metrics["confusion_matrix"], dtype=torch.long)
            for true_class in range(7):
                support = int(cm[true_class].sum())
                for pred_class in range(7):
                    if true_class == pred_class:
                        continue
                    pairwise_rows.append({"pack": pack, "sensor": sensor, "true_class": CLASSES[true_class], "predicted_class": CLASSES[pred_class], "count": int(cm[true_class, pred_class]), "rate": round(int(cm[true_class, pred_class]) / support, 6) if support else 0.0})
            for test_date in folds[pack]:
                idx = [i for i, date in enumerate(phase["dates"]) if date == test_date]
                if not idx:
                    continue
                dm = classification_metrics(y_true[idx], y_pred[idx])
                a5_date_rows.append({"pack": pack, "sensor": sensor, "test_date": test_date, "n": dm["n"], "balanced_accuracy": round(dm["balanced_accuracy"], 6), "A5_recall": round(dm["per_class_recall"][5], 6), "A2_recall": round(dm["per_class_recall"][2], 6), "A6_recall": round(dm["per_class_recall"][6], 6)})
    write_csv(out / "class_separability/confusion/confusion_by_context.csv", confusion_rows)
    write_csv(out / "class_separability/confusion/pairwise_confusion_rates.csv", pairwise_rows)
    write_csv(out / "class_separability/confusion/A2_A5_A6_by_date.csv", a5_date_rows)

    # M10 group ablations.
    feature_names = list(load_m10_features("Pack_1", "A")["feature_names"])
    group_indices = {key: set(value) for key, value in load_m10_features("Pack_1", "A")["group_slices"].items()}
    def indices_where(predicate):
        return [i for i, name in enumerate(feature_names) if predicate(name)]
    def channel_set(name):
        return set(re.findall(r"R\d+", name))
    variants = {
        "all_255": list(range(255)),
        "no_masks": [i for i in range(255) if i not in group_indices["E_masks"]],
        "A_absolute_phase": sorted(group_indices["A_absolute_phase"]),
        "A_response_contrast": sorted(group_indices["A_response_contrast"]),
        "B_residual_response": sorted(group_indices["B_residual_response"]),
        "C_temperature_response": sorted(group_indices["C_temperature_response"]),
        "D_hysteresis": sorted(group_indices["D_hysteresis"]),
        "E_channel_interactions": sorted(group_indices["E_channel_interactions"]),
        "E_masks": sorted(group_indices["E_masks"]),
        "contrast_plus_residual": sorted(group_indices["A_response_contrast"] | group_indices["B_residual_response"]),
        "R1_only": indices_where(lambda name: channel_set(name) == {"R1"}),
        "R2_only": indices_where(lambda name: channel_set(name) == {"R2"}),
        "R1_R2_only": indices_where(lambda name: bool(channel_set(name)) and channel_set(name) <= {"R1", "R2"}),
        "R11_R12_only": indices_where(lambda name: bool(channel_set(name)) and channel_set(name) <= {"R11", "R12"}),
        "all_four_channels": indices_where(lambda name: bool(channel_set(name)) and channel_set(name) <= {"R1", "R2", "R11", "R12"}),
        "all_four_channels_plus_masks": indices_where(lambda name: bool(channel_set(name)) and channel_set(name) <= {"R1", "R2", "R11", "R12"}) + sorted(group_indices["E_masks"]),
        "cooling_only": indices_where(lambda name: name.startswith("cooling_")),
        "heating_only": indices_where(lambda name: name.startswith("heating_")),
        "cooling_heating": indices_where(lambda name: name.startswith("cooling_") or name.startswith("heating_")),
    }
    ablation_rows = []
    for variant, indices in variants.items():
        if not indices:
            continue
        for pack in PACKS:
            for sensor in SENSORS:
                cache = feature_caches[(pack, sensor)]
                x = cache["features"][:, indices].float()
                y = cache["labels"].long()
                dates = list(cache["dates"])
                pred = oof_predict(x, y, dates, folds[pack])
                metrics = classification_metrics(y, pred)
                cm = torch.tensor(metrics["confusion_matrix"], dtype=torch.long)
                def rate(a, b):
                    support = int(cm[a].sum())
                    return round(int(cm[a, b]) / support, 6) if support else 0.0
                ablation_rows.append({
                    "variant": variant, "n_features": len(indices), "pack": pack, "sensor": sensor,
                    "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
                    "macro_f1": round(metrics["macro_f1"], 6),
                    "A2_recall": round(metrics["per_class_recall"][2], 6), "A5_recall": round(metrics["per_class_recall"][5], 6), "A6_recall": round(metrics["per_class_recall"][6], 6),
                    "A2_to_A5": rate(2, 5), "A5_to_A2": rate(5, 2), "A5_to_A6": rate(5, 6), "A6_to_A5": rate(6, 5), "A1_to_A2": rate(1, 2),
                    "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]),
                })
        logger.log(f"Track B M10 group ablation {variant} done ({len(indices)} features)")
    write_csv(out / "class_separability/group_ablations/m10_group_ablation_per_context.csv", ablation_rows)
    ablation_summary = []
    for variant in variants:
        rows = [row for row in ablation_rows if row["variant"] == variant]
        if not rows:
            continue
        ablation_summary.append({
            "variant": variant, "n_features": rows[0]["n_features"], "n_contexts": len(rows),
            "mean_bacc": round(statistics.fmean([row["balanced_accuracy"] for row in rows]), 6),
            "sd_contexts": round(statistics.pstdev([row["balanced_accuracy"] for row in rows]), 6),
            "A2_mean_recall": round(statistics.fmean([row["A2_recall"] for row in rows]), 6),
            "A5_mean_recall": round(statistics.fmean([row["A5_recall"] for row in rows]), 6),
            "A6_mean_recall": round(statistics.fmean([row["A6_recall"] for row in rows]), 6),
            "macro_f1": round(statistics.fmean([row["macro_f1"] for row in rows]), 6),
            "mean_A2_to_A5": round(statistics.fmean([row["A2_to_A5"] for row in rows]), 6),
            "mean_A5_to_A2": round(statistics.fmean([row["A5_to_A2"] for row in rows]), 6),
            "mean_A5_to_A6": round(statistics.fmean([row["A5_to_A6"] for row in rows]), 6),
            "mean_A6_to_A5": round(statistics.fmean([row["A6_to_A5"] for row in rows]), 6),
            "mean_A1_to_A2": round(statistics.fmean([row["A1_to_A2"] for row in rows]), 6),
        })
    write_csv(out / "class_separability/group_ablations/m10_group_ablation_summary.csv", ablation_summary)

    # Additional-channel ablation on existing compensated X[36,100] all 17 channels.
    channel_groups = {
        "R1_R2": (0, 1),
        "R3_R10": tuple(range(6, 13)),  # zero-based R3..R10 = indices 2..9? R1=0, R2=1, R3=2..R10=9
        "R11_R12": (10, 11),
    }
    # Correct zero-based indices: R1=0,R2=1,R3=2,...,R10=9,R11=10,R12=11,R13=12..R17=16.
    channel_groups = {"R1_R2": (0, 1), "R3_R10": tuple(range(2, 10)), "R11_R12": (10, 11)}
    channel_variants = {
        "X_R1_R2": channel_groups["R1_R2"],
        "X_R3_R10": channel_groups["R3_R10"],
        "X_R11_R12": channel_groups["R11_R12"],
        "X_all_17": tuple(range(17)),
        "X_R1_R2_plus_R3_R10": (0, 1) + tuple(range(2, 10)),
        "X_all_four_active": (0, 1, 10, 11),
    }
    x_ablation_rows = []
    for pack in PACKS:
        feature_rows = read_feature_manifest(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220/feature_manifest.csv")
        mask_rows = read_csv(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220/feature_mask_manifest.csv")
        mask_map = {(row["sample_id"], row["sensor"]): row["feature_mask_file"] for row in mask_rows}
        manifest_rows = read_feature_manifest(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220/feature_manifest.csv")
        for sensor in SENSORS:
            cache = feature_caches[(pack, sensor)]
            id_to_index = {sid: i for i, sid in enumerate(cache["sample_ids"])}
            x_rows = []
            valid_rows = []
            kept_sample_ids = []
            for row in manifest_rows:
                sid = row["sample_id"]
                if sid not in id_to_index:
                    continue
                x = torch.load(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220" / row[f"feature_file_{sensor}"], map_location="cpu", weights_only=False)["features"].float()
                mask = torch.load(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220" / mask_map[(sid, sensor)], map_location="cpu", weights_only=False)["feature_mask"].bool()
                x_rows.append(x)
                valid_rows.append(mask)
                kept_sample_ids.append(sid)
            if not x_rows:
                continue
            # Reorder according to cache order; manifest order may differ.
            order = [kept_sample_ids.index(sid) for sid in cache["sample_ids"]]
            x_stack = torch.stack([x_rows[i] for i in order], dim=0)
            mask_stack = torch.stack([valid_rows[i] for i in order], dim=0)
            labels = cache["labels"].long()
            dates = list(cache["dates"])
            for variant, channels in channel_variants.items():
                features = torch.stack([x_channel_summary_features(x_stack[i], mask_stack[i], channels) for i in range(x_stack.shape[0])], dim=0)
                pred = oof_predict(features, labels, dates, folds[pack])
                metrics = classification_metrics(labels, pred)
                cm = torch.tensor(metrics["confusion_matrix"], dtype=torch.long)
                def rate(a, b):
                    support = int(cm[a].sum())
                    return round(int(cm[a, b]) / support, 6) if support else 0.0
                x_ablation_rows.append({
                    "variant": variant, "channels": ",".join(f"R{c + 1}" for c in channels), "n_features": features.shape[1],
                    "pack": pack, "sensor": sensor, "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
                    "macro_f1": round(metrics["macro_f1"], 6),
                    "A2_recall": round(metrics["per_class_recall"][2], 6), "A5_recall": round(metrics["per_class_recall"][5], 6), "A6_recall": round(metrics["per_class_recall"][6], 6),
                    "A2_to_A5": rate(2, 5), "A5_to_A2": rate(5, 2), "A5_to_A6": rate(5, 6), "A6_to_A5": rate(6, 5), "A1_to_A2": rate(1, 2),
                    "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]),
                })
        logger.log(f"Track B X channel ablation {pack} done")
    write_csv(out / "class_separability/group_ablations/x_channel_ablation_per_context.csv", x_ablation_rows)
    x_summary = []
    for variant in channel_variants:
        rows = [row for row in x_ablation_rows if row["variant"] == variant]
        if not rows:
            continue
        x_summary.append({
            "variant": variant, "channels": rows[0]["channels"], "n_features": rows[0]["n_features"], "n_contexts": len(rows),
            "mean_bacc": round(statistics.fmean([row["balanced_accuracy"] for row in rows]), 6),
            "sd_contexts": round(statistics.pstdev([row["balanced_accuracy"] for row in rows]), 6),
            "A2_mean_recall": round(statistics.fmean([row["A2_recall"] for row in rows]), 6),
            "A5_mean_recall": round(statistics.fmean([row["A5_recall"] for row in rows]), 6),
            "A6_mean_recall": round(statistics.fmean([row["A6_recall"] for row in rows]), 6),
            "macro_f1": round(statistics.fmean([row["macro_f1"] for row in rows]), 6),
            "mean_A2_to_A5": round(statistics.fmean([row["A2_to_A5"] for row in rows]), 6),
            "mean_A5_to_A2": round(statistics.fmean([row["A5_to_A2"] for row in rows]), 6),
            "mean_A5_to_A6": round(statistics.fmean([row["A5_to_A6"] for row in rows]), 6),
            "mean_A6_to_A5": round(statistics.fmean([row["A6_to_A5"] for row in rows]), 6),
        })
    write_csv(out / "class_separability/group_ablations/x_channel_ablation_summary.csv", x_summary)

    # Feature-level effect sizes for A2/A5/A6, date drift and sensor differences.
    effect_rows = []
    drift_rows = []
    sensor_rows = []
    group_summary = defaultdict(list)
    for pack in PACKS:
        for sensor in SENSORS:
            cache = feature_caches[(pack, sensor)]
            features = cache["features"].float()
            labels = cache["labels"].long()
            dates = list(cache["dates"])
            names = list(cache["feature_names"])
            groups = cache["group_slices"]
            feature_group = {}
            for group_name, indices in groups.items():
                for idx in indices:
                    feature_group[idx] = group_name
            for left, right in ((2, 5), (5, 6), (2, 6)):
                left_mask = labels == left
                right_mask = labels == right
                mean_l = features[left_mask].mean(dim=0)
                mean_r = features[right_mask].mean(dim=0)
                var_l = features[left_mask].var(dim=0, unbiased=False)
                var_r = features[right_mask].var(dim=0, unbiased=False)
                pooled = torch.sqrt((var_l + var_r) / 2.0).clamp(min=1e-8)
                d = (mean_l - mean_r) / pooled
                for idx in range(len(names)):
                    effect_rows.append({"pack": pack, "sensor": sensor, "class_a": CLASSES[left], "class_b": CLASSES[right], "feature": names[idx], "group": feature_group.get(idx, "?"), "cohen_d": round(float(d[idx]), 6), "abs_d": round(abs(float(d[idx])), 6), "mean_a": round(float(mean_l[idx]), 6), "mean_b": round(float(mean_r[idx]), 6)})
                    group_summary[(pack, sensor, CLASSES[left], CLASSES[right], feature_group.get(idx, "?"))].append(abs(float(d[idx])))
            # A5 date drift: normalized range of A5 feature means across dates.
            a5_rows = labels == 5
            a5_features = features[a5_rows]
            a5_dates = [date for date, label in zip(dates, labels.tolist()) if label == 5]
            for idx, name in enumerate(names):
                date_means = []
                for date in sorted(set(a5_dates)):
                    mask = torch.tensor([d == date for d in a5_dates], dtype=torch.bool)
                    date_means.append(float(a5_features[mask, idx].mean()))
                global_std = float(a5_features[:, idx].std(unbiased=False))
                drift = (max(date_means) - min(date_means)) / global_std if global_std > 1e-8 else 0.0
                drift_rows.append({"pack": pack, "sensor": sensor, "feature": name, "group": feature_group.get(idx, "?"), "a5_date_mean_range_c": round(max(date_means) - min(date_means), 6), "a5_global_std": round(global_std, 6), "a5_drift_normalized": round(drift, 6)})
            # Sensor A/B difference for same sample IDs.
            other = feature_caches[(pack, "B" if sensor == "A" else "A")]
            other_map = {sid: i for i, sid in enumerate(other["sample_ids"])}
            paired = [(i, other_map[sid]) for i, sid in enumerate(cache["sample_ids"]) if sid in other_map]
            if paired:
                left_idx = torch.tensor([p[0] for p in paired], dtype=torch.long)
                right_idx = torch.tensor([p[1] for p in paired], dtype=torch.long)
                diff = features[left_idx] - other["features"].float()[right_idx]
                mean_diff = diff.mean(dim=0)
                std_diff = diff.std(dim=0, unbiased=False).clamp(min=1e-8)
                for idx, name in enumerate(names):
                    sensor_rows.append({"pack": pack, "sensor": sensor, "opposite_sensor": "B" if sensor == "A" else "A", "feature": name, "group": feature_group.get(idx, "?"), "mean_signed_difference": round(float(mean_diff[idx]), 6), "standardized_difference": round(float(mean_diff[idx] / std_diff[idx]), 6), "n_pairs": len(paired)})
    write_csv(out / "class_separability/feature_analysis/feature_effect_sizes_A2_A5_A6.csv", effect_rows)
    write_csv(out / "class_separability/feature_analysis/A5_date_drift.csv", drift_rows)
    write_csv(out / "class_separability/feature_analysis/sensor_AB_feature_differences.csv", sensor_rows)
    group_effect_rows = [{"pack": key[0], "sensor": key[1], "class_a": key[2], "class_b": key[3], "group": key[4], "n_features": len(values), "mean_abs_cohen_d": round(statistics.fmean(values), 6), "p90_abs_cohen_d": round(sorted(values)[int(0.9 * (len(values) - 1))], 6)} for key, values in sorted(group_summary.items())]
    write_csv(out / "class_separability/feature_analysis/feature_group_effect_sizes.csv", group_effect_rows)
    # Top features per class pair (pooled across contexts by mean abs d).
    top_rows = []
    for left, right in ((2, 5), (5, 6), (2, 6)):
        grouped = defaultdict(list)
        for row in effect_rows:
            if row["class_a"] == CLASSES[left] and row["class_b"] == CLASSES[right]:
                grouped[(row["feature"], row["group"])].append(row["abs_d"])
        ranked = sorted(((statistics.fmean(values), feature, group) for (feature, group), values in grouped.items()), reverse=True)
        for rank, (mean_abs_d, feature, group) in enumerate(ranked[:20], start=1):
            top_rows.append({"class_a": CLASSES[left], "class_b": CLASSES[right], "rank": rank, "feature": feature, "group": group, "mean_abs_cohen_d": round(mean_abs_d, 6)})
    write_csv(out / "class_separability/feature_analysis/top_features_A2_A5_A6.csv", top_rows)
    # Summary of group effect sizes and A5 drift by group.
    group_drift = defaultdict(list)
    for row in drift_rows:
        group_drift[(row["pack"], row["sensor"], row["group"])].append(row["a5_drift_normalized"])
    drift_summary = [{"pack": key[0], "sensor": key[1], "group": key[2], "mean_normalized_range": round(statistics.fmean(values), 6), "max_normalized_range": round(max(values), 6)} for key, values in sorted(group_drift.items())]
    write_csv(out / "class_separability/feature_analysis/A5_date_drift_by_group.csv", drift_summary)
    summary = {
        "m10_group_ablation": ablation_summary,
        "x_channel_ablation": x_summary,
        "top_features": top_rows,
        "A5_drift_by_group": drift_summary,
        "notes": [
            "M10 group ablation uses existing 255-feature cache and fixed source-date folds; LDA deterministic; seed 42; target labels not used.",
            "X channel ablation uses compensated M0 X[36,100] summaries from pt004 caches; it tests unused R3-R10/R13-R17 channels and is diagnostic, not a production M0 replacement.",
            "Effect sizes are standardized mean differences; classifier confusion is not proof of physical indistinguishability.",
        ],
    }
    write_json(out / "class_separability/evaluation/class_separability_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=r"C:\Users\User\Desktop\Датасеты для хакатона")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "artifacts/p2_support_discriminability_20261222"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    data_root = Path(args.data_root).expanduser().resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit directory: {out}")
    out.mkdir(parents=True)
    for folder in (
        "pack4_support/inventory", "pack4_support/failure_taxonomy", "pack4_support/candidates", "pack4_support/evaluation",
        "class_separability/confusion", "class_separability/feature_analysis", "class_separability/group_ablations", "class_separability/evaluation",
        "diagnostics",
    ):
        (out / folder).mkdir(parents=True, exist_ok=True)
    logger = Logger(out / "diagnostics/execution.log")
    manifest_by_id = {row["sample_id"]: row for row in read_csv(MANIFEST_PATH)}
    # Input fingerprints.
    experiment_manifest = {
        "audit": "p2_support_discriminability_20261222",
        "status": "RUNNING",
        "created_at_utc": utc_now(),
        "data_root": str(data_root),
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST_PATH), "sha256": sha256_file(MANIFEST_PATH)},
            "fold_assignments": {"path": str(FOLD_PATH), "sha256": sha256_file(FOLD_PATH)},
            "pack4_no_support_census": {"path": str(CENSUS_PATH), "sha256": sha256_file(CENSUS_PATH)},
            "m10_same_sensor_oof": {"path": str(M10_OOF_PATH), "sha256": sha256_file(M10_OOF_PATH)},
            "m10_same_sensor_metrics": {"path": str(M10_METRICS_PATH), "sha256": sha256_file(M10_METRICS_PATH)},
            "p1_audit_summary": {"path": str(P1_BASE / "audit_summary.json"), "sha256": sha256_file(P1_BASE / "audit_summary.json")},
        },
        "protocol": {
            "strict_zero_shot_context": True,
            "target_labels_used_for_fit": False,
            "target_labels_used_for_selection": False,
            "target_features_used_for_fit": False,
            "target_labels_role": "not used in this audit; existing target references are not recomputed",
            "production_changes": False,
        },
        "models": {"classifier_reference": "M10 shrinkage LDA, 0.8 pooled + 0.2 diagonal + 1e-4 I, deterministic; fixed source-date folds; seed 42"},
        "tolerances": {"grid_steps": list(TOLERANCES), "primary_grid_steps": PRIMARY_TOLERANCE, "grid_step_c": GRID_STEP_C, "primary_tolerance_c": round(PRIMARY_TOLERANCE * GRID_STEP_C, 3)},
        "notes": NATURE,
    }
    write_json(out / "experiment_manifest.json", experiment_manifest)
    import subprocess
    def git_value(cmd: list[str]) -> str | None:
        try:
            return subprocess.run(["git", *cmd], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    experiment_manifest["branch"] = git_value(["branch", "--show-current"])
    experiment_manifest["head"] = git_value(["rev-parse", "HEAD"])
    status = git_value(["status", "--short"])
    experiment_manifest["git_status_short"] = status.splitlines() if status else []
    write_json(out / "experiment_manifest.json", experiment_manifest)
    logger.log(f"P2 audit start {out}")
    try:
        track_a_summary = track_a(out, data_root, manifest_by_id, logger)
        track_b_summary = track_b(out, manifest_by_id, logger)
        summary = {
            "audit": "p2_support_discriminability_20261222",
            "status": "COMPLETE",
            "created_at_utc": experiment_manifest["created_at_utc"],
            "completed_at_utc": utc_now(),
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "branch": experiment_manifest["branch"],
            "head": experiment_manifest["head"],
            "track_a_pack4_support": track_a_summary,
            "track_b_class_separability": {
                "m10_group_ablation": track_b_summary["m10_group_ablation"],
                "x_channel_ablation": track_b_summary["x_channel_ablation"],
                "top_features": track_b_summary["top_features"],
                "A5_drift_by_group": track_b_summary["A5_drift_by_group"],
            },
            "production_changed": False,
            "target_labels_used_for_fit": False,
            "target_labels_used_for_selection": False,
            "notes": [NATURE],
        }
        write_json(out / "audit_summary.json", summary)
        write_json(out / "experiment_manifest.json", {**experiment_manifest, "status": "COMPLETE", "completed_at_utc": summary["completed_at_utc"], "runtime_seconds": summary["runtime_seconds"]})
        logger.log("P2 audit complete; status=COMPLETE")
        print(json.dumps({"out": str(out), "runtime_seconds": summary["runtime_seconds"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(out / "experiment_manifest.json", {**experiment_manifest, "status": "FAILED", "failed_at_utc": utc_now(), "error": f"{type(exc).__name__}: {exc}"})
        logger.log(f"P2 audit FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
