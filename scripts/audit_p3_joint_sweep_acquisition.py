#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P3 — Joint sweep selection & acquisition-state audit.

Track A: enumerate real directional sweep candidates inside the production
PhaseSegments (same segmentation/threshold/cycle), enforce predeclared minimum
length/span/validity constraints, select one candidate per phase jointly by
real grid support, and evaluate Pack_4 recovery and source-only OOF.

Track B: diagnostic acquisition-state audit using raw CSV fields only; no
acquisition/control variables enter any classifier. Checks A5 date instability
and Pack_4 A/B support asymmetry.

No production changes, no neural training, no NumPy/SciPy/sklearn.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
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
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_p2_support_discriminability as p2  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import _build_phase_curve, load_feature_pipeline_config  # noqa: E402
from src.torch_native.preprocessing.segmentation import (  # noqa: E402
    SweepBounds,
    segment_timestamp_groups,
)

PACKES = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
PACK4 = "Pack_4"
SENSORS = ("A", "B")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
FOCUS = ("Analyte_2", "Analyte_5", "Analyte_6")
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float64)
GRID_STEP_C = float((GRID[-1] - GRID[0]) / (GRID.numel() - 1))
PRIMARY = {"min_groups": 30, "min_span_c": 20.0, "min_valid_r1_r2": 0.90, "tie": "common_grid_support,then_total_groups,then_total_span"}
STRICT = {"min_groups": 50, "min_span_c": 30.0, "min_valid_r1_r2": 0.95}
MANIFEST_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
FOLD_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv"
CENSUS_PATH = PROJECT_ROOT / "reports/p6_pack4_no_support_census_20261221.json"
M10_FEATURE_DIR = PROJECT_ROOT / "data/processed/m10_physics_20261222"
M10_OOF_PATH = PROJECT_ROOT / "reports/m10_physics_features_20261222/m10_same_sensor_oof_predictions.csv"
P2_BASE = PROJECT_ROOT / "artifacts/p2_support_discriminability_20261222"
NATURE = "P3 read-only research audit; production preprocessing unchanged; source-only OOF; target labels/features not used for fit or selection."


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


# ---------------------------------------------------------------------------
# Track A: joint sweep candidate selection
# ---------------------------------------------------------------------------

def mean_temperatures(segment) -> torch.Tensor:
    return torch.tensor(
        [sum(float(v) for v in group.numeric.temperature_values) / len(group.numeric.temperature_values) for group in segment.groups],
        dtype=torch.float64,
    )


def enumerate_runs(segment, direction: str, config, *, min_groups: int, min_span_c: float, min_valid: float) -> list[dict[str, Any]]:
    temperatures = mean_temperatures(segment)
    delta = temperatures[1:] - temperatures[:-1]
    threshold = config.spec.direction_threshold_c
    qualifies = (delta > threshold) if direction == "heating" else (delta < -threshold)
    qualifying = torch.nonzero(qualifies, as_tuple=False).flatten()
    if qualifying.numel() == 0:
        return []
    breaks = torch.nonzero(qualifying[1:] != qualifying[:-1] + 1, as_tuple=False).flatten() + 1
    starts = torch.cat((qualifying[:1], qualifying[breaks]))
    ends = torch.cat((qualifying[breaks - 1], qualifying[-1:]))
    output = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        stop = end + 2
        groups = segment.groups[start:stop]
        count = len(groups)
        span = abs(float(temperatures[stop - 1] - temperatures[start]))
        if count < min_groups or span < min_span_c:
            continue
        valid_fractions = []
        for channel_index in (0, 1):
            accepted = 0
            for group in groups:
                status = group.numeric.resistance_status[channel_index].value
                if status in ("valid", "below_adc_min", "above_adc_max"):
                    accepted += 1
            valid_fractions.append(accepted / count)
        valid_min = min(valid_fractions)
        if valid_min < min_valid:
            continue
        output.append({
            "phase": segment.phase,
            "direction": direction,
            "start": start,
            "stop": stop,
            "n_groups": count,
            "span_c": span,
            "temp_min_c": float(temperatures[start:stop].min()),
            "temp_max_c": float(temperatures[start:stop].max()),
            "r1_valid_fraction": valid_fractions[0],
            "r2_valid_fraction": valid_fractions[1],
            "min_r1_r2_valid_fraction": valid_min,
            "start_timestamp_ms": float(groups[0].numeric.timestamp_ms),
            "stop_timestamp_ms": float(groups[-1].numeric.timestamp_ms),
            "duration_sec": (float(groups[-1].numeric.timestamp_ms) - float(groups[0].numeric.timestamp_ms)) / 1000.0,
            "bounds": SweepBounds(direction=direction, start=start, stop=stop),
        })
    return output


def grid_interval_mask(candidate: dict[str, Any]) -> torch.Tensor:
    return (GRID >= candidate["temp_min_c"]) & (GRID <= candidate["temp_max_c"])


def choose_joint_candidates(segment_by_phase: dict[str, Any], direction: str, config, constraints: dict[str, Any]) -> dict[str, Any]:
    candidates = {
        phase: enumerate_runs(
            segment_by_phase[phase], direction, config,
            min_groups=int(constraints["min_groups"]),
            min_span_c=float(constraints["min_span_c"]),
            min_valid=float(constraints["min_valid_r1_r2"]),
        )
        for phase in ("purge", "analyte", "air")
    }
    empty = [phase for phase in candidates if not candidates[phase]]
    if empty:
        return {"available": False, "reason": f"no_satisfying_candidates:{','.join(empty)}", "candidates": candidates, "chosen": None}
    masks = {phase: [grid_interval_mask(candidate) for candidate in candidates[phase]] for phase in candidates}
    combos = []
    for purge_index, purge in enumerate(candidates["purge"]):
        for analyte_index, analyte in enumerate(candidates["analyte"]):
            for air_index, air in enumerate(candidates["air"]):
                common = int((masks["purge"][purge_index] & masks["analyte"][analyte_index] & masks["air"][air_index]).sum().item())
                total_groups = purge["n_groups"] + analyte["n_groups"] + air["n_groups"]
                total_span = purge["span_c"] + analyte["span_c"] + air["span_c"]
                combos.append(((common, total_groups, total_span), purge_index, analyte_index, air_index))
    combos.sort(reverse=True)
    curve_cache: dict[tuple[str, int, int], Any] = {}
    best = None
    for rank, (score, purge_index, analyte_index, air_index) in enumerate(combos[:30]):
        if best is not None and score[0] <= best["exact_common_r1r2"]:
            break
        chosen = {"purge": candidates["purge"][purge_index], "analyte": candidates["analyte"][analyte_index], "air": candidates["air"][air_index]}
        curves = {}
        for phase in ("purge", "analyte", "air"):
            candidate = chosen[phase]
            key = (phase, candidate["start"], candidate["stop"])
            if key not in curve_cache:
                base = segment_by_phase[phase]
                derived = dataclasses.replace(
                    base,
                    cooling_sweep=candidate["bounds"] if direction == "cooling" else base.cooling_sweep,
                    heating_sweep=candidate["bounds"] if direction == "heating" else base.heating_sweep,
                )
                try:
                    curve_cache[key] = _build_phase_curve(derived, direction, config)
                except Exception:
                    curve_cache[key] = None
            curves[phase] = curve_cache[key]
        if any(curves[phase] is None for phase in curves):
            continue
        common_mask = (curves["purge"].feature_mask[0] & curves["analyte"].feature_mask[0] & curves["air"].feature_mask[0]
                       & curves["purge"].feature_mask[1] & curves["analyte"].feature_mask[1] & curves["air"].feature_mask[1])
        exact_common = int(common_mask.sum().item())
        if best is None or exact_common > best["exact_common_r1r2"]:
            best = {
                "available": True, "chosen": chosen, "curves": curves, "exact_common_r1r2": exact_common,
                "interval_common_grid": score[0], "rank_in_interval_order": rank,
                "total_groups": score[1], "total_span_c": score[2],
            }
            if exact_common == score[0]:
                break
    if best is None:
        return {"available": False, "reason": "no_valid_curve_combination", "candidates": candidates, "chosen": None}
    return {"available": True, "candidates": candidates, "chosen": best["chosen"], "curves": best["curves"], "exact_common_r1r2": best["exact_common_r1r2"], "interval_common_grid": best["interval_common_grid"], "rank_in_interval_order": best["rank_in_interval_order"], "total_groups": best["total_groups"], "total_span_c": best["total_span_c"], "all_candidates": candidates}


def extract_joint_record(record: dict[str, Any], data_root: Path, manifest_by_id: dict[str, dict[str, str]], config, constraints: dict[str, Any], logger: Logger) -> dict[str, Any]:
    sample_id = record["sample_id"]
    sensor = record["sensor"]
    measurement = manifest_by_id[sample_id]
    source_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
    grouped = normalize_timestamp_groups_csv(source_path, encoding="utf-8-sig", repair_policy=config.spec.csv_repair_policy)
    segmented = segment_timestamp_groups(
        grouped, tie_break_policy=config.spec.sweep_tie_break_policy,
        threshold_c=config.spec.direction_threshold_c, max_timestamp_gap_ms=config.max_timestamp_gap_ms,
    )
    if not segmented.feature_ready:
        return {"ok": False, "reason": "segmentation_not_ready", "sample_id": sample_id, "sensor": sensor}
    segments = {segment.phase: segment for segment in segmented.segments}
    chosen_by_direction = {}
    candidate_stats = []
    for direction in ("cooling", "heating"):
        result = choose_joint_candidates(segments, direction, config, constraints)
        chosen_by_direction[direction] = result
        chosen = result.get("chosen") if result["available"] else None
        all_candidates = result.get("candidates", {})
        for phase_name in ("purge", "analyte", "air"):
            segment = segments[phase_name]
            selected = getattr(segment, f"{direction}_sweep")
            selected_n = (selected.stop - selected.start) if selected is not None else 0
            selected_span = 0.0
            if selected is not None:
                temps = mean_temperatures(segment)
                selected_span = abs(float(temps[selected.stop - 1] - temps[selected.start]))
            for candidate in all_candidates.get(phase_name, []):
                is_selected = bool(chosen is not None and candidate["start"] == chosen[phase_name]["start"] and candidate["stop"] == chosen[phase_name]["stop"])
                candidate_stats.append({
                    "sample_id": sample_id, "sensor": sensor, "class_label": record["class_label"], "phase": phase_name, "direction": direction,
                    "start": candidate["start"], "stop": candidate["stop"], "n_groups": candidate["n_groups"], "span_c": round(candidate["span_c"], 4),
                    "temp_min_c": round(candidate["temp_min_c"], 4), "temp_max_c": round(candidate["temp_max_c"], 4),
                    "r1_valid_fraction": round(candidate["r1_valid_fraction"], 4), "r2_valid_fraction": round(candidate["r2_valid_fraction"], 4),
                    "start_timestamp_ms": candidate["start_timestamp_ms"], "stop_timestamp_ms": candidate["stop_timestamp_ms"], "duration_sec": round(candidate["duration_sec"], 3),
                    "baseline_selected_n": selected_n, "baseline_selected_span_c": round(selected_span, 4),
                    "selected_joint": is_selected, "joint_rank": result.get("rank_in_interval_order"), "exact_common_r1r2": result.get("exact_common_r1r2"),
                    "constraints": json.dumps(constraints),
                })
    if not all(chosen_by_direction.get(direction, {}).get("available") for direction in ("cooling", "heating")):
        return {"ok": False, "reason": "no_joint_candidate_both_directions", "sample_id": sample_id, "sensor": sensor, "candidate_stats": candidate_stats, "chosen_by_direction": chosen_by_direction}
    curves = torch.zeros((3, 2, 4, 100), dtype=torch.float32)
    masks = torch.zeros((3, 2, 4, 100), dtype=torch.bool)
    common_by_direction = []
    for direction_index, direction in enumerate(("cooling", "heating")):
        result = chosen_by_direction[direction]
        for phase_index, phase in enumerate(("purge", "analyte", "air")):
            curve = result["curves"][phase]
            for active_index, channel_index in enumerate((0, 1, 10, 11)):
                curves[phase_index, direction_index, active_index] = curve.values[channel_index].float()
                masks[phase_index, direction_index, active_index] = curve.feature_mask[channel_index]
        common_r1 = masks[0, direction_index, 0] & masks[1, direction_index, 0] & masks[2, direction_index, 0]
        common_r2 = masks[0, direction_index, 1] & masks[1, direction_index, 1] & masks[2, direction_index, 1]
        common_by_direction.append(int((common_r1 & common_r2).sum().item()))
    recovered_any = any(value > 0 for value in common_by_direction)
    recovered_both = all(value > 0 for value in common_by_direction)
    features = None
    if recovered_any:
        features, _, _ = p2.extract_m10_features(curves[None, ...], masks[None, ...]) if hasattr(p2, "extract_m10_features") else (None, None, None)
    return {
        "ok": True, "sample_id": sample_id, "sensor": sensor, "curves": curves, "masks": masks,
        "common_support_by_direction": common_by_direction, "recovered_any": recovered_any, "recovered_both": recovered_both,
        "features": features[0] if features is not None else None, "candidate_stats": candidate_stats,
        "chosen_by_direction": {direction: {key: value for key, value in result.items() if key not in ("curves", "candidates")} for direction, result in chosen_by_direction.items()},
    }


def track_a(out: Path, data_root: Path, manifest_by_id: dict[str, dict[str, str]], logger: Logger) -> dict[str, Any]:
    census = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
    records = census["records"]
    pair_map = {}
    for record in records:
        pair_map.setdefault(record["sample_id"], {"sample_id": record["sample_id"], "class_label": record["class_label"], "no_support_sensors": []})
        pair_map[record["sample_id"]]["no_support_sensors"].append(record["sensor"])
    base_config = load_feature_pipeline_config(str(PROJECT_ROOT / "configs/pt004_provisional_pipeline.json"))
    config = base_config.resolve_for_pack(PACK4)
    # Bounded smoke: first 8 records.
    logger.log("Track A joint selection smoke: first 8 no-support sensor records")
    smoke = []
    for record in records[:8]:
        result = extract_joint_record(record, data_root, manifest_by_id, config, PRIMARY, logger)
        smoke.append({"sample_id": record["sample_id"], "sensor": record["sensor"], "ok": result["ok"], "reason": result.get("reason"), "common": result.get("common_support_by_direction")})
        logger.log(f"smoke {record['sample_id']} {record['sensor']} ok={result['ok']} common={result.get('common_support_by_direction')}")
    raw_results = {}
    candidate_rows = []
    for index, record in enumerate(records, start=1):
        result = extract_joint_record(record, data_root, manifest_by_id, config, PRIMARY, logger)
        raw_results[f"{record['sample_id']}|{record['sensor']}"] = result
        candidate_rows.extend(result.get("candidate_stats", []))
        if index % 20 == 0 or index == len(records):
            logger.log(f"Track A joint selection {index}/{len(records)}")
    write_csv(out / "pack4_support/candidates/joint_candidate_sweeps.csv", candidate_rows)

    sensor_status = {}
    for row in p2.read_csv(PROJECT_ROOT / "data/processed/pt004_7class_Pack_4_20261220/sensor_feature_manifest.csv"):
        sensor_status[(row["sample_id"], row["sensor"])] = row["status"]
    # Recovery tables.
    recovery_rows = []
    for key, result in raw_results.items():
        if not result["ok"]:
            continue
        sample_id, sensor = key.split("|")
        if result["recovered_any"]:
            recovery_rows.append({
                "sample_id": sample_id, "sensor": sensor, "class_label": pair_map[sample_id]["class_label"],
                "recovered_both_directions": result["recovered_both"], "recovered_any_direction": True,
                "common_support_cooling": result["common_support_by_direction"][0], "common_support_heating": result["common_support_by_direction"][1],
                "chosen_sweeps": json.dumps({direction: {phase: {"start": item["start"], "stop": item["stop"], "n_groups": item["n_groups"], "span_c": round(item["span_c"], 3)} for phase, item in result["chosen_by_direction"][direction]["chosen"].items()} for direction in ("cooling", "heating")}),
            })
    write_csv(out / "pack4_support/recovery/joint_recovery_rows.csv", recovery_rows)
    pair_retention_rows = []
    for sample_id in sorted(pair_map):
        no_support = set(pair_map[sample_id]["no_support_sensors"])
        counterpart = [sensor for sensor in SENSORS if sensor not in no_support]
        counterpart_ok = all(sensor_status.get((sample_id, sensor)) == "ok" for sensor in counterpart)
        for mode in ("strict_both_directions", "any_direction"):
            recovered = set()
            for row in recovery_rows:
                if row["sample_id"] != sample_id:
                    continue
                if mode == "any_direction" or row["recovered_both_directions"]:
                    recovered.add(row["sensor"])
            ok = all(sensor in recovered for sensor in no_support) and counterpart_ok
            pair_retention_rows.append({"sample_id": sample_id, "class_label": pair_map[sample_id]["class_label"], "no_support_sensors": "|".join(sorted(no_support)), "coverage_mode": mode, "pair_recovered": bool(ok), "counterpart_supported": counterpart_ok})
    write_csv(out / "pack4_support/recovery/pair_retention_joint.csv", pair_retention_rows)
    # Recovery stats by class/sensor.
    recovery_summary = {}
    for mode, filter_fn in (("strict_both_directions", lambda row: row["recovered_both_directions"]), ("any_direction", lambda row: True)):
        rows = [row for row in recovery_rows if filter_fn(row)]
        pairs = [row for row in pair_retention_rows if row["coverage_mode"] == mode and row["pair_recovered"]]
        recovery_summary[mode] = {
            "sensor_records": len(rows), "by_sensor": dict(Counter(row["sensor"] for row in rows)),
            "pairs": len(pairs), "pair_fraction_of_149": round(len(pairs) / 149.0, 6),
            "by_class": dict(Counter(row["class_label"].split("::")[-1] for row in rows)),
            "common_support_cooling_median": (round(statistics.median([row["common_support_cooling"] for row in rows]), 3) if rows else None),
            "common_support_heating_median": (round(statistics.median([row["common_support_heating"] for row in rows]), 3) if rows else None),
            "failures": [{"sample_id": key.split("|")[0], "sensor": key.split("|")[1], "reason": value.get("reason")} for key, value in raw_results.items() if not value["ok"]],
        }
    # Span/length changes among chosen candidates vs baseline selected.
    chosen_stats = [row for row in candidate_rows if row["selected_joint"]]
    span_change = []
    for row in chosen_stats:
        span_change.append({"sample_id": row["sample_id"], "sensor": row["sensor"], "phase": row["phase"], "direction": row["direction"], "baseline_n": row["baseline_selected_n"], "joint_n": row["n_groups"], "baseline_span_c": row["baseline_selected_span_c"], "joint_span_c": row["span_c"], "delta_span_c": round(row["span_c"] - row["baseline_selected_span_c"], 4), "delta_n": row["n_groups"] - row["baseline_selected_n"]})
    write_csv(out / "pack4_support/recovery/selected_sweep_span_changes.csv", span_change)
    # OOF.
    supported = {}
    for sensor in SENSORS:
        cache = p2.load_m10_features(PACK4, sensor)
        supported[sensor] = {"sample_ids": list(cache["sample_ids"]), "labels": cache["labels"].long(), "dates": list(cache["dates"]), "features": cache["features"].float()}
    fold_rows = p2.read_csv(FOLD_PATH)
    folds = p2.test_dates_by_pack(fold_rows) if hasattr(p2, "test_dates_by_pack") else None
    if folds is None:
        folds = defaultdict(list)
        for row in fold_rows:
            if row["test_date"] not in folds[row["pack"]]:
                folds[row["pack"]].append(row["test_date"])
        for pack in PACKES:
            folds[pack] = sorted(folds[pack])
    old_ids = set(supported["A"]["sample_ids"])
    if old_ids != set(supported["B"]["sample_ids"]):
        raise RuntimeError("Pack_4 A/B supported sample IDs differ.")
    # recovered features (any; strict subset)
    recovered_features = {sensor: {} for sensor in SENSORS}
    for key, result in raw_results.items():
        if result["ok"] and result["recovered_any"] and result["features"] is not None:
            sample_id, sensor = key.split("|")
            recovered_features[sensor][sample_id] = result["features"]
    evaluation_rows = []
    for coverage_mode in ("strict_both_directions", "any_direction"):
        for sensor in SENSORS:
            old = supported[sensor]
            old_features = old["features"].float()
            old_labels = old["labels"].long()
            old_dates = old["dates"]
            old_pred = p2.oof_predict(old_features, old_labels, old_dates, folds[PACK4])
            old_metrics = p2.classification_metrics(old_labels, old_pred)
            if coverage_mode == "strict_both_directions":
                rec_ids = sorted(sid for key, result in raw_results.items() if result["ok"] and result["recovered_both"] and key.endswith("|" + sensor) for sid in [key.split("|")[0]])
            else:
                rec_ids = sorted(recovered_features[sensor])
            rec_under_old_metrics = None
            if rec_ids:
                rec_features = torch.stack([recovered_features[sensor][sid] for sid in rec_ids], dim=0)
                rec_labels = torch.tensor([p2.class_index(manifest_by_id[sid]["class_label"]) for sid in rec_ids], dtype=torch.long)
                rec_dates = [manifest_by_id[sid]["measurement_date"] for sid in rec_ids]
                all_features = torch.cat((old_features, rec_features), dim=0)
                all_labels = torch.cat((old_labels, rec_labels), dim=0)
                all_dates = list(old_dates) + rec_dates
                expanded_pred = p2.oof_predict(all_features, all_labels, all_dates, folds[PACK4])
                expanded_metrics = p2.classification_metrics(all_labels, expanded_pred)
                old_under_metrics = p2.classification_metrics(old_labels, expanded_pred[:len(old["sample_ids"])])
                rec_metrics = p2.classification_metrics(rec_labels, expanded_pred[len(old["sample_ids"]):])
                # Fallback candidate: train only on old-supported samples; evaluate recovered samples fold-wise.
                rec_under_old_pred = torch.full((len(rec_ids),), -1, dtype=torch.long)
                for test_date in folds[PACK4]:
                    train_mask = torch.tensor([date != test_date for date in old_dates], dtype=torch.bool)
                    eval_mask = torch.tensor([date == test_date for date in rec_dates], dtype=torch.bool)
                    if bool(train_mask.any()) and bool(eval_mask.any()):
                        rec_under_old_pred[eval_mask] = p2.lda_predict_torch(old_features[train_mask], old_labels[train_mask], rec_features[eval_mask])
                if bool((rec_under_old_pred < 0).any()):
                    raise RuntimeError(f"Unpredicted recovered samples under old-only train: {sensor} {coverage_mode}")
                rec_under_old_metrics = p2.classification_metrics(rec_labels, rec_under_old_pred)
            else:
                expanded_metrics = old_under_metrics = old_metrics
                rec_metrics = None
            for cohort, metrics in (("old_fixed", old_metrics), ("old_under_expanded_train", old_under_metrics), ("expanded_all", expanded_metrics), ("recovered_only", rec_metrics), ("recovered_under_old_train", rec_under_old_metrics)):
                if metrics is None:
                    continue
                evaluation_rows.append({
                    "coverage_mode": coverage_mode, "pack": PACK4, "sensor": sensor, "cohort": cohort, "n": metrics["n"],
                    "balanced_accuracy": round(metrics["balanced_accuracy"], 6), "macro_f1": round(metrics["macro_f1"], 6),
                    "A2_recall": round(metrics["per_class_recall"][2], 6), "A5_recall": round(metrics["per_class_recall"][5], 6), "A6_recall": round(metrics["per_class_recall"][6], 6),
                    "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]), "support": json.dumps(metrics["support"]),
                })
    write_csv(out / "pack4_support/evaluation/joint_sweep_oof.csv", evaluation_rows)
    eval_summary = []
    for mode in ("strict_both_directions", "any_direction"):
        for cohort in ("old_fixed", "old_under_expanded_train", "expanded_all", "recovered_only", "recovered_under_old_train"):
            rows = [row for row in evaluation_rows if row["coverage_mode"] == mode and row["cohort"] == cohort]
            if rows:
                eval_summary.append({"coverage_mode": mode, "cohort": cohort, "n_total": sum(row["n"] for row in rows), "mean_bacc": round(statistics.fmean([row["balanced_accuracy"] for row in rows]), 6), "A2_mean_recall": round(statistics.fmean([row["A2_recall"] for row in rows]), 6), "A5_mean_recall": round(statistics.fmean([row["A5_recall"] for row in rows]), 6), "A6_mean_recall": round(statistics.fmean([row["A6_recall"] for row in rows]), 6)})
    write_csv(out / "pack4_support/evaluation/joint_sweep_oof_summary.csv", eval_summary)
    summary = {
        "hypothesis": "joint selection of real directional sweep candidates (same segmentation, same phase/cycle/direction rules) can restore Pack_4 triple temperature support without extrapolation",
        "constraints": PRIMARY,
        "smoke": smoke,
        "recovery": recovery_summary,
        "selected_sweep_span_stats": {
            "n_chosen": len(chosen_stats),
            "mean_baseline_n": round(statistics.fmean([row["baseline_selected_n"] for row in chosen_stats]), 3) if chosen_stats else None,
            "mean_joint_n": round(statistics.fmean([row["n_groups"] for row in chosen_stats]), 3) if chosen_stats else None,
            "mean_baseline_span_c": round(statistics.fmean([row["baseline_selected_span_c"] for row in chosen_stats]), 3) if chosen_stats else None,
            "mean_joint_span_c": round(statistics.fmean([row["span_c"] for row in chosen_stats]), 3) if chosen_stats else None,
        },
        "evaluation": eval_summary,
        "constraints_note": "candidate sweeps must satisfy min 30 groups, span >=20 C, R1/R2 accepted fraction >=0.90; no extrapolation, no synthetic values, no cross-cycle or cross-direction mixing; tie-break by common grid support, then total groups, then total span; selection uses no class labels or target scores",
        "candidate_availability": {f"constraints": PRIMARY},
    }
    # Candidate availability under stricter sensitivity profile (technical only, no OOF).
    strict_counts = {"records": 0, "both_directions": 0, "any_direction": 0}
    for record in records:
        result = extract_joint_record(record, data_root, manifest_by_id, config, STRICT, logger)
        if result["ok"]:
            strict_counts["records"] += 1
            if result["recovered_any"]:
                strict_counts["any_direction"] += 1
            if result["recovered_both"]:
                strict_counts["both_directions"] += 1
    summary["strict_sensitivity"] = {"constraints": STRICT, **strict_counts, "note": "technical recoverability only; no classifier evaluated for strict profile"}
    write_json(out / "pack4_support/evaluation/joint_sweep_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Track B: acquisition-state audit
# ---------------------------------------------------------------------------

ACQ_NUMERIC = (
    "MFC_set", "MFC_state", "Chip_temp_set", "Chip_grad_set", "Chip_T(R1)", "Chip_T(R2)",
    "Chip_T0_C", "Chip_T1_C", "Chip_heater_power", "P_analit", "T_analit", "h_analit",
    "P_outside", "T_outside", "h_outside", "BME688_T", "BME688_P", "BME688_H",
    "Output_interval_ms", "Profile_start_temperature", "Profile_end_temperature", "Current_segment_length_ms",
)
ACQ_CATEGORICAL = ("Valve 0", "Valve 1", "Valve 2", "Valve 3", "Pump", "UV_LED", "Chip_function_set", "Chip_heater_state")


def parse_phase_label(value: str) -> str | None:
    token = str(value or "").split(",", 1)[0].strip().casefold()
    return {"продувка": "purge", "аналит": "analyte", "воздух": "air", "purge": "purge", "analyte": "analyte", "air": "air"}.get(token)


def acquisition_summary(path: Path) -> dict[str, Any]:
    numeric: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    categorical: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    timestamps = []
    rows_count = 0
    phase_rows = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        for row in reader:
            rows_count += 1
            timestamp = p2.safe_float(row.get("Timestamp")) if hasattr(p2, "safe_float") else None
            if timestamp is None:
                try:
                    timestamp = float(str(row.get("Timestamp", "")).strip())
                except ValueError:
                    timestamp = None
            if timestamp is not None:
                timestamps.append(timestamp)
            phase = parse_phase_label(row.get("UserLabel", ""))
            if phase is None:
                continue
            phase_rows[phase] += 1
            for field in ACQ_NUMERIC:
                if field not in columns:
                    continue
                try:
                    value = float(str(row.get(field, "")).strip())
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    numeric[phase][field].append(value)
            for field in ACQ_CATEGORICAL:
                if field in columns:
                    value = str(row.get(field, "")).strip()
                    categorical[phase][field][value] += 1
    features = {}
    for phase in ("purge", "analyte", "air"):
        for field, values in numeric[phase].items():
            if values:
                features[f"{phase}|{field}|mean"] = float(statistics.fmean(values))
        for field, counts in categorical[phase].items():
            if counts:
                dominant, count = counts.most_common(1)[0]
                total = sum(counts.values())
                features[f"{phase}|{field}|dominant_fraction"] = count / total
                features[f"{phase}|{field}|value_is_constant"] = 1.0 if len(counts) == 1 else 0.0
    for field in ACQ_CATEGORICAL:
        all_counts = Counter()
        for phase in ("purge", "analyte", "air"):
            all_counts.update(categorical[phase].get(field, Counter()))
        if all_counts:
            dominant, count = all_counts.most_common(1)[0]
            features[f"overall|{field}|dominant_fraction"] = count / sum(all_counts.values())
            features[f"overall|{field}|value_is_constant"] = 1.0 if len(all_counts) == 1 else 0.0
    if len(timestamps) > 1:
        diffs = sorted(b - a for a, b in zip(sorted(timestamps), sorted(timestamps)[1:]) if b > a)
        if diffs:
            features["overall|cadence_median_ms"] = float(diffs[len(diffs) // 2])
            features["overall|cadence_p95_ms"] = float(diffs[int(0.95 * (len(diffs) - 1))])
            features["overall|duration_sec"] = (max(timestamps) - min(timestamps)) / 1000.0
    features["overall|rows"] = float(rows_count)
    for phase in ("purge", "analyte", "air"):
        features[f"overall|phase_fraction_{phase}"] = phase_rows.get(phase, 0) / max(1, sum(phase_rows.values()))
    return {"features": features, "categorical_dominant": {f"{phase}|{field}": (categorical[phase][field].most_common(1)[0][0] if categorical[phase].get(field) else None) for phase in ("purge", "analyte", "air") for field in ACQ_CATEGORICAL}, "rows": rows_count, "phase_rows": dict(phase_rows), "columns": sorted(columns)}


def track_b(out: Path, data_root: Path, manifest_by_id: dict[str, dict[str, str]], logger: Logger) -> dict[str, Any]:
    fold_rows = p2.read_csv(FOLD_PATH)
    folds = p2.test_dates_by_pack(fold_rows) if hasattr(p2, "test_dates_by_pack") else None
    if folds is None:
        folds = defaultdict(list)
        for row in fold_rows:
            if row["test_date"] not in folds[row["pack"]]:
                folds[row["pack"]].append(row["test_date"])
        for pack in PACKES:
            folds[pack] = sorted(folds[pack])
    # Acquisition features are diagnostic only; no classifier uses them.
    cache: dict[tuple[str, str], dict[str, Any]] = {}

    def get_acq(sample_id: str, sensor: str) -> dict[str, Any]:
        key = (sample_id, sensor)
        if key not in cache:
            measurement = manifest_by_id[sample_id]
            path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
            cache[key] = acquisition_summary(path)
        return cache[key]

    # A5 date audit: up to 2 samples per Pack/sensor/date/class for A5/A2/A6/air from M10 cohort.
    class_caches = {}
    for pack in PACKES:
        for sensor in SENSORS:
            if hasattr(p2, "load_m10_features"):
                cache_entry = p2.load_m10_features(pack, sensor)
            else:
                cache_entry = torch.load(M10_FEATURE_DIR / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
            class_caches[(pack, sensor)] = cache_entry
    bad_dates = {}
    p2_a5_file = P2_BASE / "class_separability/confusion/A2_A5_A6_by_date.csv"
    if p2_a5_file.is_file():
        for row in p2.read_csv(p2_a5_file):
            if float(row["A5_recall"]) < 0.30:
                bad_dates.setdefault((row["pack"], row["sensor"]), set()).add(row["test_date"])
    a5_selected = []
    for pack in PACKES:
        for sensor in SENSORS:
            cache_entry = class_caches[(pack, sensor)]
            dates = list(cache_entry["dates"])
            labels = cache_entry["labels"].tolist()
            sample_ids = list(cache_entry["sample_ids"])
            for date in sorted(set(dates)):
                for class_name in ("Analyte_5", "Analyte_2", "Analyte_6", "air"):
                    class_id = CLASSES.index(class_name)
                    candidates = [sid for sid, d, label in zip(sample_ids, dates, labels) if d == date and int(label) == class_id]
                    for sid in sorted(candidates)[:2]:
                        acq = get_acq(sid, sensor)
                        a5_selected.append({"sample_id": sid, "pack": pack, "sensor": sensor, "date": date, "class_label": class_name, "is_bad_a5_date": date in bad_dates.get((pack, sensor), set()), **acq["features"]})
    write_csv(out / "acquisition/a5_date_state_samples.csv", a5_selected)
    feature_names = sorted({key for row in a5_selected for key in row if "|" in key})
    # Stratum means by pack/sensor/date/class.
    strata = defaultdict(list)
    for row in a5_selected:
        strata[(row["pack"], row["sensor"], row["date"], row["class_label"])].append(row)
    stratum_rows = []
    for key, rows in sorted(strata.items()):
        item = {"pack": key[0], "sensor": key[1], "date": key[2], "class_label": key[3], "n": len(rows)}
        for feature in feature_names:
            values = [row[feature] for row in rows if feature in row]
            if values:
                item[feature] = round(statistics.fmean(values), 6)
        stratum_rows.append(item)
    write_csv(out / "acquisition/a5_date_state_by_stratum.csv", stratum_rows)
    # Bad vs good A5 dates and non-A5 date contrast.
    contrasts = []
    for pack in PACKES:
        for sensor in SENSORS:
            bad = bad_dates.get((pack, sensor), set())
            if not bad:
                continue
            for class_name in ("Analyte_5", "Analyte_2", "Analyte_6", "air"):
                rows = [row for row in a5_selected if row["pack"] == pack and row["sensor"] == sensor and row["class_label"] == class_name]
                bad_rows = [row for row in rows if row["date"] in bad]
                good_rows = [row for row in rows if row["date"] not in bad]
                if len(bad_rows) < 2 or len(good_rows) < 2:
                    continue
                for feature in feature_names:
                    bvals = [row[feature] for row in bad_rows if feature in row]
                    gvals = [row[feature] for row in good_rows if feature in row]
                    if len(bvals) < 2 or len(gvals) < 2:
                        continue
                    bmean, gmean = statistics.fmean(bvals), statistics.fmean(gvals)
                    bvar = statistics.pvariance(bvals) if len(bvals) > 1 else 0.0
                    gvar = statistics.pvariance(gvals) if len(gvals) > 1 else 0.0
                    pooled = math.sqrt((bvar + gvar) / 2.0)
                    if pooled < 1e-9:
                        continue
                    contrasts.append({"contrast": "bad_date_vs_good_date", "pack": pack, "sensor": sensor, "class_label": class_name, "feature": feature, "bad_mean": bmean, "good_mean": gmean, "standardized_difference": (bmean - gmean) / pooled, "n_bad": len(bvals), "n_good": len(gvals)})
    write_csv(out / "acquisition/a5_date_bad_vs_good_contrasts.csv", contrasts)
    # Top contrasts by absolute standardized difference, grouped by feature sign consistency across Pack/sensor/classes.
    feature_consistency = []
    by_feature = defaultdict(list)
    for row in contrasts:
        by_feature[row["feature"]].append(row)
    for feature, rows in by_feature.items():
        for class_name in ("Analyte_5", "Analyte_2", "Analyte_6", "air"):
            current = [row for row in rows if row["class_label"] == class_name]
            if not current:
                continue
            values = [row["standardized_difference"] for row in current]
            feature_consistency.append({"feature": feature, "class_label": class_name, "n_contrasts": len(values), "mean_std_diff": round(statistics.fmean(values), 6), "min_std_diff": round(min(values), 6), "max_std_diff": round(max(values), 6), "consistent_sign": len({1 if value > 0 else -1 for value in values}) == 1})
    write_csv(out / "acquisition/a5_date_feature_consistency.csv", feature_consistency)

    # Within-date A5 vs other classes: distinguishes class-specific from date-level acquisition state.
    within_rows = []
    for pack in PACKES:
        for sensor in SENSORS:
            for date in sorted({row["date"] for row in a5_selected if row["pack"] == pack and row["sensor"] == sensor}):
                a5_rows = [row for row in a5_selected if row["pack"] == pack and row["sensor"] == sensor and row["date"] == date and row["class_label"] == "Analyte_5"]
                other_rows = [row for row in a5_selected if row["pack"] == pack and row["sensor"] == sensor and row["date"] == date and row["class_label"] != "Analyte_5"]
                if len(a5_rows) < 2 or len(other_rows) < 2:
                    continue
                for feature in feature_names:
                    av = [row[feature] for row in a5_rows if feature in row]
                    ov = [row[feature] for row in other_rows if feature in row]
                    if len(av) < 2 or len(ov) < 2:
                        continue
                    am, om = statistics.fmean(av), statistics.fmean(ov)
                    pooled = math.sqrt((statistics.pvariance(av) + statistics.pvariance(ov)) / 2.0)
                    if pooled < 1e-9:
                        continue
                    within_rows.append({"pack": pack, "sensor": sensor, "date": date, "feature": feature, "A5_mean": am, "other_mean": om, "standardized_difference": (am - om) / pooled, "n_A5": len(av), "n_other": len(ov)})
    write_csv(out / "acquisition/a5_within_date_A5_vs_other_contrasts.csv", within_rows)
    within_consistency = []
    by_feature_within = defaultdict(list)
    for row in within_rows:
        by_feature_within[row["feature"]].append(row)
    for feature, rows in by_feature_within.items():
        values = [row["standardized_difference"] for row in rows]
        within_consistency.append({"feature": feature, "n_strata": len(values), "mean_std_diff": round(statistics.fmean(values), 6), "min_std_diff": round(min(values), 6), "max_std_diff": round(max(values), 6), "consistent_sign": len({1 if value > 0 else -1 for value in values}) == 1})
    within_consistency.sort(key=lambda row: abs(row["mean_std_diff"]), reverse=True)
    write_csv(out / "acquisition/a5_within_date_feature_consistency.csv", within_consistency)

    # Pack_4 A/B asymmetry: all 149 no-support pairs, both sensors.
    p2_pairs_path = P2_BASE / "pack4_support/failure_taxonomy/no_support_pairs.csv"
    p4_pairs = p2.read_csv(p2_pairs_path) if p2_pairs_path.is_file() else []
    p4_rows = []
    for pair in p4_pairs:
        sid = pair["sample_id"]
        acq_a = get_acq(sid, "A")
        acq_b = get_acq(sid, "B")
        for sensor, acq in (("A", acq_a), ("B", acq_b)):
            p4_rows.append({"sample_id": sid, "class_label": pair["class_label"], "no_support_sensors": pair["no_support_sensors"], "sensor": sensor, **acq["features"]})
    write_csv(out / "acquisition/pack4_ab_state_samples.csv", p4_rows)
    p4_features = sorted({key for row in p4_rows for key in row if "|" in key})
    p4_pair_rows = []
    for sid in sorted({row["sample_id"] for row in p4_rows}):
        a = next(row for row in p4_rows if row["sample_id"] == sid and row["sensor"] == "A")
        b = next(row for row in p4_rows if row["sample_id"] == sid and row["sensor"] == "B")
        for feature in p4_features:
            if feature in a and feature in b:
                p4_pair_rows.append({"sample_id": sid, "no_support_sensors": a["no_support_sensors"], "feature": feature, "A": a[feature], "B": b[feature], "A_minus_B": a[feature] - b[feature]})
    write_csv(out / "acquisition/pack4_ab_paired_state.csv", p4_pair_rows)
    p4_summary = []
    for feature in p4_features:
        rows = [row for row in p4_pair_rows if row["feature"] == feature]
        if len(rows) < 5:
            continue
        diffs = [row["A_minus_B"] for row in rows]
        sd = statistics.pstdev(diffs)
        p4_summary.append({"feature": feature, "n_pairs": len(rows), "mean_A_minus_B": round(statistics.fmean(diffs), 6), "standardized_mean_difference": round(statistics.fmean(diffs) / sd, 6) if sd > 1e-9 else None, "min": round(min(diffs), 6), "max": round(max(diffs), 6)})
    p4_summary.sort(key=lambda row: abs(row["standardized_mean_difference"] or 0.0), reverse=True)
    write_csv(out / "acquisition/pack4_ab_state_top_differences.csv", p4_summary)
    # Schema / coverage information for provenance.
    schema_rows = []
    sample_columns = None
    for sample_id, sensor in list(cache)[:20]:
        cols = cache[(sample_id, sensor)]["columns"]
        sample_columns = cols if sample_columns is None else sample_columns
        for col in cols:
            schema_rows.append({"column": col, "present_in_sample": True})
    schema_summary = sorted({row["column"] for row in schema_rows})
    write_json(out / "acquisition/acquisition_schema.json", {"columns": schema_summary, "n_unique_columns_seen": len(schema_summary), "numeric_fields": list(ACQ_NUMERIC), "categorical_fields": list(ACQ_CATEGORICAL), "note": "acquisition fields are diagnostic only; no acquisition/control variables are used in any classifier"})
    top_bad = sorted(feature_consistency, key=lambda row: abs(row["mean_std_diff"]), reverse=True)[:30]
    summary = {
        "cache_files_read": len(cache),
        "bad_a5_dates": {f"{pack}|{sensor}": sorted(dates) for (pack, sensor), dates in sorted(bad_dates.items())},
        "a5_date_contrast_top": top_bad,
        "a5_contrast_note": "standardized difference of acquisition features between A5 bad and good dates; within-date class contrasts and between-date effects are not causal",
        "a5_within_date_top": within_consistency[:30],
        "a5_within_date_note": "A5 vs non-A5 within the same Pack/sensor/date; distinguishes class-specific from date-level acquisition state",
        "pack4_ab_top": p4_summary[:30],
        "pack4_ab_note": "paired A-minus-B acquisition state for 149 no-support pairs; no-support A 137 vs B 18; correlations are descriptive, not causal",
        "schema_columns": schema_summary,
        "diagnostic_only": True,
        "classifier_use": "not used; acquisition/control variables excluded from all classifiers",
    }
    write_json(out / "acquisition/acquisition_state_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=r"C:\Users\User\Desktop\Датасеты для хакатона")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "artifacts/p3_joint_sweep_acquisition_audit_20261222"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    data_root = Path(args.data_root).expanduser().resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing P3 output: {out}")
    out.mkdir(parents=True)
    for folder in (
        "pack4_support/candidates", "pack4_support/recovery", "pack4_support/evaluation",
        "acquisition", "diagnostics",
    ):
        (out / folder).mkdir(parents=True, exist_ok=True)
    logger = Logger(out / "diagnostics/execution.log")
    manifest_by_id = {row["sample_id"]: row for row in p2.read_csv(MANIFEST_PATH)}
    import subprocess
    def git_value(cmd: list[str]) -> str | None:
        try:
            return subprocess.run(["git", *cmd], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    experiment_manifest = {
        "audit": "p3_joint_sweep_acquisition_audit_20261222",
        "status": "RUNNING",
        "created_at_utc": utc_now(),
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST_PATH), "sha256": sha256_file(MANIFEST_PATH)},
            "fold_assignments": {"path": str(FOLD_PATH), "sha256": sha256_file(FOLD_PATH)},
            "pack4_no_support_census": {"path": str(CENSUS_PATH), "sha256": sha256_file(CENSUS_PATH)},
            "p2_audit_summary": {"path": str(P2_BASE / "audit_summary.json"), "sha256": sha256_file(P2_BASE / "audit_summary.json")},
            "m10_same_sensor_oof": {"path": str(M10_OOF_PATH), "sha256": sha256_file(M10_OOF_PATH)},
        },
        "protocol": {"strict_zero_shot_context": True, "target_labels_used_for_fit": False, "target_labels_used_for_selection": False, "target_features_used_for_fit": False, "production_changes": False, "classifier_use_of_acquisition_fields": False},
        "track_a_constraints": {"primary": PRIMARY, "strict_sensitivity": STRICT, "grid_step_c": GRID_STEP_C},
        "notes": NATURE,
    }
    experiment_manifest["branch"] = git_value(["branch", "--show-current"])
    experiment_manifest["head"] = git_value(["rev-parse", "HEAD"])
    status = git_value(["status", "--short"])
    experiment_manifest["git_status_short"] = status.splitlines() if status else []
    write_json(out / "experiment_manifest.json", experiment_manifest)
    logger.log(f"P3 audit start {out}")
    try:
        track_a_summary = track_a(out, data_root, manifest_by_id, logger)
        track_b_summary = track_b(out, data_root, manifest_by_id, logger)
        summary = {
            "audit": "p3_joint_sweep_acquisition_audit_20261222",
            "status": "COMPLETE",
            "created_at_utc": experiment_manifest["created_at_utc"],
            "completed_at_utc": utc_now(),
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "branch": experiment_manifest["branch"],
            "head": experiment_manifest["head"],
            "track_a_joint_sweep": track_a_summary,
            "track_b_acquisition_state": track_b_summary,
            "production_changed": False,
            "target_labels_used_for_fit": False,
            "target_labels_used_for_selection": False,
            "notes": [NATURE],
        }
        write_json(out / "audit_summary.json", summary)
        write_json(out / "experiment_manifest.json", {**experiment_manifest, "status": "COMPLETE", "completed_at_utc": summary["completed_at_utc"], "runtime_seconds": summary["runtime_seconds"]})
        logger.log("P3 audit complete; status=COMPLETE")
        print(json.dumps({"out": str(out), "runtime_seconds": summary["runtime_seconds"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(out / "experiment_manifest.json", {**experiment_manifest, "status": "FAILED", "failed_at_utc": utc_now(), "error": f"{type(exc).__name__}: {exc}"})
        logger.log(f"P3 audit FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
