#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2B — paired raw timestamp alignment and temperature coverage audit.

Read-only, streaming diagnostic of Pack_2 paired raw CSVs.  Reads only
Timestamp, Chip_T0_C and Chip_T1_C; reconstructs exact raw and normalized
timestamp keys without rounding, shifting or interpolation; compares raw
intersection with normalized/temperature-valid intersection; validates the
Stage 2A matched_timestamp_count and classifies causes of missing matches.

No production code, cache, ADC policy, existing artifacts or raw data are
modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
STAGE2A_DIR = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/raw_adc_temperature_audit_v1"
STAGE2A_PAIR_SUMMARY = STAGE2A_DIR / "raw_pair_summary.csv"
STAGE2A_SUMMARY = STAGE2A_DIR / "audit_summary.json"
STAGE2A_SCRIPT = PROJECT_ROOT / "scripts/audit_pack2_raw_adc_temperature.py"
Q14_DOC = PROJECT_ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/timestamp_alignment_audit"
REPORT = PROJECT_ROOT / "reports/adc_policy_stage2a_timestamp_alignment_20261222.md"
DATA_ROOT = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
TS_COL = "Timestamp"
T0_COL = "Chip_T0_C"
T1_COL = "Chip_T1_C"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def quantiles(values: list[float]) -> dict[str, float]:
    values = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not values:
        return {"n": 0}

    def pct(q: float) -> float:
        pos = (len(values) - 1) * q
        left = int(math.floor(pos))
        right = int(math.ceil(pos))
        if left == right:
            return values[left]
        weight = pos - left
        return values[left] * (1 - weight) + values[right] * weight

    return {"n": len(values), "min": values[0], "p10": pct(0.10), "p50": pct(0.50), "p90": pct(0.90), "max": values[-1], "mean": statistics.fmean(values)}


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.casefold() in {"nan", "na", "n/a", "none", "null"}:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def scan_file(path: Path) -> dict[str, Any]:
    """Stream only Timestamp/Chip_T0_C/Chip_T1_C; mirror normalization first-row semantics."""
    raw_rows = 0
    invalid_timestamp_rows = 0
    duplicate_rows = 0
    first_row_by_ts: dict[float, tuple[str, str, str]] = {}
    numeric_rows: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        index = {name: header.index(name) for name in (TS_COL, T0_COL, T1_COL)}
        ts_i, t0_i, t1_i = index[TS_COL], index[T0_COL], index[T1_COL]
        for row in reader:
            raw_rows += 1
            ts_raw = row[ts_i] if ts_i < len(row) else ""
            ts = parse_float(ts_raw)
            if ts is None:
                invalid_timestamp_rows += 1
                continue
            numeric_rows.append(ts)
            if ts in first_row_by_ts:
                duplicate_rows += 1
                continue
            first_row_by_ts[ts] = (
                row[t0_i] if t0_i < len(row) else "",
                row[t1_i] if t1_i < len(row) else "",
                ts_raw.strip(),
            )
    normalized: set[float] = set()
    t0_numeric: set[float] = set()
    t1_numeric: set[float] = set()
    t0t1_numeric: set[float] = set()
    missing_or_non_numeric_temp_ts: set[float] = set()
    non_integer_timestamps = 0
    non_integer_examples: list[float] = []
    for ts, (t0_raw, t1_raw, _ts_raw) in first_row_by_ts.items():
        if ts != int(ts):
            non_integer_timestamps += 1
            if len(non_integer_examples) < 5:
                non_integer_examples.append(ts)
        t0 = parse_float(t0_raw)
        t1 = parse_float(t1_raw)
        if t0 is not None:
            t0_numeric.add(ts)
        if t1 is not None:
            t1_numeric.add(ts)
        if t0 is not None and t1 is not None:
            t0t1_numeric.add(ts)
            normalized.add(ts)
        else:
            missing_or_non_numeric_temp_ts.add(ts)
    raw_set = set(first_row_by_ts)
    return {
        "raw_rows": raw_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "duplicate_rows": duplicate_rows,
        "valid_numeric_timestamp_rows": len(numeric_rows),
        "unique_raw_timestamps": raw_set,
        "normalized_timestamps": normalized,
        "t0_numeric": t0_numeric,
        "t1_numeric": t1_numeric,
        "t0t1_numeric": t0t1_numeric,
        "missing_or_non_numeric_temp_ts": missing_or_non_numeric_temp_ts,
        "non_integer_timestamps": non_integer_timestamps,
        "non_integer_examples": non_integer_examples,
        "raw_min": min(raw_set) if raw_set else None,
        "raw_max": max(raw_set) if raw_set else None,
    }


def nearest_offsets(a_sorted: list[float], b_sorted: list[float]) -> list[float]:
    """Descriptive nearest-neighbor A-B deltas; NOT used for matching/intersection."""
    if not a_sorted or not b_sorted:
        return []
    j = 0
    deltas = []
    for a in a_sorted:
        while j + 1 < len(b_sorted) and abs(b_sorted[j + 1] - a) < abs(b_sorted[j] - a):
            j += 1
        deltas.append(a - b_sorted[j])
    return deltas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out).resolve()
    report_path = Path(args.report).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2B output: {out}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2B report: {report_path}")
    out.mkdir(parents=True)
    (out / "samples").mkdir(exist_ok=True)

    manifest_rows = {row["sample_id"]: row for row in read_csv(MANIFEST)}
    stage2a_rows = read_csv(STAGE2A_PAIR_SUMMARY)
    stage2a_by_id = {row["sample_id"]: row for row in stage2a_rows}
    expected_ids = sorted(stage2a_by_id)
    if len(expected_ids) != 415:
        raise RuntimeError(f"Expected 415 Stage 2A pairs, got {len(expected_ids)}")
    # Deterministic sample: first 3 matched pairs and first 3 unmatched pairs, sorted by sample_id.
    matched_ids = sorted(sid for sid, row in stage2a_by_id.items() if int(float(row["matched_timestamp_count"])) > 0)
    unmatched_ids = sorted(sid for sid, row in stage2a_by_id.items() if int(float(row["matched_timestamp_count"])) == 0)
    selected_matched = matched_ids[:3]
    selected_unmatched = unmatched_ids[:3]
    selected = selected_matched + selected_unmatched

    pair_rows = []
    sample_rows = []
    nonmatching_examples = []
    per_sensor_rows = []
    timestamp_scan = {}
    for sample_id in expected_ids:
        m = manifest_rows[sample_id]
        stage2a = stage2a_by_id[sample_id]
        scans = {}
        for sensor in ("A", "B"):
            path = DATA_ROOT / m["file_" + sensor].replace("\\", "/")
            scans[sensor] = scan_file(path)
            timestamp_scan[(sample_id, sensor)] = scans[sensor]
            per_sensor_rows.append({
                "sample_id": sample_id, "sensor": sensor, "raw_file": m["file_" + sensor],
                "raw_rows": scans[sensor]["raw_rows"], "invalid_timestamp_rows": scans[sensor]["invalid_timestamp_rows"],
                "duplicate_rows": scans[sensor]["duplicate_rows"], "unique_raw_timestamps": len(scans[sensor]["unique_raw_timestamps"]),
                "unique_normalized_timestamps": len(scans[sensor]["normalized_timestamps"]),
                "t0_numeric_timestamps": len(scans[sensor]["t0_numeric"]), "t1_numeric_timestamps": len(scans[sensor]["t1_numeric"]),
                "t0t1_numeric_timestamps": len(scans[sensor]["t0t1_numeric"]),
                "missing_or_non_numeric_temp_timestamps": len(scans[sensor]["missing_or_non_numeric_temp_ts"]),
                "non_integer_timestamps": scans[sensor]["non_integer_timestamps"],
                "raw_timestamp_min": scans[sensor]["raw_min"], "raw_timestamp_max": scans[sensor]["raw_max"],
            })
        a = scans["A"]
        b = scans["B"]
        raw_a, raw_b = a["unique_raw_timestamps"], b["unique_raw_timestamps"]
        norm_a, norm_b = a["normalized_timestamps"], b["normalized_timestamps"]
        raw_inter = raw_a & raw_b
        norm_inter = norm_a & norm_b
        raw_full = raw_a == raw_b
        norm_full = norm_a == norm_b
        raw_union = raw_a | raw_b
        norm_union = norm_a | norm_b
        raw_ratio_min = len(raw_inter) / min(len(raw_a), len(raw_b)) if raw_a and raw_b else 0.0
        raw_jaccard = len(raw_inter) / len(raw_union) if raw_union else 0.0
        norm_ratio_min = len(norm_inter) / min(len(norm_a), len(norm_b)) if norm_a and norm_b else 0.0
        norm_jaccard = len(norm_inter) / len(norm_union) if norm_union else 0.0
        lost_after_temp = len(raw_inter) - len(norm_inter)
        temp_coverage_diff = bool(raw_inter) and len(norm_inter) < len(raw_inter)
        raw_class = "full" if raw_full else ("partial" if raw_inter else "none")
        norm_class = "full" if norm_full else ("partial" if norm_inter else "none")
        if len(raw_inter) == 0:
            no_match_reason = "raw_timestamp_no_exact_overlap"
        elif len(norm_inter) == 0:
            no_match_reason = "temperature_filtering_removed_all_raw_overlaps"
        elif len(norm_inter) < len(raw_inter):
            no_match_reason = "partial_raw_overlap_lost_to_temperature_filtering"
        else:
            no_match_reason = "raw_overlap_fully_survived_temperature_filtering"
        stage2a_matched = int(float(stage2a["matched_timestamp_count"]))
        nearest = nearest_offsets(sorted(raw_a), sorted(raw_b))
        offsets_sorted = sorted(nearest)
        abs_offsets = sorted(abs(x) for x in nearest)
        meta = {
            "sample_id": sample_id, "class_label": stage2a["class_label"],
            "class": stage2a["class_label"].split("::")[-1],
            "stage2a_matched_timestamp_count": stage2a_matched,
            "raw_full_intersection": raw_full, "raw_intersection_class": raw_class,
            "normalized_full_intersection": norm_full, "normalized_intersection_class": norm_class,
            "raw_rows_A": a["raw_rows"], "raw_rows_B": b["raw_rows"],
            "invalid_timestamp_rows_A": a["invalid_timestamp_rows"], "invalid_timestamp_rows_B": b["invalid_timestamp_rows"],
            "duplicate_rows_A": a["duplicate_rows"], "duplicate_rows_B": b["duplicate_rows"],
            "unique_raw_A": len(raw_a), "unique_raw_B": len(raw_b),
            "unique_normalized_A": len(norm_a), "unique_normalized_B": len(norm_b),
            "t0_numeric_A": len(a["t0_numeric"]), "t0_numeric_B": len(b["t0_numeric"]),
            "t1_numeric_A": len(a["t1_numeric"]), "t1_numeric_B": len(b["t1_numeric"]),
            "t0t1_numeric_A": len(a["t0t1_numeric"]), "t0t1_numeric_B": len(b["t0t1_numeric"]),
            "missing_or_non_numeric_temp_ts_A": len(a["missing_or_non_numeric_temp_ts"]),
            "missing_or_non_numeric_temp_ts_B": len(b["missing_or_non_numeric_temp_ts"]),
            "raw_intersection_count": len(raw_inter), "raw_union_count": len(raw_union),
            "raw_intersection_ratio_min": round(raw_ratio_min, 6), "raw_jaccard": round(raw_jaccard, 6),
            "normalized_intersection_count": len(norm_inter), "normalized_union_count": len(norm_union),
            "normalized_intersection_ratio_min": round(norm_ratio_min, 6), "normalized_jaccard": round(norm_jaccard, 6),
            "intersection_lost_after_temperature_filtering": lost_after_temp,
            "temperature_coverage_differs_at_common_timestamps": temp_coverage_diff,
            "no_match_reason": no_match_reason,
            "stage2a_count_equals_normalized_intersection": stage2a_matched == len(norm_inter),
            "nearest_abs_offset_ms_mean": statistics.fmean(abs_offsets) if abs_offsets else None,
            "nearest_abs_offset_ms_p50": statistics.median(abs_offsets) if abs_offsets else None,
            "nearest_abs_offset_ms_p90": quantiles(abs_offsets).get("p90") if abs_offsets else None,
            "nearest_abs_offset_ms_min": abs_offsets[0] if abs_offsets else None,
            "nearest_signed_offset_ms_p50": statistics.median(offsets_sorted) if offsets_sorted else None,
            "non_integer_timestamps_A": a["non_integer_timestamps"], "non_integer_timestamps_B": b["non_integer_timestamps"],
        }
        pair_rows.append(meta)
        if sample_id in selected:
            sample_rows.append({
                "selection_group": "matched" if sample_id in selected_matched else "unmatched",
                **{k: meta[k] for k in ("sample_id", "class", "stage2a_matched_timestamp_count", "raw_rows_A", "raw_rows_B", "unique_raw_A", "unique_raw_B", "unique_normalized_A", "unique_normalized_B", "t0t1_numeric_A", "t0t1_numeric_B", "missing_or_non_numeric_temp_ts_A", "missing_or_non_numeric_temp_ts_B", "raw_intersection_count", "normalized_intersection_count", "intersection_lost_after_temperature_filtering", "raw_intersection_class", "normalized_intersection_class", "raw_intersection_ratio_min", "normalized_intersection_ratio_min")},
            })
            if sample_id in selected_unmatched or meta["raw_intersection_count"] < min(len(raw_a), len(raw_b)):
                sorted_a = sorted(raw_a)
                sorted_b = sorted(raw_b)
                for a_ts in sorted_a[:8]:
                    nearest_b = min(sorted_b, key=lambda x: abs(x - a_ts))
                    nonmatching_examples.append({
                        "selection_group": "matched" if sample_id in selected_matched else "unmatched",
                        "sample_id": sample_id, "sensor_A_timestamp_ms": a_ts, "nearest_sensor_B_timestamp_ms": nearest_b,
                        "signed_A_minus_nearest_B_ms": a_ts - nearest_b, "exact_match_in_B": a_ts in raw_b,
                    })
                for b_ts in sorted_b[:8]:
                    nearest_a = min(sorted_a, key=lambda x: abs(x - b_ts))
                    nonmatching_examples.append({
                        "selection_group": "matched" if sample_id in selected_matched else "unmatched",
                        "sample_id": sample_id, "sensor_A_timestamp_ms": nearest_a, "nearest_sensor_B_timestamp_ms": b_ts,
                        "signed_A_minus_nearest_B_ms": nearest_a - b_ts, "exact_match_in_B": nearest_a in raw_b,
                    })

    write_csv(out / "per_pair_timestamp_diagnostics.csv", pair_rows)
    write_csv(out / "per_sensor_timestamp_groups.csv", per_sensor_rows)
    write_csv(out / "samples/selected_pairs_diagnostics.csv", sample_rows)
    write_csv(out / "samples/nonmatching_timestamp_examples.csv", nonmatching_examples)
    write_csv(out / "samples/selected_sample_ids.csv", [{"sample_id": sid, "selection_group": "matched" if sid in selected_matched else "unmatched", "stage2a_matched_timestamp_count": stage2a_by_id[sid]["matched_timestamp_count"]} for sid in selected])

    # Aggregates.
    raw_full = sum(1 for r in pair_rows if r["raw_intersection_class"] == "full")
    raw_partial = sum(1 for r in pair_rows if r["raw_intersection_class"] == "partial")
    raw_none = sum(1 for r in pair_rows if r["raw_intersection_class"] == "none")
    norm_full = sum(1 for r in pair_rows if r["normalized_intersection_class"] == "full")
    norm_partial = sum(1 for r in pair_rows if r["normalized_intersection_class"] == "partial")
    norm_none = sum(1 for r in pair_rows if r["normalized_intersection_class"] == "none")
    matched_any = sum(1 for r in pair_rows if r["normalized_intersection_count"] > 0)
    raw_any = sum(1 for r in pair_rows if r["raw_intersection_count"] > 0)
    temp_diff_pairs = sum(1 for r in pair_rows if r["temperature_coverage_differs_at_common_timestamps"])
    temp_loss_total = sum(r["intersection_lost_after_temperature_filtering"] for r in pair_rows)
    raw_inter_total = sum(r["raw_intersection_count"] for r in pair_rows)
    norm_inter_total = sum(r["normalized_intersection_count"] for r in pair_rows)
    stage2a_mismatch = sum(1 for r in pair_rows if not r["stage2a_count_equals_normalized_intersection"])
    reason_counts = Counter(r["no_match_reason"] for r in pair_rows)
    raw_full_equal_sets = sum(1 for r in pair_rows if r["raw_full_intersection"])
    full_raw_but_temp_loss = sum(1 for r in pair_rows if r["raw_full_intersection"] and r["normalized_intersection_count"] < r["raw_intersection_count"])
    raw_partial_ratio = [r["raw_intersection_ratio_min"] for r in pair_rows]
    raw_jaccards = [r["raw_jaccard"] for r in pair_rows]
    norm_ratio = [r["normalized_intersection_ratio_min"] for r in pair_rows]
    norm_jaccards = [r["normalized_jaccard"] for r in pair_rows]
    offset_p50 = [r["nearest_abs_offset_ms_p50"] for r in pair_rows if r["nearest_abs_offset_ms_p50"] is not None]
    offset_mean = [r["nearest_abs_offset_ms_mean"] for r in pair_rows if r["nearest_abs_offset_ms_mean"] is not None]
    signed_p50 = [r["nearest_signed_offset_ms_p50"] for r in pair_rows if r["nearest_signed_offset_ms_p50"] is not None]

    # Class-level summary.
    class_rows = []
    for class_name in CLASSES:
        rows = [r for r in pair_rows if r["class"] == class_name]
        class_rows.append({
            "class": class_name, "n_pairs": len(rows),
            "raw_full": sum(1 for r in rows if r["raw_intersection_class"] == "full"),
            "raw_partial": sum(1 for r in rows if r["raw_intersection_class"] == "partial"),
            "raw_none": sum(1 for r in rows if r["raw_intersection_class"] == "none"),
            "normalized_full": sum(1 for r in rows if r["normalized_intersection_class"] == "full"),
            "normalized_partial": sum(1 for r in rows if r["normalized_intersection_class"] == "partial"),
            "normalized_none": sum(1 for r in rows if r["normalized_intersection_class"] == "none"),
            "mean_raw_intersection_ratio_min": round(statistics.fmean([r["raw_intersection_ratio_min"] for r in rows]), 6),
            "median_raw_intersection_ratio_min": round(statistics.median([r["raw_intersection_ratio_min"] for r in rows]), 6),
            "mean_normalized_intersection_ratio_min": round(statistics.fmean([r["normalized_intersection_ratio_min"] for r in rows]), 6),
            "median_normalized_intersection_ratio_min": round(statistics.median([r["normalized_intersection_ratio_min"] for r in rows]), 6),
            "mean_raw_intersection_count": round(statistics.fmean([r["raw_intersection_count"] for r in rows]), 3),
            "mean_normalized_intersection_count": round(statistics.fmean([r["normalized_intersection_count"] for r in rows]), 3),
            "pairs_with_matched_temp": sum(1 for r in rows if r["normalized_intersection_count"] > 0),
            "pairs_raw_intersection_positive": sum(1 for r in rows if r["raw_intersection_count"] > 0),
            "temp_loss_total": sum(r["intersection_lost_after_temperature_filtering"] for r in rows),
        })
    write_csv(out / "class_summary.csv", class_rows)

    # Sensor/group distribution.
    sensor_rows = []
    for label, sensor_rows_all, key in [
        ("rows", per_sensor_rows, "raw_rows"),
        ("unique_raw", per_sensor_rows, "unique_raw_timestamps"),
        ("normalized", per_sensor_rows, "unique_normalized_timestamps"),
        ("t0t1_numeric", per_sensor_rows, "t0t1_numeric_timestamps"),
        ("missing_temp", per_sensor_rows, "missing_or_non_numeric_temp_timestamps"),
    ]:
        for sensor in ("A", "B"):
            vals = [float(r[key]) for r in sensor_rows_all if r["sensor"] == sensor]
            q = quantiles(vals)
            sensor_rows.append({"metric": label, "sensor": sensor, "n_files": len(vals), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}})
    write_csv(out / "timestamp_group_distributions.csv", sensor_rows)

    # Cause classification among pairs with zero normalized matches.
    zero_norm = [r for r in pair_rows if r["normalized_intersection_count"] == 0]
    zero_causes = {
        "zero_normalized_matches_pairs": len(zero_norm),
        "raw_intersection_zero": sum(1 for r in zero_norm if r["raw_intersection_count"] == 0),
        "raw_intersection_positive_but_temperature_filtered": sum(1 for r in zero_norm if r["raw_intersection_count"] > 0),
        "mean_unique_raw_A_zero_norm": round(statistics.fmean([r["unique_raw_A"] for r in zero_norm]), 3),
        "mean_unique_raw_B_zero_norm": round(statistics.fmean([r["unique_raw_B"] for r in zero_norm]), 3),
        "mean_missing_temp_A_zero_norm": round(statistics.fmean([r["missing_or_non_numeric_temp_ts_A"] for r in zero_norm]), 3),
        "mean_missing_temp_B_zero_norm": round(statistics.fmean([r["missing_or_non_numeric_temp_ts_B"] for r in zero_norm]), 3),
        "no_match_reason_counts": dict(reason_counts),
    }

    offset_summary = {
        "nearest_abs_offset_ms_p50": quantiles(offset_p50),
        "nearest_abs_offset_ms_mean": quantiles(offset_mean),
        "nearest_signed_offset_ms_p50": quantiles(signed_p50),
        "note": "nearest-neighbor offsets are descriptive only; no shift/rounding was used for intersection matching",
    }
    raw_full_sets = [r for r in pair_rows if r["raw_full_intersection"]]
    identical_examples = raw_full_sets[0]["sample_id"] if raw_full_sets else None
    summary = {
        "schema": "stage2b_pack2_timestamp_alignment_audit_v1",
        "created_at_utc": utc_now(),
        "pack": "Pack_2",
        "n_pairs": len(pair_rows),
        "n_raw_files": len(pair_rows) * 2,
        "q14": "Organizer Q14: confirmed Pack_2 pair exp161/exp165; synchronous experiments have identical timestamps.",
        "matching_method": {
            "raw_timestamp_key": "exact finite float Timestamp value in Unix milliseconds; no rounding, shifting, interpolation or tolerance",
            "raw_unique": "unique valid Timestamp values; duplicates are counted but set intersection uses unique keys",
            "normalized_key": "unique exact Timestamp with finite numeric Chip_T0_C and Chip_T1_C on the first row of that Timestamp group (mirrors normalize_timestamp_groups keep_first and mean_chip_t0_t1 validation)",
            "matched_intersection": "sorted set intersection of normalized timestamp keys; equivalent to Stage 2A temperature_by_timestamp intersection",
            "raw_intersection": "exact set intersection of raw unique Timestamp keys",
            "normalized_intersection": "exact set intersection of normalized (temperature-valid) Timestamp keys",
            "lost_after_temp": "raw_intersection - normalized_intersection; timestamps present on both raw sides but excluded because at least one side lacked valid Chip_T0_C/Chip_T1_C",
            "intersection_ratio_min": "|A intersect B| / min(|A|, |B|)",
            "jaccard": "|A intersect B| / |A union B|",
            "full_intersection": "raw/normalized sets are exactly equal",
            "nearest_offsets": "descriptive nearest-neighbor A-B deltas only; never used for matching",
        },
        "cohort": {
            "pairs": len(pair_rows),
            "raw_intersection_pairs_positive": raw_any,
            "raw_full_pairs": raw_full,
            "raw_partial_pairs": raw_partial,
            "raw_none_pairs": raw_none,
            "normalized_intersection_pairs_positive": matched_any,
            "normalized_full_pairs": norm_full,
            "normalized_partial_pairs": norm_partial,
            "normalized_none_pairs": norm_none,
            "stage2a_pairs_with_matched_timestamps": matched_any,
            "stage2a_matched_total": sum(int(float(r["matched_timestamp_count"])) for r in stage2a_rows),
            "raw_intersection_total": raw_inter_total,
            "normalized_intersection_total": norm_inter_total,
            "intersection_lost_after_temperature_total": temp_loss_total,
            "pairs_with_temperature_coverage_diff_at_common_timestamps": temp_diff_pairs,
            "raw_full_but_temperature_coverage_differs_pairs": full_raw_but_temp_loss,
            "stage2a_count_mismatch_vs_normalized_intersection": stage2a_mismatch,
            "raw_full_timestamp_set_equal_pairs": raw_full_equal_sets,
            "zero_normalized_matches_causes": zero_causes,
        },
        "distributions": {
            "raw_intersection_ratio_min": quantiles(raw_partial_ratio),
            "raw_jaccard": quantiles(raw_jaccards),
            "normalized_intersection_ratio_min": quantiles(norm_ratio),
            "normalized_jaccard": quantiles(norm_jaccards),
            "nearest_offsets": offset_summary,
        },
        "selected_samples": {
            "matched_stage2a": selected_matched,
            "unmatched_stage2a": selected_unmatched,
            "deterministic_rule": "first 3 sorted sample_id with Stage 2A matched_timestamp_count>0 and first 3 sorted with count==0; full cohort also audited",
        },
        "raw_timestamp_format": {
            "observed": "integer Unix milliseconds as text (e.g. 1791811093873); parsed as float without rounding",
            "non_integer_timestamps_total": sum(r["non_integer_timestamps_A"] + r["non_integer_timestamps_B"] for r in pair_rows),
            "non_integer_examples": sorted({value for (sid, sensor), scan in timestamp_scan.items() for value in scan["non_integer_examples"]})[:5],
            "representation_note": "raw Timestamp text is integer ms; normalization preserves exact float ms and groups by exact timestamp; no formatting-only mismatch is expected or observed in intersecting values",
        },
        "artifacts": {
            "per_pair": "per_pair_timestamp_diagnostics.csv",
            "per_sensor": "per_sensor_timestamp_groups.csv",
            "class_summary": "class_summary.csv",
            "distributions": "timestamp_group_distributions.csv",
            "samples": "samples/selected_pairs_diagnostics.csv, samples/nonmatching_timestamp_examples.csv, samples/selected_sample_ids.csv",
        },
        "limitations": [
            "Timestamp equality is evaluated exact at millisecond value; no tolerance/rounding/shift is allowed or applied.",
            "Q14 states identical timestamps; this audit tests the observed raw ms values and distinguishes value mismatch from temperature availability and from audit matching semantics.",
            "Nearest-neighbor offsets are descriptive only and are not used as matching evidence.",
            "Temperature validity is evaluated on the first row of each Timestamp group, matching normalize_timestamp_groups keep_first semantics; duplicate-row temperature values are not used.",
            "No per-observation raw ADC/temperature audit is repeated; no cache/model/production change is made.",
        ],
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
            "stage2a_pair_summary": {"path": str(STAGE2A_PAIR_SUMMARY), "sha256": sha256_file(STAGE2A_PAIR_SUMMARY)},
            "stage2a_summary": {"path": str(STAGE2A_SUMMARY), "sha256": sha256_file(STAGE2A_SUMMARY)},
            "stage2a_script": {"path": str(STAGE2A_SCRIPT), "sha256": sha256_file(STAGE2A_SCRIPT)},
            "organizer_clarifications": {"path": str(Q14_DOC), "sha256": sha256_file(Q14_DOC)},
        },
        "environment": {"python": sys.version, "platform": platform.platform()},
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(out / "timestamp_alignment_summary.json", summary)
    write_json(out / "inputs_hashes.json", summary["inputs"])
    print(json.dumps({"out": str(out), "cohort": summary["cohort"], "runtime_seconds": summary["runtime_seconds"]}, indent=2, ensure_ascii=False))
    print("REPORT_TO_BE_WRITTEN_BY_ANALYST", str(report_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
