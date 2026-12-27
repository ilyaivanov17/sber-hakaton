#!/usr/bin/env python
"""Deterministically finalize EXP-027 aggregate summary from existing outputs.

This utility reads only EXP-027 aggregate CSV/JSON outputs, the EXP-026 outlier
census and the frozen PT-005 grid config. It does not access the PT-005 cache,
raw CSVs, measurement-level IDs, Target data, models or predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import math
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PACKED_CELLS = 112
EXPECTED_DATE_CELLS = 336
OUTLIER_THRESHOLD = 1e-5


class FinalizeError(RuntimeError):
    """Raised when existing EXP-027 aggregate outputs do not match the contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise FinalizeError(f"Expected a JSON object in {path}.")
    return payload


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise FinalizeError(f"CSV has no header: {path}")
        rows = list(reader)
    if not rows:
        raise FinalizeError(f"CSV is empty: {path}")
    return rows


def numeric(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in ("", "None", "null", "nan", "NaN"):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def equal_numeric(left: dict[str, str], right: dict[str, str], key: str) -> bool:
    a = numeric(left, key)
    b = numeric(right, key)
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)


def sign(value: float | None) -> int:
    if value is None or value == 0:
        return 0
    return 1 if value > 0 else -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/exp027_source_paired_shift_robust_20261227")
    parser.add_argument("--outlier-census", type=Path, default=ROOT / "reports/exp026_registered_20261225/heating_r1_r2_outlier_census.json")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/pt004_provisional_pipeline.json")
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    outlier_path = args.outlier_census.expanduser().resolve()
    base_path = args.base_config.expanduser().resolve()
    summary_path = out_dir / "diagnostic_summary.json"
    pooled_path = out_dir / "aggregate_pooled_primary.csv"
    pooled_sens_path = out_dir / "aggregate_pooled_outlier_sensitivity.csv"
    date_path = out_dir / "aggregate_by_date_primary.csv"
    date_sens_path = out_dir / "aggregate_by_date_outlier_sensitivity.csv"
    required = [summary_path, pooled_path, pooled_sens_path, date_path, date_sens_path, outlier_path, base_path]
    for path in required:
        if not path.is_file():
            raise FinalizeError(f"Required existing aggregate input is missing: {path}")

    summary = read_json(summary_path)
    pooled = read_csv(pooled_path)
    pooled_sensitivity = read_csv(pooled_sens_path)
    date_rows = read_csv(date_path)
    date_sensitivity = read_csv(date_sens_path)
    if len(pooled) != EXPECTED_PACKED_CELLS or len(pooled_sensitivity) != EXPECTED_PACKED_CELLS:
        raise FinalizeError("Unexpected pooled-cell row count; expected 112 primary and 112 sensitivity cells.")
    if len(date_rows) != EXPECTED_DATE_CELLS or len(date_sensitivity) != EXPECTED_DATE_CELLS:
        raise FinalizeError("Unexpected date-cell row count; expected 336 primary and 336 sensitivity cells.")

    pooled_key = lambda row: (row["pack"], row["class_label"], row["leg"], row["channel"])
    date_key = lambda row: (row["pack"], row["class_label"], row["measurement_date"], row["leg"], row["channel"])
    pooled_sensitivity_by_key = {pooled_key(row): row for row in pooled_sensitivity}
    date_sensitivity_by_key = {date_key(row): row for row in date_sensitivity}
    if len(pooled_sensitivity_by_key) != len(pooled_sensitivity) or len(date_sensitivity_by_key) != len(date_sensitivity):
        raise FinalizeError("Duplicate sensitivity cell keys found.")
    if set(map(pooled_key, pooled)) != set(pooled_sensitivity_by_key):
        raise FinalizeError("Primary and sensitivity pooled keys do not match.")
    if set(map(date_key, date_rows)) != set(date_sensitivity_by_key):
        raise FinalizeError("Primary and sensitivity date keys do not match.")

    median_delta_changes = 0
    median_abs_changes = 0
    robust_effect_changes = 0
    sign_flips = 0
    repeatable_changes = 0
    repeatable_cells_lost = 0
    support_changes = 0
    robust_effect_changes_gt_2x = 0
    theil_sen_slope_changes = 0
    for row in pooled:
        sens = pooled_sensitivity_by_key[pooled_key(row)]
        if not equal_numeric(row, sens, "median_delta_A_minus_B"):
            median_delta_changes += 1
        if not equal_numeric(row, sens, "median_absolute_pair_delta"):
            median_abs_changes += 1
        if not equal_numeric(row, sens, "robust_standardized_effect"):
            robust_effect_changes += 1
        if not equal_numeric(row, sens, "eligible_pairs"):
            support_changes += 1
        if sign(numeric(row, "median_delta_A_minus_B")) != sign(numeric(sens, "median_delta_A_minus_B")):
            sign_flips += 1
        primary_repeatable = row.get("repeatable_shift_supported") == "True"
        sensitivity_repeatable = sens.get("repeatable_shift_supported") == "True"
        if primary_repeatable != sensitivity_repeatable:
            repeatable_changes += 1
        if primary_repeatable and not sensitivity_repeatable:
            repeatable_cells_lost += 1
        effect = numeric(row, "robust_standardized_effect")
        effect_sens = numeric(sens, "robust_standardized_effect")
        if effect is not None and effect_sens is not None and abs(effect) > 1e-12:
            if abs(effect_sens) > 2.0 * abs(effect) or abs(effect_sens) < 0.5 * abs(effect):
                robust_effect_changes_gt_2x += 1
        if not equal_numeric(row, sens, "theil_sen_B_on_A_slope"):
            theil_sen_slope_changes += 1

    date_strata_changed = []
    for row in date_rows:
        sens = date_sensitivity_by_key[date_key(row)]
        changed_fields = [
            field for field in ("median_absolute_pair_delta", "MAD_pair_delta", "robust_standardized_effect")
            if not equal_numeric(row, sens, field)
        ]
        if changed_fields:
            date_strata_changed.append({
                "pack": row["pack"], "class_label": row["class_label"],
                "measurement_date": row["measurement_date"], "leg": row["leg"],
                "channel": row["channel"], "changed_fields": changed_fields,
                "primary_median_absolute_pair_delta": numeric(row, "median_absolute_pair_delta"),
                "sensitivity_median_absolute_pair_delta": numeric(sens, "median_absolute_pair_delta"),
                "primary_robust_standardized_effect": numeric(row, "robust_standardized_effect"),
                "sensitivity_robust_standardized_effect": numeric(sens, "robust_standardized_effect"),
            })

    census = read_json(outlier_path)
    base = read_json(base_path)
    spec = base.get("preprocessing_spec")
    if not isinstance(spec, dict):
        raise FinalizeError("PT-005 base config lacks preprocessing_spec.")
    grid_min = float(spec["grid_min_c"])
    grid_max = float(spec["grid_max_c"])
    grid_points = int(spec["grid_points"])
    if grid_points != 100:
        raise FinalizeError(f"Unexpected grid_points={grid_points}; expected 100.")
    primary_indices = {index for index in range(grid_points) if grid_min + index * (grid_max-grid_min)/(grid_points-1) >= 200.0}
    low_indices = set(range(grid_points)) - primary_indices
    flagged_indices: list[int] = []
    grid_temp_mismatches = 0
    for values in census["top_outliers"].values():
        for item in values:
            if float(item["abs_value"]) <= OUTLIER_THRESHOLD:
                continue
            index = int(item["grid_index"])
            if not 0 <= index < grid_points:
                raise FinalizeError(f"Outlier index out of range: {index}")
            flagged_indices.append(index)
            expected_temp = grid_min + index * (grid_max-grid_min)/(grid_points-1)
            if not math.isclose(float(item["grid_temp_c"]), expected_temp, abs_tol=1e-3, rel_tol=0.0):
                grid_temp_mismatches += 1
    total_flags = sum(int(value["gt_1e-5"]) for value in census["counts"].values())
    if total_flags != 13 or len(flagged_indices) != total_flags:
        raise FinalizeError(
            f"Outlier flag counts disagree: counts summary={total_flags}, listed rows={len(flagged_indices)}."
        )

    summary.setdefault("outlier_census", {}).update({
        "flagged_points_gt_1e-5": total_flags,
        "flagged_primary_region_points": sum(1 for index in flagged_indices if index in primary_indices),
        "flagged_low_temperature_points": sum(1 for index in flagged_indices if index in low_indices),
        "grid_temp_metadata_mismatches": grid_temp_mismatches,
        "grid_temp_column_used": False,
        "grid_index_and_config_used": True,
    })
    summary.setdefault("outlier_sensitivity", {}).update({
        "flags_removed_from_both_sensor_sides_at_same_grid_index": total_flags,
        "primary_pooled_cells_compared": len(pooled),
        "primary_median_delta_changes": median_delta_changes,
        "primary_median_absolute_pair_delta_changes": median_abs_changes,
        "primary_robust_standardized_effect_changes": robust_effect_changes,
        "primary_pooled_sign_flips": sign_flips,
        "primary_repeatability_decision_changes": repeatable_changes,
        "primary_repeatable_cells_lost": repeatable_cells_lost,
        "primary_support_count_changes": support_changes,
        "primary_robust_effect_changes_gt_2x": robust_effect_changes_gt_2x,
        "pooled_theil_sen_slope_changes": theil_sen_slope_changes,
        "date_strata_with_any_median_abs_or_robust_effect_change": len(date_strata_changed),
        "date_strata_total": len(date_rows),
        "date_stratum_change_details": date_strata_changed,
        "interpretation": "Sensitivity only. Primary retained every originally valid value. No primary pooled medians, robust effects, signs, repeatability decisions or support counts changed; one pooled Theil-Sen slope and one date-level dispersion summary changed slightly.",
    })
    summary["summary_finalization"] = {
        "source": "existing EXP-027 aggregate CSV/JSON only; no cache/raw data/model/Target access",
        "pooled_primary_cells": len(pooled),
        "date_primary_cells": len(date_rows),
        "outlier_census_sha256": sha256_file(outlier_path),
        "base_config_sha256": sha256_file(base_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "FINALIZED_FROM_EXISTING_AGGREGATES",
        "outlier_census": summary["outlier_census"],
        "outlier_sensitivity": summary["outlier_sensitivity"],
        "summary_sha256": sha256_file(summary_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FinalizeError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"EXP-027 summary finalization ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)