#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Date-matched, read-only audit of Pack_4 paired vs unpaired source records.

Consumes only outputs of audit_pack4_unpaired_quality.py. It does not load
raw sensor files, tensors, target TEST data, or labels from the target side.
It checks whether pooled paired-vs-unpaired channel shifts persist when the
paired reference is restricted to the same Pack/class/sensor/date.

Outputs:
  summary.json
  same_date_cohort_comparison.csv
  same_date_channel_comparison.csv
  same_date_outlier_recheck.csv
  unpaired_phase_support.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


EXPECTED_PACK = "Pack_4"
EXPECTED_SENSORS = {"A", "B"}
COHORTS = {"paired", "unpaired_source_only"}
METRICS = (
    "cooling_shared_temperature_points",
    "heating_shared_temperature_points",
    "cooling_valid_channel_points",
    "heating_valid_channel_points",
    "cooling_active_channels",
    "heating_active_channels",
    "total_valid_channel_points",
    "feature_mask_coverage_fraction",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    # Keep the authored leading order while preserving every computed metric.
    ordered = list(fieldnames)
    seen = set(ordered)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                ordered.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ordered, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return None
    result = float(text)
    if not math.isfinite(result):
        return None
    return result


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def numeric_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p10": quantile(values, 0.10),
        "p90": quantile(values, 0.90),
    }


def robust_z(value: float, reference: list[float]) -> tuple[float | None, float | None, str]:
    if len(reference) < 5:
        return None, statistics.median(reference) if reference else None, "reference_n_lt_5"
    med = statistics.median(reference)
    mad = statistics.median([abs(x - med) for x in reference])
    scale = 1.4826 * mad
    method = "1.4826*MAD"
    if scale <= 1e-12:
        q25 = quantile(reference, 0.25)
        q75 = quantile(reference, 0.75)
        scale = ((q75 - q25) / 1.349) if q25 is not None and q75 is not None else 0.0
        method = "IQR/1.349"
    if scale <= 1e-12:
        if abs(value - med) <= 1e-8:
            return 0.0, med, "zero_reference_spread_equal"
        return None, med, "zero_reference_spread_different"
    return (value - med) / scale, med, method


def validate_identity_rows(rows: list[dict[str, str]], kind: str) -> None:
    required = {"sample_id", "sensor", "cohort", "true_class", "measurement_date"}
    if rows:
        missing = required - set(rows[0])
        if missing:
            raise ValueError(f"{kind} is missing columns: {sorted(missing)}")
    for i, row in enumerate(rows, start=2):
        if row.get("sensor") not in EXPECTED_SENSORS:
            raise ValueError(f"{kind} row {i}: unexpected sensor {row.get('sensor')!r}")
        if row.get("cohort") not in COHORTS:
            raise ValueError(f"{kind} row {i}: unexpected cohort {row.get('cohort')!r}")
        if not row.get("true_class", "").startswith(f"{EXPECTED_PACK}::"):
            raise ValueError(f"{kind} row {i}: class is not Pack_4 scoped")
        if len(row.get("measurement_date", "")) != 10:
            raise ValueError(f"{kind} row {i}: invalid measurement_date")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="reports/p6_pack4_unpaired_quality_audit_20261221",
        help="Directory produced by audit_pack4_unpaired_quality.py",
    )
    parser.add_argument(
        "--out",
        default="reports/p6_pack4_unpaired_date_matched_audit_20261221",
        help="New output directory; existing output is never overwritten",
    )
    parser.add_argument("--min-reference-n", type=int, default=5)
    parser.add_argument("--robust-z-threshold", type=float, default=3.5)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    if args.min_reference_n < 5:
        raise ValueError("--min-reference-n must be at least 5 for robust screening.")
    if args.robust_z_threshold <= 0:
        raise ValueError("--robust-z-threshold must be positive.")

    print("[read] record_profile.csv", flush=True)
    records = read_csv(input_dir / "record_profile.csv")
    validate_identity_rows(records, "record_profile.csv")
    print("[read] record_channel_profile.csv", flush=True)
    channels = read_csv(input_dir / "record_channel_profile.csv")
    validate_identity_rows(channels, "record_channel_profile.csv")
    print("[read] unpaired_channel_outliers.csv", flush=True)
    pooled_outliers = read_csv(input_dir / "unpaired_channel_outliers.csv")

    # One record per selected sensor/sample.
    record_index: dict[tuple[str, str], dict[str, str]] = {}
    for row in records:
        key = (row["sensor"], row["sample_id"])
        if key in record_index:
            raise ValueError(f"Duplicate sensor/sample record: {key}")
        record_index[key] = row

    # Same-date cohort comparison of phase support and mask coverage.
    by_record_cohort: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in records:
        key = (row["sensor"], row["true_class"], row["measurement_date"], row["cohort"])
        by_record_cohort[key].append(row)
    key_base = sorted({(s, c, d) for s, c, d, _ in by_record_cohort})
    cohort_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    phase_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for sensor, label, day in key_base:
        paired = by_record_cohort.get((sensor, label, day, "paired"), [])
        unpaired = by_record_cohort.get((sensor, label, day, "unpaired_source_only"), [])
        if not paired and not unpaired:
            continue
        row: dict[str, Any] = {
            "sensor": sensor,
            "true_class": label,
            "measurement_date": day,
            "paired_n": len(paired),
            "unpaired_n": len(unpaired),
        }
        for metric in METRICS:
            pvals = [v for r in paired if (v := as_float(r.get(metric))) is not None]
            uvals = [v for r in unpaired if (v := as_float(r.get(metric))) is not None]
            ps = numeric_summary(pvals)
            us = numeric_summary(uvals)
            row[f"paired_{metric}_median"] = ps["median"]
            row[f"unpaired_{metric}_median"] = us["median"]
            row[f"unpaired_minus_paired_{metric}_median"] = (
                us["median"] - ps["median"]
                if us["median"] is not None and ps["median"] is not None
                else None
            )
        cohort_rows.append(row)

        for r in unpaired:
            cool = int(float(r["cooling_shared_temperature_points"])) > 0
            heat = int(float(r["heating_shared_temperature_points"])) > 0
            phase = "both_phases" if cool and heat else "cooling_only" if cool else "heating_only" if heat else "neither_phase"
            phase_counts[sensor][phase] += 1
            phase_rows.append({
                "sample_id": r["sample_id"],
                "sensor": sensor,
                "true_class": label,
                "measurement_date": day,
                "sample_datetime_from_id": r.get("sample_datetime_from_id", ""),
                "phase_support_pattern": phase,
                "cooling_shared_temperature_points": r["cooling_shared_temperature_points"],
                "heating_shared_temperature_points": r["heating_shared_temperature_points"],
                "cooling_valid_channel_points": r["cooling_valid_channel_points"],
                "heating_valid_channel_points": r["heating_valid_channel_points"],
                "total_valid_channel_points": r["total_valid_channel_points"],
                "feature_mask_coverage_fraction": r["feature_mask_coverage_fraction"],
            })

    # Same-date channel comparison using per-measurement channel medians.
    by_channel: dict[tuple[str, str, str, str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    channel_sample_values: dict[tuple[str, str, str, str, str, str], float] = {}
    for row in channels:
        med = as_float(row.get("feature_median"))
        if med is None:
            continue
        key = (
            row["sensor"], row["true_class"], row["measurement_date"],
            row["direction"], row["channel"], row["cohort"],
        )
        by_channel[key][row["cohort"]].append(med)
        sample_key = key[:5] + (row["sample_id"],)
        if sample_key in channel_sample_values:
            raise ValueError(f"Duplicate per-sample channel median: {sample_key}")
        channel_sample_values[sample_key] = med

    comparison_keys = sorted({key[:5] for key in by_channel})
    channel_rows: list[dict[str, Any]] = []
    for sensor, label, day, direction, channel in comparison_keys:
        pvals = by_channel.get((sensor, label, day, direction, channel, "paired"), {}).get("paired", [])
        uvals = by_channel.get((sensor, label, day, direction, channel, "unpaired_source_only"), {}).get("unpaired_source_only", [])
        ps = numeric_summary(pvals)
        us = numeric_summary(uvals)
        delta = us["median"] - ps["median"] if us["median"] is not None and ps["median"] is not None else None
        channel_rows.append({
            "sensor": sensor,
            "true_class": label,
            "measurement_date": day,
            "direction": direction,
            "channel": channel,
            "paired_measurements_with_support": ps["n"],
            "unpaired_measurements_with_support": us["n"],
            "paired_median_of_measurement_medians": ps["median"],
            "unpaired_median_of_measurement_medians": us["median"],
            "unpaired_minus_paired_median": delta,
            "paired_p10": ps["p10"],
            "paired_p90": ps["p90"],
            "unpaired_p10": us["p10"],
            "unpaired_p90": us["p90"],
        })

    # Re-evaluate pooled outlier flags against same-date paired references.
    channels_by_sample_key = {
        (r["sensor"], r["sample_id"], r["direction"], r["channel"]): r
        for r in channels
    }
    paired_date_refs: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    for r in channels:
        if r["cohort"] != "paired":
            continue
        med = as_float(r.get("feature_median"))
        if med is None:
            continue
        ref_key = (r["sensor"], r["true_class"], r["measurement_date"], r["direction"], r["channel"])
        paired_date_refs[ref_key].append(med)

    recheck_rows: list[dict[str, Any]] = []
    for old in pooled_outliers:
        key = (old["sensor"], old["sample_id"], old["direction"], old["channel"])
        current = channels_by_sample_key.get(key)
        if current is None:
            raise ValueError(f"Pooled outlier is absent from channel profile: {key}")
        value = as_float(current.get("feature_median"))
        if value is None:
            raise ValueError(f"Pooled outlier has no numeric feature median: {key}")
        ref_key = (
            old["sensor"], old["true_class"], old["measurement_date"],
            old["direction"], old["channel"],
        )
        reference = paired_date_refs.get(ref_key, [])
        z_value, ref_median, method = robust_z(value, reference)
        if len(reference) < args.min_reference_n:
            result = "insufficient_same_date_reference"
        elif z_value is None:
            result = "same_date_reference_zero_spread_review"
        elif abs(z_value) >= args.robust_z_threshold:
            result = "still_extreme_after_date_match"
        else:
            result = "not_extreme_after_date_match"
        recheck_rows.append({
            "sample_id": old["sample_id"],
            "sensor": old["sensor"],
            "true_class": old["true_class"],
            "measurement_date": old["measurement_date"],
            "direction": old["direction"],
            "channel": old["channel"],
            "feature_median": value,
            "pooled_reference_n": old.get("paired_reference_n", ""),
            "pooled_robust_z": old.get("robust_z", ""),
            "same_date_reference_n": len(reference),
            "same_date_reference_median": ref_median,
            "same_date_robust_z": z_value,
            "same_date_scale_method": method,
            "same_date_recheck": result,
        })

    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(
        out_dir / "same_date_cohort_comparison.csv",
        cohort_rows,
        ["sensor", "true_class", "measurement_date", "paired_n", "unpaired_n"],
    )
    write_csv(
        out_dir / "same_date_channel_comparison.csv",
        channel_rows,
        ["sensor", "true_class", "measurement_date", "direction", "channel", "paired_measurements_with_support", "unpaired_measurements_with_support"],
    )
    write_csv(
        out_dir / "same_date_outlier_recheck.csv",
        recheck_rows,
        ["sample_id", "sensor", "true_class", "measurement_date", "direction", "channel", "feature_median", "pooled_robust_z", "same_date_reference_n", "same_date_reference_median", "same_date_robust_z", "same_date_scale_method", "same_date_recheck"],
    )
    write_csv(
        out_dir / "unpaired_phase_support.csv",
        phase_rows,
        ["sample_id", "sensor", "true_class", "measurement_date", "phase_support_pattern"],
    )

    summary = {
        "status": "passed",
        "pack": EXPECTED_PACK,
        "input_dir": str(input_dir),
        "scope": "Same-date paired reference comparison within source TRAIN only; no model fit and no target TEST data",
        "record_rows": len(records),
        "channel_profile_rows": len(channels),
        "pooled_outlier_rows_rechecked": len(recheck_rows),
        "same_date_outlier_recheck_counts": {
            status: sum(1 for row in recheck_rows if row["same_date_recheck"] == status)
            for status in sorted({row["same_date_recheck"] for row in recheck_rows})
        },
        "unpaired_phase_support_counts": {
            sensor: dict(sorted(counts.items())) for sensor, counts in sorted(phase_counts.items())
        },
        "same_date_comparison_rows": {
            "cohort": len(cohort_rows),
            "channel": len(channel_rows),
            "phase_support": len(phase_rows),
        },
        "caveats": [
            "Pooled paired reference is compared with same-date paired reference; this controls acquisition date but not within-day time-of-day drift.",
            "Same-date robust-z screening requires at least five paired records with channel support; insufficient references are not classified as outliers.",
            "Values remain provisional cached feature-space values, not raw resistance or physical concentration.",
            "The audit does not prove corruption or causality and does not exclude, relabel, or alter any record.",
            "Source labels are used only to stratify the source TRAIN audit; target TEST features and labels are not read.",
        ],
        "outputs": [
            "same_date_cohort_comparison.csv",
            "same_date_channel_comparison.csv",
            "same_date_outlier_recheck.csv",
            "unpaired_phase_support.csv",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"\nWrote date-matched audit to: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
