#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7-A raw trace root-cause diagnostics for Pack_2 / Pack_4 (read-only).

Streams raw CSVs, recovers phases from UserLabel (purge/analyte/air), checks
duplicates, ADC out-of-range values, R11/R12 missingness, channel presence,
temperature range/loops and builds temperature-aligned traces. Also derives
raw phase-compensated heating/cooling features and class separability (eta^2)
to compare with cached feature separability; target labels are used post-hoc
for the separability diagnostic only. No production preprocessing is changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402

ADC_MAX = 10400000.0
ADC_MIN = 1.0
CHANNELS = ("R1", "R2", "R11", "R12")
PHASE_PREFIX = {
    "продувка": "purge",
    "аналит": "analyte",
    "воздух": "air",
}
PACKS = ("Pack_2", "Pack_4")
SENSORS = ("A", "B")
GRID_STEP = 5.0
TRACE_MIN_T = 165.0
TRACE_MAX_T = 400.0


def _smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    if values.size < window:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _phase_stage(label: str | None) -> str | None:
    if not label:
        return None
    prefix = label.split(",", 1)[0].strip().lower()
    return PHASE_PREFIX.get(prefix)


def _eta_squared(groups: list[np.ndarray]) -> float | None:
    groups = [group for group in groups if group.size > 0]
    if len(groups) < 2:
        return None
    all_values = np.concatenate(groups)
    grand_mean = float(all_values.mean())
    ss_total = float(((all_values - grand_mean) ** 2).sum())
    if ss_total <= 0:
        return 0.0
    ss_between = float(sum(group.size * (group.mean() - grand_mean) ** 2 for group in groups))
    return round(ss_between / ss_total, 6)


def _fit_eta(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Eta^2 per Pack/sensor/direction/channel for raw compensated features."""
    out: list[dict[str, Any]] = []
    keys = sorted({(r["pack"], r["sensor"]) for r in records})
    for pack, sensor in keys:
        for direction in ("cooling", "heating"):
            for channel in CHANNELS:
                groups: list[np.ndarray] = []
                counts: dict[str, int] = {}
                for class_name in CLASS_NAMES:
                    values = [
                        r["features"][(direction, channel)]
                        for r in records
                        if r["pack"] == pack
                        and r["sensor"] == sensor
                        and r["class"] == class_name
                        and (direction, channel) in r["features"]
                    ]
                    counts[class_name] = len(values)
                    if values:
                        groups.append(np.asarray(values, dtype=np.float64))
                out.append(
                    {
                        "pack": pack,
                        "sensor": sensor,
                        "direction": direction,
                        "channel": channel,
                        "source": "raw_phase_compensated_air_minus_analyte",
                        "n_samples": sum(counts.values()),
                        "n_classes": sum(1 for value in counts.values() if value > 0),
                        "class_counts": json.dumps(counts, ensure_ascii=False),
                        "eta_squared": _eta_squared(groups),
                    }
                )
    return {"rows": out}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Directory containing Pack_* raw folders.")
    parser.add_argument(
        "--manifest",
        default="reports/competition_transfer_7class/measurement_manifest.csv",
        help="Measurement manifest with file_A/file_B paths.",
    )
    parser.add_argument("--out", required=True, help="New P7 root-cause output directory.")
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    parser.add_argument("--trace-samples-per-class", type=int, default=2)
    args = parser.parse_args()
    data_root = Path(args.data_root)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing P7 output: {out}")
    out.mkdir(parents=True)

    measurement_rows = {}
    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pack"] in args.packs:
                measurement_rows[row["sample_id"]] = row

    integrity_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    compensated_records: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    loop_rows: list[dict[str, Any]] = []
    phase_order_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    trace_sample_ids: dict[str, set[str]] = defaultdict(set)

    for pack in args.packs:
        cache_dir = PROJECT_ROOT / "data" / "processed" / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in feature_rows:
            if row["sample_id"] not in measurement_rows:
                continue
            by_class[row["class_label"].split("::", 1)[1]].append(row)
        # Deterministic representative trace selection (first samples per class).
        for class_name, rows in by_class.items():
            for row in rows[: max(0, args.trace_samples_per_class)]:
                trace_sample_ids[class_name].add(row["sample_id"])

        for sensor in SENSORS:
            pack_files = []
            for row in feature_rows:
                measurement = measurement_rows.get(row["sample_id"])
                if measurement is None:
                    continue
                rel = measurement.get(f"file_{sensor}", "").strip()
                if rel:
                    pack_files.append((row, measurement, data_root / rel.replace("\\", "/")))
            pack_files.sort(key=lambda item: item[0]["sample_id"])
            for row, measurement, path in pack_files:
                sample_id = row["sample_id"]
                class_name = row["class_label"].split("::", 1)[1]
                file_record: dict[str, Any] = {
                    "pack": pack,
                    "sensor": sensor,
                    "sample_id": sample_id,
                    "class": class_name,
                    "file": str(path.relative_to(data_root)) if data_root in path.parents else str(path),
                    "exists": path.is_file(),
                    "rows": 0,
                    "duplicate_timestamp_rows": 0,
                    "duplicate_full_rows": 0,
                    "empty_userlabel_rows": 0,
                    "phase_segments": 0,
                    "phase_order": "",
                    "temp_min_c": None,
                    "temp_max_c": None,
                    "temp_turns_285_315": 0,
                    "loop_candidate_295_300": False,
                    "r1_nonempty": 0,
                    "r2_nonempty": 0,
                    "r11_nonempty": 0,
                    "r12_nonempty": 0,
                    "r1_above_adc": 0,
                    "r2_above_adc": 0,
                    "r11_above_adc": 0,
                    "r12_above_adc": 0,
                    "active_channels_all": 0,
                    "error": "",
                }
                if not path.is_file():
                    file_record["error"] = "missing_raw_file"
                    integrity_rows.append(file_record)
                    continue
                timestamps: set[str] = set()
                full_rows: set[tuple[str, ...]] = set()
                temp_values: list[float] = []
                stage_by_row: list[str | None] = []
                phase_order: list[str] = []
                phase_sums: dict[tuple[str, str, str], float] = defaultdict(float)
                phase_counts: dict[tuple[str, str, str], int] = defaultdict(int)
                channel_nonempty = Counter()
                row_values: list[tuple[float | None, list[float | None]]] = []
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as stream:
                        reader = csv.reader(stream)
                        header = [name.strip() for name in next(reader)]
                        index = {name: position for position, name in enumerate(header)}
                        required = ("Timestamp", "Chip_T1_C", "UserLabel", "R1", "R2", "R11", "R12")
                        for name in required:
                            if name not in index:
                                raise ValueError(f"Missing raw column {name!r}")
                        for raw_row in reader:
                            if not raw_row:
                                continue
                            raw_row = list(raw_row)
                            full_rows.add(tuple(raw_row))
                            file_record["rows"] += 1
                            timestamp = raw_row[index["Timestamp"]].strip() if index["Timestamp"] < len(raw_row) else ""
                            if timestamp:
                                if timestamp in timestamps:
                                    file_record["duplicate_timestamp_rows"] += 1
                                else:
                                    timestamps.add(timestamp)
                            label = raw_row[index["UserLabel"]] if index["UserLabel"] < len(raw_row) else ""
                            label_counts[label] += 1
                            stage = _phase_stage(label)
                            stage_by_row.append(stage)
                            if label:
                                if not phase_order or phase_order[-1] != stage:
                                    phase_order.append(stage or "")
                            if not label:
                                file_record["empty_userlabel_rows"] += 1
                            for name in ("R1", "R2", "R11", "R12"):
                                position = index[name]
                                value = raw_row[position] if position < len(raw_row) else ""
                                if value.strip():
                                    channel_nonempty[name] += 1
                            t1 = _parse_float(raw_row[index["Chip_T1_C"]] if index["Chip_T1_C"] < len(raw_row) else "")
                            if t1 is None:
                                row_values.append((None, []))
                                continue
                            temp_values.append(t1)
                            conductances: list[float | None] = []
                            for name in ("R1", "R2", "R11", "R12"):
                                position = index[name]
                                raw_value = raw_row[position] if position < len(raw_row) else ""
                                parsed = _parse_float(raw_value)
                                if name in ("R1", "R2", "R11", "R12") and parsed is not None and parsed > ADC_MAX:
                                    file_record[f"{name.lower()}_above_adc"] += 1
                                if parsed is None or not (ADC_MIN <= parsed <= ADC_MAX):
                                    conductances.append(None)
                                else:
                                    conductances.append(1.0 / parsed)
                            row_values.append((t1, conductances))
                except Exception as exc:  # keep per-file error and continue
                    file_record["error"] = f"{type(exc).__name__}: {exc}"
                    integrity_rows.append(file_record)
                    continue
                file_record["duplicate_full_rows"] = file_record["rows"] - len(full_rows)
                for name in ("R1", "R2", "R11", "R12"):
                    file_record[f"{name.lower()}_nonempty"] = channel_nonempty[name]
                file_record["phase_segments"] = len(phase_order)
                file_record["phase_order"] = ">".join(phase_order)
                phase_order_counts[file_record["phase_order"]] += 1
                if temp_values:
                    file_record["temp_min_c"] = round(min(temp_values), 3)
                    file_record["temp_max_c"] = round(max(temp_values), 3)
                # Temperature turns near 285-315 C on smoothed T1.
                if row_values:
                    t1_array = np.array(
                        [value[0] if value[0] is not None else np.nan for value in row_values],
                        dtype=np.float64,
                    )
                    valid_indices = np.where(np.isfinite(t1_array))[0]
                    if valid_indices.size >= 5:
                        start, end = int(valid_indices[0]), int(valid_indices[-1]) + 1
                        finite = t1_array[start:end]
                        valid_mask = np.isfinite(finite)
                        if valid_mask.all():
                            smoothed = _smooth(finite)
                            differences = np.diff(smoothed)
                            signs = np.sign(differences)
                            turns = []
                            for i in range(1, len(signs)):
                                if signs[i] != 0 and signs[i - 1] != 0 and signs[i] != signs[i - 1]:
                                    temperature = float(smoothed[i])
                                    if 285.0 <= temperature <= 315.0:
                                        turns.append(temperature)
                            file_record["temp_turns_285_315"] = len(turns)
                            file_record["loop_candidate_295_300"] = any(
                                294.0 <= temperature <= 301.0 for temperature in turns
                            )
                            if sample_id in trace_sample_ids.get(class_name, set()) and turns:
                                loop_rows.append(
                                    {
                                        "pack": pack,
                                        "sensor": sensor,
                                        "sample_id": sample_id,
                                        "class": class_name,
                                        "turn_temperatures_c": ";".join(f"{value:.2f}" for value in turns),
                                        "n_turns": len(turns),
                                    }
                                )
                # Phase/direction means -> raw compensated features.
                phase_direction_sums: dict[tuple[str, str, str], float] = defaultdict(float)
                phase_direction_counts: dict[tuple[str, str, str], int] = defaultdict(int)
                n_rows = len(row_values)
                if n_rows >= 5:
                    t1_values = np.array(
                        [value[0] if value[0] is not None else np.nan for value in row_values],
                        dtype=np.float64,
                    )
                    smooth_all = _smooth(np.nan_to_num(t1_values, nan=np.nanmean(t1_values)))
                    for i, (t1, conductances) in enumerate(row_values):
                        if t1 is None or stage_by_row[i] is None:
                            continue
                        left = smooth_all[i - 1] if i > 0 else smooth_all[i]
                        right = smooth_all[i + 1] if i + 1 < n_rows else smooth_all[i]
                        derivative = right - left
                        if derivative > 0.05:
                            direction = "heating"
                        elif derivative < -0.05:
                            direction = "cooling"
                        else:
                            continue
                        stage = stage_by_row[i]
                        for channel, conductance in zip(CHANNELS, conductances):
                            if conductance is None:
                                continue
                            key = (stage, direction, channel)
                            phase_direction_sums[key] += conductance
                            phase_direction_counts[key] += 1
                features: dict[tuple[str, str], float] = {}
                for direction in ("cooling", "heating"):
                    for channel in CHANNELS:
                        means = {}
                        for stage in ("purge", "analyte", "air"):
                            count = phase_direction_counts.get((stage, direction, channel), 0)
                            if count > 0:
                                means[stage] = phase_direction_sums[(stage, direction, channel)] / count
                        if "purge" in means and "analyte" in means and "air" in means:
                            features[(direction, channel)] = (
                                (means["purge"] + means["air"]) / 2.0 - means["analyte"]
                            )
                if features:
                    compensated_records.append(
                        {
                            "pack": pack,
                            "sensor": sensor,
                            "sample_id": sample_id,
                            "class": class_name,
                            "features": features,
                        }
                    )
                # Temperature-aligned representative binned traces.
                if sample_id in trace_sample_ids.get(class_name, set()) and row_values:
                    t1_values = np.array(
                        [value[0] if value[0] is not None else np.nan for value in row_values],
                        dtype=np.float64,
                    )
                    smooth_all = _smooth(np.nan_to_num(t1_values, nan=np.nanmean(t1_values)))
                    bins: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
                    for i, (t1, conductances) in enumerate(row_values):
                        if t1 is None or stage_by_row[i] is None:
                            continue
                        left = smooth_all[i - 1] if i > 0 else smooth_all[i]
                        right = smooth_all[i + 1] if i + 1 < n_rows else smooth_all[i]
                        derivative = right - left
                        if derivative > 0.05:
                            direction = "heating"
                        elif derivative < -0.05:
                            direction = "cooling"
                        else:
                            continue
                        if not (TRACE_MIN_T <= t1 <= TRACE_MAX_T):
                            continue
                        bin_index = int(round((t1 - TRACE_MIN_T) / GRID_STEP))
                        for channel, conductance in zip(CHANNELS, conductances):
                            if conductance is not None:
                                bins[(stage_by_row[i], direction, channel, bin_index)].append(conductance)
                    for (stage, direction, channel, bin_index), values in sorted(bins.items()):
                        trace_rows.append(
                            {
                                "pack": pack,
                                "sensor": sensor,
                                "sample_id": sample_id,
                                "class": class_name,
                                "phase": stage,
                                "direction": direction,
                                "channel": channel,
                                "temp_bin_c": round(TRACE_MIN_T + bin_index * GRID_STEP, 1),
                                "n": len(values),
                                "mean_g": round(float(np.mean(values)), 12),
                            }
                        )
                integrity_rows.append(file_record)

    # Aggregate integrity by Pack/sensor.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in integrity_rows:
        grouped[(row["pack"], row["sensor"])].append(row)
    for (pack, sensor), rows in sorted(grouped.items()):
        ok = [row for row in rows if not row["error"]]
        def q(field: str, quantile: float) -> float | None:
            values = [float(row[field]) for row in ok if row[field] is not None]
            return round(float(np.quantile(values, quantile)), 4) if values else None
        summary_rows.append(
            {
                "pack": pack,
                "sensor": sensor,
                "n_files": len(rows),
                "n_files_ok": len(ok),
                "n_files_error": len(rows) - len(ok),
                "n_rows": sum(int(row["rows"]) for row in ok),
                "n_duplicate_timestamp_rows": sum(int(row["duplicate_timestamp_rows"]) for row in ok),
                "n_duplicate_full_rows": sum(int(row["duplicate_full_rows"]) for row in ok),
                "n_files_with_duplicates": sum(1 for row in ok if row["duplicate_timestamp_rows"]),
                "r11_missing_fraction": round(1.0 - sum(int(row["r11_nonempty"]) for row in ok) / max(1, sum(int(row["rows"]) for row in ok)), 6),
                "r12_missing_fraction": round(1.0 - sum(int(row["r12_nonempty"]) for row in ok) / max(1, sum(int(row["rows"]) for row in ok)), 6),
                "r1_above_adc_rows": sum(int(row["r1_above_adc"]) for row in ok),
                "r2_above_adc_rows": sum(int(row["r2_above_adc"]) for row in ok),
                "r11_above_adc_rows": sum(int(row["r11_above_adc"]) for row in ok),
                "r12_above_adc_rows": sum(int(row["r12_above_adc"]) for row in ok),
                "temp_min_p10": q("temp_min_c", 0.10),
                "temp_max_median": q("temp_max_c", 0.50),
                "temp_max_p10": q("temp_max_c", 0.10),
                "temp_max_p90": q("temp_max_c", 0.90),
                "n_files_with_loop_candidate_295_300": sum(1 for row in ok if row["loop_candidate_295_300"]),
                "n_files_with_turns_285_315": sum(1 for row in ok if row["temp_turns_285_315"]),
                "phase_orders": json.dumps(Counter(row["phase_order"] for row in ok), ensure_ascii=False),
            }
        )

    eta = _fit_eta(compensated_records)

    def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write_csv("raw_integrity_by_file.csv", integrity_rows)
    write_csv("raw_integrity_summary.csv", summary_rows)
    write_csv("raw_compensated_separability.csv", eta["rows"])
    write_csv("representative_aligned_traces.csv", trace_rows)
    write_csv("representative_loop_events.csv", loop_rows)
    (out / "raw_trace_summary.json").write_text(
        json.dumps(
            {
                "packs": args.packs,
                "n_files": len(integrity_rows),
                "n_compensated_records": len(compensated_records),
                "n_trace_rows": len(trace_rows),
                "label_counts": {_phase_stage(label) or label or "empty": count for label, count in label_counts.items()},
                "phase_order_counts": dict(phase_order_counts),
                "trace_samples_per_class": args.trace_samples_per_class,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "files": len(integrity_rows), "trace_rows": len(trace_rows), "eta_rows": len(eta["rows"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
