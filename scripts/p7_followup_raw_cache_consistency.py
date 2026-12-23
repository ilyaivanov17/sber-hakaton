#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 follow-up raw→cache consistency test on existing sample IDs.

For selected existing sample IDs (2 per class, Pack_2/Pack_4, both sensors):
  1. rebuild features from raw with the exact clip/exclude configurations and
     compare to the existing clip cache and the new exclude cache;
  2. verify channels, phase order, heating/cooling sweeps, temperature grid and
     M_feature masks;
  3. quantify why P7 raw unaligned phase means and cache statistics differ:
     raw diagnostic includes all rows (duplicates, loops, non-selected sweeps,
     unaligned temperatures), excludes out-of-ADC values, does not filter/
     interpolate/mask on the shared grid; cache uses selected monotonic sweeps,
     Butterworth, cubic interpolation on 168–395 C, ADC clamp/policy, shared
     masks and grid compensation.
Read-only; no production preprocessing change.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import load_sensor_feature_record, read_feature_manifest  # noqa: E402
from src.torch_native.preprocessing.pipeline import (  # noqa: E402
    build_feature_sample,
    load_feature_pipeline_config,
)
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

ADC_MAX = 10400000.0
ADC_MIN = 1.0
PACKS = ("Pack_2", "Pack_4")
SENSORS = ("A", "B")
CHANNELS = ("R1", "R2", "R11", "R12")
PHASE_PREFIX = {"продувка": "purge", "аналит": "analyte", "воздух": "air"}


def _smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    if values.size < window:
        return values.copy()
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _stage(label: str) -> str | None:
    if not label:
        return None
    return PHASE_PREFIX.get(label.split(",", 1)[0].strip().lower())


def _parse_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _raw_pass(path: Path) -> dict[str, Any]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    header = list(rows[0].keys()) if rows else []
    timestamps = [row.get("Timestamp", "").strip() for row in rows]
    full_rows = {tuple(row.get(name, "") for name in header) for row in rows}
    stage_order: list[str] = []
    stages: list[str | None] = []
    temps: list[float] = []
    conductances: list[list[float | None]] = []
    above = Counter()
    nonempty = Counter()
    for row in rows:
        label = row.get("UserLabel", "")
        stage = _stage(label)
        stages.append(stage)
        if stage and (not stage_order or stage_order[-1] != stage):
            stage_order.append(stage)
        temps.append(_parse_float(row.get("Chip_T1_C")) or float("nan"))
        values: list[float | None] = []
        for channel in CHANNELS:
            parsed = _parse_float(row.get(channel))
            if parsed is not None:
                nonempty[channel] += 1
                if parsed > ADC_MAX:
                    above[channel] += 1
            values.append(1.0 / parsed if parsed is not None and ADC_MIN <= parsed <= ADC_MAX else None)
        conductances.append(values)
    # P7 raw diagnostic style: all rows, no dedup, derivative direction, no alignment.
    t_array = np.asarray(temps, dtype=np.float64)
    smoothed = _smooth(np.nan_to_num(t_array, nan=float(np.nanmean(t_array))))
    sums: dict[tuple[str, str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for index, (stage, values) in enumerate(zip(stages, conductances)):
        if stage is None or not np.isfinite(t_array[index]):
            continue
        left = smoothed[index - 1] if index > 0 else smoothed[index]
        right = smoothed[index + 1] if index + 1 < len(smoothed) else smoothed[index]
        derivative = right - left
        direction = "heating" if derivative > 0.05 else ("cooling" if derivative < -0.05 else None)
        if direction is None:
            continue
        for channel, value in zip(CHANNELS, values):
            if value is not None:
                sums[(stage, direction, channel)] += value
                counts[(stage, direction, channel)] += 1
    raw_features: dict[tuple[str, str], float] = {}
    for direction in ("cooling", "heating"):
        for channel in CHANNELS:
            means = {}
            for stage in ("purge", "analyte", "air"):
                count = counts.get((stage, direction, channel), 0)
                if count:
                    means[stage] = sums[(stage, direction, channel)] / count
            if {"purge", "analyte", "air"}.issubset(means):
                raw_features[(direction, channel)] = (
                    (means["purge"] + means["air"]) / 2.0 - means["analyte"]
                )
    return {
        "rows": len(rows),
        "duplicate_timestamp_rows": len(timestamps) - len(set(timestamps)),
        "duplicate_full_rows": len(rows) - len(full_rows),
        "stage_order": ">".join(stage_order),
        "above_adc": dict(above),
        "nonempty": dict(nonempty),
        "raw_p7_features": raw_features,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default="reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--clip-cache-template", default="data/processed/pt004_7class_{pack}_20261220")
    parser.add_argument("--exclude-cache", default="data/processed/p7_adc_exclude_Pack2_Pack4_20261221")
    parser.add_argument("--clip-config", default="configs/pt004_provisional_pipeline.json")
    parser.add_argument("--exclude-config", default="configs/p7_adc_exclude.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    parser.add_argument("--samples-per-class", type=int, default=2)
    args = parser.parse_args()
    data_root = Path(args.data_root)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    measurements = {}
    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pack"] in args.packs:
                measurements[row["sample_id"]] = row

    clip_base = load_feature_pipeline_config(args.clip_config)
    exclude_base = load_feature_pipeline_config(args.exclude_config)
    clip_rows = read_feature_manifest(Path(args.exclude_cache) / "feature_manifest.csv")
    exclude_rows = clip_rows  # same eligible cohort by construction; keep explicit name
    exclude_row_by_id = {row["sample_id"]: row for row in clip_rows}
    consistency_rows: list[dict[str, Any]] = []
    feature_mean_rows: list[dict[str, Any]] = []
    selected_counts = Counter()
    summary_accumulator: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for pack in args.packs:
        clip_cache = Path(args.clip_cache_template.format(pack=pack))
        clip_feature_rows = read_feature_manifest(clip_cache / "feature_manifest.csv")
        by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in clip_feature_rows:
            by_class[row["class_label"].split("::", 1)[1]].append(row)
        selected_rows = []
        for class_name in CLASS_NAMES:
            selected_rows.extend(by_class[class_name][: max(0, args.samples_per_class)])
        clip_config = clip_base.resolve_for_pack(pack)
        exclude_config = exclude_base.resolve_for_pack(pack)
        for feature_row in selected_rows:
            sample_id = feature_row["sample_id"]
            class_name = feature_row["class_label"].split("::", 1)[1]
            measurement = measurements.get(sample_id)
            if measurement is None:
                continue
            selected_counts[pack] += 1
            exclude_row = exclude_row_by_id.get(sample_id)
            for sensor in SENSORS:
                raw_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
                raw_info = _raw_pass(raw_path)
                grouped = normalize_timestamp_groups_csv(
                    raw_path,
                    encoding="utf-8-sig",
                    repair_policy=clip_config.spec.csv_repair_policy,
                )
                segmented = segment_timestamp_groups(
                    grouped,
                    tie_break_policy=clip_config.spec.sweep_tie_break_policy,
                    threshold_c=clip_config.spec.direction_threshold_c,
                    max_timestamp_gap_ms=clip_config.max_timestamp_gap_ms,
                )
                raw_stage_order = ">".join(
                    seg.phase for seg in segmented.segments
                )
                sweeps: dict[str, dict[str, Any]] = {}
                sweep_rows_total = 0
                for segment in segmented.segments:
                    for direction in ("cooling", "heating"):
                        sweep = segment.cooling_sweep if direction == "cooling" else segment.heating_sweep
                        if sweep is None or sweep.stop <= sweep.start:
                            continue
                        selected_groups = segment.groups[sweep.start : sweep.stop]
                        temps = [
                            float(np.mean(group.numeric.temperature_values))
                            for group in selected_groups
                        ]
                        start_t, end_t = temps[0], temps[-1]
                        sweep_rows_total += sweep.stop - sweep.start
                        sweeps[f"{segment.phase}_{direction}"] = {
                            "length": sweep.stop - sweep.start,
                            "start_t": round(start_t, 3),
                            "end_t": round(end_t, 3),
                            "orientation_ok": (end_t > start_t) if direction == "heating" else (end_t < start_t),
                        }
                for cache_kind, resolved_config, cache_dir, cache_row in (
                    ("clip", clip_config, clip_cache, feature_row),
                    ("exclude", exclude_config, Path(args.exclude_cache), exclude_row),
                ):
                    if cache_row is None:
                        continue
                    built = build_feature_sample(grouped, resolved_config)
                    cache_features, cache_mask = load_sensor_feature_record(
                        cache_dir, cache_row, sensor
                    )
                    mismatch_count = None
                    max_abs_diff = None
                    features_equal = False
                    mask_equal = False
                    if built.features is not None and built.feature_mask is not None:
                        diff = (built.features - cache_features).abs()
                        max_abs_diff = round(float(diff.max().item()), 12)
                        features_equal = bool(torch.allclose(built.features, cache_features, atol=1e-6))
                        mask_mismatch = int((built.feature_mask != cache_mask).sum().item())
                        mismatch_count = mask_mismatch
                        mask_equal = mask_mismatch == 0
                    active_mask = cache_mask.any(dim=2)
                    active_channels = sorted(
                        {
                            f"R{channel + 1}"
                            for direction in range(2)
                            for channel in range(17)
                            if bool(active_mask[direction, channel].item())
                        }
                    )
                    grid_positions = torch.where(cache_mask.any(dim=(0, 1)))[0]
                    grid_values = torch.linspace(
                        resolved_config.spec.grid_min_c,
                        resolved_config.spec.grid_max_c,
                        resolved_config.spec.grid_points,
                    )
                    grid_min = (
                        round(float(grid_values[grid_positions[0]].item()), 3)
                        if grid_positions.numel()
                        else None
                    )
                    grid_max = (
                        round(float(grid_values[grid_positions[-1]].item()), 3)
                        if grid_positions.numel()
                        else None
                    )
                    consistency_rows.append(
                        {
                            "pack": pack,
                            "sensor": sensor,
                            "sample_id": sample_id,
                            "class": class_name,
                            "cache_kind": cache_kind,
                            "raw_rows": raw_info["rows"],
                            "raw_duplicate_timestamp_rows": raw_info["duplicate_timestamp_rows"],
                            "raw_duplicate_full_rows": raw_info["duplicate_full_rows"],
                            "raw_stage_order": raw_info["stage_order"],
                            "segmented_phase_order": raw_stage_order,
                            "build_phase_order": ">".join(built.phase_sequence),
                            "phase_order_ok": raw_info["stage_order"] == raw_stage_order == ">".join(built.phase_sequence),
                            "build_status": built.status.value,
                            "cache_features_equal": features_equal,
                            "max_abs_feature_diff": max_abs_diff,
                            "cache_mask_equal": mask_equal,
                            "mask_mismatch_count": mismatch_count,
                            "cache_active_channels": ";".join(active_channels),
                            "raw_nonempty_channels": ";".join(sorted(raw_info["nonempty"])),
                            "grid_min_c": grid_min,
                            "grid_max_c": grid_max,
                            "grid_bounds_ok": (
                                grid_min is not None
                                and grid_max is not None
                                and grid_min >= resolved_config.spec.grid_min_c
                                and grid_max <= resolved_config.spec.grid_max_c
                            ),
                            "selected_sweep_rows": sweep_rows_total,
                            "sweep_coverage_fraction": round(sweep_rows_total / max(1, raw_info["rows"]), 4),
                            "sweeps": json.dumps(sweeps, ensure_ascii=False),
                            "above_adc_counts": json.dumps(raw_info["above_adc"], ensure_ascii=False),
                            "raw_p7_feature_count": len(raw_info["raw_p7_features"]),
                        }
                    )
                    summary_accumulator[(pack, sensor, cache_kind)].append(consistency_rows[-1])
                    # Compare raw P7 all-row features with cache feature means.
                    for direction, direction_index in (("cooling", 0), ("heating", 1)):
                        for channel in CHANNELS:
                            raw_value = raw_info["raw_p7_features"].get((direction, channel))
                            channel_index = int(channel[1:]) - 1
                            valid = cache_mask[direction_index, channel_index]
                            cache_value = (
                                float(cache_features[
                                    direction_index * 18 + channel_index
                                ][valid].mean().item())
                                if bool(valid.any().item())
                                else None
                            )
                            if raw_value is not None or cache_value is not None:
                                feature_mean_rows.append(
                                    {
                                        "pack": pack,
                                        "sensor": sensor,
                                        "sample_id": sample_id,
                                        "class": class_name,
                                        "cache_kind": cache_kind,
                                        "direction": direction,
                                        "channel": channel,
                                        "raw_p7_all_row_compensated": (
                                            round(float(raw_value), 12) if raw_value is not None else None
                                        ),
                                        "cache_feature_mean": (
                                            round(cache_value, 12) if cache_value is not None else None
                                        ),
                                        "both_present": raw_value is not None and cache_value is not None,
                                    }
                                )

    def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write_csv("raw_cache_consistency_rows.csv", consistency_rows)
    write_csv("raw_vs_cache_feature_means.csv", feature_mean_rows)
    summary_rows = []
    for (pack, sensor, cache_kind), rows in sorted(summary_accumulator.items()):
        summary_rows.append(
            {
                "pack": pack,
                "sensor": sensor,
                "cache_kind": cache_kind,
                "n_samples": len(rows),
                "n_features_equal": sum(bool(row["cache_features_equal"]) for row in rows),
                "n_mask_equal": sum(bool(row["cache_mask_equal"]) for row in rows),
                "n_phase_order_ok": sum(bool(row["phase_order_ok"]) for row in rows),
                "n_grid_bounds_ok": sum(bool(row["grid_bounds_ok"]) for row in rows),
                "max_abs_feature_diff": max(
                    (row["max_abs_feature_diff"] for row in rows if row["max_abs_feature_diff"] is not None),
                    default=None,
                ),
                "mask_mismatch_total": sum(
                    int(row["mask_mismatch_count"]) for row in rows if row["mask_mismatch_count"] is not None
                ),
                "raw_rows_total": sum(int(row["raw_rows"]) for row in rows),
                "duplicate_timestamp_rows_total": sum(int(row["raw_duplicate_timestamp_rows"]) for row in rows),
                "selected_sweep_rows_total": sum(int(row["selected_sweep_rows"]) for row in rows),
                "median_sweep_coverage_fraction": round(
                    float(np.median([float(row["sweep_coverage_fraction"]) for row in rows])), 4
                ),
                "active_channels": ";".join(
                    sorted({channel for row in rows for channel in row["cache_active_channels"].split(";") if channel})
                ),
                "n_above_adc_r1": sum(
                    json.loads(row["above_adc_counts"]).get("R1", 0) for row in rows
                ),
                "n_above_adc_r2": sum(
                    json.loads(row["above_adc_counts"]).get("R2", 0) for row in rows
                ),
                "n_above_adc_r11": sum(
                    json.loads(row["above_adc_counts"]).get("R11", 0) for row in rows
                ),
                "n_above_adc_r12": sum(
                    json.loads(row["above_adc_counts"]).get("R12", 0) for row in rows
                ),
            }
        )
    write_csv("raw_cache_consistency_summary.csv", summary_rows)
    (out / "consistency_metadata.json").write_text(
        json.dumps(
            {
                "selected_samples_per_pack": dict(selected_counts),
                "samples_per_class": args.samples_per_class,
                "clip_cache_template": args.clip_cache_template,
                "exclude_cache": args.exclude_cache,
                "clip_config": args.clip_config,
                "exclude_config": args.exclude_config,
                "packs": args.packs,
                "note": "Rebuild comparison is exact for the same production feature pipeline/config; raw P7 all-row means are a different aggregation and are included only to explain the discrepancy.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "consistency_rows": len(consistency_rows), "summary_rows": len(summary_rows), "feature_mean_rows": len(feature_mean_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
