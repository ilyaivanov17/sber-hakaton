#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Targeted P7 follow-up: temperature-aligned, sweep-matched raw analysis.

For Pack_2/Pack_4 and the same sample IDs (deterministic N per class), reconstruct
raw features on the *production-selected* phase sweeps using the *same* 168–395 C
grid and the *same* cache masks, then compare class separability with cache
features. No model training, no production/preprocessing change.

Variants:
  raw_all_row_p7   P7-A style unaligned all-row phase means (diagnostic only)
  raw_sweep_clip   selected sweeps, raw temperature + linear interpolation of raw
                   resistance, clip ADC, same masks/compensation as clip cache
  raw_sweep_exclude same but ADC out-of-range excluded, same masks as exclude cache
  cache_clip       production clip cache features on the same sample IDs
  cache_exclude    diagnostic exclude cache features on the same sample IDs
  cache_matched_*  cache features restricted to cells where the raw variant is
                   available (same cells; isolates value/processing differences)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import load_sensor_feature_record, read_feature_manifest  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import load_feature_pipeline_config  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

PACKS = ("Pack_2", "Pack_4")
SENSORS = ("A", "B")
CHANNELS = ("R1", "R2", "R11", "R12")
CHANNEL_INDEX = {"R1": 0, "R2": 1, "R11": 10, "R12": 11}
ADC_MIN = 1.0
ADC_MAX = 10400000.0
PHASE_PREFIX = {"продувка": "purge", "аналит": "analyte", "воздух": "air"}
VARIANT_ORDER = (
    "raw_all_row_p7",
    "raw_sweep_clip",
    "cache_matched_clip",
    "cache_clip",
    "raw_sweep_exclude",
    "cache_matched_exclude",
    "cache_exclude",
)


def _parse_float(value: str | None) -> float | None:
    if value is None or not str(value).strip():
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _stage(label: str) -> str | None:
    if not label:
        return None
    return PHASE_PREFIX.get(label.split(",", 1)[0].strip().lower())


def _smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    if values.size < window:
        return values.copy()
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _raw_all_row_p7(path: Path) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    """Replicate the P7-A all-row unaligned diagnostic on this sample."""
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    timestamps = [row.get("Timestamp", "").strip() for row in rows]
    stages: list[str | None] = []
    temps: list[float] = []
    conductance: list[list[float | None]] = []
    stage_order: list[str] = []
    for row in rows:
        stage = _stage(row.get("UserLabel", ""))
        stages.append(stage)
        if stage and (not stage_order or stage_order[-1] != stage):
            stage_order.append(stage)
        temps.append(_parse_float(row.get("Chip_T1_C")) or float("nan"))
        values = []
        for channel in CHANNELS:
            parsed = _parse_float(row.get(channel))
            values.append(
                1.0 / parsed
                if parsed is not None and ADC_MIN <= parsed <= ADC_MAX
                else None
            )
        conductance.append(values)
    t_array = np.asarray(temps, dtype=np.float64)
    finite_t = t_array[np.isfinite(t_array)]
    smoothed = _smooth(np.nan_to_num(t_array, nan=float(finite_t.mean()) if finite_t.size else 0.0))
    sums: dict[tuple[str, str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for index, (stage, values) in enumerate(zip(stages, conductance)):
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
    features: dict[tuple[str, str], float] = {}
    for direction in ("cooling", "heating"):
        for channel in CHANNELS:
            means = {}
            for stage in ("purge", "analyte", "air"):
                count = counts.get((stage, direction, channel), 0)
                if count:
                    means[stage] = sums[(stage, direction, channel)] / count
            if {"purge", "analyte", "air"}.issubset(means):
                features[(direction, channel)] = (
                    (means["purge"] + means["air"]) / 2.0 - means["analyte"]
                )
    diagnostics = {
        "raw_rows": len(rows),
        "duplicate_timestamp_rows": len(timestamps) - len(set(timestamps)),
        "stage_order": ">".join(stage_order),
    }
    return features, diagnostics


def _mean_temperature(group) -> float:
    values = [float(value) for value in group.numeric.temperature_values if math.isfinite(float(value))]
    return float(np.mean(values)) if values else float("nan")


def _resistance(group, channel_index: int) -> float | None:
    values = group.numeric.resistance_ohm
    if channel_index >= len(values):
        return None
    value = values[channel_index]
    if value is None:
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _kept_groups(groups: tuple, direction: str) -> tuple[list[float], list]:
    """Orient to increasing T and apply the same drop_non_increasing policy on raw T."""
    ordered = list(reversed(groups)) if direction == "cooling" else list(groups)
    temperatures = [_mean_temperature(group) for group in ordered]
    finite = [(temp, group) for temp, group in zip(temperatures, ordered) if math.isfinite(temp)]
    if not finite:
        return [], []
    kept_temp: list[float] = []
    kept_groups: list = []
    previous_max = -float("inf")
    for index, (temp, group) in enumerate(finite):
        if index == 0 or temp > previous_max:
            kept_temp.append(temp)
            kept_groups.append(group)
            previous_max = max(previous_max, temp)
    return kept_temp, kept_groups


def _raw_sweep_grid(
    groups: tuple,
    direction: str,
    adc_policy: str,
    grid: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Return G[4,100] for raw selected sweep; NaN outside raw support/no data."""
    temperatures, kept_groups = _kept_groups(groups, direction)
    output = np.full((len(CHANNELS), len(grid)), np.nan, dtype=np.float64)
    if len(temperatures) < 4:
        return output, len(temperatures)
    temp_array = np.asarray(temperatures, dtype=np.float64)
    for channel, channel_index in CHANNEL_INDEX.items():
        raw_values = np.asarray(
            [
                np.nan if _resistance(group, channel_index) is None else float(_resistance(group, channel_index))
                for group in kept_groups
            ],
            dtype=np.float64,
        )
        finite = np.isfinite(raw_values) & (raw_values > 0.0)
        if adc_policy == "clip":
            valid = finite
            resistance = np.clip(raw_values, ADC_MIN, ADC_MAX)
        else:
            valid = finite & (raw_values >= ADC_MIN) & (raw_values <= ADC_MAX)
            resistance = raw_values
        if int(valid.sum()) < 4:
            continue
        x = temp_array[valid]
        y = resistance[valid]
        if x[-1] <= x[0]:
            continue
        inside = (grid >= x[0]) & (grid <= x[-1])
        if not bool(inside.any()):
            continue
        interpolated = np.interp(grid[inside], x, y)
        if adc_policy == "clip":
            interpolated = np.clip(interpolated, ADC_MIN, ADC_MAX)
        output[list(CHANNELS).index(channel), inside] = 1.0 / interpolated
    return output, len(temperatures)


def _eta_squared(values_by_class: dict[str, list[float]]) -> tuple[float | None, int]:
    groups = [np.asarray(values, dtype=np.float64) for values in values_by_class.values()]
    groups = [group[np.isfinite(group)] for group in groups]
    non_empty = [group for group in groups if group.size]
    if not non_empty:
        return None, 0
    all_values = np.concatenate(non_empty)
    if all_values.size < 2:
        return None, int(all_values.size)
    grand = float(all_values.mean())
    ss_total = float(((all_values - grand) ** 2).sum())
    ss_between = float(
        sum(group.size * (float(group.mean()) - grand) ** 2 for group in non_empty)
    )
    eta = ss_between / ss_total if ss_total > 0 else 0.0
    return round(eta, 6), int(all_values.size)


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
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=40,
        help="Stratified random sample per class; 40/class keeps cache separability close to the full cohort.",
    )
    parser.add_argument("--sample-seed", type=int, default=20261221)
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
    exclude_rows = {
        row["sample_id"]: row
        for row in read_feature_manifest(Path(args.exclude_cache) / "feature_manifest.csv")
        if row["pack"] in args.packs
    }
    sample_feature_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, str]] = []
    values: dict[tuple[str, str, str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    selection_rng = random.Random(args.sample_seed)

    for pack in args.packs:
        clip_cache = Path(args.clip_cache_template.format(pack=pack))
        clip_feature_rows = read_feature_manifest(clip_cache / "feature_manifest.csv")
        clip_by_id = {row["sample_id"]: row for row in clip_feature_rows}
        by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in clip_feature_rows:
            by_class[row["class_label"].split("::", 1)[1]].append(row)
        selected: list[dict[str, str]] = []
        for class_name in CLASS_NAMES:
            pool = by_class[class_name]
            count = min(max(0, args.samples_per_class), len(pool))
            selected.extend(selection_rng.sample(pool, count))
        clip_config = clip_base.resolve_for_pack(pack)
        exclude_config = exclude_base.resolve_for_pack(pack)
        grid = np.linspace(
            clip_config.spec.grid_min_c,
            clip_config.spec.grid_max_c,
            clip_config.spec.grid_points,
            dtype=np.float64,
        )
        print(f"[{pack}] selected {len(selected)} samples, {args.samples_per_class}/class; grid {grid[0]}..{grid[-1]}", flush=True)
        for sample_index, feature_row in enumerate(selected):
            sample_id = feature_row["sample_id"]
            class_name = feature_row["class_label"].split("::", 1)[1]
            selected_rows.append({"pack": pack, "class": class_name, "sample_id": sample_id})
            measurement = measurements.get(sample_id)
            exclude_row = exclude_rows.get(sample_id)
            if measurement is None or exclude_row is None:
                raise ValueError(f"Missing measurement/cache row for {sample_id}.")
            for sensor in SENSORS:
                raw_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
                raw_p7, raw_diag = _raw_all_row_p7(raw_path)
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
                phase_order = ">".join(segment.phase for segment in segmented.segments)
                sweeps: dict[tuple[str, str], tuple] = {}
                for segment in segmented.segments:
                    for direction in ("cooling", "heating"):
                        sweep = segment.cooling_sweep if direction == "cooling" else segment.heating_sweep
                        if sweep is not None and sweep.stop > sweep.start:
                            sweeps[(segment.phase, direction)] = segment.groups[sweep.start : sweep.stop]
                alignment_rows.append(
                    {
                        "pack": pack,
                        "sensor": sensor,
                        "sample_id": sample_id,
                        "class": class_name,
                        "raw_rows": raw_diag["raw_rows"],
                        "duplicate_timestamp_rows": raw_diag["duplicate_timestamp_rows"],
                        "raw_stage_order": raw_diag["stage_order"],
                        "segmented_phase_order": phase_order,
                        "phase_order_ok": raw_diag["stage_order"] == phase_order == "purge>analyte>air",
                        "sweep_count": len(sweeps),
                        "selected_sweep_rows": sum(len(groups) for groups in sweeps.values()),
                        "grid_min_c": float(grid[0]),
                        "grid_max_c": float(grid[-1]),
                        "grid_points": len(grid),
                    }
                )
                for direction in ("cooling", "heating"):
                    for channel in CHANNELS:
                        value = raw_p7.get((direction, channel))
                        if value is not None:
                            sample_feature_rows.append(
                                {
                                    "pack": pack,
                                    "sensor": sensor,
                                    "sample_id": sample_id,
                                    "class": class_name,
                                    "variant": "raw_all_row_p7",
                                    "direction": direction,
                                    "channel": channel,
                                    "mean": round(float(value), 12),
                                    "n_cells": "",
                                }
                            )
                            values[(pack, sensor, direction, channel, "raw_all_row_p7")][class_name].append(float(value))

                loaded_cache = {}
                for cache_kind, cache_dir, cache_row in (
                    ("clip", clip_cache, clip_by_id[sample_id]),
                    ("exclude", Path(args.exclude_cache), exclude_row),
                ):
                    features, masks = load_sensor_feature_record(cache_dir, cache_row, sensor)
                    loaded_cache[cache_kind] = (
                        features.numpy().astype(np.float64),
                        masks.numpy().astype(bool),
                    )
                for policy, cache_kind in (("clip", "clip"), ("exclude", "exclude")):
                    cache_features, cache_masks = loaded_cache[cache_kind]
                    raw_grids: dict[tuple[str, str], np.ndarray] = {}
                    for phase in ("purge", "analyte", "air"):
                        for direction in ("cooling", "heating"):
                            groups = sweeps.get((phase, direction))
                            if groups is None:
                                raw_grids[(phase, direction)] = np.full(
                                    (len(CHANNELS), len(grid)), np.nan, dtype=np.float64
                                )
                            else:
                                raw_grids[(phase, direction)], _ = _raw_sweep_grid(
                                    groups, direction, policy, grid
                                )
                    for direction_index, direction in enumerate(("cooling", "heating")):
                        purge = raw_grids[("purge", direction)]
                        analyte = raw_grids[("analyte", direction)]
                        air = raw_grids[("air", direction)]
                        with np.errstate(invalid="ignore"):
                            compensated = (purge + air) / 2.0 - analyte
                        for channel in CHANNELS:
                            channel_index = CHANNEL_INDEX[channel]
                            channel_position = list(CHANNELS).index(channel)
                            cache_valid = cache_masks[direction_index, channel_index]
                            raw_valid = np.isfinite(compensated[channel_position])
                            matched = cache_valid & raw_valid
                            cache_cells = int(cache_valid.sum())
                            available_cells = int(matched.sum())
                            diagnostic_rows.append(
                                {
                                    "pack": pack,
                                    "sensor": sensor,
                                    "sample_id": sample_id,
                                    "class": class_name,
                                    "cache_policy": policy,
                                    "direction": direction,
                                    "channel": channel,
                                    "cache_m_cells": cache_cells,
                                    "raw_available_cells": available_cells,
                                    "raw_coverage_of_cache_mask": round(
                                        available_cells / cache_cells, 6
                                    ) if cache_cells else None,
                                }
                            )
                            if available_cells == 0:
                                continue
                            raw_mean = float(compensated[channel_position][matched].mean())
                            cache_matched_mean = float(
                                cache_features[direction_index * 18 + channel_index][matched].mean()
                            )
                            cache_full_mean = float(
                                cache_features[direction_index * 18 + channel_index][cache_valid].mean()
                            )
                            for variant, mean_value in (
                                (f"raw_sweep_{policy}", raw_mean),
                                (f"cache_matched_{policy}", cache_matched_mean),
                                (f"cache_{policy}", cache_full_mean),
                            ):
                                sample_feature_rows.append(
                                    {
                                        "pack": pack,
                                        "sensor": sensor,
                                        "sample_id": sample_id,
                                        "class": class_name,
                                        "variant": variant,
                                        "direction": direction,
                                        "channel": channel,
                                        "mean": round(mean_value, 12),
                                        "n_cells": available_cells,
                                    }
                                )
                                values[(pack, sensor, direction, channel, variant)][class_name].append(mean_value)
                if (sample_index + 1) % 10 == 0 or sample_index + 1 == len(selected):
                    print(f"[{pack}] {sample_index + 1}/{len(selected)} samples done", flush=True)

    separability_rows: list[dict[str, Any]] = []
    for pack in args.packs:
        for sensor in SENSORS:
            for direction in ("cooling", "heating"):
                for channel in CHANNELS:
                    for variant in VARIANT_ORDER:
                        by_class = values.get((pack, sensor, direction, channel, variant))
                        if not by_class:
                            continue
                        eta, n_values = _eta_squared(by_class)
                        if eta is None:
                            continue
                        separability_rows.append(
                            {
                                "pack": pack,
                                "sensor": sensor,
                                "direction": direction,
                                "channel": channel,
                                "variant": variant,
                                "eta_squared": eta,
                                "n_values": n_values,
                                "class_counts": ";".join(
                                    f"{name}:{len(by_class.get(name, []))}" for name in CLASS_NAMES
                                ),
                            }
                        )

    def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write_csv("sweep_matched_selected_ids.csv", selected_rows)
    write_csv("sweep_matched_alignment_samples.csv", alignment_rows)
    write_csv("sweep_matched_sample_features.csv", sample_feature_rows)
    write_csv("sweep_matched_diagnostics.csv", diagnostic_rows)
    write_csv("sweep_matched_separability.csv", separability_rows)
    (out / "sweep_matched_metadata.json").write_text(
        json.dumps(
            {
                "packs": args.packs,
                "samples_per_class": args.samples_per_class,
                "sample_seed": args.sample_seed,
                "selection": "stratified random per class from the full eligible cohort, fixed seed; same IDs used for raw and cache",
                "selected_samples": len(selected_rows),
                "grid": {"min_c": float(grid[0]), "max_c": float(grid[-1]), "points": len(grid)},
                "raw_sweep_method": "production-selected sweeps; raw mean temperatures; drop_non_increasing on raw T; linear interpolation of raw resistance on the production grid; ADC policy per variant; same cache M masks and compensation; no Butterworth/cubic.",
                "raw_all_row_p7": "P7-A style unaligned all-row phase means; includes duplicate Timestamp rows; excludes out-of-ADC; derivative direction.",
                "cache_matched": "cache features restricted to the same cells where the raw sweep variant is available.",
                "cache": "cache features over all production M_feature cells.",
                "note": "Targeted diagnostic; no production config/model/inference change.",
                "clip_config": args.clip_config,
                "exclude_config": args.exclude_config,
                "clip_cache_template": args.clip_cache_template,
                "exclude_cache": args.exclude_cache,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "out": str(out),
                "selected_samples": len(selected_rows),
                "sample_feature_rows": len(sample_feature_rows),
                "diagnostics_rows": len(diagnostic_rows),
                "separability_rows": len(separability_rows),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
