#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only stage audit for Pack_4 no_feature_support measurements.

For selected sample/sensor records this script reports, per phase and sweep:
sweep bounds, raw/filtered/monotonic temperature ranges, grid support,
R1/R2 raw status counts and accepted support, pairwise phase intersections,
and the final shared/feature mask counts. It never writes cache or config.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv  # noqa: E402
from src.torch_native.preprocessing.filtering import butterworth_filter_temperature  # noqa: E402
from src.torch_native.preprocessing.normalization import (  # noqa: E402
    ResistanceStatus,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.pipeline import (  # noqa: E402
    _accepted_channel_values,
    _mean_temperature,
    build_feature_sample,
    load_feature_pipeline_config,
)
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402
from src.torch_native.source_plan import read_measurement_manifest  # noqa: E402


R1_INDEX = 0
R2_INDEX = 1
CHANNELS = {R1_INDEX: "R1", R2_INDEX: "R2"}


def _temp_range(values: torch.Tensor) -> list[float] | None:
    if values.numel() == 0:
        return None
    return [round(float(values.min().item()), 3), round(float(values.max().item()), 3)]


def _timestamps_gap_ms(groups: tuple) -> float | None:
    if len(groups) < 2:
        return None
    timestamps = [float(group.numeric.timestamp_ms) for group in groups]
    return round(max(b - a for a, b in zip(timestamps, timestamps[1:])), 3)


def _directional_run_lengths(
    temperatures: torch.Tensor,
    direction: str,
    threshold_c: float,
) -> list[int]:
    if temperatures.numel() < 2:
        return []
    delta = temperatures[1:] - temperatures[:-1]
    qualifies = delta > threshold_c if direction == "heating" else delta < -threshold_c
    steps = torch.nonzero(qualifies, as_tuple=False).flatten()
    if steps.numel() == 0:
        return []
    breaks = torch.nonzero(steps[1:] != steps[:-1] + 1, as_tuple=False).flatten() + 1
    starts = torch.cat((steps[:1], steps[breaks]))
    ends = torch.cat((steps[breaks - 1], steps[-1:]))
    return [int((end - start + 1).item()) for start, end in zip(starts, ends)]


def _raw_chip_map(path: Path, repair_policy: str) -> dict[float, tuple[float | None, float | None]]:
    raw = read_raw_measurement_csv(path, repair_policy=repair_policy)
    if "Chip_T0_C" not in raw.columns or "Chip_T1_C" not in raw.columns:
        return {}
    mapping: dict[float, tuple[float | None, float | None]] = {}
    for row in raw.rows:
        try:
            timestamp = float(row["Timestamp"])
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp in mapping:
            continue
        values: list[float | None] = []
        for column in ("Chip_T0_C", "Chip_T1_C"):
            try:
                values.append(float(row[column]))
            except (KeyError, TypeError, ValueError):
                values.append(None)
        mapping[timestamp] = (values[0], values[1])
    return mapping


def _sweep_audit(
    segment,
    direction: str,
    config,
    raw_chip: dict[float, tuple[float | None, float | None]],
) -> dict[str, Any]:
    sweep = segment.cooling_sweep if direction == "cooling" else segment.heating_sweep
    if sweep is None:
        return {"direction": direction, "error": "missing_sweep"}
    groups = tuple(segment.groups[sweep.start : sweep.stop])
    raw_temperature = torch.tensor(
        [_mean_temperature(group) for group in groups],
        dtype=torch.float64,
    )
    filtered = butterworth_filter_temperature(raw_temperature, config.spec)
    values, accepted = _accepted_channel_values(groups, config)
    if direction == "cooling":
        filtered = torch.flip(filtered, dims=(0,))
        values = torch.flip(values, dims=(1,))
        accepted = torch.flip(accepted, dims=(1,))

    minimum_points = int(config.spec.interpolation_min_points)
    if config.spec.monotonicity_policy == "drop_non_increasing":
        previous_max = torch.cummax(filtered[:-1], dim=0).values
        keep = torch.cat(
            (torch.ones((1,), dtype=torch.bool), filtered[1:] > previous_max),
            dim=0,
        )
    else:
        keep = torch.ones_like(filtered, dtype=torch.bool)

    temperature = filtered[keep]
    accepted = accepted[:, keep]
    grid = torch.linspace(
        config.spec.grid_min_c,
        config.spec.grid_max_c,
        config.spec.grid_points,
        dtype=torch.float64,
    )
    temperature_mask = (grid >= temperature[0]) & (grid <= temperature[-1])
    channel_masks = torch.zeros((17, int(grid.numel())), dtype=torch.bool)
    channel_info: dict[str, Any] = {}
    for channel_index in range(17):
        channel_accepted = accepted[channel_index]
        accepted_count = int(channel_accepted.sum().item())
        accepted_temperatures = temperature[channel_accepted]
        if accepted_count >= minimum_points:
            x = accepted_temperatures
            channel_masks[channel_index] = (grid >= x[0]) & (grid <= x[-1])
        if channel_index not in CHANNELS:
            continue
        raw_statuses = [group.numeric.resistance_status[channel_index] for group in groups]
        status_counts = {
            status.value: sum(item is status for item in raw_statuses)
            for status in ResistanceStatus
        }
        channel_info[CHANNELS[channel_index]] = {
            "raw_status_counts": status_counts,
            "accepted_count": accepted_count,
            "accepted_temperature_range": _temp_range(accepted_temperatures),
            "grid_support_count": int(channel_masks[channel_index].sum().item()),
        }

    chip_t0: list[float] = []
    chip_t1: list[float] = []
    for group in groups:
        pair = raw_chip.get(float(group.numeric.timestamp_ms))
        if pair is None:
            continue
        if pair[0] is not None:
            chip_t0.append(pair[0])
        if pair[1] is not None:
            chip_t1.append(pair[1])

    return {
        "direction": direction,
        "sweep_bounds": [sweep.start, sweep.stop],
        "raw_group_count": len(groups),
        "max_gap_ms": _timestamps_gap_ms(groups),
        "raw_mean_temperature_range": _temp_range(raw_temperature),
        "raw_chip_t0_range": _temp_range(torch.tensor(chip_t0, dtype=torch.float64)),
        "raw_chip_t1_range": _temp_range(torch.tensor(chip_t1, dtype=torch.float64)),
        "filtered_oriented_range": _temp_range(filtered),
        "kept_count": int(temperature.numel()),
        "kept_range": _temp_range(temperature),
        "temperature_grid_support_count": int(temperature_mask.sum().item()),
        "temperature_grid_support_range": _temp_range(grid[temperature_mask]),
        "channels": channel_info,
        "_temperature_mask": temperature_mask,
        "_channel_masks": channel_masks,
    }


def _direction_summary(
    direction: str,
    curves: dict[str, dict[str, Any]],
    result,
) -> dict[str, Any]:
    phase_names = ("purge", "analyte", "air")
    masks = {phase: curves[phase]["_temperature_mask"] for phase in phase_names}
    common = masks["purge"] & masks["analyte"] & masks["air"]
    pairwise = {
        "purge_analyte": int((masks["purge"] & masks["analyte"]).sum().item()),
        "purge_air": int((masks["purge"] & masks["air"]).sum().item()),
        "analyte_air": int((masks["analyte"] & masks["air"]).sum().item()),
    }
    feature_mask = (
        curves["purge"]["_channel_masks"]
        & curves["analyte"]["_channel_masks"]
        & curves["air"]["_channel_masks"]
        & common.unsqueeze(0)
    )
    result_direction = 0 if direction == "cooling" else 1
    result_shared = int(result.temperature_support_mask[result_direction].sum().item())
    result_feature = int(result.feature_mask[result_direction].sum().item())
    if any(pairwise[key] > 0 for key in pairwise) and int(common.sum().item()) == 0:
        loss_stage = "three_phase_temperature_intersection_empty"
    elif any(int(masks[phase].sum().item()) == 0 for phase in phase_names):
        loss_stage = "phase_temperature_support_empty"
    elif int(common.sum().item()) > 0 and int(feature_mask.sum().item()) == 0:
        loss_stage = "channel_intersection_empty"
    elif int(feature_mask.sum().item()) > 0:
        loss_stage = "none"
    else:
        loss_stage = "other"
    return {
        "direction": direction,
        "phase_temperature_support_counts": {
            phase: int(masks[phase].sum().item()) for phase in phase_names
        },
        "pairwise_temperature_intersections": pairwise,
        "common_temperature_support_count": int(common.sum().item()),
        "R1_feature_support_count": int(feature_mask[R1_INDEX].sum().item()),
        "R2_feature_support_count": int(feature_mask[R2_INDEX].sum().item()),
        "independent_shared_support_count": int(common.sum().item()),
        "independent_feature_mask_count": int(feature_mask.sum().item()),
        "result_shared_support_count": result_shared,
        "result_feature_mask_count": result_feature,
        "loss_stage": loss_stage,
    }


def _record_audit(record: str, manifest: dict[str, dict[str, str]], data_root: Path, config) -> dict[str, Any]:
    if ":" not in record:
        raise ValueError(f"record must be SAMPLE_ID:SENSOR, got {record!r}.")
    sample_id, sensor = record.rsplit(":", 1)
    sensor = sensor.strip().upper()
    if sensor not in {"A", "B"}:
        raise ValueError(f"record sensor must be A or B, got {record!r}.")
    row = manifest.get(sample_id)
    if row is None:
        raise ValueError(f"SAMPLE_ID {sample_id!r} is absent from manifest.")
    pack = row["pack"]
    resolved = config.resolve_for_pack(pack)
    source_path = data_root / Path(row[f"file_{sensor}"].replace("\\", "/"))
    grouped = normalize_timestamp_groups_csv(
        source_path,
        repair_policy=resolved.spec.csv_repair_policy,
    )
    segmentation = segment_timestamp_groups(
        grouped,
        tie_break_policy=resolved.spec.sweep_tie_break_policy,
        threshold_c=resolved.spec.direction_threshold_c,
        max_timestamp_gap_ms=resolved.max_timestamp_gap_ms,
    )
    result = build_feature_sample(grouped, resolved)
    raw_chip = _raw_chip_map(source_path, resolved.spec.csv_repair_policy)
    segments_by_phase = {segment.phase: segment for segment in segmentation.segments}
    output: dict[str, Any] = {
        "sample_id": sample_id,
        "sensor": sensor,
        "pack": pack,
        "source_file": row[f"file_{sensor}"],
        "config_fingerprint": resolved.fingerprint,
        "gap_cutoff_ms": resolved.max_timestamp_gap_ms,
        "segmentation": {
            "phase_sequence": segmentation.phase_sequence,
            "cycle_sequence": segmentation.cycle_sequence,
            "feature_ready": segmentation.feature_ready,
            "segment_count": len(segmentation.segments),
            "segments": [
                {
                    "phase": segment.phase,
                    "cycle": segment.cycle,
                    "group_count": segment.group_count,
                    "raw_mean_temperature_range": _temp_range(
                        torch.tensor(
                            [_mean_temperature(group) for group in segment.groups],
                            dtype=torch.float64,
                        )
                    ),
                    "cooling_run_lengths": _directional_run_lengths(
                        torch.tensor(
                            [_mean_temperature(group) for group in segment.groups],
                            dtype=torch.float64,
                        ),
                        "cooling",
                        resolved.spec.direction_threshold_c,
                    ),
                    "heating_run_lengths": _directional_run_lengths(
                        torch.tensor(
                            [_mean_temperature(group) for group in segment.groups],
                            dtype=torch.float64,
                        ),
                        "heating",
                        resolved.spec.direction_threshold_c,
                    ),
                    "cooling_status": segment.cooling_sweep_status.value,
                    "heating_status": segment.heating_sweep_status.value,
                    "diagnostic_status": segment.diagnostic_status.value,
                    "cooling_bounds": (
                        [segment.cooling_sweep.start, segment.cooling_sweep.stop]
                        if segment.cooling_sweep is not None
                        else None
                    ),
                    "heating_bounds": (
                        [segment.heating_sweep.start, segment.heating_sweep.stop]
                        if segment.heating_sweep is not None
                        else None
                    ),
                }
                for segment in segmentation.segments
            ],
        },
        "result_status": result.status.value,
        "classification_eligible": result.classification_eligible,
        "result_shared_support_true_counts": (
            [int(value) for value in result.temperature_support_mask.sum(dim=1).tolist()]
            if result.temperature_support_mask is not None
            else None
        ),
        "result_feature_mask_true_count": (
            int(result.feature_mask.sum().item()) if result.feature_mask is not None else None
        ),
        "directions": {},
    }
    for direction in ("cooling", "heating"):
        curves: dict[str, dict[str, Any]] = {}
        for phase in ("purge", "analyte", "air"):
            segment = segments_by_phase.get(phase)
            if segment is None:
                curves[phase] = {"direction": direction, "error": "missing_phase"}
            else:
                curves[phase] = _sweep_audit(segment, direction, resolved, raw_chip)
        output["directions"][direction] = {
            "phases": curves,
            "summary": _direction_summary(direction, curves, result),
        }
    for direction_data in output["directions"].values():
        for phase_data in direction_data["phases"].values():
            phase_data.pop("_temperature_mask", None)
            phase_data.pop("_channel_masks", None)
    return output


def _print_record(audit: dict[str, Any]) -> None:
    print(
        f"=== {audit['sample_id']} sensor={audit['sensor']} pack={audit['pack']} "
        f"gap_ms={audit['gap_cutoff_ms']} status={audit['result_status']} "
        f"eligible={audit['classification_eligible']} "
        f"shared={audit['result_shared_support_true_counts']} "
        f"feature_true={audit['result_feature_mask_true_count']} ==="
    )
    seg = audit["segmentation"]
    print(
        f"segments={seg['segment_count']} phase={seg['phase_sequence']} "
        f"cycle={seg['cycle_sequence']} feature_ready={seg['feature_ready']}"
    )
    for phase_name, phase in audit["directions"]["cooling"]["phases"].items():
        if "error" in phase:
            continue
        r1 = phase["channels"]["R1"]
        r2 = phase["channels"]["R2"]
        print(
            f"  cooling {phase_name}: n={phase['raw_group_count']} bounds={phase['sweep_bounds']} "
            f"rawT={phase['raw_mean_temperature_range']} filtT={phase['filtered_oriented_range']} "
            f"kept_n={phase['kept_count']} keptT={phase['kept_range']} "
            f"Tmask={phase['temperature_grid_support_count']} "
            f"R1raw={r1['raw_status_counts']} R1acc={r1['accepted_count']} R1grid={r1['grid_support_count']} "
            f"R2raw={r2['raw_status_counts']} R2acc={r2['accepted_count']} R2grid={r2['grid_support_count']}"
        )
    for phase_name, phase in audit["directions"]["heating"]["phases"].items():
        if "error" in phase:
            continue
        r1 = phase["channels"]["R1"]
        r2 = phase["channels"]["R2"]
        print(
            f"  heating {phase_name}: n={phase['raw_group_count']} bounds={phase['sweep_bounds']} "
            f"rawT={phase['raw_mean_temperature_range']} filtT={phase['filtered_oriented_range']} "
            f"kept_n={phase['kept_count']} keptT={phase['kept_range']} "
            f"Tmask={phase['temperature_grid_support_count']} "
            f"R1raw={r1['raw_status_counts']} R1acc={r1['accepted_count']} R1grid={r1['grid_support_count']} "
            f"R2raw={r2['raw_status_counts']} R2acc={r2['accepted_count']} R2grid={r2['grid_support_count']}"
        )
    for direction in ("cooling", "heating"):
        summary = audit["directions"][direction]["summary"]
        print(
            f"  {direction} summary: phaseT={summary['phase_temperature_support_counts']} "
            f"pair={summary['pairwise_temperature_intersections']} "
            f"common={summary['common_temperature_support_count']} "
            f"R1feat={summary['R1_feature_support_count']} R2feat={summary['R2_feature_support_count']} "
            f"loss_stage={summary['loss_stage']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Local dataset root containing Pack_1..Pack_4.")
    parser.add_argument("--config", default="configs/pt004_provisional_pipeline.json")
    parser.add_argument("--manifest", default="reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--record", action="append", required=True, help="SAMPLE_ID:SENSOR; repeatable.")
    parser.add_argument("--cache-metadata", action="append", default=[], help="Optional cache_metadata.json to compare.")
    parser.add_argument("--json-out", default=None, help="Optional path for the full JSON audit.")
    args = parser.parse_args()

    config = load_feature_pipeline_config(args.config)
    manifest_rows = read_measurement_manifest(args.manifest)
    manifest = {row["sample_id"]: row for row in manifest_rows}
    print(f"current_config_fingerprint={config.fingerprint} base_identity={config.cache_identity}")
    for metadata_path in args.cache_metadata:
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        print(
            f"cache_metadata={metadata_path} fingerprint={metadata.get('preprocessing_fingerprint')} "
            f"fingerprint_match={metadata.get('preprocessing_fingerprint') == config.fingerprint} "
            f"pack_versions={metadata.get('pack_preprocessing_versions')}"
        )
    data_root = Path(args.data_root)
    audits = [
        _record_audit(record, manifest, data_root, config)
        for record in args.record
    ]
    for audit in audits:
        _print_record(audit)
    if args.json_out:
        destination = Path(args.json_out)
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {
                    "config_fingerprint": config.fingerprint,
                    "cache_metadata_checks": [
                        {
                            "path": path,
                            "fingerprint": json.loads(Path(path).read_text(encoding="utf-8")).get(
                                "preprocessing_fingerprint"
                            ),
                        }
                        for path in args.cache_metadata
                    ],
                    "records": audits,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"json_out={destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
