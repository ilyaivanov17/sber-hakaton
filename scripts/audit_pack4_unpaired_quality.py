#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only source-domain quality audit for Pack_4 paired vs unpaired records.

The audit builds the same source TRAIN plan as run_7class_transfer_eval.py,
loads selected-sensor source batches through the project's real PyTorch loader,
and compares paired vs unpaired source records. It does not load target TEST
features, does not fit models, and does not read raw sensor CSV files.

Outputs (new directory only):
  summary.json
  cohort_summary.csv
  date_distribution.csv
  record_profile.csv
  record_channel_profile.csv
  channel_distribution.csv
  unpaired_channel_outliers.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.dataset import load_sensor_source_train_batch  # noqa: E402
from src.torch_native.io import read_feature_manifest, read_sensor_feature_manifest  # noqa: E402
from src.torch_native.paired_transfer import build_paired_transfer_plan  # noqa: E402
from src.torch_native.source_plan import (  # noqa: E402
    build_source_train_plan_from_measurements,
    read_measurement_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-root",
        default="data/processed/pt004_7class_Pack_4_20261220",
        help="Pack_4 PT-004 cache directory (contains cache_metadata.json and manifests).",
    )
    parser.add_argument(
        "--measurement-manifest",
        default="reports/competition_transfer_7class/measurement_manifest.csv",
    )
    parser.add_argument(
        "--protocol",
        default="configs/competition_transfer_protocol.json",
    )
    parser.add_argument(
        "--pipeline-config",
        default="configs/pt004_provisional_pipeline.json",
    )
    parser.add_argument("--pack", default="Pack_4")
    parser.add_argument(
        "--out",
        default="reports/p6_pack4_unpaired_quality_audit_20261221",
        help="New output directory. Existing directories are never overwritten.",
    )
    parser.add_argument("--expected-paired", type=int, default=485)
    parser.add_argument("--expected-source-plan", type=int, default=635)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames_if_empty: list[str] | None = None,
) -> None:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = list(fieldnames_if_empty or [])
    if not fieldnames:
        raise ValueError(f"Cannot determine CSV header for empty output: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: torch.Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def quantile(values: torch.Tensor, q: float) -> float | None:
    if values.numel() == 0:
        return None
    return safe_float(torch.quantile(values.to(torch.float64), q))


def sample_datetime(sample_id: str) -> str:
    match = re.search(r"_(\d{8})_(\d{6})$", sample_id)
    if not match:
        return ""
    try:
        return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S").isoformat(sep=" ")
    except ValueError:
        return ""


def date_from_sample_datetime(value: str) -> str:
    return value[:10] if value else ""


def summarize_numeric(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "sd": None, "p10": None, "p25": None, "median": None, "p75": None, "p90": None}
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "mean": safe_float(tensor.mean()),
        "sd": safe_float(tensor.std(unbiased=False)),
        "p10": quantile(tensor, 0.10),
        "p25": quantile(tensor, 0.25),
        "median": quantile(tensor, 0.50),
        "p75": quantile(tensor, 0.75),
        "p90": quantile(tensor, 0.90),
    }


def robust_z(value: float, reference: list[float]) -> tuple[float | None, float, str]:
    """Return robust z, reference median, and scale-method label."""
    if len(reference) < 5:
        return None, statistics.median(reference) if reference else float("nan"), "reference_n_lt_5"
    median = statistics.median(reference)
    abs_dev = [abs(item - median) for item in reference]
    mad = statistics.median(abs_dev)
    scale = 1.4826 * mad
    method = "1.4826*MAD"
    if scale <= 1e-12:
        q25 = quantile(torch.tensor(reference, dtype=torch.float64), 0.25)
        q75 = quantile(torch.tensor(reference, dtype=torch.float64), 0.75)
        iqr = float(q75 - q25) if q25 is not None and q75 is not None else 0.0
        scale = iqr / 1.349
        method = "IQR/1.349"
    if scale <= 1e-12:
        # A zero-spread paired reference cannot support a continuous z score.
        if abs(value - median) <= 1e-8:
            return 0.0, median, "zero_reference_spread_equal"
        return None, median, "zero_reference_spread_different"
    return (value - median) / scale, median, method


def main() -> int:
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))

    cache_root = Path(args.cache_root)
    measurement_path = Path(args.measurement_manifest)
    protocol_path = Path(args.protocol)
    pipeline_config_path = Path(args.pipeline_config)
    out_dir = Path(args.out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    if not cache_root.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {cache_root}")

    metadata = read_json(cache_root / "cache_metadata.json")
    protocol = read_json(protocol_path)
    pipeline_config = read_json(pipeline_config_path)
    pack = args.pack
    pack_versions = metadata.get("pack_preprocessing_versions", {})
    if pack not in pack_versions:
        raise ValueError(f"cache_metadata.json has no preprocessing version for {pack!r}")
    preprocessing_version = str(pack_versions[pack])
    excluded_by_pack = protocol.get("exclude_dates_from_primary_cv", {})
    excluded_dates = tuple(str(v) for v in excluded_by_pack.get(pack, []))

    preprocessing_spec = pipeline_config.get("preprocessing_spec", {})
    grid_min = float(preprocessing_spec.get("grid_min_c", 168.0))
    grid_max = float(preprocessing_spec.get("grid_max_c", 395.0))
    grid_points = int(preprocessing_spec.get("grid_points", 100))
    if grid_points != 100:
        raise ValueError(f"Expected 100-point feature grid; config says {grid_points}.")

    print("[read] measurement manifest", flush=True)
    measurement_rows = read_measurement_manifest(measurement_path)
    source_plan = build_source_train_plan_from_measurements(
        measurement_rows,
        pack=pack,
        excluded_dates=excluded_dates,
    )
    if len(source_plan.train_sample_ids) != args.expected_source_plan:
        raise ValueError(
            f"Source plan size changed: expected {args.expected_source_plan}, "
            f"got {len(source_plan.train_sample_ids)}. Review split/config before continuing."
        )

    print("[read] feature manifests", flush=True)
    feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
    sensor_rows = read_sensor_feature_manifest(cache_root / "sensor_feature_manifest.csv")

    paired_ids_by_sensor: dict[str, set[str]] = {}
    paired_plan_sizes: dict[str, int] = {}
    for sensor, target in (("A", "B"), ("B", "A")):
        plan = build_paired_transfer_plan(
            feature_rows,
            pack=pack,
            source_sensor=sensor,
            target_sensor=target,
            expected_preprocessing_version=preprocessing_version,
            excluded_dates=excluded_dates,
        )
        paired_ids_by_sensor[sensor] = set(plan.sample_ids)
        paired_plan_sizes[sensor] = len(plan.sample_ids)
        if len(plan.sample_ids) != args.expected_paired:
            raise ValueError(
                f"Paired plan size for {sensor}->{target} changed: "
                f"expected {args.expected_paired}, got {len(plan.sample_ids)}."
            )

    measurement_index: dict[str, dict[str, str]] = {}
    for row in measurement_rows:
        sample_id = row.get("sample_id", "").strip()
        if sample_id:
            measurement_index[sample_id] = row

    output_records: list[dict[str, Any]] = []
    output_channels: list[dict[str, Any]] = []
    channel_value_chunks: dict[tuple[str, str, str, str, str], list[torch.Tensor]] = defaultdict(list)
    channel_medians: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    channel_point_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    dates_counter: Counter[tuple[str, str, str, str]] = Counter()

    expected_loaded = {"A": 497, "B": 617}
    expected_unpaired = {"A": 12, "B": 132}
    loader_summary: dict[str, Any] = {}

    for sensor in ("A", "B"):
        target = "B" if sensor == "A" else "A"
        print(f"[load] source sensor {sensor} through load_sensor_source_train_batch", flush=True)
        batch = load_sensor_source_train_batch(
            cache_root,
            sensor_rows,
            source_plan=source_plan,
            sensor=sensor,
            class_order=pack_class_order(pack),
            expected_preprocessing_version=preprocessing_version,
        )
        if len(batch.sample_ids) != expected_loaded[sensor]:
            raise ValueError(
                f"Actual source loader count for {sensor} changed: expected "
                f"{expected_loaded[sensor]}, got {len(batch.sample_ids)}."
            )
        if len(set(batch.sample_ids)) != len(batch.sample_ids):
            raise ValueError(f"Source loader returned duplicate IDs for sensor {sensor}.")
        ids_set = set(batch.sample_ids)
        paired_ids = paired_ids_by_sensor[sensor]
        loaded_paired = ids_set & paired_ids
        loaded_unpaired = ids_set - paired_ids
        if len(loaded_paired) != args.expected_paired:
            raise ValueError(
                f"Loaded paired IDs for {sensor} mismatch: expected {args.expected_paired}, "
                f"got {len(loaded_paired)}."
            )
        if len(loaded_unpaired) != expected_unpaired[sensor]:
            raise ValueError(
                f"Loaded unpaired IDs for {sensor} mismatch: expected {expected_unpaired[sensor]}, "
                f"got {len(loaded_unpaired)}."
            )

        labels_by_id = dict(zip(batch.sample_ids, batch.class_labels))
        class_counts = Counter(batch.class_labels)
        if set(class_counts) != set(pack_class_order(pack)):
            raise ValueError(f"Loaded source data for {sensor} do not cover all seven classes.")
        loader_summary[sensor] = {
            "source_sensor": sensor,
            "target_sensor_for_direction_label_only": target,
            "source_plan_ids": len(source_plan.train_sample_ids),
            "loaded_total": len(batch.sample_ids),
            "loaded_paired": len(loaded_paired),
            "loaded_unpaired": len(loaded_unpaired),
            "loaded_by_class": dict(sorted(class_counts.items())),
            "feature_shape": list(batch.features.shape),
            "feature_mask_shape": list(batch.feature_masks.shape),
        }

        features = batch.features.detach().cpu()
        masks = batch.feature_masks.detach().cpu()
        n = len(batch.sample_ids)
        for index, sample_id in enumerate(batch.sample_ids):
            if sample_id not in measurement_index:
                raise ValueError(f"Loaded source sample {sample_id!r} is absent from measurement manifest.")
            measurement = measurement_index[sample_id]
            label = labels_by_id[sample_id]
            measurement_date = measurement.get("measurement_date", "")
            if measurement.get("pack") != pack:
                raise ValueError(f"Measurement Pack mismatch for {sample_id}.")
            if measurement.get("run_type") and label != f"{pack}::{measurement['run_type']}":
                raise ValueError(f"Source label mismatch between loader and measurement manifest for {sample_id}.")
            cohort = "paired" if sample_id in paired_ids else "unpaired_source_only"
            parsed_dt = sample_datetime(sample_id)
            parsed_date = date_from_sample_datetime(parsed_dt)
            shared_counts: list[int] = []
            feature_counts: list[int] = []
            active_channel_counts: list[int] = []
            for direction_index, direction_name in enumerate(("cooling", "heating")):
                shared_row = 17 if direction_index == 0 else 35
                shared = features[index, shared_row, :] > 0.5
                shared_count = int(shared.sum().item())
                valid_counts = masks[index, direction_index].sum(dim=1)
                feature_count = int(valid_counts.sum().item())
                active_channels = int((valid_counts > 0).sum().item())
                shared_counts.append(shared_count)
                feature_counts.append(feature_count)
                active_channel_counts.append(active_channels)
                supported_positions = torch.nonzero(shared, as_tuple=False).flatten()
                if supported_positions.numel():
                    first_idx = int(supported_positions[0].item())
                    last_idx = int(supported_positions[-1].item())
                    support_min = grid_min + (grid_max - grid_min) * first_idx / (grid_points - 1)
                    support_max = grid_min + (grid_max - grid_min) * last_idx / (grid_points - 1)
                else:
                    support_min = None
                    support_max = None
                # Per-channel source feature summaries; invalid values are excluded by M_feature.
                for channel_index in range(17):
                    valid = masks[index, direction_index, channel_index]
                    count = int(valid.sum().item())
                    row_index = channel_index if direction_index == 0 else 18 + channel_index
                    key = (sensor, cohort, label, direction_name, f"R{channel_index + 1}")
                    if count:
                        values = features[index, row_index, :][valid].to(torch.float64)
                        med = quantile(values, 0.50)
                        mean = safe_float(values.mean())
                        sd = safe_float(values.std(unbiased=False))
                        q05 = quantile(values, 0.05)
                        q95 = quantile(values, 0.95)
                        channel_value_chunks[key].append(values)
                        channel_medians[key].append(float(med))
                        channel_point_counts[key] += count
                    else:
                        med = mean = sd = q05 = q95 = None
                    output_channels.append({
                        "sample_id": sample_id,
                        "sensor": sensor,
                        "cohort": cohort,
                        "true_class": label,
                        "measurement_date": measurement_date,
                        "sample_datetime_from_id": parsed_dt,
                        "direction": direction_name,
                        "channel": f"R{channel_index + 1}",
                        "valid_grid_points": count,
                        "valid_fraction_of_100": round(count / 100.0, 6),
                        "feature_mean": mean,
                        "feature_sd": sd,
                        "feature_p05": q05,
                        "feature_median": med,
                        "feature_p95": q95,
                    })
                # Preserve per-direction support ranges in the record summary.
                if direction_index == 0:
                    cooling_support_min, cooling_support_max = support_min, support_max
                else:
                    heating_support_min, heating_support_max = support_min, support_max

            total_valid = sum(feature_counts)
            total_mask_slots = 2 * 17 * 100
            output_records.append({
                "sample_id": sample_id,
                "sensor": sensor,
                "direction": f"{sensor}_to_{target}",
                "cohort": cohort,
                "true_class": label,
                "measurement_date": measurement_date,
                "sample_datetime_from_id": parsed_dt,
                "sample_id_date_matches_manifest": (not parsed_date or parsed_date == measurement_date),
                "cooling_shared_temperature_points": shared_counts[0],
                "heating_shared_temperature_points": shared_counts[1],
                "cooling_support_min_grid_c": cooling_support_min,
                "cooling_support_max_grid_c": cooling_support_max,
                "heating_support_min_grid_c": heating_support_min,
                "heating_support_max_grid_c": heating_support_max,
                "cooling_valid_channel_points": feature_counts[0],
                "heating_valid_channel_points": feature_counts[1],
                "cooling_active_channels": active_channel_counts[0],
                "heating_active_channels": active_channel_counts[1],
                "total_valid_channel_points": total_valid,
                "feature_mask_coverage_fraction": round(total_valid / total_mask_slots, 6),
            })
            dates_counter[(sensor, cohort, label, measurement_date)] += 1

    # Verify the same counts used in the preceding source-only loader smoke.
    for sensor in ("A", "B"):
        if loader_summary[sensor]["loaded_total"] != expected_loaded[sensor]:
            raise AssertionError(f"Unexpected {sensor} source loader total.")

    # Cohort-level support and time summaries.
    by_cohort: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in output_records:
        by_cohort[(row["sensor"], row["cohort"], row["true_class"])].append(row)

    cohort_rows: list[dict[str, Any]] = []
    for (sensor, cohort, label), rows in sorted(by_cohort.items()):
        dates = sorted({row["measurement_date"] for row in rows})
        dt_values = sorted(row["sample_datetime_from_id"] for row in rows if row["sample_datetime_from_id"])
        metrics: dict[str, Any] = {
            "sensor": sensor,
            "cohort": cohort,
            "true_class": label,
            "n_measurements": len(rows),
            "n_dates": len(dates),
            "dates": ";".join(dates),
            "first_sample_datetime": dt_values[0] if dt_values else "",
            "last_sample_datetime": dt_values[-1] if dt_values else "",
        }
        for column in (
            "cooling_shared_temperature_points",
            "heating_shared_temperature_points",
            "cooling_valid_channel_points",
            "heating_valid_channel_points",
            "cooling_active_channels",
            "heating_active_channels",
            "total_valid_channel_points",
            "feature_mask_coverage_fraction",
        ):
            summary = summarize_numeric([float(row[column]) for row in rows])
            metrics[f"{column}_mean"] = summary["mean"]
            metrics[f"{column}_median"] = summary["median"]
            metrics[f"{column}_p10"] = summary["p10"]
            metrics[f"{column}_p90"] = summary["p90"]
        cohort_rows.append(metrics)

    date_rows = [
        {"sensor": key[0], "cohort": key[1], "true_class": key[2], "measurement_date": key[3], "n_measurements": count}
        for key, count in sorted(dates_counter.items())
    ]

    # Cohort/channel distributions: valid feature points are pooled, while
    # per-measurement medians are also summarized with equal measurement weight.
    distribution_rows: list[dict[str, Any]] = []
    for key in sorted(set(channel_value_chunks) | set(channel_medians)):
        sensor, cohort, label, direction, channel = key
        pooled = torch.cat(channel_value_chunks[key]) if channel_value_chunks[key] else torch.empty(0, dtype=torch.float64)
        med_summary = summarize_numeric(channel_medians[key])
        distribution_rows.append({
            "sensor": sensor,
            "cohort": cohort,
            "true_class": label,
            "direction": direction,
            "channel": channel,
            "n_measurements_with_channel_support": len(channel_medians[key]),
            "total_valid_grid_points": channel_point_counts[key],
            "pooled_feature_mean": safe_float(pooled.mean()) if pooled.numel() else None,
            "pooled_feature_sd": safe_float(pooled.std(unbiased=False)) if pooled.numel() else None,
            "pooled_feature_p05": quantile(pooled, 0.05),
            "pooled_feature_p50": quantile(pooled, 0.50),
            "pooled_feature_p95": quantile(pooled, 0.95),
            "per_measurement_median_mean": med_summary["mean"],
            "per_measurement_median_sd": med_summary["sd"],
            "per_measurement_median_p10": med_summary["p10"],
            "per_measurement_median_p50": med_summary["median"],
            "per_measurement_median_p90": med_summary["p90"],
        })

    # Robust candidate flags: unpaired per-measurement channel medians relative
    # to the paired-source reference for the same sensor/class/direction/channel.
    paired_reference: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in output_channels:
        if row["cohort"] == "paired" and row["feature_median"] is not None:
            ref_key = (row["sensor"], row["true_class"], row["direction"], row["channel"])
            paired_reference[ref_key].append(float(row["feature_median"]))

    outlier_rows: list[dict[str, Any]] = []
    for row in output_channels:
        if row["cohort"] != "unpaired_source_only" or row["feature_median"] is None:
            continue
        ref_key = (row["sensor"], row["true_class"], row["direction"], row["channel"])
        reference = paired_reference.get(ref_key, [])
        z_value, reference_median, scale_method = robust_z(float(row["feature_median"]), reference)
        flagged = (z_value is not None and abs(z_value) >= 3.5) or scale_method == "zero_reference_spread_different"
        if flagged:
            outlier_rows.append({
                "sample_id": row["sample_id"],
                "sensor": row["sensor"],
                "cohort": row["cohort"],
                "true_class": row["true_class"],
                "measurement_date": row["measurement_date"],
                "direction": row["direction"],
                "channel": row["channel"],
                "feature_median": row["feature_median"],
                "paired_reference_n": len(reference),
                "paired_reference_median": reference_median,
                "robust_z": z_value,
                "scale_method": scale_method,
                "candidate_flag": "review_only_not_proven_corruption",
            })

    # Final integrity checks and output.
    actual_counts = {
        sensor: {
            cohort: sum(1 for row in output_records if row["sensor"] == sensor and row["cohort"] == cohort)
            for cohort in ("paired", "unpaired_source_only")
        }
        for sensor in ("A", "B")
    }
    if actual_counts["A"] != {"paired": 485, "unpaired_source_only": 12}:
        raise ValueError(f"A cohort count differs from expected: {actual_counts['A']}")
    if actual_counts["B"] != {"paired": 485, "unpaired_source_only": 132}:
        raise ValueError(f"B cohort count differs from expected: {actual_counts['B']}")

    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / "cohort_summary.csv", cohort_rows)
    write_csv(out_dir / "date_distribution.csv", date_rows)
    write_csv(out_dir / "record_profile.csv", output_records)
    write_csv(out_dir / "record_channel_profile.csv", output_channels)
    write_csv(out_dir / "channel_distribution.csv", distribution_rows)
    write_csv(
        out_dir / "unpaired_channel_outliers.csv",
        outlier_rows,
        fieldnames_if_empty=[
            "sample_id", "sensor", "cohort", "true_class", "measurement_date",
            "direction", "channel", "feature_median", "paired_reference_n",
            "paired_reference_median", "robust_z", "scale_method", "candidate_flag",
        ],
    )

    summary = {
        "status": "passed",
        "pack": pack,
        "scope": "Source TRAIN paired-vs-unpaired cache quality audit; no target TEST features/labels loaded",
        "preprocessing_version": preprocessing_version,
        "source_plan_size": len(source_plan.train_sample_ids),
        "excluded_dates_from_protocol": list(excluded_dates),
        "grid": {"min_c": grid_min, "max_c": grid_max, "points": grid_points},
        "loader": loader_summary,
        "cohort_counts": actual_counts,
        "output_rows": {
            "cohort_summary": len(cohort_rows),
            "date_distribution": len(date_rows),
            "record_profile": len(output_records),
            "record_channel_profile": len(output_channels),
            "channel_distribution": len(distribution_rows),
            "unpaired_channel_outliers": len(outlier_rows),
        },
        "interpretation_notes": [
            "Feature values are compared in the cached feature space; they are not relabelled as raw resistance or physical concentration.",
            "Feature-mask statistics are computed only at M_feature=true positions; zero sentinels are excluded from signal distributions.",
            "Shared temperature support is read from feature rows 17 (cooling) and 35 (heating); support bounds are mapped to the configured 100-point grid.",
            "Dates/times are taken from the validated measurement manifest date and parsed sample_id timestamp suffix; no raw sensor CSVs are read.",
            "Outlier flags use a 3.5 robust-z screening rule against paired source records of the same class/sensor/direction/channel; they are review candidates, not proof of bad data.",
            "The audit loads source batches via the project's actual PyTorch loader and does not fit a model or load target TEST tensors/labels.",
            "The project preprocessing and temperature grid remain provisional; this audit does not establish official organizer preprocessing parity.",
        ],
        "outputs": [
            "cohort_summary.csv",
            "date_distribution.csv",
            "record_profile.csv",
            "record_channel_profile.csv",
            "channel_distribution.csv",
            "unpaired_channel_outliers.csv",
        ],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"\nWrote audit files to: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
