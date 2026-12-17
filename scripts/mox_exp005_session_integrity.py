#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-005: metadata-only audit of paired acquisition intervals and date-fold overlap.

Candidate sessions are operational time-gap groups, NOT confirmed physical sessions.
Only each raw CSV's Timestamp column is read; raw channels and feature caches are untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd


def parse_minutes(value: str, argument_name: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{argument_name} must be comma-separated positive integers"
        ) from exc
    if not values or any(item <= 0 for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{argument_name} must contain unique positive integers")
    return sorted(values)


def resolve_relative(root: Path, relative_path: str) -> Path:
    parts = PurePosixPath(str(relative_path).replace("\\", "/")).parts
    return root.joinpath(*parts)


def infer_timestamp_unit(values: np.ndarray, requested: str = "auto") -> str:
    """Infer Unix seconds or milliseconds from magnitude; fail on ambiguous inputs."""
    if requested in {"s", "ms"}:
        return requested
    values_array = np.asarray(values, dtype=np.float64)
    finite = np.abs(values_array[np.isfinite(values_array)])
    if not finite.size:
        raise ValueError("Timestamp column has no finite numeric values")
    magnitude = float(np.median(finite))
    if magnitude >= 1e11:
        return "ms"
    if 1e8 <= magnitude < 1e11:
        return "s"
    raise ValueError(f"Cannot infer Unix Timestamp unit from median magnitude {magnitude:g}")


def read_timestamp_metadata(path: Path, requested_unit: str = "auto") -> dict[str, Any]:
    """Read only Timestamp; malformed CSV rows are treated as errors."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            header = pd.read_csv(path, nrows=0, encoding=encoding, on_bad_lines="error")
            columns = {str(column).strip().lower(): column for column in header.columns}
            timestamp_column = columns.get("timestamp")
            if timestamp_column is None:
                raise ValueError("missing Timestamp column")
            frame = pd.read_csv(
                path, usecols=[timestamp_column], encoding=encoding,
                low_memory=False, on_bad_lines="error",
            )
            numeric = pd.to_numeric(frame[timestamp_column], errors="coerce").to_numpy(dtype=np.float64)
            valid = numeric[np.isfinite(numeric)]
            if not valid.size:
                raise ValueError("Timestamp column has no finite numeric values")
            unit = infer_timestamp_unit(valid, requested_unit)
            scale = 1000.0 if unit == "ms" else 1.0
            start_sec = float(np.min(valid) / scale)
            end_sec = float(np.max(valid) / scale)
            start_dt = pd.to_datetime(start_sec, unit="s", utc=True, errors="raise")
            end_dt = pd.to_datetime(end_sec, unit="s", utc=True, errors="raise")
            valid_series = pd.Series(valid)
            return {
                "timestamp_unit": unit,
                "n_rows": int(len(numeric)),
                "n_valid_timestamps": int(len(valid)),
                "n_invalid_timestamps": int(len(numeric) - len(valid)),
                "n_duplicate_timestamps": int(len(valid) - valid_series.nunique()),
                "timestamp_monotonic_non_decreasing": bool(valid_series.is_monotonic_increasing),
                "timestamp_start_epoch_sec": start_sec,
                "timestamp_end_epoch_sec": end_sec,
                "timestamp_start_utc": start_dt.isoformat(),
                "timestamp_end_utc": end_dt.isoformat(),
                "duration_sec": end_sec - start_sec,
            }
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"cannot read {path.name}: {type(last_error).__name__}: {last_error}")


def interval_distance_seconds(
    start_a: float, end_a: float, start_b: float, end_b: float
) -> float:
    """Zero for overlapping/touching intervals; otherwise the positive separation."""
    if end_a < start_b:
        return float(start_b - end_a)
    if end_b < start_a:
        return float(start_a - end_b)
    return 0.0


def nearest_interval_distance_seconds(
    start: float, end: float, candidate_intervals: list[tuple[float, float]]
) -> float:
    if not candidate_intervals:
        raise ValueError("candidate_intervals must not be empty")
    return min(
        interval_distance_seconds(start, end, other_start, other_end)
        for other_start, other_end in candidate_intervals
    )


def build_candidate_sessions(
    interval_rows: list[dict[str, Any]], thresholds_minutes: list[int]
) -> tuple[list[dict[str, Any]], dict[tuple[int, str], str], dict[tuple[int, str], list[str]]]:
    """Group consecutive paired measurements when gap > threshold, using running max end."""
    session_rows: list[dict[str, Any]] = []
    sample_to_session: dict[tuple[int, str], str] = {}
    session_to_samples: dict[tuple[int, str], list[str]] = {}

    for threshold in thresholds_minutes:
        threshold_seconds = threshold * 60.0
        for pack in sorted({str(row["pack"]) for row in interval_rows}):
            ordered = sorted(
                (row for row in interval_rows if str(row["pack"]) == pack),
                key=lambda row: (float(row["pair_start_epoch_sec"]), str(row["sample_id"])),
            )
            groups: list[list[dict[str, Any]]] = []
            current: list[dict[str, Any]] = []
            running_end = float("-inf")
            for row in ordered:
                start = float(row["pair_start_epoch_sec"])
                end = float(row["pair_end_epoch_sec"])
                gap = start - running_end if current else 0.0
                if current and gap > threshold_seconds:
                    groups.append(current)
                    current = []
                    running_end = float("-inf")
                current.append(row)
                running_end = max(running_end, end)
            if current:
                groups.append(current)

            for index, group in enumerate(groups, start=1):
                session_id = f"{pack}_gt{threshold:02d}m_{index:03d}"
                samples = [str(row["sample_id"]) for row in group]
                dates = sorted({str(row["measurement_date"]) for row in group})
                class_counts: dict[str, int] = {}
                for row in group:
                    label = str(row["class_label"])
                    class_counts[label] = class_counts.get(label, 0) + 1
                    sample_to_session[(threshold, str(row["sample_id"]))] = session_id
                session_to_samples[(threshold, session_id)] = samples
                session_rows.append({
                    "threshold_minutes": threshold,
                    "pack": pack,
                    "candidate_session_id": session_id,
                    "n_measurements": len(group),
                    "start_utc": min(str(row["pair_start_utc"]) for row in group),
                    "end_utc": max(str(row["pair_end_utc"]) for row in group),
                    "start_epoch_sec": min(float(row["pair_start_epoch_sec"]) for row in group),
                    "end_epoch_sec": max(float(row["pair_end_epoch_sec"]) for row in group),
                    "n_measurement_dates": len(dates),
                    "measurement_dates": ";".join(dates),
                    "crosses_filename_date_boundary": len(dates) > 1,
                    "class_counts_json": json.dumps(dict(sorted(class_counts.items())), ensure_ascii=False),
                    "all_six_classes_present": len(class_counts) == 6,
                })
    return session_rows, sample_to_session, session_to_samples


def build_chronology_gaps(interval_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for pack in sorted({str(row["pack"]) for row in interval_rows}):
        ordered = sorted(
            (row for row in interval_rows if str(row["pack"]) == pack),
            key=lambda row: (float(row["pair_start_epoch_sec"]), str(row["sample_id"])),
        )
        for previous, current in zip(ordered, ordered[1:]):
            gap = float(current["pair_start_epoch_sec"]) - float(previous["pair_end_epoch_sec"])
            output.append({
                "pack": pack,
                "previous_sample_id": previous["sample_id"],
                "current_sample_id": current["sample_id"],
                "previous_date": previous["measurement_date"],
                "current_date": current["measurement_date"],
                "filename_date_changed": str(previous["measurement_date"]) != str(current["measurement_date"]),
                "previous_pair_end_utc": previous["pair_end_utc"],
                "current_pair_start_utc": current["pair_start_utc"],
                "gap_sec": gap,
                "intervals_overlap": gap < 0,
            })
    return output


def build_fold_session_overlap(
    fold_df: pd.DataFrame,
    sample_to_session: dict[tuple[int, str], str],
    session_to_samples: dict[tuple[int, str], list[str]],
    thresholds_minutes: list[int],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for threshold in thresholds_minutes:
        for fold_id, fold in fold_df.groupby("fold_id", sort=True):
            packs = fold["pack"].astype(str).unique().tolist()
            if len(packs) != 1:
                raise ValueError(f"{fold_id}: fold contains multiple Packs: {packs}")
            pack = packs[0]
            split_by_sample = dict(zip(fold["sample_id"].astype(str), fold["split"].astype(str)))
            session_ids = sorted({
                sample_to_session[(threshold, sample_id)]
                for sample_id in split_by_sample
                if (threshold, sample_id) in sample_to_session
            })
            for session_id in session_ids:
                samples = session_to_samples[(threshold, session_id)]
                splits = [split_by_sample[sid] for sid in samples if sid in split_by_sample]
                n_train = sum(split == "TRAIN" for split in splits)
                n_test = sum(split == "TEST" for split in splits)
                output.append({
                    "threshold_minutes": threshold,
                    "fold_id": fold_id,
                    "pack": pack,
                    "candidate_session_id": session_id,
                    "n_session_measurements_in_fold": len(splits),
                    "n_train": n_train,
                    "n_test": n_test,
                    "session_mixed_across_train_test": n_train > 0 and n_test > 0,
                })
    return output


def build_embargo_summary(
    fold_df: pd.DataFrame,
    interval_by_sample: dict[str, dict[str, Any]],
    embargo_minutes: list[int],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for fold_id, fold in fold_df.groupby("fold_id", sort=True):
        packs = fold["pack"].astype(str).unique().tolist()
        if len(packs) != 1:
            raise ValueError(f"{fold_id}: fold contains multiple Packs: {packs}")
        pack = packs[0]
        train = fold[fold["split"].astype(str) == "TRAIN"]
        test = fold[fold["split"].astype(str) == "TEST"]
        test_intervals = [
            (float(interval_by_sample[sid]["pair_start_epoch_sec"]),
             float(interval_by_sample[sid]["pair_end_epoch_sec"]))
            for sid in test["sample_id"].astype(str)
            if sid in interval_by_sample
        ]
        if len(test_intervals) != len(test):
            raise ValueError(f"{fold_id}: missing measurement intervals for TEST rows")

        train_distances: list[tuple[str, str, float]] = []
        for row in train.itertuples(index=False):
            sid = str(row.sample_id)
            if sid not in interval_by_sample:
                raise ValueError(f"{fold_id}: missing interval for TRAIN sample {sid}")
            interval = interval_by_sample[sid]
            distance = nearest_interval_distance_seconds(
                float(interval["pair_start_epoch_sec"]),
                float(interval["pair_end_epoch_sec"]),
                test_intervals,
            )
            train_distances.append((sid, str(row.class_label), distance))

        for embargo in embargo_minutes:
            limit = embargo * 60.0
            removed = [(sid, label) for sid, label, distance in train_distances if distance <= limit]
            removed_ids = {sid for sid, _ in removed}
            retained = [(sid, label) for sid, label, _ in train_distances if sid not in removed_ids]
            class_labels = sorted(set(fold["class_label"].astype(str)))
            retained_counts = {label: sum(item_label == label for _, item_label in retained) for label in class_labels}
            removed_counts = {label: sum(item_label == label for _, item_label in removed) for label in class_labels}
            missing_classes = [label for label, count in retained_counts.items() if count == 0]
            distances = [distance for _, _, distance in train_distances]
            output.append({
                "embargo_minutes": embargo,
                "fold_id": fold_id,
                "pack": pack,
                "n_train_before": len(train_distances),
                "n_train_removed": len(removed),
                "n_train_after": len(retained),
                "n_test_unchanged": len(test),
                "removed_fraction": len(removed) / len(train_distances) if train_distances else 0.0,
                "min_train_to_test_interval_gap_sec": min(distances) if distances else None,
                "median_train_to_test_interval_gap_sec": float(np.median(distances)) if distances else None,
                "retained_train_class_counts_json": json.dumps(retained_counts, ensure_ascii=False),
                "removed_train_class_counts_json": json.dumps(removed_counts, ensure_ascii=False),
                "missing_train_classes_after_embargo": ";".join(missing_classes),
                "all_six_train_classes_remain": not missing_classes and len(class_labels) == 6,
            })
    return output


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit MOX acquisition intervals and date-fold session overlap.")
    parser.add_argument("--data-root", required=True, help="Local root containing Pack_1, Pack_2, Pack_3, Pack_4.")
    parser.add_argument("--manifest", default="reports/baseline/measurement_manifest.csv")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--out", default="reports/exp005_session_integrity")
    parser.add_argument("--timestamp-unit", choices=["auto", "s", "ms"], default="auto")
    parser.add_argument("--session-gaps-minutes", default="15,30,60")
    parser.add_argument("--embargo-minutes", default="30,60")
    args = parser.parse_args()
    try:
        session_thresholds = parse_minutes(args.session_gaps_minutes, "--session-gaps-minutes")
        embargo_thresholds = parse_minutes(args.embargo_minutes, "--embargo-minutes")
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    data_root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if not data_root.is_dir() or not manifest_path.is_file() or not folds_path.is_file():
        print("ERROR: data-root, manifest or folds path does not exist.", file=sys.stderr)
        return 2

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    folds = pd.read_csv(folds_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required_manifest = {
        "sample_id", "pack", "run_type", "class_label", "measurement_date",
        "file_A", "file_B", "primary_cv_eligible", "quality_flags",
    }
    required_folds = {"fold_id", "pack", "sample_id", "class_label", "split"}
    if missing := required_manifest - set(manifest.columns):
        print(f"ERROR: manifest missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    if missing := required_folds - set(folds.columns):
        print(f"ERROR: fold assignments missing columns: {sorted(missing)}", file=sys.stderr)
        return 2

    eligible = manifest[manifest["primary_cv_eligible"].str.lower() == "true"].copy()
    if eligible["sample_id"].duplicated().any():
        print("ERROR: duplicate sample_id in eligible manifest.", file=sys.stderr)
        return 2
    if set(eligible["sample_id"]) != set(folds["sample_id"]):
        missing = sorted(set(folds["sample_id"]) - set(eligible["sample_id"]))
        extra = sorted(set(eligible["sample_id"]) - set(folds["sample_id"]))
        print(
            f"ERROR: manifest/folds sample mismatch; missing_manifest={len(missing)}, missing_folds={len(extra)}",
            file=sys.stderr,
        )
        return 2

    intervals: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, row in enumerate(eligible.itertuples(index=False), start=1):
        print(f"[{index}/{len(eligible)}] {row.pack} {row.run_type} {row.measurement_date} {row.sample_id}")
        path_a = resolve_relative(data_root, row.file_A)
        path_b = resolve_relative(data_root, row.file_B)
        try:
            if not path_a.is_file() or not path_b.is_file():
                raise FileNotFoundError(f"A exists={path_a.is_file()}, B exists={path_b.is_file()}")
            meta_a = read_timestamp_metadata(path_a, args.timestamp_unit)
            meta_b = read_timestamp_metadata(path_b, args.timestamp_unit)
            start_a, end_a = meta_a["timestamp_start_epoch_sec"], meta_a["timestamp_end_epoch_sec"]
            start_b, end_b = meta_b["timestamp_start_epoch_sec"], meta_b["timestamp_end_epoch_sec"]
            pair_start = min(start_a, start_b)
            pair_end = max(end_a, end_b)
            overlap = max(0.0, min(end_a, end_b) - max(start_a, start_b))
            gap = max(0.0, max(start_a, start_b) - min(end_a, end_b))
            intervals.append({
                "sample_id": row.sample_id, "pack": row.pack, "run_type": row.run_type,
                "class_label": row.class_label, "measurement_date": row.measurement_date,
                "measurement_time": getattr(row, "measurement_time", ""),
                "quality_flags": row.quality_flags, "file_A": row.file_A, "file_B": row.file_B,
                "timestamp_unit_A": meta_a["timestamp_unit"], "timestamp_unit_B": meta_b["timestamp_unit"],
                "rows_A": meta_a["n_rows"], "rows_B": meta_b["n_rows"],
                "invalid_timestamps_A": meta_a["n_invalid_timestamps"],
                "invalid_timestamps_B": meta_b["n_invalid_timestamps"],
                "duplicate_timestamps_A": meta_a["n_duplicate_timestamps"],
                "duplicate_timestamps_B": meta_b["n_duplicate_timestamps"],
                "monotonic_timestamps_A": meta_a["timestamp_monotonic_non_decreasing"],
                "monotonic_timestamps_B": meta_b["timestamp_monotonic_non_decreasing"],
                "timestamp_start_A_epoch_sec": start_a, "timestamp_end_A_epoch_sec": end_a,
                "timestamp_start_B_epoch_sec": start_b, "timestamp_end_B_epoch_sec": end_b,
                "timestamp_start_A_utc": meta_a["timestamp_start_utc"],
                "timestamp_end_A_utc": meta_a["timestamp_end_utc"],
                "timestamp_start_B_utc": meta_b["timestamp_start_utc"],
                "timestamp_end_B_utc": meta_b["timestamp_end_utc"],
                "duration_A_sec": meta_a["duration_sec"], "duration_B_sec": meta_b["duration_sec"],
                "start_delta_A_minus_B_sec": start_a - start_b,
                "end_delta_A_minus_B_sec": end_a - end_b,
                "interval_overlap_sec": overlap, "interval_gap_sec": gap,
                "pair_start_epoch_sec": pair_start, "pair_end_epoch_sec": pair_end,
                "pair_start_utc": pd.to_datetime(pair_start, unit="s", utc=True).isoformat(),
                "pair_end_utc": pd.to_datetime(pair_end, unit="s", utc=True).isoformat(),
                "pair_duration_sec": pair_end - pair_start,
            })
        except Exception as exc:
            errors.append({
                "sample_id": row.sample_id, "pack": row.pack, "run_type": row.run_type,
                "file_A": row.file_A, "file_B": row.file_B,
                "error": f"{type(exc).__name__}: {exc}",
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "measurement_intervals.csv", intervals)
    write_csv(out_dir / "measurement_errors.csv", errors,
              ["sample_id", "pack", "run_type", "file_A", "file_B", "error"])

    expected = len(eligible)
    if errors or len(intervals) != expected:
        (out_dir / "report.md").write_text("\n".join([
            "# EXP-005 acquisition interval audit", "",
            f"- Eligible measurements: **{expected}**",
            f"- Intervals extracted: **{len(intervals)}**",
            f"- Errors: **{len(errors)}**", "",
            "The run is incomplete. Session/fold/embargo summaries were not generated because missing intervals could bias them.",
            "Inspect measurement_errors.csv and rerun after resolving local read/data issues.",
        ]), encoding="utf-8")
        print(f"INCOMPLETE: intervals={len(intervals)}/{expected}, errors={len(errors)}")
        return 2

    chronology = build_chronology_gaps(intervals)
    sessions, sample_to_session, session_to_samples = build_candidate_sessions(intervals, session_thresholds)
    interval_by_sample = {str(row["sample_id"]): row for row in intervals}
    overlaps = build_fold_session_overlap(folds, sample_to_session, session_to_samples, session_thresholds)
    embargo = build_embargo_summary(folds, interval_by_sample, embargo_thresholds)
    write_csv(out_dir / "chronology_gaps.csv", chronology)
    write_csv(out_dir / "candidate_sessions.csv", sessions)
    write_csv(out_dir / "fold_session_overlap.csv", overlaps)
    write_csv(out_dir / "embargo_summary.csv", embargo)

    lines = [
        "# EXP-005 acquisition interval and session integrity audit", "",
        f"- Eligible paired measurements: **{expected}**",
        f"- Successfully extracted A/B timestamp intervals: **{len(intervals)}**",
        f"- Errors: **{len(errors)}**",
        f"- Candidate session thresholds (minutes): **{', '.join(map(str, session_thresholds))}**",
        f"- Embargo thresholds (minutes): **{', '.join(map(str, embargo_thresholds))}**", "",
        "## Interpretation limits", "",
        "- Timestamp intervals come from raw CSV Timestamp columns; UTC is an absolute-time rendering of Unix timestamps.",
        "- Candidate sessions are groups formed by a time-gap threshold, not confirmed physical session identities.",
        "- A candidate session represented in both TRAIN and TEST shows that the date fold splits that operational time group; it does not alone prove leakage.",
        "- Embargo removes TRAIN measurements whose paired interval is within the stated time distance of any TEST interval. TEST remains unchanged.",
        "- Embargo is a sensitivity diagnostic, not a substitute for confirmed session-based validation.", "",
        "## Measurement interval quality", "",
        f"- A/B pairs with overlapping measurement intervals: **{sum(float(x['interval_overlap_sec']) > 0 for x in intervals)}**",
        f"- A/B pairs with disjoint intervals: **{sum(float(x['interval_gap_sec']) > 0 for x in intervals)}**",
        f"- Measurements with invalid timestamps on either side: **{sum(int(x['invalid_timestamps_A']) + int(x['invalid_timestamps_B']) > 0 for x in intervals)}**",
        f"- Measurements with non-monotonic Timestamp rows on either side: **{sum(not x['monotonic_timestamps_A'] or not x['monotonic_timestamps_B'] for x in intervals)}**", "",
        "## Candidate sessions", "",
        "| Gap threshold | Candidate groups | Groups crossing filename dates | Groups containing all six classes |",
        "|---:|---:|---:|---:|",
    ]
    session_df = pd.DataFrame(sessions)
    for threshold in session_thresholds:
        subset = session_df[session_df["threshold_minutes"] == threshold]
        lines.append(
            f"| {threshold} | {len(subset)} | "
            f"{int(subset['crosses_filename_date_boundary'].astype(bool).sum())} | "
            f"{int(subset['all_six_classes_present'].astype(bool).sum())} |"
        )
    lines += [
        "", "## Date-fold / candidate-session overlap", "",
        f"- Fold-session rows with one candidate session represented in both TRAIN and TEST: **{sum(bool(x['session_mixed_across_train_test']) for x in overlaps)}**",
        "", "See fold_session_overlap.csv. Candidate grouping thresholds are not physical session labels.", "",
        "## Embargo sensitivity", "",
        "| Embargo | Fold rows | Folds retaining all six TRAIN classes | Total TRAIN rows removed |",
        "|---:|---:|---:|---:|",
    ]
    embargo_df = pd.DataFrame(embargo)
    for threshold in embargo_thresholds:
        subset = embargo_df[embargo_df["embargo_minutes"] == threshold]
        lines.append(
            f"| {threshold} | {len(subset)} | "
            f"{int(subset['all_six_train_classes_remain'].astype(bool).sum())} | "
            f"{int(subset['n_train_removed'].sum())} |"
        )
    lines += [
        "", "Embargo does not train or score a model. It reports whether a time buffer can be applied without removing an entire TRAIN class.", "",
        "## Files", "",
        "- measurement_intervals.csv — one row per pair, actual A/B measurement intervals and timing quality.",
        "- chronology_gaps.csv — gap between consecutive paired intervals.",
        "- candidate_sessions.csv — operational time-gap groups for each threshold.",
        "- fold_session_overlap.csv — whether each candidate group is split across TRAIN and TEST.",
        "- embargo_summary.csv — per-fold TRAIN removals and class coverage for each embargo.",
        "- measurement_errors.csv — input read/validation errors.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Finished: intervals={len(intervals)}, errors={len(errors)}")
    print(f"Candidate sessions: {len(sessions)}")
    print(f"Fold/session rows: {len(overlaps)}")
    print(f"Embargo rows: {len(embargo)}")
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
