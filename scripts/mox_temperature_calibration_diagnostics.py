#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leakage-safe diagnostics for mapping one MOX sensor's temperature to the paired sensor scale.

The calibration uses paired, unlabeled TRAIN measurements only. Each acquisition
date is held out in turn; no held-out A/B temperatures are used to fit a mapping.
This script is diagnostic and does not modify production preprocessing/features.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import GRID_MAX_C, GRID_MIN_C, read_measurement_csv  # noqa: E402

SMOOTH_WINDOW = 11
DIRECTION_THRESHOLD_C = 0.05
MAX_TRAIN_POINTS_PER_SEGMENT = 100
MIN_DIRECTION_POINTS = 200
VARIANTS = ("identity", "affine_all", "affine_direction", "isotonic_direction")


def resolve(root: Path, rel: str) -> Path:
    return root.joinpath(*PurePosixPath(str(rel).replace("\\", "/")).parts)


def groups_by_key(frame: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    out: dict[tuple[str, str], pd.DataFrame] = {}
    for (label, cycle), group in frame.groupby(
        ["_segment_label", "_cycle"], sort=False, dropna=False
    ):
        key = ("" if pd.isna(label) else str(label),
               "" if pd.isna(cycle) else str(cycle))
        out[key] = group.reset_index(drop=True)
    return out


def timestamp_seconds(frame: pd.DataFrame) -> np.ndarray:
    values = pd.to_numeric(frame["Timestamp"], errors="coerce").to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    scale = 0.001 if finite.size and np.nanmedian(np.abs(finite)) > 1e11 else 1.0
    return values * scale


def align_one_to_one(a: pd.DataFrame, b: pd.DataFrame, tolerance: float):
    """Greedy chronological 1:1 alignment; each row can be used once."""
    ta, tb = timestamp_seconds(a), timestamp_seconds(b)
    ia: list[int] = []
    ib: list[int] = []
    deltas: list[float] = []
    i = j = 0
    while i < len(ta) and j < len(tb):
        delta = float(ta[i] - tb[j])
        if abs(delta) <= tolerance:
            ia.append(i)
            ib.append(j)
            deltas.append(abs(delta))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return np.asarray(ia, dtype=int), np.asarray(ib, dtype=int), np.asarray(deltas)


def smooth(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rolling(
        SMOOTH_WINDOW, center=True, min_periods=1
    ).median().to_numpy(dtype=float)


def direction_codes(values: np.ndarray) -> np.ndarray:
    """Assign each row to heating (+1), cooling (-1), or neutral (0)."""
    smoothed = smooth(values)
    delta = np.diff(smoothed)
    codes = np.zeros(len(values), dtype=np.int8)
    if len(delta):
        codes[:-1] = np.where(
            delta > DIRECTION_THRESHOLD_C, 1,
            np.where(delta < -DIRECTION_THRESHOLD_C, -1, 0)
        )
        codes[-1] = codes[-2]
    return codes


def fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 2 or np.ptp(x) < 1e-8:
        return 1.0, float(np.median(y - x)) if len(x) else 0.0
    slope, intercept = np.polyfit(x, y, deg=1)
    if not np.isfinite(slope) or not np.isfinite(intercept):
        raise ValueError("Non-finite affine calibration parameters.")
    return float(slope), float(intercept)


def make_isotonic(x: np.ndarray, y: np.ndarray):
    if len(x) < 2 or np.unique(x).size < 2:
        return None
    model = IsotonicRegression(increasing=True, out_of_bounds="clip")
    model.fit(x, y)
    return model


def sample_training_points(
    segment: dict[str, np.ndarray], source_key: str, target_key: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = segment[source_key]
    target = segment[target_key]
    codes = direction_codes(source)
    valid = (
        np.isfinite(source) & np.isfinite(target)
        & (source >= GRID_MIN_C) & (source <= GRID_MAX_C)
        & (target >= GRID_MIN_C) & (target <= GRID_MAX_C)
    )
    idx = np.flatnonzero(valid)
    if not idx.size:
        return np.array([]), np.array([]), np.array([], dtype=np.int8)
    if len(idx) > MAX_TRAIN_POINTS_PER_SEGMENT:
        take = np.linspace(
            0, len(idx) - 1, MAX_TRAIN_POINTS_PER_SEGMENT, dtype=int
        )
        idx = idx[take]
    return source[idx], target[idx], codes[idx]


def fit_mapping(
    train_samples: list[dict[str, Any]], source_key: str, target_key: str
) -> dict[str, Any]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    for sample in train_samples:
        for segment in sample["segments"]:
            x, y, code = sample_training_points(segment, source_key, target_key)
            if len(x):
                xs.append(x)
                ys.append(y)
                cs.append(code)
    if not xs:
        raise ValueError("No valid paired training temperatures in canonical range.")

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    c_all = np.concatenate(cs)
    global_affine = fit_affine(x_all, y_all)
    global_isotonic = make_isotonic(x_all, y_all)

    affine_by_direction: dict[int, tuple[float, float]] = {}
    isotonic_by_direction: dict[int, Any] = {}
    for code in (-1, 1):
        mask = c_all == code
        if int(mask.sum()) >= MIN_DIRECTION_POINTS:
            affine_by_direction[code] = fit_affine(x_all[mask], y_all[mask])
            model = make_isotonic(x_all[mask], y_all[mask])
            if model is not None:
                isotonic_by_direction[code] = model

    return {
        "affine_all": global_affine,
        "isotonic_all": global_isotonic,
        "affine_direction": affine_by_direction,
        "isotonic_direction": isotonic_by_direction,
        "train_pairs": len(train_samples),
        "train_points": int(len(x_all)),
        "train_heating_points": int(np.sum(c_all == 1)),
        "train_cooling_points": int(np.sum(c_all == -1)),
    }


def apply_mapping(
    source: np.ndarray, variant: str, fitted: dict[str, Any]
) -> np.ndarray:
    if variant == "identity":
        return source.copy()
    if variant == "affine_all":
        slope, intercept = fitted["affine_all"]
        return slope * source + intercept

    codes = direction_codes(source)
    if variant == "affine_direction":
        global_slope, global_intercept = fitted["affine_all"]
        output = global_slope * source + global_intercept
        for code, (slope, intercept) in fitted["affine_direction"].items():
            mask = codes == code
            output[mask] = slope * source[mask] + intercept
        return output

    if variant == "isotonic_direction":
        global_model = fitted["isotonic_all"]
        if global_model is None:
            return source.copy()
        output = np.asarray(global_model.predict(source), dtype=float)
        for code, model in fitted["isotonic_direction"].items():
            mask = codes == code
            if np.any(mask):
                output[mask] = model.predict(source[mask])
        return output

    raise ValueError(f"Unknown calibration variant: {variant}")


def longest_direction_run(values: np.ndarray, direction: str):
    smoothed = smooth(values)
    delta = np.diff(smoothed)
    mask = (
        delta > DIRECTION_THRESHOLD_C if direction == "heating"
        else delta < -DIRECTION_THRESHOLD_C
    )
    idx = np.flatnonzero(mask)
    if not idx.size:
        return None
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    runs = np.split(idx, breaks)
    best = max(runs, key=len)
    # A delta at i spans samples i and i+1.
    return int(best[0]), int(best[-1] + 2)


def selected_overlap(
    source: np.ndarray,
    mapped_source: np.ndarray,
    target: np.ndarray,
    direction: str,
) -> tuple[float, float, int]:
    """Compare fixed source/target direction windows after temperature mapping.

    Crucially, the source window is selected from the ORIGINAL source trace.
    The mapping must not alter time-window selection; otherwise a nonlinear
    mapping with flat sections can manufacture artificial run-boundary changes.
    """
    run_s = longest_direction_run(source, direction)
    run_t = longest_direction_run(target, direction)
    if run_s is None or run_t is None:
        return 0.0, 0.0, 0
    s0, s1 = run_s
    t0, t1 = run_t
    inter_rows = max(0, min(s1, t1) - max(s0, t0))
    union_rows = max(s1, t1) - min(s0, t0)
    temporal_iou = 100.0 * inter_rows / union_rows if union_rows else 0.0

    # Compare mapped source temperatures with target temperatures in the same
    # source/target windows selected before applying any calibration.
    xs, xt = mapped_source[s0:s1], target[t0:t1]
    lo = max(float(np.min(xs)), float(np.min(xt)), GRID_MIN_C)
    hi = min(float(np.max(xs)), float(np.max(xt)), GRID_MAX_C)
    grid_overlap = 100.0 * max(0.0, hi - lo) / (GRID_MAX_C - GRID_MIN_C)
    return temporal_iou, grid_overlap, int(inter_rows)

def evaluate_segment(
    sample: dict[str, Any],
    segment_index: int,
    segment: dict[str, np.ndarray],
    source_key: str,
    target_key: str,
    direction_name: str,
    fold_id: str,
    fitted: dict[str, Any],
) -> list[dict[str, Any]]:
    source = segment[source_key]
    target = segment[target_key]
    valid = (
        np.isfinite(source) & np.isfinite(target)
        & (source >= GRID_MIN_C) & (source <= GRID_MAX_C)
        & (target >= GRID_MIN_C) & (target <= GRID_MAX_C)
    )
    if int(valid.sum()) < 4:
        return []

    raw_mae = float(np.mean(np.abs(source[valid] - target[valid])))
    records: list[dict[str, Any]] = []
    for variant in VARIANTS:
        mapped = apply_mapping(source, variant, fitted)
        errors = mapped[valid] - target[valid]
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        bias = float(np.mean(errors))
        if np.std(mapped[valid]) > 1e-9 and np.std(target[valid]) > 1e-9:
            corr = float(np.corrcoef(mapped[valid], target[valid])[0, 1])
        else:
            corr = np.nan
        temporal_iou, grid_overlap, inter_rows = selected_overlap(
            source, mapped, target, direction_name
        )
        records.append({
            "fold_id": fold_id,
            "pack": sample["pack"],
            "test_date": sample["measurement_date"],
            "sample_id": sample["sample_id"],
            "segment_index": segment_index,
            "segment_label": sample["segment_labels"][segment_index],
            "transfer_direction": direction_name,
            "variant": variant,
            "aligned_rows": int(len(source)),
            "valid_temperature_rows": int(valid.sum()),
            "train_pairs": int(fitted["train_pairs"]),
            "train_points": int(fitted["train_points"]),
            "temperature_mae_C": mae,
            "temperature_rmse_C": rmse,
            "temperature_bias_C": bias,
            "temperature_correlation": corr,
            "raw_identity_mae_C": raw_mae,
            "mae_improvement_pct": (
                100.0 * (raw_mae - mae) / raw_mae if raw_mae > 1e-9 else 0.0
            ),
            "mapped_source_in_grid_pct": 100.0 * float(np.mean(
                (mapped >= GRID_MIN_C) & (mapped <= GRID_MAX_C)
            )),
            "target_in_grid_pct": 100.0 * float(np.mean(
                (target >= GRID_MIN_C) & (target <= GRID_MAX_C)
            )),
            "selected_temporal_iou_pct": temporal_iou,
            "selected_range_overlap_grid_pct": grid_overlap,
            "selected_temporal_overlap_rows": inter_rows,
        })
    return records


def load_sample(root: Path, row: pd.Series, tolerance: float) -> dict[str, Any]:
    path_a = resolve(root, str(row["file_A"]))
    path_b = resolve(root, str(row["file_B"]))
    if not path_a.is_file() or not path_b.is_file():
        raise FileNotFoundError(
            f"Missing paired files: A={path_a.is_file()}, B={path_b.is_file()}"
        )
    fa, fb = read_measurement_csv(path_a), read_measurement_csv(path_b)
    ga, gb = groups_by_key(fa), groups_by_key(fb)
    if set(ga) != set(gb) or list(ga) != list(gb):
        raise ValueError(
            f"Segment keys/order differ: A={list(ga)}, B={list(gb)}"
        )

    segments: list[dict[str, np.ndarray]] = []
    segment_labels: list[str] = []
    for key in ga:
        a, b = ga[key], gb[key]
        ia, ib, _ = align_one_to_one(a, b, tolerance)
        if len(ia) < 4:
            raise ValueError(
                f"Segment {key}: only {len(ia)} aligned rows within {tolerance:.3f}s"
            )
        ta = a["T_mean"].to_numpy(dtype=float)[ia]
        tb = b["T_mean"].to_numpy(dtype=float)[ib]
        segments.append({"A": ta.astype(np.float32), "B": tb.astype(np.float32)})
        segment_labels.append(f"{key[0]} [Cycle {key[1]}]")

    return {
        "sample_id": str(row["sample_id"]),
        "pack": str(row["pack"]),
        "measurement_date": str(row["measurement_date"]),
        "segments": segments,
        "segment_labels": segment_labels,
    }


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "pack", "transfer_direction", "variant", "segments",
        "median_temperature_mae_C", "median_temperature_rmse_C",
        "median_temperature_bias_C", "median_temperature_correlation",
        "median_mae_improvement_pct", "median_selected_temporal_iou_pct",
        "median_selected_range_overlap_grid_pct", "zero_temporal_overlap_pct",
        "median_mapped_source_in_grid_pct", "median_target_in_grid_pct",
    ]
    if detail.empty:
        return pd.DataFrame(columns=columns)
    grouped = detail.groupby(
        ["pack", "transfer_direction", "variant"], as_index=False
    ).agg(
        segments=("sample_id", "size"),
        median_temperature_mae_C=("temperature_mae_C", "median"),
        median_temperature_rmse_C=("temperature_rmse_C", "median"),
        median_temperature_bias_C=("temperature_bias_C", "median"),
        median_temperature_correlation=("temperature_correlation", "median"),
        median_mae_improvement_pct=("mae_improvement_pct", "median"),
        median_selected_temporal_iou_pct=("selected_temporal_iou_pct", "median"),
        median_selected_range_overlap_grid_pct=("selected_range_overlap_grid_pct", "median"),
        median_mapped_source_in_grid_pct=("mapped_source_in_grid_pct", "median"),
        median_target_in_grid_pct=("target_in_grid_pct", "median"),
    )
    zeros = detail.assign(
        zero=(detail["selected_temporal_iou_pct"] <= 0).astype(float)
    ).groupby(["pack", "transfer_direction", "variant"])["zero"].mean()
    grouped["zero_temporal_overlap_pct"] = [
        100.0 * float(zeros.loc[(r.pack, r.transfer_direction, r.variant)])
        for r in grouped.itertuples(index=False)
    ]
    return grouped[columns].sort_values(
        ["pack", "transfer_direction", "variant"]
    ).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Date-blocked paired temperature calibration diagnostics."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--manifest", default="reports/baseline/measurement_manifest.csv"
    )
    parser.add_argument(
        "--folds", default="reports/baseline/fold_assignments.csv"
    )
    parser.add_argument(
        "--out", default="reports/temperature_calibration"
    )
    parser.add_argument(
        "--max-samples-per-pack", type=int, default=0,
        help="0 means all CV-eligible samples; otherwise evenly sample this many per Pack."
    )
    parser.add_argument("--max-time-delta-sec", type=float, default=1.0)
    args = parser.parse_args()

    root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    for path in (root, manifest_path, folds_path):
        if not path.exists():
            print(f"ERROR: required path not found: {path}", file=sys.stderr)
            return 2
    if args.max_time_delta_sec <= 0 or args.max_samples_per_pack < 0:
        print("ERROR: invalid time tolerance or sample limit.", file=sys.stderr)
        return 2

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig", low_memory=False)
    folds = pd.read_csv(folds_path, encoding="utf-8-sig", low_memory=False)
    required = {
        "sample_id", "pack", "measurement_date", "file_A", "file_B",
        "primary_cv_eligible",
    }
    missing = required - set(manifest.columns)
    if missing:
        print(f"ERROR: manifest missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    fold_required = {"sample_id", "pack", "test_date", "split"}
    missing_folds = fold_required - set(folds.columns)
    if missing_folds:
        print(f"ERROR: folds missing columns: {sorted(missing_folds)}", file=sys.stderr)
        return 2

    fold_ids = set(folds["sample_id"].astype(str))
    manifest = manifest[
        manifest["primary_cv_eligible"].astype(str).str.lower().eq("true")
        & manifest["sample_id"].astype(str).isin(fold_ids)
    ].copy()
    manifest = manifest.sort_values(
        ["pack", "measurement_date", "sample_id"]
    ).drop_duplicates("sample_id")
    if manifest.empty:
        print("ERROR: no manifest rows overlap the baseline folds.", file=sys.stderr)
        return 2

    if args.max_samples_per_pack:
        selected = []
        for pack, part in manifest.groupby("pack", sort=True):
            count = min(args.max_samples_per_pack, len(part))
            idx = np.linspace(0, len(part) - 1, count, dtype=int)
            selected.append(part.iloc[idx])
        manifest = pd.concat(selected, ignore_index=True)

    date_counts = manifest.groupby("pack")["measurement_date"].nunique()
    if (date_counts < 2).any():
        print(
            "ERROR: each sampled Pack needs at least two acquisition dates; "
            f"found {date_counts.to_dict()}",
            file=sys.stderr,
        )
        return 2

    samples: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    rows = list(manifest.to_dict("records"))
    for index, record in enumerate(rows, start=1):
        sid = str(record["sample_id"])
        try:
            samples[sid] = load_sample(
                root, pd.Series(record), args.max_time_delta_sec
            )
        except Exception as exc:
            errors.append({
                "sample_id": sid,
                "pack": str(record["pack"]),
                "stage": "load",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if index % 50 == 0 or index == len(rows):
            print(f"Loaded {index}/{len(rows)} paired measurements")

    detail_rows: list[dict[str, Any]] = []
    for pack in sorted(manifest["pack"].astype(str).unique()):
        pack_meta = manifest[manifest["pack"].astype(str) == pack]
        pack_samples = [
            samples[sid] for sid in pack_meta["sample_id"].astype(str)
            if sid in samples
        ]
        dates = sorted(pack_meta["measurement_date"].astype(str).unique())
        for test_date in dates:
            train_samples = [
                s for s in pack_samples if s["measurement_date"] != test_date
            ]
            test_samples = [
                s for s in pack_samples if s["measurement_date"] == test_date
            ]
            if not train_samples or not test_samples:
                continue
            fold_id = f"{pack}_leave_date_{test_date}"
            for source_key, target_key, direction_name in (
                ("A", "B", "A_to_B"), ("B", "A", "B_to_A")
            ):
                try:
                    fitted = fit_mapping(train_samples, source_key, target_key)
                    for sample in test_samples:
                        for segment_index, segment in enumerate(sample["segments"]):
                            detail_rows.extend(evaluate_segment(
                                sample, segment_index, segment,
                                source_key, target_key, direction_name,
                                fold_id, fitted,
                            ))
                except Exception as exc:
                    errors.append({
                        "sample_id": f"{pack}/{test_date}/{direction_name}",
                        "pack": pack,
                        "stage": "fit_or_evaluate_fold",
                        "error": f"{type(exc).__name__}: {exc}",
                    })

    detail_columns = [
        "fold_id", "pack", "test_date", "sample_id", "segment_index",
        "segment_label", "transfer_direction", "variant", "aligned_rows",
        "valid_temperature_rows", "train_pairs", "train_points",
        "temperature_mae_C", "temperature_rmse_C", "temperature_bias_C",
        "temperature_correlation", "raw_identity_mae_C", "mae_improvement_pct",
        "mapped_source_in_grid_pct", "target_in_grid_pct",
        "selected_temporal_iou_pct", "selected_range_overlap_grid_pct",
        "selected_temporal_overlap_rows",
    ]
    out.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(detail_rows, columns=detail_columns)
    summary = summarize(detail)
    error_frame = pd.DataFrame(
        errors, columns=["sample_id", "pack", "stage", "error"]
    )
    detail.to_csv(
        out / "temperature_calibration_by_segment.csv",
        index=False, encoding="utf-8-sig"
    )
    summary.to_csv(
        out / "temperature_calibration_summary.csv",
        index=False, encoding="utf-8-sig"
    )
    error_frame.to_csv(
        out / "temperature_calibration_errors.csv",
        index=False, encoding="utf-8-sig"
    )

    report = [
        "# Paired temperature calibration diagnostics",
        "",
        f"- Selected measurements: **{len(manifest)}**",
        f"- Successfully loaded measurements: **{len(samples)}**",
        f"- Segment/variant result rows: **{len(detail)}**",
        f"- Errors: **{len(error_frame)}**",
        f"- Timestamp tolerance: **{args.max_time_delta_sec:.3f} sec**",
        f"- Direction smoothing: median window **{SMOOTH_WINDOW} rows**",
        f"- Direction threshold: **{DIRECTION_THRESHOLD_C:.3f} °C/sample**",
        "",
        "## Protocol and leakage control",
        "",
        "Each acquisition date is held out in turn within its Pack. The mapping is fitted",
        "only on paired, unlabeled measurements from the other dates. Held-out A/B",
        "temperatures are used only for evaluation. Calibration is fitted separately",
        "for A→B and B→A. No analyte labels are used by the calibration.",
        "",
        "The tested mappings are identity, global affine, direction-specific affine,",
        "and direction-specific monotone isotonic regression. At inference, a mapping",
        "uses only the source sensor's temperature trace and the calibration learned",
        "from TRAIN pairs. This is a diagnostic assumption; confirm that paired",
        "unlabeled calibration data are permitted by the organizers before deployment.",
        "",
        "## Summary",
        "",
        "| Pack | Direction | Variant | Segments | Median MAE °C | MAE improvement % | Median temporal IoU % | Median range overlap % | Zero temporal overlap % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        report.append(
            f"| {row.pack} | {row.transfer_direction} | {row.variant} | "
            f"{row.segments} | {row.median_temperature_mae_C:.3f} | "
            f"{row.median_mae_improvement_pct:.2f} | "
            f"{row.median_selected_temporal_iou_pct:.2f} | "
            f"{row.median_selected_range_overlap_grid_pct:.2f} | "
            f"{row.zero_temporal_overlap_pct:.2f} |"
        )
    report += [
        "",
        "## Interpretation cautions",
        "",
        "- These are temperature-alignment diagnostics, not classification scores.",
        "- Heating/cooling time windows are selected from the original source and target traces before calibration; mapping changes temperature values/range metrics but cannot change the selected time indices.",
        "- Results are summarized over held-out measurement segments; samples from the",
        "  same acquisition date never appear on both sides of a fold.",
        "- The calibration uses paired A/B temperature traces from TRAIN measurements.",
        "  It is not a valid single-sensor-only protocol if such paired calibration",
        "  records are unavailable or disallowed.",
        "- No production preprocessing or feature cache is modified.",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(
        f"Finished: measurements={len(manifest)}, loaded={len(samples)}, "
        f"result_rows={len(detail)}, errors={len(error_frame)}"
    )
    print(f"Reports: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
