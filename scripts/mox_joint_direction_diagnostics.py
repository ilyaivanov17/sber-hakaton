#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose paired A/B temperature-direction run selection without changing features."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import GRID_MAX_C, GRID_MIN_C, _extract_direction, read_measurement_csv  # noqa: E402

VARIANTS = (
    # Paired selection: temperature direction is derived from the mean of A and B.
    ("mean_raw_t020", 1, 0.20, "mean"),
    ("mean_med5_t020", 5, 0.20, "mean"),
    ("mean_med11_t020", 11, 0.20, "mean"),
    ("mean_med11_t005", 11, 0.05, "mean"),
    # Strictly common direction: both sensors must move in the same direction.
    ("both_med11_t005", 11, 0.05, "both"),
    # Deployable diagnostic: each sensor selects its own run from its own temperature only.
    ("ind_raw_t020", 1, 0.20, "independent"),
    ("ind_med5_t020", 5, 0.20, "independent"),
    ("ind_med11_t020", 11, 0.20, "independent"),
    ("ind_med11_t005", 11, 0.05, "independent"),
    # Longer robust windows test whether independent per-sensor trends become stable.
    ("ind_med21_t005", 21, 0.05, "independent"),
    ("ind_med41_t005", 41, 0.05, "independent"),
    ("ind_med81_t005", 81, 0.05, "independent"),
    # Independent selector chooses the run with the largest temperature excursion,
    # rather than the run with the most rows.
    ("ind_span_med11_t020", 11, 0.20, "independent_span"),
    ("ind_span_med11_t005", 11, 0.05, "independent_span"),
    ("ind_span_med21_t005", 21, 0.05, "independent_span"),
)


def resolve(root: Path, rel: str) -> Path:
    return root.joinpath(*PurePosixPath(str(rel).replace("\\", "/")).parts)


def groups_by_key(frame: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    out = {}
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
    """Greedy chronological 1:1 match; each source row is used at most once."""
    ta, tb = timestamp_seconds(a), timestamp_seconds(b)
    ia, ib, dt = [], [], []
    i = j = 0
    while i < len(ta) and j < len(tb):
        delta = float(ta[i] - tb[j])
        if abs(delta) <= tolerance:
            ia.append(i); ib.append(j); dt.append(abs(delta))
            i += 1; j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return np.asarray(ia, int), np.asarray(ib, int), np.asarray(dt, float)


def longest_run(mask: np.ndarray):
    """Return row interval [start, stop) for the longest contiguous true diff run."""
    idx = np.flatnonzero(mask)
    if not idx.size:
        return None
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    best = max(np.split(idx, breaks), key=len)
    # A true diff at i spans rows i and i+1.
    return int(best[0]), int(best[-1] + 2)


def max_span_run(mask: np.ndarray, temperature: np.ndarray):
    """Choose the monotonic run with the largest endpoint temperature excursion.

    Ties are resolved by longer duration in rows. A run must contain at least
    three samples; singleton/noisy changes are not treated as a thermal sweep.
    """
    idx = np.flatnonzero(mask)
    if not idx.size:
        return None
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    runs = [run for run in np.split(idx, breaks) if len(run) >= 2]
    if not runs:
        return None

    def score(run: np.ndarray):
        start, stop = int(run[0]), int(run[-1] + 2)
        span = abs(float(temperature[stop - 1] - temperature[start]))
        return span, len(run)

    best = max(runs, key=score)
    return int(best[0]), int(best[-1] + 2)


def current_range(frame: pd.DataFrame, direction: str):
    try:
        selected = _extract_direction(frame, direction)
        t = selected["T_mean"].to_numpy(dtype=float)
        return len(selected), float(np.min(t)), float(np.max(t))
    except Exception:
        return 0, np.nan, np.nan


def clip_coverage(lo: float, hi: float) -> float:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0
    return 100.0 * max(0.0, min(hi, GRID_MAX_C) - max(lo, GRID_MIN_C)) / (GRID_MAX_C - GRID_MIN_C)


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    return pd.Series(values).rolling(window, center=True, min_periods=1).median().to_numpy()


def choose_run(a: np.ndarray, b: np.ndarray, direction: str,
               window: int, threshold: float, mode: str):
    """Select a paired common run or independent runs for A and B."""
    sa, sb = smooth(a, window), smooth(b, window)
    da, db = np.diff(sa), np.diff(sb)

    if mode == "mean":
        derivative = np.diff((sa + sb) / 2.0)
        mask = derivative > threshold if direction == "heating" else derivative < -threshold
        return longest_run(mask), sa, sb

    if mode == "both":
        mask = ((da > threshold) & (db > threshold)) if direction == "heating" else (
            (da < -threshold) & (db < -threshold)
        )
        return longest_run(mask), sa, sb

    if mode in ("independent", "independent_span"):
        if direction == "heating":
            mask_a, mask_b = da > threshold, db > threshold
        else:
            mask_a, mask_b = da < -threshold, db < -threshold
        selector = longest_run if mode == "independent" else max_span_run
        if mode == "independent":
            run_a, run_b = selector(mask_a), selector(mask_b)
        else:
            run_a = selector(mask_a, sa)
            run_b = selector(mask_b, sb)
        return (run_a, run_b), sa, sb

    raise ValueError(f"Unknown mode: {mode}")


def inspect_segment(sample_id: str, pack: str, segment_index: int,
                    key: tuple[str, str], fa: pd.DataFrame, fb: pd.DataFrame,
                    tolerance: float) -> list[dict[str, Any]]:
    ia, ib, dt = align_one_to_one(fa, fb, tolerance)
    if len(ia) < 4:
        raise ValueError(f"{key}: only {len(ia)} aligned rows within {tolerance:.3f}s")

    ta = fa["T_mean"].to_numpy(dtype=float)[ia]
    tb = fb["T_mean"].to_numpy(dtype=float)[ib]
    times = (timestamp_seconds(fa)[ia] + timestamp_seconds(fb)[ib]) / 2.0
    common = {
        "sample_id": sample_id, "pack": pack, "segment_index": segment_index,
        "segment_label": key[0], "cycle": key[1],
        "aligned_rows": int(len(ia)),
        "alignment_coverage_pct": 100.0 * len(ia) / max(1, min(len(fa), len(fb))),
        "timestamp_delta_p50_sec": float(np.quantile(dt, .50)),
        "timestamp_delta_p95_sec": float(np.quantile(dt, .95)),
        "timestamp_delta_max_sec": float(np.max(dt)),
    }
    records = []
    for direction in ("cooling", "heating"):
        ca, cb = current_range(fa, direction), current_range(fb, direction)
        for variant, window, threshold, mode in VARIANTS:
            run, sa, sb = choose_run(ta, tb, direction, window, threshold, mode)
            rec = {
                **common, "direction": direction, "variant": variant,
                "smoothing_window_rows": window, "threshold_C_per_sample": threshold,
                "selection_mode": mode,
                "current_rows_A": ca[0], "current_min_A_C": ca[1], "current_max_A_C": ca[2],
                "current_rows_B": cb[0], "current_min_B_C": cb[1], "current_max_B_C": cb[2],
            }

            # For paired modes, both sensors use one shared time interval. For the
            # independent mode, A and B choose their intervals using only their own
            # temperature trace; overlap is then measured after selection.
            if mode in ("independent", "independent_span"):
                run_a, run_b = run
            else:
                run_a = run_b = run

            if run_a is None or run_b is None:
                rec.update({
                    "joint_run_rows": 0, "joint_run_duration_sec": 0.0,
                    "selected_run_rows_A": 0, "selected_run_rows_B": 0,
                    "selected_run_duration_sec_A": 0.0, "selected_run_duration_sec_B": 0.0,
                    "selected_start_time_A_sec": np.nan, "selected_end_time_A_sec": np.nan,
                    "selected_start_time_B_sec": np.nan, "selected_end_time_B_sec": np.nan,
                    "joint_min_A_C": np.nan, "joint_max_A_C": np.nan,
                    "joint_min_B_C": np.nan, "joint_max_B_C": np.nan,
                    "joint_coverage_A_pct": 0.0, "joint_coverage_B_pct": 0.0,
                    "joint_overlap_C": 0.0, "joint_overlap_grid_pct": 0.0,
                    "direction_agreement_pct": np.nan,
                    "temporal_overlap_rows": 0,
                })
            else:
                start_a, stop_a = run_a
                start_b, stop_b = run_b
                xa = ta[start_a:stop_a]
                xb = tb[start_b:stop_b]
                lo_a, hi_a = float(np.min(xa)), float(np.max(xa))
                lo_b, hi_b = float(np.min(xb)), float(np.max(xb))
                overlap = max(0.0, min(hi_a, hi_b, GRID_MAX_C) - max(lo_a, lo_b, GRID_MIN_C))

                rows_a, rows_b = stop_a - start_a, stop_b - start_b
                duration_a = float(times[stop_a - 1] - times[start_a])
                duration_b = float(times[stop_b - 1] - times[start_b])

                common_start = max(start_a, start_b)
                common_stop = min(stop_a, stop_b)
                temporal_rows = max(0, common_stop - common_start)
                if temporal_rows >= 2:
                    da_common = np.diff(sa[common_start:common_stop])
                    db_common = np.diff(sb[common_start:common_stop])
                    if direction == "heating":
                        agree = np.mean((da_common > 0) & (db_common > 0))
                    else:
                        agree = np.mean((da_common < 0) & (db_common < 0))
                else:
                    agree = np.nan

                rec.update({
                    "joint_run_rows": int(min(rows_a, rows_b)),
                    "joint_run_duration_sec": float(min(duration_a, duration_b)),
                    "selected_run_rows_A": int(rows_a),
                    "selected_run_rows_B": int(rows_b),
                    "selected_run_duration_sec_A": duration_a,
                    "selected_run_duration_sec_B": duration_b,
                    "selected_start_time_A_sec": float(times[start_a]),
                    "selected_end_time_A_sec": float(times[stop_a - 1]),
                    "selected_start_time_B_sec": float(times[start_b]),
                    "selected_end_time_B_sec": float(times[stop_b - 1]),
                    "joint_min_A_C": lo_a, "joint_max_A_C": hi_a,
                    "joint_min_B_C": lo_b, "joint_max_B_C": hi_b,
                    "joint_coverage_A_pct": clip_coverage(lo_a, hi_a),
                    "joint_coverage_B_pct": clip_coverage(lo_b, hi_b),
                    "joint_overlap_C": overlap,
                    "joint_overlap_grid_pct": 100.0 * overlap / (GRID_MAX_C - GRID_MIN_C),
                    "direction_agreement_pct": 100.0 * agree if np.isfinite(agree) else np.nan,
                    "temporal_overlap_rows": temporal_rows,
                })
            records.append(rec)
    return records


def main() -> int:
    p = argparse.ArgumentParser(description="Compare independent and paired time-aligned direction runs.")
    p.add_argument("--data-root", required=True, help="Folder containing Pack_1, Pack_2, ...")
    p.add_argument("--manifest", default="reports/baseline/measurement_manifest.csv")
    p.add_argument("--out", default="reports/joint_direction_diagnostics")
    p.add_argument("--controls-per-pack", type=int, default=12)
    p.add_argument("--max-pack4", type=int, default=0, help="0 means all eligible Pack_4 pairs.")
    p.add_argument("--max-time-delta-sec", type=float, default=1.0)
    args = p.parse_args()

    root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not root.is_dir() or not manifest_path.is_file():
        print("ERROR: data root or measurement manifest not found.", file=sys.stderr); return 2
    if args.max_time_delta_sec <= 0:
        print("ERROR: --max-time-delta-sec must be positive.", file=sys.stderr); return 2

    m = pd.read_csv(manifest_path, encoding="utf-8-sig", low_memory=False)
    required = {"sample_id", "pack", "file_A", "file_B", "primary_cv_eligible"}
    missing = required - set(m.columns)
    if missing:
        print(f"ERROR: manifest missing columns: {sorted(missing)}", file=sys.stderr); return 2
    m = m[m["primary_cv_eligible"].astype(str).str.lower().eq("true")].copy()
    m = m.sort_values(["pack", "measurement_date", "measurement_time", "run_type"])

    chosen: list[dict[str, Any]] = []
    for pack in ("Pack_1", "Pack_2", "Pack_3"):
        part = m[m["pack"] == pack]
        count = min(max(0, args.controls_per_pack), len(part))
        if count:
            chosen.extend(part.iloc[np.linspace(0, len(part) - 1, count, dtype=int)].to_dict("records"))
    p4 = m[m["pack"] == "Pack_4"]
    if args.max_pack4 > 0:
        p4 = p4.head(args.max_pack4)
    chosen.extend(p4.to_dict("records"))
    if not chosen:
        print("ERROR: no eligible paired measurements selected.", file=sys.stderr); return 2

    records, errors = [], []
    for index, row in enumerate(chosen, start=1):
        sid, pack = str(row["sample_id"]), str(row["pack"])
        try:
            path_a, path_b = resolve(root, str(row["file_A"])), resolve(root, str(row["file_B"]))
            if not path_a.is_file() or not path_b.is_file():
                raise FileNotFoundError(f"Missing pair file: A={path_a.is_file()} B={path_b.is_file()}")
            fa, fb = read_measurement_csv(path_a), read_measurement_csv(path_b)
            ga, gb = groups_by_key(fa), groups_by_key(fb)
            if set(ga) != set(gb):
                raise ValueError(f"Segment keys differ: A-only={set(ga)-set(gb)}, B-only={set(gb)-set(ga)}")
            if list(ga) != list(gb):
                raise ValueError(f"Segment order differs: A={list(ga)}, B={list(gb)}")
            for segment_index, key in enumerate(ga, start=1):
                records.extend(inspect_segment(
                    sid, pack, segment_index, key, ga[key], gb[key], args.max_time_delta_sec
                ))
        except Exception as exc:
            errors.append({"sample_id": sid, "pack": pack, "error": f"{type(exc).__name__}: {exc}"})
        if index % 25 == 0 or index == len(chosen):
            print(f"Processed {index}/{len(chosen)} paired measurements")

    out.mkdir(parents=True, exist_ok=True)
    detail_columns = [
        "sample_id", "pack", "segment_index", "segment_label", "cycle",
        "aligned_rows", "alignment_coverage_pct", "timestamp_delta_p50_sec",
        "timestamp_delta_p95_sec", "timestamp_delta_max_sec", "direction",
        "variant", "smoothing_window_rows", "threshold_C_per_sample", "selection_mode",
        "current_rows_A", "current_min_A_C", "current_max_A_C",
        "current_rows_B", "current_min_B_C", "current_max_B_C",
        "joint_run_rows", "joint_run_duration_sec",
        "selected_run_rows_A", "selected_run_rows_B",
        "selected_run_duration_sec_A", "selected_run_duration_sec_B",
        "selected_start_time_A_sec", "selected_end_time_A_sec",
        "selected_start_time_B_sec", "selected_end_time_B_sec",
        "joint_min_A_C", "joint_max_A_C", "joint_min_B_C", "joint_max_B_C",
        "joint_coverage_A_pct", "joint_coverage_B_pct", "joint_overlap_C",
        "joint_overlap_grid_pct", "direction_agreement_pct", "temporal_overlap_rows",
    ]
    detail = pd.DataFrame(records, columns=detail_columns)
    error_frame = pd.DataFrame(errors, columns=["sample_id", "pack", "error"])
    error_frame.to_csv(
        out / "joint_direction_errors.csv", index=False, encoding="utf-8-sig"
    )
    detail.to_csv(
        out / "joint_direction_candidates.csv", index=False, encoding="utf-8-sig"
    )

    summary_columns = [
        "pack", "variant", "direction", "segments", "median_aligned_rows",
        "median_run_rows", "median_run_duration_sec", "median_selected_rows_A",
        "median_selected_rows_B", "median_selected_duration_A_sec",
        "median_selected_duration_B_sec", "median_temporal_overlap_rows",
        "median_overlap_grid_pct", "p10_overlap_grid_pct", "zero_overlap_pct",
        "median_coverage_A_pct", "median_coverage_B_pct",
        "median_direction_agreement_pct", "no_run_pct",
    ]
    if not detail.empty:
        summary = detail.groupby(["pack", "variant", "direction"], dropna=False).agg(
            segments=("sample_id", "size"),
            median_aligned_rows=("aligned_rows", "median"),
            median_run_rows=("joint_run_rows", "median"),
            median_run_duration_sec=("joint_run_duration_sec", "median"),
            median_selected_rows_A=("selected_run_rows_A", "median"),
            median_selected_rows_B=("selected_run_rows_B", "median"),
            median_selected_duration_A_sec=("selected_run_duration_sec_A", "median"),
            median_selected_duration_B_sec=("selected_run_duration_sec_B", "median"),
            median_temporal_overlap_rows=("temporal_overlap_rows", "median"),
            median_overlap_grid_pct=("joint_overlap_grid_pct", "median"),
            p10_overlap_grid_pct=("joint_overlap_grid_pct", lambda x: x.quantile(.10)),
            zero_overlap_pct=("joint_overlap_grid_pct", lambda x: 100.0 * (x <= 0).mean()),
            median_coverage_A_pct=("joint_coverage_A_pct", "median"),
            median_coverage_B_pct=("joint_coverage_B_pct", "median"),
            median_direction_agreement_pct=("direction_agreement_pct", "median"),
            no_run_pct=("joint_run_rows", lambda x: 100.0 * (x <= 0).mean()),
        ).reset_index()
    else:
        summary = pd.DataFrame(columns=summary_columns)
    summary.to_csv(
        out / "joint_direction_summary.csv", index=False, encoding="utf-8-sig"
    )

    report = [
        "# Joint direction-run diagnostic",
        "",
        f"- Paired measurements selected: **{len(chosen)}**",
        f"- Candidate rows: **{len(detail)}**",
        f"- Pair-level errors: **{len(errors)}**",
        f"- Timestamp tolerance: **{args.max_time_delta_sec:.3f} sec**",
        "",
        "Diagnostic only: the production preprocessing pipeline is not modified.",
        "The joint interval is selected from timestamp-aligned A/B temperatures; it is not",
        "yet a proposed final feature definition.",
    ]
    (out / "report.md").write_text("\\n".join(report) + "\\n", encoding="utf-8")
    print(f"Finished: measurements={len(chosen)}, result_rows={len(records)}, errors={len(errors)}")
    print(f"Reports: {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
