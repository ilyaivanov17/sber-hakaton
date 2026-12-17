#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect native A/B temperature traces and independent run selection in Pack_4."""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import GRID_MAX_C, GRID_MIN_C, read_measurement_csv  # noqa: E402


SELECTORS = (
    ("raw_t020_longest", 1, 0.20, "longest"),
    ("med11_t005_longest", 11, 0.05, "longest"),
    ("med11_t005_maxspan", 11, 0.05, "maxspan"),
)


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


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    return (
        pd.Series(values)
        .rolling(window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )


def split_mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Convert true derivative indices to sample intervals [start, stop)."""
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return [
        (int(run[0]), int(run[-1] + 2))
        for run in np.split(indices, breaks)
    ]


def find_runs(
    temperature: np.ndarray,
    timestamps_sec: np.ndarray,
    direction: str,
    window: int,
    threshold: float,
) -> list[dict[str, Any]]:
    smoothed = smooth(temperature, window)
    delta = np.diff(smoothed)
    if direction == "heating":
        mask = delta > threshold
    elif direction == "cooling":
        mask = delta < -threshold
    else:
        raise ValueError(f"Unknown direction: {direction}")

    records: list[dict[str, Any]] = []
    for start, stop in split_mask_runs(mask):
        raw = temperature[start:stop]
        times = timestamps_sec[start:stop]
        if len(raw) < 2:
            continue
        records.append({
            "_start": start,
            "_stop": stop,
            "rows": int(stop - start),
            "start_time_sec": float(times[0]),
            "end_time_sec": float(times[-1]),
            "duration_sec": float(max(0.0, times[-1] - times[0])),
            "temperature_start_C": float(raw[0]),
            "temperature_end_C": float(raw[-1]),
            "temperature_min_C": float(np.min(raw)),
            "temperature_max_C": float(np.max(raw)),
            "temperature_span_C": float(np.max(raw) - np.min(raw)),
            "endpoint_delta_C": float(raw[-1] - raw[0]),
        })
    return records


def choose_run(runs: list[dict[str, Any]], selector: str):
    if not runs:
        return None
    if selector == "longest":
        return max(
            runs,
            key=lambda r: (r["rows"], r["temperature_span_C"], -r["_start"]),
        )
    if selector == "maxspan":
        return max(
            runs,
            key=lambda r: (r["temperature_span_C"], r["rows"], -r["_start"]),
        )
    raise ValueError(f"Unknown selector: {selector}")


def temperature_overlap_grid_pct(a, b) -> float:
    if a is None or b is None:
        return 0.0
    lo = max(a["temperature_min_C"], b["temperature_min_C"], GRID_MIN_C)
    hi = min(a["temperature_max_C"], b["temperature_max_C"], GRID_MAX_C)
    return 100.0 * max(0.0, hi - lo) / (GRID_MAX_C - GRID_MIN_C)


def time_overlap(a, b) -> tuple[float, float]:
    if a is None or b is None:
        return 0.0, 0.0
    overlap = max(
        0.0,
        min(a["end_time_sec"], b["end_time_sec"])
        - max(a["start_time_sec"], b["start_time_sec"]),
    )
    shorter = min(a["duration_sec"], b["duration_sec"])
    pct = 100.0 * overlap / shorter if shorter > 0 else 0.0
    return float(overlap), float(pct)


def align_one_to_one(a: pd.DataFrame, b: pd.DataFrame, tolerance: float):
    """Match rows only for post-selection comparison; selectors never use this match."""
    ta, tb = timestamp_seconds(a), timestamp_seconds(b)
    ia: list[int] = []
    ib: list[int] = []
    dt: list[float] = []
    i = j = 0
    while i < len(ta) and j < len(tb):
        delta = float(ta[i] - tb[j])
        if abs(delta) <= tolerance:
            ia.append(i)
            ib.append(j)
            dt.append(abs(delta))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return np.asarray(ia, dtype=int), np.asarray(ib, dtype=int), np.asarray(dt, dtype=float)


def run_fields(run, suffix: str) -> dict[str, Any]:
    names = (
        "rows", "start_time_sec", "end_time_sec", "duration_sec",
        "temperature_start_C", "temperature_end_C", "temperature_min_C",
        "temperature_max_C", "temperature_span_C", "endpoint_delta_C",
    )
    if run is None:
        return {f"selected_{name}_{suffix}": (0 if name == "rows" else np.nan) for name in names}
    return {f"selected_{name}_{suffix}": run[name] for name in names}


def candidate_pair_upper_bounds(runs_a, runs_b) -> tuple[float, float]:
    """Post-hoc bounds: best temperature overlap across any candidate run pair."""
    if not runs_a or not runs_b:
        return 0.0, 0.0
    all_overlaps = []
    coincident_overlaps = []
    for ra in runs_a:
        for rb in runs_b:
            overlap = temperature_overlap_grid_pct(ra, rb)
            all_overlaps.append(overlap)
            time_seconds, _ = time_overlap(ra, rb)
            if time_seconds > 0:
                coincident_overlaps.append(overlap)
    return (
        float(max(all_overlaps, default=0.0)),
        float(max(coincident_overlaps, default=0.0)),
    )


def trace_svg(sample_id: str, trace_groups, output_path: Path) -> None:
    width = 1120
    panel_height = 270
    height = 100 + panel_height * len(trace_groups)
    left, right = 95.0, 1065.0
    top_offset = 46.0
    colors = {"A": "#2563eb", "B": "#ea580c"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="40" y="34" font-size="21" font-family="Arial,sans-serif" font-weight="bold">{html.escape(sample_id)}</text>',
        '<line x1="800" y1="30" x2="830" y2="30" stroke="#2563eb" stroke-width="3"/>',
        '<text x="838" y="35" font-size="15" font-family="Arial,sans-serif">Sensor A</text>',
        '<line x1="930" y1="30" x2="960" y2="30" stroke="#ea580c" stroke-width="3"/>',
        '<text x="968" y="35" font-size="15" font-family="Arial,sans-serif">Sensor B</text>',
    ]

    for index, item in enumerate(trace_groups):
        panel_top = top_offset + index * panel_height
        plot_top = panel_top + 34
        plot_bottom = panel_top + 220
        label = f'{item["label"]} / cycle {item["cycle"]}'
        all_t = np.concatenate([item[s]["time"] for s in ("A", "B") if len(item[s]["time"])])
        all_y = np.concatenate([item[s]["temp"] for s in ("A", "B") if len(item[s]["temp"])])
        if not len(all_t) or not len(all_y):
            continue
        x_min = float(np.min(all_t))
        x_max = float(np.max(all_t))
        if x_max <= x_min:
            x_max = x_min + 1.0
        y_min = float(np.floor(np.min(all_y) / 20.0) * 20.0)
        y_max = float(np.ceil(np.max(all_y) / 20.0) * 20.0)
        if y_max <= y_min:
            y_max = y_min + 20.0
        parts.append(
            f'<text x="40" y="{panel_top + 20}" font-size="17" font-family="Arial,sans-serif" font-weight="bold">{html.escape(label)}</text>'
        )
        for tick in range(5):
            y_value = y_min + (y_max - y_min) * tick / 4.0
            y_px = plot_bottom - (y_value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
            parts.append(
                f'<line x1="{left}" y1="{y_px:.1f}" x2="{right}" y2="{y_px:.1f}" stroke="#e5e7eb"/>'
            )
            parts.append(
                f'<text x="{left - 12}" y="{y_px + 5:.1f}" text-anchor="end" font-size="12" font-family="Arial,sans-serif">{y_value:.0f}</text>'
            )
        parts.append(f'<line x1="{left}" y1="{plot_top}" x2="{left}" y2="{plot_bottom}" stroke="#374151"/>')
        parts.append(f'<line x1="{left}" y1="{plot_bottom}" x2="{right}" y2="{plot_bottom}" stroke="#374151"/>')

        for sensor in ("A", "B"):
            times = item[sensor]["time"]
            temps = item[sensor]["temp"]
            if not len(times):
                continue
            step = max(1, int(np.ceil(len(times) / 900)))
            indices = list(range(0, len(times), step))
            if indices[-1] != len(times) - 1:
                indices.append(len(times) - 1)
            points = []
            for i in indices:
                x = left + (times[i] - x_min) / (x_max - x_min) * (right - left)
                y = plot_bottom - (temps[i] - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
                points.append(f"{x:.1f},{y:.1f}")
            parts.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[sensor]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
            )
        parts.append(
            f'<text x="{(left + right) / 2:.1f}" y="{plot_bottom + 28}" text-anchor="middle" font-size="13" font-family="Arial,sans-serif">Time from segment start (minutes)</text>'
        )
        parts.append(
            f'<text x="22" y="{(plot_top + plot_bottom) / 2:.1f}" transform="rotate(-90 22 {(plot_top + plot_bottom) / 2:.1f})" text-anchor="middle" font-size="13" font-family="Arial,sans-serif">Temperature (°C)</text>'
        )
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def make_trace_plot(
    root: Path,
    pair_row: dict[str, Any],
    sample_id: str,
    output_path: Path,
) -> None:
    file_a = resolve(root, str(pair_row["file_A"]))
    file_b = resolve(root, str(pair_row["file_B"]))
    fa, fb = read_measurement_csv(file_a), read_measurement_csv(file_b)
    ga, gb = groups_by_key(fa), groups_by_key(fb)
    if list(ga) != list(gb):
        raise ValueError(f"{sample_id}: segment groups differ on second pass")
    trace_groups = []
    for key in ga:
        item = {"label": key[0], "cycle": key[1]}
        all_times = np.concatenate([
            timestamp_seconds(ga[key]), timestamp_seconds(gb[key])
        ])
        time_origin = float(np.min(all_times)) if len(all_times) else 0.0
        for sensor, group in (("A", ga[key]), ("B", gb[key])):
            times = timestamp_seconds(group)
            if len(times):
                times = (times - time_origin) / 60.0
            item[sensor] = {
                "time": times,
                "temp": group["T_mean"].to_numpy(dtype=float),
            }
        trace_groups.append(item)
    trace_svg(sample_id, trace_groups, output_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze Pack_4 native temperature traces and independent heating/cooling runs."
    )
    parser.add_argument("--data-root", required=True, help="Folder containing Pack_1, Pack_2, ...")
    parser.add_argument("--manifest", default="reports/baseline/measurement_manifest.csv")
    parser.add_argument("--out", default="reports/pack4_trace_diagnostics")
    parser.add_argument("--max-measurements", type=int, default=0, help="0 means all eligible Pack_4 pairs.")
    parser.add_argument("--trace-samples", type=int, default=12, help="Number of lowest-overlap Pack_4 pairs to plot.")
    parser.add_argument("--max-time-delta-sec", type=float, default=1.0)
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not data_root.is_dir() or not manifest_path.is_file():
        print("ERROR: data root or measurement manifest not found.", file=sys.stderr)
        return 2
    if args.max_measurements < 0 or args.trace_samples < 0 or args.max_time_delta_sec <= 0:
        print("ERROR: limits must be non-negative and timestamp tolerance must be positive.", file=sys.stderr)
        return 2

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig", low_memory=False)
    required = {"sample_id", "pack", "file_A", "file_B", "primary_cv_eligible"}
    missing = required - set(manifest.columns)
    if missing:
        print(f"ERROR: manifest missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    selected = manifest[
        manifest["pack"].astype(str).eq("Pack_4")
        & manifest["primary_cv_eligible"].astype(str).str.lower().eq("true")
    ].copy()
    sort_columns = [c for c in ("measurement_date", "measurement_time", "run_type") if c in selected.columns]
    if sort_columns:
        selected = selected.sort_values(sort_columns)
    if args.max_measurements:
        selected = selected.head(args.max_measurements)
    chosen = selected.to_dict("records")
    if not chosen:
        print("ERROR: no eligible Pack_4 measurements found.", file=sys.stderr)
        return 2

    pair_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for index, pair in enumerate(chosen, start=1):
        sample_id = str(pair["sample_id"])
        try:
            file_a = resolve(data_root, str(pair["file_A"]))
            file_b = resolve(data_root, str(pair["file_B"]))
            if not file_a.is_file() or not file_b.is_file():
                raise FileNotFoundError(f"Missing files: A={file_a.is_file()} B={file_b.is_file()}")
            fa, fb = read_measurement_csv(file_a), read_measurement_csv(file_b)
            ga, gb = groups_by_key(fa), groups_by_key(fb)
            if list(ga) != list(gb):
                raise ValueError(f"Segment keys/order differ: A={list(ga)}, B={list(gb)}")

            for segment_index, key in enumerate(ga, start=1):
                seg_a, seg_b = ga[key], gb[key]
                ta = seg_a["T_mean"].to_numpy(dtype=float)
                tb = seg_b["T_mean"].to_numpy(dtype=float)
                tsa, tsb = timestamp_seconds(seg_a), timestamp_seconds(seg_b)
                ia, ib, dt = align_one_to_one(seg_a, seg_b, args.max_time_delta_sec)
                if len(ia):
                    temp_delta = ta[ia] - tb[ib]
                    delta_median = float(np.median(temp_delta))
                    delta_mae = float(np.mean(np.abs(temp_delta)))
                    delta_p90_abs = float(np.quantile(np.abs(temp_delta), 0.90))
                    align_p50 = float(np.quantile(dt, 0.50))
                    align_p95 = float(np.quantile(dt, 0.95))
                else:
                    delta_median = delta_mae = delta_p90_abs = np.nan
                    align_p50 = align_p95 = np.nan

                trace_base = {
                    "sample_id": sample_id,
                    "segment_index": segment_index,
                    "segment_label": key[0],
                    "cycle": key[1],
                    "aligned_rows": int(len(ia)),
                    "alignment_coverage_pct": 100.0 * len(ia) / max(1, min(len(seg_a), len(seg_b))),
                    "timestamp_delta_p50_sec": align_p50,
                    "timestamp_delta_p95_sec": align_p95,
                    "temperature_A_minus_B_median_C": delta_median,
                    "temperature_AB_mae_C": delta_mae,
                    "temperature_AB_abs_p90_C": delta_p90_abs,
                    "rows_A": int(len(seg_a)),
                    "rows_B": int(len(seg_b)),
                    "full_min_A_C": float(np.min(ta)),
                    "full_max_A_C": float(np.max(ta)),
                    "full_min_B_C": float(np.min(tb)),
                    "full_max_B_C": float(np.max(tb)),
                }

                for direction in ("cooling", "heating"):
                    runs_by_sensor: dict[str, list[dict[str, Any]]] = {}
                    for sensor, temp, times in (("A", ta, tsa), ("B", tb, tsb)):
                        runs = find_runs(temp, times, direction, 11, 0.05)
                        runs_by_sensor[sensor] = runs
                        for rank_rows, run in enumerate(
                            sorted(runs, key=lambda r: (-r["rows"], r["_start"])), start=1
                        ):
                            run_rows.append({
                                **trace_base,
                                "sensor": sensor,
                                "direction": direction,
                                "candidate_rank_by_rows": rank_rows,
                                "candidate_rank_by_span": next(
                                    rank for rank, item in enumerate(
                                        sorted(runs, key=lambda r: (-r["temperature_span_C"], -r["rows"], r["_start"])),
                                        start=1,
                                    ) if item["_start"] == run["_start"] and item["_stop"] == run["_stop"]
                                ),
                                **{k: v for k, v in run.items() if not k.startswith("_")},
                            })

                    best_any, best_time_coincident = candidate_pair_upper_bounds(
                        runs_by_sensor["A"], runs_by_sensor["B"]
                    )
                    for selector_name, window, threshold, selector in SELECTORS:
                        candidates_a = find_runs(ta, tsa, direction, window, threshold)
                        candidates_b = find_runs(tb, tsb, direction, window, threshold)
                        run_a = choose_run(candidates_a, selector)
                        run_b = choose_run(candidates_b, selector)
                        time_overlap_sec, time_overlap_pct = time_overlap(run_a, run_b)
                        overlap_pct = temperature_overlap_grid_pct(run_a, run_b)
                        record = {
                            **trace_base,
                            "direction": direction,
                            "selector": selector_name,
                            "smoothing_window_rows": window,
                            "threshold_C_per_sample": threshold,
                            "run_count_A": len(candidates_a),
                            "run_count_B": len(candidates_b),
                            "temperature_overlap_grid_pct": overlap_pct,
                            "temporal_overlap_sec": time_overlap_sec,
                            "temporal_overlap_shorter_run_pct": time_overlap_pct,
                            "candidate_pair_best_temperature_overlap_pct": best_any,
                            "candidate_pair_best_overlap_with_time_intersection_pct": best_time_coincident,
                        }
                        record.update(run_fields(run_a, "A"))
                        record.update(run_fields(run_b, "B"))
                        pair_rows.append(record)

        except Exception as exc:
            errors.append({
                "sample_id": sample_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
        if index % 25 == 0 or index == len(chosen):
            print(f"Processed {index}/{len(chosen)} Pack_4 measurements")

    out.mkdir(parents=True, exist_ok=True)
    pair_frame = pd.DataFrame(pair_rows)
    run_frame = pd.DataFrame(run_rows)
    error_frame = pd.DataFrame(errors, columns=["sample_id", "error"])
    pair_frame.to_csv(out / "pair_metrics.csv", index=False, encoding="utf-8-sig")
    run_frame.to_csv(out / "run_candidates_med11_t005.csv", index=False, encoding="utf-8-sig")
    error_frame.to_csv(out / "errors.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    if not pair_frame.empty:
        for (selector, direction), group in pair_frame.groupby(["selector", "direction"]):
            overlaps = group["temperature_overlap_grid_pct"].astype(float)
            summary_rows.append({
                "selector": selector,
                "direction": direction,
                "segments": int(len(group)),
                "measurements": int(group["sample_id"].nunique()),
                "median_overlap_pct": float(overlaps.median()),
                "p10_overlap_pct": float(overlaps.quantile(0.10)),
                "zero_overlap_pct": float(100.0 * (overlaps <= 0).mean()),
                "median_temporal_overlap_pct": float(group["temporal_overlap_shorter_run_pct"].median()),
                "median_run_rows_A": float(group["selected_rows_A"].median()),
                "median_run_rows_B": float(group["selected_rows_B"].median()),
                "median_candidate_runs_A": float(group["run_count_A"].median()),
                "median_candidate_runs_B": float(group["run_count_B"].median()),
                "median_candidate_best_overlap_pct": float(group["candidate_pair_best_temperature_overlap_pct"].median()),
                "median_best_time_coincident_overlap_pct": float(group["candidate_pair_best_overlap_with_time_intersection_pct"].median()),
                "median_temperature_AB_mae_C": float(group["temperature_AB_mae_C"].median()),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    plots_dir = out / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    trace_selection = pd.DataFrame(columns=["sample_id", "median_heating_overlap_pct"])
    plotted = 0
    if args.trace_samples > 0 and not pair_frame.empty:
        focus = pair_frame[
            pair_frame["selector"].eq("med11_t005_longest")
            & pair_frame["direction"].eq("heating")
        ]
        if not focus.empty:
            trace_selection = (
                focus.groupby("sample_id")["temperature_overlap_grid_pct"]
                .median()
                .rename("median_heating_overlap_pct")
                .reset_index()
                .sort_values(["median_heating_overlap_pct", "sample_id"])
                .head(args.trace_samples)
            )
            manifest_lookup = {
                str(row["sample_id"]): row for row in chosen
            }
            for _, item in trace_selection.iterrows():
                sample_id = str(item["sample_id"])
                slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id)[:100]
                try:
                    make_trace_plot(
                        data_root, manifest_lookup[sample_id], sample_id,
                        plots_dir / f"{slug}.svg",
                    )
                    plotted += 1
                except Exception as exc:
                    errors.append({
                        "sample_id": sample_id,
                        "error": f"plot {type(exc).__name__}: {exc}",
                    })
    trace_selection.to_csv(out / "trace_selection.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(errors, columns=["sample_id", "error"]).to_csv(
        out / "errors.csv", index=False, encoding="utf-8-sig"
    )

    report_lines = [
        "# Pack_4 native temperature-trace diagnostics",
        "",
        f"- Selected eligible Pack_4 measurements: **{len(chosen)}**",
        f"- Pair/segment/selector rows: **{len(pair_frame)}**",
        f"- Independent monotonic-run candidates: **{len(run_frame)}**",
        f"- Errors: **{len(errors)}**",
        f"- Timestamp tolerance for comparison only: **{args.max_time_delta_sec:.3f} sec**",
        f"- Trace plots written: **{plotted}**",
        "",
        "Each sensor selects its runs from its own full, cleaned segment. A/B timestamp matching is used only after selection to describe pair alignment and temperature differences.",
        "The candidate-pair best-overlap columns are post-hoc diagnostics, not deployable single-sensor selectors.",
        "",
        "## Selector summary",
        "",
        "| Selector | Direction | Segments | Median overlap | p10 overlap | Zero overlap | Median time overlap | Median best candidate overlap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        report_lines.append(
            f'| {row["selector"]} | {row["direction"]} | {row["segments"]} | '
            f'{row["median_overlap_pct"]:.2f}% | {row["p10_overlap_pct"]:.2f}% | '
            f'{row["zero_overlap_pct"]:.2f}% | {row["median_temporal_overlap_pct"]:.1f}% | '
            f'{row["median_candidate_best_overlap_pct"]:.2f}% |'
        )
    report_lines.extend([
        "",
        "## Interpretation guide",
        "",
        "- Low selected overlap but high candidate-pair best overlap means the sensors contain alternative sweeps that could geometrically align; the current per-sensor selector may be choosing different runs.",
        "- Low selected overlap and low candidate-pair best overlap means the problem is not explained by choosing the wrong run alone; inspect the native traces, temperature calibration, and segment semantics.",
        "- Low temporal overlap with reasonable temperature overlap indicates a timing/phase offset between selected sweeps.",
        "- Large temperature A-minus-B bias across matched rows indicates a sensor-scale offset; small bias with poor selected overlap points more toward run selection or phase timing.",
        "",
        "## Trace plots",
        "",
    ])
    if plotted:
        for path in sorted(plots_dir.glob("*.svg")):
            report_lines.append(f"- [plots/{path.name}](plots/{path.name})")
    else:
        report_lines.append("- No trace plots were generated.")
    report_lines.extend([
        "",
        "This is a diagnostic experiment only. It does not modify production preprocessing, feature caches, baseline metrics, or model weights.",
        "",
    ])
    (out / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(
        f"Finished: measurements={len(chosen)}, pair_rows={len(pair_frame)}, "
        f"run_rows={len(run_frame)}, errors={len(errors)}"
    )
    print(f"Reports: {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
