#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P7 targeted temperature-loop audit (prominence-based; raw traces only).

The naive local-turn counter included ~300 C setpoint noise. This audit detects
meaningful local minima with >=5 C prominence inside a selectable high-temperature
band (default 290-305 C), records phase label and relative time, and reports
counts per Pack/sensor. It is diagnostic only: Prominence-based loops near
295-300 C are not claimed to be physical hysteresis without organizer answer.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.io import read_feature_manifest  # noqa: E402

PACKS = ("Pack_2", "Pack_4")
SENSORS = ("A", "B")


def _smooth(values: np.ndarray, window: int = 9) -> np.ndarray:
    if values.size < window:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _stage(label: str | None) -> str:
    if not label:
        return "unknown"
    prefix = label.split(",", 1)[0].strip().lower()
    return {"продувка": "purge", "аналит": "analyte", "воздух": "air"}.get(prefix, "unknown")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default="reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--out", required=True, help="New output directory.")
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    parser.add_argument("--min-prominence", type=float, default=5.0)
    parser.add_argument("--band-low", type=float, default=290.0)
    parser.add_argument("--band-high", type=float, default=305.0)
    parser.add_argument("--half-window-rows", type=int, default=250)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    data_root = Path(args.data_root)
    measurements = {}
    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pack"] in args.packs:
                measurements[row["sample_id"]] = row
    events: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    for pack in args.packs:
        cache_dir = PROJECT_ROOT / "data" / "processed" / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        for sensor in SENSORS:
            for row in feature_rows:
                sample_id = row["sample_id"]
                class_name = row["class_label"].split("::", 1)[1]
                measurement = measurements.get(sample_id)
                if measurement is None:
                    continue
                path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
                file_row = {
                    "pack": pack,
                    "sensor": sensor,
                    "sample_id": sample_id,
                    "class": class_name,
                    "n_loop_minima": 0,
                    "min_loop_temp_c": None,
                    "max_loop_prominence_c": None,
                    "phase_labels": "",
                }
                if not path.is_file():
                    file_row["error"] = "missing_file"
                    file_rows.append(file_row)
                    continue
                timestamps: list[float] = []
                temps: list[float] = []
                labels: list[str] = []
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as stream:
                        reader = csv.reader(stream)
                        header = [name.strip() for name in next(reader)]
                        t_index = header.index("Chip_T1_C")
                        time_index = header.index("Timestamp")
                        label_index = header.index("UserLabel")
                        for raw in reader:
                            if not raw:
                                continue
                            try:
                                temps.append(float(raw[t_index]))
                                timestamps.append(float(raw[time_index]))
                            except (ValueError, IndexError):
                                continue
                            labels.append(raw[label_index] if label_index < len(raw) else "")
                except Exception as exc:
                    file_row["error"] = f"{type(exc).__name__}: {exc}"
                    file_rows.append(file_row)
                    continue
                t = np.asarray(temps, dtype=np.float64)
                if t.size < 20:
                    file_rows.append(file_row)
                    continue
                smoothed = _smooth(t)
                window = args.half_window_rows
                minima: list[tuple[int, float, float]] = []
                for i in range(2, len(smoothed) - 2):
                    if (smoothed[i] - smoothed[i - 1]) * (smoothed[i + 1] - smoothed[i]) < 0 and smoothed[i] < smoothed[i - 1]:
                        value = float(smoothed[i])
                        if not (args.band_low <= value <= args.band_high):
                            continue
                        lo = max(0, i - window)
                        hi = min(len(smoothed), i + window)
                        prominence = min(
                            float(smoothed[lo:i + 1].max() - smoothed[i]),
                            float(smoothed[i:hi].max() - smoothed[i]),
                        )
                        if prominence >= args.min_prominence:
                            minima.append((i, value, prominence))
                file_row["n_loop_minima"] = len(minima)
                if minima:
                    file_row["min_loop_temp_c"] = round(min(value for _, value, _ in minima), 3)
                    file_row["max_loop_prominence_c"] = round(max(prom for _, _, prom in minima), 3)
                    file_row["phase_labels"] = json.dumps(
                        sorted(Counter(labels[i] for i, _, _ in minima)), ensure_ascii=False
                    )
                for index, value, prominence in minima:
                    events.append(
                        {
                            "pack": pack,
                            "sensor": sensor,
                            "sample_id": sample_id,
                            "class": class_name,
                            "phase": _stage(labels[index]),
                            "relative_time_s": round((timestamps[index] - timestamps[0]) / 1000.0, 3),
                            "timestamp": int(timestamps[index]),
                            "temperature_c": round(value, 3),
                            "prominence_c": round(prominence, 3),
                        }
                    )
                file_rows.append(file_row)
    with (out / "loop_audit_by_file.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["pack", "sensor", "sample_id", "class", "n_loop_minima", "min_loop_temp_c", "max_loop_prominence_c", "phase_labels", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(file_rows)
    with (out / "loop_audit_events.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["pack", "sensor", "sample_id", "class", "phase", "relative_time_s", "timestamp", "temperature_c", "prominence_c"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)
    summary = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in file_rows:
        grouped[(row["pack"], row["sensor"])].append(row)
    for (pack, sensor), rows in sorted(grouped.items()):
        counts = [int(row["n_loop_minima"]) for row in rows]
        summary.append(
            {
                "pack": pack,
                "sensor": sensor,
                "n_files": len(rows),
                "n_files_with_loop_minima": sum(1 for count in counts if count > 0),
                "total_loop_minima": sum(counts),
                "max_loops_per_file": max(counts) if counts else 0,
                "median_loop_temp_c": round(
                    float(np.median([row["min_loop_temp_c"] for row in rows if row["min_loop_temp_c"] is not None])), 3
                ) if any(row["min_loop_temp_c"] is not None for row in rows) else None,
                "max_prominence_c": round(
                    max(float(row["max_loop_prominence_c"]) for row in rows if row["max_loop_prominence_c"] is not None), 3
                ) if any(row["max_loop_prominence_c"] is not None for row in rows) else None,
            }
        )
    with (out / "loop_audit_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    (out / "loop_audit_params.json").write_text(
        json.dumps(
            {
                "min_prominence_c": args.min_prominence,
                "band_c": [args.band_low, args.band_high],
                "half_window_rows": args.half_window_rows,
                "interpretation": "Prominence-based high-temperature minima only; not proof of physical hysteresis.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "files": len(file_rows), "events": len(events), "summary": len(summary)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
