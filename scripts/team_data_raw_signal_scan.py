#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only Source raw-signal coverage scan (team_data, 2026-12-29).

Scans every Source raw CSV referenced by the primary-eligible measurement
manifest and writes one metrics row per (sample_id, sensor) file:
  * temperature bands (below-200 C content), heating/cooling rows, V-runs;
  * UserLabel coverage (unlabeled/service-transition proxy), phase row counts;
  * ADC ceiling/floor counts for R1/R2/R11/R12, split by temperature band/phase;
  * BME688_H/T/P availability and phase-median H_delta;
  * timestamp cadence/gaps and the PT-004 sensor-manifest status.

No target data, no cache writes, no config/model changes. Output is restricted
to reports/team_data_20261229/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.normalization import PHASE_ALIASES  # noqa: E402

ADC_MIN = 1.0
ADC_MAX = 10_400_000.0
CHANNELS = ("R1", "R2", "R11", "R12")
PHASES = ("purge", "analyte", "air")


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    text = text.strip()
    if not text or text.casefold() in {"na", "n/a", "nan", "none", "null"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _phase(label: str) -> str | None:
    if not label.strip():
        return None
    token = label.split(",", 1)[0].strip().casefold()
    return PHASE_ALIASES.get(token)


def scan_file(task: tuple[str, str, dict]) -> dict:
    data_root, relative_path, meta = task
    path = Path(data_root) / relative_path.replace("\\", "/")
    # accumulators
    rows = 0
    temp_values: list[float] = []
    band_counts = Counter()
    unlabeled = 0
    unknown_label = 0
    phase_rows = Counter()
    phase_below200 = Counter()
    phase_sat = Counter()
    label_changes = 0
    previous_label = None
    adc = {ch: Counter() for ch in CHANNELS}
    sat_low = Counter()   # channel -> count above max when T < 200
    sat_high = Counter()  # channel -> count above max when T >= 200
    sat_unknown = Counter()
    h_values: list[float] = []
    h_by_phase: dict[str, list[float]] = {p: [] for p in PHASES}
    htp_numeric = 0
    htp_nonzero = 0
    bme_h_present = 0
    bme_t_present = 0
    bme_p_present = 0
    timestamps: list[float] = []
    prev_temp: float | None = None
    prev_ts: float | None = None
    cold_runs = 0
    high_runs = 0
    in_cold = False
    in_high = False
    heating_rows = 0
    cooling_rows = 0
    flat_rows = 0
    service_rows = 0
    service_run_start: float | None = None
    service_run_last: float | None = None
    service_max_dwell_s = 0.0

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration:
            return {**meta, "rows": 0, "read_error": "empty_file"}
        index = {name: i for i, name in enumerate(header)}
        need = {name: index.get(name) for name in (
            "Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C",
            "BME688_H", "BME688_T", "BME688_P", *CHANNELS)}
        missing_columns = [name for name in ("Timestamp", "UserLabel") if need[name] is None]

        def cell(row: list[str], name: str) -> str:
            i = need[name]
            if i is None or i >= len(row):
                return ""
            return row[i]

        for row in reader:
            rows += 1
            ts = _num(cell(row, "Timestamp"))
            label = cell(row, "UserLabel").strip()
            phase = _phase(label)
            if label is None or label == "":
                unlabeled += 1
            elif phase is None:
                unknown_label += 1
            if label != previous_label:
                label_changes += 1
                previous_label = label
            if phase in PHASES:
                phase_rows[phase] += 1
            else:
                phase_rows["other_or_unlabeled"] += 1
            ts0 = _num(cell(row, "Chip_T0_C"))
            ts1 = _num(cell(row, "Chip_T1_C"))
            values = [v for v in (ts0, ts1) if v is not None]
            temp = sum(values) / len(values) if values else None
            if temp is not None:
                temp_values.append(temp)
                if temp < 180.0:
                    band_counts["lt180"] += 1
                elif temp < 200.0:
                    band_counts["180_200"] += 1
                elif temp < 250.0:
                    band_counts["200_250"] += 1
                elif temp < 300.0:
                    band_counts["250_300"] += 1
                elif temp < 350.0:
                    band_counts["300_350"] += 1
                else:
                    band_counts["ge350"] += 1
                if phase in PHASES and temp < 200.0:
                    phase_below200[phase] += 1
                if prev_temp is not None:
                    delta = temp - prev_temp
                    if delta > 0.2:
                        heating_rows += 1
                    elif delta < -0.2:
                        cooling_rows += 1
                    else:
                        flat_rows += 1
                cold = temp < 200.0
                high = temp >= 340.0
                if cold and not in_cold:
                    cold_runs += 1
                if high and not in_high:
                    high_runs += 1
                in_cold, in_high = cold, high
                # service-band dwell (295..305 C), timestamp based
                if 295.0 <= temp <= 305.0:
                    service_rows += 1
                    if ts is not None:
                        if service_run_start is None:
                            service_run_start = ts
                        service_run_last = ts
                else:
                    if service_run_start is not None and service_run_last is not None:
                        dwell = (service_run_last - service_run_start) / 1000.0
                        service_max_dwell_s = max(service_max_dwell_s, dwell)
                    service_run_start = service_run_last = None
                prev_temp = temp
            else:
                in_cold = in_high = False
                if service_run_start is not None and service_run_last is not None:
                    dwell = (service_run_last - service_run_start) / 1000.0
                    service_max_dwell_s = max(service_max_dwell_s, dwell)
                service_run_start = service_run_last = None
                prev_temp = None
            if ts is not None:
                timestamps.append(ts)
            # ADC channel counts
            for ch in CHANNELS:
                raw = cell(row, ch)
                if raw.strip() == "":
                    adc[ch]["missing"] += 1
                    continue
                value = _num(raw)
                if value is None:
                    adc[ch]["missing"] += 1
                    continue
                if value >= ADC_MAX:
                    adc[ch]["above_max"] += 1
                    if ch in {"R1", "R2"}:
                        if temp is None:
                            sat_unknown[ch] += 1
                        elif temp < 200.0:
                            sat_low[ch] += 1
                        else:
                            sat_high[ch] += 1
                        if phase in PHASES:
                            phase_sat[f"{ch}:{phase}"] += 1
                elif value <= ADC_MIN:
                    adc[ch]["below_min"] += 1
                else:
                    adc[ch]["valid"] += 1
            # BME688
            h = _num(cell(row, "BME688_H"))
            t_bme = _num(cell(row, "BME688_T"))
            p_bme = _num(cell(row, "BME688_P"))
            if h is not None:
                bme_h_present += 1
                h_values.append(h)
                if phase in PHASES:
                    h_by_phase[phase].append(h)
            if t_bme is not None:
                bme_t_present += 1
            if p_bme is not None:
                bme_p_present += 1
            if h is not None or t_bme is not None or p_bme is not None:
                htp_numeric += 1
                if (h not in (None, 0.0)) or (t_bme not in (None, 0.0)) or (p_bme not in (None, 0.0)):
                    htp_nonzero += 1

    if service_run_start is not None and service_run_last is not None:
        service_max_dwell_s = max(service_max_dwell_s, (service_run_last - service_run_start) / 1000.0)

    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    positive_gaps = [g for g in gaps if g > 0]
    median_cadence = statistics.median(positive_gaps) if positive_gaps else None
    max_gap = max(gaps) if gaps else None
    n_temp = len(temp_values)
    below200 = band_counts["lt180"] + band_counts["180_200"]
    h_medians = {
        phase: (statistics.median(h_by_phase[phase]) if h_by_phase[phase] else None)
        for phase in PHASES
    }
    h_delta = None
    if h_medians["analyte"] is not None and h_medians["purge"] is not None and h_medians["air"] is not None:
        h_delta = h_medians["analyte"] - 0.5 * (h_medians["purge"] + h_medians["air"])
    out = {
        **meta,
        "rows": rows,
        "n_temp": n_temp,
        "temp_min": round(min(temp_values), 4) if temp_values else None,
        "temp_max": round(max(temp_values), 4) if temp_values else None,
        "temp_mean": round(sum(temp_values) / n_temp, 4) if n_temp else None,
        "below200_rows": below200,
        "below200_frac": round(below200 / n_temp, 6) if n_temp else None,
        "lt180_rows": band_counts["lt180"],
        "180_200_rows": band_counts["180_200"],
        "200_250_rows": band_counts["200_250"],
        "250_300_rows": band_counts["250_300"],
        "300_350_rows": band_counts["300_350"],
        "ge350_rows": band_counts["ge350"],
        "heating_rows": heating_rows,
        "cooling_rows": cooling_rows,
        "flat_rows": flat_rows,
        "cold_runs": cold_runs,
        "high_runs": high_runs,
        "unlabeled_rows": unlabeled,
        "unknown_label_rows": unknown_label,
        "label_changes": label_changes,
        "phase_purge_rows": phase_rows["purge"],
        "phase_analyte_rows": phase_rows["analyte"],
        "phase_air_rows": phase_rows["air"],
        "phase_other_rows": phase_rows["other_or_unlabeled"],
        "purge_below200_rows": phase_below200["purge"],
        "analyte_below200_rows": phase_below200["analyte"],
        "air_below200_rows": phase_below200["air"],
        "service_band_rows": service_rows,
        "service_band_max_dwell_s": round(service_max_dwell_s, 3),
        "median_cadence_ms": round(median_cadence, 3) if median_cadence is not None else None,
        "max_gap_ms": round(max_gap, 3) if max_gap is not None else None,
        "bme_h_rows": bme_h_present,
        "bme_h_coverage": round(bme_h_present / rows, 6) if rows else None,
        "bme_t_rows": bme_t_present,
        "bme_p_rows": bme_p_present,
        "htp_all_zero": bool(rows and htp_numeric == rows and htp_nonzero == 0),
        "h_constant": bool(h_values and len(set(h_values)) == 1),
        "h_min": round(min(h_values), 4) if h_values else None,
        "h_max": round(max(h_values), 4) if h_values else None,
        "h_purge_median": round(h_medians["purge"], 5) if h_medians["purge"] is not None else None,
        "h_analyte_median": round(h_medians["analyte"], 5) if h_medians["analyte"] is not None else None,
        "h_air_median": round(h_medians["air"], 5) if h_medians["air"] is not None else None,
        "h_delta": round(h_delta, 5) if h_delta is not None else None,
        "read_error": "",
    }
    for ch in CHANNELS:
        out[f"{ch}_valid"] = adc[ch]["valid"]
        out[f"{ch}_above_max"] = adc[ch]["above_max"]
        out[f"{ch}_below_min"] = adc[ch]["below_min"]
        out[f"{ch}_missing"] = adc[ch]["missing"]
    for ch in ("R1", "R2"):
        out[f"{ch}_sat_below200"] = sat_low[ch]
        out[f"{ch}_sat_ge200"] = sat_high[ch]
        out[f"{ch}_sat_unknownT"] = sat_unknown[ch]
        for phase in PHASES:
            out[f"{ch}_sat_{phase}"] = phase_sat[f"{ch}:{phase}"]
    return out


def _f(value):
    return None if value is None else float(value)


def _median_or_none(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def _p95_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[int(0.95 * (len(ordered) - 1))], 3)


def aggregate(rows: list[dict]) -> dict:
    by_group: dict[str, dict] = {}
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["pack"], row["sensor"])].append(row)
    for (pack, sensor), items in sorted(groups.items()):
        n_files = len(items)
        n_rows = sum(r["rows"] for r in items)
        n_temp = sum(r["n_temp"] for r in items)
        below200 = sum(r["below200_rows"] for r in items)
        def sat_rate(ch: str) -> float | None:
            obs = sum(r[f"{ch}_valid"] + r[f"{ch}_above_max"] + r[f"{ch}_below_min"] for r in items)
            above = sum(r[f"{ch}_above_max"] for r in items)
            return round(above / obs, 5) if obs else None
        def sat_band(ch: str) -> dict:
            low = sum(r[f"{ch}_sat_below200"] for r in items)
            high = sum(r[f"{ch}_sat_ge200"] for r in items)
            return {"below200": low, "ge200": high,
                    "below200_share": round(low / (low + high), 5) if (low + high) else None}
        items_with_temp = [r for r in items if r["n_temp"]]
        by_group[f"{pack}/{sensor}"] = {
            "files": n_files,
            "rows": n_rows,
            "temp_rows": n_temp,
            "below200_rows": below200,
            "below200_frac_weighted": round(below200 / n_temp, 5) if n_temp else None,
            "below200_frac_mean": round(statistics.mean(r["below200_frac"] for r in items_with_temp), 5) if items_with_temp else None,
            "files_with_below200": sum(1 for r in items if (r["below200_rows"] or 0) > 0),
            "files_with_below180": sum(1 for r in items if (r["lt180_rows"] or 0) > 0),
            "files_with_cold_run": sum(1 for r in items if (r["cold_runs"] or 0) > 0),
            "cold_runs_total": sum(r["cold_runs"] for r in items),
            "high_runs_total": sum(r["high_runs"] for r in items),
            "temp_min_global": min((r["temp_min"] for r in items if r["temp_min"] is not None), default=None),
            "temp_max_global": max((r["temp_max"] for r in items if r["temp_max"] is not None), default=None),
            "unlabeled_frac": round(sum(r["unlabeled_rows"] for r in items) / n_rows, 5) if n_rows else None,
            "service_band_rows": sum(r["service_band_rows"] for r in items),
            "service_band_max_dwell_s_p95": _p95_or_none(
                [r["service_band_max_dwell_s"] for r in items]),
            "service_dwell_gt_2_5s_files": sum(1 for r in items if r["service_band_max_dwell_s"] > 2.5),
            "median_cadence_ms_p50": _median_or_none(
                [r["median_cadence_ms"] for r in items if r["median_cadence_ms"] is not None]),
            "max_gap_ms_p95": _p95_or_none(
                [r["max_gap_ms"] for r in items if r["max_gap_ms"] is not None]),
            "R1_sat_above_over_observed": sat_rate("R1"),
            "R2_sat_above_over_observed": sat_rate("R2"),
            "R11_sat_above_over_observed": sat_rate("R11"),
            "R12_sat_above_over_observed": sat_rate("R12"),
            "R1_sat_band": sat_band("R1"),
            "R2_sat_band": sat_band("R2"),
            "R1_missing_frac": round(sum(r["R1_missing"] for r in items) / n_rows, 5),
            "R2_missing_frac": round(sum(r["R2_missing"] for r in items) / n_rows, 5),
            "R11_missing_frac": round(sum(r["R11_missing"] for r in items) / n_rows, 5),
            "R12_missing_frac": round(sum(r["R12_missing"] for r in items) / n_rows, 5),
            "R11_present_files": sum(1 for r in items if r["R11_valid"] + r["R11_above_max"] + r["R11_below_min"] > 0),
            "R12_present_files": sum(1 for r in items if r["R12_valid"] + r["R12_above_max"] + r["R12_below_min"] > 0),
            "bme_h_coverage_mean": round(statistics.mean(r["bme_h_coverage"] for r in items if r["bme_h_coverage"] is not None), 5),
            "bme_htp_all_zero_files": sum(1 for r in items if r["htp_all_zero"]),
            "bme_h_constant_files": sum(1 for r in items if r["h_constant"]),
            "h_delta_present_files": sum(1 for r in items if r["h_delta"] is not None),
        }
    # Pack_4 PT-004 status split (root-cause comparison)
    status_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row["pack"] == "Pack_4" and row.get("pt004_status"):
            status_groups[(row["sensor"], row["pt004_status"])].append(row)
    status_split = {}
    for (sensor, status), items in sorted(status_groups.items()):
        with_temp = [r for r in items if r["n_temp"]]
        status_split[f"{sensor}/{status}"] = {
            "files": len(items),
            "below200_frac_mean": round(statistics.mean(r["below200_frac"] for r in with_temp), 5),
            "temp_min_mean": round(statistics.mean(r["temp_min"] for r in with_temp), 3),
            "temp_max_mean": round(statistics.mean(r["temp_max"] for r in with_temp), 3),
            "temp_range_mean": round(statistics.mean(r["temp_max"] - r["temp_min"] for r in with_temp), 3),
            "cold_runs_mean": round(statistics.mean(r["cold_runs"] for r in items), 3),
            "R1_sat_above_frac": round(
                sum(r["R1_above_max"] for r in items) / max(1, sum(r["R1_valid"] + r["R1_above_max"] + r["R1_below_min"] for r in items)), 5),
            "R2_sat_above_frac": round(
                sum(r["R2_above_max"] for r in items) / max(1, sum(r["R2_valid"] + r["R2_above_max"] + r["R2_below_min"] for r in items)), 5),
            "R1_sat_below200": sum(r["R1_sat_below200"] for r in items),
            "R1_sat_ge200": sum(r["R1_sat_ge200"] for r in items),
            "R2_sat_below200": sum(r["R2_sat_below200"] for r in items),
            "R2_sat_ge200": sum(r["R2_sat_ge200"] for r in items),
            "max_gap_ms_p50": round(statistics.median(r["max_gap_ms"] for r in items if r["max_gap_ms"] is not None), 3),
            "median_cadence_ms_p50": round(statistics.median(r["median_cadence_ms"] for r in items if r["median_cadence_ms"] is not None), 3),
            "unlabeled_frac": round(sum(r["unlabeled_rows"] for r in items) / max(1, sum(r["rows"] for r in items)), 5),
            "bme_h_coverage_mean": round(statistics.mean(r["bme_h_coverage"] for r in items if r["bme_h_coverage"] is not None), 5),
        }
    # Date-level drift (per pack/sensor/date)
    date_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        date_groups[(row["pack"], row["sensor"], row["measurement_date"])].append(row)
    by_date = {}
    for (pack, sensor, date), items in sorted(date_groups.items()):
        with_temp = [r for r in items if r["n_temp"]]
        hd = [r["h_delta"] for r in items if r["h_delta"] is not None]
        by_date[f"{pack}/{sensor}/{date}"] = {
            "files": len(items),
            "below200_frac_mean": round(statistics.mean(r["below200_frac"] for r in with_temp), 5),
            "temp_mean_of_file_means": round(statistics.mean(r["temp_mean"] for r in with_temp), 3),
            "temp_min_mean": round(statistics.mean(r["temp_min"] for r in with_temp), 3),
            "temp_max_mean": round(statistics.mean(r["temp_max"] for r in with_temp), 3),
            "h_delta_mean": round(statistics.mean(hd), 5) if hd else None,
            "R1_sat_above_frac": round(
                sum(r["R1_above_max"] for r in items) / max(1, sum(r["R1_valid"] + r["R1_above_max"] + r["R1_below_min"] for r in items)), 5),
            "R2_sat_above_frac": round(
                sum(r["R2_above_max"] for r in items) / max(1, sum(r["R2_valid"] + r["R2_above_max"] + r["R2_below_min"] for r in items)), 5),
            "unlabeled_frac": round(sum(r["unlabeled_rows"] for r in items) / max(1, sum(r["rows"] for r in items)), 5),
        }
    return {"by_pack_sensor": by_group, "pack4_status_split": status_split, "by_date": by_date}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(ROOT / "dataset"))
    parser.add_argument("--manifest", default=str(ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports/team_data_20261229"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # sensor-manifest status (PT-004 legacy cache), for Pack_4 root-cause split
    status_by_file: dict[tuple[str, str], str] = {}
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        sm = ROOT / "data/processed" / f"pt004_7class_{pack}_20261220" / "sensor_feature_manifest.csv"
        if sm.is_file():
            with sm.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    status_by_file[(row["sample_id"], row["sensor"])] = row["status"]

    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = [r for r in csv.DictReader(stream)
                         if (r.get("primary_cv_eligible") or "").strip().lower() == "true"]
    print(f"eligible manifest rows: {len(manifest_rows)}", flush=True)

    tasks = []
    for row in manifest_rows:
        for sensor in ("A", "B"):
            rel = row[f"file_{sensor}"]
            meta = {
                "sample_id": row["sample_id"],
                "pack": row["pack"],
                "measurement_date": row["measurement_date"],
                "class_label": row["class_label"],
                "sensor": sensor,
                "relative_path": rel,
                "pt004_status": status_by_file.get((row["sample_id"], sensor), ""),
            }
            tasks.append((args.data_root, rel, meta))

    start = time.time()
    results: list[dict] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, item in enumerate(pool.map(scan_file, tasks, chunksize=16), start=1):
                results.append(item)
                if i % 500 == 0 or i == len(tasks):
                    print(f"scanned {i}/{len(tasks)} ({time.time() - start:.1f}s)", flush=True)
    else:
        for i, task in enumerate(tasks, start=1):
            results.append(scan_file(task))
            if i % 500 == 0 or i == len(tasks):
                print(f"scanned {i}/{len(tasks)} ({time.time() - start:.1f}s)", flush=True)

    summary = aggregate(results)
    summary["meta"] = {
        "data_root": str(args.data_root),
        "manifest": str(args.manifest),
        "eligible_pairs": len(manifest_rows),
        "files": len(results),
        "elapsed_s": round(time.time() - start, 1),
        "target_data_used": False,
        "note": "Raw Source scan; temperature = mean(Chip_T0_C, Chip_T1_C); service/transition proxy = unlabeled rows + 295-305 C dwell; ADC max sentinel = 10.4 MOhm per W0051.",
    }
    csv_path = out_dir / "source_signal_file_metrics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields: list[str] = []
        for r in results:
            for key in r:
                if key not in fields:
                    fields.append(key)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    json_path = out_dir / "source_signal_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} ({csv_path.stat().st_size} B)")
    print(f"wrote {json_path} ({json_path.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
