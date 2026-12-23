#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2E — decomposition of physical temperature difference vs timestamp-induced error.

Reads Stage 2D aligned observations and streams raw Timestamp/Chip_T0_C/Chip_T1_C
only where Stage 2D lacks full neighbouring sensor observations (needed for true
local derivatives and common-time interpolation).  No raw timestamp/temperature
is modified; no alignment is tuned by temperature; no production/cache/model
change; no training.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
STAGE2A_PAIR_SUMMARY = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/raw_adc_temperature_audit_v1/raw_pair_summary.csv"
STAGE2D_DIR = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/paired_temperature_audit"
STAGE2D_ALIGNED = STAGE2D_DIR / "aligned_timestamp_records.csv"
STAGE2D_PAIR = STAGE2D_DIR / "pair_level_alignment_summary.csv"
STAGE2D_SUMMARY = STAGE2D_DIR / "paired_temperature_summary.json"
STAGE2D_SCRIPT = PROJECT_ROOT / "scripts/audit_stage2d_paired_temperature.py"
STAGE2C_SCRIPT = PROJECT_ROOT / "scripts/audit_stage2c_clock_alignment.py"
STAGE2B_SCRIPT = PROJECT_ROOT / "scripts/audit_stage2b_timestamp_alignment.py"
STAGE2A_SCRIPT = PROJECT_ROOT / "scripts/audit_pack2_raw_adc_temperature.py"
Q14_DOC = PROJECT_ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/temperature_timing_decomposition"
REPORT = PROJECT_ROOT / "reports/adc_policy_stage2e_temperature_timing_decomposition_20261222.md"
DATA_ROOT = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
MAX_INTERP_INTERVAL_MS = 150.0
HIGH_TEMP_C = 350.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.casefold() in {"nan", "na", "n/a", "none", "null"}:
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def quantiles(values: list[float]) -> dict[str, Any]:
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not vals:
        return {"n": 0}

    def pct(q: float) -> float:
        pos = (len(vals) - 1) * q
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        w = pos - lo
        return vals[lo] * (1 - w) + vals[hi] * w

    return {"n": len(vals), "min": vals[0], "p10": pct(0.10), "p50": pct(0.50), "p90": pct(0.90), "max": vals[-1], "mean": statistics.fmean(vals)}


def load_sequence(path: Path) -> dict[str, Any]:
    """Stream Timestamp/Chip_T0_C/Chip_T1_C; unique exact timestamps; first-row temps."""
    first: dict[float, tuple[str, str]] = {}
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        i_ts = header.index("Timestamp")
        i_t0 = header.index("Chip_T0_C")
        i_t1 = header.index("Chip_T1_C")
        for row in reader:
            rows += 1
            try:
                ts = float(row[i_ts].strip())
            except (ValueError, IndexError):
                continue
            if not math.isfinite(ts):
                continue
            if ts not in first:
                first[ts] = (row[i_t0].strip() if i_t0 < len(row) else "", row[i_t1].strip() if i_t1 < len(row) else "")
    tss = sorted(first)
    t0s, t1s, means = [], [], []
    for ts in tss:
        t0 = parse_float(first[ts][0])
        t1 = parse_float(first[ts][1])
        t0s.append(t0)
        t1s.append(t1)
        means.append((t0 + t1) / 2.0 if t0 is not None and t1 is not None else None)
    return {"t": tss, "t0": t0s, "t1": t1s, "mean": means, "rows": rows}


def derive(seq: dict[str, Any], index: int) -> dict[str, float | None]:
    """Actual-neighbour central derivative; one-sided only at sequence edges."""
    n = len(seq["t"])
    tss = seq["t"]

    def slope(values: list[float | None]) -> float | None:
        if index > 0 and index + 1 < n and values[index - 1] is not None and values[index + 1] is not None:
            dt = tss[index + 1] - tss[index - 1]
            return (values[index + 1] - values[index - 1]) / (dt / 1000.0) if dt > 0 else None
        if index + 1 < n and values[index] is not None and values[index + 1] is not None:
            dt = tss[index + 1] - tss[index]
            return (values[index + 1] - values[index]) / (dt / 1000.0) if dt > 0 else None
        if index > 0 and values[index] is not None and values[index - 1] is not None:
            dt = tss[index] - tss[index - 1]
            return (values[index] - values[index - 1]) / (dt / 1000.0) if dt > 0 else None
        return None

    return {"dT0_dt": slope(seq["t0"]), "dT1_dt": slope(seq["t1"]), "dmean_dt": slope(seq["mean"])}


def interpolate_at(seq: dict[str, Any], t_ref: float) -> dict[str, Any]:
    """Piecewise-linear interpolation inside a real bracketing interval <=150 ms; no extrapolation."""
    tss = seq["t"]
    n = len(tss)
    pos = bisect.bisect_left(tss, t_ref)
    if pos < n and abs(tss[pos] - t_ref) <= 1e-9:
        idx = pos
        if seq["t0"][idx] is None or seq["t1"][idx] is None:
            return {"valid": False, "reason": "invalid_temperature_at_observation", "interval_ms": 0.0, "T0": None, "T1": None, "mean": None}
        return {"valid": True, "reason": "", "interval_ms": 0.0, "T0": seq["t0"][idx], "T1": seq["t1"][idx], "mean": seq["mean"][idx], "mode": "exact"}
    if pos == 0 or pos >= n:
        return {"valid": False, "reason": "outside_observation_range", "interval_ms": None, "T0": None, "T1": None, "mean": None}
    left, right = pos - 1, pos
    dt = tss[right] - tss[left]
    if dt > MAX_INTERP_INTERVAL_MS:
        return {"valid": False, "reason": "bracket_interval_gt_150ms", "interval_ms": dt, "T0": None, "T1": None, "mean": None}
    if dt <= 0:
        return {"valid": False, "reason": "nonpositive_bracket_interval", "interval_ms": dt, "T0": None, "T1": None, "mean": None}
    if min(seq["t0"][left], seq["t0"][right], seq["t1"][left], seq["t1"][right]) is None:
        return {"valid": False, "reason": "invalid_neighbour_temperature", "interval_ms": dt, "T0": None, "T1": None, "mean": None}
    w = (t_ref - tss[left]) / dt
    t0 = seq["t0"][left] + w * (seq["t0"][right] - seq["t0"][left])
    t1 = seq["t1"][left] + w * (seq["t1"][right] - seq["t1"][left])
    return {"valid": True, "reason": "", "interval_ms": dt, "T0": t0, "T1": t1, "mean": (t0 + t1) / 2.0, "mode": "interpolated"}


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def summarize_diff(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    q = quantiles(values)
    absq = quantiles([abs(v) for v in values])
    return {
        "n": len(values), "signed_mean": round(statistics.fmean(values), 6), "signed_median": round(statistics.median(values), 6),
        "signed_p10": round(q["p10"], 6), "signed_p90": round(q["p90"], 6), "signed_min": round(q["min"], 6), "signed_max": round(q["max"], 6),
        "abs_mean": round(absq["mean"], 6), "abs_median": round(absq["p50"], 6), "abs_p10": round(absq["p10"], 6), "abs_p90": round(absq["p90"], 6),
    }


def add_group(groups: dict[tuple[str, str], list[float]], grouping: str, label: str, value: float | None) -> None:
    if value is not None:
        groups[(grouping, label)].append(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out).resolve()
    report_path = Path(args.report).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2E output: {out}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2E report: {report_path}")
    out.mkdir(parents=True)
    (out / "representative").mkdir(exist_ok=True)

    manifest = {row["sample_id"]: row for row in read_csv(MANIFEST)}
    stage2d_pair = {row["sample_id"]: row for row in read_csv(STAGE2D_PAIR)}
    # Primary definition: unambiguous observation, pair unambiguous fraction >=0.5, labels matched;
    # unambiguous pair-level exclusion of predominantly ambiguous pairs is explicit.
    # Sensitivity includes all unambiguous and ambiguous observations separately.

    base_path = out / "common_time_aligned_observations.csv"
    base_fields = [
        "sample_id", "class", "stability_group", "pair_unambiguous_fraction", "ambiguity_class", "label_status", "phase_group",
        "index_A", "index_B", "t_A_ms", "t_B_ms", "t_ref_ms", "delta_t_A_minus_B_ms", "abs_delta_t_ms",
        "local_cadence_A_ms", "local_cadence_B_ms", "dT0_dt_A_C_per_s", "dT1_dt_A_C_per_s", "dmean_dt_A_C_per_s",
        "dT0_dt_B_C_per_s", "dT1_dt_B_C_per_s", "dmean_dt_B_C_per_s",
        "native_T0_A_C", "native_T1_A_C", "native_mean_A_C", "native_T0_B_C", "native_T1_B_C", "native_mean_B_C",
        "native_diff_T0", "native_diff_T1", "native_diff_mean",
        "common_T0_A_C", "common_T1_A_C", "common_mean_A_C", "common_T0_B_C", "common_T1_B_C", "common_mean_B_C",
        "common_diff_T0", "common_diff_T1", "common_diff_mean",
        "common_valid", "invalid_reason_A", "invalid_reason_B", "interp_interval_A_ms", "interp_interval_B_ms",
        "primary_eligible", "all_unambiguous", "ambiguous", "high_temp_ge_350", "native_mean_temp_C",
    ]
    sequence_cache: dict[tuple[str, str], dict[str, Any]] = {}
    mismatch_max = 0.0
    invalid_reasons = Counter()
    matched_rows = 0
    current_sample = None
    handle = base_path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(handle, fieldnames=base_fields)
    writer.writeheader()
    with STAGE2D_ALIGNED.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            sample_id = row["sample_id"]
            if sample_id != current_sample:
                current_sample = sample_id
                m = manifest[sample_id]
                for sensor in ("A", "B"):
                    sequence_cache[(sample_id, sensor)] = load_sequence(DATA_ROOT / m["file_" + sensor].replace("\\", "/"))
            seq_a = sequence_cache[(sample_id, "A")]
            seq_b = sequence_cache[(sample_id, "B")]
            ia = int(row["index_A"])
            ib = int(row["index_B"])
            t_a = float(row["t_A_ms"])
            t_b = float(row["t_B_ms"])
            if abs(seq_a["t"][ia] - t_a) > 1e-6 or abs(seq_b["t"][ib] - t_b) > 1e-6:
                raise RuntimeError(f"Timestamp/index mismatch for {sample_id} match {row['match_index']}")
            d_a = derive(seq_a, ia)
            d_b = derive(seq_b, ib)
            native = {
                "T0_A": seq_a["t0"][ia], "T1_A": seq_a["t1"][ia], "mean_A": seq_a["mean"][ia],
                "T0_B": seq_b["t0"][ib], "T1_B": seq_b["t1"][ib], "mean_B": seq_b["mean"][ib],
            }
            for key, aligned_key in (("T0_A", "T0_A_C"), ("T1_A", "T1_A_C"), ("mean_A", "mean_T_A_C"), ("T0_B", "T0_B_C"), ("T1_B", "T1_B_C"), ("mean_B", "mean_T_B_C")):
                if native[key] is not None:
                    diff = abs(native[key] - float(row[aligned_key]))
                    mismatch_max = max(mismatch_max, diff)
            t_ref = (t_a + t_b) / 2.0
            interp_a = interpolate_at(seq_a, t_ref)
            interp_b = interpolate_at(seq_b, t_ref)
            common_valid = bool(interp_a["valid"] and interp_b["valid"])
            if not common_valid:
                reason = ";".join(f"{sensor}:{item['reason']}" for sensor, item in (("A", interp_a), ("B", interp_b)) if not item["valid"])
                invalid_reasons[reason] += 1
            else:
                invalid_reasons["valid"] += 1
            primary_eligible = bool(row["ambiguity_class"] == "unambiguous" and float(stage2d_pair[sample_id]["unambiguous_fraction"]) >= 0.5 and row["label_status"] == "labeled_match")
            all_unambiguous = row["ambiguity_class"] == "unambiguous"
            ambiguous = row["ambiguity_class"] == "ambiguous"
            native_mean_ab = (native["mean_A"] + native["mean_B"]) / 2.0 if native["mean_A"] is not None and native["mean_B"] is not None else None
            high_temp = bool(native_mean_ab is not None and native_mean_ab >= HIGH_TEMP_C)
            writer.writerow({
                "sample_id": sample_id, "class": row["class"], "stability_group": row["stability_group"],
                "pair_unambiguous_fraction": stage2d_pair[sample_id]["unambiguous_fraction"],
                "ambiguity_class": row["ambiguity_class"], "label_status": row["label_status"], "phase_group": row["phase_group"],
                "index_A": ia, "index_B": ib, "t_A_ms": t_a, "t_B_ms": t_b, "t_ref_ms": t_ref,
                "delta_t_A_minus_B_ms": t_a - t_b, "abs_delta_t_ms": abs(t_a - t_b),
                "local_cadence_A_ms": row["local_cadence_A_ms"], "local_cadence_B_ms": row["local_cadence_B_ms"],
                "dT0_dt_A_C_per_s": d_a["dT0_dt"], "dT1_dt_A_C_per_s": d_a["dT1_dt"], "dmean_dt_A_C_per_s": d_a["dmean_dt"],
                "dT0_dt_B_C_per_s": d_b["dT0_dt"], "dT1_dt_B_C_per_s": d_b["dT1_dt"], "dmean_dt_B_C_per_s": d_b["dmean_dt"],
                "native_T0_A_C": native["T0_A"], "native_T1_A_C": native["T1_A"], "native_mean_A_C": native["mean_A"],
                "native_T0_B_C": native["T0_B"], "native_T1_B_C": native["T1_B"], "native_mean_B_C": native["mean_B"],
                "native_diff_T0": (native["T0_A"] - native["T0_B"]) if native["T0_A"] is not None and native["T0_B"] is not None else None,
                "native_diff_T1": (native["T1_A"] - native["T1_B"]) if native["T1_A"] is not None and native["T1_B"] is not None else None,
                "native_diff_mean": (native["mean_A"] - native["mean_B"]) if native["mean_A"] is not None and native["mean_B"] is not None else None,
                "common_T0_A_C": interp_a["T0"], "common_T1_A_C": interp_a["T1"], "common_mean_A_C": interp_a["mean"],
                "common_T0_B_C": interp_b["T0"], "common_T1_B_C": interp_b["T1"], "common_mean_B_C": interp_b["mean"],
                "common_diff_T0": (interp_a["T0"] - interp_b["T0"]) if common_valid else None,
                "common_diff_T1": (interp_a["T1"] - interp_b["T1"]) if common_valid else None,
                "common_diff_mean": (interp_a["mean"] - interp_b["mean"]) if common_valid else None,
                "common_valid": common_valid, "invalid_reason_A": interp_a["reason"], "invalid_reason_B": interp_b["reason"],
                "interp_interval_A_ms": interp_a.get("interval_ms"), "interp_interval_B_ms": interp_b.get("interval_ms"),
                "primary_eligible": primary_eligible, "all_unambiguous": all_unambiguous, "ambiguous": ambiguous,
                "high_temp_ge_350": high_temp, "native_mean_temp_C": native_mean_ab,
            })
            matched_rows += 1
            if matched_rows % 100000 == 0:
                print(f"first pass {matched_rows}", flush=True)
    handle.close()
    print(f"first pass written rows={matched_rows} max native-vs-Stage2D temp mismatch={mismatch_max}", flush=True)

    # Second pass: summaries over saved common-time observations.
    # Accumulators keep signed/abs/reduction values per grouping; memory bounded by partitions.
    native_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    common_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    reduction_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    abs_reduction_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    timing_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    corr: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pair_acc: dict[str, dict[str, Any]] = defaultdict(lambda: {"native_mean": [], "common_mean": [], "native_T0": [], "common_T0": [], "native_T1": [], "common_T1": [], "primary_n": 0, "all_matched": 0, "common_valid": 0, "high_temp_n": 0, "ambiguous": 0, "pair_unamb": None, "stability": None, "class": None})
    primary_rate: list[float] = []
    primary_delta_sign: dict[str, list[float]] = defaultdict(list)
    invalid_samples: set[str] = set()

    def labels_for(row: dict[str, str], high_temp_only: bool = False) -> list[tuple[str, str]]:
        labels = []
        if row["primary_eligible"] == "True":
            labels.append(("primary", "primary"))
        if row["all_unambiguous"] == "True":
            labels.append(("all_unambiguous", "all_unambiguous"))
        if row["ambiguous"] == "True":
            labels.append(("ambiguity", "ambiguous"))
        labels.append(("stability", row["stability_group"]))
        labels.append(("class", row["class"]))
        labels.append(("phase", row["phase_group"]))
        labels.append(("label_status", row["label_status"]))
        if row["high_temp_ge_350"] == "True":
            labels.append(("high_temp", ">=350C"))
        labels.append(("all", "all"))
        return labels

    with base_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["common_valid"] != "True":
                invalid_samples.add(row["sample_id"])
                continue
            n_mean = float(row["native_diff_mean"])
            c_mean = float(row["common_diff_mean"])
            n_t0 = float(row["native_diff_T0"])
            c_t0 = float(row["common_diff_T0"])
            n_t1 = float(row["native_diff_T1"])
            c_t1 = float(row["common_diff_T1"])
            delta = float(row["delta_t_A_minus_B_ms"])
            dmean_a = float(row["dmean_dt_A_C_per_s"]) if row["dmean_dt_A_C_per_s"] not in ("", "None") else None
            dmean_b = float(row["dmean_dt_B_C_per_s"]) if row["dmean_dt_B_C_per_s"] not in ("", "None") else None
            dmean = None
            if dmean_a is not None and dmean_b is not None:
                dmean = (dmean_a + dmean_b) / 2.0
            expected_timing = dmean * delta / 1000.0 if dmean is not None else None
            pair_id = row["sample_id"]
            acc = pair_acc[pair_id]
            acc["class"] = row["class"]
            acc["stability"] = row["stability_group"]
            acc["pair_unamb"] = float(row["pair_unambiguous_fraction"])
            acc["all_matched"] += 1
            acc["common_valid"] += 1
            if row["primary_eligible"] == "True":
                acc["primary_n"] += 1
            if row["high_temp_ge_350"] == "True":
                acc["high_temp_n"] += 1
            if row["ambiguous"] == "True":
                acc["ambiguous"] += 1
            acc["native_mean"].append(n_mean); acc["common_mean"].append(c_mean)
            acc["native_T0"].append(n_t0); acc["common_T0"].append(c_t0)
            acc["native_T1"].append(n_t1); acc["common_T1"].append(c_t1)
            for grouping, label in labels_for(row):
                for value, store in ((n_mean, native_groups), (c_mean, common_groups), (n_mean - c_mean, reduction_groups), (abs(n_mean) - abs(c_mean), abs_reduction_groups), (expected_timing, timing_groups)):
                    add_group(store, grouping, label, value)
                add_group(native_groups, grouping, f"{label}|T0", n_t0)
                add_group(common_groups, grouping, f"{label}|T0", c_t0)
                add_group(native_groups, grouping, f"{label}|T1", n_t1)
                add_group(common_groups, grouping, f"{label}|T1", c_t1)
                add_group(reduction_groups, grouping, f"{label}|T0", n_t0 - c_t0)
                add_group(reduction_groups, grouping, f"{label}|T1", n_t1 - c_t1)
                add_group(abs_reduction_groups, grouping, f"{label}|T0", abs(n_t0) - abs(c_t0))
                add_group(abs_reduction_groups, grouping, f"{label}|T1", abs(n_t1) - abs(c_t1))
            if row["primary_eligible"] == "True":
                if dmean is not None:
                    primary_rate.append(abs(dmean))
                primary_delta_sign["positive" if delta > 0 else ("negative" if delta < 0 else "zero")].append(n_mean)
                for name, value in (("delta_t", delta), ("dmean", dmean), ("abs_dmean", abs(dmean) if dmean is not None else None), ("expected_timing", expected_timing), ("native", n_mean), ("common", c_mean), ("timing_effect", n_mean - c_mean)):
                    if value is not None:
                        corr["primary"][name].append(value)
                if dmean is not None and abs(dmean) > 0:
                    corr["primary"]["signed_dmean" if dmean > 0 else "signed_dmean_neg"].append(n_mean)
    print("second pass summaries done", flush=True)

    # Per-pair summaries.
    pair_rows = []
    for pair_id, acc in sorted(pair_acc.items()):
        pair_rows.append({
            "sample_id": pair_id, "class": acc["class"], "stability_group": acc["stability"],
            "pair_unambiguous_fraction": acc["pair_unamb"], "matched_observations": acc["all_matched"],
            "common_time_valid": acc["common_valid"], "primary_observations": acc["primary_n"],
            "ambiguous_observations": acc["ambiguous"], "high_temp_ge_350_observations": acc["high_temp_n"],
            "native_mean_diff_stats": json.dumps(summarize_diff(acc["native_mean"])),
            "common_mean_diff_stats": json.dumps(summarize_diff(acc["common_mean"])),
            "native_T0_stats": json.dumps(summarize_diff(acc["native_T0"])),
            "common_T0_stats": json.dumps(summarize_diff(acc["common_T0"])),
            "native_T1_stats": json.dumps(summarize_diff(acc["native_T1"])),
            "common_T1_stats": json.dumps(summarize_diff(acc["common_T1"])),
            "abs_mean_reduction_mean": round(statistics.fmean([abs(a) - abs(b) for a, b in zip(acc["native_mean"], acc["common_mean"])]), 6),
        })
    write_csv(out / "per_pair_temperature_timing_summary.csv", pair_rows)

    # Group summaries in long form.
    group_rows = []
    for grouping in sorted({k[0] for k in native_groups}):
        labels = sorted({k[1] for k in native_groups if k[0] == grouping})
        for label in labels:
            if "|" in label:
                continue
            nvals = native_groups[(grouping, label)]
            cvals = common_groups[(grouping, label)]
            absred = abs_reduction_groups[(grouping, label)]
            red = reduction_groups[(grouping, label)]
            if not nvals:
                continue
            group_rows.append({
                "grouping": grouping, "group": label, "n": len(nvals),
                "native_stats": json.dumps(summarize_diff(nvals)), "common_stats": json.dumps(summarize_diff(cvals)) if cvals else json.dumps({"n": 0}),
                "abs_reduction_mean": round(statistics.fmean(absred), 6) if absred else None,
                "abs_reduction_median": round(statistics.median(absred), 6) if absred else None,
                "timing_effect_mean": round(statistics.fmean(red), 6) if red else None,
            })
            for channel in ("T0", "T1"):
                ng = native_groups.get((grouping, f"{label}|{channel}"), [])
                cg = common_groups.get((grouping, f"{label}|{channel}"), [])
                ar = abs_reduction_groups.get((grouping, f"{label}|{channel}"), [])
                group_rows.append({
                    "grouping": grouping, "group": f"{label}|{channel}", "n": len(ng),
                    "native_stats": json.dumps(summarize_diff(ng)), "common_stats": json.dumps(summarize_diff(cg)) if cg else json.dumps({"n": 0}),
                    "abs_reduction_mean": round(statistics.fmean(ar), 6) if ar else None,
                    "abs_reduction_median": round(statistics.median(ar), 6) if ar else None,
                    "timing_effect_mean": None,
                })
    write_csv(out / "temperature_timing_group_summary.csv", group_rows)

    # Primary detailed decomposition by channel.
    primary_decomp = {}
    for channel in ("T0", "T1", "mean"):
        nvals = native_groups[("primary", f"primary|{channel}")] if channel != "mean" else native_groups[("primary", "primary")]
        cvals = common_groups[("primary", f"primary|{channel}")] if channel != "mean" else common_groups[("primary", "primary")]
        red_abs = abs_reduction_groups[("primary", f"primary|{channel}")] if channel != "mean" else abs_reduction_groups[("primary", "primary")]
        red = reduction_groups[("primary", f"primary|{channel}")] if channel != "mean" else reduction_groups[("primary", "primary")]
        n = len(nvals)
        if n:
            var_native = statistics.pvariance(nvals) if n > 1 else 0.0
            var_common = statistics.pvariance(cvals) if n > 1 else 0.0
            energy_native = statistics.fmean([v * v for v in nvals])
            energy_common = statistics.fmean([v * v for v in cvals])
            primary_decomp[channel] = {
                "n": n, "native": summarize_diff(nvals), "common_time": summarize_diff(cvals),
                "abs_reduction_mean": round(statistics.fmean(red_abs), 6), "abs_reduction_median": round(statistics.median(red_abs), 6),
                "abs_reduction_p10": round(quantiles(red_abs)["p10"], 6), "abs_reduction_p90": round(quantiles(red_abs)["p90"], 6),
                "signed_change_common_minus_native_mean": round(statistics.fmean(red), 6),
                "variance_explained": round(1 - var_common / var_native, 6) if var_native > 0 else None,
                "relative_residual_energy_explained": round(1 - energy_common / energy_native, 6) if energy_native > 0 else None,
            }
    # Correlations on primary.
    primary_corr = {}
    names = sorted(corr["primary"].keys())
    for a in ("delta_t", "dmean", "abs_dmean", "expected_timing"):
        if a not in corr["primary"]:
            continue
        row_corr = {}
        for b in ("native", "common", "timing_effect"):
            if b in corr["primary"]:
                # align lists by position; all primary lists built together except abs/sign extras; use common length
                n = min(len(corr["primary"][a]), len(corr["primary"][b]))
                row_corr[b] = round(pearson(corr["primary"][a][:n], corr["primary"][b][:n]), 6) if n > 2 else None
        primary_corr[a] = row_corr
    # Additional direct correlations: native/common vs delta, dmean.
    direct_corr = {}
    for target in ("native", "common", "timing_effect"):
        for source in ("delta_t", "dmean", "abs_dmean", "expected_timing"):
            if target in corr["primary"] and source in corr["primary"]:
                n = min(len(corr["primary"][target]), len(corr["primary"][source]))
                direct_corr[f"{target}_vs_{source}"] = round(pearson(corr["primary"][target][:n], corr["primary"][source][:n]), 6) if n > 2 else None
    avg_timing_effect = statistics.fmean(timing_groups[("primary", "primary")]) if timing_groups.get(("primary", "primary")) else None
    abs_timing_effect = quantiles([abs(v) for v in timing_groups.get(("primary", "primary"), [])])
    signed_timing_effect = quantiles(timing_groups.get(("primary", "primary"), []))

    # Thermal regime sensitivity (quantile-based, data-derived; no universal absolute threshold).
    rate_q = quantiles(primary_rate) if primary_rate else {}
    plateau_threshold = rate_q.get("p10")
    transition_threshold = rate_q.get("p90")
    # Use Q1/Q3 as robust plateau/transition definitions; p10/p90 are also reported.
    q1 = quantiles(primary_rate).get("p25") if primary_rate else None
    q3 = quantiles(primary_rate).get("p75") if primary_rate else None
    if primary_rate:
        # quantiles() currently has p10/p50/p90 only; compute Q1/Q3 explicitly by sorted list.
        srates = sorted(primary_rate)
        q1 = srates[int(0.25 * (len(srates) - 1))]
        q3 = srates[int(0.75 * (len(srates) - 1))]
    regime_rows = []
    with base_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        regime_acc = defaultdict(lambda: {"native": [], "common": [], "red": []})
        delta_acc = defaultdict(lambda: {"native": [], "common": [], "red": []})
        for row in reader:
            if row["common_valid"] != "True" or row["primary_eligible"] != "True":
                continue
            dmean_a = float(row["dmean_dt_A_C_per_s"]); dmean_b = float(row["dmean_dt_B_C_per_s"])
            dmean = (dmean_a + dmean_b) / 2.0
            rate = abs(dmean)
            regime = "transition_fast" if rate >= q3 else ("plateau_slow" if rate <= q1 else "intermediate")
            if rate >= q3:
                regime += "_heating" if dmean > 0 else "_cooling"
            native = float(row["native_diff_mean"]); common = float(row["common_diff_mean"])
            delta_ms = float(row["delta_t_A_minus_B_ms"])
            for key in (regime, f"sign_{'heating' if dmean > 0 else 'cooling' if dmean < 0 else 'near_zero'}"):
                regime_acc[key]["native"].append(native); regime_acc[key]["common"].append(common); regime_acc[key]["red"].append(abs(native) - abs(common))
            mag = abs(delta_ms)
            dbin = "delta_0_10ms" if mag <= 10 else ("delta_10_25ms" if mag <= 25 else ("delta_25_50ms" if mag <= 50 else "delta_gt_50ms"))
            delta_acc[dbin]["native"].append(native); delta_acc[dbin]["common"].append(common); delta_acc[dbin]["red"].append(abs(native) - abs(common))
            # High-temperature separate within regimes.
            if row["high_temp_ge_350"] == "True":
                regime_acc[f"high_temp|{regime}"]["native"].append(native); regime_acc[f"high_temp|{regime}"]["common"].append(common); regime_acc[f"high_temp|{regime}"]["red"].append(abs(native) - abs(common))
    for name, acc in sorted(regime_acc.items()):
        if not acc["native"]:
            continue
        regime_rows.append({"grouping": "thermal_regime_quantile_primary", "group": name, "n": len(acc["native"]), "native_mean_abs": round(statistics.fmean(abs(v) for v in acc["native"]), 6), "common_mean_abs": round(statistics.fmean(abs(v) for v in acc["common"]), 6), "abs_reduction_mean": round(statistics.fmean(acc["red"]), 6), "signed_native_mean": round(statistics.fmean(acc["native"]), 6), "signed_common_mean": round(statistics.fmean(acc["common"]), 6)})
    for name, acc in sorted(delta_acc.items()):
        if not acc["native"]:
            continue
        regime_rows.append({"grouping": "delta_t_magnitude_primary", "group": name, "n": len(acc["native"]), "native_mean_abs": round(statistics.fmean(abs(v) for v in acc["native"]), 6), "common_mean_abs": round(statistics.fmean(abs(v) for v in acc["common"]), 6), "abs_reduction_mean": round(statistics.fmean(acc["red"]), 6), "signed_native_mean": round(statistics.fmean(acc["native"]), 6), "signed_common_mean": round(statistics.fmean(acc["common"]), 6)})
    write_csv(out / "thermal_regime_and_delta_sensitivity.csv", regime_rows)

    summary = {
        "schema": "stage2e_pack2_temperature_timing_decomposition_v1",
        "created_at_utc": utc_now(),
        "pack": "Pack_2",
        "n_pairs": len(pair_acc),
        "n_raw_files": len(pair_acc) * 2,
        "matched_observations_processed": matched_rows,
        "native_vs_stage2d_temperature_max_abs_mismatch": mismatch_max,
        "primary_definition": "unambiguous Stage 2D observation AND pair unambiguous fraction >=0.5 AND label_status labeled_match; excludes predominantly ambiguous pairs and label mismatch/unlabeled observations",
        "sensitivity_definition": "all unambiguous; ambiguous; stable/moderate/unstable; phase; class; high temperature; label mismatch/unlabeled kept separate",
        "method": {
            "source": "Stage 2D aligned_timestamp_records.csv; raw Timestamp/Chip_T0_C/Chip_T1_C re-streamed only to recover full neighbouring sensor sequences needed for true local derivatives and common-time interpolation",
            "derivatives": "actual-neighbour central difference dT/dt in C/s using consecutive unique timestamps; one-sided only at sequence edges; separate T0/T1/mean; no constant-cadence assumption",
            "common_time": "t_ref=(tA+tB)/2; piecewise-linear interpolation inside a real bracketing interval; no extrapolation; both neighbours must have valid T0/T1; bracket interval <=150 ms; original values/timestamps unchanged",
            "method_A": "native T_A(tA)-T_B(tB)",
            "method_B": "common-time T_A(t_ref)-T_B(t_ref) on the same matched observations where both sensors satisfy interpolation constraints",
            "timing_model": "expected timing effect = mean(dT_A/dt,dT_B/dt) * (tA-tB)/1000; signed convention A-B; descriptive, not used to tune alignment",
            "regime": "quantile-based plateau_slow (|dmean| <= Q1), intermediate, transition_fast (>= Q3), split by heating/cooling sign; no universal absolute threshold",
            "sign_convention": "temperature difference = A - B; delta_t = tA - tB; negative means A earlier than B (or A colder, depending metric)",
            "no_temperature_based_alignment": True,
        },
        "excluded_common_time": {"counts_by_reason": dict(invalid_reasons), "sample_ids_affected": len(invalid_samples), "sample_ids": sorted(invalid_samples)},
        "primary_decomposition": primary_decomp,
        "primary_timing_effect": {"mean": avg_timing_effect, "signed": signed_timing_effect, "absolute": abs_timing_effect},
        "primary_correlations": direct_corr,
        "primary_rate_quantiles": {"q1": q1, "q3": q3, "p10": rate_q.get("p10"), "p50": rate_q.get("p50"), "p90": rate_q.get("p90")},
        "group_summary": group_rows,
        "regime_delta_sensitivity": regime_rows,
        "checks": {
            "all_415_pairs_processed": len(pair_acc) == 415,
            "matched_observations_processed": matched_rows,
            "native_vs_stage2d_max_abs_mismatch": mismatch_max,
            "primary_common_valid_observations": primary_decomp.get("mean", {}).get("n"),
            "primary_sample_ids": sum(1 for a in pair_acc.values() if a["primary_n"] > 0),
            "all_unambiguous_common_valid_observations": len(native_groups.get(("all_unambiguous", "all_unambiguous"), [])),
            "ambiguous_common_valid_observations": len(native_groups.get(("ambiguity", "ambiguous"), [])),
            "common_time_excluded_observations": matched_rows - sum(a["common_valid"] for a in pair_acc.values()),
            "raw_files_modified": False,
            "stage2a_stage2b_stage2c_stage2d_artifacts_modified": False,
            "production_pipeline_modified": False,
            "model_training_run": False,
            "temperature_based_alignment_tuning": False,
            "no_rounding_shift_interpolation_for_timestamps": True,
            "interpolation_only_in_bracketing_interval": True,
            "max_interpolation_interval_ms": MAX_INTERP_INTERVAL_MS,
            "no_numpy_scipy_sklearn": True,
        },
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
            "stage2a_pair_summary": {"path": str(STAGE2A_PAIR_SUMMARY), "sha256": sha256_file(STAGE2A_PAIR_SUMMARY)},
            "stage2d_aligned": {"path": str(STAGE2D_ALIGNED), "sha256": sha256_file(STAGE2D_ALIGNED)},
            "stage2d_pair": {"path": str(STAGE2D_PAIR), "sha256": sha256_file(STAGE2D_PAIR)},
            "stage2d_summary": {"path": str(STAGE2D_SUMMARY), "sha256": sha256_file(STAGE2D_SUMMARY)},
            "stage2a_script": {"path": str(STAGE2A_SCRIPT), "sha256": sha256_file(STAGE2A_SCRIPT)},
            "stage2b_script": {"path": str(STAGE2B_SCRIPT), "sha256": sha256_file(STAGE2B_SCRIPT)},
            "stage2c_script": {"path": str(STAGE2C_SCRIPT), "sha256": sha256_file(STAGE2C_SCRIPT)},
            "stage2d_script": {"path": str(STAGE2D_SCRIPT), "sha256": sha256_file(STAGE2D_SCRIPT)},
            "organizer_q14": {"path": str(Q14_DOC), "sha256": sha256_file(Q14_DOC)},
        },
        "environment": {"python": sys.version, "platform": platform.platform()},
        "limitations": [
            "Primary physical sample excludes 75 pairs with unambiguous fraction <0.5 and label mismatch/unlabeled observations; all-unambiguous and ambiguous sensitivity separate.",
            "Common-time and derivatives are research calculations only; no production temperature or timestamp correction.",
            "Common-time interpolation is limited to a real 150 ms bracketing interval; edge/outside/gap observations excluded with reasons.",
            "Temperature differences are raw physical sensor/heater differences at aligned record moments; regression/correlation is descriptive, not causal proof.",
            "No target labels, no model training, no alignment tuning by temperature, no raw/stage2A-2D/cache change.",
        ],
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(out / "temperature_timing_decomposition_summary.json", summary)
    write_json(out / "inputs_hashes.json", summary["inputs"])
    print(json.dumps({"out": str(out), "primary": primary_decomp, "primary_timing_effect": summary["primary_timing_effect"], "primary_correlations": direct_corr, "rate_quantiles": summary["primary_rate_quantiles"]}, indent=2, ensure_ascii=False))
    print("REPORT_TO_BE_WRITTEN_BY_ANALYST", str(report_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
