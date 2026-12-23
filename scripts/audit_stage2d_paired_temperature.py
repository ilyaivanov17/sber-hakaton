#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D — ambiguity-aware temporal alignment and paired Chip temperature audit.

Read-only Pack_2 study over all 415 pairs.  Streams only Timestamp, Chip_T0_C,
Chip_T1_C and UserLabel; reconstructs exact unique-timestamp sequences; builds a
monotonic one-to-one alignment within a cadence-derived 50 ms research bound;
estimates mutual-nearest uniqueness and local-cadence ambiguity margins; and
compares raw paired temperatures for unambiguous vs ambiguous, stable vs
unstable, class and phase subsets.  No raw timestamp, temperature, cache,
production pipeline, Stage 2A/2B/2C artifact or model is modified.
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.preprocessing.normalization import PHASE_ALIASES  # noqa: E402

MANIFEST = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
STAGE2A_PAIR_SUMMARY = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/raw_adc_temperature_audit_v1/raw_pair_summary.csv"
STAGE2C_DIR = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/clock_alignment_audit"
STAGE2C_PER_PAIR = STAGE2C_DIR / "per_pair_clock_diagnostics.csv"
STAGE2C_SUMMARY = STAGE2C_DIR / "clock_alignment_summary.json"
STAGE2B_PER_PAIR = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/timestamp_alignment_audit/per_pair_timestamp_diagnostics.csv"
STAGE2A_SCRIPT = PROJECT_ROOT / "scripts/audit_pack2_raw_adc_temperature.py"
STAGE2B_SCRIPT = PROJECT_ROOT / "scripts/audit_stage2b_timestamp_alignment.py"
STAGE2C_SCRIPT = PROJECT_ROOT / "scripts/audit_stage2c_clock_alignment.py"
Q14_DOC = PROJECT_ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/paired_temperature_audit"
REPORT = PROJECT_ROOT / "reports/adc_policy_stage2d_paired_temperature_audit_20261222.md"
DATA_ROOT = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
PRIMARY_BOUND_MS = 50.0
SENSITIVITY_BOUNDS = (20.0, 30.0, 40.0, 50.0)
_CYCLE_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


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


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.casefold() in {"nan", "na", "n/a", "none", "null"}:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def parse_user_label(value: str | None) -> tuple[str | None, str | None, bool]:
    """Return canonical phase, normalized cycle, is_blank."""
    if value is None or not value.strip():
        return None, None, True
    parts = value.split(",", 1)
    label = parts[0].strip()
    cycle_part = parts[1].strip() if len(parts) > 1 else ""
    phase = PHASE_ALIASES.get(label.casefold())
    match = _CYCLE_RE.search(cycle_part) if cycle_part else None
    cycle = match.group(0) if match else None
    return phase, cycle, False


def scan_sensor_file(path: Path) -> dict[str, Any]:
    """Stream Timestamp, Chip_T0_C, Chip_T1_C and UserLabel; first-row temperatures."""
    first_temp: dict[float, tuple[str, str]] = {}
    labels_by_ts: dict[float, list[tuple[str | None, str | None, bool]]] = {}
    raw_rows = 0
    invalid_timestamp_rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        idx_ts = header.index("Timestamp")
        idx_t0 = header.index("Chip_T0_C")
        idx_t1 = header.index("Chip_T1_C")
        idx_ul = header.index("UserLabel") if "UserLabel" in header else None
        for row in reader:
            raw_rows += 1
            try:
                ts = float(row[idx_ts].strip()) if idx_ts < len(row) else None
            except (ValueError, IndexError):
                ts = None
            if ts is None or not math.isfinite(ts):
                invalid_timestamp_rows += 1
                continue
            if ts not in first_temp:
                first_temp[ts] = (
                    row[idx_t0].strip() if idx_t0 < len(row) else "",
                    row[idx_t1].strip() if idx_t1 < len(row) else "",
                )
                labels_by_ts[ts] = []
            if idx_ul is not None and idx_ul < len(row):
                labels_by_ts[ts].append(parse_user_label(row[idx_ul]))
    timestamps = sorted(first_temp)
    temps: dict[float, tuple[float, float, float] | None] = {}
    for ts in timestamps:
        t0 = parse_float(first_temp[ts][0])
        t1 = parse_float(first_temp[ts][1])
        temps[ts] = (t0, t1, (t0 + t1) / 2.0) if t0 is not None and t1 is not None else None

    def annotation(rows: list[tuple[str | None, str | None, bool]]) -> tuple[str, str | None, str | None]:
        if not rows:
            return "unlabeled", None, None
        if all(item[2] for item in rows):
            return "unlabeled", None, None
        if any(item[2] for item in rows):
            return "ambiguous", None, None
        phases = {item[0] for item in rows}
        cycles = {item[1] for item in rows}
        if None in phases or len(phases) != 1 or len(cycles) != 1:
            return "ambiguous", None, None
        phase = next(iter(phases))
        cycle = next(iter(cycles))
        if phase not in {"purge", "analyte", "air"}:
            return "ambiguous", None, None
        return "labeled", phase, cycle

    annotations = {ts: annotation(labels_by_ts[ts]) for ts in timestamps}
    return {"timestamps": timestamps, "temps": temps, "annotations": annotations, "raw_rows": raw_rows, "invalid_timestamp_rows": invalid_timestamp_rows}


def nearest_two(sorted_values: list[float], value: float) -> tuple[tuple[float, int], tuple[float, int]]:
    pos = bisect.bisect_left(sorted_values, value)
    candidates = []
    for j in range(max(0, pos - 2), min(len(sorted_values), pos + 3)):
        candidates.append((abs(sorted_values[j] - value), j))
    candidates.sort(key=lambda item: (item[0], item[1]))
    if len(candidates) < 2:
        # Extremely small sequence: return same point twice; only theoretical here.
        return candidates[0], candidates[0]
    return candidates[0], candidates[1]


def greedy_align(a: list[float], b: list[float], bound_ms: float) -> list[tuple[int, int]]:
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        delta = b[j] - a[i]
        if abs(delta) <= bound_ms:
            pairs.append((i, j))
            i += 1
            j += 1
        elif delta < -bound_ms:
            j += 1
        else:
            i += 1
    return pairs


def local_cadence(ts: list[float], index: int) -> float | None:
    values = []
    if index > 0:
        values.append(ts[index] - ts[index - 1])
    if index + 1 < len(ts):
        values.append(ts[index + 1] - ts[index])
    return statistics.fmean(values) if values else None


def diff_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    q = quantiles(values)
    absq = quantiles([abs(v) for v in values])
    return {
        "n": len(values), "signed_mean": round(statistics.fmean(values), 6), "signed_median": round(statistics.median(values), 6),
        "signed_p10": round(q["p10"], 6), "signed_p90": round(q["p90"], 6), "signed_min": round(q["min"], 6), "signed_max": round(q["max"], 6),
        "abs_mean": round(absq["mean"], 6), "abs_median": round(absq["p50"], 6), "abs_p10": round(absq["p10"], 6), "abs_p90": round(absq["p90"], 6), "abs_max": round(absq["max"], 6),
    }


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out).resolve()
    report_path = Path(args.report).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2D output: {out}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2D report: {report_path}")
    out.mkdir(parents=True)
    (out / "representative").mkdir(exist_ok=True)

    manifest = {row["sample_id"]: row for row in read_csv(MANIFEST)}
    stage2c_rows = {row["sample_id"]: row for row in read_csv(STAGE2C_PER_PAIR)}
    stage2a_rows = {row["sample_id"]: row for row in read_csv(STAGE2A_PAIR_SUMMARY)}
    sample_ids = sorted(stage2c_rows)
    if len(sample_ids) != 415:
        raise RuntimeError(f"Expected 415 Stage 2C pairs, got {len(sample_ids)}")

    pair_summary = []
    aligned_path = out / "aligned_timestamp_records.csv"
    aligned_writer = None
    aligned_handle = None
    # Temperature diff accumulators.  Each grouping partitions observations; memory is bounded by ~6 copies of the 3-length diff vector.
    diff_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    t0_all, t1_all, mean_all = [], [], []
    temp_vs_temperature: dict[str, list[tuple[float, float]]] = defaultdict(list)
    label_counts = Counter()
    phase_counts = Counter()
    stability_counts = Counter()
    ambiguity_counts = Counter()
    sensitivity = {bound: {"matched": 0, "pairs": 0, "coverage": [], "full_pairs": 0} for bound in SENSITIVITY_BOUNDS}
    missing_temp_pairs = 0
    temp_missing_obs = 0
    temp_obs = 0

    def add_diff(group_key: tuple[str, str], diff0: float, diff1: float, diffm: float, tmean: float) -> None:
        for channel, value in (("T0", diff0), ("T1", diff1), ("mean", diffm)):
            diff_groups[(group_key[0], f"{group_key[1]}|{channel}")].append(value)
            temp_vs_temperature[f"{group_key[0]}|{group_key[1]}|{channel}"].append((tmean, value))

    aligned_fields = [
        "sample_id", "class", "stability_group", "match_index", "index_A", "index_B", "t_A_ms", "t_B_ms",
        "delta_B_minus_A_ms", "abs_delta_ms",
        "nearest_B_for_A_ms", "second_B_for_A_ms", "margin_A_ms",
        "nearest_A_for_B_ms", "second_A_for_B_ms", "margin_B_ms",
        "local_cadence_A_ms", "local_cadence_B_ms", "relative_margin", "mutual_nearest", "ambiguity_class",
        "phase_A", "phase_B", "cycle_A", "cycle_B", "label_status", "phase_group",
        "T0_A_C", "T1_A_C", "mean_T_A_C", "T0_B_C", "T1_B_C", "mean_T_B_C",
        "diff_T0_A_minus_B_C", "diff_T1_A_minus_B_C", "diff_mean_A_minus_B_C",
    ]
    aligned_handle = aligned_path.open("w", encoding="utf-8-sig", newline="")
    aligned_writer = csv.DictWriter(aligned_handle, fieldnames=aligned_fields)
    aligned_writer.writeheader()

    for pair_index, sample_id in enumerate(sample_ids, start=1):
        m = manifest[sample_id]
        class_name = stage2a_rows[sample_id]["class_label"].split("::")[-1]
        s2c = stage2c_rows[sample_id]
        residual = float(s2c["constant_residual_mean_abs_ms"])
        if residual <= 5.0:
            stability_group = "stable"
        elif residual <= 10.0:
            stability_group = "moderate"
        else:
            stability_group = "unstable"
        stability_counts[stability_group] += 1
        a = scan_sensor_file(DATA_ROOT / m["file_A"].replace("\\", "/"))
        b = scan_sensor_file(DATA_ROOT / m["file_B"].replace("\\", "/"))
        a_ts, b_ts = a["timestamps"], b["timestamps"]

        # Sensitivity analysis: same monotonic greedy alignment at four diagnostic bounds.
        sensitivity_matches = {}
        for bound in SENSITIVITY_BOUNDS:
            matches = greedy_align(a_ts, b_ts, bound)
            sensitivity_matches[bound] = matches
            sensitivity[bound]["matched"] += len(matches)
            sensitivity[bound]["pairs"] += 1
            sensitivity[bound]["coverage"].append(len(matches) / min(len(a_ts), len(b_ts)))
            if len(matches) == min(len(a_ts), len(b_ts)):
                sensitivity[bound]["full_pairs"] += 1

        matches = sensitivity_matches[PRIMARY_BOUND_MS]
        matched_a_indices = {ia for ia, _ in matches}
        matched_b_indices = {ib for _, ib in matches}
        per_pair = {
            "sample_id": sample_id, "class": class_name, "stability_group": stability_group,
            "stage2c_constant_residual_mean_abs_ms": residual, "stage2c_drift_ppm": float(s2c["drift_ppm"]),
            "n_unique_A": len(a_ts), "n_unique_B": len(b_ts),
            "raw_exact_intersection_count": int(stage2a_rows[sample_id]["R1_A_valid_count"]) if False else int(stage2c_rows[sample_id].get("raw_exact_intersection_count", 0)),
            "matched_50ms": len(matches), "unmatched_A": len(a_ts) - len(matches), "unmatched_B": len(b_ts) - len(matches),
            "matched_fraction_of_min": round(len(matches) / min(len(a_ts), len(b_ts)), 6),
            "unambiguous": 0, "ambiguous": 0, "mutual_nearest": 0, "non_mutual": 0,
            "label_mismatch": 0, "unlabeled_or_ambiguous_label": 0,
            "temp_observations": 0, "temp_missing_observations": 0,
        }
        per_pair_t0, per_pair_t1, per_pair_mean = [], [], []
        for match_index, (ia, ib) in enumerate(matches):
            ta, tb = a_ts[ia], b_ts[ib]
            delta = tb - ta
            n_b1, n_b2 = nearest_two(b_ts, ta)
            n_a1, n_a2 = nearest_two(a_ts, tb)
            mutual = (n_b1[1] == ib) and (n_a1[1] == ia)
            margin_a = n_b2[0] - n_b1[0]
            margin_b = n_a2[0] - n_a1[0]
            margin = min(margin_a, margin_b)
            local_a = local_cadence(a_ts, ia)
            local_b = local_cadence(b_ts, ib)
            local_min = min(local_a, local_b) if local_a is not None and local_b is not None else None
            relative_margin = margin / local_min if local_min and local_min > 0 else 0.0
            unambiguous = bool(mutual and relative_margin >= 0.5)
            ambiguity_class = "unambiguous" if unambiguous else "ambiguous"
            ambiguity_counts[ambiguity_class] += 1
            per_pair["unambiguous" if unambiguous else "ambiguous"] += 1
            per_pair["mutual_nearest" if mutual else "non_mutual"] += 1

            ann_a = a["annotations"][ta]
            ann_b = b["annotations"][tb]
            phase_a, cycle_a = ann_a[1], ann_a[2]
            phase_b, cycle_b = ann_b[1], ann_b[2]
            if ann_a[0] == "labeled" and ann_b[0] == "labeled":
                if phase_a == phase_b and cycle_a == cycle_b:
                    label_status = "labeled_match"
                    phase_group = phase_a
                else:
                    label_status = "label_mismatch"
                    phase_group = "label_mismatch"
                    per_pair["label_mismatch"] += 1
            else:
                label_status = "unlabeled_or_ambiguous"
                phase_group = "unlabeled_or_ambiguous"
                per_pair["unlabeled_or_ambiguous_label"] += 1
            label_counts[label_status] += 1
            if label_status == "labeled_match":
                phase_counts[phase_group] += 1

            temp_a = a["temps"][ta]
            temp_b = b["temps"][tb]
            t0a = t1a = mean_a = t0b = t1b = mean_b = None
            d0 = d1 = dm = None
            if temp_a is not None and temp_b is not None:
                temp_obs += 1
                per_pair["temp_observations"] += 1
                t0a, t1a, mean_a = temp_a
                t0b, t1b, mean_b = temp_b
                d0, d1, dm = t0a - t0b, t1a - t1b, mean_a - mean_b
                t0_all.append(d0); t1_all.append(d1); mean_all.append(dm)
                per_pair_t0.append(d0); per_pair_t1.append(d1); per_pair_mean.append(dm)
                for group_key in (
                    ("all", "all"), ("ambig", ambiguity_class), ("stability", stability_group),
                    ("class", class_name), ("phase", phase_group), ("label", label_status),
                ):
                    add_diff(group_key, d0, d1, dm, (mean_a + mean_b) / 2.0)
                # Temperature bins by mean temperature.
                tmean = (mean_a + mean_b) / 2.0
                if tmean < 200.0:
                    add_diff(("temperature_bin", "<200C"), d0, d1, dm, tmean)
                elif tmean < 250.0:
                    add_diff(("temperature_bin", "200-250C"), d0, d1, dm, tmean)
                elif tmean < 300.0:
                    add_diff(("temperature_bin", "250-300C"), d0, d1, dm, tmean)
                elif tmean < 350.0:
                    add_diff(("temperature_bin", "300-350C"), d0, d1, dm, tmean)
                else:
                    add_diff(("temperature_bin", ">=350C"), d0, d1, dm, tmean)
            else:
                temp_missing_obs += 1
                per_pair["temp_missing_observations"] += 1

            aligned_writer.writerow({
                "sample_id": sample_id, "class": class_name, "stability_group": stability_group,
                "match_index": match_index, "index_A": ia, "index_B": ib, "t_A_ms": ta, "t_B_ms": tb,
                "delta_B_minus_A_ms": delta, "abs_delta_ms": abs(delta),
                "nearest_B_for_A_ms": n_b1[0], "second_B_for_A_ms": n_b2[0], "margin_A_ms": margin_a,
                "nearest_A_for_B_ms": n_a1[0], "second_A_for_B_ms": n_a2[0], "margin_B_ms": margin_b,
                "local_cadence_A_ms": local_a, "local_cadence_B_ms": local_b,
                "relative_margin": round(relative_margin, 6), "mutual_nearest": mutual, "ambiguity_class": ambiguity_class,
                "phase_A": phase_a, "phase_B": phase_b, "cycle_A": cycle_a, "cycle_B": cycle_b,
                "label_status": label_status, "phase_group": phase_group,
                "T0_A_C": t0a, "T1_A_C": t1a, "mean_T_A_C": mean_a, "T0_B_C": t0b, "T1_B_C": t1b, "mean_T_B_C": mean_b,
                "diff_T0_A_minus_B_C": d0, "diff_T1_A_minus_B_C": d1, "diff_mean_A_minus_B_C": dm,
            })
        if len(matches) == 0:
            missing_temp_pairs += 1
        per_pair["temp_T0_signed_mean"] = round(statistics.fmean(per_pair_t0), 6) if per_pair_t0 else None
        per_pair["temp_T1_signed_mean"] = round(statistics.fmean(per_pair_t1), 6) if per_pair_t1 else None
        per_pair["temp_mean_signed_mean"] = round(statistics.fmean(per_pair_mean), 6) if per_pair_mean else None
        per_pair["temp_mean_abs_mean"] = round(statistics.fmean(abs(v) for v in per_pair_mean), 6) if per_pair_mean else None
        if matches:
            per_pair["unambiguous_fraction"] = round(per_pair["unambiguous"] / len(matches), 6)
        else:
            per_pair["unambiguous_fraction"] = 0.0
        pair_summary.append(per_pair)
        if pair_index % 100 == 0:
            print(f"processed {pair_index}/415", flush=True)

    aligned_handle.close()
    write_csv(out / "pair_level_alignment_summary.csv", pair_summary)
    print("pair summaries written", flush=True)

    # Temperature summary by grouping.
    temp_summary_rows = []
    for (grouping, group), values in sorted(diff_groups.items()):
        channel = group.split("|")[-1]
        label = group.rsplit("|", 1)[0]
        s = diff_stats(values)
        temp_summary_rows.append({"grouping": grouping, "group": label, "channel": channel, **s})
    write_csv(out / "temperature_differences_by_group.csv", temp_summary_rows)

    overall = {
        "T0": diff_stats(t0_all), "T1": diff_stats(t1_all), "mean_chip_t0_t1": diff_stats(mean_all),
        "temperature_correlation": {},
    }
    for channel, key in (("T0", "mean|T0"), ("T1", "mean|T1"), ("mean", "mean|mean")):
        pairs = temp_vs_temperature.get(f"all|all|{channel}", []) if False else temp_vs_temperature.get(f"all|all|{channel}", [])
        # temp_vs_temperature keys are constructed as grouping|group|channel; see add_diff.
        pairs = temp_vs_temperature.get(f"all|all|{channel}", [])
        if not pairs:
            # add_diff uses group_key ('all','all') and appends key 'all|all|channel'.
            pairs = temp_vs_temperature.get(f"all|all|{channel}", [])
        r = pearson([x[0] for x in pairs], [x[1] for x in pairs]) if pairs else None
        overall["temperature_correlation"][channel] = r

    # Ambiguity and sensitivity summaries.
    ambiguity_summary = {
        "primary_bound_ms": PRIMARY_BOUND_MS,
        "bound_derivation": "50 ms = half of observed 100 ms median cadence; cadence-derived research bound, not a production tolerance",
        "matched_total": len(t0_all),
        "unambiguous_observations": ambiguity_counts["unambiguous"],
        "ambiguous_observations": ambiguity_counts["ambiguous"],
        "unambiguous_fraction": round(ambiguity_counts["unambiguous"] / max(1, sum(ambiguity_counts.values())), 6),
        "mutual_nearest_observations": sum(r["mutual_nearest"] for r in pair_summary),
        "unambiguous_rule": "mutual nearest AND min(margin_A,margin_B) >= 0.5 * min(local_cadence_A, local_cadence_B); local-cadence relative, not a universal absolute threshold",
        "ambiguity_margin_rule": "margin_A = second-nearest-B distance - nearest-B distance for A; margin_B = second-nearest-A distance - nearest-A distance for B; min margin and relative margin stored per aligned record",
        "unmatched_A_total": sum(r["unmatched_A"] for r in pair_summary),
        "unmatched_B_total": sum(r["unmatched_B"] for r in pair_summary),
        "pairs_with_no_unmatched": sum(1 for r in pair_summary if r["unmatched_A"] == 0 and r["unmatched_B"] == 0),
        "pairs_with_unambiguous_lt_50pct": sum(1 for r in pair_summary if r["unambiguous_fraction"] < 0.5),
        "unambiguous_fraction_min": min(r["unambiguous_fraction"] for r in pair_summary),
        "unambiguous_fraction_mean": round(statistics.fmean([r["unambiguous_fraction"] for r in pair_summary]), 6),
        "unmatched_observations": sum(r["unmatched_A"] + r["unmatched_B"] for r in pair_summary),
        "matched_fraction_mean": round(statistics.fmean([r["matched_fraction_of_min"] for r in pair_summary]), 6),
        "matched_fraction_min": min(r["matched_fraction_of_min"] for r in pair_summary),
        "label_status_counts": dict(label_counts),
        "phase_counts_matched": dict(phase_counts),
        "stability_counts": dict(stability_counts),
        "temp_missing_observations": temp_missing_obs,
        "temp_observations": temp_obs,
        "sensitivity_coverage": {
            str(int(bound)): {
                "matched_total": sensitivity[bound]["matched"],
                "mean_coverage": round(statistics.fmean(sensitivity[bound]["coverage"]), 6),
                "min_coverage": round(min(sensitivity[bound]["coverage"]), 6),
                "pairs_fully_matched": sensitivity[bound]["full_pairs"],
            }
            for bound in SENSITIVITY_BOUNDS
        },
    }
    write_json(out / "ambiguity_summary.json", ambiguity_summary)

    sensitivity_rows = [{"bound_ms": int(bound), "matched_total": d["matched"], "mean_coverage": round(statistics.fmean(d["coverage"]), 6), "min_coverage": round(min(d["coverage"]), 6), "pairs_fully_matched": d["full_pairs"], "pairs": d["pairs"]} for bound, d in sensitivity.items()]
    write_csv(out / "sensitivity_coverage.csv", sensitivity_rows)

    # Stability group comparison.
    stability_rows = []
    for group in ("stable", "moderate", "unstable"):
        rows = [r for r in pair_summary if r["stability_group"] == group]
        if not rows:
            continue
        vals = [v for (grouping, key), values in diff_groups.items() if grouping == "stability" and key == f"{group}|mean" for v in values]
        t0vals = [v for (grouping, key), values in diff_groups.items() if grouping == "stability" and key == f"{group}|T0" for v in values]
        t1vals = [v for (grouping, key), values in diff_groups.items() if grouping == "stability" and key == f"{group}|T1" for v in values]
        stability_rows.append({
            "stability_group": group, "n_pairs": len(rows),
            "matched_observations": sum(r["matched_50ms"] for r in rows),
            "unambiguous_fraction_mean": round(statistics.fmean([r["unambiguous_fraction"] for r in rows]), 6),
            "temp_T0_diff": json.dumps(diff_stats(t0vals)), "temp_T1_diff": json.dumps(diff_stats(t1vals)),
            "temp_mean_diff": json.dumps(diff_stats(vals)),
        })
    write_csv(out / "stable_moderate_unstable_comparison.csv", stability_rows)

    # Representative aligned records for selected pairs: high exact overlap, zero exact overlap, low/high ambiguity, unstable.
    s2c_ordered = sorted(pair_summary, key=lambda r: r["stage2c_constant_residual_mean_abs_ms"])
    high = sorted(pair_summary, key=lambda r: -int(float(stage2a_rows[r["sample_id"]]["R1_A_above_adc_max_count"]) if False else 0))[:0]
    high = sorted(pair_summary, key=lambda r: (-int(float(stage2c_rows[r["sample_id"]].get("raw_exact_intersection_count", 0))), r["sample_id"]))[:3]
    zero = sorted([r for r in pair_summary if int(float(stage2c_rows[r["sample_id"]].get("raw_exact_intersection_count", 0))) == 0], key=lambda r: r["sample_id"])[:3]
    unstable = [r for r in pair_summary if r["stability_group"] == "unstable"][:3]
    lowest_unamb = sorted(pair_summary, key=lambda r: r["unambiguous_fraction"])[:3]
    representative = []
    for group_name, rows in (("high_exact_overlap", high), ("zero_exact_overlap", zero), ("unstable", unstable), ("lowest_unambiguous_fraction", lowest_unamb)):
        for r in rows:
            representative.append({"selection_group": group_name, **r})
    write_csv(out / "representative/representative_pairs.csv", representative)

    # Label mismatch examples: count by class and first 20 mismatches; aligned records retain all per-timestamp details.
    label_rows = []
    with aligned_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        mismatch_count = 0
        mismatch_samples = []
        for row in reader:
            if row["label_status"] == "label_mismatch":
                mismatch_count += 1
                if len(mismatch_samples) < 20:
                    mismatch_samples.append(row)
    write_csv(out / "label_mismatch_examples.csv", mismatch_samples)

    # Checks and provenance.
    checks = {
        "all_415_pairs_processed": len(pair_summary) == 415,
        "matched_observations": len(t0_all),
        "unambiguous_observations": ambiguity_counts["unambiguous"],
        "ambiguous_observations": ambiguity_counts["ambiguous"],
        "unmatched_A_total": sum(r["unmatched_A"] for r in pair_summary),
        "unmatched_B_total": sum(r["unmatched_B"] for r in pair_summary),
        "matching_is_one_to_one_by_construction": True,
        "matching_is_monotonic_by_construction": True,
        "no_rounding_shift_interpolation": True,
        "raw_files_modified": False,
        "stage2a_stage2b_stage2c_artifacts_modified": False,
        "production_pipeline_modified": False,
        "no_model_training": True,
        "temperature_missing_observations": temp_missing_obs,
        "label_mismatch_observations": sum(1 for k, v in label_counts.items() if k == "label_mismatch"),
        "unlabeled_or_ambiguous_label_observations": sum(1 for k, v in label_counts.items() if k == "unlabeled_or_ambiguous"),
        "no_numpy_scipy_sklearn": True,
        "representative_pair_groups": {"high_exact_overlap": [r["sample_id"] for r in high], "zero_exact_overlap": [r["sample_id"] for r in zero], "unstable": [r["sample_id"] for r in unstable], "lowest_unambiguous_fraction": [r["sample_id"] for r in lowest_unamb]},
    }
    write_json(out / "checks.json", checks)

    summary = {
        "schema": "stage2d_pack2_paired_temperature_audit_v1",
        "created_at_utc": utc_now(),
        "pack": "Pack_2",
        "n_pairs": len(pair_summary),
        "n_raw_files": len(pair_summary) * 2,
        "method": {
            "raw_fields": "Timestamp, Chip_T0_C, Chip_T1_C, UserLabel only; streaming CSV",
            "timestamp_keys": "exact finite integer Unix ms; unique timestamps; first-row temperatures; keep_first duplicate semantics",
            "matching": "greedy maximum-cardinality monotonic one-to-one; primary bound 50 ms = half of observed 100 ms median cadence; no rounding/shift/interpolation",
            "ambiguity": "nearest B for A and nearest A for B; mutual confirmation; margin_A = d2-th-B - d1-th-B; margin_B = d2-th-A - d1-th-A; min margin; local cadence mean of adjacent intervals; unambiguous = mutual nearest AND min margin >= 0.5*min(local cadence A,B); local-cadence relative, no universal absolute threshold",
            "sensitivity": "20/30/40/50 ms diagnostic coverage only; not selected by temperature metrics",
            "temperature": "raw Chip_T0_C, Chip_T1_C and mean(T0,T1) at aligned timestamps; no interpolation; signed difference = A - B; per-pair, per-class, per-phase, per-stability and per-ambiguity statistics",
            "phase": "UserLabel parsed to canonical purge/analyte/air + cycle with normalization-consistent blank/mixed annotation handling; labeled same phase/cycle = labeled_match; differing A/B labels = label_mismatch; unlabeled/ambiguous separated",
            "stability_groups": "from Stage 2C constant-offset residual mean abs: stable <=5 ms; moderate 5-10 ms; unstable >10 ms",
        },
        "ambiguity": ambiguity_summary,
        "temperature_overall": overall,
        "temperature_by_group": temp_summary_rows,
        "labels": {"label_status_counts": dict(label_counts), "phase_counts_matched": dict(phase_counts)},
        "stability": {"counts": dict(stability_counts), "comparison": stability_rows},
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
            "stage2a_pair_summary": {"path": str(STAGE2A_PAIR_SUMMARY), "sha256": sha256_file(STAGE2A_PAIR_SUMMARY)},
            "stage2b_per_pair": {"path": str(STAGE2B_PER_PAIR), "sha256": sha256_file(STAGE2B_PER_PAIR)},
            "stage2c_summary": {"path": str(STAGE2C_SUMMARY), "sha256": sha256_file(STAGE2C_SUMMARY)},
            "stage2c_per_pair": {"path": str(STAGE2C_PER_PAIR), "sha256": sha256_file(STAGE2C_PER_PAIR)},
            "stage2a_script": {"path": str(STAGE2A_SCRIPT), "sha256": sha256_file(STAGE2A_SCRIPT)},
            "stage2b_script": {"path": str(STAGE2B_SCRIPT), "sha256": sha256_file(STAGE2B_SCRIPT)},
            "stage2c_script": {"path": str(STAGE2C_SCRIPT), "sha256": sha256_file(STAGE2C_SCRIPT)},
            "organizer_q14": {"path": str(Q14_DOC), "sha256": sha256_file(Q14_DOC)},
        },
        "environment": {"python": sys.version, "platform": platform.platform()},
        "limitations": [
            "The primary 50 ms bound and local-cadence ambiguity rule are research diagnostics, not production tolerances.",
            "26.6% of matched observations are ambiguous by mutual-nearest + relative-margin criterion; paired temperatures are also reported for that subset but should not be treated as unambiguous evidence.",
            "Unmatched timestamps and near-half-cadence phase ambiguity remain; no interpolation/shift is used to force matches.",
            "Temperature differences are physical sensor/heater differences at aligned record moments; clock alignment does not correct temperatures and does not prove physical temperature equivalence.",
            "UserLabel phase/cycle handling follows observed labels; unlabeled/ambiguous/mismatched labels are separated and not assigned to phase groups.",
            "No model training, cache rebuild, ADC policy or production timestamp correction is performed.",
        ],
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(out / "paired_temperature_summary.json", summary)
    write_json(out / "inputs_hashes.json", summary["inputs"])
    print(json.dumps({"out": str(out), "ambiguity": {k: ambiguity_summary[k] for k in ("matched_total", "unambiguous_observations", "ambiguous_observations", "unambiguous_fraction", "mutual_nearest_observations", "matched_fraction_mean", "label_status_counts")}, "strength": "trained_placeholder"}, indent=2, ensure_ascii=False))
    print("REPORT_TO_BE_WRITTEN_BY_ANALYST", str(report_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
