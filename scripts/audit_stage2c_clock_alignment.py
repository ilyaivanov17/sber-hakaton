#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2C — Pack_2 cross-sensor clock offset, drift and temporal alignment.

Read-only, streaming Timestamp-only study over all 415 Pack_2 pairs.
Measures cadence, per-pair offset, affine clock drift and residuals, and tests
a monotonic one-to-one temporal alignment bounded by half the observed cadence.
No raw timestamp is changed; no rounding, shift or interpolation is applied to
raw data; no production/cache/Stage2A/Stage2B artifacts are modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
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
STAGE2B_DIR = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/timestamp_alignment_audit"
STAGE2B_SUMMARY = STAGE2B_DIR / "timestamp_alignment_summary.json"
STAGE2B_PER_PAIR = STAGE2B_DIR / "per_pair_timestamp_diagnostics.csv"
STAGE2A_SCRIPT = PROJECT_ROOT / "scripts/audit_pack2_raw_adc_temperature.py"
STAGE2B_SCRIPT = PROJECT_ROOT / "scripts/audit_stage2b_timestamp_alignment.py"
Q14_DOC = PROJECT_ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/clock_alignment_audit"
REPORT = PROJECT_ROOT / "reports/adc_policy_stage2c_clock_alignment_20261222.md"
DATA_ROOT = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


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


def scan_unique_timestamps(path: Path) -> list[float]:
    seen: set[float] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        idx = header.index("Timestamp")
        for row in reader:
            if idx >= len(row):
                continue
            text = row[idx].strip()
            if not text:
                continue
            try:
                value = float(text)
            except ValueError:
                continue
            if math.isfinite(value):
                seen.add(value)
    return sorted(seen)


def intervals(timestamps: list[float]) -> list[float]:
    return [b - a for a, b in zip(timestamps, timestamps[1:])]


def one_to_one_align(a: list[float], b: list[float], bound_ms: float) -> dict[str, Any]:
    """Greedy maximum-cardinality monotonic 1:1 matching within cadence-derived bound.

    No rounding, shifting, interpolation or many-to-one mapping.  A match is made
    only when |t_B - t_A| <= bound_ms; otherwise the earlier timestamp is skipped.
    """
    i = j = 0
    matched_a: list[float] = []
    matched_b: list[float] = []
    a_indices: list[int] = []
    b_indices: list[int] = []
    while i < len(a) and j < len(b):
        delta = b[j] - a[i]
        if abs(delta) <= bound_ms:
            matched_a.append(a[i])
            matched_b.append(b[j])
            a_indices.append(i)
            b_indices.append(j)
            i += 1
            j += 1
        elif delta < -bound_ms:
            j += 1
        else:
            i += 1
    return {"a": matched_a, "b": matched_b, "a_indices": a_indices, "b_indices": b_indices}


def unmatched_split(total: int, matched_indices: list[int]) -> dict[str, int]:
    s = set(matched_indices)
    matched = sorted(s)
    if not matched:
        return {"leading": total, "trailing": 0, "interior": 0}
    leading = matched[0]
    trailing = total - 1 - matched[-1]
    interior = total - len(matched) - leading - trailing
    return {"leading": leading, "trailing": trailing, "interior": interior}


def fit_affine(t_a: list[float], t_b: list[float]) -> dict[str, float]:
    xm = statistics.fmean(t_a)
    ym = statistics.fmean(t_b)
    sxx = sum((x - xm) ** 2 for x in t_a)
    sxy = sum((x - xm) * (y - ym) for x, y in zip(t_a, t_b))
    beta = sxy / sxx if sxx else 1.0
    alpha = ym - beta * xm
    return {"alpha_ms": alpha, "beta": beta, "drift_ppm": (beta - 1.0) * 1e6}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out).resolve()
    report_path = Path(args.report).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2C output: {out}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2C report: {report_path}")
    out.mkdir(parents=True)
    (out / "representative").mkdir(exist_ok=True)

    manifest = {row["sample_id"]: row for row in read_csv(MANIFEST)}
    s2b_rows = read_csv(STAGE2B_PER_PAIR)
    s2b_by_id = {row["sample_id"]: row for row in s2b_rows}
    sample_ids = sorted(s2b_by_id)
    if len(sample_ids) != 415:
        raise RuntimeError(f"Expected 415 Stage 2B pairs, got {len(sample_ids)}")
    expected_by_class = {c: 0 for c in CLASSES}
    for row in s2b_rows:
        expected_by_class[row["class"]] += 1

    pairs = []
    cadence_a_all: list[float] = []
    cadence_b_all: list[float] = []
    input_timestamps: dict[str, tuple[list[float], list[float]]] = {}
    for sample_id in sample_ids:
        m = manifest[sample_id]
        a = scan_unique_timestamps(DATA_ROOT / m["file_A"].replace("\\", "/"))
        b = scan_unique_timestamps(DATA_ROOT / m["file_B"].replace("\\", "/"))
        input_timestamps[sample_id] = (a, b)
        ia, ib = intervals(a), intervals(b)
        cadence_a_all.extend(ia)
        cadence_b_all.extend(ib)
        pairs.append({"sample_id": sample_id, "class": s2b_by_id[sample_id]["class"], "a": a, "b": b, "ia": ia, "ib": ib})

    # Cadence statistics (pooled intervals and per-file medians).
    cadence_summary = []
    for sensor, all_int, key in (("A", cadence_a_all, "ia"), ("B", cadence_b_all, "ib")):
        q = quantiles(all_int)
        mode = Counter(all_int).most_common(1)[0][0]
        cadence_summary.append({
            "sensor": sensor, "interval_count": len(all_int),
            "median_ms": q["p50"], "p10_ms": q["p10"], "p90_ms": q["p90"], "min_ms": q["min"], "max_ms": q["max"], "mean_ms": round(q["mean"], 6),
            "modal_interval_ms": mode, "fraction_at_modal_interval": round(Counter(all_int)[mode] / len(all_int), 6),
            "fraction_exact_100ms": round(sum(1 for x in all_int if x == 100.0) / len(all_int), 6),
            "fraction_exact_90_or_110ms": round(sum(1 for x in all_int if x in {90.0, 110.0}) / len(all_int), 6),
            "long_gaps_gt_150ms": sum(1 for x in all_int if x > 150.0),
            "long_gaps_gt_180ms": sum(1 for x in all_int if x > 180.0),
            "intervals_gt_150ms_values": json.dumps(sorted(x for x in all_int if x > 150.0)),
        })
    write_csv(out / "cadence_summary.csv", cadence_summary)

    # Cadence-derived one-to-one bound: half of the common median cadence (100 ms).
    common_cadence = statistics.median([q["median_ms"] for q in cadence_summary])
    bound_ms = 0.5 * common_cadence

    per_pair = []
    offset_series_rows = []
    for entry in pairs:
        sample_id = entry["sample_id"]
        a, b, ia, ib = entry["a"], entry["b"], entry["ia"], entry["ib"]
        s2b = s2b_by_id[sample_id]
        aligned = one_to_one_align(a, b, bound_ms)
        am, bm = aligned["a"], aligned["b"]
        ai, bi = aligned["a_indices"], aligned["b_indices"]
        deltas = [y - x for x, y in zip(am, bm)]
        n = len(deltas)
        if n == 0:
            raise RuntimeError(f"No one-to-one matches for {sample_id}")
        offset_med = statistics.median(deltas)
        offset_mean = statistics.fmean(deltas)
        offset_q = quantiles(deltas)
        affine = fit_affine(am, bm)
        const_res = [d - offset_med for d in deltas]
        affine_res = [y - (affine["alpha_ms"] + affine["beta"] * x) for x, y in zip(am, bm)]
        const_abs = [abs(v) for v in const_res]
        affine_abs = [abs(v) for v in affine_res]
        start, mid, end = deltas[0], deltas[n // 2], deltas[-1]
        unmatched_a = len(a) - n
        unmatched_b = len(b) - n
        split_a = unmatched_split(len(a), ai)
        split_b = unmatched_split(len(b), bi)
        index_offset = None
        if len(a) == len(b):
            idx_deltas = [y - x for x, y in zip(a, b)]
            index_offset = statistics.median(idx_deltas)
        record = {
            "sample_id": sample_id, "class": entry["class"],
            "n_unique_A": len(a), "n_unique_B": len(b), "count_diff_A_minus_B": len(a) - len(b),
            "raw_exact_intersection_count": int(s2b["raw_intersection_count"]),
            "raw_exact_full_intersection": s2b["raw_full_intersection"],
            "cadence_median_A_ms": statistics.median(ia) if ia else None, "cadence_median_B_ms": statistics.median(ib) if ib else None,
            "fraction_interval_100ms_A": round(sum(1 for x in ia if x == 100.0) / len(ia), 6) if ia else None,
            "fraction_interval_100ms_B": round(sum(1 for x in ib if x == 100.0) / len(ib), 6) if ib else None,
            "long_gaps_gt_150ms_A": sum(1 for x in ia if x > 150.0), "long_gaps_gt_150ms_B": sum(1 for x in ib if x > 150.0),
            "time_aligned_matched": n, "match_fraction_of_min": round(n / min(len(a), len(b)), 6),
            "unmatched_A": unmatched_a, "unmatched_B": unmatched_b,
            "unmatched_A_leading": split_a["leading"], "unmatched_A_trailing": split_a["trailing"], "unmatched_A_interior": split_a["interior"],
            "unmatched_B_leading": split_b["leading"], "unmatched_B_trailing": split_b["trailing"], "unmatched_B_interior": split_b["interior"],
            "offset_start_ms": start, "offset_mid_ms": mid, "offset_end_ms": end,
            "offset_change_end_minus_start_ms": end - start,
            "offset_median_ms": offset_med, "offset_mean_ms": offset_mean,
            "offset_p10_ms": offset_q["p10"], "offset_p90_ms": offset_q["p90"], "offset_min_ms": offset_q["min"], "offset_max_ms": offset_q["max"],
            "index_offset_median_equal_count_ms": index_offset,
            "affine_alpha_ms": affine["alpha_ms"], "affine_beta": affine["beta"], "drift_ppm": affine["drift_ppm"],
            "constant_residual_mean_abs_ms": statistics.fmean(const_abs),
            "constant_residual_p90_abs_ms": quantiles(const_abs)["p90"],
            "constant_residual_max_abs_ms": max(const_abs),
            "constant_residual_sd_ms": statistics.pstdev(const_res),
            "affine_residual_mean_abs_ms": statistics.fmean(affine_abs),
            "affine_residual_p90_abs_ms": quantiles(affine_abs)["p90"],
            "affine_residual_max_abs_ms": max(affine_abs),
            "affine_residual_sd_ms": statistics.pstdev(affine_res),
            "stable_mean_abs_le_5ms": statistics.fmean(const_abs) <= 5.0,
            "offset_change_abs_le_10ms": abs(end - start) <= 10.0,
            "abs_drift_le_50ppm": abs(affine["drift_ppm"]) <= 50.0,
        }
        per_pair.append(record)
        # Representative offset series (sparse; every ~5% of matched points).
        step = max(1, n // 20)
        for k in range(0, n, step):
            offset_series_rows.append({
                "sample_id": sample_id, "class": entry["class"], "matched_index": k,
                "t_A_ms": am[k], "t_B_ms": bm[k], "offset_B_minus_A_ms": deltas[k],
                "elapsed_from_first_ms": am[k] - am[0],
                "constant_residual_ms": const_res[k], "affine_residual_ms": affine_res[k],
            })

    write_csv(out / "per_pair_clock_diagnostics.csv", per_pair)
    write_csv(out / "representative_offset_series.csv", offset_series_rows)

    # Representative selections: top 3 Stage 2B exact-overlap pairs and first 3 zero-overlap pairs,
    # plus the two largest residual and two largest offset-change pairs for diagnostics.
    high = sorted(per_pair, key=lambda r: r["raw_exact_intersection_count"], reverse=True)[:3]
    zero = sorted([r for r in per_pair if r["raw_exact_intersection_count"] == 0], key=lambda r: r["sample_id"])[:3]
    worst_residual = sorted(per_pair, key=lambda r: r["constant_residual_mean_abs_ms"], reverse=True)[:2]
    worst_change = sorted(per_pair, key=lambda r: abs(r["offset_change_end_minus_start_ms"]), reverse=True)[:2]
    representative = []
    for group, rows in (("high_exact_overlap", high), ("zero_exact_overlap", zero), ("largest_residual", worst_residual), ("largest_offset_change", worst_change)):
        for r in rows:
            representative.append({"selection_group": group, **r})
    write_csv(out / "representative/representative_pairs.csv", representative)

    # Raw timestamp examples for high/zero selections.
    examples = []
    for group, rows in (("high_exact_overlap", high), ("zero_exact_overlap", zero)):
        for r in rows:
            a, b = input_timestamps[r["sample_id"]]
            for k in range(min(5, len(a), len(b))):
                nearest_b = b[k]
                examples.append({"selection_group": group, "sample_id": r["sample_id"], "index": k, "t_A_ms": a[k], "t_B_ms": nearest_b, "t_B_minus_t_A_ms": nearest_b - a[k]})
    write_csv(out / "representative/raw_timestamp_examples.csv", examples)

    # Class-level summary.
    class_rows = []
    for cls in CLASSES:
        rows = [r for r in per_pair if r["class"] == cls]
        class_rows.append({
            "class": cls, "n_pairs": len(rows),
            "mean_offset_median_ms": round(statistics.fmean([r["offset_median_ms"] for r in rows]), 6),
            "median_offset_median_ms": round(statistics.median([r["offset_median_ms"] for r in rows]), 6),
            "median_offset_abs_ms": round(statistics.median([abs(r["offset_median_ms"]) for r in rows]), 6),
            "mean_constant_residual_mean_abs_ms": round(statistics.fmean([r["constant_residual_mean_abs_ms"] for r in rows]), 6),
            "median_constant_residual_mean_abs_ms": round(statistics.median([r["constant_residual_mean_abs_ms"] for r in rows]), 6),
            "median_affine_residual_mean_abs_ms": round(statistics.median([r["affine_residual_mean_abs_ms"] for r in rows]), 6),
            "median_drift_ppm": round(statistics.median([r["drift_ppm"] for r in rows]), 6),
            "mean_match_fraction": round(statistics.fmean([r["match_fraction_of_min"] for r in rows]), 6),
            "stable_residual_le_5ms_pairs": sum(1 for r in rows if r["stable_mean_abs_le_5ms"]),
            "stable_offset_change_le_10ms_pairs": sum(1 for r in rows if r["offset_change_abs_le_10ms"]),
            "stable_drift_le_50ppm_pairs": sum(1 for r in rows if r["abs_drift_le_50ppm"]),
            "raw_exact_intersection_pairs": sum(1 for r in rows if r["raw_exact_intersection_count"] > 0),
            "count_equal_pairs": sum(1 for r in rows if r["count_diff_A_minus_B"] == 0),
        })
    write_csv(out / "class_summary.csv", class_rows)

    # Count difference / unmatched structure.
    count_equal = sum(1 for r in per_pair if r["count_diff_A_minus_B"] == 0)
    count_diff = Counter(r["count_diff_A_minus_B"] for r in per_pair)
    unmatched_patterns = Counter((r["unmatched_A"], r["unmatched_B"]) for r in per_pair)
    unmatched_leading = sum(r["unmatched_A_leading"] + r["unmatched_B_leading"] for r in per_pair)
    unmatched_trailing = sum(r["unmatched_A_trailing"] + r["unmatched_B_trailing"] for r in per_pair)
    unmatched_interior = sum(r["unmatched_A_interior"] + r["unmatched_B_interior"] for r in per_pair)
    unmatched_total = sum(r["unmatched_A"] + r["unmatched_B"] for r in per_pair)
    both_zero = sum(1 for r in per_pair if r["unmatched_A"] == 0 and r["unmatched_B"] == 0)

    # Overall summaries.
    def summary_of(key: str) -> dict[str, Any]:
        return quantiles([r[key] for r in per_pair if r[key] is not None])

    aggregate = {
        "n_pairs": len(per_pair),
        "cadence_common_median_ms": common_cadence,
        "one_to_one_bound_ms": bound_ms,
        "bound_derivation": "half of the common 100 ms median cadence; residuals >=50 ms are ambiguous with an adjacent sample. This is a cadence-derived research bound, not a production tolerance.",
        "count_equal_pairs": count_equal,
        "count_diff_A_minus_B": dict(count_diff),
        "count_diff_abs_max": max(abs(k) for k in count_diff),
        "unmatched_total": unmatched_total,
        "unmatched_leading_total": unmatched_leading,
        "unmatched_trailing_total": unmatched_trailing,
        "unmatched_interior_total": unmatched_interior,
        "paired_with_no_unmatched": both_zero,
        "unmatched_pattern_top": [{"unmatched_A": k[0], "unmatched_B": k[1], "pairs": v} for k, v in unmatched_patterns.most_common(10)],
        "matched_total": sum(r["time_aligned_matched"] for r in per_pair),
        "match_fraction_min": min(r["match_fraction_of_min"] for r in per_pair),
        "match_fraction_mean": round(statistics.fmean([r["match_fraction_of_min"] for r in per_pair]), 6),
        "offset_median_ms": summary_of("offset_median_ms"),
        "offset_mean_ms": summary_of("offset_mean_ms"),
        "offset_start_ms": summary_of("offset_start_ms"),
        "offset_mid_ms": summary_of("offset_mid_ms"),
        "offset_end_ms": summary_of("offset_end_ms"),
        "offset_change_end_minus_start_ms": summary_of("offset_change_end_minus_start_ms"),
        "drift_ppm": summary_of("drift_ppm"),
        "constant_residual_mean_abs_ms": summary_of("constant_residual_mean_abs_ms"),
        "constant_residual_p90_abs_ms": summary_of("constant_residual_p90_abs_ms"),
        "constant_residual_max_abs_ms": summary_of("constant_residual_max_abs_ms"),
        "affine_residual_mean_abs_ms": summary_of("affine_residual_mean_abs_ms"),
        "affine_residual_p90_abs_ms": summary_of("affine_residual_p90_abs_ms"),
        "affine_residual_max_abs_ms": summary_of("affine_residual_max_abs_ms"),
        "stable_mean_abs_le_5ms_pairs": sum(1 for r in per_pair if r["stable_mean_abs_le_5ms"]),
        "stable_offset_change_le_10ms_pairs": sum(1 for r in per_pair if r["offset_change_abs_le_10ms"]),
        "stable_drift_le_50ppm_pairs": sum(1 for r in per_pair if r["abs_drift_le_50ppm"]),
        "pairs_residual_gt_5ms": sum(1 for r in per_pair if r["constant_residual_mean_abs_ms"] > 5.0),
        "pairs_residual_gt_10ms": sum(1 for r in per_pair if r["constant_residual_mean_abs_ms"] > 10.0),
        "pairs_offset_change_gt_10ms": sum(1 for r in per_pair if abs(r["offset_change_end_minus_start_ms"]) > 10.0),
        "pairs_abs_drift_gt_100ppm": sum(1 for r in per_pair if abs(r["drift_ppm"]) > 100.0),
        "raw_exact_intersection_pairs": sum(1 for r in per_pair if r["raw_exact_intersection_count"] > 0),
        "raw_exact_intersection_total": sum(r["raw_exact_intersection_count"] for r in per_pair),
    }
    summary = {
        "schema": "stage2c_pack2_clock_alignment_audit_v1",
        "created_at_utc": utc_now(),
        "pack": "Pack_2",
        "n_pairs": len(per_pair),
        "n_raw_files": len(per_pair) * 2,
        "stage2b_context": "Stage 2B found 0/415 full raw timestamp intersections, 117 partial and 298 none; matched_timestamp_count equals temperature-valid normalized intersection; this Stage 2C continues from those facts without modifying Stage 2A/2B artifacts.",
        "method": {
            "raw_input": "Timestamp only, streaming, exact integer Unix milliseconds; no rounding, shift or interpolation",
            "cadence": "intervals between consecutive unique timestamps per file; pooled and per-pair; modal fraction; long gaps >150 ms",
            "one_to_one_alignment": "greedy maximum-cardinality monotonic one-to-one matching; a match requires |tB-tA| <= 50 ms; earlier unmatched timestamp skipped; never many-to-one; no rounding/shift/interpolation",
            "bound": "50 ms = half of common median 100 ms cadence; residuals at/above half cadence are ambiguous with an adjacent 100 ms sample",
            "offset": "matched-pair tB - tA; median/mean/p10/p90/min/max; start/mid/end; change = end-start",
            "drift_model": "tB = alpha + beta * tA fitted on matched pairs; drift ppm = (beta-1)*1e6; alpha in Unix-ms origin; raw residuals under constant-offset and affine models reported",
            "exact_vs_temporal": "exact timestamp equality is separate from cadence-bound temporal alignment; no tolerance/rounding was used for exact tests",
            "index_to_index": "equal-count index offsets saved as a diagnostic only; not used as primary offset because edge/tail sample shifts and missing groups make index identity invalid for a subset",
            "representative": "top 3 Stage 2B exact-overlap pairs, first 3 sorted zero-overlap pairs, plus top residual and top offset-change pairs",
        },
        "cadence": cadence_summary,
        "cohort": aggregate,
        "class_summary": class_rows,
        "representative": {
            "high_exact_overlap": [r["sample_id"] for r in high],
            "zero_exact_overlap": [r["sample_id"] for r in zero],
            "largest_residual": [r["sample_id"] for r in worst_residual],
            "largest_offset_change": [r["sample_id"] for r in worst_change],
        },
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
            "stage2a_pair_summary": {"path": str(STAGE2A_PAIR_SUMMARY), "sha256": sha256_file(STAGE2A_PAIR_SUMMARY)},
            "stage2b_summary": {"path": str(STAGE2B_SUMMARY), "sha256": sha256_file(STAGE2B_SUMMARY)},
            "stage2b_per_pair": {"path": str(STAGE2B_PER_PAIR), "sha256": sha256_file(STAGE2B_PER_PAIR)},
            "stage2a_script": {"path": str(STAGE2A_SCRIPT), "sha256": sha256_file(STAGE2A_SCRIPT)},
            "stage2b_script": {"path": str(STAGE2B_SCRIPT), "sha256": sha256_file(STAGE2B_SCRIPT)},
            "organizer_q14": {"path": str(Q14_DOC), "sha256": sha256_file(Q14_DOC)},
        },
        "environment": {"python": sys.version, "platform": platform.platform()},
        "limitations": [
            "The 50 ms bound is half the observed 100 ms median cadence; it defines potential unambiguous one-to-one matches and is not a production timestamp tolerance.",
            "Affine regression is descriptive; a good fit is not proof of physical synchronization; raw residuals and unstable pairs are reported.",
            "Offsets are per-pair relative clock-phase offsets, not a single global constant; acquisition start/end differences and edge samples are separate from clock offset.",
            "Greedy maximum-cardinality matching may choose a neighbour near the half-cadence boundary; residuals near 50 ms are recorded and remain ambiguous.",
            "No raw timestamps changed; no interpolation; no cache/model/production/Stage2A/Stage2B modification.",
        ],
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(out / "clock_alignment_summary.json", summary)
    write_json(out / "inputs_hashes.json", summary["inputs"])
    print(json.dumps({"out": str(out), "cadence_common_ms": common_cadence, "bound_ms": bound_ms, "cohort": {k: aggregate[k] for k in ("count_equal_pairs","count_diff_A_minus_B","matched_total","unmatched_total","unmatched_leading_total","unmatched_trailing_total","unmatched_interior_total","paired_with_no_unmatched","offset_median_ms","drift_ppm","constant_residual_mean_abs_ms","affine_residual_mean_abs_ms","pairs_residual_gt_5ms","pairs_residual_gt_10ms","stable_mean_abs_le_5ms_pairs","stable_drift_le_50ppm_pairs")}, "runtime_seconds": summary["runtime_seconds"]}, indent=2, ensure_ascii=False))
    print("REPORT_TO_BE_WRITTEN_BY_ANALYST", str(report_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
