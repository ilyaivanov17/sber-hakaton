#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2F — cross-Pack replication of residual A/B thermal domain shift.

Ambiguity-aware, cadence-adaptive, one-to-one temporal matching and common-time
temperature comparison for Pack_1..Pack_4.  Research-only; no raw changes, no
production/cache/ADC/model change, no training, no temperature-tuned alignment.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import platform
import random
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
DATA_ROOT_DEFAULT = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
Q14_DOC = PROJECT_ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT_DEFAULT = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/cross_pack_thermal_audit"
REPORT_DEFAULT = PROJECT_ROOT / "reports/adc_policy_stage2f_cross_pack_thermal_audit_20261222.md"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
HIGH_TEMP_C = 350.0
TEMP_BINS = (("<200C", None, 200.0), ("200-250C", 200.0, 250.0), ("250-300C", 250.0, 300.0), ("300-350C", 300.0, 350.0), (">=350C", 350.0, None))
B = 2000
SEED = 20261222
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


def parse_user_label(value: str | None) -> tuple[str | None, str | None, bool]:
    if value is None or not value.strip():
        return None, None, True
    parts = value.split(",", 1)
    label = parts[0].strip()
    cycle_part = parts[1].strip() if len(parts) > 1 else ""
    phase = PHASE_ALIASES.get(label.casefold())
    match = _CYCLE_RE.search(cycle_part) if cycle_part else None
    return phase, (match.group(0) if match else None), False


def quantiles(values: list[float]) -> dict[str, Any]:
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not vals:
        return {"n": 0}

    def pct(q: float) -> float:
        pos = (len(vals) - 1) * q
        lo = int(math.floor(pos)); hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        w = pos - lo
        return vals[lo] * (1 - w) + vals[hi] * w

    return {"n": len(vals), "min": vals[0], "p10": pct(0.10), "p25": pct(0.25), "p50": pct(0.50), "p75": pct(0.75), "p90": pct(0.90), "max": vals[-1], "mean": statistics.fmean(vals)}


def diff_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    q = quantiles(values)
    aq = quantiles([abs(v) for v in values])
    return {
        "n": len(values), "signed_mean": round(statistics.fmean(values), 6), "signed_median": round(statistics.median(values), 6),
        "signed_p10": round(q["p10"], 6), "signed_p90": round(q["p90"], 6), "signed_min": round(q["min"], 6), "signed_max": round(q["max"], 6),
        "abs_mean": round(aq["mean"], 6), "abs_median": round(aq["p50"], 6), "abs_p90": round(aq["p90"], 6), "abs_max": round(aq["max"], 6),
    }


def scan_timestamps_only(path: Path) -> tuple[list[float], int, int]:
    seen: set[float] = set()
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream); header = next(reader); idx = header.index("Timestamp")
        for row in reader:
            rows += 1
            try:
                v = float(row[idx].strip())
            except (ValueError, IndexError):
                continue
            if math.isfinite(v):
                seen.add(v)
    return sorted(seen), rows, len(seen)


def scan_sensor_file(path: Path) -> dict[str, Any]:
    first_temp: dict[float, tuple[str, str]] = {}
    labels_by_ts: dict[float, list[tuple[str | None, str | None, bool]]] = {}
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream); header = next(reader)
        i_ts = header.index("Timestamp"); i_t0 = header.index("Chip_T0_C"); i_t1 = header.index("Chip_T1_C"); i_ul = header.index("UserLabel")
        for row in reader:
            rows += 1
            try:
                ts = float(row[i_ts].strip())
            except (ValueError, IndexError):
                continue
            if not math.isfinite(ts):
                continue
            if ts not in first_temp:
                first_temp[ts] = (row[i_t0].strip() if i_t0 < len(row) else "", row[i_t1].strip() if i_t1 < len(row) else "")
                labels_by_ts[ts] = []
            labels_by_ts[ts].append(parse_user_label(row[i_ul] if i_ul < len(row) else ""))
    tss = sorted(first_temp)
    t0s, t1s, means = [], [], []
    for ts in tss:
        t0 = parse_float(first_temp[ts][0]); t1 = parse_float(first_temp[ts][1])
        t0s.append(t0); t1s.append(t1); means.append((t0 + t1) / 2.0 if t0 is not None and t1 is not None else None)

    def annotation(items: list[tuple[str | None, str | None, bool]]) -> tuple[str, str | None, str | None]:
        if not items or all(x[2] for x in items):
            return "unlabeled", None, None
        if any(x[2] for x in items):
            return "ambiguous", None, None
        phases = {x[0] for x in items}; cycles = {x[1] for x in items}
        if None in phases or len(phases) != 1 or len(cycles) != 1:
            return "ambiguous", None, None
        phase = next(iter(phases)); cycle = next(iter(cycles))
        if phase not in {"purge", "analyte", "air"}:
            return "ambiguous", None, None
        return "labeled", phase, cycle

    return {"t": tss, "t0": t0s, "t1": t1s, "mean": means, "annotations": {ts: annotation(labels_by_ts[ts]) for ts in tss}, "rows": rows}


def nearest_two(sorted_values: list[float], value: float) -> tuple[tuple[float, int], tuple[float, int]]:
    pos = bisect.bisect_left(sorted_values, value)
    cand = []
    for j in range(max(0, pos - 2), min(len(sorted_values), pos + 3)):
        cand.append((abs(sorted_values[j] - value), j))
    cand.sort(key=lambda x: (x[0], x[1]))
    return cand[0], (cand[1] if len(cand) > 1 else cand[0])


def greedy_align(a: list[float], b: list[float], bound: float) -> list[tuple[int, int]]:
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        d = b[j] - a[i]
        if abs(d) <= bound:
            out.append((i, j)); i += 1; j += 1
        elif d < -bound:
            j += 1
        else:
            i += 1
    return out


def local_cadence(tss: list[float], i: int) -> float | None:
    vals = []
    if i > 0:
        vals.append(tss[i] - tss[i - 1])
    if i + 1 < len(tss):
        vals.append(tss[i + 1] - tss[i])
    return statistics.fmean(vals) if vals else None


def derive(seq: dict[str, Any], i: int) -> dict[str, float | None]:
    n = len(seq["t"]); tss = seq["t"]

    def slope(values: list[float | None]) -> float | None:
        if i > 0 and i + 1 < n and values[i - 1] is not None and values[i + 1] is not None:
            dt = tss[i + 1] - tss[i - 1]
            return (values[i + 1] - values[i - 1]) / (dt / 1000.0) if dt > 0 else None
        if i + 1 < n and values[i] is not None and values[i + 1] is not None:
            dt = tss[i + 1] - tss[i]
            return (values[i + 1] - values[i]) / (dt / 1000.0) if dt > 0 else None
        if i > 0 and values[i] is not None and values[i - 1] is not None:
            dt = tss[i] - tss[i - 1]
            return (values[i] - values[i - 1]) / (dt / 1000.0) if dt > 0 else None
        return None

    return {"dT0": slope(seq["t0"]), "dT1": slope(seq["t1"]), "dmean": slope(seq["mean"])}


def interp_at(seq: dict[str, Any], t_ref: float, max_interval: float) -> dict[str, Any]:
    tss = seq["t"]; n = len(tss); pos = bisect.bisect_left(tss, t_ref)
    if pos < n and abs(tss[pos] - t_ref) <= 1e-9:
        idx = pos
        if seq["t0"][idx] is None or seq["t1"][idx] is None:
            return {"valid": False, "reason": "invalid_temperature_at_observation", "interval": 0.0, "T0": None, "T1": None, "mean": None}
        return {"valid": True, "reason": "", "interval": 0.0, "T0": seq["t0"][idx], "T1": seq["t1"][idx], "mean": seq["mean"][idx]}
    if pos == 0 or pos >= n:
        return {"valid": False, "reason": "outside_observation_range", "interval": None, "T0": None, "T1": None, "mean": None}
    l, r = pos - 1, pos; dt = tss[r] - tss[l]
    if dt > max_interval:
        return {"valid": False, "reason": "bracket_interval_gt_pack_limit", "interval": dt, "T0": None, "T1": None, "mean": None}
    if dt <= 0:
        return {"valid": False, "reason": "nonpositive_bracket", "interval": dt, "T0": None, "T1": None, "mean": None}
    if min(seq["t0"][l], seq["t0"][r], seq["t1"][l], seq["t1"][r]) is None:
        return {"valid": False, "reason": "invalid_neighbour_temperature", "interval": dt, "T0": None, "T1": None, "mean": None}
    w = (t_ref - tss[l]) / dt
    t0 = seq["t0"][l] + w * (seq["t0"][r] - seq["t0"][l]); t1 = seq["t1"][l] + w * (seq["t1"][r] - seq["t1"][l])
    return {"valid": True, "reason": "", "interval": dt, "T0": t0, "T1": t1, "mean": (t0 + t1) / 2.0}


def temp_bin(value: float) -> str:
    for name, lo, hi in TEMP_BINS:
        if (lo is None or value >= lo) and (hi is None or value < hi):
            return name
    return "unknown"


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def bootstrap_mean(values: list[float], rng: random.Random, b: int = B) -> dict[str, Any]:
    if not values:
        return {"n_samples": 0}
    n = len(values); means = []
    for _ in range(b):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * (b - 1))]; hi = means[int(0.975 * (b - 1))]
    return {"n_samples": n, "mean": round(statistics.fmean(values), 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6), "bootstrap_reps": b}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT_DEFAULT))
    parser.add_argument("--report", default=str(REPORT_DEFAULT))
    parser.add_argument("--packs", default=",".join(PACKS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--data-root", default=str(DATA_ROOT_DEFAULT))
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out).resolve(); report_path = Path(args.report).resolve()
    selected_packs = tuple(p.strip() for p in args.packs.split(",") if p.strip())
    data_root = Path(args.data_root)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2F output: {out}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2F report: {report_path}")
    out.mkdir(parents=True)
    (out / "observations").mkdir(exist_ok=True)

    manifest_rows = read_csv(MANIFEST)
    man = {r["sample_id"]: r for r in manifest_rows}
    manifest_by_pack: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in manifest_rows:
        manifest_by_pack[r["pack"]].append(r)

    cohort_rows = []
    all_pair_rows = []
    all_alignment_rows = []
    all_sample_rows = []
    all_group_rows = []
    all_sample_metric_rows = []
    all_bootstrap_rows = []
    all_high_temp_rows = []
    all_support_rows = []
    pack_summaries = {}
    all_started = time.perf_counter()

    for pack_index, pack in enumerate(selected_packs, start=1):
        t_pack = time.perf_counter()
        pack_manifest = manifest_by_pack[pack]
        feature_dir = PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220"
        feature_rows = read_csv(feature_dir / "feature_manifest.csv")
        inel_rows = read_csv(feature_dir / "feature_ineligible_manifest.csv") if (feature_dir / "feature_ineligible_manifest.csv").exists() else []
        inel_by_status = Counter(r.get("status", "") for r in inel_rows)
        cached_ids = {r["sample_id"] for r in feature_rows if r.get("status") == "ok"}
        primary_ids = {r["sample_id"] for r in pack_manifest if r.get("primary_cv_eligible", "").strip().lower() == "true"}
        feature_by_id = {r["sample_id"]: r for r in feature_rows}
        missing_primary = sorted(primary_ids - cached_ids)
        # Use cached paired rows in feature manifest; verify raw files exist.
        pairs = []
        missing_raw = []
        for r in feature_rows:
            sid = r["sample_id"]
            if r.get("status") != "ok" or sid not in man:
                continue
            m = man[sid]
            fa = data_root / m["file_A"].replace("\\", "/"); fb = data_root / m["file_B"].replace("\\", "/")
            if not fa.exists() or not fb.exists():
                missing_raw.append(sid)
                continue
            pairs.append({"sample_id": sid, "class": r["class_label"].split("::")[-1], "file_A": fa, "file_B": fb, "date": m.get("measurement_date", "")})
        if args.limit:
            pairs = pairs[:args.limit]
        excluded_pairs = len(pack_manifest) - len(pairs)
        excluded_raw = 2 * excluded_pairs
        # Count dataset raw files (unpaired context) lazily once per pack directory.
        cohort_rows.append({
            "pack": pack, "manifest_pairs": len(pack_manifest), "primary_cv_eligible_pairs": len(primary_ids),
            "cached_paired_pairs": len(feature_rows), "used_pairs": len(pairs),
            "ineligible_no_feature_support": inel_by_status.get("no_feature_support", 0),
            "primary_not_cached": len(missing_primary), "primary_not_cached_examples": ";".join(missing_primary[:10]),
            "non_primary_pairs": len(pack_manifest) - len(primary_ids), "excluded_pairs": excluded_pairs,
            "excluded_raw_files": excluded_raw, "missing_raw_files": len(missing_raw), "missing_raw_examples": ";".join(missing_raw[:10]),
        })
        print(f"[{pack}] pairs={len(pairs)} cadence pass...", flush=True)

        # ---------- Cadence pass (Timestamp only) ----------
        intervals_a, intervals_b = [], []
        unique_a, unique_b = [], []
        count_diffs = Counter()
        long_gaps_a, long_gaps_b = [], []
        raw_rows_a = raw_rows_b = 0
        temp_min, temp_max = [], []
        per_pack_scan = []
        for p_index, pair in enumerate(pairs, start=1):
            a_t, ra, ua = scan_timestamps_only(pair["file_A"]); b_t, rb, ub = scan_timestamps_only(pair["file_B"])
            ia = [y - x for x, y in zip(a_t, a_t[1:])]; ib = [y - x for x, y in zip(b_t, b_t[1:])]
            intervals_a.extend(ia); intervals_b.extend(ib); unique_a.append(ua); unique_b.append(ub)
            count_diffs[ua - ub] += 1; raw_rows_a += ra; raw_rows_b += rb
            long_gaps_a.extend(x for x in ia if x > 150.0); long_gaps_b.extend(x for x in ib if x > 150.0)
            if p_index % 200 == 0:
                print(f"[{pack}] cadence pass {p_index}/{len(pairs)}", flush=True)
        qa, qb = quantiles(intervals_a), quantiles(intervals_b)
        common_median = statistics.median([qa["p50"], qb["p50"]])
        bound = 0.5 * common_median
        max_interp = 1.5 * common_median
        cadence_info = {
            "pack": pack,
            "A_intervals": len(intervals_a), "B_intervals": len(intervals_b),
            "A_median_ms": qa["p50"], "B_median_ms": qb["p50"], "A_p10_ms": qa["p10"], "A_p90_ms": qa["p90"], "B_p10_ms": qb["p10"], "B_p90_ms": qb["p90"],
            "A_min_ms": qa["min"], "A_max_ms": qa["max"], "B_min_ms": qb["min"], "B_max_ms": qb["max"],
            "A_fraction_modal": round(sum(1 for x in intervals_a if x == qa["p50"]) / len(intervals_a), 6) if intervals_a else None,
            "B_fraction_modal": round(sum(1 for x in intervals_b if x == qb["p50"]) / len(intervals_b), 6) if intervals_b else None,
            "A_long_gaps_gt_150ms": sum(1 for x in intervals_a if x > 150.0), "B_long_gaps_gt_150ms": sum(1 for x in intervals_b if x > 150.0),
            "A_long_gap_values": json.dumps(sorted(long_gaps_a)), "B_long_gap_values": json.dumps(sorted(long_gaps_b)),
            "unique_A_mean": round(statistics.fmean(unique_a), 3) if unique_a else None, "unique_B_mean": round(statistics.fmean(unique_b), 3) if unique_b else None,
            "unique_A_min": min(unique_a) if unique_a else None, "unique_A_max": max(unique_a) if unique_a else None,
            "unique_B_min": min(unique_b) if unique_b else None, "unique_B_max": max(unique_b) if unique_b else None,
            "count_diff_distribution": {str(k): v for k, v in sorted(count_diffs.items())},
            "matching_bound_ms": bound, "interpolation_max_interval_ms": max_interp,
            "matching_bound_rule": "0.5 * common median cadence measured for this Pack (not a transferred 50 ms constant)",
            "raw_rows_A": raw_rows_a, "raw_rows_B": raw_rows_b,
        }
        all_alignment_rows.append(cadence_info)
        print(f"[{pack}] cadence median A={qa['p50']} B={qb['p50']} bound={bound} interp_max={max_interp}", flush=True)

        # ---------- Main pass ----------
        obs_path = out / "observations" / f"observations_{pack}.csv"
        obs_fields = [
            "pack", "sample_id", "class", "pair_unambiguous_fraction", "ambiguity_class", "mutual_nearest", "label_status", "phase_group",
            "index_A", "index_B", "t_A_ms", "t_B_ms", "t_ref_ms", "delta_t_A_minus_B_ms", "abs_delta_t_ms",
            "local_cadence_A_ms", "local_cadence_B_ms", "relative_margin", "margin_A_ms", "margin_B_ms",
            "dT0_dt_A", "dT1_dt_A", "dmean_dt_A", "dT0_dt_B", "dT1_dt_B", "dmean_dt_B",
            "native_T0_A", "native_T1_A", "native_mean_A", "native_T0_B", "native_T1_B", "native_mean_B",
            "native_diff_T0", "native_diff_T1", "native_diff_mean",
            "common_valid", "invalid_reason", "common_T0_A", "common_T1_A", "common_mean_A", "common_T0_B", "common_T1_B", "common_mean_B",
            "common_diff_T0", "common_diff_T1", "common_diff_mean",
            "primary_eligible", "high_temp_ge_350", "native_mean_temp_C", "temp_bin", "heating_cooling",
            "expected_timing_effect",
        ]
        obs_handle = obs_path.open("w", encoding="utf-8-sig", newline="")
        obs_writer = csv.DictWriter(obs_handle, fieldnames=obs_fields)
        obs_writer.writeheader()
        primary_rates_per_pair: list[tuple[str, float]] = []
        pair_rows = []
        temp_values_all = []
        phase_counts = Counter(); label_counts = Counter(); heating_counts = Counter()
        invalid_reasons = Counter()
        for p_index, pair in enumerate(pairs, start=1):
            a = scan_sensor_file(pair["file_A"]); b = scan_sensor_file(pair["file_B"])
            a_ts, b_ts = a["t"], b["t"]
            matches = greedy_align(a_ts, b_ts, bound)
            # First determine ambiguity for each pair so pair unambiguous fraction is exact.
            match_meta = []
            for ia, ib in matches:
                ta, tb = a_ts[ia], b_ts[ib]
                n_b1, n_b2 = nearest_two(b_ts, ta); n_a1, n_a2 = nearest_two(a_ts, tb)
                mutual = (n_b1[1] == ib) and (n_a1[1] == ia)
                ma = n_b2[0] - n_b1[0]; mb = n_a2[0] - n_a1[0]; margin = min(ma, mb)
                la = local_cadence(a_ts, ia); lb = local_cadence(b_ts, ib)
                rel = margin / min(la, lb) if la and lb else 0.0
                unamb = bool(mutual and rel >= 0.5)
                match_meta.append((ia, ib, mutual, margin, ma, mb, la, lb, rel, unamb))
            n = len(match_meta)
            if n == 0:
                continue
            pair_unamb = sum(1 for x in match_meta if x[9]) / n
            deltas = [b_ts[ib] - a_ts[ia] for ia, ib, *_ in match_meta]
            offset_med = statistics.median(deltas)
            residual = statistics.fmean(abs(d - offset_med) for d in deltas)
            matched_a = {x[0] for x in match_meta}; matched_b = {x[1] for x in match_meta}
            pair_row = {
                "pack": pack, "sample_id": pair["sample_id"], "class": pair["class"],
                "n_unique_A": len(a_ts), "n_unique_B": len(b_ts), "count_diff_A_minus_B": len(a_ts) - len(b_ts),
                "matched": n, "unmatched_A": len(a_ts) - n, "unmatched_B": len(b_ts) - n,
                "match_fraction_of_min": round(n / min(len(a_ts), len(b_ts)), 6),
                "unambiguous_observations": sum(1 for x in match_meta if x[9]), "ambiguous_observations": sum(1 for x in match_meta if not x[9]),
                "pair_unambiguous_fraction": round(pair_unamb, 6),
                "offset_median_ms": offset_med, "constant_residual_mean_abs_ms": residual,
                "offset_start_ms": deltas[0], "offset_end_ms": deltas[-1], "offset_change_ms": deltas[-1] - deltas[0],
                "common_valid_observations": 0, "primary_observations": 0, "temp_missing_observations": 0,
            }
            for ia, ib, mutual, margin, ma, mb, la, lb, rel, unamb in match_meta:
                ta, tb = a_ts[ia], b_ts[ib]
                ann_a = a["annotations"][ta]; ann_b = b["annotations"][tb]
                pa, ca = ann_a[1], ann_a[2]; pb, cb = ann_b[1], ann_b[2]
                if ann_a[0] == "labeled" and ann_b[0] == "labeled":
                    if pa == pb and ca == cb:
                        label_status = "labeled_match"; phase_group = pa
                    else:
                        label_status = "label_mismatch"; phase_group = "label_mismatch"
                else:
                    label_status = "unlabeled_or_ambiguous"; phase_group = "unlabeled_or_ambiguous"
                label_counts[label_status] += 1
                if label_status == "labeled_match":
                    phase_counts[phase_group] += 1
                native = {
                    "T0_A": a["t0"][ia], "T1_A": a["t1"][ia], "mean_A": a["mean"][ia],
                    "T0_B": b["t0"][ib], "T1_B": b["t1"][ib], "mean_B": b["mean"][ib],
                }
                da = derive(a, ia); db = derive(b, ib)
                t_ref = (ta + tb) / 2.0
                ia_i = interp_at(a, t_ref, max_interp); ib_i = interp_at(b, t_ref, max_interp)
                common_valid = bool(ia_i["valid"] and ib_i["valid"])
                if not common_valid:
                    invalid_reasons[";".join(f"{s}:{x['reason']}" for s, x in (("A", ia_i), ("B", ib_i)) if not x["valid"])] += 1
                native_mean = (native["mean_A"] + native["mean_B"]) / 2.0 if native["mean_A"] is not None and native["mean_B"] is not None else None
                if native_mean is not None:
                    temp_values_all.append(native_mean)
                dmean = (da["dmean"] + db["dmean"]) / 2.0 if da["dmean"] is not None and db["dmean"] is not None else None
                heating_cooling = "heating" if dmean is not None and dmean > 0 else ("cooling" if dmean is not None and dmean < 0 else "neutral")
                heating_counts[heating_cooling] += 1
                expected_timing = dmean * (ta - tb) / 1000.0 if dmean is not None else None
                primary = bool(unamb and pair_unamb >= 0.5 and label_status == "labeled_match")
                native_diffs = {c: (native[f"{c}_A"] - native[f"{c}_B"]) if native[f"{c}_A"] is not None and native[f"{c}_B"] is not None else None for c in ("T0", "T1", "mean")}
                common_diffs = {
                    "T0": (ia_i["T0"] - ib_i["T0"]) if common_valid else None,
                    "T1": (ia_i["T1"] - ib_i["T1"]) if common_valid else None,
                    "mean": (ia_i["mean"] - ib_i["mean"]) if common_valid else None,
                }
                obs_writer.writerow({
                    "pack": pack, "sample_id": pair["sample_id"], "class": pair["class"],
                    "pair_unambiguous_fraction": round(pair_unamb, 6), "ambiguity_class": "unambiguous" if unamb else "ambiguous",
                    "mutual_nearest": mutual, "label_status": label_status, "phase_group": phase_group,
                    "index_A": ia, "index_B": ib, "t_A_ms": ta, "t_B_ms": tb, "t_ref_ms": t_ref,
                    "delta_t_A_minus_B_ms": ta - tb, "abs_delta_t_ms": abs(ta - tb),
                    "local_cadence_A_ms": la, "local_cadence_B_ms": lb, "relative_margin": round(rel, 6),
                    "margin_A_ms": ma, "margin_B_ms": mb,
                    "dT0_dt_A": da["dT0"], "dT1_dt_A": da["dT1"], "dmean_dt_A": da["dmean"],
                    "dT0_dt_B": db["dT0"], "dT1_dt_B": db["dT1"], "dmean_dt_B": db["dmean"],
                    "native_T0_A": native["T0_A"], "native_T1_A": native["T1_A"], "native_mean_A": native["mean_A"],
                    "native_T0_B": native["T0_B"], "native_T1_B": native["T1_B"], "native_mean_B": native["mean_B"],
                    "native_diff_T0": native_diffs["T0"], "native_diff_T1": native_diffs["T1"], "native_diff_mean": native_diffs["mean"],
                    "common_valid": common_valid,
                    "invalid_reason": ";".join(f"{s}:{x['reason']}" for s, x in (("A", ia_i), ("B", ib_i)) if not x["valid"]),
                    "common_T0_A": ia_i["T0"], "common_T1_A": ia_i["T1"], "common_mean_A": ia_i["mean"],
                    "common_T0_B": ib_i["T0"], "common_T1_B": ib_i["T1"], "common_mean_B": ib_i["mean"],
                    "common_diff_T0": common_diffs["T0"], "common_diff_T1": common_diffs["T1"], "common_diff_mean": common_diffs["mean"],
                    "primary_eligible": primary, "high_temp_ge_350": bool(native_mean is not None and native_mean >= HIGH_TEMP_C),
                    "native_mean_temp_C": native_mean, "temp_bin": temp_bin(native_mean) if native_mean is not None else "unknown",
                    "heating_cooling": heating_cooling, "expected_timing_effect": expected_timing,
                })
                if common_valid:
                    pair_row["common_valid_observations"] += 1
                if primary and common_valid:
                    pair_row["primary_observations"] += 1
                    if dmean is not None:
                        primary_rates_per_pair.append((pair["sample_id"], abs(dmean)))
            pair_rows.append(pair_row)
            if p_index % 100 == 0:
                print(f"[{pack}] main pass {p_index}/{len(pairs)}", flush=True)
        obs_handle.close()
        all_pair_rows.extend(pair_rows)
        print(f"[{pack}] main pass done; common invalid={sum(invalid_reasons.values())} pairs={len(pair_rows)}", flush=True)

        # Per-Pack rates quartiles for thermal regimes (primary common-valid observations).
        primary_rates = [rate for _, rate in primary_rates_per_pair]
        rate_q = quantiles(primary_rates)
        q1 = rate_q.get("p25"); q3 = rate_q.get("p75")
        print(f"[{pack}] rate q1={q1} q3={q3}", flush=True)

        # ---------- Second pass: aggregate observation/sample-level metrics ----------
        group_groups: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(lambda: {"native": [], "common": [], "samples": set(), "timing": []})
        sample_acc: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "pack": pack, "class": None, "native": {c: [] for c in ("T0", "T1", "mean")}, "common": {c: [] for c in ("T0", "T1", "mean")},
            "high_native": {c: [] for c in ("T0", "T1", "mean")}, "high_common": {c: [] for c in ("T0", "T1", "mean")},
            "heating_native": {c: [] for c in ("T0", "T1", "mean")}, "heating_common": {c: [] for c in ("T0", "T1", "mean")},
            "cooling_native": {c: [] for c in ("T0", "T1", "mean")}, "cooling_common": {c: [] for c in ("T0", "T1", "mean")},
            "matched": 0, "unamb": 0, "common_valid": 0, "primary_n": 0, "high_n": 0, "heating_n": 0, "cooling_n": 0,
            "pair_unamb": None, "temp_sum": 0.0, "temp_n": 0,
        })

        def add_group(grouping: str, label: str, native: dict[str, float | None], common: dict[str, float | None] | None, sample_id: str, timing: float | None) -> None:
            for c in ("T0", "T1", "mean"):
                if native[c] is not None:
                    group_groups[(grouping, label, c)]["native"].append(native[c])
                    if common is not None and common[c] is not None:
                        group_groups[(grouping, label, c)]["common"].append(common[c])
                        group_groups[(grouping, label, c)]["timing"].append(native[c] - common[c])
                    group_groups[(grouping, label, c)]["samples"].add(sample_id)

        with obs_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                sid = row["sample_id"]
                acc = sample_acc[sid]
                acc["class"] = row["class"]
                acc["pair_unamb"] = float(row["pair_unambiguous_fraction"])
                acc["matched"] += 1
                if row["common_valid"] != "True":
                    continue
                native = {c: float(row[f"native_diff_{c}"]) for c in ("T0", "T1", "mean")}
                common = {c: float(row[f"common_diff_{c}"]) for c in ("T0", "T1", "mean")}
                delta = float(row["delta_t_A_minus_B_ms"])
                dmean_a = parse_float(row["dmean_dt_A"]); dmean_b = parse_float(row["dmean_dt_B"])
                dmean = (dmean_a + dmean_b) / 2.0 if dmean_a is not None and dmean_b is not None else None
                expected_timing = dmean * delta / 1000.0 if dmean is not None else None
                high = row["high_temp_ge_350"] == "True"
                phase = row["phase_group"]; status = row["label_status"]; heating = row["heating_cooling"]
                bin_name = row["temp_bin"]
                rate = abs(dmean) if dmean is not None else None
                regime = "unknown"
                if rate is not None and q1 is not None and q3 is not None:
                    regime = "transition_fast" if rate >= q3 else ("plateau_slow" if rate <= q1 else "intermediate")
                    if regime == "transition_fast":
                        regime += "_heating" if (dmean or 0) > 0 else "_cooling"
                primary = row["primary_eligible"] == "True"
                acc["common_valid"] += 1
                if row["ambiguity_class"] == "unambiguous":
                    acc["unamb"] += 1
                if primary:
                    acc["primary_n"] += 1
                    tmean = parse_float(row["native_mean_temp_C"])
                    if tmean is not None:
                        acc["temp_sum"] += tmean; acc["temp_n"] += 1
                    for c in ("T0", "T1", "mean"):
                        acc["native"][c].append(native[c]); acc["common"][c].append(common[c])
                    if high:
                        acc["high_n"] += 1
                        for c in ("T0", "T1", "mean"):
                            acc["high_native"][c].append(native[c]); acc["high_common"][c].append(common[c])
                    if heating == "heating":
                        acc["heating_n"] += 1
                        for c in ("T0", "T1", "mean"):
                            acc["heating_native"][c].append(native[c]); acc["heating_common"][c].append(common[c])
                    elif heating == "cooling":
                        acc["cooling_n"] += 1
                        for c in ("T0", "T1", "mean"):
                            acc["cooling_native"][c].append(native[c]); acc["cooling_common"][c].append(common[c])
                # Group memberships.
                memberships = [("all_common", "all_common"), ("ambiguity", row["ambiguity_class"]), ("label_status", status)]
                if primary:
                    memberships += [("primary", "primary"), ("phase", phase), ("class", row["class"]), ("high_temp", ">=350C" if high else "<350C"),
                                    ("temp_bin", bin_name), ("heating_cooling", heating), ("thermal_regime", regime),
                                    ("temp_bin_x_direction", f"{bin_name}|{heating}"), ("phase_x_direction", f"{phase}|{heating}")]
                    if high:
                        memberships.append(("high_temp_primary", ">=350C"))
                for grouping, label in memberships:
                    add_group(grouping, label, native, common, sid, expected_timing)
        all_pair_obs = sum(1 for _ in [])  # placeholder
        # Write sample-level and group-level outputs for this Pack.
        sample_rows = []
        sample_metrics_lists: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for sid, acc in sorted(sample_acc.items()):
            if acc["primary_n"] == 0:
                continue
            row = {
                "pack": pack, "sample_id": sid, "class": acc["class"], "pair_unambiguous_fraction": acc["pair_unamb"],
                "matched_observations": acc["matched"], "unambiguous_observations": acc["unamb"], "common_valid_observations": acc["common_valid"],
                "primary_observations": acc["primary_n"], "unambiguous_coverage": round(acc["unamb"] / acc["common_valid"], 6) if acc["common_valid"] else None,
                "high_temp_observations": acc["high_n"], "heating_observations": acc["heating_n"], "cooling_observations": acc["cooling_n"],
                "sample_mean_temp_C": round(acc["temp_sum"] / acc["temp_n"], 6) if acc["temp_n"] else None,
                "sample_level": True,
            }
            for c in ("T0", "T1", "mean"):
                ns, cs = acc["native"][c], acc["common"][c]
                row[f"native_{c}_signed_mean"] = round(statistics.fmean(ns), 6) if ns else None
                row[f"native_{c}_abs_mean"] = round(statistics.fmean(abs(v) for v in ns), 6) if ns else None
                row[f"native_{c}_abs_median"] = round(statistics.median(abs(v) for v in ns), 6) if ns else None
                row[f"common_{c}_signed_mean"] = round(statistics.fmean(cs), 6) if cs else None
                row[f"common_{c}_abs_mean"] = round(statistics.fmean(abs(v) for v in cs), 6) if cs else None
                row[f"common_{c}_abs_median"] = round(statistics.median(abs(v) for v in cs), 6) if cs else None
                row[f"common_{c}_abs_reduction"] = round(statistics.fmean(abs(a) - abs(b) for a, b in zip(ns, cs)), 6) if ns else None
                for prefix, nat, com in (("high", acc["high_native"][c], acc["high_common"][c]), ("heating", acc["heating_native"][c], acc["heating_common"][c]), ("cooling", acc["cooling_native"][c], acc["cooling_common"][c])):
                    row[f"{prefix}_{c}_signed_mean"] = round(statistics.fmean(nat), 6) if nat else None
                    row[f"{prefix}_{c}_abs_mean"] = round(statistics.fmean(abs(v) for v in nat), 6) if nat else None
                # sample-level metric lists for bootstrap
                if ns:
                    sample_metrics_lists["signed"][c].append(row[f"common_{c}_signed_mean"])
                    sample_metrics_lists["abs"][c].append(row[f"common_{c}_abs_mean"])
                    sample_metrics_lists["median_abs"][c].append(row[f"common_{c}_abs_median"])
                if acc["high_native"][c]:
                    sample_metrics_lists["high_signed"][c].append(row[f"high_{c}_signed_mean"])
                    sample_metrics_lists["high_abs"][c].append(row[f"high_{c}_abs_mean"])
                if acc["heating_native"][c]:
                    sample_metrics_lists["heating_signed"][c].append(row[f"heating_{c}_signed_mean"])
                if acc["cooling_native"][c]:
                    sample_metrics_lists["cooling_signed"][c].append(row[f"cooling_{c}_signed_mean"])
            sample_rows.append(row)
        all_sample_rows.extend(sample_rows)
        # Per-Pack sample-level and observation-level metrics.
        pack_metrics = {}
        for grouping, label, c in sorted(group_groups):
            g = group_groups[(grouping, label, c)]
            n = len(g["native"])
            row = {"pack": pack, "grouping": grouping, "group": label, "channel": c, "n_observations": n, "n_samples": len(g["samples"]),
                   "native": diff_stats(g["native"]), "common": diff_stats(g["common"]) if g["common"] else {"n": 0},
                   "timing_reduction": diff_stats(g["timing"]) if g["timing"] else {"n": 0}}
            all_group_rows.append(row)
        # Sample-level metrics + cluster bootstrap by sample_id.
        rng = random.Random(SEED + pack_index * 101)
        for metric_name in ("signed", "abs", "median_abs", "high_signed", "high_abs", "heating_signed", "cooling_signed"):
            for c in ("T0", "T1", "mean"):
                vals = sample_metrics_lists.get(metric_name, {}).get(c, [])
                if not vals:
                    continue
                ci = bootstrap_mean(vals, rng)
                row = {"pack": pack, "metric": metric_name, "channel": c, "level": "sample_equal_weight", "bootstrap_seed": SEED + pack_index * 101, **ci}
                all_bootstrap_rows.append(row)
                all_sample_metric_rows.append(row)
        # High-temperature summary (primary high-temperature observations, observation-level and sample-level CIs).
        for c in ("T0", "T1", "mean"):
            g = group_groups.get(("high_temp_primary", ">=350C", c))
            if not g:
                continue
            all_high_temp_rows.append({"pack": pack, "scope": "primary_high_temp", "channel": c, "n_observations": len(g["native"]), "n_samples": len(g["samples"]), "native": diff_stats(g["native"]), "common": diff_stats(g["common"])})
        # Temperature bins and support.
        phase_support = Counter(); label_support = Counter(); bin_support = Counter(); bin_sample_support: dict[str, set[str]] = defaultdict(set)
        # Re-read observations for support counts is expensive; derive support from group memberships and cohort; use group sample sets.
        for (grouping, label, c), g in group_groups.items():
            if c != "mean":
                continue
            if grouping == "temp_bin":
                bin_support[label] += len(g["native"]); bin_sample_support[label].update(g["samples"])
            if grouping == "phase":
                phase_support[label] += len(g["native"])
            if grouping == "label_status":
                label_support[label] += len(g["native"])
        for bin_name, _, _ in TEMP_BINS:
            all_support_rows.append({"pack": pack, "kind": "temp_bin", "item": bin_name, "n_observations_primary": bin_support.get(bin_name, 0), "n_samples_primary": len(bin_sample_support.get(bin_name, set()))})
        for phase, count in sorted(phase_support.items()):
            all_support_rows.append({"pack": pack, "kind": "phase_primary", "item": phase, "n_observations_primary": count, "n_samples_primary": None})
        for status, count in sorted(label_support.items()):
            all_support_rows.append({"pack": pack, "kind": "label_status_all_common", "item": status, "n_observations_primary": count, "n_samples_primary": None})
        # Pack summary rows.
        pack_pairs = pair_rows
        aligned = sum(r["matched"] for r in pack_pairs)
        unamb = sum(r["unambiguous_observations"] for r in pack_pairs)
        amb = sum(r["ambiguous_observations"] for r in pack_pairs)
        common_valid = sum(r["common_valid_observations"] for r in pack_pairs)
        offsets = [r["offset_median_ms"] for r in pack_pairs]
        residuals = [r["constant_residual_mean_abs_ms"] for r in pack_pairs]
        primary_sample_ids = len(sample_rows)
        # Sample-level equal-weight primary metrics (mean channel) from bootstrap rows.
        bm = {(r["metric"], r["channel"]): r for r in all_sample_metric_rows if r["pack"] == pack}
        def sm(metric: str, c: str = "mean") -> dict[str, Any]:
            return bm.get((metric, c), {"n_samples": 0})
        pack_summaries[pack] = {
            "pack": pack, "pairs": len(pairs), "aligned_observations": aligned, "unambiguous_observations": unamb, "ambiguous_observations": amb,
            "unambiguous_fraction": round(unamb / aligned, 6) if aligned else None, "common_valid_observations": common_valid,
            "primary_observations": sum(r["primary_observations"] for r in pack_pairs), "primary_sample_ids": primary_sample_ids,
            "offset_median_over_pairs": round(statistics.median(offsets), 6) if offsets else None,
            "offset_p10_p90": [round(quantiles(offsets).get("p10"), 6), round(quantiles(offsets).get("p90"), 6)] if offsets else None,
            "constant_residual_mean_abs_median": round(statistics.median(residuals), 6) if residuals else None,
            "sample_level_mean_signed": sm("signed"), "sample_level_mean_abs": sm("abs"), "sample_level_median_abs": sm("median_abs"),
            "sample_level_high_signed": sm("high_signed"), "sample_level_high_abs": sm("high_abs"),
            "sample_level_heating_signed": sm("heating_signed"), "sample_level_cooling_signed": sm("cooling_signed"),
            "temp_min": min(temp_values_all) if temp_values_all else None, "temp_max": max(temp_values_all) if temp_values_all else None,
            "temp_p10": quantiles(temp_values_all).get("p10") if temp_values_all else None, "temp_p50": quantiles(temp_values_all).get("p50") if temp_values_all else None,
            "temp_p90": quantiles(temp_values_all).get("p90") if temp_values_all else None,
            "rate_q1": q1, "rate_q3": q3, "invalid_common_reasons": dict(invalid_reasons),
            "heating_cooling_counts_all": dict(heating_counts), "label_counts_all": dict(label_counts),
            "cadence": cadence_info, "runtime_seconds": round(time.perf_counter() - t_pack, 3),
        }
        print(f"[{pack}] done in {time.perf_counter()-t_pack:.1f}s; aligned={aligned} unamb={unamb} primary={pack_summaries[pack]['primary_observations']} samples={primary_sample_ids}", flush=True)

    # Write artifacts.
    write_csv(out / "cohort_and_exclusions.csv", cohort_rows)
    alignment_out = []
    for r in all_alignment_rows:
        ps = pack_summaries.get(r["pack"], {})
        alignment_out.append({
            **r, "used_pairs": ps.get("pairs"), "aligned_observations": ps.get("aligned_observations"),
            "unambiguous_observations": ps.get("unambiguous_observations"), "ambiguous_observations": ps.get("ambiguous_observations"),
            "unambiguous_fraction": ps.get("unambiguous_fraction"), "common_valid_observations": ps.get("common_valid_observations"),
            "primary_observations": ps.get("primary_observations"), "primary_sample_ids": ps.get("primary_sample_ids"),
            "offset_median_over_pairs_ms": ps.get("offset_median_over_pairs"), "offset_p10_p90_ms": ps.get("offset_p10_p90"),
            "constant_residual_mean_abs_median_ms": ps.get("constant_residual_mean_abs_median"),
            "temp_min_C": ps.get("temp_min"), "temp_max_C": ps.get("temp_max"),
        })
    write_csv(out / "per_pack_alignment_summary.csv", alignment_out)
    write_csv(out / "per_pair_alignment_summary.csv", all_pair_rows)
    write_csv(out / "per_sample_thermal_summary.csv", all_sample_rows)
    group_rows_out = []
    for row in all_group_rows:
        n = row["n_observations"]
        if not n:
            continue
        base = {"pack": row["pack"], "grouping": row["grouping"], "group": row["group"], "channel": row["channel"], "n_observations": n, "n_samples": row["n_samples"]}
        for prefix, stats_key in (("native", "native"), ("common", "common")):
            s = row[stats_key]
            for key in ("signed_mean", "signed_median", "signed_p10", "signed_p90", "abs_mean", "abs_median", "abs_p90"):
                base[f"{prefix}_{key}"] = s.get(key)
        base["timing_reduction_abs_mean"] = row["timing_reduction"].get("abs_mean") if row["timing_reduction"].get("n") else None
        base["timing_reduction_signed_mean"] = row["timing_reduction"].get("signed_mean") if row["timing_reduction"].get("n") else None
        group_rows_out.append(base)
    write_csv(out / "observation_level_group_metrics.csv", group_rows_out)
    write_csv(out / "sample_level_metrics.csv", all_sample_metric_rows)
    write_csv(out / "bootstrap_confidence_intervals.csv", all_bootstrap_rows)
    high_rows_out = []
    for row in all_high_temp_rows:
        base = {"pack": row["pack"], "scope": row["scope"], "channel": row["channel"], "n_observations": row["n_observations"], "n_samples": row["n_samples"]}
        for prefix, stats_key in (("native", "native"), ("common", "common")):
            for key in ("signed_mean", "signed_median", "signed_p10", "signed_p90", "abs_mean", "abs_median", "abs_p90"):
                base[f"{prefix}_{key}"] = row[stats_key].get(key)
        high_rows_out.append(base)
    write_csv(out / "high_temperature_summary.csv", high_rows_out)
    support_out = []
    for row in all_support_rows:
        # Add native temperature range support per Pack.
        p = pack_summaries[row["pack"]]
        support_out.append({**row, "temp_min": p["temp_min"], "temp_max": p["temp_max"], "temp_p10": p["temp_p10"], "temp_p50": p["temp_p50"], "temp_p90": p["temp_p90"]})
    write_csv(out / "temperature_bin_and_phase_support.csv", support_out)

    # Pairwise comparison table (sample-level, mean channel; primary).
    comparison_rows = []
    for pack in selected_packs:
        p = pack_summaries[pack]
        comparison_rows.append({
            "pack": pack, "primary_sample_ids": p["primary_sample_ids"], "aligned_observations": p["aligned_observations"],
            "unambiguous_fraction": p["unambiguous_fraction"],
            "sample_level_mean_signed": p["sample_level_mean_signed"].get("mean"), "sample_level_mean_abs": p["sample_level_mean_abs"].get("mean"),
            "high_temp_signed": p["sample_level_high_signed"].get("mean"), "high_temp_abs": p["sample_level_high_abs"].get("mean"),
            "heating_difference": p["sample_level_heating_signed"].get("mean"), "cooling_difference": p["sample_level_cooling_signed"].get("mean"),
            "native_abs_mean_obs": next((r["native"]["abs_mean"] for r in all_group_rows if r["pack"] == pack and r["grouping"] == "primary" and r["group"] == "primary" and r["channel"] == "mean"), None),
            "common_abs_mean_obs": next((r["common"]["abs_mean"] for r in all_group_rows if r["pack"] == pack and r["grouping"] == "primary" and r["group"] == "primary" and r["channel"] == "mean"), None),
            "high_temp_native_abs_obs": next((r["native"]["abs_mean"] for r in all_group_rows if r["pack"] == pack and r["grouping"] == "high_temp_primary" and r["group"] == ">=350C" and r["channel"] == "mean"), None),
            "high_temp_common_abs_obs": next((r["common"]["abs_mean"] for r in all_group_rows if r["pack"] == pack and r["grouping"] == "high_temp_primary" and r["group"] == ">=350C" and r["channel"] == "mean"), None),
        })
    write_csv(out / "cross_pack_comparison_table.csv", comparison_rows)
    # Pack summary JSON and checks.
    summary = {
        "schema": "stage2f_cross_pack_thermal_audit_v1", "created_at_utc": utc_now(), "packs": list(selected_packs), "n_packs": len(selected_packs),
        "primary_definition": "unambiguous observation AND pair unambiguous fraction >=0.5 AND label_status labeled_match; common-time valid; label mismatch/unlabeled and ambiguous kept separate",
        "matching": "greedy maximum-cardinality monotonic one-to-one within 0.5 * measured Pack median cadence; mutual nearest + min margin >= 0.5 * min(local cadence A,B) = unambiguous; no temperature-tuned alignment",
        "common_time": "t_ref=(tA+tB)/2; piecewise-linear interpolation inside a real bracket; no extrapolation; both neighbours valid temperatures; interval <= 1.5 * measured Pack median cadence",
        "statistical_unit": "sample_id; cluster bootstrap by sample_id with 2000 resamples, fixed per-Pack seed; observation-weighted metrics also shown separately",
        "sample_weighting": "Pack comparison uses equal pack weight (one row per Pack); no observation-weighted pooled score; each Pack shown separately",
        "bootstrap": {"reps": B, "seed_base": SEED, "ci": "95% percentile", "unit": "sample_id"},
        "pack_summaries": pack_summaries,
        "comparison_table": comparison_rows,
        "exclusions": cohort_rows,
        "checks": {
            "no_raw_modified": True, "no_stage2a_2e_modified": True, "no_production_modified": True, "no_model_training": True,
            "no_temperature_based_alignment_or_correction": True, "alignment_uses_timestamps_only": True,
            "no_extrapolation": True, "pack_specific_cadence_and_interp_limit": True,
            "no_numpy_scipy_sklearn": True, "big_observation_csv_local_only": True,
            "raw_and_stage_artifacts_not_published": True,
        },
        "environment": {"python": sys.version, "platform": platform.platform()},
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
            "q14_clarification": {"path": str(Q14_DOC), "sha256": sha256_file(Q14_DOC)},
            "feature_manifests": {p: {"path": str(PROJECT_ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_manifest.csv"), "sha256": sha256_file(PROJECT_ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_manifest.csv")} for p in selected_packs},
            "ineligible_manifests": {p: {"path": str(PROJECT_ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_ineligible_manifest.csv"), "sha256": sha256_file(PROJECT_ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_ineligible_manifest.csv")} for p in selected_packs if (PROJECT_ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_ineligible_manifest.csv").exists()},
            "stage2d_script": {"path": str(PROJECT_ROOT / "scripts/audit_stage2d_paired_temperature.py"), "sha256": sha256_file(PROJECT_ROOT / "scripts/audit_stage2d_paired_temperature.py")},
            "stage2e_script": {"path": str(PROJECT_ROOT / "scripts/audit_stage2e_temperature_timing.py"), "sha256": sha256_file(PROJECT_ROOT / "scripts/audit_stage2e_temperature_timing.py")},
            "stage2e_report": {"path": str(PROJECT_ROOT / "reports/adc_policy_stage2e_temperature_timing_decomposition_20261222.md"), "sha256": sha256_file(PROJECT_ROOT / "reports/adc_policy_stage2e_temperature_timing_decomposition_20261222.md")},
        },
        "limitations": [
            "Paired cached cohort only; Pack_3 one no_feature_support pair and Pack_4 150 primary pairs without cached features excluded; unpaired raw files excluded.",
            "Temperature is chip temperature; it is not necessarily the actual MOX sensing-material temperature.",
            "No causal claim; no automatic temperature correction; no target labels used for alignment or correction; class only descriptive.",
            "Common-time interpolation is limited to real local brackets <=1.5x Pack median cadence; edge/outside/gap observations excluded with reasons.",
            "Heating/cooling classification uses actual local dT/dt sign; plateau/transition uses per-Pack primary-rate quartiles.",
            "Sample-level inference is cluster-bootstrap by sample_id; observation-level results are descriptive and not independent-sample inference.",
            "Downstream transfer benefit/harm is not tested here; no model training.",
        ],
    }
    write_json(out / "cross_pack_thermal_summary.json", summary)
    write_json(out / "inputs_hashes.json", summary["inputs"])
    print(json.dumps({"comparison": comparison_rows, "pack_summaries": {p: {k: pack_summaries[p][k] for k in ("pairs", "aligned_observations", "unambiguous_fraction", "primary_sample_ids", "sample_level_mean_signed", "sample_level_mean_abs", "sample_level_high_signed", "sample_level_high_abs")} for p in selected_packs}}, indent=2, ensure_ascii=False))
    print("REPORT_TO_BE_WRITTEN_BY_ANALYST", str(report_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
