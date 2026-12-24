#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M18 BME688 inventory + per-file humidity feature extraction (read-only; no training)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.torch_native.preprocessing.normalization import PHASE_ALIASES  # noqa: E402

OUT = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
DATA = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
HUMIDITY_FEATURES = ["h_delta", "h_air_baseline", "h_analyte", "h_pre_air", "h_post_air", "h_pre_post_diff",
                     "h_within_analyte_std", "h_within_air_std", "h_purge_coverage", "h_analyte_coverage", "h_air_coverage",
                     "h_overall_coverage", "h_reliability", "h_available"]
PHASE_MAP = {"pre_air": "purge", "analyte": "analyte", "post_air": "air"}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_csv(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pf(v):
    if v is None: return None
    s = v.strip()
    if not s or s.casefold() in {"nan", "na", "n/a", "none", "null"}: return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def phase_of(label):
    if not label or not label.strip(): return None, None
    parts = label.split(",", 1); ph = PHASE_ALIASES.get(parts[0].strip().casefold())
    cycle = parts[1].strip() if len(parts) > 1 else ""
    return ph, cycle or None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT), help="Output directory for inventory and humidity feature artifacts.")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    started = time.perf_counter()
    (out / "inventory").mkdir(parents=True, exist_ok=True)
    (out / "humidity").mkdir(parents=True, exist_ok=True)
    manifest = read_csv(MANIFEST)
    inv_rows = []; feat_rows = []; classes = {}
    for r in manifest:
        sid = r["sample_id"]; p = r["pack"]; cls = r["class_label"].split("::")[-1]; date = r["measurement_date"]
        classes[sid] = cls
        for sensor in ("A", "B"):
            path = DATA / r["file_" + sensor].replace("\\", "/")
            row = {"sample_id": sid, "pack": p, "sensor": sensor, "class": cls, "measurement_date": date, "file": r["file_" + sensor], "file_exists": path.exists()}
            if not path.exists():
                inv_rows.append({**row, "column_present_H": False, "column_present_T": False, "column_present_P": False}); feat_rows.append({"sample_id": sid, "pack": p, "sensor": sensor, "humidity_available": 0, "h_available": 0, "fallback_reason": "file_missing"}); continue
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                cols = reader.fieldnames or []
                idx = {c: i for i, c in enumerate(cols)}
                has = {k: (k in idx) for k in ("BME688_H", "BME688_T", "BME688_P", "BME688_GasRes", " BME688_heaterTemp", " BME688_heaterControl")}
                labels = []; h_vals = []; t_vals = []; p_vals = []; bme_zero_rows = 0; rows = 0
                phase_h = defaultdict(list); phase_tot = Counter(); phase_valid = Counter(); cycles = set(); cycle_phase_h = defaultdict(lambda: defaultdict(list))
                for line in reader:
                    rows += 1
                    h = pf(line.get("BME688_H")); t = pf(line.get("BME688_T")); pr = pf(line.get("BME688_P"))
                    if h is not None: h_vals.append(h)
                    if t is not None: t_vals.append(t)
                    if pr is not None: p_vals.append(pr)
                    allzero = all((pf(line.get(c)) in (None, 0.0)) for c in ("BME688_H", "BME688_T", "BME688_P", "BME688_GasRes"))
                    if allzero: bme_zero_rows += 1
                    ph, cyc = phase_of(line.get("UserLabel"))
                    if ph in PHASE_MAP.values():
                        phase_tot[ph] += 1
                        labels.append(ph)
                        if h is not None:
                            phase_h[ph].append(h); phase_valid[ph] += 1
                            if cyc: phases = cyc; cycles.add(cyc); cycle_phase_h[cyc][ph].append(h)
                    else:
                        labels.append(None)
            def med(xs): return statistics.median(xs) if xs else None
            def stdev(xs): return statistics.pstdev(xs) if len(xs) > 1 else 0.0
            pre_h = med(phase_h.get("purge", [])); ana_h = med(phase_h.get("analyte", [])); post_h = med(phase_h.get("air", []))
            air_base = (pre_h + post_h) / 2.0 if pre_h is not None and post_h is not None else None
            h_delta = (ana_h - air_base) if ana_h is not None and air_base is not None else None
            h_pre_post = (pre_h - post_h) if pre_h is not None and post_h is not None else None
            cov = {"purge": (phase_valid["purge"] / phase_tot["purge"] if phase_tot["purge"] else 0.0), "analyte": (phase_valid["analyte"] / phase_tot["analyte"] if phase_tot["analyte"] else 0.0), "air": (phase_valid["air"] / phase_tot["air"] if phase_tot["air"] else 0.0)}
            overall_cov = len(h_vals) / rows if rows else 0.0
            all_zero_htp = bool(rows > 0 and len(h_vals) == rows and len(t_vals) == rows and len(p_vals) == rows and all(v == 0.0 for v in h_vals) and all(v == 0.0 for v in t_vals) and all(v == 0.0 for v in p_vals))
            h_const = bool(len(h_vals) > 0 and len(set(h_vals)) == 1)
            h_vals_range = (min(h_vals), max(h_vals)) if h_vals else (None, None)
            availability = bool(has["BME688_H"] and h_vals and not all_zero_htp and not h_const and pre_h is not None and ana_h is not None and post_h is not None and cov["purge"] > 0 and cov["analyte"] > 0 and cov["air"] > 0)
            reasons = []
            if not has["BME688_H"]: reasons.append("column_H_missing")
            if not h_vals: reasons.append("no_numeric_H")
            if all_zero_htp: reasons.append("all_zero_HTP_suspected_disabled")
            if h_const: reasons.append("constant_H")
            if pre_h is None or ana_h is None or post_h is None: reasons.append("phase_median_missing")
            if not (cov["purge"] > 0 and cov["analyte"] > 0 and cov["air"] > 0): reasons.append("phase_coverage_zero")
            cycle_deltas = {}
            for cyc, phm in cycle_phase_h.items():
                if all(k in phm for k in ("purge", "analyte", "air")):
                    cycle_deltas[cyc] = statistics.median(phm["analyte"]) - 0.5 * (statistics.median(phm["purge"]) + statistics.median(phm["air"]))
            cycle_consistency = (statistics.pstdev(list(cycle_deltas.values())) if len(cycle_deltas) > 1 else None)
            inv_rows.append({"sample_id": sid, "pack": p, "sensor": sensor, "class": cls, "measurement_date": date, "file": r["file_" + sensor], "rows": rows,
                             "column_present_H": has["BME688_H"], "column_present_T": has["BME688_T"], "column_present_P": has["BME688_P"],
                             "numeric_H": len(h_vals), "numeric_T": len(t_vals), "numeric_P": len(p_vals), "coverage_H": round(overall_cov, 6),
                             "nonfinite_H": rows - len(h_vals), "all_zero_candidate_HTP": all_zero_htp, "all_zero_bme_rows": bme_zero_rows,
                             "constant_H": h_const, "constant_T": bool(len(t_vals) > 0 and len(set(t_vals)) == 1), "constant_P": bool(len(p_vals) > 0 and len(set(p_vals)) == 1),
                             "H_min": h_vals_range[0], "H_max": h_vals_range[1], "H_mean": round(sum(h_vals) / len(h_vals), 6) if h_vals else None, "H_std": round(stdev(h_vals), 6) if h_vals else None,
                             "T_min": min(t_vals) if t_vals else None, "T_max": max(t_vals) if t_vals else None, "P_min": min(p_vals) if p_vals else None, "P_max": max(p_vals) if p_vals else None,
                             "cycle_values": "|".join(sorted(cycles)), "cycle_count": len(cycles), "cycle_delta_consistency_std": round(cycle_consistency, 6) if cycle_consistency is not None else None,
                             "humidity_available_primary": availability, "availability_reason": ";".join(reasons), "suspected_disabled_sensor": all_zero_htp,
                             "phase_purge_median_H": pre_h, "phase_analyte_median_H": ana_h, "phase_air_median_H": post_h, "phase_purge_rows": phase_tot["purge"], "phase_analyte_rows": phase_tot["analyte"], "phase_air_rows": phase_tot["air"],
                             "phase_purge_coverage": round(cov["purge"], 6), "phase_analyte_coverage": round(cov["analyte"], 6), "phase_air_coverage": round(cov["air"], 6),
                             "h_pre_post_difference": h_pre_post, "H_delta": h_delta, "sensitivity_alt_allzero_available": bool(has["BME688_H"] and h_vals and pre_h is not None and ana_h is not None and post_h is not None)})
            reliability = min(cov["purge"], cov["analyte"], cov["air"]) * (1.0 if not h_const else 0.0)
            feat_rows.append({"sample_id": sid, "pack": p, "sensor": sensor, "humidity_available": 1 if availability else 0,
                              "h_available": 1 if availability else 0, "fallback_reason": ";".join(reasons), "h_delta": h_delta, "h_air_baseline": air_base, "h_analyte": ana_h, "h_pre_air": pre_h, "h_post_air": post_h,
                              "h_pre_post_diff": h_pre_post, "h_within_analyte_std": stdev(phase_h.get("analyte", [])), "h_within_air_std": stdev(phase_h.get("air", [])),
                              "h_purge_coverage": round(cov["purge"], 6), "h_analyte_coverage": round(cov["analyte"], 6), "h_air_coverage": round(cov["air"], 6),
                              "h_overall_coverage": round(overall_cov, 6), "h_reliability": round(reliability, 6), "h_constant": 1 if h_const else 0,
                              "all_zero_htp": 1 if all_zero_htp else 0, "H_mean": round(sum(h_vals) / len(h_vals), 6) if h_vals else None, "H_min": h_vals_range[0], "H_max": h_vals_range[1],
                              "cycle_count": len(cycles), "cycle_delta_consistency_std": cycle_consistency})
    write_csv(out / "inventory/bme688_inventory.csv", inv_rows)
    write_csv(out / "humidity/humidity_features.csv", feat_rows)
    write_json(out / "humidity/humidity_feature_definitions.json", {"features": HUMIDITY_FEATURES, "definitions": {"h_delta": "H_analyte - (H_pre_air + H_post_air)/2; medians from raw UserLabel phases; pre_air=purge, post_air=air", "h_air_baseline": "(H_pre_air+H_post_air)/2", "h_pre_post_diff": "H_pre_air - H_post_air", "h_within_analyte_std": "population std of H within analyte phase", "h_within_air_std": "population std of H within air/post-purge phase", "h_purge_coverage": "valid H rows / rows in purge", "h_analyte_coverage": "valid H rows / rows in analyte", "h_air_coverage": "valid H rows / rows in air", "h_overall_coverage": "valid H rows / all rows", "h_reliability": "min phase H coverage, zero if H constant", "h_available": "1 iff H column present, numeric H present, not all-zero HTP, nonconstant H, all three phase medians and coverage >0"}, "source": "own raw file; Timestamp/UserLabel/BME688_H/T/P; no target labels; no paired target data; no cache/preprocessing changes", "phase_order": "purge (pre_air) -> analyte -> air (post_air)", "q44_policy": "all-zero HTP is flagged suspected_disabled_sensor and primary availability=0; sensitivity flag retained; not declared official sentinel"})
    # Inventory summary.
    def count(pred): return sum(1 for r in inv_rows if pred(r))
    inv_summary = {"created_at_utc": now(), "files": len(inv_rows), "pairs": len(manifest), "packs": {p: count(lambda r, p=p: r["pack"] == p) for p in PACKS}, "sensors": {s: count(lambda r, s=s: r["sensor"] == s) for s in ("A", "B")},
                   "column_present_H": count(lambda r: r["column_present_H"]), "column_present_T": count(lambda r: r["column_present_T"]), "column_present_P": count(lambda r: r["column_present_P"]),
                   "numeric_H_available": count(lambda r: r.get("numeric_H", 0) > 0), "all_zero_candidate_HTP": count(lambda r: r.get("all_zero_candidate_HTP")), "constant_H": count(lambda r: r.get("constant_H")),
                   "humidity_available_primary": count(lambda r: r.get("humidity_available_primary")), "suspected_disabled_sensor": count(lambda r: r.get("suspected_disabled_sensor")),
                   "cycle_value_counts": dict(Counter(r.get("cycle_values", "") for r in inv_rows)), "files_with_multiple_cycles": count(lambda r: int(r.get("cycle_count", 0)) > 1),
                   "H_range": [min(r["H_min"] for r in inv_rows if r.get("H_min") is not None), max(r["H_max"] for r in inv_rows if r.get("H_max") is not None)],
                   "T_range": [min(r["T_min"] for r in inv_rows if r.get("T_min") is not None), max(r["T_max"] for r in inv_rows if r.get("T_max") is not None)],
                   "P_range": [min(r["P_min"] for r in inv_rows if r.get("P_min") is not None), max(r["P_max"] for r in inv_rows if r.get("P_max") is not None)],
                   "availability_reasons": dict(Counter(r.get("availability_reason", "") for r in inv_rows if r.get("availability_reason")))}
    write_json(out / "inventory/bme688_inventory_summary.json", inv_summary)
    # H_delta source separability (class labels only for descriptive source diagnostic; no target selection).
    hrows = { (r["sample_id"], r["sensor"]): r for r in feat_rows }
    sep_rows = []; h_by_class = defaultdict(list); h_by_pack_sensor_class = defaultdict(list); h_by_date_class = defaultdict(list)
    for r in manifest:
        sid = r["sample_id"]; cls = r["class_label"].split("::")[-1]
        for sensor in ("A", "B"):
            hr = hrows.get((sid, sensor))
            if not hr or not hr["humidity_available"] or hr["h_delta"] is None: continue
            h_by_class[cls].append(hr["h_delta"]); h_by_pack_sensor_class[(r["pack"], sensor, cls)].append(hr["h_delta"]); h_by_date_class[(r["pack"], r["measurement_date"], cls)].append(hr["h_delta"])
    def stats(xs):
        if not xs: return {"n": 0}
        m = sum(xs) / len(xs); sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
        s = sorted(xs); return {"n": len(xs), "mean": round(m, 6), "std": round(sd, 6), "p10": round(s[int(0.1 * (len(s) - 1))], 6), "median": round(s[len(s) // 2], 6), "p90": round(s[int(0.9 * (len(s) - 1))], 6)}
    def eta(groups):
        vals = [v for g in groups.values() for v in g]
        if len(vals) < 3: return None
        m = sum(vals) / len(vals); sst = sum((v - m) ** 2 for v in vals); ssb = sum(len(g) * (sum(g) / len(g) - m) ** 2 for g in groups.values() if g)
        return round(ssb / sst, 6) if sst > 0 else None
    cmeans = {c: stats(v) for c, v in h_by_class.items()}
    sep_rows.append({"scope": "overall", "class": "all", "eta2": eta(h_by_class), "class_stats": json.dumps(cmeans)})
    for pack in PACKS:
        for sensor in ("A", "B"):
            groups = {c: h_by_pack_sensor_class[(pack, sensor, c)] for c in cmeans}
            sep_rows.append({"scope": f"{pack}|{sensor}", "class": "all", "eta2": eta(groups), "class_stats": json.dumps({c: stats(v) for c, v in groups.items()})})
    for cls, xs in h_by_class.items():
        sep_rows.append({"scope": "overall", "class": cls, "eta2": None, "class_stats": json.dumps(stats(xs))})
    write_csv(out / "humidity/h_delta_class_separability.csv", sep_rows)
    write_json(out / "humidity/h_delta_summary.json", {"created_at_utc": now(), "overall_eta2": eta(h_by_class), "class_stats": cmeans, "availability": inv_summary["humidity_available_primary"], "note": "source descriptive; class labels used only for diagnostic; no target labels; H definition fixed before target"})
    print(json.dumps({"inventory": inv_summary, "H_delta_eta2": eta(h_by_class), "class_stats": cmeans}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
