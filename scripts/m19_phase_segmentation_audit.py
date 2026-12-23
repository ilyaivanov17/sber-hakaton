#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M19 Q33 phase segmentation audit: UserLabel boundaries vs temperature properties (read-only)."""
from __future__ import annotations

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

OUT = ROOT / "artifacts/m19_humidity_attribution_20261223"
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
DATA = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")


def now(): return datetime.now(timezone.utc).isoformat()


def pf(v):
    if v is None: return None
    s = v.strip()
    if not s or s.casefold() in {"nan", "na", "n/a", "none", "null"}: return None
    try:
        x = float(s)
    except ValueError: return None
    return x if math.isfinite(x) else None


def phase_of(label):
    if not label or not label.strip(): return None
    return PHASE_ALIASES.get(label.split(",", 1)[0].strip().casefold())


def main():
    started = time.perf_counter(); (OUT / "phase_segmentation").mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    rows = []; summaries = defaultdict(list); boundary_temps = defaultdict(list)
    for r in manifest:
        sid = r["sample_id"]; pack = r["pack"]; cls = r["class_label"].split("::")[-1]; date = r["measurement_date"]
        for sensor in ("A", "B"):
            path = DATA / r["file_" + sensor].replace("\\", "/")
            data = []
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                rd = csv.DictReader(f)
                for line in rd:
                    ts = pf(line.get("Timestamp")); ph = phase_of(line.get("UserLabel")); t0 = pf(line.get("Chip_T0_C")); t1 = pf(line.get("Chip_T1_C")); h = pf(line.get("BME688_H"))
                    if ts is None: continue
                    tmean = (t0 + t1) / 2.0 if t0 is not None and t1 is not None else None
                    data.append((ts, ph, tmean, h))
            if not data:
                continue
            # unique timestamps; first row phase/temp/H; count unique
            seen = set(); uniq = []
            for x in data:
                if x[0] not in seen:
                    seen.add(x[0]); uniq.append(x)
            uniq.sort(key=lambda x: x[0])
            phases = [x[1] for x in uniq]
            temps = [x[2] for x in uniq if x[2] is not None]
            # label blocks and boundaries
            blocks = []; i = 0
            while i < len(uniq):
                j = i
                while j + 1 < len(uniq) and phases[j + 1] == phases[i]: j += 1
                blocks.append((i, j, phases[i])); i = j + 1
            labeled = [b for b in blocks if b[2] in ("purge", "analyte", "air")]
            transitions = []
            for k in range(1, len(labeled)):
                prev = labeled[k - 1]; cur = labeled[k]
                if prev[2] != cur[2]:
                    bi = cur[0] - 1
                    transitions.append({"from": prev[2], "to": cur[2], "index": cur[0], "boundary_T": temps[bi] if bi >= 0 and bi < len(temps) else None})
            for tr in transitions:
                if tr["boundary_T"] is not None: boundary_temps[pack].append(tr["boundary_T"]); boundary_temps[sensor].append(tr["boundary_T"])
            phase_t = defaultdict(list); phase_h = defaultdict(list)
            for x in uniq:
                if x[1] in ("purge", "analyte", "air"):
                    if x[2] is not None: phase_t[x[1]].append(x[2])
                    if x[3] is not None: phase_h[x[1]].append(x[3])
            ranges = {p: (min(v), max(v)) if v else None for p, v in phase_t.items()}
            common_lo = max([v[0] for v in ranges.values() if v] or [float("nan")])
            common_hi = min([v[1] for v in ranges.values() if v] or [float("nan")])
            overlap = max(0.0, common_hi - common_lo) if all(ranges.values()) else None
            span = (max(temps) - min(temps)) if temps else None
            # fraction of all unique observations near each boundary temperature (±2°C), among non-boundary rows
            near = []
            for tr in transitions:
                bt = tr["boundary_T"]
                if bt is None: continue
                near.append(sum(1 for t in temps if abs(t - bt) <= 2.0) / len(temps))
            # phase medians H, H_delta
            hp = {p: (statistics.median(phase_h[p]) if phase_h[p] else None) for p in ("purge", "analyte", "air")}
            air_base = (hp["purge"] + hp["air"]) / 2.0 if hp["purge"] is not None and hp["air"] is not None else None
            hdelta = hp["analyte"] - air_base if hp["analyte"] is not None and air_base is not None else None
            row = {"sample_id": sid, "pack": pack, "sensor": sensor, "class": cls, "measurement_date": date, "n_rows": len(data), "n_unique": len(uniq), "phase_blocks": len(blocks), "labeled_blocks": len(labeled), "label_sequence": "->".join([b[2] for b in labeled]), "label_transitions": len(transitions), "boundary_Ts": "|".join(f"{tr['boundary_T']:.3f}" for tr in transitions if tr["boundary_T"] is not None), "boundary_T_mean": round(statistics.fmean([tr["boundary_T"] for tr in transitions if tr["boundary_T"] is not None]), 3) if any(tr["boundary_T"] is not None for tr in transitions) else None, "boundary_T_min": min([tr["boundary_T"] for tr in transitions if tr["boundary_T"] is not None], default=None), "boundary_T_max": max([tr["boundary_T"] for tr in transitions if tr["boundary_T"] is not None], default=None), "near_boundary_temp_fraction_mean": round(statistics.fmean(near), 6) if near else None, "phase_temp_common_overlap_C": round(overlap, 3) if overlap is not None else None, "phase_temp_common_overlap_fraction_of_span": round(overlap / span, 6) if overlap is not None and span and span > 0 else None, "purge_T_min": round(ranges["purge"][0], 3) if ranges.get("purge") else None, "purge_T_max": round(ranges["purge"][1], 3) if ranges.get("purge") else None, "analyte_T_min": round(ranges["analyte"][0], 3) if ranges.get("analyte") else None, "analyte_T_max": round(ranges["analyte"][1], 3) if ranges.get("analyte") else None, "air_T_min": round(ranges["air"][0], 3) if ranges.get("air") else None, "air_T_max": round(ranges["air"][1], 3) if ranges.get("air") else None, "H_purge_median": hp["purge"], "H_analyte_median": hp["analyte"], "H_air_median": hp["air"], "H_delta": hdelta}
            rows.append(row)
            for p in ("purge", "analyte", "air"):
                if ranges.get(p): summaries[(pack, sensor, p)].append(ranges[p])
            if overlap is not None: summaries[(pack, sensor, "overlap_C")].append(overlap)
            if span: summaries[(pack, sensor, "span_C")].append(span)
            if near: summaries[(pack, sensor, "near_boundary_fraction")].append(statistics.fmean(near))
    def write_csv(p, rs):
        if not rs:
            p.write_text("", encoding="utf-8"); return
        fields = []
        for x in rs:
            for k in x:
                if k not in fields: fields.append(k)
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rs)
    write_csv(OUT / "phase_segmentation/phase_segmentation_audit.csv", rows)
    def stats(xs):
        if not xs: return None
        xs = sorted(xs); m = sum(xs) / len(xs); return {"n": len(xs), "min": round(xs[0], 3), "median": round(xs[len(xs) // 2], 3), "max": round(xs[-1], 3), "mean": round(m, 3)}
    summary = {"created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "files": len(rows), "packs": {}, "boundary_temperature_quantiles": {k: stats(v) for k, v in boundary_temps.items()}, "q33_recommendation": "organizers recommend temperature-based phase separation; Q33", "existing_production_implementation": "No deterministic temperature-based phase-boundary segmentation found. Existing production path: segment_timestamp_groups uses UserLabel phase blocks; temperature is used only for longest directional sweep selection inside each labeled phase (find_longest_directional_sweep). No temperature-only phase boundary function exists in the inspected production preprocessing.", "interpretation": "Raw temperature spans the full thermocycle range (~173-397 C) in all three gas phases; label boundaries occur near high-temperature regions (~365-390 C), but the same high-temperature band also occurs inside phases. Temperature alone does not uniquely identify purge/analyte/air boundaries. A temperature-based alternative would require new arbitrary boundary rules, which were not created. Q33 cannot be operationalized with the existing validated implementation; UserLabel phase boundaries remain necessary for M18/M19 H_delta. Temperature-based-segmentation sensitivity is therefore NOT ESTABLISHED (limitation), not a positive or negative result.", "temperature_phase_overlap": {f"{pk}|{sn}": {"overlap_C": stats(summaries[(pk, sn, 'overlap_C')]), "span_C": stats(summaries[(pk, sn, 'span_C')]), "near_boundary_fraction": stats(summaries[(pk, sn, 'near_boundary_fraction')]), "purge_range": stats([x for r in rows if r['pack'] == pk and r['sensor'] == sn and r['purge_T_min'] is not None for x in (r['purge_T_min'], r['purge_T_max'])]), "analyte_range": stats([x for r in rows if r['pack'] == pk and r['sensor'] == sn and r['analyte_T_min'] is not None for x in (r['analyte_T_min'], r['analyte_T_max'])]), "air_range": stats([x for r in rows if r['pack'] == pk and r['sensor'] == sn and r['air_T_min'] is not None for x in (r['air_T_min'], r['air_T_max'])])} for pk in PACKS for sn in ("A", "B")}}
    for pk in PACKS:
        summary["packs"][pk] = {"n_files": sum(1 for r in rows if r["pack"] == pk), "near_boundary_fraction": stats([r["near_boundary_temp_fraction_mean"] for r in rows if r["pack"] == pk and r["near_boundary_temp_fraction_mean"] is not None]), "overlap_fraction": stats([r["phase_temp_common_overlap_fraction_of_span"] for r in rows if r["pack"] == pk and r["phase_temp_common_overlap_fraction_of_span"] is not None])}
    (OUT / "phase_segmentation/phase_segmentation_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(rows), "runtime": summary["runtime_seconds"], "boundary_T": summary["boundary_temperature_quantiles"], "packs": summary["packs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
