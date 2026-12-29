#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cadence / direction-threshold sensitivity audit for Pack_4 vs Pack_3 (team_data).

PT-004 treats an adjacent temperature step as heating/cooling only when
|dT| > 0.2 C. At Pack_4's 50 ms cadence this is 4 C/s, twice the 2 C/s implied
for Pack_3's 100 ms cadence; slow ramp segments are therefore split and the
"longest directional sweep" becomes a short fragment. This read-only diagnostic
recomputes selected-sweep common support for thresholds 0.2 / 0.1 / 0.05 C on
Pack_4 A (all PT-004 records) and 0.2 / 0.1 C on a deterministic Pack_3 A sample.
No production/config/cache change; output only under reports/team_data_20261229/.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.filtering import butterworth_filter_temperature  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import _mean_temperature, load_feature_pipeline_config  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

PHASES = ("purge", "analyte", "air")
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float64)
_CONFIG = None


def _init() -> None:
    global _CONFIG
    _CONFIG = load_feature_pipeline_config(str(ROOT / "configs/pt004_provisional_pipeline.json"))


def audit_record(task: tuple) -> list[dict]:
    data_root, pack, sensor, sample_id, relpath, status, meta, thresholds = task
    assert _CONFIG is not None
    path = Path(data_root) / relpath.replace("\\", "/")
    base = _CONFIG.resolve_for_pack(pack)
    grouped = normalize_timestamp_groups_csv(path, repair_policy=base.spec.csv_repair_policy)
    rows = []
    for threshold in thresholds:
        resolved = replace(base, spec=replace(base.spec, direction_threshold_c=float(threshold)))
        segmentation = segment_timestamp_groups(
            grouped, tie_break_policy=resolved.spec.sweep_tie_break_policy,
            threshold_c=float(threshold), max_timestamp_gap_ms=resolved.max_timestamp_gap_ms)
        segments_by_phase = {seg.phase: seg for seg in segmentation.segments}
        out = {
            "pack": pack, "sensor": sensor, "sample_id": sample_id,
            "measurement_date": meta["measurement_date"], "class_label": meta["class_label"].split("::")[-1],
            "pt004_status": status, "threshold_c": threshold,
            "segment_count": len(segmentation.segments),
            "segmentation_ready": segmentation.feature_ready,
        }
        masks = {}
        spans = []
        for direction in ("cooling", "heating"):
            for phase in PHASES:
                seg = segments_by_phase.get(phase)
                sweep = None
                if seg is not None:
                    sweep = seg.cooling_sweep if direction == "cooling" else seg.heating_sweep
                if sweep is None:
                    out[f"{direction}_{phase}_lo"] = None
                    out[f"{direction}_{phase}_hi"] = None
                    out[f"{direction}_{phase}_span"] = None
                    out[f"{direction}_{phase}_support"] = 0
                    masks[(direction, phase)] = torch.zeros(100, dtype=torch.bool)
                    continue
                groups = tuple(seg.groups[sweep.start:sweep.stop])
                raw = torch.tensor([_mean_temperature(g) for g in groups], dtype=torch.float64)
                filtered = butterworth_filter_temperature(raw, resolved.spec)
                if direction == "cooling":
                    filtered = torch.flip(filtered, dims=(0,))
                if resolved.spec.monotonicity_policy == "drop_non_increasing":
                    pm = torch.cummax(filtered[:-1], dim=0).values
                    keep = torch.cat((torch.ones((1,), dtype=torch.bool), filtered[1:] > pm), dim=0)
                    filtered = filtered[keep]
                lo, hi = float(filtered[0].item()), float(filtered[-1].item())
                mask = (GRID >= lo) & (GRID <= hi)
                masks[(direction, phase)] = mask
                spans.append(hi - lo)
                out[f"{direction}_{phase}_lo"] = round(lo, 3)
                out[f"{direction}_{phase}_hi"] = round(hi, 3)
                out[f"{direction}_{phase}_span"] = round(hi - lo, 3)
                out[f"{direction}_{phase}_support"] = int(mask.sum().item())
            common = masks[(direction, "purge")] & masks[(direction, "analyte")] & masks[(direction, "air")]
            out[f"{direction}_common_support"] = int(common.sum().item())
            out[f"{direction}_common_below200"] = int((common & (GRID < 200.0)).sum().item())
            out[f"{direction}_common_ge340"] = int((common & (GRID >= 340.0)).sum().item())
            out[f"{direction}_pairwise_nonempty"] = int(sum(
                1 for a, b in (("purge", "analyte"), ("purge", "air"), ("analyte", "air"))
                if bool((masks[(direction, a)] & masks[(direction, b)]).any())))
        out["common_support_total"] = out["cooling_common_support"] + out["heating_common_support"]
        out["any_common"] = bool(out["common_support_total"] > 0)
        out["below200_common_any"] = bool(out["cooling_common_below200"] + out["heating_common_below200"] > 0)
        out["ge340_common_any"] = bool(out["cooling_common_ge340"] + out["heating_common_ge340"] > 0)
        out["longest_selected_span"] = round(max(spans), 3) if spans else None
        rows.append(out)
    return rows


def _stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(ordered), "min": round(ordered[0], 3), "p50": round(statistics.median(ordered), 3),
            "mean": round(statistics.mean(ordered), 3),
            "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 3), "max": round(ordered[-1], 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(ROOT / "dataset"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports/team_data_20261229"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    manifest = {}
    with (ROOT / "data/processed/pt004_7class_pack_manifests/Pack_4.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("primary_cv_eligible") or "").strip().lower() == "true":
                manifest[row["sample_id"]] = row

    tasks = []
    # Pack_4 A: all PT-004 records, thresholds 0.2 / 0.1 / 0.05
    with (ROOT / "data/processed/pt004_7class_Pack_4_20261220/sensor_feature_manifest.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sensor"] != "A":
                continue
            meta = manifest[row["sample_id"]]
            tasks.append((args.data_root, "Pack_4", "A", row["sample_id"], meta["file_A"], row["status"],
                          {"measurement_date": meta["measurement_date"], "class_label": meta["class_label"]},
                          (0.2, 0.1, 0.05)))
    # Pack_3 A: every 4th feature-ready record (deterministic), thresholds 0.2 / 0.1
    with (ROOT / "data/processed/pt004_7class_Pack_3_20261220/sensor_feature_manifest.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        p3 = [r for r in csv.DictReader(stream) if r["sensor"] == "A" and r["status"] == "ok"]
    with (ROOT / "data/processed/pt004_7class_pack_manifests/Pack_3.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        m3 = {r["sample_id"]: r for r in csv.DictReader(stream) if (r.get("primary_cv_eligible") or "").strip().lower() == "true"}
    for row in p3[::4]:
        meta = m3[row["sample_id"]]
        tasks.append((args.data_root, "Pack_3", "A", row["sample_id"], meta["file_A"], row["status"],
                      {"measurement_date": meta["measurement_date"], "class_label": meta["class_label"]},
                      (0.2, 0.1)))
    print(f"records: {len(tasks)}", flush=True)
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        for i, chunk in enumerate(pool.map(audit_record, tasks, chunksize=8), start=1):
            records.extend(chunk)
            if i % 200 == 0 or i == len(tasks):
                print(f"audited {i}/{len(tasks)} ({time.time() - start:.1f}s)", flush=True)

    with (out_dir / "threshold_sensitivity.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields: list[str] = []
        for r in records:
            for k in r:
                if k not in fields:
                    fields.append(k)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        grouped[(r["pack"], r["sensor"], r["pt004_status"], r["threshold_c"])].append(r)
    summary = {}
    for key, items in sorted(grouped.items()):
        common = [r["common_support_total"] for r in items]
        entry = {
            "n": len(items),
            "common_mean": round(statistics.mean(common), 3),
            "common_p50": round(statistics.median(common), 3),
            "common_min": min(common), "common_max": max(common),
            "common_zero": sum(1 for v in common if v == 0),
            "common_lt10": sum(1 for v in common if v < 10),
            "any_common": sum(1 for v in common if v > 0),
            "both_directions_common": (sum(1 for r in items if r["cooling_common_support"] > 0 and r["heating_common_support"] > 0)
                                       if "Pack_4" in key else None),
            "below200_common_any": sum(1 for r in items if r["below200_common_any"]),
            "ge340_common_any": sum(1 for r in items if r["ge340_common_any"]),
            "longest_selected_span": _stats([r["longest_selected_span"] for r in items if r["longest_selected_span"] is not None]),
            "selected_span_by_phase": {},
        }
        for direction in ("cooling", "heating"):
            for phase in PHASES:
                vals = [r[f"{direction}_{phase}_span"] for r in items if r[f"{direction}_{phase}_span"] is not None]
                entry["selected_span_by_phase"][f"{direction}/{phase}"] = _stats(vals)
        summary[f"{key[0]}/{key[1]}/{key[2]}/th{key[3]:g}"] = entry
    payload = {
        "title": "Direction-threshold / cadence sensitivity of PT-004 selected sweeps (Source only)",
        "scope": "Pack_4 A all PT-004 records at 0.2/0.1/0.05 C; Pack_3 A every 4th ready record at 0.2/0.1 C; read-only.",
        "meta": {"records": len(records), "elapsed_s": round(time.time() - start, 1), "target_data_used": False},
        "summary": summary,
    }
    (out_dir / "threshold_sensitivity_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, entry in summary.items():
        print(f"{key}: n={entry['n']} common mean={entry['common_mean']} p50={entry['common_p50']} "
              f"zero={entry['common_zero']} <10={entry['common_lt10']} any={entry['any_common']} "
              f"below200={entry['below200_common_any']} ge340={entry['ge340_common_any']} "
              f"longest_span_p50={entry['longest_selected_span']['p50']}")
    print(f"elapsed {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
