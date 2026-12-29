#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PT-004 selected-sweep temperature-range audit (team_data, Source only).

Recomputes, for PT-004 feature-ready and no-support records, the exact selected
cooling/heating sweep temperature ranges per phase and the resulting common
temperature support. Computes Pack_4 at the production 500 ms gap cutoff and at
1000 ms for a controlled comparison; Pack_3 at its production 1000 ms cutoff.
Read-only; no cache/model/config changes; output under reports/team_data_20261229/.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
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


def _kept_range(segment, direction: str, resolved) -> tuple[float, float, int] | None:
    sweep = segment.cooling_sweep if direction == "cooling" else segment.heating_sweep
    if sweep is None:
        return None
    groups = tuple(segment.groups[sweep.start:sweep.stop])
    raw = torch.tensor([_mean_temperature(g) for g in groups], dtype=torch.float64)
    filtered = butterworth_filter_temperature(raw, resolved.spec)
    if direction == "cooling":
        filtered = torch.flip(filtered, dims=(0,))
    if resolved.spec.monotonicity_policy == "drop_non_increasing":
        previous_max = torch.cummax(filtered[:-1], dim=0).values
        keep = torch.cat((torch.ones((1,), dtype=torch.bool), filtered[1:] > previous_max), dim=0)
        filtered = filtered[keep]
    mask = (GRID >= filtered[0]) & (GRID <= filtered[-1])
    return float(filtered[0].item()), float(filtered[-1].item()), int(mask.sum().item())


def audit_record(task: tuple) -> list[dict]:
    data_root, pack, sensor, sample_id, relpath, cutoffs, status, meta = task
    assert _CONFIG is not None
    path = Path(data_root) / relpath.replace("\\", "/")
    grouped = normalize_timestamp_groups_csv(
        path, repair_policy=_CONFIG.resolve_for_pack(pack).spec.csv_repair_policy)
    rows = []
    for cutoff in cutoffs:
        # resolved config with the overridden gap cutoff (diagnostic only)
        resolved = replace(_CONFIG.resolve_for_pack(pack), max_timestamp_gap_ms=float(cutoff))
        segmentation = segment_timestamp_groups(
            grouped, tie_break_policy=resolved.spec.sweep_tie_break_policy,
            threshold_c=resolved.spec.direction_threshold_c,
            max_timestamp_gap_ms=resolved.max_timestamp_gap_ms)
        segments_by_phase = {seg.phase: seg for seg in segmentation.segments}
        out = {
            "pack": pack, "sensor": sensor, "sample_id": sample_id,
            "measurement_date": meta["measurement_date"], "class_label": meta["class_label"].split("::")[-1],
            "pt004_status": status, "gap_cutoff_ms": cutoff,
            "segment_count": len(segmentation.segments),
            "phase_sequence": "|".join(segmentation.phase_sequence),
            "duplicate_phase": len(segments_by_phase) != len(segmentation.segments),
            "segmentation_ready": segmentation.feature_ready,
        }
        temp_masks = {}
        for direction in ("cooling", "heating"):
            for phase in PHASES:
                seg = segments_by_phase.get(phase)
                info = _kept_range(seg, direction, resolved) if seg is not None else None
                if info is None:
                    out[f"{direction}_{phase}_lo"] = None
                    out[f"{direction}_{phase}_hi"] = None
                    out[f"{direction}_{phase}_span"] = None
                    out[f"{direction}_{phase}_support"] = 0
                    temp_masks[(direction, phase)] = torch.zeros(100, dtype=torch.bool)
                else:
                    lo, hi, support = info
                    out[f"{direction}_{phase}_lo"] = round(lo, 3)
                    out[f"{direction}_{phase}_hi"] = round(hi, 3)
                    out[f"{direction}_{phase}_span"] = round(hi - lo, 3)
                    out[f"{direction}_{phase}_support"] = support
                    temp_masks[(direction, phase)] = (GRID >= lo) & (GRID <= hi)
            common = temp_masks[(direction, "purge")] & temp_masks[(direction, "analyte")] & temp_masks[(direction, "air")]
            pairwise = {
                "purge_analyte": int((temp_masks[(direction, "purge")] & temp_masks[(direction, "analyte")]).sum().item()),
                "purge_air": int((temp_masks[(direction, "purge")] & temp_masks[(direction, "air")]).sum().item()),
                "analyte_air": int((temp_masks[(direction, "analyte")] & temp_masks[(direction, "air")]).sum().item()),
            }
            out[f"{direction}_common_support"] = int(common.sum().item())
            out[f"{direction}_common_below200"] = int((common & (GRID < 200.0)).sum().item())
            out[f"{direction}_common_ge340"] = int((common & (GRID >= 340.0)).sum().item())
            out[f"{direction}_common_lo"] = round(float(GRID[common][0].item()), 2) if bool(common.any()) else None
            out[f"{direction}_common_hi"] = round(float(GRID[common][-1].item()), 2) if bool(common.any()) else None
            for key, value in pairwise.items():
                out[f"{direction}_pair_{key}"] = value
        out["common_support_total"] = out["cooling_common_support"] + out["heating_common_support"]
        out["any_common"] = bool(out["common_support_total"] > 0)
        out["below200_common_any"] = bool(out["cooling_common_below200"] + out["heating_common_below200"] > 0)
        out["ge340_common_any"] = bool(out["cooling_common_ge340"] + out["heating_common_ge340"] > 0)
        rows.append(out)
    return rows


def _stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"min": round(ordered[0], 3), "p50": round(statistics.median(ordered), 3),
            "mean": round(statistics.mean(ordered), 3),
            "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 3), "max": round(ordered[-1], 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(ROOT / "dataset"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports/team_data_20261229"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    manifest = {}
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        with (ROOT / "data/processed/pt004_7class_pack_manifests" / f"{pack}.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row.get("primary_cv_eligible") or "").strip().lower() == "true":
                    manifest[row["sample_id"]] = row

    tasks = []
    # Pack_4: 500 ms production + 1000 ms comparison; Pack_3: 1000 ms production
    for pack, cutoffs in (("Pack_4", (500.0, 1000.0)), ("Pack_3", (1000.0,))):
        with (ROOT / "data/processed" / f"pt004_7class_{pack}_20261220" / "sensor_feature_manifest.csv").open(
                "r", encoding="utf-8-sig", newline="") as stream:
            sensor_rows = list(csv.DictReader(stream))
        for row in sensor_rows:
            meta = manifest.get(row["sample_id"])
            if meta is None:
                continue
            for sensor in ("A", "B"):
                if row["sensor"] != sensor:
                    continue
                tasks.append((args.data_root, pack, sensor, row["sample_id"],
                              meta[f"file_{sensor}"], cutoffs, row["status"],
                              {"measurement_date": meta["measurement_date"], "class_label": meta["class_label"]}))
    print(f"records to audit: {len(tasks)}", flush=True)
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        for i, chunk in enumerate(pool.map(audit_record, tasks, chunksize=8), start=1):
            records.extend(chunk)
            if i % 200 == 0 or i == len(tasks):
                print(f"audited {i}/{len(tasks)} records ({time.time() - start:.1f}s)", flush=True)

    with (out_dir / "pt004_sweep_ranges.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields: list[str] = []
        for r in records:
            for k in r:
                if k not in fields:
                    fields.append(k)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    # summaries
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        grouped[(r["pack"], r["sensor"], r["gap_cutoff_ms"], r["pt004_status"])].append(r)
    summary = {}
    for key, items in sorted(grouped.items()):
        pack, sensor, cutoff, status = key
        common = [r["common_support_total"] for r in items]
        entry = {
            "n": len(items),
            "common_support": _stats(common),
            "common_zero": sum(1 for v in common if v == 0),
            "common_lt10": sum(1 for v in common if v < 10),
            "common_lt20": sum(1 for v in common if v < 20),
            "any_common": sum(1 for v in common if v > 0),
            "below200_common_any": sum(1 for r in items if r["below200_common_any"]),
            "ge340_common_any": sum(1 for r in items if r["ge340_common_any"]),
            "segment_count": dict(Counter(r["segment_count"] for r in items)),
            "duplicate_phase": sum(1 for r in items if r["duplicate_phase"]),
            "segmentation_not_ready": sum(1 for r in items if not r["segmentation_ready"]),
            "phase_kept_ranges": {},
        }
        for direction in ("cooling", "heating"):
            for phase in PHASES:
                lows = [r[f"{direction}_{phase}_lo"] for r in items if r[f"{direction}_{phase}_lo"] is not None]
                highs = [r[f"{direction}_{phase}_hi"] for r in items if r[f"{direction}_{phase}_hi"] is not None]
                spans = [r[f"{direction}_{phase}_span"] for r in items if r[f"{direction}_{phase}_span"] is not None]
                entry["phase_kept_ranges"][f"{direction}/{phase}"] = {
                    "n": len(lows),
                    "lo": _stats(lows), "hi": _stats(highs), "span": _stats(spans),
                    "frac_lo_below200": round(sum(1 for x in lows if x < 200.0) / len(lows), 4) if lows else None,
                    "frac_hi_ge340": round(sum(1 for x, h in zip(lows, highs) if h >= 340.0) / len(lows), 4) if lows else None,
                }
            entry["phase_kept_ranges"][f"{direction}/pairwise_nonempty"] = {
                k: sum(1 for r in items if r[f"{direction}_pair_{k}"] > 0)
                for k in ("purge_analyte", "purge_air", "analyte_air")
            }
        summary[f"{pack}/{sensor}/gap{int(cutoff)}ms/{status}"] = entry

    payload = {
        "title": "PT-004 selected-sweep temperature ranges and common support (Source only)",
        "scope": "Pack_4 at 500/1000 ms and Pack_3 at 1000 ms; read-only; Q40_UNVERIFIED legacy selection.",
        "meta": {"records": len(records), "elapsed_s": round(time.time() - start, 1), "target_data_used": False},
        "summary": summary,
    }
    (out_dir / "sweep_range_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # compact console table
    for key, entry in summary.items():
        cs = entry["common_support"]
        print(f"{key}: n={entry['n']} common mean={cs['mean']} p50={cs['p50']} min={cs['min']} max={cs['max']} "
              f"zero={entry['common_zero']} <10={entry['common_lt10']} <20={entry['common_lt20']} "
              f"below200={entry['below200_common_any']} ge340={entry['ge340_common_any']}")
    print(f"elapsed {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
