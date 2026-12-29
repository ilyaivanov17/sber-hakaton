#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only Pack_4 support-loss root-cause and PT-005 recovery audit (team_data).

Recomputes the PT-004 loss stage for every Pack_4 sensor record marked
no_feature_support / absent in the legacy cache, then measures whether PT-005
paired V-cycle selection recovers the same records and what temperature-band
support (below-200 C, 200-250, ..., >=350) the two cached representations carry.
No target data, no raw/cache/config change; outputs only under
reports/team_data_20261229/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.diagnose_pack4_support import _record_audit  # noqa: E402
from src.torch_native.preprocessing.pipeline import load_feature_pipeline_config  # noqa: E402
from src.torch_native.source_plan import read_measurement_manifest  # noqa: E402

GRID_MIN = 168.0
GRID_MAX = 395.0
GRID_POINTS = 100
BANDS = (("lt200", 0.0, 200.0), ("200_250", 200.0, 250.0), ("250_300", 250.0, 300.0),
         ("300_350", 300.0, 350.0), ("ge350", 350.0, 1e9))
PHASES = ("purge", "analyte", "air")


def _median(values):
    return round(statistics.median(values), 4) if values else None


def _mean(values):
    return round(statistics.mean(values), 4) if values else None


def _range_stats(values):
    if not values:
        return None
    return {"min": round(min(values), 3), "p50": _median(values), "p95": round(sorted(values)[int(0.95 * (len(values) - 1))], 3),
            "max": round(max(values), 3)}


def _extract_record_meta(audit: dict, manifest_row: dict) -> dict:
    cooling = audit["directions"]["cooling"]
    heating = audit["directions"]["heating"]
    rec = {
        "sample_id": audit["sample_id"],
        "sensor": audit["sensor"],
        "class_label": manifest_row.get("class_label", ""),
        "measurement_date": manifest_row.get("measurement_date", ""),
        "loss_cooling": cooling["summary"]["loss_stage"],
        "loss_heating": heating["summary"]["loss_stage"],
        "segments": audit["segmentation"]["segment_count"],
        "phase_sequence": "|".join(audit["segmentation"]["phase_sequence"]),
        "max_gap_ms_cooling": max(
            (p.get("max_gap_ms") or 0.0) for p in cooling["phases"].values() if isinstance(p, dict)),
        "max_gap_ms_heating": max(
            (p.get("max_gap_ms") or 0.0) for p in heating["phases"].values() if isinstance(p, dict)),
        "raw_R1_above_max": 0, "raw_R1_valid": 0,
        "raw_R2_above_max": 0, "raw_R2_valid": 0,
    }
    for direction_name, direction in (("cooling", cooling), ("heating", heating)):
        summary = direction["summary"]
        rec[f"{direction_name}_pairwise"] = json.dumps(summary["pairwise_temperature_intersections"], sort_keys=True)
        for phase in PHASES:
            phase_data = direction["phases"].get(phase, {})
            kept = phase_data.get("kept_range") or [None, None]
            raw = phase_data.get("raw_mean_temperature_range") or [None, None]
            rec[f"{direction_name}_{phase}_kept_lo"] = kept[0]
            rec[f"{direction_name}_{phase}_kept_hi"] = kept[1]
            rec[f"{direction_name}_{phase}_raw_lo"] = raw[0]
            rec[f"{direction_name}_{phase}_raw_hi"] = raw[1]
            rec[f"{direction_name}_{phase}_support"] = phase_data.get("temperature_grid_support_count")
            ch = phase_data.get("channels", {})
            for name in ("R1", "R2"):
                info = ch.get(name, {})
                counts = info.get("raw_status_counts", {})
                if direction_name == "cooling" and phase == "purge":
                    rec[f"raw_{name}_above_max"] = int(counts.get("above_adc_max", 0) or 0)
                    rec[f"raw_{name}_valid"] = int(counts.get("valid", 0) or 0)
    return rec


def _entry_support(features: torch.Tensor, feature_mask: torch.Tensor) -> dict:
    """Support summary from a cached [36,100] X and [2,17,100] mask."""
    shared = torch.stack((features[17] > 0.5, features[35] > 0.5), dim=0)
    grid = torch.linspace(GRID_MIN, GRID_MAX, GRID_POINTS, dtype=torch.float64)
    out = {
        "shared_total": int(shared.sum().item()),
        "shared_cooling": int(shared[0].sum().item()),
        "shared_heating": int(shared[1].sum().item()),
        "feature_mask_total": int(feature_mask.sum().item()),
        "channel_cooling": int(feature_mask[0].any(dim=0).sum().item()),
        "channel_heating": int(feature_mask[1].any(dim=0).sum().item()),
        "R1_mask": int(feature_mask[:, 0, :].sum().item()),
        "R2_mask": int(feature_mask[:, 1, :].sum().item()),
    }
    for name, low, high in BANDS:
        band = (grid >= low) & (grid < high)
        out[f"shared_{name}"] = int((shared & band.unsqueeze(0)).sum().item())
        out[f"feature_{name}"] = int((feature_mask & band.view(1, 1, -1)).sum().item())
        out[f"shared_{name}_cooling"] = int((shared[0] & band).sum().item())
        out[f"shared_{name}_heating"] = int((shared[1] & band).sum().item())
    shared_idx = torch.nonzero(shared.any(dim=0), as_tuple=False).flatten()
    out["shared_grid_min_c"] = round(float(grid[shared_idx[0]].item()), 2) if shared_idx.numel() else None
    out["shared_grid_max_c"] = round(float(grid[shared_idx[-1]].item()), 2) if shared_idx.numel() else None
    out["has_below200"] = bool(out["shared_lt200"] > 0)
    out["has_ge350"] = bool(out["shared_ge350"] > 0)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(ROOT / "dataset"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports/team_data_20261229"))
    parser.add_argument("--pt005-cache", default=str(Path(os.environ.get("LOCALAPPDATA", "")) / "mox_pt005_source_cache_v2" / "50d14f5d67895cc3"))
    parser.add_argument("--skip-recompute", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # ---------- manifests / records ----------
    manifest_all: dict[str, dict] = {}
    manifest_by_pack: dict[str, list[dict]] = defaultdict(list)
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        path = ROOT / "data/processed/pt004_7class_pack_manifests" / f"{pack}.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if (r.get("primary_cv_eligible") or "").strip().lower() == "true"]
        for row in rows:
            manifest_all[row["sample_id"]] = row
            manifest_by_pack[pack].append(row)
    manifest_for_audit = {sid: r for sid, r in manifest_all.items()}

    pt004: dict[str, dict[tuple[str, str], str]] = {}
    pt004_maps: dict[str, dict[tuple[str, str], dict]] = {}
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        path = ROOT / "data/processed" / f"pt004_7class_{pack}_20261220" / "sensor_feature_manifest.csv"
        statuses: dict[tuple[str, str], str] = {}
        maps: dict[tuple[str, str], dict] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["sample_id"], row["sensor"])
                statuses[key] = row["status"]
                maps[key] = row
        pt004[pack] = statuses
        pt004_maps[pack] = maps

    pt005_records: list[dict] = []
    pt005_path = Path(args.pt005_cache) / "records.jsonl"
    with pt005_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                pt005_records.append(json.loads(line))
    pt005_by_key = {(r["sample_id"], r["sensor"]): r for r in pt005_records}

    # ---------- cohort accounting ----------
    cohort = {}
    for pack, rows in manifest_by_pack.items():
        ids = [r["sample_id"] for r in rows]
        statuses = pt004[pack]
        a_ok = {sid for sid in ids if statuses.get((sid, "A")) == "ok"}
        b_ok = {sid for sid in ids if statuses.get((sid, "B")) == "ok"}
        a_ns = {sid for sid in ids if statuses.get((sid, "A")) == "no_feature_support"}
        b_ns = {sid for sid in ids if statuses.get((sid, "B")) == "no_feature_support"}
        a_absent = {sid for sid in ids if (sid, "A") not in statuses}
        b_absent = {sid for sid in ids if (sid, "B") not in statuses}
        p5_a = {sid for sid in ids if pt005_by_key.get((sid, "A"), {}).get("status") == "feature_ready"}
        p5_b = {sid for sid in ids if pt005_by_key.get((sid, "B"), {}).get("status") == "feature_ready"}
        cohort[pack] = {
            "primary_eligible": len(ids),
            "pt004_A_ok": len(a_ok), "pt004_A_no_support": len(a_ns), "pt004_A_absent": len(a_absent),
            "pt004_B_ok": len(b_ok), "pt004_B_no_support": len(b_ns), "pt004_B_absent": len(b_absent),
            "pt004_paired_ok": len(a_ok & b_ok),
            "pt004_pairs_missing": len(ids) - len(a_ok & b_ok),
            "pt004_both_no_support": len(a_ns & b_ns),
            "pt004_one_sensor_no_support": len(a_ns ^ b_ns),
            "pt004_no_support_records": len(a_ns) + len(b_ns),
            "pt005_A_ready": len(p5_a), "pt005_B_ready": len(p5_b),
            "pt005_paired_ready": len(p5_a & p5_b),
            "pt005_missing_pairs": len(ids) - len(p5_a & p5_b),
            "pt004_to_pt005_pair_delta": (len(p5_a & p5_b) - len(a_ok & b_ok)),
        }
    pack4_ids = [r["sample_id"] for r in manifest_by_pack["Pack_4"]]
    a_ns_ids = {sid for sid in pack4_ids if pt004["Pack_4"].get((sid, "A")) == "no_feature_support"}
    b_ns_ids = {sid for sid in pack4_ids if pt004["Pack_4"].get((sid, "B")) == "no_feature_support"}
    a_absent_ids = {sid for sid in pack4_ids if (sid, "A") not in pt004["Pack_4"]}
    b_absent_ids = {sid for sid in pack4_ids if (sid, "B") not in pt004["Pack_4"]}
    missing_pairs = [sid for sid in pack4_ids
                     if not (pt004["Pack_4"].get((sid, "A")) == "ok" and pt004["Pack_4"].get((sid, "B")) == "ok")]
    missing_taxonomy = Counter()
    for sid in missing_pairs:
        a, b = pt004["Pack_4"].get((sid, "A")), pt004["Pack_4"].get((sid, "B"))
        if a == "no_feature_support" or b == "no_feature_support":
            missing_taxonomy["no_feature_support_pair"] += 1
        elif a is None or b is None:
            missing_taxonomy["absent_or_technical_failure_pair"] += 1
        else:
            missing_taxonomy["other"] += 1
    recovered = sum(1 for sid in a_ns_ids if pt005_by_key.get((sid, "A"), {}).get("status") == "feature_ready")
    recovered_b = sum(1 for sid in b_ns_ids if pt005_by_key.get((sid, "B"), {}).get("status") == "feature_ready")
    pt005_missing_pairs = []
    for sid in pack4_ids:
        a = pt005_by_key.get((sid, "A"), {})
        b = pt005_by_key.get((sid, "B"), {})
        if not (a.get("status") == "feature_ready" and b.get("status") == "feature_ready"):
            pt005_missing_pairs.append({
                "sample_id": sid,
                "A_status": a.get("status"), "A_detail": a.get("diagnostic_detail", ""),
                "B_status": b.get("status"), "B_detail": b.get("diagnostic_detail", ""),
            })

    # ---------- loss-stage recomputation ----------
    config = load_feature_pipeline_config(str(ROOT / "configs/pt004_provisional_pipeline.json"))
    audit_records: list[dict] = []
    raw_audits: dict[tuple[str, str], dict] = {}
    target_keys = [(sid, "A") for sid in sorted(a_ns_ids)] + [(sid, "B") for sid in sorted(b_ns_ids)]
    if not args.skip_recompute:
        for i, (sid, sensor) in enumerate(target_keys, start=1):
            audit = _record_audit(f"{sid}:{sensor}", manifest_for_audit, Path(args.data_root), config)
            raw_audits[(sid, sensor)] = audit
            audit_records.append(_extract_record_meta(audit, manifest_all[sid]))
            if i % 20 == 0 or i == len(target_keys):
                print(f"recomputed {i}/{len(target_keys)} loss-stage records ({time.time() - start:.1f}s)", flush=True)
        with (out_dir / "pack4_no_support_records.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            fields: list[str] = []
            for r in audit_records:
                for k in r:
                    if k not in fields:
                        fields.append(k)
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(audit_records)

    # aggregate root-cause numbers for A failures
    def _records_for(sensor: str) -> list[dict]:
        return [r for r in audit_records if r["sensor"] == sensor]

    root_cause = {}
    for sensor, label in (("A", "A_137"), ("B", "B_18")):
        rows = _records_for(sensor)
        if not rows:
            continue
        rc = {
            "records": len(rows),
            "loss_stage_cooling": dict(Counter(r["loss_cooling"] for r in rows)),
            "loss_stage_heating": dict(Counter(r["loss_heating"] for r in rows)),
            "by_date": dict(Counter(r["measurement_date"] for r in rows)),
            "by_class": dict(Counter(r["class_label"].split("::")[-1] for r in rows)),
            "by_date_class": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter(
                (r["measurement_date"], r["class_label"].split("::")[-1]) for r in rows).items())},
            "segments": dict(Counter(r["segments"] for r in rows)),
            "pairwise_cooling_nonempty": dict(Counter(
                sum(1 for v in json.loads(r["cooling_pairwise"]).values() if v > 0) for r in rows)),
            "pairwise_heating_nonempty": dict(Counter(
                sum(1 for v in json.loads(r["heating_pairwise"]).values() if v > 0) for r in rows)),
            "max_gap_ms": _range_stats([max(r["max_gap_ms_cooling"], r["max_gap_ms_heating"]) for r in rows]),
            "raw_R1_saturation_share": round(
                sum(r["raw_R1_above_max"] for r in rows) / max(1, sum(r["raw_R1_above_max"] + r["raw_R1_valid"] for r in rows)), 5),
            "raw_R2_saturation_share": round(
                sum(r["raw_R2_above_max"] for r in rows) / max(1, sum(r["raw_R2_above_max"] + r["raw_R2_valid"] for r in rows)), 5),
            "phase_kept_ranges": {},
        }
        for direction in ("cooling", "heating"):
            for phase in PHASES:
                lows = [r[f"{direction}_{phase}_kept_lo"] for r in rows if r[f"{direction}_{phase}_kept_lo"] is not None]
                highs = [r[f"{direction}_{phase}_kept_hi"] for r in rows if r[f"{direction}_{phase}_kept_hi"] is not None]
                rc["phase_kept_ranges"][f"{direction}/{phase}"] = {
                    "lo_min": round(min(lows), 2) if lows else None, "lo_median": _median(lows),
                    "hi_median": _median(highs), "hi_max": round(max(highs), 2) if highs else None,
                    "span_below200": sum(1 for x in lows if x < 200.0),
                    "span_ge340": sum(1 for x, h in zip(lows, highs) if h >= 340.0),
                }
        root_cause[label] = rc

    # ---------- PT-004 vs PT-005 cached support ----------
    grid = torch.linspace(GRID_MIN, GRID_MAX, GRID_POINTS, dtype=torch.float64)

    def _pt004_support(pack: str, sid: str, sensor: str) -> dict | None:
        row = pt004_maps[pack].get((sid, sensor))
        if row is None or row.get("status") != "ok":
            return None
        base = ROOT / "data/processed" / f"pt004_7class_{pack}_20261220"
        x = torch.load(base / row["feature_file"], map_location="cpu")["features"]
        m = torch.load(base / row["feature_mask_file"], map_location="cpu")["feature_mask"]
        return _entry_support(x, m)

    def _pt005_support(sid: str, sensor: str) -> dict | None:
        rec = pt005_by_key.get((sid, sensor))
        if rec is None or rec.get("status") != "feature_ready":
            return None
        entry = torch.load(Path(args.pt005_cache) / rec["entry_path"], map_location="cpu")
        return _entry_support(entry["features"], entry["feature_mask"])

    support_rows = []
    for sid in pack4_ids:
        for sensor in ("A", "B"):
            p4 = _pt004_support("Pack_4", sid, sensor)
            p5 = _pt005_support(sid, sensor)
            row = {"sample_id": sid, "sensor": sensor,
                   "class_label": manifest_all[sid]["class_label"].split("::")[-1],
                   "measurement_date": manifest_all[sid]["measurement_date"],
                   "pt004_status": pt004["Pack_4"].get((sid, sensor), "absent")}
            if p4:
                for k, v in p4.items():
                    row[f"pt004_{k}"] = v
            if p5:
                for k, v in p5.items():
                    row[f"pt005_{k}"] = v
            support_rows.append(row)

    with (out_dir / "pack4_support_by_record.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields: list[str] = []
        for r in support_rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(support_rows)

    support_by_row = {(r["sample_id"], r["sensor"]): r for r in support_rows}

    def _summary(keys: list[tuple[str, str]], prefix: str) -> dict:
        rows = [support_by_row[k] for k in keys if k in support_by_row]
        rows = [r for r in rows if f"{prefix}_shared_total" in r]
        out = {"n": len(rows)}
        for field in ("shared_total", "shared_cooling", "shared_heating", "feature_mask_total",
                      "shared_lt200", "shared_200_250", "shared_250_300", "shared_300_350", "shared_ge350",
                      "feature_lt200", "feature_ge350", "R1_mask", "R2_mask",
                      "shared_grid_min_c", "shared_grid_max_c"):
            vals = [r[f"{prefix}_{field}"] for r in rows if r.get(f"{prefix}_{field}") is not None]
            out[field] = {"mean": _mean(vals), "p50": _median(vals),
                          "min": round(min(vals), 3) if vals else None,
                          "max": round(max(vals), 3) if vals else None}
        out["has_below200_frac"] = round(sum(bool(r.get(f"{prefix}_has_below200")) for r in rows) / max(1, len(rows)), 4)
        out["has_ge350_frac"] = round(sum(bool(r.get(f"{prefix}_has_ge350")) for r in rows) / max(1, len(rows)), 4)
        return out

    paired_common = [(sid, s) for sid in pack4_ids for s in ("A", "B")
                     if pt004["Pack_4"].get((sid, "A")) == "ok" and pt004["Pack_4"].get((sid, "B")) == "ok"]
    paired_pt005 = [(sid, s) for sid in pack4_ids for s in ("A", "B")
                    if pt005_by_key.get((sid, "A"), {}).get("status") == "feature_ready"
                    and pt005_by_key.get((sid, "B"), {}).get("status") == "feature_ready"]
    a_ns_keys = [(sid, "A") for sid in sorted(a_ns_ids)]
    b_ns_keys = [(sid, "B") for sid in sorted(b_ns_ids)]

    support_summary = {
        "pt004_pack4_ok_485pairs": {
            "A": _summary([(sid, "A") for sid, _ in paired_common], "pt004"),
            "B": _summary([(sid, "B") for sid, _ in paired_common], "pt004"),
        },
        "pt005_pack4_common_485pairs": {
            "A": _summary([(sid, "A") for sid, _ in paired_common], "pt005"),
            "B": _summary([(sid, "B") for sid, _ in paired_common], "pt005"),
        },
        "pt005_pack4_634pairs": {
            "A": _summary([(sid, "A") for sid, _ in paired_pt005], "pt005"),
            "B": _summary([(sid, "B") for sid, _ in paired_pt005], "pt005"),
        },
        "pt004_A_no_support_137": _summary(a_ns_keys, "pt004"),
        "pt005_recovered_A_137": _summary(a_ns_keys, "pt005"),
        "pt004_B_no_support_18": _summary(b_ns_keys, "pt004"),
        "pt005_recovered_B_18": _summary(b_ns_keys, "pt005"),
    }

    # recovery detail for 137 A
    recovered_support = [support_by_row[k]["pt005_shared_total"] for k in a_ns_keys
                         if k in support_by_row and "pt005_shared_total" in support_by_row[k]]
    recovered_below200 = [support_by_row[k]["pt005_shared_lt200"] for k in a_ns_keys
                          if k in support_by_row and "pt005_shared_lt200" in support_by_row[k]]
    recovery = {
        "A_no_support_137": {
            "pt005_feature_ready": recovered,
            "pt005_shared_support": _range_stats(recovered_support),
            "pt005_shared_below200": _range_stats(recovered_below200),
            "pt005_has_below200": sum(1 for v in recovered_below200 if v > 0),
            "pt005_x_nonzero_min": round(min(
                (support_by_row[k]["pt005_shared_total"] for k in a_ns_keys), default=0), 3),
        },
        "B_no_support_18_pt005_feature_ready": recovered_b,
        "pt005_missing_pairs_pack4": pt005_missing_pairs,
        "pack4_missing_pairs_pt004_taxonomy": dict(missing_taxonomy),
    }

    payload = {
        "title": "Pack_4 no_feature_support root cause and PT-005 recovery (Source only)",
        "scope": "Source Pack_4; no target data; read-only; legacy PT-004 Q40_UNVERIFIED, PT-005 Q40_UNVERIFIED.",
        "cohort": cohort,
        "pack4_missing_pair_ids": len(missing_pairs),
        "pack4_A_no_support_by_date": dict(Counter(manifest_all[s]["measurement_date"] for s in sorted(a_ns_ids))),
        "pack4_A_no_support_by_class": dict(Counter(manifest_all[s]["class_label"].split("::")[-1] for s in sorted(a_ns_ids))),
        "pack4_A_absent_ids": sorted(a_absent_ids),
        "pack4_B_absent_ids": sorted(b_absent_ids),
        "recovery": recovery,
        "root_cause_loss_stage": root_cause,
        "support_summary": support_summary,
        "elapsed_s": round(time.time() - start, 1),
        "target_data_used": False,
    }
    (out_dir / "pack4_support_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cohort": cohort, "recovery": recovery,
                      "root_cause_keys": {k: v["loss_stage_cooling"] for k, v in root_cause.items()}},
                     ensure_ascii=False, indent=2))
    print(f"elapsed {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
