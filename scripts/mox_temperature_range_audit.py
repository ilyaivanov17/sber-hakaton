#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit raw segment temperatures and directional coverage for paired MOX files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    GRID_MIN_C, GRID_MAX_C, GRID_POINTS, DIRECTION_THRESHOLD_C,
    _extract_direction, read_measurement_csv,
)


def resolve(root: Path, rel: str) -> Path:
    return root.joinpath(*PurePosixPath(str(rel).replace("\\", "/")).parts)


def inspect_file(path: Path, sensor: str, sample_id: str) -> list[dict]:
    frame = read_measurement_csv(path)
    groups = []
    for (label, cycle), group in frame.groupby(["_segment_label", "_cycle"], sort=False, dropna=False):
        groups.append((str(label), str(cycle), group))
    rows = []
    grid = np.linspace(GRID_MIN_C, GRID_MAX_C, GRID_POINTS)
    for idx, (label, cycle, group) in enumerate(groups, start=1):
        t = group["T_mean"].to_numpy(dtype=float)
        ts = group["Timestamp"].to_numpy(dtype=float)
        base = {
            "sample_id": sample_id, "sensor": sensor, "source_file": path.name,
            "segment_index": idx, "segment_label_raw": label, "cycle": cycle,
            "rows": len(group),
            "timestamp_min": float(np.min(ts)), "timestamp_max": float(np.max(ts)),
            "temperature_min_C": float(np.min(t)), "temperature_max_C": float(np.max(t)),
            "temperature_first_C": float(t[0]), "temperature_last_C": float(t[-1]),
            "heating_points_all": int(np.sum(np.diff(t) > DIRECTION_THRESHOLD_C)),
            "cooling_points_all": int(np.sum(np.diff(t) < -DIRECTION_THRESHOLD_C)),
        }
        for direction in ("cooling", "heating"):
            rec = dict(base)
            rec["direction"] = direction
            try:
                selected = _extract_direction(group, direction)
                td = selected["T_mean"].to_numpy(dtype=float)
                in_range = td[(td >= GRID_MIN_C) & (td <= GRID_MAX_C)]
                lo = float(np.min(in_range)) if len(in_range) else np.nan
                hi = float(np.max(in_range)) if len(in_range) else np.nan
                rec.update({
                    "direction_rows_selected": len(selected),
                    "direction_temp_min_C": float(np.min(td)),
                    "direction_temp_max_C": float(np.max(td)),
                    "direction_inrange_min_C": lo,
                    "direction_inrange_max_C": hi,
                    "grid_coverage_pct": float(np.mean((grid >= lo) & (grid <= hi)) * 100.0)
                        if len(in_range) else 0.0,
                    "direction_error": "",
                })
            except Exception as exc:
                rec.update({
                    "direction_rows_selected": 0,
                    "direction_temp_min_C": np.nan,
                    "direction_temp_max_C": np.nan,
                    "direction_inrange_min_C": np.nan,
                    "direction_inrange_max_C": np.nan,
                    "grid_coverage_pct": 0.0,
                    "direction_error": f"{type(exc).__name__}: {exc}",
                })
            rows.append(rec)
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Audit raw segment temperature ranges for paired sensors.")
    p.add_argument("--data-root", required=True, help="Folder containing Pack_1, Pack_2, ...")
    p.add_argument("--manifest", default="reports/baseline/measurement_manifest.csv")
    p.add_argument("--out", default="reports/temperature_audit")
    p.add_argument("--controls-per-pack", type=int, default=12,
                   help="Number of control measurements from each Pack_1..3; Pack_4 is audited in full.")
    p.add_argument("--max-pack4", type=int, default=0,
                   help="Optional Pack_4 limit for smoke test; 0 means all eligible Pack_4 measurements.")
    args = p.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not data_root.is_dir():
        print(f"ERROR: data root not found: {data_root}", file=sys.stderr); return 2
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr); return 2

    m = pd.read_csv(manifest_path, encoding="utf-8-sig", low_memory=False)
    required = {"sample_id", "pack", "file_A", "file_B", "primary_cv_eligible"}
    missing = required - set(m.columns)
    if missing:
        print(f"ERROR: manifest missing columns: {sorted(missing)}", file=sys.stderr); return 2
    m = m[m["primary_cv_eligible"].astype(str).str.lower().eq("true")].copy()
    m = m.sort_values(["pack", "measurement_date", "measurement_time", "run_type"])
    chosen = []
    for pack in ("Pack_1", "Pack_2", "Pack_3"):
        part = m[m["pack"] == pack]
        if len(part):
            # Spread controls through the available chronological sequence.
            take = min(args.controls_per_pack, len(part))
            indices = np.linspace(0, len(part) - 1, take, dtype=int)
            chosen.extend(part.iloc[indices].to_dict("records"))
    p4 = m[m["pack"] == "Pack_4"]
    if args.max_pack4 > 0:
        p4 = p4.head(args.max_pack4)
    chosen.extend(p4.to_dict("records"))
    if not chosen:
        print("ERROR: no eligible measurements selected.", file=sys.stderr); return 2

    rows, errors = [], []
    for i, row in enumerate(chosen, start=1):
        sid = str(row["sample_id"])
        for sensor, col in (("A", "file_A"), ("B", "file_B")):
            path = resolve(data_root, row[col])
            try:
                rows.extend(inspect_file(path, sensor, sid))
            except Exception as exc:
                errors.append({"sample_id": sid, "sensor": sensor, "file": str(path),
                               "error": f"{type(exc).__name__}: {exc}"})
        if i % 25 == 0 or i == len(chosen):
            print(f"Audited {i}/{len(chosen)} paired measurements")

    out.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(out / "temperature_audit_detail.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(errors, columns=["sample_id", "sensor", "file", "error"]).to_csv(
        out / "temperature_audit_errors.csv", index=False, encoding="utf-8-sig")

    if not detail.empty:
        summary = (detail.groupby(["sample_id", "sensor", "segment_index", "segment_label_raw",
                                   "cycle", "direction"], dropna=False)
                   .agg(rows=("rows", "first"),
                        temp_min_C=("temperature_min_C", "first"),
                        temp_max_C=("temperature_max_C", "first"),
                        direction_rows=("direction_rows_selected", "first"),
                        direction_min_C=("direction_temp_min_C", "first"),
                        direction_max_C=("direction_temp_max_C", "first"),
                        inrange_min_C=("direction_inrange_min_C", "first"),
                        inrange_max_C=("direction_inrange_max_C", "first"),
                        grid_coverage_pct=("grid_coverage_pct", "first"),
                        direction_error=("direction_error", "first"))
                   .reset_index())
        summary.to_csv(out / "temperature_audit_summary.csv", index=False, encoding="utf-8-sig")
        # Paired A/B comparison for matching segment index and direction.
        pivot = summary.pivot_table(
            index=["sample_id", "segment_index", "segment_label_raw", "cycle", "direction"],
            columns="sensor",
            values=["temp_min_C", "temp_max_C", "direction_min_C", "direction_max_C",
                    "inrange_min_C", "inrange_max_C", "grid_coverage_pct"],
            aggfunc="first"
        )
        pivot.columns = [f"{metric}_{sensor}" for metric, sensor in pivot.columns]
        pivot = pivot.reset_index()
        for metric in ("temp_min_C", "temp_max_C", "direction_min_C", "direction_max_C",
                       "inrange_min_C", "inrange_max_C", "grid_coverage_pct"):
            if f"{metric}_A" in pivot and f"{metric}_B" in pivot:
                pivot[f"{metric}_A_minus_B"] = pivot[f"{metric}_A"] - pivot[f"{metric}_B"]
        pivot.to_csv(out / "temperature_audit_paired.csv", index=False, encoding="utf-8-sig")

    print(f"Finished: measurements={len(chosen)}, segment rows={len(detail)}, errors={len(errors)}")
    print(f"Reports: {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
