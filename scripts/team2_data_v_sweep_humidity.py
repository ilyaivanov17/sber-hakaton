#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Team2 data: V-sweep-only BME688_H humidity features for all four Packs.

For every paired PT-005 Source ID (P1 793, P2 411, P3 1025, P4 634; both sensors)
this recomputes the PT-005 paired V-cycle selection per phase (purge/analyte/air)
on raw Source CSVs and builds humidity features only from rows inside the selected
cooling/heating sweeps, excluding:
  * anything outside the selected V sweeps (unlabeled rows, phase transitions,
    high-temperature holds / service transitions);
  * selected-sweep rows whose mean temperature is in the 295-305 C service band.

Existing whole-phase rawH4 features are kept unchanged in the same output
(h_delta, h_purge_median, h_analyte_median, h_air_median + coverage/counts).
New columns are prefixed ``v_h_*`` / ``v_*``.

Source only; no Target access; read-only except this CSV/JSON in reports/team2_data/.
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.normalization import (  # noqa: E402
    PHASE_ALIASES,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.paired_vcycle import (  # noqa: E402
    load_paired_vcycle_config,
    select_paired_vcycle_bounds,
)
from src.torch_native.preprocessing.pipeline import _mean_temperature  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

PHASES = ("purge", "analyte", "air")
SERVICE_LOW = 295.0
SERVICE_HIGH = 305.0
_CONFIG = None
_CONFIG_PATH = str(ROOT / "configs/pt005_paired_vcycle_pipeline.json")
_DATA_ROOT = str(ROOT / "dataset")


def _init(config_path: str, data_root: str) -> None:
    global _CONFIG, _CONFIG_PATH, _DATA_ROOT
    _CONFIG = load_paired_vcycle_config(config_path)
    _CONFIG_PATH = config_path
    _DATA_ROOT = data_root


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    text = text.strip()
    if not text or text.casefold() in {"na", "n/a", "nan", "none", "null"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _raw_phase(label: str) -> str | None:
    if not label or not label.strip():
        return None
    token = label.split(",", 1)[0].strip().casefold()
    return PHASE_ALIASES.get(token)


def _median_or_none(values: list[float]) -> float | None:
    return round(statistics.median(values), 9) if values else None


def _coverage(count: int, rows: int) -> float:
    return round(count / rows, 6) if rows else 0.0


def _h_delta(medians: dict[str, float | None]) -> float | None:
    purge, analyte, air = medians.get("purge"), medians.get("analyte"), medians.get("air")
    if purge is None or analyte is None or air is None:
        return None
    return round(analyte - 0.5 * (purge + air), 9)


def process_file(task: tuple) -> dict:
    """Return one output row for one (sample_id, sensor) raw file."""
    sample_id, sensor, pack, relative_path, meta = task
    assert _CONFIG is not None
    raw_path = Path(_DATA_ROOT) / relative_path.replace("\\", "/")
    resolved = _CONFIG.resolve_for_pack(pack)
    row = {
        "sample_id": sample_id,
        "sensor": sensor,
        "pack": pack,
        "measurement_date": meta["measurement_date"],
        "class_label": meta["class_label"],
        "raw_path": relative_path,
        "v_phase_selection_status": "unknown",
    }
    # ---------- raw whole-phase H (existing rawH4, unchanged) ----------
    raw_phase_h: dict[str, list[float]] = {p: [] for p in PHASES}
    raw_phase_rows = Counter()
    raw_h_values: list[float] = []
    raw_rows = 0
    raw_unlabeled_rows = 0
    h_by_phase_ts: dict[str, dict[float, list[float]]] = {p: defaultdict(list) for p in PHASES}
    with raw_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration:
            raise RuntimeError(f"Empty raw file: {raw_path}")
        idx = {name: i for i, name in enumerate(header)}
        i_ts = idx.get("Timestamp")
        i_h = idx.get("BME688_H")
        i_label = idx.get("UserLabel")
        if i_ts is None or i_h is None or i_label is None:
            raise RuntimeError(f"Missing Timestamp/BME688_H/UserLabel in {raw_path}")
        for cells in reader:
            raw_rows += 1
            ts = _num(cells[i_ts] if i_ts < len(cells) else "")
            h = _num(cells[i_h] if i_h < len(cells) else "")
            label = (cells[i_label] if i_label < len(cells) else "").strip()
            phase = _raw_phase(label)
            if not label:
                raw_unlabeled_rows += 1
            if h is not None:
                raw_h_values.append(h)
                if phase in PHASES:
                    raw_phase_h[phase].append(h)
                    if ts is not None:
                        h_by_phase_ts[phase][ts].append(h)
            if phase in PHASES:
                raw_phase_rows[phase] += 1

    raw_medians = {p: _median_or_none(raw_phase_h[p]) for p in PHASES}
    raw_counts = {p: len(raw_phase_h[p]) for p in PHASES}
    raw_constant = bool(raw_h_values and len(set(raw_h_values)) == 1)
    raw_available = bool(
        raw_h_values and not raw_constant
        and all(raw_medians[p] is not None for p in PHASES)
    )
    row.update({
        "h_delta": _h_delta(raw_medians),
        "h_purge_median": raw_medians["purge"],
        "h_analyte_median": raw_medians["analyte"],
        "h_air_median": raw_medians["air"],
        "h_air_baseline": (round(0.5 * (raw_medians["purge"] + raw_medians["air"]), 9)
                           if raw_medians["purge"] is not None and raw_medians["air"] is not None else None),
        "h_purge_count": raw_counts["purge"],
        "h_analyte_count": raw_counts["analyte"],
        "h_air_count": raw_counts["air"],
        "h_total_count": len(raw_h_values),
        "h_purge_rows": raw_phase_rows["purge"],
        "h_analyte_rows": raw_phase_rows["analyte"],
        "h_air_rows": raw_phase_rows["air"],
        "h_rows": raw_rows,
        "h_unlabeled_rows": raw_unlabeled_rows,
        "h_overall_coverage": _coverage(len(raw_h_values), raw_rows),
        "h_purge_coverage": _coverage(raw_counts["purge"], raw_phase_rows["purge"]),
        "h_analyte_coverage": _coverage(raw_counts["analyte"], raw_phase_rows["analyte"]),
        "h_air_coverage": _coverage(raw_counts["air"], raw_phase_rows["air"]),
        "h_available": int(raw_available),
        "h_constant": int(raw_constant),
    })

    # ---------- PT-005 paired V-cycle selection per phase ----------
    try:
        grouped = normalize_timestamp_groups_csv(raw_path, repair_policy=resolved.spec.csv_repair_policy)
        segmentation = segment_timestamp_groups(
            grouped,
            tie_break_policy=resolved.spec.sweep_tie_break_policy,
            threshold_c=resolved.spec.direction_threshold_c,
            max_timestamp_gap_ms=resolved.max_timestamp_gap_ms,
        )
    except Exception as exc:  # noqa: BLE001
        row["v_phase_selection_status"] = f"normalize_error:{type(exc).__name__}"
        return row

    phase_selection: dict[str, tuple] = {}
    rejected: list[str] = []
    duplicate_phases = 0
    for segment in segmentation.segments:
        temperatures = [float(_mean_temperature(g)) for g in segment.groups]
        timestamps_ms = [float(g.numeric.timestamp_ms) for g in segment.groups]
        if len(temperatures) < 9:
            rejected.append(f"{segment.phase}/{segment.cycle}:phase_too_short")
            continue
        try:
            selection = select_paired_vcycle_bounds(
                torch.tensor(temperatures, dtype=torch.float64),
                torch.tensor(timestamps_ms, dtype=torch.float64),
                _CONFIG.selection,
            )
        except Exception as exc:  # noqa: BLE001
            rejected.append(f"{segment.phase}/{segment.cycle}:selection_error:{type(exc).__name__}")
            continue
        if not selection.accepted or selection.cooling is None or selection.heating is None:
            rejected.append(f"{segment.phase}/{segment.cycle}:{selection.reason}")
            continue
        if segment.phase in phase_selection:
            duplicate_phases += 1
        # PT-005 builder keeps the last segment per phase; mimic that here.
        phase_selection[segment.phase] = (segment, selection)
    row["v_duplicate_phase_segments"] = duplicate_phases
    if rejected or set(phase_selection) != set(PHASES):
        row["v_phase_selection_status"] = "rejected:" + "|".join(sorted(rejected))[:300]
        row["v_phase_selected"] = int(len(set(phase_selection) & set(PHASES)))
        return row
    row["v_phase_selection_status"] = "ok"

    # ---------- V-sweep rows and H ----------
    v_phase_h: dict[str, list[float]] = {p: [] for p in PHASES}
    v_phase_selected = Counter()
    v_phase_eligible = Counter()
    v_phase_h_count = Counter()
    v_phase_service_excluded = Counter()
    v_phase_unlabeled = Counter()
    v_phase_missing_h = Counter()
    cooling_rows = 0
    heating_rows = 0
    for phase in PHASES:
        segment, selection = phase_selection[phase]
        cooling, heating = selection.cooling, selection.heating
        cooling_rows += cooling.stop - cooling.start
        heating_rows += heating.stop - heating.start
        indices = sorted(set(range(cooling.start, cooling.stop)) | set(range(heating.start, heating.stop)))
        for index in indices:
            group = segment.groups[index]
            annotation = group.annotation
            v_phase_selected[phase] += 1
            if annotation.status.value != "LABELED" or annotation.phase != phase:
                v_phase_unlabeled[phase] += 1
                continue
            temperature = float(_mean_temperature(group))
            if SERVICE_LOW <= temperature <= SERVICE_HIGH:
                v_phase_service_excluded[phase] += 1
                continue
            v_phase_eligible[phase] += 1
            ts = float(group.numeric.timestamp_ms)
            values = h_by_phase_ts[phase].get(ts, [])
            if values:
                # one group-level humidity observation per timestamp
                v_phase_h[phase].append(sum(values) / len(values))
                v_phase_h_count[phase] += 1
            else:
                v_phase_missing_h[phase] += 1

    v_medians = {p: _median_or_none(v_phase_h[p]) for p in PHASES}
    v_constant = bool(
        v_phase_h["purge"] + v_phase_h["analyte"] + v_phase_h["air"]
        and len(set(round(x, 9) for x in v_phase_h["purge"] + v_phase_h["analyte"] + v_phase_h["air"])) == 1
    )
    v_coverages = {p: _coverage(v_phase_h_count[p], v_phase_eligible[p]) for p in PHASES}
    v_available = bool(
        not v_constant
        and all(v_medians[p] is not None for p in PHASES)
        and all(v_phase_h_count[p] > 0 for p in PHASES)
    )
    eligible_total = sum(v_phase_eligible.values())
    selected_total = sum(v_phase_selected.values())
    h_total = sum(v_phase_h_count.values())
    overall_cov = _coverage(h_total, eligible_total)
    row.update({
        "v_h_delta": _h_delta(v_medians),
        "v_h_purge_median": v_medians["purge"],
        "v_h_analyte_median": v_medians["analyte"],
        "v_h_air_median": v_medians["air"],
        "v_h_air_baseline": (round(0.5 * (v_medians["purge"] + v_medians["air"]), 9)
                             if v_medians["purge"] is not None and v_medians["air"] is not None else None),
        "v_h_purge_count": v_phase_h_count["purge"],
        "v_h_analyte_count": v_phase_h_count["analyte"],
        "v_h_air_count": v_phase_h_count["air"],
        "v_h_total_count": h_total,
        "v_h_purge_coverage": v_coverages["purge"],
        "v_h_analyte_coverage": v_coverages["analyte"],
        "v_h_air_coverage": v_coverages["air"],
        "v_h_overall_coverage": overall_cov,
        "v_h_reliability": min(v_coverages.values()),
        "v_h_available": int(v_available),
        "v_h_constant": int(v_constant),
        "v_purge_selected_rows": v_phase_selected["purge"],
        "v_analyte_selected_rows": v_phase_selected["analyte"],
        "v_air_selected_rows": v_phase_selected["air"],
        "v_selected_rows": selected_total,
        "v_eligible_rows": eligible_total,
        "v_service_excluded_rows": sum(v_phase_service_excluded.values()),
        "v_unlabeled_selected_rows": sum(v_phase_unlabeled.values()),
        "v_missing_h_rows": sum(v_phase_missing_h.values()),
        "v_purge_eligible_rows": v_phase_eligible["purge"],
        "v_analyte_eligible_rows": v_phase_eligible["analyte"],
        "v_air_eligible_rows": v_phase_eligible["air"],
        "v_purge_service_excluded_rows": v_phase_service_excluded["purge"],
        "v_analyte_service_excluded_rows": v_phase_service_excluded["analyte"],
        "v_air_service_excluded_rows": v_phase_service_excluded["air"],
        "v_cooling_rows": cooling_rows,
        "v_heating_rows": heating_rows,
    })
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(ROOT / "dataset"))
    parser.add_argument("--manifest", default=str(ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"))
    parser.add_argument("--pt005-cache", default=str(Path(os.environ.get("LOCALAPPDATA", "")) / "mox_pt005_source_cache_v2" / "50d14f5d67895cc3"))
    parser.add_argument("--config", default=str(ROOT / "configs/pt005_paired_vcycle_pipeline.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports/team2_data"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    manifest = {}
    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("primary_cv_eligible") or "").strip().lower() == "true":
                manifest[row["sample_id"]] = row

    # Paired PT-005 IDs: both A and B feature_ready.
    records = {}
    with (Path(args.pt005_cache) / "records.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            records[(rec["sample_id"], rec["sensor"])] = rec
    ids_by_pack: dict[str, list[str]] = defaultdict(list)
    for sample_id in manifest:
        a = records.get((sample_id, "A"), {})
        b = records.get((sample_id, "B"), {})
        if a.get("status") == "feature_ready" and b.get("status") == "feature_ready":
            ids_by_pack[manifest[sample_id]["pack"]].append(sample_id)
    for pack in ids_by_pack:
        ids_by_pack[pack] = sorted(ids_by_pack[pack])
    print("paired PT-005 IDs by pack:", {p: len(v) for p, v in sorted(ids_by_pack.items())}, flush=True)

    tasks = []
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        for sample_id in ids_by_pack[pack]:
            meta = manifest[sample_id]
            for sensor in ("A", "B"):
                rec = records[(sample_id, sensor)]
                tasks.append((sample_id, sensor, pack, rec["relative_path"],
                              {"measurement_date": meta["measurement_date"], "class_label": meta["class_label"]}))
    print(f"files: {len(tasks)}", flush=True)

    rows: list[dict] = []
    errors: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.config, args.data_root)) as pool:
        for i, item in enumerate(pool.map(process_file, tasks, chunksize=8), start=1):
            if item.get("v_phase_selection_status") == "ok":
                rows.append(item)
            else:
                errors.append({"sample_id": item["sample_id"], "sensor": item["sensor"],
                               "pack": item["pack"], "status": item.get("v_phase_selection_status")})
                rows.append(item)  # keep the row, flagged
            if i % 500 == 0 or i == len(tasks):
                print(f"processed {i}/{len(tasks)} ({time.time() - start:.1f}s) errors={len(errors)}", flush=True)

    # order rows by pack/sample/sensor, stable keys first
    rows.sort(key=lambda r: (r["pack"], r["sample_id"], r["sensor"]))
    fields = list(rows[0].keys())
    for r in rows:
        for key in r:
            if key not in fields:
                fields.append(key)
    out_csv = out_dir / "v_sweep_humidity_features.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # ---------- validation / summary ----------
    ok_rows = [r for r in rows if r.get("v_phase_selection_status") == "ok"]
    by_pack = {}
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        items = [r for r in ok_rows if r["pack"] == pack]
        vh = [r["v_h_delta"] for r in items if r.get("v_h_delta") is not None]
        raw = [r["h_delta"] for r in items if r.get("h_delta") is not None]
        pairs = {(r["sample_id"], r["sensor"]): r for r in items}
        by_pack[pack] = {
            "rows": len(items),
            "v_h_available": sum(r["v_h_available"] for r in items),
            "raw_h_available": sum(r["h_available"] for r in items),
            "v_h_delta_count": len(vh),
            "v_h_delta_mean": round(statistics.mean(vh), 5) if vh else None,
            "v_h_delta_min": round(min(vh), 5) if vh else None,
            "v_h_delta_max": round(max(vh), 5) if vh else None,
            "raw_h_delta_mean": round(statistics.mean(raw), 5) if raw else None,
            "mean_abs_delta_diff_vs_raw": (round(statistics.mean(
                abs(r["v_h_delta"] - r["h_delta"]) for r in items
                if r.get("v_h_delta") is not None and r.get("h_delta") is not None), 5)
                if any(r.get("v_h_delta") is not None and r.get("h_delta") is not None for r in items) else None),
            "v_overall_coverage_mean": round(statistics.mean(r["v_h_overall_coverage"] for r in items), 5),
            "v_overall_coverage_min": min(r["v_h_overall_coverage"] for r in items),
            "v_reliability_min": min(r["v_h_reliability"] for r in items),
            "v_selected_rows_mean": round(statistics.mean(r["v_selected_rows"] for r in items), 1),
            "v_eligible_rows_mean": round(statistics.mean(r["v_eligible_rows"] for r in items), 1),
            "v_service_excluded_rows_mean": round(statistics.mean(r["v_service_excluded_rows"] for r in items), 1),
            "v_service_excluded_rows_sum": sum(r["v_service_excluded_rows"] for r in items),
            "v_unlabeled_selected_rows_sum": sum(r["v_unlabeled_selected_rows"] for r in items),
            "v_missing_h_rows_sum": sum(r["v_missing_h_rows"] for r in items),
        }
    # equality check of rawH4 against existing M24 Source-only humidity CSV (overlap)
    m24 = {}
    for artifact in sorted((ROOT / "artifacts").glob("m24_pack*/humidity/*.csv")):
        with artifact.open("r", encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                m24[(r["sample_id"], r["sensor"])] = r
    overlap = 0
    max_abs = {"h_delta": 0.0, "h_purge_median": 0.0, "h_analyte_median": 0.0, "h_air_median": 0.0}
    mismatch_examples = []
    for r in rows:
        key = (r["sample_id"], r["sensor"])
        m = m24.get(key)
        if m is None:
            continue
        overlap += 1
        pairs = (("h_delta", "h_delta"), ("h_purge_median", "h_pre_air"),
                 ("h_analyte_median", "h_analyte"), ("h_air_median", "h_post_air"))
        for new_col, old_col in pairs:
            a = r.get(new_col)
            b = _num(m.get(old_col))
            if a is None and b is None:
                continue
            if a is None or b is None:
                mismatch_examples.append({"sample_id": r["sample_id"], "sensor": r["sensor"],
                                          "column": new_col, "new": a, "m24": b})
                continue
            diff = abs(a - b)
            max_abs[new_col] = max(max_abs[new_col], diff)
    summary = {
        "schema_version": 1,
        "title": "V-sweep-only BME688_H humidity features (PT-005 selected cooling/heating sweeps)",
        "scope": "Source only; all paired PT-005 IDs; no Target; rawH4 unchanged; new columns v_h_*.",
        "counts": {
            "paired_pt005_ids_by_pack": {p: len(v) for p, v in sorted(ids_by_pack.items())},
            "files_expected": len(tasks),
            "files_processed": len(rows),
            "rows_ok": len(ok_rows),
            "errors": len(errors),
            "errors_by_pack": dict(Counter(e["pack"] for e in errors)),
        },
        "by_pack": by_pack,
        "rawH4_equality_vs_M24_overlap": {
            "overlap_rows": overlap,
            "max_abs_diff": {k: round(v, 9) for k, v in max_abs.items()},
            "mismatch_examples": mismatch_examples[:10],
            "mismatch_count": len(mismatch_examples),
        },
        "definitions": {
            "rawH4": "Whole labelled-phase medians from raw rows (M24 extractor semantics): h_delta = h_analyte_median - (h_purge_median + h_air_median)/2.",
            "v_h": "Median BME688_H over rows inside PT-005 selected cooling+heating V sweeps for each phase, excluding 295-305 C rows and non-LABELED/other-phase rows; one group-level (timestamp-mean) H observation per selected group.",
            "v_h_delta": "v_h_analyte_median - (v_h_purge_median + v_h_air_median)/2",
            "coverage": "H observations / eligible rows (raw: H rows / phase rows or all rows; v: H group timestamps / selected non-service eligible rows).",
            "excluded": "Rows outside the selected V sweeps (unlabeled rows, phase transitions, holds/service transitions), selected rows in 295-305 C, and non-LABELED/other-phase selected rows.",
        },
        "errors": errors[:50],
        "elapsed_s": round(time.time() - start, 1),
        "target_data_used": False,
        "q40_status": "Q40_UNVERIFIED (PT-005-like research selector; no real Q40 annotations; below-200 permission Q61 open)",
    }
    out_json = out_dir / "v_sweep_humidity_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_csv} ({out_csv.stat().st_size} B)")
    print(f"wrote {out_json}")
    print(json.dumps({k: summary[k] for k in ("counts", "by_pack", "rawH4_equality_vs_M24_overlap")},
                     ensure_ascii=False, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
