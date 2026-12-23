#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M8 phase-preserving raw representation (experimental; production unchanged).

Uses existing raw parsing, production sweep selection and temperature alignment
(`_build_phase_curve`) to keep raw purge/analyte/air (post-purge) responses
separately for cooling/heating on active channels R1/R2/R11/R12. Stores phase
curves + validity masks; no compensation is applied to these views.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import (  # noqa: E402
    _CurveFailure,
    _build_phase_curve,
    load_feature_pipeline_config,
)
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

ACTIVE_CHANNELS = (0, 1, 10, 11)  # R1, R2, R11, R12
PHASES = ("purge", "analyte", "air")  # air = post-purge phase in production order
CACHE_ROOT = PROJECT_ROOT / "data" / "processed"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default=str(CACHE_ROOT / "m8_phase_20261221"))
    parser.add_argument("--packs", nargs="+", default=["Pack_4"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, args.threads))
    base_config = load_feature_pipeline_config(str(PROJECT_ROOT / "configs/pt004_provisional_pipeline.json"))
    measurements = {}
    for row in read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"):
        measurements[row["sample_id"]] = row
    for pack in args.packs:
        cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        if args.limit:
            rows = rows[: args.limit]
        config = base_config.resolve_for_pack(pack)
        for sensor in ("A", "B"):
            started = time.perf_counter()
            sample_ids, labels, dates, statuses = [], [], [], []
            curves, masks = [], []
            for index, row in enumerate(rows):
                sample_id = row["sample_id"]
                measurement = measurements[sample_id]
                raw_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
                phase_values = torch.zeros((3, 2, len(ACTIVE_CHANNELS), 100), dtype=torch.float32)
                phase_masks = torch.zeros((3, 2, len(ACTIVE_CHANNELS), 100), dtype=torch.bool)
                status = "ok"
                try:
                    grouped = normalize_timestamp_groups_csv(
                        raw_path,
                        encoding="utf-8-sig",
                        repair_policy=config.spec.csv_repair_policy,
                    )
                    segmented = segment_timestamp_groups(
                        grouped,
                        tie_break_policy=config.spec.sweep_tie_break_policy,
                        threshold_c=config.spec.direction_threshold_c,
                        max_timestamp_gap_ms=config.max_timestamp_gap_ms,
                    )
                    if not segmented.feature_ready:
                        status = "segmentation_not_ready"
                    else:
                        segment_by_phase = {segment.phase: segment for segment in segmented.segments}
                        for phase_index, phase in enumerate(PHASES):
                            segment = segment_by_phase.get(phase)
                            if segment is None:
                                status = f"missing_phase_{phase}"
                                continue
                            for direction_index, direction in enumerate(("cooling", "heating")):
                                try:
                                    curve = _build_phase_curve(segment, direction, config)
                                except _CurveFailure as exc:
                                    if status == "ok":
                                        status = f"curve_failure_{phase}_{direction}:{exc.status.value}"
                                    continue
                                for active_index, channel in enumerate(ACTIVE_CHANNELS):
                                    phase_values[phase_index, direction_index, active_index] = curve.values[channel].float()
                                    phase_masks[phase_index, direction_index, active_index] = curve.feature_mask[channel]
                except Exception as exc:  # keep sample with zero views; documented status
                    status = f"error:{type(exc).__name__}"
                sample_ids.append(sample_id)
                labels.append(CLASS_NAMES.index(row["class_label"].split("::", 1)[1]))
                dates.append(row["measurement_date"])
                statuses.append(status)
                curves.append(phase_values)
                masks.append(phase_masks)
                if (index + 1) % 50 == 0 or index + 1 == len(rows):
                    print(f"[M8 phase] {pack}/{sensor} {index + 1}/{len(rows)} statuses_ok={sum(s == 'ok' for s in statuses)}", flush=True)
            payload = {
                "pack": pack,
                "sensor": sensor,
                "sample_ids": sample_ids,
                "labels": torch.tensor(labels, dtype=torch.long),
                "dates": dates,
                "phase_curves": torch.stack(curves, dim=0),
                "phase_masks": torch.stack(masks, dim=0),
                "statuses": statuses,
                "phases": list(PHASES),
                "active_channels": ["R1", "R2", "R11", "R12"],
                "seconds": round(time.perf_counter() - started, 2),
            }
            target = out / f"{pack}_{sensor}.pt"
            torch.save(payload, target)
            print(f"[M8 phase] saved {target} n={len(sample_ids)} ok={sum(s == 'ok' for s in statuses)} seconds={payload['seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
