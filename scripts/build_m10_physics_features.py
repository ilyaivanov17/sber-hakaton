#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build M10 compact physics-aware differential features from phase caches.

Packs 1-3 use data/processed/m10_phase_20261222 (M8 phase extraction);
Pack_4 uses the existing data/processed/m8_phase_20261221 cache. No raw rescan,
no production change. Features are compact signed log-resistance differentials
relative to pre-purge; post-purge is residual, not a clean baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.m10_physics_features import (  # noqa: E402
    CHANNELS,
    DIRECTIONS,
    GRID_POINTS,
    PHASES,
    T_MAX_C,
    T_MIN_C,
    extract_m10_features,
    feature_group_counts,
)

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def phase_sign_rows(pack: str, sensor: str, curves: torch.Tensor, masks: torch.Tensor) -> list[dict]:
    """Data-driven sign/interpretation summary for analyte and post deltas."""
    positive = (curves > 0) & masks
    log_r = torch.where(positive, -torch.log(torch.clamp(curves, min=1e-12)), torch.full_like(curves, float("nan")))
    rows = []
    for phase_index, phase_name in ((1, "analyte"), (2, "post")):
        for direction_index, direction in enumerate(DIRECTIONS):
            for channel_index, channel in enumerate(CHANNELS):
                common = log_r[:, 0, direction_index, channel_index].isfinite() & log_r[:, phase_index, direction_index, channel_index].isfinite()
                delta = (log_r[:, phase_index, direction_index, channel_index] - log_r[:, 0, direction_index, channel_index])[common]
                if int(delta.numel()) == 0:
                    rows.append({"pack": pack, "sensor": sensor, "phase": phase_name, "direction": direction, "channel": channel,
                                 "n_valid_values": 0, "mean_delta_logR": "", "frac_positive": "", "mean_abs_delta": ""})
                    continue
                rows.append({
                    "pack": pack, "sensor": sensor, "phase": phase_name, "direction": direction, "channel": channel,
                    "n_valid_values": int(delta.numel()),
                    "mean_delta_logR": round(float(delta.mean()), 6),
                    "frac_positive": round(float((delta > 0).float().mean()), 6),
                    "mean_abs_delta": round(float(delta.abs().mean()), 6),
                })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--phase-dir", default=str(PROJECT_ROOT / "data/processed/m10_phase_20261222"))
    parser.add_argument("--pack4-phase-dir", default=str(PROJECT_ROOT / "data/processed/m8_phase_20261221"))
    parser.add_argument("--packs", nargs="+", default=list(PACKS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M10 feature cache: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    phase_dir = Path(args.phase_dir)
    pack4_dir = Path(args.pack4_phase_dir)
    sign_rows, metadata = [], {
        "schema": "m10_physics_features_v1",
        "status": "research_only",
        "phase_order": list(PHASES),
        "directions": list(DIRECTIONS),
        "channels": list(CHANNELS),
        "temperature_grid": {"min_c": T_MIN_C, "max_c": T_MAX_C, "points": GRID_POINTS},
        "reference": "pre-purge (phase 0); analyte and post-purge deltas are signed logR differences; post-purge treated as residual, not clean baseline",
        "groups_definition": {
            "A_absolute_phase": "absolute logR phase means per direction/channel (pre/analyte/post)",
            "A_response_contrast": "delta_analyte = logR_analyte - logR_pre: amplitude/area/positive/negative area/shape/temperature extremum/centroid/width/slope/half-max span",
            "B_residual_response": "delta_post = logR_post - logR_pre: amplitude/area/positive/negative area/recovery ratio/slope",
            "C_temperature_response": "temperature extrema/slope/centroid/width/half-max span embedded in A/B; union slice reported",
            "D_hysteresis": "heating minus cooling analyte-delta differences: mean abs, signed mean, abs area per channel",
            "E_channel_interactions": "pairwise channel differences of analyte/post delta means for R1,R2,R11,R12",
            "E_masks": "per-curve common coverage and global support/active-channel masks",
        },
        "feature_count": None,
        "group_counts": None,
        "phase_sources": {},
        "pack": {},
    }
    for pack in args.packs:
        cache_dir = PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220"
        feature_manifest = read_feature_manifest(cache_dir / "feature_manifest.csv")
        manifest_ids = [row["sample_id"] for row in feature_manifest]
        manifest_labels = [CLASS_NAMES.index(row["class_label"].split("::", 1)[1]) for row in feature_manifest]
        manifest_dates = [row["measurement_date"] for row in feature_manifest]
        metadata["pack"][pack] = {}
        for sensor in SENSORS:
            source_dir = pack4_dir if pack == "Pack_4" else phase_dir
            phase_path = source_dir / f"{pack}_{sensor}.pt"
            if not phase_path.is_file():
                raise FileNotFoundError(f"Missing phase cache: {phase_path}")
            payload = torch.load(phase_path, map_location="cpu", weights_only=False)
            sample_ids = list(payload["sample_ids"])
            if sample_ids != manifest_ids:
                raise AssertionError(f"Phase/feature-manifest sample order mismatch for {pack}/{sensor}.")
            curves = payload["phase_curves"].float()
            masks = payload["phase_masks"].bool()
            features, names, groups = extract_m10_features(curves, masks)
            labels = torch.tensor(manifest_labels, dtype=torch.long)
            if len(labels) != features.shape[0]:
                raise AssertionError("Feature/label count mismatch.")
            if not bool((labels == payload["labels"].long()).all().item()):
                raise AssertionError("Phase/feature-manifest label mismatch.")
            target = out / f"{pack}_{sensor}.pt"
            torch.save({
                "pack": pack, "sensor": sensor,
                "sample_ids": sample_ids,
                "labels": labels,
                "dates": manifest_dates,
                "features": features,
                "feature_names": list(names),
                "group_slices": groups,
                "statuses": payload.get("statuses", []),
                "source_phase_file": str(phase_path),
                "phase_curves_raw_conductance": True,
                "phase_order": list(PHASES),
                "direction_order": list(DIRECTIONS),
                "channel_order": list(CHANNELS),
                "temperature_grid": {"min_c": T_MIN_C, "max_c": T_MAX_C, "points": GRID_POINTS},
            }, target)
            sign_rows.extend(phase_sign_rows(pack, sensor, curves, masks))
            metadata["pack"][pack][sensor] = {
                "n": int(features.shape[0]), "dim": int(features.shape[1]),
                "phase_source": str(phase_path),
                "phase_status_ok": int(sum(status == "ok" for status in payload.get("statuses", []))),
            }
            metadata["phase_sources"][f"{pack}_{sensor}"] = str(phase_path)
            metadata["feature_count"] = int(features.shape[1])
            metadata["group_counts"] = feature_group_counts(groups)
            print(f"[M10 features] {pack}/{sensor} n={features.shape[0]} dim={features.shape[1]}", flush=True)
    write_csv(out / "m10_phase_sign_summary.csv", sign_rows)
    (out / "m10_feature_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"out": str(out), "dim": metadata["feature_count"], "group_counts": metadata["group_counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
