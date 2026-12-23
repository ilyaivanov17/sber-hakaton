#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarise sweep-matched raw analysis outputs: eta table, agreement, alignment."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    sample_rows = _read(source / "sweep_matched_sample_features.csv")
    separability_rows = _read(source / "sweep_matched_separability.csv")
    diagnostics_rows = _read(source / "sweep_matched_diagnostics.csv")
    alignment_rows = _read(source / "sweep_matched_alignment_samples.csv")

    # 1. Eta pivot.
    eta: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(dict)
    for row in separability_rows:
        eta[(row["pack"], row["sensor"], row["direction"], row["channel"])][row["variant"]] = float(
            row["eta_squared"]
        )
    variants = (
        "raw_all_row_p7",
        "raw_sweep_clip",
        "cache_matched_clip",
        "cache_clip",
        "raw_sweep_exclude",
        "cache_matched_exclude",
        "cache_exclude",
    )
    eta_rows = []
    for key in sorted(eta):
        record: dict[str, Any] = {
            "pack": key[0],
            "sensor": key[1],
            "direction": key[2],
            "channel": key[3],
        }
        record.update({variant: eta[key].get(variant) for variant in variants})
        if record.get("raw_sweep_clip") is not None and record.get("cache_clip") is not None:
            record["raw_sweep_minus_cache_clip"] = round(
                record["raw_sweep_clip"] - record["cache_clip"], 6
            )
        if record.get("raw_all_row_p7") is not None and record.get("cache_clip") is not None:
            record["raw_all_row_minus_cache_clip"] = round(
                record["raw_all_row_p7"] - record["cache_clip"], 6
            )
        eta_rows.append(record)
    with (out / "sweep_matched_eta_pivot.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(eta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eta_rows)

    # 2. Sample-level agreement raw vs cache.
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in sample_rows:
        grouped[(row["pack"], row["sensor"], row["direction"], row["channel"])][row["variant"]][
            row["sample_id"]
        ] = float(row["mean"])

    def agreement(left: dict[str, float], right: dict[str, float]) -> dict[str, Any]:
        common = sorted(set(left) & set(right))
        if not common:
            return {"n": 0, "pearson": None, "median_abs_diff": None, "median_rel_abs_diff": None}
        l_values = np.asarray([left[key] for key in common], dtype=np.float64)
        r_values = np.asarray([right[key] for key in common], dtype=np.float64)
        pearson = (
            float(np.corrcoef(l_values, r_values)[0, 1])
            if l_values.std() > 0 and r_values.std() > 0
            else None
        )
        abs_diff = np.abs(l_values - r_values)
        denom = np.abs(r_values)
        rel = np.divide(abs_diff, denom, out=np.full_like(abs_diff, np.nan), where=denom > 1e-15)
        return {
            "n": len(common),
            "pearson": round(pearson, 6) if pearson is not None else None,
            "median_abs_diff": round(float(np.median(abs_diff)), 12),
            "median_rel_abs_diff": round(float(np.nanmedian(rel)), 6) if np.isfinite(rel).any() else None,
        }

    agreement_rows = []
    for key in sorted(grouped):
        variants_by_key = grouped[key]
        record = {"pack": key[0], "sensor": key[1], "direction": key[2], "channel": key[3]}
        for name, left, right in (
            ("raw_all_vs_cache_clip", "raw_all_row_p7", "cache_clip"),
            ("raw_sweep_vs_cache_clip", "raw_sweep_clip", "cache_clip"),
            ("raw_sweep_vs_cache_matched_clip", "raw_sweep_clip", "cache_matched_clip"),
            ("raw_sweep_vs_cache_matched_exclude", "raw_sweep_exclude", "cache_matched_exclude"),
        ):
            metrics = agreement(variants_by_key.get(left, {}), variants_by_key.get(right, {}))
            for metric_name, value in metrics.items():
                record[f"{name}_{metric_name}"] = value
        agreement_rows.append(record)
    with (out / "sweep_matched_agreement.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(agreement_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agreement_rows)

    # 3. Alignment/coverage summary.
    alignment_summary = []
    alignment_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in alignment_rows:
        alignment_by_key[(row["pack"], row["sensor"])].append(row)
    for (pack, sensor), rows in sorted(alignment_by_key.items()):
        alignment_summary.append(
            {
                "pack": pack,
                "sensor": sensor,
                "n_samples": len(rows),
                "phase_order_ok": sum(row["phase_order_ok"] == "True" for row in rows),
                "sweep_count_values": ";".join(
                    str(value) for value in sorted({int(row["sweep_count"]) for row in rows})
                ),
                "grid_values": ";".join(
                    sorted({f"{row['grid_min_c']}-{row['grid_max_c']}/{row['grid_points']}" for row in rows})
                ),
                "raw_rows": sum(int(row["raw_rows"]) for row in rows),
                "duplicate_timestamp_rows": sum(
                    int(row["duplicate_timestamp_rows"]) for row in rows
                ),
                "duplicate_fraction": round(
                    sum(int(row["duplicate_timestamp_rows"]) for row in rows)
                    / max(1, sum(int(row["raw_rows"]) for row in rows)),
                    4,
                ),
                "selected_sweep_rows": sum(int(row["selected_sweep_rows"]) for row in rows),
                "selected_sweep_fraction": round(
                    sum(int(row["selected_sweep_rows"]) for row in rows)
                    / max(1, sum(int(row["raw_rows"]) for row in rows)),
                    4,
                ),
            }
        )
    if alignment_summary:
        with (out / "sweep_matched_alignment_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(alignment_summary[0].keys()))
            writer.writeheader()
            writer.writerows(alignment_summary)

    coverage_summary = []
    by_key: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in diagnostics_rows:
        if row["raw_coverage_of_cache_mask"]:
            by_key[(row["pack"], row["sensor"], row["cache_policy"])].append(
                float(row["raw_coverage_of_cache_mask"])
            )
    for (pack, sensor, policy), values in sorted(by_key.items()):
        coverage_summary.append(
            {
                "pack": pack,
                "sensor": sensor,
                "cache_policy": policy,
                "n_channel_sample_cells": len(values),
                "raw_coverage_median": round(statistics.median(values), 6),
                "raw_coverage_min": round(min(values), 6),
                "raw_coverage_mean": round(statistics.fmean(values), 6),
            }
        )
    if coverage_summary:
        with (out / "sweep_matched_coverage_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(coverage_summary[0].keys()))
            writer.writeheader()
            writer.writerows(coverage_summary)

    preview = {
        "eta_rows": len(eta_rows),
        "agreement_rows": len(agreement_rows),
        "alignment_summary": alignment_summary,
        "coverage_summary": coverage_summary,
        "heating_R1_R2": [
            row
            for row in eta_rows
            if row["direction"] == "heating" and row["channel"] in ("R1", "R2")
        ],
    }
    (out / "sweep_matched_summary.json").write_text(
        json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"out": str(out), "eta_rows": len(eta_rows), "agreement_rows": len(agreement_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
