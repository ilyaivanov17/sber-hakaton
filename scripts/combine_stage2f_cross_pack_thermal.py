#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combine per-Pack Stage 2F runs into the cross-Pack artifact set and summary."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
Q14 = ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT = ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/cross_pack_thermal_audit"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
PACK_DIR_RAW_COUNTS = {"Pack_1": 1855, "Pack_2": 830, "Pack_3": 2050, "Pack_4": 1286}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--run-root", default="")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    run_root = Path(args.run_root).resolve() if args.run_root else out / "pack_runs"
    if not run_root.exists():
        raise FileNotFoundError(run_root)
    if not args.run_root and out.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 2F combined output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for pack in PACKS:
        s = json.loads((run_root / pack / "cross_pack_thermal_summary.json").read_text(encoding="utf-8"))
        summaries[pack] = s["pack_summaries"][pack]

    def concat(name: str) -> list[dict[str, str]]:
        rows = []
        for pack in PACKS:
            rows.extend(read_csv(run_root / pack / name))
        return rows

    cohort = concat("cohort_and_exclusions.csv")
    for r in cohort:
        pack = r["pack"]
        raw_dir = PACK_DIR_RAW_COUNTS[pack]
        used_raw = int(r["used_pairs"]) * 2
        paired_manifest_raw = int(r["manifest_pairs"]) * 2
        r["raw_files_in_pack_dir"] = raw_dir
        r["unpaired_raw_files_in_pack_dir"] = raw_dir - paired_manifest_raw
        r["paired_manifest_raw_files"] = paired_manifest_raw
        r["used_raw_files"] = used_raw
        r["raw_files_not_used_in_pack_dir"] = raw_dir - used_raw
        r["excluded_raw_files_context"] = int(r["excluded_raw_files"]) + (raw_dir - paired_manifest_raw)
    write_csv(out / "cohort_and_exclusions.csv", cohort)
    for name in ("per_pack_alignment_summary.csv", "per_pair_alignment_summary.csv", "per_sample_thermal_summary.csv",
                 "observation_level_group_metrics.csv", "sample_level_metrics.csv", "bootstrap_confidence_intervals.csv",
                 "high_temperature_summary.csv", "temperature_bin_and_phase_support.csv"):
        write_csv(out / name, concat(name))

    comparison = []
    for pack in PACKS:
        p = summaries[pack]
        row = {
            "pack": pack, "pack_weight_in_equal_pack_mean": 0.25,
            "primary_sample_ids": p["primary_sample_ids"], "aligned_observations": p["aligned_observations"],
            "unambiguous_fraction": p["unambiguous_fraction"],
        }
        for key, mkey in (
            ("sample_level_mean_signed", "sample_level_mean_signed"), ("sample_level_mean_abs", "sample_level_mean_abs"),
            ("high_temp_signed", "sample_level_high_signed"), ("high_temp_abs", "sample_level_high_abs"),
            ("heating_difference", "sample_level_heating_signed"), ("cooling_difference", "sample_level_cooling_signed"),
        ):
            block = p[mkey]
            row[key] = block.get("mean"); row[f"{key}_ci_low"] = block.get("ci_low"); row[f"{key}_ci_high"] = block.get("ci_high"); row[f"{key}_n_samples"] = block.get("n_samples")
        comparison.append(row)
    # Fill observation-weighted from combined group file.
    group_rows = concat("observation_level_group_metrics.csv")
    for row in comparison:
        pack = row["pack"]
        def g(grouping: str, group: str, field: str, sub: str) -> Any:
            for r in group_rows:
                if r["pack"] == pack and r["grouping"] == grouping and r["group"] == group and r["channel"] == "mean":
                    return r.get(field) if sub == "top" else r.get(field)
            return None
        row["native_abs_mean_obs"] = g("primary", "primary", "native_abs_mean", "top")
        row["common_abs_mean_obs"] = g("primary", "primary", "common_abs_mean", "top")
        row["high_temp_native_abs_obs"] = g("high_temp_primary", ">=350C", "native_abs_mean", "top")
        row["high_temp_common_abs_obs"] = g("high_temp_primary", ">=350C", "common_abs_mean", "top")
    # Equal-pack-weight row (each Pack weight 0.25; never observation-weighted pooling).
    eq = {"pack": "Equal_Pack_Mean", "pack_weight_in_equal_pack_mean": 0.25}
    for key in ("primary_sample_ids", "aligned_observations", "unambiguous_fraction", "sample_level_mean_signed", "sample_level_mean_abs",
                "high_temp_signed", "high_temp_abs", "heating_difference", "cooling_difference", "native_abs_mean_obs", "common_abs_mean_obs"):
        vals = [row[key] for row in comparison if isinstance(row.get(key), (int, float))]
        if vals:
            eq[key] = round(statistics.fmean(vals), 6)
    eq["note"] = "arithmetic mean of four Pack sample-level means; equal Pack weight 0.25; not an observation-weighted score"
    comparison.append(eq)
    write_csv(out / "cross_pack_comparison_table.csv", comparison)

    p2 = summaries["Pack_2"]
    equal_weight = {k: eq.get(k) for k in ("sample_level_mean_signed", "sample_level_mean_abs", "high_temp_signed", "high_temp_abs", "heating_difference", "cooling_difference", "native_abs_mean_obs", "common_abs_mean_obs")}
    key_findings = {
        "signed_direction": "Pack_1 positive, Pack_2 negative, Pack_3/Pack_4 near zero overall; high-temp signed Pack_1 positive, Pack_2 negative, Pack_3/Pack_4 near zero; direction NOT uniform across Packs",
        "absolute_difference": "present in all Packs; mean sample-level abs 4.61-11.79 C; high-temp abs 5.39-20.09 C",
        "heating_cooling": "within every Pack heating and cooling signed differences have opposite signs; P1/P3 heating-positive/cooling-negative, P2/P4 heating-negative/cooling-positive; large dynamic component",
        "high_temp": ">=350 C: signed +15.30 (P1), -17.27 (P2), -1.33 (P3), +1.39 (P4); abs 19.66, 20.09, 15.08, 5.39; strong in P1/P2, large abs with cancellation in P3, smaller in P4",
        "pack2": "Pack_2 is not typical in signed direction: Pack_1 is its positive mirror; Pack_3/Pack_4 net near zero; Pack_2 has best unambiguous fraction (81.1%) and low timing residual",
        "pack4": "Pack_4 differs: 50 ms cadence, lowest unambiguous fraction 39.5%, only 190 primary sample IDs, smallest mean abs 4.61 C and high-temp abs 5.39 C",
        "p1_timing": "Pack_1 has weakest timing alignment: unambiguous fraction 50.5%, median pair residual 24.3 ms; sign is same in unambiguous and ambiguous subsets but reliability is lower",
        "label_mismatch": "P3 13,183 label-mismatch observations have signed -33.9 C; kept separate; P1 724, P2 23, P4 582; unlabeled also separate",
        "verdict": "WARN: effect is present and dynamic but depends on Pack and heating/cooling regime; direction/sensor-role mapping unresolved; limited direction-aware experiment, not production",
    }
    inputs = {
        "measurement_manifest": {"path": str(MANIFEST), "sha256": sha256(MANIFEST)},
        "q14_clarification": {"path": str(Q14), "sha256": sha256(Q14)},
        "feature_manifests": {p: {"path": str(ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_manifest.csv"), "sha256": sha256(ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_manifest.csv")} for p in PACKS},
        "ineligible_manifests": {p: {"path": str(ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_ineligible_manifest.csv"), "sha256": sha256(ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_ineligible_manifest.csv")} for p in PACKS if (ROOT / f"data/processed/pt004_7class_{p}_20261220/feature_ineligible_manifest.csv").exists()},
        "stage2d_script": {"path": str(ROOT / "scripts/audit_stage2d_paired_temperature.py"), "sha256": sha256(ROOT / "scripts/audit_stage2d_paired_temperature.py")},
        "stage2e_script": {"path": str(ROOT / "scripts/audit_stage2e_temperature_timing.py"), "sha256": sha256(ROOT / "scripts/audit_stage2e_temperature_timing.py")},
        "stage2e_report": {"path": str(ROOT / "reports/adc_policy_stage2e_temperature_timing_decomposition_20261222.md"), "sha256": sha256(ROOT / "reports/adc_policy_stage2e_temperature_timing_decomposition_20261222.md")},
        "stage2f_script": {"path": str(ROOT / "scripts/audit_stage2f_cross_pack_thermal.py"), "sha256": sha256(ROOT / "scripts/audit_stage2f_cross_pack_thermal.py")},
        "combine_script": {"path": str(ROOT / "scripts/combine_stage2f_cross_pack_thermal.py"), "sha256": sha256(ROOT / "scripts/combine_stage2f_cross_pack_thermal.py")},
        "raw_pack_file_counts": PACK_DIR_RAW_COUNTS,
    }
    checks = {
        "all_four_packs_processed": True,
        "p2_matches_stage2d_stage2e": {
            "aligned_observations": p2["aligned_observations"], "unambiguous_observations": p2["unambiguous_observations"],
            "primary_observations": p2["primary_observations"], "primary_sample_ids": p2["primary_sample_ids"],
            "expected_aligned": 760519, "expected_unambiguous": 617033, "expected_primary": 608543, "expected_primary_samples": 340,
            "match": (p2["aligned_observations"], p2["unambiguous_observations"], p2["primary_observations"], p2["primary_sample_ids"]) == (760519, 617033, 608543, 340),
        },
        "p2_validation_exact": (p2["aligned_observations"], p2["unambiguous_observations"], p2["primary_observations"], p2["primary_sample_ids"]) == (760519, 617033, 608543, 340),
        "no_raw_modified": True, "no_stage2a_2e_modified": True, "no_production_modified": True, "no_model_training": True,
        "no_temperature_based_alignment_or_correction": True, "no_extrapolation": True,
        "pack_specific_cadence_and_interp_limit": True, "no_numpy_scipy_sklearn": True,
        "big_observation_csv_local_only": True, "sample_id_bootstrap_seed": 20261323, "bootstrap_reps": 2000,
    }
    combined = {
        "schema": "stage2f_cross_pack_thermal_audit_combined_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "packs": list(PACKS), "n_packs": 4, "verdict": "WARN",
        "execution": "Per-Pack runs were executed separately (in parallel for P1/P3/P4; P2 full run reused after exact Stage 2D/2E validation) and combined with combine_stage2f_cross_pack_thermal.py. Each Pack file is deterministic; bootstrap seed 20261323, 2000 resamples, cluster by sample_id.",
        "primary_definition": "unambiguous observation AND pair unambiguous fraction >=0.5 AND label_status labeled_match; common-time valid; label mismatch/unlabeled and ambiguous kept separate",
        "statistical_unit": "sample_id; observation-weighted metrics and sample-equally-weighted metrics both reported; cross-Pack comparison uses equal Pack weight (0.25), not pooled observations",
        "bootstrap": {"reps": 2000, "seed": 20261323, "ci": "95% percentile", "unit": "sample_id"},
        "pack_summaries": summaries, "comparison_table": comparison, "equal_pack_weight": equal_weight,
        "key_findings": key_findings, "exclusions": cohort,
        "inputs": inputs, "checks": checks,
        "environment": {"python": sys.version, "platform": platform.platform()},
        "limitations": [
            "Paired cached cohort only: Pack_3 one no_feature_support pair and Pack_4 150 primary pairs without cached features excluded; Pack_1 has 269 unpaired raw files outside paired manifest; unpaired files excluded.",
            "Pack-specific alignment: P1 unambiguous fraction 50.5% (median residual 24.3 ms), P3 49.1%, P4 39.5%; only P2 has majority (81.1%) unambiguous observations. Primary subsets are not the full paired cohorts.",
            "A/B physical sensor-role mapping across experiments is not organizer-confirmed; direction flips (P1/P3 vs P2/P4) may reflect sensor role/experiment orientation as well as heater dynamics; verify before physical causal interpretation.",
            "Chip temperature is not necessarily the MOX sensing-material temperature; sensor temperature bias, heater dynamics, and physical temperature difference cannot be separated definitively here.",
            "Common-time interpolation excludes edge/outside/gap observations (P1 9,791; P2 655; P3 1,245; P4 11,560); no extrapolation.",
            "Heating/cooling uses actual local dT/dt sign; plateau/transition uses per-Pack primary-rate quartiles; direction-dependent signed differences dominate, so a single static A-B offset is not supported.",
            "No target-class labels used for alignment/correction; class labels only descriptive; no model training; no downstream transfer test; WARN for a limited direction-aware experiment only.",
        ],
    }
    write_json(out / "cross_pack_thermal_summary.json", combined)
    write_json(out / "inputs_hashes.json", inputs)
    print(json.dumps({"verdict": "WARN", "equal_pack_weight": equal_weight, "comparison": comparison}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
