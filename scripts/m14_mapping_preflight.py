#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M14 sensor-role mapping preflight (read-only; no training)."""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
Q14 = ROOT / "docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md"
OUT = ROOT / "artifacts/m14_thermal_dynamics_transfer_20261222"
DATA = Path(r"C:\Users\User\Desktop\Датасеты для хакатона")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
EXPECTED = {"Pack_1": ("exp150", "exp151"), "Pack_2": ("exp161", "exp165"), "Pack_3": ("exp167", "exp168"), "Pack_4": ("exp171", "exp172")}


def read_csv(p: Path):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    rows = read_csv(MANIFEST)
    q14_text = Q14.read_text(encoding="utf-8")
    q14_lines = [line for line in q14_text.splitlines() if "Q14" in line or "curiosity-1v17" in line or "Пары экспериментов" in line]
    mapping = []
    for pack in PACKS:
        rs = [r for r in rows if r["pack"] == pack]
        exp_a = sorted({r["exp_A"] for r in rs})
        exp_b = sorted({r["exp_B"] for r in rs})
        file_a_exp_ok = all(Path(r["file_A"]).name.startswith(r["exp_A"] + "_") for r in rs)
        file_b_exp_ok = all(Path(r["file_B"]).name.startswith(r["exp_B"] + "_") for r in rs)
        raw_exist = sum(1 for r in rs for key in ("file_A", "file_B") if (DATA / r[key].replace("\\", "/")).exists())
        file_names = [Path(r["file_A"]).name for r in rs] + [Path(r["file_B"]).name for r in rs]
        has_curiosity = any("curiosity" in name.lower() for name in file_names)
        token_bench = sorted({m.group(0) for name in file_names for m in re.finditer(r"(?i)bench[_-]?\w+|station[_-]?\w+|curiosity[_-]?[a-z0-9.]+", name)})
        token_chip = sorted({m.group(0) for name in file_names for m in re.finditer(r"(?i)chip[_-]?\w+|v\d+(?:\.\d+)?", name)})
        # Raw header check for identity-like columns (first file only).
        first_raw = DATA / rs[0]["file_A"].replace("\\", "/")
        header = []
        with first_raw.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f); header = next(reader)
        id_like = [c for c in header if any(t in c.lower() for t in ("bench", "station", "chip", "experiment", "exp_"))]
        mapping.append({
            "pack": pack, "manifest_rows": len(rs), "exp_A_values": exp_a, "exp_B_values": exp_b,
            "file_A_uses_exp_A": file_a_exp_ok, "file_B_uses_exp_B": file_b_exp_ok,
            "raw_paired_files_exist": raw_exist, "raw_paired_files_expected": 2 * len(rs),
            "manifest_has_bench_column": any("bench" in c.lower() for c in rs[0].keys()),
            "manifest_has_station_column": any("station" in c.lower() for c in rs[0].keys()),
            "manifest_has_chip_column": any("chip" in c.lower() for c in rs[0].keys()),
            "manifest_has_experiment_columns": ["exp_A", "exp_B"],
            "file_has_curiosity": has_curiosity, "file_bench_station_tokens": token_bench, "file_chip_tokens": token_chip,
            "raw_header_identity_like_columns": id_like,
        })
    cache_meta = {}
    for pack in PACKS:
        md = json.loads((ROOT / f"data/processed/pt004_7class_{pack}_20261220/cache_metadata.json").read_text(encoding="utf-8"))
        cache_meta[pack] = {"metadata_keys": sorted(md.keys()), "has_bench_or_chip_fields": any(("bench" in k.lower() or "chip" in k.lower() or "station" in k.lower()) for k in md.keys())}
    exp_expected_ok = all(mapping[i]["exp_A_values"] == [EXPECTED[p][0]] and mapping[i]["exp_B_values"] == [EXPECTED[p][1]] for i, p in enumerate(PACKS))
    result = {
        "schema": "m14_sensor_role_mapping_preflight_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "q14_confirmed_pack_pairs": EXPECTED,
        "q14_relevant_evidence": q14_lines[:12],
        "per_pack": mapping, "cache_metadata": cache_meta,
        "checks": {
            "organizer_confirmed_experiment_pairs_match_manifest": exp_expected_ok,
            "file_A_matches_exp_A_all_packs": all(x["file_A_uses_exp_A"] for x in mapping),
            "file_B_matches_exp_B_all_packs": all(x["file_B_uses_exp_B"] for x in mapping),
            "all_paired_raw_files_exist": all(x["raw_paired_files_exist"] == x["raw_paired_files_expected"] for x in mapping),
            "bench_id_present_in_manifest": any(x["manifest_has_bench_column"] for x in mapping),
            "chip_id_present_in_manifest": any(x["manifest_has_chip_column"] for x in mapping),
            "bench_or_chip_id_present_in_cache_metadata": any(x["has_bench_or_chip_fields"] for x in cache_meta.values()),
            "bench_chip_identity_in_raw_filenames": any(x["file_has_curiosity"] or x["file_bench_station_tokens"] or x["file_chip_tokens"] for x in mapping),
            "physical_A_B_bench_chip_mapping_proven": False,
        },
        "conclusion": "Q14 confirms the four experiment pairs (150/151, 161/165, 167/168, 171/172) and synchronous acquisition, but manifest/cache/raw filenames contain no bench or chip identifier per experiment; Q14 mentions curiosity-1v17.150 only as an example and explicitly says experiment-to-sensor A/B mapping remains to be documented. Therefore physical A/B chip/bench identity cannot be proven. Use logical file roles A and B, direction-specific A->B / B->A; use no chip/bench/experiment/Pack identity features; do not infer identity from exp numbers.",
        "identity_features_allowed": False,
        "logging": "A/B roles and experiment-file association are recorded; no unverified chip/bench identity is created.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mapping_preflight.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "mapping_preflight.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack", "manifest_rows", "exp_A_values", "exp_B_values", "file_A_uses_exp_A", "file_B_uses_exp_B", "raw_paired_files_exist", "raw_paired_files_expected", "manifest_has_bench_column", "manifest_has_station_column", "manifest_has_chip_column", "manifest_has_experiment_columns", "file_has_curiosity", "file_bench_station_tokens", "file_chip_tokens", "raw_header_identity_like_columns"])
        w.writeheader()
        for x in mapping:
            y = dict(x); y["exp_A_values"] = ",".join(y["exp_A_values"]); y["exp_B_values"] = ",".join(y["exp_B_values"]); y["manifest_has_experiment_columns"] = ",".join(y["manifest_has_experiment_columns"]); y["file_bench_station_tokens"] = ",".join(y["file_bench_station_tokens"]); y["file_chip_tokens"] = ",".join(y["file_chip_tokens"]); y["raw_header_identity_like_columns"] = ",".join(y["raw_header_identity_like_columns"])
            w.writerow(y)
    print(json.dumps({"out": str(OUT), "checks": result["checks"], "conclusion": result["conclusion"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
