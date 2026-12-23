#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build one normalized experiment-comparison table from exp014 result CSVs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
MODELS = ("mask_aware_mlp_7000_128_64_7_gelu", "cnn1d_70_32_16_7_gelu")
VARIANTS = ("primary_paired", "source_only")


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research-dir",
        default="reports/exp014_domain_shift_research_20261221",
        help="Research output directory containing target_alignment/, strict_feature_transforms/, label_free_ensembles/.",
    )
    args = parser.parse_args()
    research = Path(args.research_dir)
    target_rows = _read(research / "target_alignment" / "target_alignment_results.csv")
    strict_rows = _read(research / "strict_feature_transforms" / "strict_feature_transform_results.csv")
    ensemble_rows = _read(research / "label_free_ensembles" / "label_free_ensemble_results.csv")
    clipping_rows = _read(research / "normalized_clipping" / "normalized_clipping_results.csv")

    baseline_reference: dict[tuple[str, str, str, str], float] = defaultdict(list)  # type: ignore[assignment]
    baseline_by_seed: dict[tuple[str, str, str, str, int], float] = {}
    for row in target_rows:
        if row["mode"] != "baseline":
            continue
        key = (row["pack"], row["direction"], row["model"], row["variant"])
        baseline_reference[key].append(float(row["balanced_accuracy"]))
        baseline_by_seed[(row["pack"], row["direction"], row["model"], row["variant"], int(row["seed"]))] = float(row["balanced_accuracy"])
    baseline_mean = {key: float(np.mean(values)) for key, values in baseline_reference.items()}

    rows: list[dict[str, Any]] = []
    for row in target_rows:
        mode = row["mode"]
        is_adaptation = mode != "baseline"
        base = baseline_by_seed[
            (row["pack"], row["direction"], row["model"], row["variant"], int(row["seed"]))
        ]
        rows.append(
            {
                "experiment": "target_batch_alignment" if is_adaptation else "strict_zero_shot_baseline",
                "configuration": f"target_batch_{mode}" if is_adaptation else f"{row['model']}_{row['variant']}",
                "seed": int(row["seed"]),
                "pack": row["pack"],
                "direction": row["direction"],
                "model": row["model"],
                "variant": row["variant"],
                "mode": mode,
                "balanced_accuracy": round(float(row["balanced_accuracy"]), 6),
                "macro_f1": round(float(row["macro_f1"]), 6),
                "per_class_recall": row["per_class_recall"],
                "delta_ba_vs_baseline": round(float(row["balanced_accuracy"]) - base, 6),
                "separate_mode": "yes" if is_adaptation else "no",
                "n_seeds_in_configuration": 3,
                "status": "separate_adaptation_not_strict" if is_adaptation else "strict_zero_shot_reference",
                "notes": "Unlabeled target-batch statistics; not strict zero-shot." if is_adaptation else "Saved seed 42/43/44 checkpoint; source normalizer only.",
            }
        )

    strict_identity: dict[tuple[str, str, str, str], float] = {}
    for row in strict_rows:
        if row["mode"] == "identity":
            key = (row["pack"], row["direction"], row["model"], row["variant"])
            strict_identity[key] = float(row["balanced_accuracy"])
    for row in strict_rows:
        key = (row["pack"], row["direction"], row["model"], row["variant"])
        identity = strict_identity.get(key, float(row["balanced_accuracy"]))
        rows.append(
            {
                "experiment": "strict_feature_transform_screen",
                "configuration": f"per_sample_{row['mode']}",
                "seed": int(row["train_seed"]),
                "pack": row["pack"],
                "direction": row["direction"],
                "model": row["model"],
                "variant": row["variant"],
                "mode": row["mode"],
                "balanced_accuracy": round(float(row["balanced_accuracy"]), 6),
                "macro_f1": round(float(row["macro_f1"]), 6),
                "per_class_recall": row["per_class_recall"],
                "delta_ba_vs_baseline": round(float(row["balanced_accuracy"]) - identity, 6),
                "separate_mode": "no",
                "n_seeds_in_configuration": 1,
                "status": "exploratory_seed_screen_not_selected",
                "notes": "Strict label-free source/target transform; screening run only; not selected without source-domain validation.",
            }
        )

    for row in ensemble_rows:
        # Ensemble rows store combined member labels (member_models/member_seeds); baseline is the 3-seed mean across both models for this variant.
        variant_baseline = [
            value for (pack, direction, _model, variant), value in baseline_mean.items()
            if pack == row["pack"] and direction == row["direction"] and variant == row["variant"]
        ]
        baseline = float(np.mean(variant_baseline)) if variant_baseline else 0.0
        rows.append(
            {
                "experiment": "label_free_ensemble",
                "configuration": row["ensemble"],
                "seed": "ensemble",
                "pack": row["pack"],
                "direction": row["direction"],
                "model": row["member_models"],
                "variant": row["variant"],
                "mode": row["ensemble"],
                "balanced_accuracy": round(float(row["balanced_accuracy"]), 6),
                "macro_f1": round(float(row["macro_f1"]), 6) if row["macro_f1"] else "",
                "per_class_recall": row["per_class_recall"],
                "delta_ba_vs_baseline": round(float(row["balanced_accuracy"]) - baseline, 6),
                "separate_mode": "no",
                "n_seeds_in_configuration": 3,
                "status": "strict_label_free_diagnostic",
                "notes": "Majority vote over predeclared members; no target fitting; baseline is 3-seed mean of both models for same context/variant.",
            }
        )

    clipping_identity = {
        (row["pack"], row["direction"], row["model"], row["variant"]): float(row["balanced_accuracy"])
        for row in clipping_rows if row["mode"] == "baseline"
    }
    for row in clipping_rows:
        key = (row["pack"], row["direction"], row["model"], row["variant"])
        identity = clipping_identity.get(key, float(row["balanced_accuracy"]))
        rows.append(
            {
                "experiment": "normalized_clipping_screen",
                "configuration": f"{row['mode']}_source_normalized_inputs",
                "seed": 42,
                "pack": row["pack"],
                "direction": row["direction"],
                "model": row["model"],
                "variant": row["variant"],
                "mode": row["mode"],
                "balanced_accuracy": round(float(row["balanced_accuracy"]), 6),
                "macro_f1": round(float(row["macro_f1"]), 6),
                "per_class_recall": row["per_class_recall"],
                "delta_ba_vs_baseline": round(float(row["balanced_accuracy"]) - identity, 6),
                "separate_mode": "no",
                "n_seeds_in_configuration": 1,
                "status": "exploratory_seed42_not_selected",
                "notes": "Fixed source-derived clip of normalized signal rows; label-free inference-only screen; not selected.",
            }
        )

    _write(research / "experiment_comparison.csv", rows)

    # Compact context-level summary for experiment/configuration.
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["experiment"],
                row["configuration"],
                row["pack"],
                row["direction"],
                row["model"],
                row["variant"],
            )
        ].append(row)
    summary_rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        group = grouped[key]
        baselines = [float(item["delta_ba_vs_baseline"]) for item in group]
        summary_rows.append(
            {
                "experiment": key[0],
                "configuration": key[1],
                "pack": key[2],
                "direction": key[3],
                "model": key[4],
                "variant": key[5],
                "n_rows": len(group),
                "balanced_accuracy_mean": round(float(np.mean([float(item["balanced_accuracy"]) for item in group])), 6),
                "balanced_accuracy_min": round(float(np.min([float(item["balanced_accuracy"]) for item in group])), 6),
                "balanced_accuracy_max": round(float(np.max([float(item["balanced_accuracy"]) for item in group])), 6),
                "delta_ba_vs_baseline_mean": round(float(np.mean(baselines)), 6),
                "separate_mode": group[0]["separate_mode"],
                "status": group[0]["status"],
            }
        )
    _write(research / "experiment_comparison_context_summary.csv", summary_rows)
    print(json.dumps({"rows": len(rows), "summary_rows": len(summary_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
