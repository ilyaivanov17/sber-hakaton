#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M9.1 read-only temporal independence / evaluation protocol review.

Uses existing split-ID artifacts, manifests and M9 Priority-1 outputs only.
No raw scan, no duplicate scan, no training, no changes to M0-M8.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports/m9_confounders_20261221"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEEDS = (42, 43, 44)
REPEATS = (0, 1, 2)
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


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


def main():
    manifest = {r["sample_id"]: r for r in read_csv(REPO / "reports/competition_transfer_7class/measurement_manifest.csv")}
    feature_ids = {
        pack: [r["sample_id"] for r in read_csv(REPO / f"data/processed/pt004_7class_{pack}_20261220/feature_manifest.csv")]
        for pack in PACKS
    }
    dates = {pack: [manifest[s]["measurement_date"] for s in ids] for pack, ids in feature_ids.items()}
    # M7 split file (contains checkpoint_seed, repeat, pool/eval).
    m7_rows = read_csv(REPO / "reports/m7_representation_20261221/transfer_all/m7_transfer_calibration_eval_ids.csv")
    splits = defaultdict(lambda: {"pool": set(), "eval": set()})
    for row in m7_rows:
        splits[(row["pack"], row["direction"], int(row["checkpoint_seed"]), int(row["repeat"]))][
            "pool" if row["split"] == "calibration_pool" else "eval"
        ].add(row["sample_id"])
    # Verify M6 split files carry the same pool/eval sets for shared contexts.
    m6_checks = []
    m6_files = [
        REPO / "reports/m6_supervised_fewshot_20261221/m6_mlp_pack24_seed42/m6_calibration_eval_ids.csv",
        REPO / "reports/m6_supervised_fewshot_20261221/m6_mlp_pack13_seed42/m6_calibration_eval_ids.csv",
        REPO / "reports/m6_supervised_fewshot_20261221/m6_mlp_all_seed43_44_headproto/m6_calibration_eval_ids.csv",
    ]
    m6_sets = defaultdict(lambda: {"pool": set(), "eval": set()})
    for path in m6_files:
        for row in read_csv(path):
            m6_sets[(row["pack"], row["direction"], int(row["checkpoint_seed"]), int(row["repeat"]))][
                "pool" if row["split"] == "calibration_pool" else "eval"
            ].add(row["sample_id"])
    for key in sorted(set(splits) & set(m6_sets)):
        m6_checks.append({
            "pack": key[0], "direction": key[1], "seed": key[2], "repeat": key[3],
            "pool_same": splits[key]["pool"] == m6_sets[key]["pool"],
            "eval_same": splits[key]["eval"] == m6_sets[key]["eval"],
        })
    # M6/M7 split review: pool plus actual K=3 and K=5 calibration subsets.
    split_rows = []
    for pack in PACKS:
        label_by_id = {s: manifest[s]["class_label"].split("::", 1)[1] for s in feature_ids[pack]}
        date_by_id = {s: manifest[s]["measurement_date"] for s in feature_ids[pack]}
        for direction in DIRECTIONS:
            for seed in SEEDS:
                for repeat in REPEATS:
                    pool = splits[(pack, direction, seed, repeat)]["pool"]
                    ev = splits[(pack, direction, seed, repeat)]["eval"]
                    pool_ordered = [s for c in CLASSES for s in sorted(pool) if label_by_id[s] == c]  # order-insensitive for counts
                    for k in (0, 3, 5):
                        cal = pool if k == 0 else set(
                            s for c in CLASSES for s in [x for x in sorted(pool) if label_by_id[x] == c][:k]
                        )
                        if k == 0:
                            cal = pool
                        cal_dates = {date_by_id[s] for s in cal}
                        ev_dates = {date_by_id[s] for s in ev}
                        split_rows.append({
                            "pack": pack, "direction": direction, "checkpoint_seed": seed,
                            "repeat": repeat, "k": k if k else "pool",
                            "n_calibration": len(cal), "n_evaluation": len(ev),
                            "n_unique_cal_dates": len(cal_dates), "n_unique_eval_dates": len(ev_dates),
                            "n_common_dates": len(cal_dates & ev_dates),
                            "repeated_dates": ";".join(sorted(cal_dates & ev_dates)),
                            "calibration_dates": ";".join(sorted(cal_dates)),
                            "evaluation_dates": ";".join(sorted(ev_dates)),
                            "sample_id_overlap_cal_eval": len(cal & ev),
                            "counterpart_overlap_cal_eval": len(cal & ev),
                            "source_train_eval_counterpart_overlap": len(ev & set(feature_ids[pack])),
                            "source_train_cal_counterpart_overlap": len(cal & set(feature_ids[pack])),
                        })
    write_csv(OUT / "m6_m7_split_review.csv", split_rows)
    # Aggregate per Pack/direction over seeds/repeats.
    agg = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            for k in ("pool", 3, 5):
                rows = [r for r in split_rows if r["pack"] == pack and r["direction"] == direction and str(r["k"]) == str(k)]
                agg.append({
                    "pack": pack, "direction": direction, "k": k,
                    "n_splits": len(rows),
                    "n_calibration": sorted(set(r["n_calibration"] for r in rows)),
                    "n_evaluation": sorted(set(r["n_evaluation"] for r in rows)),
                    "common_dates": sorted(set(r["n_common_dates"] for r in rows)),
                    "unique_cal_dates": sorted(set(r["n_unique_cal_dates"] for r in rows)),
                    "unique_eval_dates": sorted(set(r["n_unique_eval_dates"] for r in rows)),
                    "sample_overlap": sorted(set(r["sample_id_overlap_cal_eval"] for r in rows)),
                    "counterpart_overlap": sorted(set(r["counterpart_overlap_cal_eval"] for r in rows)),
                    "repeated_dates": ";".join(sorted(set(r["repeated_dates"] for r in rows))),
                })
    write_csv(OUT / "m6_m7_split_summary.csv", agg)

    # M0 counterpart protocol.
    m0_rows = []
    for pack in PACKS:
        ids = feature_ids[pack]
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            m0_rows.append({
                "pack": pack, "direction": direction, "source_sensor": source_sensor,
                "target_sensor": target_sensor, "n_pairs": len(ids),
                "n_source_train": len(ids), "n_target_eval": len(ids),
                "source_train_target_eval_counterpart_overlap": len(ids),
                "counterpart_overlap_fraction": 1.0,
                "pair_id_model_input": False,
                "target_labels_used_in_fit": False,
                "note": "paired Q3 protocol: target test IDs are synchronized with source train IDs; pair ID is evaluator/alignment key only.",
            })
    write_csv(OUT / "m0_protocol_review.csv", m0_rows)

    # Proposed temporal holdout design (date-grouped; no training performed).
    design = []
    for pack in PACKS:
        own = [manifest[s] for s in feature_ids[pack]]
        all_dates = sorted({row["measurement_date"] for row in own})
        for direction in DIRECTIONS:
            for eval_date in all_dates:
                for split_type, cal_dates in (
                    ("LODO", [d for d in all_dates if d != eval_date]),
                    ("forward", [d for d in all_dates if d < eval_date]),
                ):
                    if not cal_dates:
                        continue
                    train_ids = [m["sample_id"] for m in own if m["measurement_date"] in cal_dates]
                    eval_ids = [m["sample_id"] for m in own if m["measurement_date"] == eval_date]
                    class_counts = Counter(m["class_label"].split("::", 1)[1] for m in own if m["measurement_date"] in cal_dates)
                    min_class = min(class_counts.get(c, 0) for c in CLASSES)
                    design.append({
                        "pack": pack, "direction": direction, "split_type": split_type,
                        "eval_date": eval_date, "calibration_source_dates": ";".join(cal_dates),
                        "n_source_train_pairs": len(train_ids), "n_evaluation": len(eval_ids),
                        "min_calibration_class_count": min_class,
                        "k5_feasible": bool(min_class >= 5),
                        "k3_feasible": bool(min_class >= 3),
                        "sample_id_overlap": len(set(train_ids) & set(eval_ids)),
                        "eval_date_in_source_train": False,
                    })
    write_csv(OUT / "temporal_holdout_design.csv", design)

    # Priority-1 fold-level statistics (read existing audit output; no re-fit).
    pred_fold = read_csv(OUT / "predictability_by_fold.csv")
    stat_rows = []
    for feature_set in ("date", "order", "batch_session", "metadata_all", "temperature", "baseline", "baseline_temperature", "all_confounders"):
        rows = [r for r in pred_fold if r["feature_set"] == feature_set]
        vals = np.array([float(r["balanced_accuracy"]) for r in rows])
        n = len(vals)
        mean = float(vals.mean()); sd = float(vals.std(ddof=1)) if n > 1 else 0.0
        stat_rows.append({
            "feature_set": feature_set, "n_folds": n, "mean_fold_BA": round(mean, 6),
            "sd_fold_BA": round(sd, 6),
            "ci95_low_normal": round(mean - 1.96 * sd / np.sqrt(n), 6) if n > 1 else None,
            "ci95_high_normal": round(mean + 1.96 * sd / np.sqrt(n), 6) if n > 1 else None,
            "chance": round(1 / 7, 6), "folds_above_chance": int((vals > 1 / 7 + 1e-12).sum()),
            "min_fold_BA": round(float(vals.min()), 6), "max_fold_BA": round(float(vals.max()), 6),
        })
    write_csv(OUT / "priority1_fold_statistics.csv", stat_rows)
    # Per Pack/sensor all-confounders fold distribution and max deviations.
    ctx_rows = []
    for pack in PACKS:
        for sensor in ("A", "B"):
            rows = [r for r in pred_fold if r["pack"] == pack and r["sensor"] == sensor and r["feature_set"] == "all_confounders"]
            vals = np.array([float(r["balanced_accuracy"]) for r in rows])
            ctx_rows.append({
                "pack": pack, "sensor": sensor, "n_folds": len(vals),
                "fold_values": ";".join(f"{v:.4f}" for v in vals),
                "mean_fold_BA": round(float(vals.mean()), 6),
                "sd_fold_BA": round(float(vals.std(ddof=1)), 6) if len(vals) > 1 else 0.0,
                "max_minus_chance": round(float(vals.max() - 1 / 7), 6),
            })
    write_csv(OUT / "priority1_context_folds.csv", ctx_rows)
    summary = {
        "split_groups": len(splits),
        "m6_split_files_checked": len(m6_checks),
        "m6_m7_split_mismatches": [r for r in m6_checks if not (r["pool_same"] and r["eval_same"])],
        "m6_m7_k": {"pool": 35, "K5": 35, "K3": 21},
        "m0_counterpart_overlap_fraction": 1.0,
        "temporal_design_rows": len(design),
        "lodo_rows": sum(1 for r in design if r["split_type"] == "LODO"),
        "forward_rows": sum(1 for r in design if r["split_type"] == "forward"),
        "forward_k5_feasible": sum(1 for r in design if r["split_type"] == "forward" and r["k5_feasible"]),
    }
    (OUT / "temporal_protocol_metadata.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
