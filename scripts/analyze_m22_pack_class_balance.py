from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A_to_B", "A"), ("B_to_A", "B"))
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
M13_OUT = ROOT / "artifacts/m13_nested_source_cv_20261224"
OUT = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic"
PACK_BALANCE_ALPHA = 0.5
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


spec = importlib.util.spec_from_file_location(
    "m13_m22_source_balance", ROOT / "scripts/run_m13_multipack_source_training.py"
)
m13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m13)

from src.torch_native.nested_source_cv import (  # noqa: E402
    NESTED_SOURCE_CV_PROTOCOL,
    build_nested_source_cv_plan,
)

batches, exclusions, protocol = m13.load_pooled_source()

fold_metrics = read_csv(M13_OUT / "source_cv/m13_source_cv_metrics.csv")
fold_ids = read_csv(M13_OUT / "source_cv/source_cv_fold_sample_ids.csv")
fold_meta = {}
for row in fold_metrics:
    fold_meta[row["fold_id"]] = (row["pack"], row["test_date"])
test_ids_by_direction_fold = defaultdict(set)
for row in fold_ids:
    if row["split"] == "OUTER_TEST":
        test_ids_by_direction_fold[(row["direction"], row["fold_id"])].add(row["sample_id"])

overall_rows = []
partition_rows = []
all_partitions = []
for direction, sensor in DIRECTIONS:
    data = m13.stack_batches([batches[(pack, sensor)] for pack in PACKS])
    sample_ids = data["sample_ids"]
    labels = [int(value) for value in data["labels"].tolist()]
    group_keys = data["group_keys"]

    total_counts = Counter()
    pack_totals = Counter()
    for (pack, _date), label in zip(group_keys, labels):
        total_counts[(pack, label)] += 1
        pack_totals[pack] += 1
    total_n = len(sample_ids)
    for pack in PACKS:
        for class_id, class_name in enumerate(CLASSES):
            overall_rows.append({
                "direction": direction,
                "sensor": sensor,
                "pack": pack,
                "class": class_name,
                "n_source_samples": total_counts[(pack, class_id)],
                "pack_source_n": pack_totals[pack],
                "direction_source_n": total_n,
                "pack_share_of_direction": pack_totals[pack] / total_n,
            })

    for fold_id, (held_pack, held_date) in sorted(fold_meta.items()):
        held_ids = test_ids_by_direction_fold[(direction, fold_id)]
        test_indices = tuple(i for i, sid in enumerate(sample_ids) if sid in held_ids)
        train_indices = tuple(i for i, sid in enumerate(sample_ids) if sid not in held_ids)
        if not test_indices:
            raise RuntimeError(f"No source outer TEST indices for {direction} {fold_id}.")
        expected_group = tuple(fold_meta[fold_id])
        actual_group_test = tuple(
            sample_ids[i] for i in range(len(sample_ids))
            if group_keys[i] == expected_group
        )
        if set(actual_group_test) != set(held_ids):
            raise RuntimeError(f"Source date group mismatch for {direction} {fold_id}.")

        plan = build_nested_source_cv_plan(
            sample_ids=sample_ids,
            labels=data["labels"],
            group_keys=group_keys,
            outer_train_indices=train_indices,
            outer_test_indices=test_indices,
            class_count=7,
            fold_count=3,
        )
        if not plan.uses_inner_cv or len(plan.folds) != 3:
            raise RuntimeError(
                f"Expected three inner source folds for {direction} {fold_id}: {plan.fallback_reason}"
            )

        partitions = [("OUTER_TRAIN", fold_id, train_indices)]
        partitions.extend(
            (f"INNER_{inner.fold_id.upper()}_TRAIN", fold_id, inner.train_indices)
            for inner in plan.folds
        )
        for partition_type, outer_fold, indices in partitions:
            counts = Counter((group_keys[i][0], labels[i]) for i in indices)
            missing_cells = [
                f"{pack}|{CLASSES[class_id]}"
                for pack in PACKS
                for class_id in range(7)
                if counts[(pack, class_id)] == 0
            ]
            n = len(indices)
            active_packs_by_class = {
                class_id: [pack for pack in PACKS if counts[(pack, class_id)] > 0]
                for class_id in range(7)
            }
            absent_classes = [
                CLASSES[class_id]
                for class_id, active in active_packs_by_class.items()
                if not active
            ]
            if absent_classes:
                raise RuntimeError(
                    f"Missing global classes in source TRAIN {direction} {outer_fold} "
                    f"{partition_type}: {absent_classes}"
                )
            active_pack_count_by_class = {
                class_id: len(active_packs_by_class[class_id]) for class_id in range(7)
            }
            # Source-only square-root Pack reweighting within each class.
            # Every class receives N/7 total mass; within a class, Pack cell
            # mass is proportional to sqrt(n_pack_class), avoiding the extreme
            # inverse-frequency emphasis of exact equal-cell weighting.
            class_denominators = {
                class_id: sum(
                    counts[(pack, class_id)] ** (1.0 - PACK_BALANCE_ALPHA)
                    for pack in PACKS if counts[(pack, class_id)] > 0
                )
                for class_id in range(7)
            }
            weights = [
                (n / len(CLASSES))
                * (counts[(group_keys[i][0], labels[i])] ** (-PACK_BALANCE_ALPHA))
                / class_denominators[labels[i]]
                for i in indices
            ]
            if abs(mean(weights) - 1.0) > 1e-10:
                raise RuntimeError("Source-train-only square-root Pack weights must have mean 1.")
            cell_weight_mass = {}
            for pack in PACKS:
                for class_id in range(7):
                    cell_weight_mass[(pack, class_id)] = (
                        (n / len(CLASSES))
                        * (counts[(pack, class_id)] ** (1.0 - PACK_BALANCE_ALPHA))
                        / class_denominators[class_id]
                        if counts[(pack, class_id)] > 0 else 0.0
                    )
            active_cell_masses = [value for value in cell_weight_mass.values() if value > 0]
            pack_masses = {
                pack: sum(cell_weight_mass[(pack, class_id)] for class_id in range(7))
                for pack in PACKS
            }
            active_pack_masses = [value for value in pack_masses.values() if value > 0]
            within_class_spreads = []
            class_total_mass = {}
            for class_id in range(7):
                cell_masses = [
                    cell_weight_mass[(pack, class_id)]
                    for pack in PACKS if cell_weight_mass[(pack, class_id)] > 0
                ]
                within_class_spreads.append(max(cell_masses) - min(cell_masses))
                class_total_mass[CLASSES[class_id]] = sum(cell_masses)
            expected_class_mass = n / len(CLASSES)
            if any(
                abs(value - expected_class_mass) > 1e-9
                for value in class_total_mass.values()
            ):
                raise RuntimeError(
                    f"Class weight mass is not equal to N/7 in {direction} "
                    f"{outer_fold} {partition_type}: {class_total_mass}"
                )
            row = {
                "direction": direction,
                "outer_fold_id": outer_fold,
                "heldout_pack": held_pack,
                "heldout_date": held_date,
                "partition_type": partition_type,
                "n_train": n,
                "min_pack_class_cell_n": min(value for value in counts.values() if value > 0),
                "max_pack_class_cell_n": max(counts.values()),
                "normalized_sample_weight_min": min(weights),
                "normalized_sample_weight_max": max(weights),
                "normalized_sample_weight_max_to_min": max(weights) / min(weights),
                "mean_normalized_sample_weight": mean(weights),
                "pack_weight_mass_active_min": min(active_pack_masses),
                "pack_weight_mass_active_max": max(active_pack_masses),
                "active_pack_count": len(active_pack_masses),
                "pack_class_cell_weight_mass_min": min(active_cell_masses),
                "pack_class_cell_weight_mass_max": max(active_cell_masses),
                "within_class_cell_mass_spread_max": max(within_class_spreads),
                "class_total_weight_mass_min": min(class_total_mass.values()),
                "class_total_weight_mass_max": max(class_total_mass.values()),
                "active_pack_count_min": min(active_pack_count_by_class.values()),
                "active_pack_count_max": max(active_pack_count_by_class.values()),
                "missing_pack_class_cells": len(missing_cells),
                "pack_balance_alpha": PACK_BALANCE_ALPHA,
            }
            partition_rows.append(row)
            all_partitions.append(row)

source_gate = json.loads(
    (ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/source_gate.json").read_text(
        encoding="utf-8"
    )
)
source_gate_checks = {
    "m20_source_gate_pass": source_gate.get("pass") is True,
    "m20_target_used_false": source_gate.get("target_used") is False,
}
input_paths = [
    ROOT / "scripts/run_m13_multipack_source_training.py",
    ROOT / "src/torch_native/nested_source_cv.py",
    ROOT / "reports/competition_transfer_7class/measurement_manifest.csv",
    ROOT / "reports/competition_transfer_7class/fold_assignments.csv",
    M13_OUT / "source_cv/nested_cv_plan.json",
    M13_OUT / "source_cv/source_cv_fold_sample_ids.csv",
    M13_OUT / "source_cv/m13_source_cv_metrics.csv",
    ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/m20_source_cv_metrics.csv",
    ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/source_gate.json",
]
input_hashes = {
    str(path.relative_to(ROOT)): sha256(path)
    for path in input_paths
}
summary = {
    "schema": "m22_source_only_pack_class_balance_precheck_v1",
    "tested_fixed_alpha": PACK_BALANCE_ALPHA,
    "date": "2026-12-25",
    "status": "diagnostic_only_no_training",
    "target_used": False,
    "target_features_or_labels_accessed": False,
    "nested_cv_protocol": NESTED_SOURCE_CV_PROTOCOL,
    "outer_train_partitions": 24,
    "inner_train_partitions": 72,
    "total_train_partitions_audited": len(all_partitions),
    "source_sample_counts": {
        direction: {
            "n": sum(
                row["n_source_samples"]
                for row in overall_rows if row["direction"] == direction
            )
        }
        for direction, _sensor in DIRECTIONS
    },
    "pack_source_shares": {
        direction: {
            pack: next(
                row["pack_share_of_direction"]
                for row in overall_rows
                if row["direction"] == direction and row["pack"] == pack
            )
            for pack in PACKS
        }
        for direction, _sensor in DIRECTIONS
    },
    "overall_source_pack_contribution_comparison": {},
    "partition_envelope": {
        "minimum_cell_count": min(row["min_pack_class_cell_n"] for row in all_partitions),
        "maximum_weight_ratio": max(row["normalized_sample_weight_max_to_min"] for row in all_partitions),
        "minimum_weight_ratio": min(row["normalized_sample_weight_max_to_min"] for row in all_partitions),
        "maximum_within_class_cell_mass_spread": max(
            row["within_class_cell_mass_spread_max"] for row in all_partitions
        ),
        "maximum_class_total_mass_spread": max(
            row["class_total_weight_mass_max"] - row["class_total_weight_mass_min"]
            for row in all_partitions
        ),
        "minimum_active_pack_count": min(row["active_pack_count_min"] for row in all_partitions),
        "missing_pack_class_cells": sum(row["missing_pack_class_cells"] for row in all_partitions),
        "partitions_with_missing_pack_class_cells": sum(
            row["missing_pack_class_cells"] > 0 for row in all_partitions
        ),
    },
    "source_gate_checks": source_gate_checks,
    "inputs_sha256": input_hashes,
}
for direction, _sensor in DIRECTIONS:
    counts = {
        (row["pack"], row["class"]): int(row["n_source_samples"])
        for row in overall_rows if row["direction"] == direction
    }
    direction_n = sum(counts.values())
    weighted_pack_mass = {pack: 0.0 for pack in PACKS}
    for class_name in CLASSES:
        denominator = sum(
            counts[(pack, class_name)] ** (1.0 - PACK_BALANCE_ALPHA)
            for pack in PACKS if counts[(pack, class_name)] > 0
        )
        if denominator <= 0:
            raise RuntimeError(f"No source samples for class {class_name} in {direction}.")
        for pack in PACKS:
            n_cell = counts[(pack, class_name)]
            if n_cell > 0:
                weighted_pack_mass[pack] += (
                    direction_n / len(CLASSES)
                ) * (n_cell ** (1.0 - PACK_BALANCE_ALPHA)) / denominator
    weighted_pack_share = {
        pack: weighted_pack_mass[pack] / direction_n for pack in PACKS
    }
    if abs(sum(weighted_pack_share.values()) - 1.0) > 1e-10:
        raise RuntimeError(f"Weighted Pack contributions do not sum to one for {direction}.")
    summary["overall_source_pack_contribution_comparison"][direction] = {
        "sample_share": summary["pack_source_shares"][direction],
        "alpha_0p5_weighted_share": weighted_pack_share,
    }

write_csv(OUT / "source_pack_class_counts.csv", overall_rows)
write_csv(OUT / "training_partition_weight_envelope.csv", partition_rows)
(OUT / "source_pack_class_balance_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, ensure_ascii=False))
