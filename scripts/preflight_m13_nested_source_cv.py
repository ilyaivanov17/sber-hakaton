#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Preflight the full M13 nested Source CV without training or target-label access."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.torch_native.nested_source_cv import (  # noqa: E402
    FIXED_EPOCH_FALLBACK,
    INNER_FOLD_COUNT,
    NESTED_SOURCE_CV_PROTOCOL,
    build_nested_source_cv_plan,
)
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402


def load_runner():
    path = ROOT / "scripts/run_m13_multipack_source_training.py"
    spec = importlib.util.spec_from_file_location("m13_nested_preflight_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import M13 runner: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} file is missing: {path}")


def main() -> int:
    m13 = load_runner()
    required_files = {
        "measurement_manifest": m13.MANIFEST_PATH,
        "outer_fold_assignments": m13.FOLD_PATH,
        "M13_config": m13.M13_CONFIG_PATH,
        "P5_evaluation_IDs": m13.P5_EVAL_IDS,
        "P5_baseline_metrics": m13.P5_METRICS,
        "P5_baseline_predictions": m13.P5_PREDICTIONS,
        "P5_source_CV_summary": m13.P5_SOURCE_CV,
    }
    for label, path in required_files.items():
        require_file(path, label)

    if m13.OUT.exists():
        raise FileExistsError(
            "The intended M13 output directory already exists; preserve it and choose "
            f"a new --out path for the full run: {m13.OUT}"
        )

    config = json.loads(m13.M13_CONFIG_PATH.read_text(encoding="utf-8"))
    training = config["training"]
    seeds = tuple(int(value) for value in training["seeds"])
    if seeds != tuple(m13.SEEDS):
        raise RuntimeError(f"M13 config seeds {seeds} do not match runner seeds {m13.SEEDS}.")
    if int(training["max_epochs"]) != FIXED_EPOCH_FALLBACK:
        raise RuntimeError(
            "M13 config max_epochs must equal the predeclared 30-epoch nested fallback."
        )

    # This function reads source-only sensor batches and source labels selected
    # by the source TRAIN plan. It does not open target feature tensors or labels.
    batches, exclusions, _protocol = m13.load_pooled_source()
    pooled = {}
    for direction, (source_sensor, _target_sensor) in zip(
        ("A_to_B", "B_to_A"), m13.DIRECTIONS
    ):
        pooled[direction] = m13.stack_batches(
            [batches[(pack, source_sensor)] for pack in m13.PACKS]
        )

    fold_rows = m13.read_csv(m13.FOLD_PATH)
    folds = sorted({row["fold_id"] for row in fold_rows})
    if len(folds) != 12:
        raise RuntimeError(f"Expected 12 outer Pack/date folds, found {len(folds)}.")

    fold_meta = {}
    test_ids_by_fold = {}
    for fold in folds:
        rows = [row for row in fold_rows if row["fold_id"] == fold]
        if not rows:
            raise RuntimeError(f"Empty fold assignment: {fold}")
        meta = (rows[0]["pack"], rows[0]["test_date"])
        if any((row["pack"], row["test_date"]) != meta for row in rows):
            raise RuntimeError(f"Inconsistent Pack/date metadata in fold {fold}.")
        fold_meta[fold] = meta
        test_ids = [row["sample_id"] for row in rows if row["split"] == "TEST"]
        if len(test_ids) != len(set(test_ids)):
            raise RuntimeError(f"Duplicate TEST IDs in fold assignment {fold}.")
        test_ids_by_fold[fold] = set(test_ids)
        if not test_ids:
            raise RuntimeError(f"Fold {fold} has no TEST IDs.")

    plan_rows = []
    total_source_rows = {}
    for direction, data in pooled.items():
        sample_ids = data["sample_ids"]
        if len(sample_ids) != len(set(sample_ids)):
            raise RuntimeError(f"{direction}: duplicate source sample IDs after pooling.")
        labels = data["labels"]
        group_keys = data["group_keys"]
        if len(sample_ids) != len(group_keys) or len(sample_ids) != int(labels.numel()):
            raise RuntimeError(f"{direction}: pooled source tensor/metadata alignment failure.")
        total_source_rows[direction] = len(sample_ids)
        sample_id_set = set(sample_ids)
        if sorted(set(int(value) for value in labels.tolist())) != list(range(len(CLASS_NAMES))):
            raise RuntimeError(f"{direction}: pooled source does not contain all seven classes.")

        for fold in folds:
            pack, test_date = fold_meta[fold]
            expected_test_indices = tuple(
                index for index, key in enumerate(group_keys)
                if key == (pack, test_date)
            )
            outer_train_indices = tuple(
                index for index, key in enumerate(group_keys)
                if key != (pack, test_date)
            )
            expected_test_ids = {sample_ids[index] for index in expected_test_indices}
            assigned_test_ids = test_ids_by_fold[fold] & sample_id_set
            if assigned_test_ids != expected_test_ids:
                raise RuntimeError(
                    f"{direction} {fold}: fold assignment/source IDs mismatch; "
                    f"assigned={len(assigned_test_ids)}, group={len(expected_test_ids)}."
                )
            test_classes = {
                int(labels[index]) for index in expected_test_indices
            }
            if test_classes != set(range(len(CLASS_NAMES))):
                missing = sorted(set(range(len(CLASS_NAMES))) - test_classes)
                raise RuntimeError(
                    f"{direction} {fold}: outer TEST is missing classes {missing}; "
                    "full M13 runner would not produce the required 72-row matrix."
                )

            plan = build_nested_source_cv_plan(
                sample_ids=sample_ids,
                labels=labels,
                group_keys=group_keys,
                outer_train_indices=outer_train_indices,
                outer_test_indices=expected_test_indices,
                class_count=len(CLASS_NAMES),
                fold_count=INNER_FOLD_COUNT,
            )
            plan_rows.append({
                "direction": direction,
                "fold_id": fold,
                "pack": pack,
                "test_date": test_date,
                "n_outer_train": len(outer_train_indices),
                "n_outer_test": len(expected_test_indices),
                "outer_test_classes": len(test_classes),
                "candidate_inner_groups": plan.candidate_group_count,
                "inner_cv_status": (
                    "nested_inner_cv" if plan.uses_inner_cv
                    else "fixed_epoch_fallback"
                ),
                "inner_folds": len(plan.folds),
                "fallback_reason": plan.fallback_reason,
            })

    expected_metric_rows = len(folds) * 2 * len(seeds)
    if len(plan_rows) != len(folds) * 2:
        raise RuntimeError(f"Expected 24 direction/fold plans, found {len(plan_rows)}.")

    eval_ids = m13.read_eval_ids_only(m13.P5_EVAL_IDS)
    eval_keys = {
        (row["pack"], row["direction"], row["sample_id"])
        for row in eval_ids
    }
    if len(eval_ids) != 5154 or len(eval_keys) != len(eval_ids):
        raise RuntimeError(
            f"Expected 5,154 unique P5 evaluation IDs; found rows={len(eval_ids)}, "
            f"unique_keys={len(eval_keys)}."
        )

    report = {
        "status": "PREFLIGHT_PASS",
        "protocol_version": NESTED_SOURCE_CV_PROTOCOL,
        "run_mode": "full",
        "training_started": False,
        "target_features_loaded": False,
        "target_labels_read": False,
        "outer_fold_count": len(folds),
        "direction_fold_plan_count": len(plan_rows),
        "seeds": list(seeds),
        "expected_outer_metric_rows": expected_metric_rows,
        "inner_fold_count": INNER_FOLD_COUNT,
        "fixed_epoch_fallback": FIXED_EPOCH_FALLBACK,
        "pooled_source_rows_by_direction": total_source_rows,
        "source_exclusions": exclusions,
        "P5_eval_id_rows": len(eval_ids),
        "M13_output_directory_available": str(m13.OUT),
        "inner_plan_status_counts": {
            status: sum(1 for row in plan_rows if row["inner_cv_status"] == status)
            for status in ("nested_inner_cv", "fixed_epoch_fallback")
        },
        "plans": plan_rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
