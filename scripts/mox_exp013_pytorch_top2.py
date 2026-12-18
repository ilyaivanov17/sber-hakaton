#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-013: source-only PyTorch MLP with fold-local top-2 channel selection."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Importing EXP-012 sets the deterministic cuBLAS workspace before torch loads.
import mox_exp012_pytorch as base


PHASES = (("cooling", 0, 17), ("heating", 18, 35))
CHANNEL_COUNT = 17
TOP_K = 2
MIN_VALID_POINTS = 3
MIN_CLASS_SAMPLES = 5
EPS = 1e-12
ACTIVE_FEATURES = 2 * (TOP_K + 1) * 100  # two signal rows plus one mask per phase


def select_top2_channels(
    source_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[dict[str, list[int]], list[dict[str, Any]]]:
    """Select two channels per phase using source-TRAIN labels only."""
    data = np.asarray(source_train, dtype=np.float32)
    labels = np.asarray(y_train, dtype=np.int64)
    if data.ndim != 3 or tuple(data.shape[1:]) != base.INPUT_SHAPE:
        raise ValueError(f"Expected source_train with shape (N,{base.INPUT_SHAPE}).")
    if len(data) != len(labels) or len(labels) == 0:
        raise ValueError("Source TRAIN features and labels must have matching non-zero length.")
    if not np.isfinite(data).all():
        raise ValueError("Source TRAIN features contain NaN or infinity.")
    if np.any((labels < 0) | (labels >= base.CLASS_COUNT)):
        raise ValueError("Source TRAIN labels are outside the six-class range.")

    selections: dict[str, list[int]] = {}
    audit_rows: list[dict[str, Any]] = []

    for phase, value_start, mask_row in PHASES:
        scored: list[tuple[int, float]] = []
        for channel_index in range(CHANNEL_COUNT):
            values_by_class: dict[int, list[float]] = {
                class_index: [] for class_index in range(base.CLASS_COUNT)
            }
            for sample_index, class_index in enumerate(labels.tolist()):
                valid_mask = data[sample_index, mask_row] > 0.5
                values = data[sample_index, value_start + channel_index, valid_mask]
                if values.size >= MIN_VALID_POINTS:
                    values_by_class[class_index].append(float(np.median(values)))

            if any(
                len(values_by_class[class_index]) < MIN_CLASS_SAMPLES
                for class_index in range(base.CLASS_COUNT)
            ):
                continue

            class_medians: list[float] = []
            within_iqrs: list[float] = []
            for class_index in range(base.CLASS_COUNT):
                class_values = np.asarray(values_by_class[class_index], dtype=np.float64)
                q25, q75 = np.quantile(class_values, [0.25, 0.75])
                class_medians.append(float(np.median(class_values)))
                within_iqrs.append(float(q75 - q25))

            within = float(np.median(within_iqrs))
            if not np.isfinite(within) or within <= EPS:
                continue
            score = (max(class_medians) - min(class_medians)) / within
            if np.isfinite(score):
                scored.append((channel_index, float(score)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        if len(scored) < TOP_K:
            raise ValueError(
                f"{phase}: only {len(scored)} channels have finite source-TRAIN scores; "
                f"at least {TOP_K} are required."
            )

        selections[phase] = [item[0] for item in scored[:TOP_K]]
        for rank, (channel_index, score) in enumerate(scored[:TOP_K], start=1):
            audit_rows.append({
                "phase": phase,
                "channel": f"R{channel_index + 1}",
                "channel_index_zero_based": channel_index,
                "train_selection_rank": rank,
                "train_between_within_score": score,
                "selection_scope": "source_sensor_labeled_TRAIN_only",
            })

    return selections, audit_rows


def apply_channel_selection(
    features: np.ndarray,
    selections: dict[str, list[int]],
) -> np.ndarray:
    """Keep selected source physical channels and both validity masks; zero other rows."""
    data = np.asarray(features, dtype=np.float32)
    if data.ndim != 3 or tuple(data.shape[1:]) != base.INPUT_SHAPE:
        raise ValueError(f"Expected features with shape (N,{base.INPUT_SHAPE}).")
    output = np.zeros_like(data)
    for phase, value_start, mask_row in PHASES:
        indices = selections.get(phase)
        if indices is None or len(indices) != TOP_K:
            raise ValueError(f"Exactly {TOP_K} selected channels are required for {phase}.")
        if len(set(indices)) != TOP_K or any(
            index < 0 or index >= CHANNEL_COUNT for index in indices
        ):
            raise ValueError(f"Invalid channel indices for {phase}: {indices}")
        for channel_index in indices:
            row = value_start + channel_index
            output[:, row, :] = data[:, row, :]
        output[:, mask_row, :] = data[:, mask_row, :]
    return np.ascontiguousarray(output, dtype=np.float32)


def _fallback_tuning(status: str, max_epochs: int) -> dict[str, Any]:
    return {
        "config": base.FALLBACK_CONFIG,
        "epochs": int(max_epochs),
        "status": status,
        "n_inner_folds": 0,
        "records": [],
        "history": [],
        "selection_audit": [],
        "mean_macro_recall": None,
    }


def inner_tune_top2(
    sample_ids: list[str],
    source_train_raw: np.ndarray,
    y_train: np.ndarray,
    class_order: list[str],
    device,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
) -> dict[str, Any]:
    """Tune dropout/epochs with channel selection re-fit inside each inner TRAIN."""
    splits, _ = base.date_group_splits(sample_ids)
    if not splits:
        return _fallback_tuning("fallback_fewer_than_two_train_dates", max_epochs)

    expected_classes = set(range(len(class_order)))
    for train_idx, valid_idx in splits:
        if set(y_train[train_idx].tolist()) != expected_classes:
            return _fallback_tuning("fallback_inner_train_missing_class", max_epochs)
        if set(y_train[valid_idx].tolist()) != expected_classes:
            return _fallback_tuning("fallback_inner_validation_missing_class", max_epochs)

    candidate_results: list[dict[str, Any]] = []
    tuning_records: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []
    all_audit: list[dict[str, Any]] = []

    try:
        for candidate_index, config in enumerate(base.CANDIDATE_CONFIGS):
            scores: list[float] = []
            best_epochs: list[int] = []
            for inner_index, (train_idx, valid_idx) in enumerate(splits):
                inner_train_raw = source_train_raw[train_idx]
                inner_valid_raw = source_train_raw[valid_idx]

                # The selector sees only this inner split's TRAIN labels/features.
                selections, audit = select_top2_channels(inner_train_raw, y_train[train_idx])
                inner_train_selected = apply_channel_selection(inner_train_raw, selections)
                inner_valid_selected = apply_channel_selection(inner_valid_raw, selections)

                means, scales = base.fit_normalizer(inner_train_selected)
                inner_train = base.apply_normalizer(inner_train_selected, means, scales)
                inner_valid = base.apply_normalizer(inner_valid_selected, means, scales)

                result = base.train_model(
                    inner_train,
                    y_train[train_idx],
                    config,
                    device,
                    seed + candidate_index * 10000 + inner_index * 100,
                    max_epochs,
                    patience,
                    batch_size,
                    x_valid=inner_valid,
                    y_valid=y_train[valid_idx],
                )
                score = float(result["best_validation_macro_recall"])
                scores.append(score)
                best_epochs.append(int(result["best_epoch"]))

                date_train = sorted({
                    base.measurement_date_from_id(sample_ids[int(i)])
                    for i in train_idx
                })
                date_valid = sorted({
                    base.measurement_date_from_id(sample_ids[int(i)])
                    for i in valid_idx
                })
                channel_names = {
                    phase: ";".join(f"R{i + 1}" for i in selections[phase])
                    for phase, _, _ in PHASES
                }
                tuning_records.append({
                    "candidate": config["name"],
                    "candidate_index": candidate_index,
                    "inner_fold": inner_index + 1,
                    "inner_train_dates": ";".join(date_train),
                    "inner_validation_dates": ";".join(date_valid),
                    "macro_recall": score,
                    "best_epoch": int(result["best_epoch"]),
                    "cooling_channels": channel_names["cooling"],
                    "heating_channels": channel_names["heating"],
                    "status": "ok",
                })
                for row in audit:
                    all_audit.append({
                        **row,
                        "candidate": config["name"],
                        "inner_fold": inner_index + 1,
                        "selection_scope": "inner_train_only",
                    })
                for item in result["history"]:
                    all_history.append({
                        "phase": "inner",
                        "candidate": config["name"],
                        "inner_fold": inner_index + 1,
                        **item,
                    })

            candidate_results.append({
                "config": config,
                "mean_macro_recall": float(np.mean(scores)),
                "median_best_epoch": int(np.median(best_epochs)),
            })
    except (ValueError, RuntimeError) as exc:
        fallback = _fallback_tuning(
            f"fallback_inner_channel_selection_failed:{type(exc).__name__}",
            max_epochs,
        )
        fallback["selection_audit"] = all_audit
        return fallback

    candidate_results.sort(key=lambda item: -item["mean_macro_recall"])
    best = candidate_results[0]
    return {
        "config": best["config"],
        "epochs": max(1, int(best["median_best_epoch"])),
        "status": "tuned_inner_date_grouped_cv_top2",
        "n_inner_folds": len(splits),
        "records": tuning_records,
        "history": all_history,
        "selection_audit": all_audit,
        "mean_macro_recall": best["mean_macro_recall"],
    }


def build_report(metrics: list[dict[str, Any]], errors: list[dict[str, Any]]) -> str:
    lines = [
        "# EXP-013 — PyTorch source-only top-2 channel selection",
        "",
        f"- Metric rows: **{len(metrics)}**",
        f"- Fold errors: **{len(errors)}**",
        "- Input: reconstructed local 36×100 features; 2 selected signal channels per phase plus one mask per phase.",
        "- Active feature count: **600** (out of the 3,600-position tensor; unused signal rows are zeroed).",
        "- Channel selector: class-median range divided by median within-class IQR.",
        "- Selection scope: source-sensor TRAIN only; re-fitted inside every inner TRAIN split.",
        "- Loss: same class-weighted cross entropy as EXP-012.",
        "- Outer TEST: inference and evaluation only; no target TRAIN measurements are loaded.",
        "",
        "## Balanced accuracy",
        "",
        "| Pack | Direction | Folds | Mean BA | SD BA |",
        "|---|---|---:|---:|---:|",
    ]
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in metrics:
        grouped[(str(row["pack"]), str(row["direction"]))].append(
            float(row["balanced_accuracy"])
        )
    for (pack, direction), values in sorted(grouped.items()):
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        lines.append(f"| {pack} | {direction} | {len(values)} | {mean:.4f} | {sd:.4f} |")
    if not grouped:
        lines.append("| — | — | 0 | — | — |")
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- Compare against EXP-012 on the exact same outer folds and directions.",
        "- A_to_B/B_to_A are transfer results; A_to_A/B_to_B are diagnostic controls.",
        "- Only 2–4 outer dates exist per Pack, so fold means are uncertain.",
        "- This remains exploratory until the reconstructed preprocessing is compared with the organizers' original notebook.",
        "- Do not upload predictions, raw data, feature caches, or checkpoints.",
        "",
    ]
    return "\n".join(lines)


def run_experiment(args: argparse.Namespace) -> int:
    feature_dir = Path(args.feature_dir).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {feature_dir}")

    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    class_names = list(config_data.get("classes", []))
    if len(class_names) != base.CLASS_COUNT:
        raise ValueError(f"Expected exactly {base.CLASS_COUNT} configured class names.")
    seed = int(args.seed if args.seed is not None else config_data.get("seed", 42))
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if base.torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not base.torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    device = base.torch.device(device_name)

    manifest_path = feature_dir / "feature_manifest.csv"
    manifest, folds = base.load_metadata(feature_dir, manifest_path, folds_path)
    fold_ids = sorted({row["fold_id"] for row in folds})
    if args.max_folds < 0:
        raise ValueError("--max-folds must be non-negative.")
    if args.max_folds:
        fold_ids = fold_ids[:args.max_folds]
    if not fold_ids:
        raise ValueError("No outer folds selected.")

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    feature_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_feature(sample_id: str, sensor: str) -> np.ndarray:
        key = (sample_id, sensor)
        if key not in feature_cache:
            relative = manifest[sample_id]["feature_file"]
            feature_cache[key] = base.load_feature_tensor(
                feature_dir, relative, sample_id, sensor
            )
        return feature_cache[key]

    for fold_number, fold_id in enumerate(fold_ids, start=1):
        fold_rows = [row for row in folds if row["fold_id"] == fold_id]
        current_pack = ""
        current_sensor = ""
        try:
            packs = sorted({row["pack"] for row in fold_rows})
            test_dates = sorted({
                row["test_date"] for row in fold_rows if row["split"] == "TEST"
            })
            if len(packs) != 1 or len(test_dates) != 1:
                raise ValueError(
                    f"Fold must contain one Pack and one TEST date; got {packs}/{test_dates}."
                )
            pack, test_date = packs[0], test_dates[0]
            current_pack = pack
            train_rows = [row for row in fold_rows if row["split"] == "TRAIN"]
            test_rows = [row for row in fold_rows if row["split"] == "TEST"]
            if not train_rows or not test_rows:
                raise ValueError("Outer fold has an empty TRAIN or TEST partition.")

            train_ids = [row["sample_id"] for row in train_rows]
            test_ids = [row["sample_id"] for row in test_rows]
            if len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
                raise ValueError("Duplicate sample IDs found within an outer partition.")
            if set(train_ids) & set(test_ids):
                raise ValueError("Outer TRAIN/TEST sample overlap.")
            if any(base.measurement_date_from_id(item) == test_date for item in train_ids):
                raise ValueError("Outer TEST acquisition date appears in TRAIN.")

            class_order = [f"{pack}::{name}" for name in class_names]
            y_train_text = [row["class_label"] for row in train_rows]
            y_test_text = [row["class_label"] for row in test_rows]
            if set(y_train_text) != set(class_order) or set(y_test_text) != set(class_order):
                raise ValueError("Outer TRAIN and TEST must both contain all six Pack-scoped classes.")
            y_train = base.encode_labels(y_train_text, class_order)
            y_test = base.encode_labels(y_test_text, class_order)

            for source_sensor in ("A", "B"):
                current_sensor = source_sensor
                source_index = base.SENSOR_INDEX[source_sensor]
                target_sensor = "B" if source_sensor == "A" else "A"

                # Source TRAIN contains only one sensor. The opposite sensor is loaded only for TEST.
                source_train_raw = np.stack([
                    get_feature(sample_id, source_sensor) for sample_id in train_ids
                ]).astype(np.float32)
                source_test_raw = np.stack([
                    get_feature(sample_id, source_sensor) for sample_id in test_ids
                ]).astype(np.float32)
                target_test_raw = np.stack([
                    get_feature(sample_id, target_sensor) for sample_id in test_ids
                ]).astype(np.float32)

                tuning = inner_tune_top2(
                    train_ids,
                    source_train_raw,
                    y_train,
                    class_order,
                    device,
                    seed + fold_number * 1000 + source_index * 100,
                    args.max_epochs,
                    args.patience,
                    args.batch_size,
                )
                tuning_rows.extend([
                    {
                        "pack": pack,
                        "fold_id": fold_id,
                        "source_sensor": source_sensor,
                        "variant": "train_top2",
                        **record,
                    }
                    for record in tuning["records"]
                ])
                for row in tuning["selection_audit"]:
                    selection_rows.append({
                        "pack": pack,
                        "fold_id": fold_id,
                        "source_sensor": source_sensor,
                        "candidate": row.get("candidate", ""),
                        "inner_fold": row.get("inner_fold", ""),
                        **row,
                    })
                for item in tuning["history"]:
                    history_rows.append({
                        "pack": pack,
                        "fold_id": fold_id,
                        "source_sensor": source_sensor,
                        "variant": "train_top2",
                        **item,
                    })

                # Final selector is fitted once on the complete outer source TRAIN.
                selections, outer_audit = select_top2_channels(source_train_raw, y_train)
                for row in outer_audit:
                    selection_rows.append({
                        "pack": pack,
                        "fold_id": fold_id,
                        "source_sensor": source_sensor,
                        "candidate": "outer_train_final",
                        "inner_fold": "",
                        **row,
                        "selection_scope": "outer_source_train_only",
                    })

                source_train_selected = apply_channel_selection(source_train_raw, selections)
                source_test_selected = apply_channel_selection(source_test_raw, selections)
                target_test_selected = apply_channel_selection(target_test_raw, selections)

                means, scales = base.fit_normalizer(source_train_selected)
                source_train = base.apply_normalizer(source_train_selected, means, scales)
                source_test = base.apply_normalizer(source_test_selected, means, scales)
                target_test = base.apply_normalizer(target_test_selected, means, scales)

                final = base.train_model(
                    source_train,
                    y_train,
                    tuning["config"],
                    device,
                    seed + fold_number * 1000 + source_index * 100 + 90000,
                    args.max_epochs,
                    args.patience,
                    args.batch_size,
                    fixed_epochs=int(tuning["epochs"]),
                )
                for item in final["history"]:
                    history_rows.append({
                        "pack": pack,
                        "fold_id": fold_id,
                        "source_sensor": source_sensor,
                        "variant": "train_top2",
                        "phase": "outer_fit",
                        "candidate": tuning["config"]["name"],
                        "inner_fold": "",
                        **item,
                    })

                for evaluated_sensor, evaluated_features in (
                    (target_sensor, target_test),
                    (source_sensor, source_test),
                ):
                    y_pred = base.predict_indices(final["model"], evaluated_features, device)
                    metric, confusion = base.make_metric_row(
                        pack,
                        fold_id,
                        test_date,
                        source_sensor,
                        evaluated_sensor,
                        y_test,
                        y_pred,
                        len(train_ids),
                        final["best_epoch"],
                        tuning,
                        class_order,
                    )
                    metric["variant"] = "train_top2"
                    metric["model"] = "MLP_128_64_masked_top2"
                    metric["n_features"] = ACTIVE_FEATURES
                    metric["seed"] = seed
                    metric["device"] = str(device)
                    metric["normalization_scope"] = "source_train_valid_points_only"
                    metrics_rows.append(metric)

                    for cell in confusion:
                        confusion_rows.append({**cell, "variant": "train_top2"})
                    direction = f"{source_sensor}_to_{evaluated_sensor}"
                    for sample_id, true_index, pred_index in zip(test_ids, y_test, y_pred):
                        prediction_rows.append({
                            "pack": pack,
                            "fold_id": fold_id,
                            "direction": direction,
                            "variant": "train_top2",
                            "sample_id": sample_id,
                            "true_label": class_order[int(true_index)],
                            "predicted_label": class_order[int(pred_index)],
                        })

                print(
                    f"[{fold_number}/{len(fold_ids)}] {fold_id} {source_sensor}: "
                    f"variant=train_top2 config={tuning['config']['name']} "
                    f"epochs={final['best_epoch']} inner={tuning['status']} "
                    f"cooling={';'.join('R' + str(i + 1) for i in selections['cooling'])} "
                    f"heating={';'.join('R' + str(i + 1) for i in selections['heating'])} "
                    f"device={device}",
                    flush=True,
                )
            if device.type == "cuda":
                base.torch.cuda.empty_cache()
        except Exception as exc:
            error_rows.append({
                "fold_id": fold_id,
                "pack": current_pack,
                "source_sensor": current_sensor,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(
                f"ERROR {fold_id}/{current_sensor}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    metrics_fields = [
        "pack", "fold_id", "test_date", "direction", "source_sensor", "target_sensor",
        "variant", "model", "n_train", "n_test", "n_features", "balanced_accuracy",
        "precision_macro", "recall_macro", "best_epoch", "inner_folds", "tuning_status",
        "selected_config", "seed", "device", "normalization_scope",
    ]
    confusion_fields = [
        "pack", "fold_id", "direction", "true_label", "predicted_label", "count", "variant"
    ]
    prediction_fields = [
        "pack", "fold_id", "direction", "variant", "sample_id", "true_label", "predicted_label"
    ]
    tuning_fields = [
        "pack", "fold_id", "source_sensor", "variant", "candidate", "candidate_index",
        "inner_fold", "inner_train_dates", "inner_validation_dates", "macro_recall",
        "best_epoch", "cooling_channels", "heating_channels", "status",
    ]
    selection_fields = [
        "pack", "fold_id", "source_sensor", "candidate", "inner_fold", "phase",
        "channel", "channel_index_zero_based", "train_selection_rank",
        "train_between_within_score", "selection_scope",
    ]
    history_fields = [
        "pack", "fold_id", "source_sensor", "variant", "phase", "candidate",
        "inner_fold", "epoch", "train_loss", "validation_macro_recall",
    ]
    error_fields = ["fold_id", "pack", "source_sensor", "error"]

    base.write_csv(out_dir / "metrics_by_fold.csv", metrics_rows, metrics_fields)
    base.write_csv(out_dir / "confusion_matrix.csv", confusion_rows, confusion_fields)
    base.write_csv(out_dir / "predictions.csv", prediction_rows, prediction_fields)
    base.write_csv(out_dir / "tuning_by_fold.csv", tuning_rows, tuning_fields)
    base.write_csv(out_dir / "selected_channels_by_fold.csv", selection_rows, selection_fields)
    base.write_csv(out_dir / "training_history.csv", history_rows, history_fields)
    base.write_csv(out_dir / "fold_errors.csv", error_rows, error_fields)

    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in metrics_rows:
        grouped[(str(row["pack"]), str(row["direction"]))].append(
            float(row["balanced_accuracy"])
        )
    summary_rows = []
    for (pack, direction), values in sorted(grouped.items()):
        summary_rows.append({
            "pack": pack,
            "direction": direction,
            "folds": len(values),
            "mean_balanced_accuracy": float(np.mean(values)),
            "sd_balanced_accuracy": (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            ),
        })
    base.write_csv(
        out_dir / "metrics_summary.csv",
        summary_rows,
        ["pack", "direction", "folds", "mean_balanced_accuracy", "sd_balanced_accuracy"],
    )

    metadata = {
        "experiment": "EXP-013",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(base.torch.__version__),
        "numpy_version": np.__version__,
        "device": str(device),
        "gpu_name": (
            base.torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "seed": seed,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "architecture": "3600->128->64->6/GELU; top-2 signal rows per phase and masks active",
        "active_feature_count": ACTIVE_FEATURES,
        "top_k_per_phase": TOP_K,
        "selection_score": "range_of_class_medians / median_within_class_IQR",
        "selection_min_valid_points": MIN_VALID_POINTS,
        "selection_min_samples_per_class": MIN_CLASS_SAMPLES,
        "selection_scope": "source_sensor_labeled_TRAIN_only; re-fit within every inner TRAIN",
        "source_only": True,
        "folds_selected": fold_ids,
        "folds_completed": sorted({row["fold_id"] for row in metrics_rows}),
        "metric_rows": len(metrics_rows),
        "fold_error_count": len(error_rows),
        "feature_manifest_entries": len(manifest),
        "fold_assignment_rows": len(folds),
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        build_report(metrics_rows, error_rows), encoding="utf-8"
    )
    print(
        f"Finished: metric_rows={len(metrics_rows)}, fold_errors={len(error_rows)}, "
        f"outputs={out_dir}",
        flush=True,
    )
    return 0 if not error_rows else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run EXP-013 source-only PyTorch MLP with fold-local top-2 channels."
    )
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--out", default="reports/exp013_pytorch_source_top2")
    parser.add_argument("--max-folds", type=int, default=0, help="Smoke-test limit; 0 runs all folds.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("--max-epochs, --patience, and --batch-size must be positive.")
    try:
        return run_experiment(args)
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
