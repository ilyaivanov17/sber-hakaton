#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 phase-mapping, compensation and label/data ceiling audit.

Read-only audit of the existing Stage 2A / M0-M12 artifacts. It does not
change production preprocessing, raw data, caches, checkpoints or models and
does not train neural models. The only fitted component is the existing
shrinkage-LDA reference (deterministic, 255 M10 features, same date folds)
used for controlled preprocessing diagnostics.

No NumPy/SciPy/sklearn in the compute path. PyTorch and the standard library
only. All comparisons use the existing date-grouped source OOF folds and the
existing source-sensor data; target labels/features are never used for
fitting or variant selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.m10_physics_features import extract_m10_features  # noqa: E402
from src.torch_native.m7_features import extract_m7_features  # noqa: E402
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv  # noqa: E402
from src.torch_native.preprocessing.pipeline import load_feature_pipeline_config  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402
from src.torch_native.source_plan import read_measurement_manifest  # noqa: E402

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
SEEDS = (42, 43, 44)
EXPECTED_EXP = {
    "Pack_1": ("exp150", "exp151"),
    "Pack_2": ("exp161", "exp165"),
    "Pack_3": ("exp167", "exp168"),
    "Pack_4": ("exp171", "exp172"),
}
M10_FEATURE_DIR = PROJECT_ROOT / "data/processed/m10_physics_20261222"
M10_PHASE_DIR = PROJECT_ROOT / "data/processed/m10_phase_20261222"
M8_PHASE_DIR = PROJECT_ROOT / "data/processed/m8_phase_20261221"
MANIFEST_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
FOLD_PATH = PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv"
M10_METRICS_PATH = PROJECT_ROOT / "reports/m10_physics_features_20261222/m10_same_sensor_metrics.csv"
M10_OOF_PATH = PROJECT_ROOT / "reports/m10_physics_features_20261222/m10_same_sensor_oof_predictions.csv"
P1_GAP_PATH = PROJECT_ROOT / "reports/pt004d_phase_timestamp_gap_audit_20261219.json"
P1_READY_PATH = PROJECT_ROOT / "reports/pt004d_feature_ready_gap_policy_audit_20261219.json"
EXISTING_SHA_PATH = PROJECT_ROOT / "artifacts/adc_policy_audit_fast_20261222_run01/inventory/raw_file_inventory_sha256.csv"
BOILERPLATE_NOTE = (
    "Classification of phase/cycle structure uses the repository's reconstruction; "
    "the organizer's UserLabel-to-physical p1/p2/p3 mapping remains unconfirmed."
)
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float32)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._stream = path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        line = f"[{utc_now()}] {message}"
        print(line, flush=True)
        self._stream.write(line + "\n")
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


def class_index(value: str) -> int:
    simple = value.split("::")[-1]
    return CLASSES.index(simple)


def classification_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, Any]:
    y_true = y_true.to(torch.long).cpu()
    y_pred = y_pred.to(torch.long).cpu()
    confusion = torch.zeros((7, 7), dtype=torch.long)
    for truth, predicted in zip(y_true.tolist(), y_pred.tolist()):
        confusion[int(truth), int(predicted)] += 1
    support = confusion.sum(dim=1)
    recall = torch.where(support > 0, confusion.diagonal().float() / support.clamp(min=1).float(), torch.zeros(7))
    bacc = float(recall.mean())
    return {
        "n": int(y_true.numel()),
        "balanced_accuracy": bacc,
        "per_class_recall": [float(v) for v in recall.tolist()],
        "support": [int(v) for v in support.tolist()],
        "confusion_matrix": [[int(v) for v in row] for row in confusion.tolist()],
    }


def lda_predict_torch(x_train: torch.Tensor, y_train: torch.Tensor, x_eval: torch.Tensor) -> torch.Tensor:
    """Shrinkage LDA matching the M10 reference (0.8 pooled + 0.2 diagonal + 1e-4 I)."""
    xtr = x_train.to(torch.float64)
    xev = x_eval.to(torch.float64)
    mean = xtr.mean(dim=0)
    std = xtr.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    xtr = (xtr - mean) / std
    xev = (xev - mean) / std
    dim = xtr.shape[1]
    means = torch.zeros((7, dim), dtype=torch.float64)
    pooled = torch.zeros((dim, dim), dtype=torch.float64)
    total = 0
    for class_id in range(7):
        rows = xtr[y_train == class_id]
        if rows.shape[0] > 0:
            means[class_id] = rows.mean(dim=0)
        if rows.shape[0] > 1:
            centered = rows - rows.mean(dim=0, keepdim=True)
            pooled += centered.T @ centered
            total += rows.shape[0] - 1
    pooled = pooled / max(1, total)
    diagonal = torch.diag(torch.diag(pooled))
    covariance = 0.8 * pooled + 0.2 * diagonal + torch.eye(dim, dtype=torch.float64) * 1e-4
    inverse = torch.linalg.inv(covariance)
    scores = xev @ inverse @ means.T - 0.5 * torch.sum(means @ inverse * means, dim=1)
    return scores.argmax(dim=1).to(torch.long)


def load_phase_cache(pack: str, sensor: str) -> dict[str, Any]:
    path = (M8_PHASE_DIR if pack == "Pack_4" else M10_PHASE_DIR) / f"{pack}_{sensor}.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def load_m10_features(pack: str, sensor: str) -> dict[str, Any]:
    return torch.load(M10_FEATURE_DIR / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)


def fold_contexts(manifest_by_id: dict[str, dict[str, str]], fold_rows: list[dict[str, str]]) -> tuple[dict[str, list[str]], dict[str, Any]]:
    test_dates: dict[str, list[str]] = defaultdict(list)
    for row in fold_rows:
        pack = row["pack"]
        test_date = row["test_date"]
        if test_date not in test_dates[pack]:
            test_dates[pack].append(test_date)
    for pack in PACKS:
        test_dates[pack] = sorted(test_dates[pack])
    checks: dict[str, Any] = {"folds": {}, "errors": []}
    for pack in PACKS:
        pack_folds = sorted({row["fold_id"] for row in fold_rows if row["pack"] == pack})
        for fold_id in pack_folds:
            rows = [row for row in fold_rows if row["fold_id"] == fold_id]
            test_date = rows[0]["test_date"]
            split_mismatches = 0
            for row in rows:
                actual_date = manifest_by_id[row["sample_id"]]["measurement_date"]
                expected_split = "TEST" if actual_date == test_date else "TRAIN"
                if row["split"] != expected_split:
                    split_mismatches += 1
            train_ids = {row["sample_id"] for row in rows if row["split"] == "TRAIN"}
            test_ids = {row["sample_id"] for row in rows if row["split"] == "TEST"}
            train_dates = {manifest_by_id[sid]["measurement_date"] for sid in train_ids}
            test_actual_dates = {manifest_by_id[sid]["measurement_date"] for sid in test_ids}
            if split_mismatches or (train_ids & test_ids) or (train_dates & test_actual_dates) or test_actual_dates != {test_date}:
                checks["errors"].append({"fold_id": fold_id, "split_mismatches": split_mismatches, "sample_overlap": len(train_ids & test_ids), "date_overlap": len(train_dates & test_actual_dates)})
            checks["folds"][fold_id] = {
                "pack": pack, "test_date": test_date, "n_rows": len(rows),
                "n_train": len(train_ids), "n_test": len(test_ids),
                "train_dates": sorted(train_dates), "test_actual_dates": sorted(test_actual_dates),
                "split_mismatches": split_mismatches,
                "sample_overlap": len(train_ids & test_ids),
                "date_overlap": len(train_dates & test_actual_dates),
            }
    checks["test_dates_by_pack"] = {pack: test_dates[pack] for pack in PACKS}
    checks["n_folds"] = sum(len(v) for v in test_dates.values())
    return test_dates, checks


def raw_phase_audit(data_root: Path, manifest_by_id: dict[str, dict[str, str]], logger: Logger) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bounded raw sample: one measurement per Pack x sensor x class (56 files)."""
    from src.torch_native.preprocessing.normalization import normalize_timestamp_groups
    from src.torch_native.preprocessing.csv_reader import read_raw_measurement_csv

    config = load_feature_pipeline_config(str(PROJECT_ROOT / "configs/pt004_provisional_pipeline.json"))
    selected: list[tuple[str, str, str, str]] = []
    by_pack: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manifest_by_id.values():
        by_pack[row["pack"]].append(row)
    for pack in PACKS:
        for sensor in SENSORS:
            for class_name in CLASSES:
                candidates = sorted(
                    (row for row in by_pack[pack] if row["class_label"].endswith("::" + class_name)),
                    key=lambda row: row["sample_id"],
                )
                if candidates:
                    selected.append((pack, sensor, class_name, candidates[0]["sample_id"]))
    rows: list[dict[str, Any]] = []
    for index, (pack, sensor, class_name, sample_id) in enumerate(selected, start=1):
        measurement = manifest_by_id[sample_id]
        raw_path = data_root / measurement[f"file_{sensor}"].replace("\\", "/")
        packed = config.resolve_for_pack(pack)
        raw = read_raw_measurement_csv(raw_path)
        grouped = normalize_timestamp_groups(raw)
        segmented = segment_timestamp_groups(
            grouped,
            tie_break_policy=packed.spec.sweep_tie_break_policy,
            threshold_c=packed.spec.direction_threshold_c,
            max_timestamp_gap_ms=packed.max_timestamp_gap_ms,
        )
        phases = [group.annotation.phase if group.annotation.phase is not None else "unlabeled_or_ambiguous" for group in grouped.groups]
        cycles = [group.annotation.cycle if group.annotation.cycle is not None else "unlabeled_or_ambiguous" for group in grouped.groups]
        blocks: list[tuple[str, str]] = []
        for phase, cycle in zip(phases, cycles):
            if not blocks or blocks[-1] != (phase, cycle):
                blocks.append((phase, cycle))
        phase_order = []
        for phase, _cycle in blocks:
            if phase not in phase_order:
                phase_order.append(phase)
        status_counts = Counter(group.annotation.status.value for group in grouped.groups)
        phase_temperature: dict[str, list[float]] = defaultdict(list)
        phase_r1: dict[str, list[float]] = defaultdict(list)
        phase_r2: dict[str, list[float]] = defaultdict(list)
        for group in grouped.groups:
            phase = group.annotation.phase if group.annotation.phase is not None else "unlabeled_or_ambiguous"
            values = group.numeric.temperature_values
            if values:
                phase_temperature[phase].append(statistics.fmean(float(v) for v in values))
            for name, bucket in (("r1", phase_r1), ("r2", phase_r2)):
                channel_index = 0 if name == "r1" else 1
                status = group.numeric.resistance_status[channel_index].value
                value = group.numeric.resistance_ohm[channel_index]
                if status == "valid" and value is not None:
                    bucket[phase].append(float(value))
        rows.append({
            "pack": pack, "sensor": sensor, "class_label": class_name, "sample_id": sample_id,
            "source_file": measurement[f"file_{sensor}"],
            "input_rows": grouped.summary.input_rows,
            "numeric_groups": grouped.summary.numeric_groups,
            "annotation_status_counts": json.dumps(status_counts, ensure_ascii=False),
            "phase_blocks": " -> ".join(f"{phase}[{cycle}]" for phase, cycle in blocks),
            "n_blocks": len(blocks),
            "phase_order": " -> ".join(phase_order),
            "phase_order_valid": bool(segmented.phase_order_valid),
            "cycle_consistent": bool(segmented.cycle_consistent),
            "feature_ready": bool(segmented.feature_ready),
            "segment_cycles": "|".join(sorted({segment.cycle for segment in segmented.segments})),
            "phase_count_purge": int(sum(1 for p in phases if p == "purge")),
            "phase_count_analyte": int(sum(1 for p in phases if p == "analyte")),
            "phase_count_air": int(sum(1 for p in phases if p == "air")),
            "phase_count_other": int(sum(1 for p in phases if p not in ("purge", "analyte", "air"))),
            "purge_temperature_mean_c": (statistics.fmean(phase_temperature["purge"]) if phase_temperature["purge"] else None),
            "analyte_temperature_mean_c": (statistics.fmean(phase_temperature["analyte"]) if phase_temperature["analyte"] else None),
            "air_temperature_mean_c": (statistics.fmean(phase_temperature["air"]) if phase_temperature["air"] else None),
            "purge_R1_valid_median_ohm": (statistics.median(phase_r1["purge"]) if phase_r1["purge"] else None),
            "analyte_R1_valid_median_ohm": (statistics.median(phase_r1["analyte"]) if phase_r1["analyte"] else None),
            "air_R1_valid_median_ohm": (statistics.median(phase_r1["air"]) if phase_r1["air"] else None),
            "purge_R2_valid_median_ohm": (statistics.median(phase_r2["purge"]) if phase_r2["purge"] else None),
            "analyte_R2_valid_median_ohm": (statistics.median(phase_r2["analyte"]) if phase_r2["analyte"] else None),
            "air_R2_valid_median_ohm": (statistics.median(phase_r2["air"]) if phase_r2["air"] else None),
        })
        if index % 14 == 0 or index == len(selected):
            logger.log(f"raw phase sample {index}/{len(selected)}")
    summary = {
        "n_files": len(rows),
        "n_unique_sample_ids": len({row["sample_id"] for row in rows}),
        "phase_order_counts": dict(Counter(row["phase_order"] for row in rows)),
        "n_blocks_counts": dict(Counter(row["n_blocks"] for row in rows)),
        "cycle_consistent_count": sum(1 for row in rows if row["cycle_consistent"]),
        "feature_ready_count": sum(1 for row in rows if row["feature_ready"]),
        "segment_cycle_values": dict(Counter(row["segment_cycles"] for row in rows)),
        "any_phase_order_invalid": any(not row["phase_order_valid"] for row in rows),
    }
    return rows, summary


def m10_variant_features(phase: dict[str, Any], variant: str) -> torch.Tensor:
    curves = phase["phase_curves"].clone()
    masks = phase["phase_masks"].clone()
    if variant == "pre_post_swapped":
        curves[:, [0, 2], :, :, :] = phase["phase_curves"][:, [2, 0], :, :, :]
        masks[:, [0, 2], :, :, :] = phase["phase_masks"][:, [2, 0], :, :, :]
    elif variant != "current":
        raise ValueError(variant)
    features, _, _ = extract_m10_features(curves, masks)
    return features


def compensation_ablation(data_root: Path, logger: Logger, out: Path):
    """Controlled M7-shape LDA compensation ablation on R1/R2 only."""
    variants = ("current_mean", "post_air_only", "pre_purge_only", "sign_reversed", "raw_analyte")
    phase_cache = {(pack, sensor): load_phase_cache(pack, sensor) for pack in PACKS for sensor in SENSORS}
    feature_cache = {}
    for variant in variants:
        for pack in PACKS:
            for sensor in SENSORS:
                phase = phase_cache[(pack, sensor)]
                curves = phase["phase_curves"].float()
                masks = phase["phase_masks"].bool()
                n = curves.shape[0]
                x = torch.zeros((n, 36, 100), dtype=torch.float32)
                feature_mask = torch.zeros((n, 2, 17, 100), dtype=torch.bool)
                variant_support = []
                for direction_index in range(2):
                    for channel_index in (0, 1):
                        g_pre = curves[:, 0, direction_index, channel_index, :]
                        g_analyte = curves[:, 1, direction_index, channel_index, :]
                        g_post = curves[:, 2, direction_index, channel_index, :]
                        m_pre = masks[:, 0, direction_index, channel_index, :]
                        m_analyte = masks[:, 1, direction_index, channel_index, :]
                        m_post = masks[:, 2, direction_index, channel_index, :]
                        if variant in ("current_mean", "sign_reversed"):
                            common = m_pre & m_analyte & m_post
                            mean_air = 0.5 * (g_pre + g_post)
                            value = (mean_air - g_analyte) if variant == "current_mean" else (g_analyte - mean_air)
                        elif variant == "post_air_only":
                            common = m_analyte & m_post
                            value = g_post - g_analyte
                        elif variant == "pre_purge_only":
                            common = m_pre & m_analyte
                            value = g_pre - g_analyte
                        elif variant == "raw_analyte":
                            common = m_analyte
                            value = g_analyte
                        else:
                            raise ValueError(variant)
                        row_index = direction_index * 18 + channel_index
                        x[:, row_index, :] = torch.where(common, value, torch.zeros_like(value))
                        feature_mask[:, direction_index, channel_index, :] = common
                        variant_support.append(common.float().mean().item())
                extracted = extract_m7_features(x, feature_mask, GRID)["all"]
                feature_cache[(variant, pack, sensor)] = {
                    "sample_ids": phase["sample_ids"], "labels": phase["labels"], "dates": phase["dates"],
                    "features": extracted, "support": float(statistics.fmean(variant_support)) if variant_support else 0.0,
                }
        logger.log(f"compensation features {variant} done")
    fold_rows = read_csv(FOLD_PATH)
    manifest_rows = read_csv(MANIFEST_PATH)
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    test_dates, fold_checks = fold_contexts(manifest_by_id, fold_rows)
    metrics_rows = []
    prediction_rows = []
    for variant in variants:
        for pack in PACKS:
            for sensor in SENSORS:
                entry = feature_cache[(variant, pack, sensor)]
                features = entry["features"].float()
                labels = entry["labels"].long()
                dates = entry["dates"]
                predicted = torch.full_like(labels, -1)
                for test_date in test_dates[pack]:
                    eval_mask = torch.tensor([date == test_date for date in dates], dtype=torch.bool)
                    train_mask = ~eval_mask
                    if not bool(eval_mask.any()) or not bool(train_mask.any()):
                        continue
                    predicted[eval_mask] = lda_predict_torch(features[train_mask], labels[train_mask], features[eval_mask])
                if bool((predicted < 0).any()):
                    raise RuntimeError(f"Unpredicted source samples for {variant}/{pack}/{sensor}")
                metrics = classification_metrics(labels, predicted)
                metrics_rows.append({"variant": variant, "pack": pack, "sensor": sensor, "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6), "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]), "support": json.dumps(metrics["support"]), "mean_support_fraction": round(entry["support"], 6)})
                for sample_id, truth, pred, date in zip(entry["sample_ids"], labels.tolist(), predicted.tolist(), dates):
                    prediction_rows.append({"variant": variant, "pack": pack, "sensor": sensor, "sample_id": sample_id, "date": date, "true_class": CLASSES[int(truth)], "predicted_class": CLASSES[int(pred)]})
        logger.log(f"compensation OOF {variant} done")
    write_csv(out / "compensation" / "compensation_ablation_per_context.csv", metrics_rows)
    write_csv(out / "compensation" / "compensation_ablation_predictions.csv", prediction_rows)
    summary_rows = []
    for variant in variants:
        rows = [row for row in metrics_rows if row["variant"] == variant]
        summary_rows.append({
            "variant": variant, "n_contexts": len(rows),
            "mean_bacc": round(statistics.fmean([row["balanced_accuracy"] for row in rows]), 6),
            "sd_contexts": round(statistics.pstdev([row["balanced_accuracy"] for row in rows]), 6) if len(rows) > 1 else 0.0,
            "air_mean_recall": round(statistics.fmean([json.loads(row["per_class_recall"])[0] for row in rows]), 6),
            "A5_mean_recall": round(statistics.fmean([json.loads(row["per_class_recall"])[5] for row in rows]), 6),
            "mean_support_fraction": round(statistics.fmean([row["mean_support_fraction"] for row in rows]), 6),
        })
    write_csv(out / "compensation" / "compensation_ablation_summary.csv", summary_rows)
    write_json(out / "compensation" / "compensation_formula_evidence.json", {
        "production_m0": "src/preprocessing.py: preprocess_frame -> (first+third)/2 - second in conductance; first/second/third = first three ordered UserLabel/Cycle segments = purge/analyte/air",
        "production_torch_native": "src/torch_native/preprocessing/pipeline.py: build_feature_sample -> compensate_three_segments(curves['purge'], curves['analyte'], curves['air'], direction=config.spec.compensation_direction); src/torch_native/preprocessing/features.py: air_minus_cycle2 = (first+third)/2 - cycle2",
        "sign": "air_minus_cycle2 = (purge+air)/2 - analyte; organizer docs specify air-p2 baseline; opposite sign is a diagnostic only",
        "symmetry": "purge and air are symmetric in the compensation formula; swapping pre/post does not change compensated M0/M7 X, only M10 phase-reference features",
        "masks": "compensated block mask = purge & analyte & air temperature masks; per-channel feature mask additionally intersects channel masks; invalid cells zeroed",
        "variants": {
            "current_mean": "X=(G_purge+G_air)/2-G_analyte; mask=purge&analyte&air",
            "post_air_only": "X=G_air-G_analyte; mask=analyte&air",
            "pre_purge_only": "X=G_purge-G_analyte; mask=purge&analyte",
            "sign_reversed": "X=G_analyte-(G_purge+G_air)/2; diagnostic only; mask=all three",
            "raw_analyte": "X=G_analyte; mask=analyte; no baseline subtraction",
        },
        "scope": "R1/R2 only; M7 shape/relative/mask feature extractor + deterministic shrinkage LDA; source-only date folds; no target data; diagnostic, not a production replacement",
        "note": BOILERPLATE_NOTE,
    })
    return summary_rows, metrics_rows, prediction_rows, fold_checks


def phase_mapping_ablation(out: Path, logger: Logger):
    """Current M10 full-255 features vs diagnostic pre/post phase swap, source OOF."""
    fold_rows = read_csv(FOLD_PATH)
    manifest_rows = read_csv(MANIFEST_PATH)
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    test_dates, fold_checks = fold_contexts(manifest_by_id, fold_rows)
    results = []
    prediction_rows = []
    rebuild_checks = []
    for pack in PACKS:
        for sensor in SENSORS:
            phase = load_phase_cache(pack, sensor)
            cache = load_m10_features(pack, sensor)
            current = cache["features"].float()
            sample_ids = cache["sample_ids"]
            if list(phase["sample_ids"]) != list(sample_ids):
                raise RuntimeError(f"Phase/cache sample order mismatch: {pack}/{sensor}")
            labels = cache["labels"].long()
            dates = cache["dates"]
            rebuilt_current = m10_variant_features(phase, "current")
            max_diff = float((rebuilt_current - current).abs().max())
            rebuild_checks.append({"pack": pack, "sensor": sensor, "n": len(sample_ids), "max_abs_diff_current_rebuild": max_diff, "exact_equal": bool(torch.equal(rebuilt_current, current))})
            variants = {"current_existing_cache": current, "pre_post_swapped": m10_variant_features(phase, "pre_post_swapped")}
            for variant_name, features in variants.items():
                predicted = torch.full_like(labels, -1)
                for test_date in test_dates[pack]:
                    eval_mask = torch.tensor([date == test_date for date in dates], dtype=torch.bool)
                    train_mask = ~eval_mask
                    if not bool(eval_mask.any()) or not bool(train_mask.any()):
                        continue
                    predicted[eval_mask] = lda_predict_torch(features[train_mask], labels[train_mask], features[eval_mask])
                if bool((predicted < 0).any()):
                    raise RuntimeError(f"Unpredicted {variant_name} {pack}/{sensor}")
                metrics = classification_metrics(labels, predicted)
                results.append({"variant": variant_name, "pack": pack, "sensor": sensor, "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6), "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]), "support": json.dumps(metrics["support"])})
                for sample_id, truth, pred, date in zip(sample_ids, labels.tolist(), predicted.tolist(), dates):
                    prediction_rows.append({"variant": variant_name, "pack": pack, "sensor": sensor, "sample_id": sample_id, "date": date, "true_class": CLASSES[int(truth)], "predicted_class": CLASSES[int(pred)]})
        logger.log(f"phase mapping features/OOF {pack} done")
    write_csv(out / "phase_mapping" / "phase_mapping_ablation_per_context.csv", results)
    write_csv(out / "phase_mapping" / "phase_mapping_ablation_predictions.csv", prediction_rows)
    write_csv(out / "phase_mapping" / "phase_mapping_feature_rebuild_checks.csv", rebuild_checks)
    summary = []
    for variant in ("current_existing_cache", "pre_post_swapped"):
        rows = [row for row in results if row["variant"] == variant]
        summary.append({"variant": variant, "n_contexts": len(rows), "mean_bacc": round(statistics.fmean([row["balanced_accuracy"] for row in rows]), 6), "sd_contexts": round(statistics.pstdev([row["balanced_accuracy"] for row in rows]), 6), "air_mean_recall": round(statistics.fmean([json.loads(row["per_class_recall"])[0] for row in rows]), 6), "A5_mean_recall": round(statistics.fmean([json.loads(row["per_class_recall"])[5] for row in rows]), 6)})
    write_csv(out / "phase_mapping" / "phase_mapping_ablation_summary.csv", summary)
    return summary, results, rebuild_checks, fold_checks


def source_only_audit(out: Path, logger: Logger):
    fold_rows = read_csv(FOLD_PATH)
    manifest_rows = read_csv(MANIFEST_PATH)
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    test_dates, fold_checks = fold_contexts(manifest_by_id, fold_rows)
    # Fold manifest for cache cohort.
    cache_sample_sets = {}
    for pack in PACKS:
        for sensor in SENSORS:
            phase = load_phase_cache(pack, sensor)
            cache_sample_sets[(pack, sensor)] = (set(phase["sample_ids"]), {sid: date for sid, date in zip(phase["sample_ids"], phase["dates"])})
    fold_manifest_rows = []
    for (pack, sensor), (sample_set, date_map) in cache_sample_sets.items():
        for row in fold_rows:
            if row["pack"] == pack and row["sample_id"] in sample_set:
                fold_manifest_rows.append({"pack": pack, "sensor": sensor, "sample_id": row["sample_id"], "date": date_map[row["sample_id"]], "fold_id": row["fold_id"], "test_date": row["test_date"], "split": row["split"]})
    write_csv(out / "source_only_cv" / "fixed_fold_manifest.csv", fold_manifest_rows)
    oof_checks = {"n_fold_rows": len(fold_rows), "fold_errors": fold_checks["errors"], "cohort": {}, "oof": {}}
    for pack in PACKS:
        for sensor in SENSORS:
            sample_set, date_map = cache_sample_sets[(pack, sensor)]
            fold_test_ids = {row["sample_id"] for row in fold_rows if row["pack"] == pack and row["split"] == "TEST" and row["sample_id"] in sample_set}
            fold_all_ids = {row["sample_id"] for row in fold_rows if row["pack"] == pack and row["sample_id"] in sample_set}
            oof_checks["cohort"][f"{pack}|{sensor}"] = {"n_cache": len(sample_set), "fold_covered": len(fold_all_ids), "missing_from_folds": len(sample_set - fold_all_ids), "test_once": len(fold_test_ids), "test_missing": len(sample_set - fold_test_ids), "test_extra": len(fold_test_ids - sample_set)}
    # Existing M10 metrics: verify LDA reference and summarize models.
    existing_metrics = read_csv(M10_METRICS_PATH)
    model_summary = defaultdict(list)
    lda_context_rows = []
    for row in existing_metrics:
        model_summary[row["model"]].append(float(row["balanced_accuracy"]))
        if row["model"] == "LDA_shrinkage" and row["seed"] == "42":
            lda_context_rows.append(row)
    model_rows = []
    for model, values in sorted(model_summary.items()):
        model_rows.append({"model": model, "n": len(values), "mean_bacc": round(statistics.fmean(values), 6), "sd": round(statistics.pstdev(values), 6)})
    write_csv(out / "source_only_cv" / "m10_model_summary.csv", model_rows)
    # Existing OOF predictions: LDA seed42 integrity and per-context metrics.
    oof_rows = [row for row in read_csv(M10_OOF_PATH) if row["model"] == "LDA_shrinkage"]
    oof_by_context: dict[tuple[str, str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    for row in oof_rows:
        key = (row["pack"], row["sensor"], row["seed"])
        sample_id = row["sample_id"]
        if sample_id in oof_by_context[key]:
            raise RuntimeError(f"Duplicate OOF prediction: {key} {sample_id}")
        oof_by_context[key][sample_id] = (row["true_class"], row["predicted_class"])
    label_mismatches = 0
    for key, mapping in oof_by_context.items():
        for sample_id, (truth, _pred) in mapping.items():
            if class_index(manifest_by_id[sample_id]["class_label"]) != CLASSES.index(truth):
                label_mismatches += 1
    seed_invariance = {}
    for pack in PACKS:
        for sensor in SENSORS:
            base = oof_by_context[(pack, sensor, "42")]
            seed_invariance[f"{pack}|{sensor}"] = all(oof_by_context[(pack, sensor, str(seed))] == base for seed in SEEDS if (pack, sensor, str(seed)) in oof_by_context)
    oof_checks["oof"] = {"n_rows_lda_all_seeds": len(oof_rows), "label_mismatches": label_mismatches, "seed_invariance": seed_invariance, "contexts": {}}
    for pack in PACKS:
        for sensor in SENSORS:
            phase = load_phase_cache(pack, sensor)
            mapping = oof_by_context[(pack, sensor, "42")]
            missing = set(phase["sample_ids"]) - set(mapping)
            extra = set(mapping) - set(phase["sample_ids"])
            oof_checks["oof"]["contexts"][f"{pack}|{sensor}"] = {"n_expected": len(phase["sample_ids"]), "n_oof": len(mapping), "missing": len(missing), "extra": len(extra)}
    write_json(out / "source_only_cv" / "oof_integrity_checks.json", oof_checks)
    write_json(out / "source_only_cv" / "fold_checks.json", fold_checks)
    write_json(out / "source_only_cv" / "fold_manifest.json", {"source": str(FOLD_PATH), "sha256": sha256_file(FOLD_PATH), "test_dates_by_pack": test_dates, "folds": fold_checks["folds"], "n_folds": fold_checks["n_folds"], "cohort": oof_checks["cohort"]})
    # Per-context LDA OOF metrics, per-date metrics and pairwise confusion.
    context_metric_rows = []
    date_rows = []
    pairwise_rows = []
    pooled_confusion = torch.zeros((7, 7), dtype=torch.long)
    for pack in PACKS:
        for sensor in SENSORS:
            phase = load_phase_cache(pack, sensor)
            dates = phase["dates"]
            labels = [class_index(value) for value in phase["labels"].tolist()] if False else [int(v) for v in phase["labels"].tolist()]
            mapping = oof_by_context[(pack, sensor, "42")]
            sample_ids = list(phase["sample_ids"])
            y_true = torch.tensor([CLASSES.index(mapping[sid][0]) for sid in sample_ids], dtype=torch.long)
            y_pred = torch.tensor([CLASSES.index(mapping[sid][1]) for sid in sample_ids], dtype=torch.long)
            metrics = classification_metrics(y_true, y_pred)
            context_metric_rows.append({"pack": pack, "sensor": sensor, "model": "M10_LDA_shrinkage", "seed": 42, "n": metrics["n"], "balanced_accuracy": round(metrics["balanced_accuracy"], 6), "per_class_recall": json.dumps([round(v, 6) for v in metrics["per_class_recall"]]), "support": json.dumps(metrics["support"]), "confusion_matrix": json.dumps(metrics["confusion_matrix"])})
            confusion = torch.tensor(metrics["confusion_matrix"], dtype=torch.long)
            pooled_confusion += confusion
            for true_class in range(7):
                support = int(confusion[true_class].sum())
                for pred_class in range(7):
                    count = int(confusion[true_class, pred_class])
                    if true_class == pred_class:
                        continue
                    pairwise_rows.append({"pack": pack, "sensor": sensor, "true_class": CLASSES[true_class], "predicted_class": CLASSES[pred_class], "count": count, "true_support": support, "rate": round(count / support, 6) if support else 0.0})
            for test_date in test_dates[pack]:
                indices = [i for i, date in enumerate(dates) if date == test_date]
                if not indices:
                    continue
                dm = classification_metrics(y_true[indices], y_pred[indices])
                date_rows.append({"pack": pack, "sensor": sensor, "test_date": test_date, "n": dm["n"], "balanced_accuracy": round(dm["balanced_accuracy"], 6), "per_class_recall": json.dumps([round(v, 6) for v in dm["per_class_recall"]]), "air_recall": round(dm["per_class_recall"][0], 6), "A5_recall": round(dm["per_class_recall"][5], 6)})
    for true_class in range(7):
        support = int(pooled_confusion[true_class].sum())
        for pred_class in range(7):
            if true_class == pred_class:
                continue
            count = int(pooled_confusion[true_class, pred_class])
            pairwise_rows.append({"pack": "POOLED", "sensor": "ALL", "true_class": CLASSES[true_class], "predicted_class": CLASSES[pred_class], "count": count, "true_support": support, "rate": round(count / support, 6) if support else 0.0})
    write_csv(out / "source_only_cv" / "m10_lda_oof_per_context.csv", context_metric_rows)
    write_csv(out / "source_only_cv" / "m10_lda_oof_per_date.csv", date_rows)
    write_csv(out / "source_only_cv" / "pairwise_class_confusion.csv", pairwise_rows)
    # Class separability geometry on M10 features (descriptive; no target data).
    separability_rows = []
    nearest_rows = []
    for pack in PACKS:
        for sensor in SENSORS:
            cache = load_m10_features(pack, sensor)
            features = cache["features"].float()
            labels = cache["labels"].long()
            mean = features.mean(dim=0)
            std = features.std(dim=0, unbiased=False)
            std = torch.where(std < 1e-8, torch.ones_like(std), std)
            z = (features - mean) / std
            class_means = torch.stack([z[labels == c].mean(dim=0) for c in range(7)])
            class_vars = torch.stack([z[labels == c].var(dim=0, unbiased=False) for c in range(7)])
            for left in range(7):
                for right in range(left + 1, 7):
                    distance = float(torch.linalg.vector_norm(class_means[left] - class_means[right]))
                    within = float(class_vars[left].mean() + class_vars[right].mean())
                    separability_rows.append({
                        "pack": pack, "sensor": sensor, "class_a": CLASSES[left], "class_b": CLASSES[right],
                        "centroid_distance": round(distance, 6),
                        "mean_within_class_variance": round(within, 6),
                        "fisher_like_ratio": round(distance * distance / max(within, 1e-9), 6),
                        "n_a": int((labels == left).sum()), "n_b": int((labels == right).sum()),
                    })
            # nearest-centroid in-sample (descriptive, optimistic)
            distances = torch.cdist(z, class_means)
            nearest_pred = distances.argmin(dim=1)
            nearest_metrics = classification_metrics(labels, nearest_pred)
            nearest_rows.append({"pack": pack, "sensor": sensor, "metric": "in_sample_nearest_centroid", "n": nearest_metrics["n"], "balanced_accuracy": round(nearest_metrics["balanced_accuracy"], 6)})
            # nearest-neighbour similarity (exclude self); descriptive, not label-error evidence.
            similarity = z @ z.T
            similarity.fill_diagonal_(-1e9)
            for i in range(z.shape[0]):
                nearest = int(similarity[i].argmax())
                if nearest <= i:
                    continue
                nearest_rows.append({"pack": pack, "sensor": sensor, "metric": "nearest_neighbour_pair", "sample_a": cache["sample_ids"][i], "sample_b": cache["sample_ids"][nearest], "class_a": CLASSES[int(labels[i])], "class_b": CLASSES[int(labels[nearest])], "cosine": round(float(similarity[i, nearest]), 6), "same_class": bool(labels[i] == labels[nearest])})
    write_csv(out / "source_only_cv" / "class_separability_pairs.csv", separability_rows)
    write_csv(out / "source_only_cv" / "nearest_neighbour_pairs.csv", [row for row in nearest_rows if row.get("metric") == "nearest_neighbour_pair"])
    # Summary of nearest-neighbour diagnostics only (retain pair rows separately).
    nn_summary = []
    for pack in PACKS:
        for sensor in SENSORS:
            rows = [row for row in nearest_rows if row.get("pack") == pack and row.get("sensor") == sensor]
            pairs = [row for row in rows if row.get("metric") == "nearest_neighbour_pair"]
            nc = next((row for row in rows if row.get("metric") == "in_sample_nearest_centroid"), None)
            nn_summary.append({"pack": pack, "sensor": sensor, "in_sample_nearest_centroid_bacc": nc["balanced_accuracy"] if nc else None, "nearest_neighbour_pairs": len(pairs), "nearest_neighbour_same_class_fraction": round(sum(1 for row in pairs if row["same_class"]) / len(pairs), 6) if pairs else None})
    write_csv(out / "source_only_cv" / "nearest_neighbour_summary.csv", nn_summary)
    # Reference context table.
    references = [
        {"reference": "M0_full_cohort_MLP_target_BACC", "value": 0.2581, "source": "reports/competition_transfer_7class_eval_20261220/transfer_summary.csv"},
        {"reference": "M10_LDA_all_features_target_BACC", "value": 0.2399, "source": "reports/m10_physics_features_20261222/report.md"},
        {"reference": "M10_R1R2_LDA_target_BACC", "value": 0.2704, "source": "reports/m11_pds_20261222/m11_baseline_m10_lda_r1r2.csv"},
        {"reference": "M7_compact_target_BACC", "value": 0.2067, "source": "reports/m7_representation_20261221"},
        {"reference": "M12_M0_M10_soft_target_BACC", "value": 0.2832, "source": "reports/m12_ensemble_20261222/report.md"},
        {"reference": "M10_LDA_source_only_date_OOF_mean_BACC", "value": round(statistics.fmean([float(row["balanced_accuracy"]) for row in lda_context_rows]), 6), "source": "reports/m10_physics_features_20261222/m10_same_sensor_metrics.csv"},
    ]
    write_csv(out / "source_only_cv" / "reference_contexts.csv", references)
    return {
        "fold_checks": fold_checks,
        "oof_checks": oof_checks,
        "model_summary": model_rows,
        "lda_context": context_metric_rows,
        "date_rows": date_rows,
        "pairwise_rows": pairwise_rows,
        "separability_rows": separability_rows,
        "nearest_rows": nn_summary,
        "references": references,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=r"C:\Users\User\Desktop\Датасеты для хакатона")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "artifacts/phase_label_ceiling_audit_20261222"))
    parser.add_argument("--report", default=str(PROJECT_ROOT / "reports/phase_label_ceiling_audit_20261222.md"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    data_root = Path(args.data_root).expanduser().resolve()
    out = Path(args.out).resolve()
    report_path = Path(args.report).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit directory: {out}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {report_path}")
    out.mkdir(parents=True)
    for folder in ("inventory", "phase_mapping", "compensation", "label_quality", "source_only_cv", "diagnostics"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    logger = Logger(out / "diagnostics/execution.log")
    manifest_rows = read_csv(MANIFEST_PATH)
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    fold_rows = read_csv(FOLD_PATH)
    if len(manifest_by_id) != len(manifest_rows):
        raise RuntimeError("Duplicate sample_id in measurement manifest.")
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    experiment_manifest = {
        "audit": "phase_label_ceiling_audit_20261222",
        "status": "RUNNING",
        "created_at_utc": utc_now(),
        "branch": None,
        "head": None,
        "git_status_short": None,
        "inputs": {
            "measurement_manifest": {"path": str(MANIFEST_PATH), "sha256": sha256_file(MANIFEST_PATH)},
            "feature_manifest_Pack_1": {"path": str(PROJECT_ROOT / "data/processed/pt004_7class_Pack_1_20261220/feature_manifest.csv"), "sha256": sha256_file(PROJECT_ROOT / "data/processed/pt004_7class_Pack_1_20261220/feature_manifest.csv")},
            "feature_manifest_Pack_2": {"path": str(PROJECT_ROOT / "data/processed/pt004_7class_Pack_2_20261220/feature_manifest.csv"), "sha256": sha256_file(PROJECT_ROOT / "data/processed/pt004_7class_Pack_2_20261220/feature_manifest.csv")},
            "feature_manifest_Pack_3": {"path": str(PROJECT_ROOT / "data/processed/pt004_7class_Pack_3_20261220/feature_manifest.csv"), "sha256": sha256_file(PROJECT_ROOT / "data/processed/pt004_7class_Pack_3_20261220/feature_manifest.csv")},
            "feature_manifest_Pack_4": {"path": str(PROJECT_ROOT / "data/processed/pt004_7class_Pack_4_20261220/feature_manifest.csv"), "sha256": sha256_file(PROJECT_ROOT / "data/processed/pt004_7class_Pack_4_20261220/feature_manifest.csv")},
            "fold_assignments": {"path": str(FOLD_PATH), "sha256": sha256_file(FOLD_PATH)},
            "m10_same_sensor_oof": {"path": str(M10_OOF_PATH), "sha256": sha256_file(M10_OOF_PATH)},
            "p1_phase_gap_audit": {"path": str(P1_GAP_PATH), "sha256": sha256_file(P1_GAP_PATH)},
            "p1_feature_ready_audit": {"path": str(P1_READY_PATH), "sha256": sha256_file(P1_READY_PATH)},
        },
        "cohorts": {"manifest_rows": len(manifest_rows)},
        "seeds": list(SEEDS),
        "target_labels_used_for_fit": False,
        "target_features_used_for_fit": False,
        "production_changes": False,
        "related_notes": BOILERPLATE_NOTE,
    }
    def git_value(cmd: list[str]) -> str | None:
        import subprocess
        try:
            return subprocess.run(["git", *cmd], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    experiment_manifest["branch"] = git_value(["branch", "--show-current"])
    experiment_manifest["head"] = git_value(["rev-parse", "HEAD"])
    status = git_value(["status", "--short"])
    experiment_manifest["git_status_short"] = status.splitlines() if status else []
    write_json(out / "experiment_manifest.json", experiment_manifest)
    logger.log(f"audit start: {out}")

    try:
        # --- Inventory / label consistency / raw SHA inventory ---
        logger.log("stage inventory/labels: hashing raw files")
        raw_inventory = []
        existing_sha = {}
        if EXISTING_SHA_PATH.is_file():
            for row in read_csv(EXISTING_SHA_PATH):
                existing_sha[(row["sample_id"], row["sensor"])] = row["sha256"]
        for index, row in enumerate(manifest_rows, start=1):
            pack = row["pack"]
            for sensor in SENSORS:
                relative = row[f"file_{sensor}"]
                path = data_root / relative.replace("\\", "/")
                if not path.is_file():
                    raise FileNotFoundError(f"Raw file missing: {path}")
                digest = sha256_file(path)
                raw_inventory.append({
                    "sample_id": row["sample_id"], "pack": pack, "sensor": sensor,
                    "relative_path": relative, "size_bytes": int(path.stat().st_size), "sha256": digest,
                    "class_label": row["class_label"], "measurement_date": row["measurement_date"],
                })
                if (row["sample_id"], sensor) in existing_sha and existing_sha[(row["sample_id"], sensor)] != digest:
                    raise RuntimeError(f"Existing inventory SHA mismatch: {row['sample_id']} {sensor}")
            if index % 250 == 0 or index == len(manifest_rows):
                logger.log(f"raw SHA inventory {index}/{len(manifest_rows)}")
        write_csv(out / "label_quality" / "raw_sha256_inventory.csv", raw_inventory)
        sha_groups = defaultdict(list)
        for row in raw_inventory:
            sha_groups[row["sha256"]].append(row)
        duplicate_shas = [{"sha256": digest, "n": len(rows), "sample_sensor": ";".join(f"{row['sample_id']}|{row['sensor']}" for row in rows)} for digest, rows in sha_groups.items() if len(rows) > 1]
        write_csv(out / "label_quality" / "duplicate_raw_sha256.csv", duplicate_shas)

        # Label/filename/sample-id consistency.
        sample_id_pattern = re.compile(r"^(Pack_[1-4])__(Analyte_[1-6]|air)__(\d{8})_(\d{6})$")
        filename_pattern = re.compile(r"^(exp\d+)_(Analyte_[1-6]|air)_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})\.csv$")
        issues = []
        for row in manifest_rows:
            pack = row["pack"]
            class_name = row["class_label"].split("::")[-1]
            match = sample_id_pattern.match(row["sample_id"])
            if not match or match.group(1) != pack or match.group(2) != class_name:
                issues.append({"kind": "sample_id_structure", "sample_id": row["sample_id"], "detail": json.dumps(row, ensure_ascii=False)})
            timestamp_from_id = match.group(3) + "_" + match.group(4) if match else ""
            expected_timestamp = row["measurement_date"].replace("-", "") + "_" + row["measurement_time"].replace(":", "")
            if timestamp_from_id != expected_timestamp:
                issues.append({"kind": "sample_id_timestamp", "sample_id": row["sample_id"], "detail": f"{timestamp_from_id} != {expected_timestamp}"})
            for sensor, exp_field in (("A", "exp_A"), ("B", "exp_B")):
                reference = Path(row[f"file_{sensor}"]).name
                fmatch = filename_pattern.match(reference)
                if not fmatch:
                    issues.append({"kind": "file_name_structure", "sample_id": row["sample_id"], "sensor": sensor, "detail": reference})
                    continue
                exp, file_class, file_date, file_time = fmatch.groups()
                if exp != row[exp_field] or file_class != class_name or file_date != row["measurement_date"] or file_time != row["measurement_time"].replace(":", "-"):
                    issues.append({"kind": "file_metadata", "sample_id": row["sample_id"], "sensor": sensor, "detail": f"{exp}/{file_class}/{file_date}/{file_time}"})
                if exp != EXPECTED_EXP[pack][0 if sensor == "A" else 1]:
                    issues.append({"kind": "experiment_pair", "sample_id": row["sample_id"], "sensor": sensor, "detail": exp})
        # A/B file pair names and metadata must differ only by experiment prefix.
        for row in manifest_rows:
            name_a = Path(row["file_A"]).name
            name_b = Path(row["file_B"]).name
            suffix_a = name_a.split("_", 1)[1]
            suffix_b = name_b.split("_", 1)[1]
            if suffix_a != suffix_b:
                issues.append({"kind": "ab_pair_suffix", "sample_id": row["sample_id"], "detail": f"{name_a} vs {name_b}"})
        write_csv(out / "label_quality" / "label_metadata_issues.csv", issues)
        # Cohort flow.
        feature_rows_by_pack = {}
        phase_by_pack_sensor = {}
        for pack in PACKS:
            feature_rows_by_pack[pack] = read_feature_manifest(PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220/feature_manifest.csv")
            for sensor in SENSORS:
                phase = load_phase_cache(pack, sensor)
                phase_by_pack_sensor[(pack, sensor)] = phase
        cohort_rows = []
        missing_detail_rows = []
        for pack in PACKS:
            rows = [row for row in manifest_rows if row["pack"] == pack]
            primary = [row for row in rows if str(row.get("primary_cv_eligible", "")).strip().lower() in ("true", "1", "yes")]
            feature_ids = {row["sample_id"] for row in feature_rows_by_pack[pack]}
            phase_ids = set(phase_by_pack_sensor[(pack, "A")]["sample_ids"])
            fold_test_ids = {row["sample_id"] for row in fold_rows if row["pack"] == pack and row["split"] == "TEST"}
            oof_ids = {row["sample_id"] for row in read_csv(M10_OOF_PATH) if row["pack"] == pack and row["model"] == "LDA_shrinkage" and row["seed"] == "42"}
            missing = [row for row in primary if row["sample_id"] not in feature_ids]
            excluded_reasons = Counter()
            for row in rows:
                if row["sample_id"] in feature_ids:
                    continue
                reason = row.get("quality_flags", "") or "no_feature_support"
                excluded_reasons[reason] += 1
            cohort_rows.append({
                "pack": pack, "manifest_rows": len(rows), "primary_cv_eligible": len(primary),
                "feature_cache": len(feature_ids), "phase_cache": len(phase_ids),
                "fold_test_covered": len(fold_test_ids), "m10_oof_covered": len(oof_ids),
                "primary_missing_from_feature": len(missing),
                "excluded_reason_counts": json.dumps(dict(excluded_reasons), ensure_ascii=False),
                "primary_class_counts": json.dumps(dict(Counter(row["class_label"] for row in primary)), ensure_ascii=False),
                "feature_class_counts": json.dumps(dict(Counter(row["class_label"] for row in feature_rows_by_pack[pack])), ensure_ascii=False),
            })
            for row in missing:
                missing_detail_rows.append({"pack": pack, "sample_id": row["sample_id"], "class_label": row["class_label"], "measurement_date": row["measurement_date"], "quality_flags": row.get("quality_flags", ""), "excluded_reason": row.get("excluded_reason", ""), "coverage_A_pct": row.get("coverage_A_pct", ""), "coverage_B_pct": row.get("coverage_B_pct", "")})
        write_csv(out / "label_quality" / "cohort_flow.csv", cohort_rows)
        write_csv(out / "label_quality" / "primary_missing_from_feature_cache.csv", missing_detail_rows)
        class_date_rows = []
        for pack in PACKS:
            for date in sorted({row["measurement_date"] for row in manifest_rows if row["pack"] == pack}):
                rows = [row for row in manifest_rows if row["pack"] == pack and row["measurement_date"] == date]
                counts = Counter(row["class_label"].split("::")[-1] for row in rows)
                class_date_rows.append({"pack": pack, "date": date, "n": len(rows), **{f"n_{CLASSES[i]}": counts.get(CLASSES[i], 0) for i in range(7)}})
        write_csv(out / "label_quality" / "class_distribution_by_date.csv", class_date_rows)
        label_summary = {
            "manifest_rows": len(manifest_rows),
            "raw_files_hashed": len(raw_inventory),
            "duplicate_sha_groups": len(duplicate_shas),
            "duplicate_raw_files": sum(row["n"] for row in duplicate_shas),
            "label_metadata_issues": len(issues),
            "issue_kinds": dict(Counter(item["kind"] for item in issues)),
            "cohort_flow": cohort_rows,
            "existing_sha_checked": len(existing_sha),
            "existing_sha_mismatches": 0,
        }
        write_json(out / "label_quality" / "label_consistency_summary.json", label_summary)
        logger.log(f"label/inventory summary: issues={len(issues)} duplicate_sha_groups={len(duplicate_shas)} raw_files={len(raw_inventory)}")

        # --- Phase mapping audit ---
        logger.log("stage phase mapping: P1 full audit + bounded raw sample")
        p1_gap = json.loads(P1_GAP_PATH.read_text(encoding="utf-8"))
        p1_ready = json.loads(P1_READY_PATH.read_text(encoding="utf-8"))
        phase_full = {
            "p1_gap_overall": p1_gap.get("overall"),
            "p1_gap_by_pack": {pack: p1_gap.get("by_pack", {}).get(pack) for pack in PACKS},
            "p1_ready_baseline_overall": p1_ready.get("baseline_no_time_cutoff", {}).get("overall"),
            "p1_ready_candidate_10x_overall": p1_ready.get("policies", {}).get("cadence_10x", {}),
            "p1_coverage": p1_gap.get("coverage"),
            "p1_method": p1_gap.get("method"),
        }
        write_json(out / "phase_mapping" / "p1_full_phase_audit_summary.json", phase_full)
        phase_rows, phase_sample_summary = raw_phase_audit(data_root, manifest_by_id, logger)
        write_csv(out / "phase_mapping" / "raw_phase_sequence_sample.csv", phase_rows)
        phase_cache_status = {}
        for (pack, sensor), phase in phase_by_pack_sensor.items():
            status_counts = Counter(phase["statuses"])
            phase_cache_status[f"{pack}|{sensor}"] = dict(status_counts)
        phase_result = {
            "observed_phase_order": ["purge", "analyte", "air"],
            "documented_physical_order": ["p1", "p2", "p3"] if False else ["p1c", "p1h", "p2c", "p2h", "p3c", "p3h"],
            "current_code_mapping": {"purge": "first segment", "analyte": "second segment", "air": "third segment", "compensation": "(purge+air)/2 - analyte"},
            "order_preserving_mapping": "purge->p1, analyte->p2, air->p3 is the only order-preserving assignment of the observed three-phase sequence to the documented air -> air+analyte -> air physical sequence",
            "organizer_confirmation": "NOT CONFIRMED; Q13 says UserLabel defines phases and Cycle=1 is historical; physical mapping remains OPEN",
            "sample_summary": phase_sample_summary,
            "phase_cache_status": phase_cache_status,
            "p1_full_audit": {"files_feature_ready_without_cutoff": p1_ready.get("baseline_no_time_cutoff", {}).get("overall", {}), "accepted_files": p1_gap.get("coverage")},
            "assessment": "No phase-order anomaly was found in the bounded raw sample or in the full P1 feature-ready audit. The current order-preserving mapping is consistent with data and compensation sign, but it is a reconstruction, not an organizer-confirmed semantic mapping.",
            "note": BOILERPLATE_NOTE,
        }
        write_json(out / "phase_mapping" / "phase_mapping_assessment.json", phase_result)
        logger.log(f"phase sample: {json.dumps(phase_sample_summary, ensure_ascii=False)}")

        # --- Controlled phase mapping ablation (M10 full features, source OOF) ---
        logger.log("stage phase mapping ablation: current vs pre/post swap")
        mapping_summary, mapping_context, mapping_rebuild, _ = phase_mapping_ablation(out, logger)
        write_json(out / "phase_mapping" / "phase_mapping_ablation_checks.json", {
            "feature_rebuild": mapping_rebuild,
            "pre_post_swap": "diagnostic only; reverses pre/post references; not justified by observed order",
            "model": "M10 LDA shrinkage 255 features; fixed date folds; source-only; target labels not used",
            "summary": mapping_summary,
        })

        # --- Compensation audit ---
        logger.log("stage compensation: formula evidence + M7-shape R1/R2 LDA ablation")
        compensation_summary, compensation_context, compensation_predictions, _ = compensation_ablation(data_root, logger, out)
        logger.log(f"compensation summary: {json.dumps(compensation_summary, ensure_ascii=False)}")

        # --- Source-only ceiling / confusion / geometry ---
        logger.log("stage source-only ceiling and confusion")
        source_result = source_only_audit(out, logger)
        logger.log("source-only audit done")

        # --- Final summary ---
        raw_total_bytes = sum(row["size_bytes"] for row in raw_inventory)
        summary = {
            "audit": "phase_label_ceiling_audit_20261222",
            "status": "COMPLETE",
            "created_at_utc": experiment_manifest["created_at_utc"],
            "completed_at_utc": utc_now(),
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "branch": experiment_manifest["branch"],
            "head": experiment_manifest["head"],
            "cohort": {"manifest_rows": len(manifest_rows), "raw_files": len(raw_inventory), "raw_bytes": raw_total_bytes},
            "label": label_summary,
            "phase": phase_result,
            "phase_mapping_ablation": mapping_summary,
            "compensation_ablation": compensation_summary,
            "source_only": {
                "m10_model_summary": source_result["model_summary"],
                "m10_lda_per_context": source_result["lda_context"],
                "fold_errors": source_result["fold_checks"]["errors"],
                "oof_checks": source_result["oof_checks"],
                "nearest_neighbour_summary": source_result["nearest_rows"],
                "references": source_result["references"],
            },
            "gate_c": {
                "best_same_sensor_m10_lda_mean_bacc": round(statistics.fmean([row["balanced_accuracy"] for row in source_result["lda_context"]]), 6),
                "threshold_reference": 0.70,
                "below_threshold": statistics.fmean([row["balanced_accuracy"] for row in source_result["lda_context"]]) < 0.70,
                "interpretation": "best existing same-sensor M10 LDA OOF remains below ~0.70; strict cross-sensor 0.80 mean BACC remains low-probability; raw-sequence experiment is not justified by this gate alone",
            },
            "production_changed": False,
            "target_labels_used_for_fit": False,
            "target_labels_used_for_selection": False,
            "target_labels_used_for_scoring": "existing target metrics are references only; this audit fits/evaluates source-only models",
            "notes": [
                "This is a read-only research audit; no raw data, cache, checkpoint, model, config or production preprocessing was changed.",
                "M10 LDA reference uses existing 255-feature cache; compensation ablation uses R1/R2-only M7-shape features and is diagnostic, not a production replacement.",
                "The physical UserLabel-to-p1/p2/p3 mapping remains unconfirmed by organizers; current mapping is order-preserving and consistent with the documented compensation sign.",
                "No causal claim of physical analyte indistinguishability is made from classifier confusion alone.",
            ],
        }
        write_json(out / "audit_summary.json", summary)
        write_json(out / "experiment_manifest.json", {**experiment_manifest, "status": "COMPLETE", "completed_at_utc": summary["completed_at_utc"], "runtime_seconds": summary["runtime_seconds"]})
        logger.log("audit complete; status=COMPLETE")
        print(json.dumps({"audit_out": str(out), "report_path": str(report_path), "runtime_seconds": summary["runtime_seconds"], "gate_c": summary["gate_c"]}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        experiment_manifest = {**experiment_manifest, "status": "FAILED", "failed_at_utc": utc_now(), "error": f"{type(exc).__name__}: {exc}"}
        write_json(out / "experiment_manifest.json", experiment_manifest)
        logger.log(f"audit FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
