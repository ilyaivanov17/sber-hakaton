#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict zero-shot screening of label-free per-sample feature transforms.

Only source TRAIN is used for fitting; target labels are used post-hoc for
metrics. Transforms are deterministic, label-free, target-statistic-free
functions applied identically to source and target features before source
normalizer fit. This script is a screening experiment, not a production change.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES, SIGNAL_ROWS  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.model import MaskedCNN1D, predict_classes  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.paired_transfer import (  # noqa: E402
    build_paired_transfer_plan,
    load_paired_source_train_batch,
    load_paired_target_test_batch,
)
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402

CACHE_ROOT = PROJECT_ROOT / "data" / "processed"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = (("A", "B"), ("B", "A"))
MODES = ("identity", "zscore", "center", "l2", "minmax", "robust", "rank")


def transform_features(features: torch.Tensor, masks: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "identity":
        return features.clone()
    out = features.clone()
    for sample_index in range(features.shape[0]):
        for row in SIGNAL_ROWS:
            direction = 0 if row < 17 else 1
            channel = row if row < 17 else row - 18
            valid = masks[sample_index, direction, channel]
            values = features[sample_index, row]
            selected = values[valid]
            if selected.numel() == 0:
                continue
            if mode == "zscore":
                mean = selected.mean()
                std = selected.std(unbiased=False)
                transformed = (values - mean) / std if std > 1e-12 else torch.zeros_like(values)
            elif mode == "center":
                transformed = values - selected.mean()
            elif mode == "l2":
                rms = torch.sqrt((selected * selected).mean())
                transformed = values / rms if rms > 1e-12 else torch.zeros_like(values)
            elif mode == "minmax":
                low = selected.min()
                span = selected.max() - low
                transformed = (values - low) / span if span > 1e-12 else torch.zeros_like(values)
            elif mode == "robust":
                median = selected.median()
                iqr = torch.quantile(selected, 0.75) - torch.quantile(selected, 0.25)
                transformed = (values - median) / iqr if iqr > 1e-12 else torch.zeros_like(values)
            elif mode == "rank":
                order = torch.argsort(selected)
                ranks = torch.empty_like(selected)
                ranks[order] = torch.linspace(
                    -1.0, 1.0, selected.numel(), dtype=selected.dtype
                )
                transformed = torch.zeros_like(values)
                transformed[valid] = ranks
            else:
                raise ValueError(mode)
            out[sample_index, row] = torch.where(valid, transformed, torch.zeros_like(transformed))
    return out


def _metrics(y_true: torch.Tensor, predictions: torch.Tensor) -> dict[str, Any]:
    metrics = compute_classification_metrics(y_true, predictions)
    precision = metrics.per_class_precision.double()
    recall = metrics.per_class_recall.double()
    f1 = 2 * precision * recall / torch.clamp(precision + recall, min=1e-12)
    support = metrics.confusion_matrix.sum(dim=1).double()
    weights = support / support.sum()
    return {
        "balanced_accuracy": round(float(metrics.balanced_accuracy), 6),
        "macro_f1": round(float(f1.mean()), 6),
        "weighted_f1": round(float((f1 * weights).sum()), 6),
        "per_class_recall": [round(float(value), 6) for value in recall.tolist()],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory.")
    parser.add_argument("--train-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--models", nargs="+", choices=("mlp", "cnn"), default=["mlp"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))

    rows: list[dict[str, Any]] = []
    for pack in args.packs:
        pack_id = int(pack.split("_")[1])
        cache_dir = CACHE_ROOT / f"pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_dir / "feature_manifest.csv")
        version = feature_rows[0]["preprocessing_version"]
        for direction_index, (source_sensor, target_sensor) in enumerate(DIRECTIONS):
            plan = build_paired_transfer_plan(
                feature_rows,
                pack=pack,
                source_sensor=source_sensor,
                target_sensor=target_sensor,
                expected_preprocessing_version=version,
            )
            source_batch = load_paired_source_train_batch(cache_dir, feature_rows, plan)
            target_batch = load_paired_target_test_batch(cache_dir, feature_rows, plan)
            y_true = torch.tensor(
                [plan.class_order.index(label) for label in plan.source_class_labels],
                dtype=torch.long,
            )
            for base_seed in args.train_seeds:
                seed = base_seed + pack_id * 100 + direction_index * 10
                config = TrainingConfig(
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    learning_rate=1e-3,
                    weight_decay=1e-4,
                    dropout=0.2,
                    seed=seed,
                )
                for model_key in args.models:
                    if model_key == "cnn":
                        factory = lambda: MaskedCNN1D(dropout=config.dropout)
                    else:
                        factory = None
                    for mode in args.modes:
                        transformed_source = transform_features(
                            source_batch.features, source_batch.feature_masks, mode
                        )
                        transformed_target = transform_features(
                            target_batch.features, target_batch.feature_masks, mode
                        )
                        result = train_source_model(
                            transformed_source,
                            source_batch.labels,
                            pack=pack,
                            class_order=plan.class_order,
                            sensor=source_sensor,
                            preprocessing_version=version,
                            config=config,
                            feature_mask=source_batch.feature_masks,
                            device="cpu",
                            model_factory=factory,
                        )
                        normalized_target = apply_normalizer(
                            transformed_target,
                            result.normalizer,
                            feature_mask=target_batch.feature_masks,
                        )
                        predictions = predict_classes(
                            result.model,
                            normalized_target,
                            feature_mask=target_batch.feature_masks,
                        ).cpu()
                        metrics = _metrics(y_true, predictions)
                        rows.append(
                            {
                                "train_seed": base_seed,
                                "pack": pack,
                                "direction": f"{source_sensor}_to_{target_sensor}",
                                "model": model_key,
                                "variant": "primary_paired",
                                "mode": mode,
                                "balanced_accuracy": metrics["balanced_accuracy"],
                                "macro_f1": metrics["macro_f1"],
                                "weighted_f1": metrics["weighted_f1"],
                                "per_class_recall": json.dumps(metrics["per_class_recall"]),
                            }
                        )
                        print(
                            f"[strict-transform] {pack} {source_sensor}->{target_sensor} seed={base_seed} "
                            f"{model_key} {mode} BA={metrics['balanced_accuracy']:.4f}",
                            flush=True,
                        )
    _write_csv(out / "strict_feature_transform_results.csv", rows)
    print(json.dumps({"out": str(out), "rows": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
