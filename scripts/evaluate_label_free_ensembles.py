#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Label-free seed/model majority-vote ensembles from existing transfer predictions.

Uses only saved prediction CSVs and true labels for post-hoc scoring. No target
labels or target features are used to fit/select ensemble members; members are
predeclared baseline configurations/seeds. This is a strict-zero-shot diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.torch_native.contracts import CLASS_NAMES  # noqa: E402

SEED_REPORTS = {
    42: PROJECT_ROOT / "reports" / "competition_transfer_7class_eval_20261220",
    43: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed43_20261221",
    44: PROJECT_ROOT / "reports" / "p6_allpack_transfer_seed44_20261221",
}
MLP = "mask_aware_mlp_7000_128_64_7_gelu"
CNN = "cnn1d_70_32_16_7_gelu"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
VARIANTS = ("primary_paired", "source_only")


def _majority(predictions: list[str], tie_order: list[str]) -> str:
    counts = Counter(predictions)
    maximum = max(counts.values())
    tied = {label for label, count in counts.items() if count == maximum}
    for label in tie_order:
        if label in tied:
            return label
    return sorted(tied)[0]


def _metrics(entries: list[tuple[str, str]]) -> dict[str, Any]:
    index = {label: i for i, label in enumerate(CLASS_NAMES)}
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for true_label, predicted_label in entries:
        matrix[index[true_label], index[predicted_label]] += 1
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(len(CLASS_NAMES)), where=support > 0)
    precision = np.divide(np.diag(matrix), predicted, out=np.zeros(len(CLASS_NAMES)), where=predicted > 0)
    f1 = np.array(
        [0.0 if p + r == 0 else 2 * p * r / (p + r) for p, r in zip(precision, recall)]
    )
    weights = support / max(1, support.sum())
    return {
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * weights).sum()),
        "per_class_recall": [float(value) for value in recall.tolist()],
    }


def _record(
    pack: str,
    direction: str,
    variant: str,
    name: str,
    member_models: str,
    member_seeds: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pack": pack,
        "direction": direction,
        "variant": variant,
        "ensemble": name,
        "member_models": member_models,
        "member_seeds": member_seeds,
        "balanced_accuracy": round(float(metrics["balanced_accuracy"]), 6),
        "macro_f1": round(float(metrics["macro_f1"]), 6),
        "weighted_f1": round(float(metrics["weighted_f1"]), 6),
        "per_class_recall": json.dumps([round(float(value), 6) for value in metrics["per_class_recall"]]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New output directory.")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)

    predictions: dict[tuple[str, str, str, str], dict[int, dict[str, tuple[str, str]]]] = defaultdict(dict)
    for seed, report_dir in SEED_REPORTS.items():
        with (report_dir / "transfer_predictions.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            for row in csv.DictReader(stream):
                key = (row["pack"], row["direction"], row["model"], row["variant"])
                predictions[key].setdefault(seed, {})[row["sample_id"]] = (
                    row["true_class"].split("::", 1)[1],
                    row["predicted_class"].split("::", 1)[1],
                )

    rows: list[dict[str, Any]] = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            for variant in VARIANTS:
                mlp = predictions[(pack, direction, MLP, variant)]
                cnn = predictions[(pack, direction, CNN, variant)]
                sample_ids = sorted(mlp[42])
                single_metrics = []
                for source in (mlp, cnn):
                    for seed in (42, 43, 44):
                        entries = [
                            (source[seed][sample_id][0], source[seed][sample_id][1])
                            for sample_id in sample_ids
                        ]
                        single_metrics.append(_metrics(entries))
                mean_single = {
                    key: float(np.mean([metrics[key] for metrics in single_metrics]))
                    for key in ("balanced_accuracy", "macro_f1", "weighted_f1")
                }
                mean_single["per_class_recall"] = [
                    float(np.mean([metrics["per_class_recall"][class_index] for metrics in single_metrics]))
                    for class_index in range(len(CLASS_NAMES))
                ]
                rows.append(
                    _record(
                        pack,
                        direction,
                        variant,
                        "single_run_mean_2models_x_3seeds",
                        f"{MLP}+{CNN}",
                        "42;43;44",
                        mean_single,
                    )
                )
                ensembles = [
                    ("mlp_seed_ensemble_42_43_44", [(MLP, (42, 43, 44))], "seed_majority"),
                    ("cnn_seed_ensemble_42_43_44", [(CNN, (42, 43, 44))], "seed_majority"),
                    ("model_ensemble_seed42", [(MLP, (42,)), (CNN, (42,))], "model_majority"),
                    ("model_ensemble_seed43", [(MLP, (43,)), (CNN, (43,))], "model_majority"),
                    ("model_ensemble_seed44", [(MLP, (44,)), (CNN, (44,))], "model_majority"),
                    ("model_seed_ensemble_42_43_44", [(MLP, (42, 43, 44)), (CNN, (42, 43, 44))], "majority"),
                ]
                for name, members, _kind in ensembles:
                    entries: list[tuple[str, str]] = []
                    for sample_id in sample_ids:
                        true_label = mlp[42][sample_id][0]
                        pool: list[str] = []
                        for model, seeds in members:
                            source = mlp if model == MLP else cnn
                            for seed in seeds:
                                pool.append(source[seed][sample_id][1])
                        # MLP seed-42 prediction is the deterministic tie preference.
                        tie_order = [mlp[42][sample_id][1]]
                        for seed in (42, 43, 44):
                            tie_order.append(mlp[seed][sample_id][1])
                        for seed in (42, 43, 44):
                            tie_order.append(cnn[seed][sample_id][1])
                        entries.append((true_label, _majority(pool, tie_order)))
                    rows.append(
                        _record(
                            pack,
                            direction,
                            variant,
                            name,
                            "+".join(sorted({model for model, _ in members})),
                            ";".join(str(seed) for _, seeds in members for seed in seeds),
                            _metrics(entries),
                        )
                    )
    with (out / "label_free_ensemble_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"out": str(out), "rows": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
