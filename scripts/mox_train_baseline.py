#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train cross-sensor SVC and same-sensor diagnostic controls on local features.

Each fold is leave-one-acquisition-date-out within a Pack. A->B and B->A are
the cross-sensor transfer tasks. A->A and B->B are same-sensor controls that
help separate domain-shift problems from weak class separability. The scaler
is fitted only on the relevant source-side training fold.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _missing_feature_ids(
    required_sample_ids: list[str],
    feature_map: dict[str, str],
) -> list[str]:
    """Return fold sample IDs unavailable in the selected feature manifest."""
    return sorted({str(sample_id) for sample_id in required_sample_ids} - set(feature_map))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the SVC cross-sensor baseline.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--out", default="reports/baseline/model_results")
    args = parser.parse_args()

    feature_dir = Path(args.feature_dir).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    feature_manifest_path = feature_dir / "feature_manifest.csv"

    for path in (feature_dir, folds_path, config_path, feature_manifest_path):
        if not path.exists():
            print(f"ERROR: required path not found: {path}", file=sys.stderr)
            return 2

    config = json.loads(config_path.read_text(encoding="utf-8"))
    fold_df = pd.read_csv(folds_path, encoding="utf-8-sig", dtype=str)
    feature_df = pd.read_csv(feature_manifest_path, encoding="utf-8-sig", dtype=str)
    feature_df = feature_df[feature_df["status"].isin(["ok", "cached"])].copy()
    feature_map = dict(zip(feature_df["sample_id"], feature_df["feature_file"]))

    required_sample_ids = fold_df["sample_id"].astype(str).unique().tolist()
    missing_feature_ids = _missing_feature_ids(required_sample_ids, feature_map)
    if missing_feature_ids:
        examples = ", ".join(missing_feature_ids[:10])
        print(
            "ERROR: incomplete feature cache. "
            f"{len(missing_feature_ids)}/{len(required_sample_ids)} CV samples are missing. "
            "Build the full feature cache (do not use --max-samples) before training. "
            f"Examples: {examples}",
            file=sys.stderr,
        )
        return 2

    class_order_by_pack = {
        pack: [f"{pack}::{name}" for name in config.get("classes", [])]
        for pack in sorted(fold_df["pack"].unique())
    }
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def load_pair(sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        if sample_id in cache:
            return cache[sample_id]
        if sample_id not in feature_map:
            raise FileNotFoundError("feature extraction failed or sample is absent from feature_manifest.csv")
        with np.load(feature_dir / feature_map[sample_id], allow_pickle=False) as archive:
            x_a = np.asarray(archive["X_A"], dtype=np.float32)
            x_b = np.asarray(archive["X_B"], dtype=np.float32)
        if x_a.shape != (36, 100) or x_b.shape != (36, 100):
            raise ValueError(f"invalid cached shapes A={x_a.shape}, B={x_b.shape}")
        if not np.isfinite(x_a).all() or not np.isfinite(x_b).all():
            raise ValueError("non-finite feature cache")
        cache[sample_id] = (x_a.reshape(-1), x_b.reshape(-1))
        return cache[sample_id]

    result_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    fold_errors: list[dict[str, object]] = []

    for fold_id in sorted(fold_df["fold_id"].unique()):
        fold = fold_df[fold_df["fold_id"] == fold_id]
        pack = str(fold.iloc[0]["pack"])
        class_order = class_order_by_pack[pack]
        train_rows = fold[fold["split"] == "TRAIN"]
        test_rows = fold[fold["split"] == "TEST"]

        try:
            train_items = []
            for row in train_rows.itertuples(index=False):
                x_a, x_b = load_pair(str(row.sample_id))
                train_items.append((str(row.sample_id), str(row.class_label), x_a, x_b))
            test_items = []
            for row in test_rows.itertuples(index=False):
                x_a, x_b = load_pair(str(row.sample_id))
                test_items.append((str(row.sample_id), str(row.class_label), x_a, x_b))

            y_train = np.asarray([item[1] for item in train_items], dtype=str)
            y_test = np.asarray([item[1] for item in test_items], dtype=str)
            missing_train = sorted(set(class_order) - set(y_train.tolist()))
            missing_test = sorted(set(class_order) - set(y_test.tolist()))
            if missing_train or missing_test:
                raise ValueError(
                    f"class coverage after feature extraction: train missing={missing_train}, test missing={missing_test}"
                )

            for direction in ("A_to_B", "B_to_A", "A_to_A", "B_to_B"):
                x_train_a = np.vstack([item[2] for item in train_items])
                x_train_b = np.vstack([item[3] for item in train_items])
                x_test_a = np.vstack([item[2] for item in test_items])
                x_test_b = np.vstack([item[3] for item in test_items])

                if direction == "A_to_B":
                    x_train, x_test = x_train_a, x_test_b
                elif direction == "B_to_A":
                    x_train, x_test = x_train_b, x_test_a
                elif direction == "A_to_A":
                    x_train, x_test = x_train_a, x_test_a
                else:  # B_to_B
                    x_train, x_test = x_train_b, x_test_b

                models = {
                    "SVC_RBF": Pipeline([
                        ("scaler", StandardScaler()),
                        ("classifier", SVC(
                            kernel=str(config["baseline_model"].get("kernel", "rbf")),
                            C=float(config["baseline_model"].get("C", 1.0)),
                            gamma=config["baseline_model"].get("gamma", "scale"),
                            class_weight=config["baseline_model"].get("class_weight", "balanced"),
                        )),
                    ]),
                    "Dummy_prior": DummyClassifier(strategy="prior"),
                }

                for model_name, model in models.items():
                    model.fit(x_train, y_train)
                    y_pred = model.predict(x_test)
                    result_rows.append({
                        "fold_id": fold_id, "pack": pack,
                        "test_date": str(fold.iloc[0]["test_date"]),
                        "direction": direction, "model": model_name,
                        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
                        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                        "precision_macro": float(precision_score(
                            y_test, y_pred, labels=class_order, average="macro", zero_division=0
                        )),
                        "recall_macro": float(recall_score(
                            y_test, y_pred, labels=class_order, average="macro", zero_division=0
                        )),
                    })
                    cm = confusion_matrix(y_test, y_pred, labels=class_order)
                    for i, true_label in enumerate(class_order):
                        for j, predicted_label in enumerate(class_order):
                            confusion_rows.append({
                                "fold_id": fold_id, "pack": pack, "direction": direction,
                                "model": model_name, "true_label": true_label,
                                "predicted_label": predicted_label, "count": int(cm[i, j]),
                            })
                    for item, prediction in zip(test_items, y_pred):
                        prediction_rows.append({
                            "fold_id": fold_id, "pack": pack, "direction": direction,
                            "model": model_name, "sample_id": item[0],
                            "true_label": item[1], "predicted_label": str(prediction),
                        })
        except Exception as exc:
            fold_errors.append({
                "fold_id": fold_id, "pack": pack,
                "error": f"{type(exc).__name__}: {exc}",
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(result_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    confusion_df = pd.DataFrame(confusion_rows)
    errors_df = pd.DataFrame(fold_errors)
    results_df.to_csv(out_dir / "metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    confusion_df.to_csv(out_dir / "confusion_matrix.csv", index=False, encoding="utf-8-sig")
    errors_df.to_csv(out_dir / "fold_errors.csv", index=False, encoding="utf-8-sig")

    if not results_df.empty:
        summary_df = (
            results_df.groupby(["pack", "direction", "model"], as_index=False)
            .agg(
                folds=("fold_id", "nunique"),
                balanced_accuracy_mean=("balanced_accuracy", "mean"),
                balanced_accuracy_std=("balanced_accuracy", "std"),
                precision_macro_mean=("precision_macro", "mean"),
                recall_macro_mean=("recall_macro", "mean"),
            )
        )
    else:
        summary_df = pd.DataFrame(columns=[
            "pack", "direction", "model", "folds", "balanced_accuracy_mean",
            "balanced_accuracy_std", "precision_macro_mean", "recall_macro_mean",
        ])
    summary_df.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Cross-sensor baseline results",
        "",
        f"- Fold results: **{len(results_df)}**",
        f"- Prediction rows: **{len(predictions_df)}**",
        f"- Fold errors: **{len(errors_df)}**",
        "",
        "The same date-blocked folds were used in both transfer directions. StandardScaler is fitted only on the source-side TRAIN fold.",
        "",
        "| Pack | Direction | Model | Folds | Mean BA | Std BA | Macro precision | Macro recall |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_df.itertuples(index=False):
        std = "" if pd.isna(row.balanced_accuracy_std) else f"{row.balanced_accuracy_std:.4f}"
        lines.append(
            f"| {row.pack} | {row.direction} | {row.model} | {row.folds} | "
            f"{row.balanced_accuracy_mean:.4f} | {std} | "
            f"{row.precision_macro_mean:.4f} | {row.recall_macro_mean:.4f} |"
        )
    lines += [
        "",
        "## Interpretation notes",
        "",
        "- A_to_B and B_to_A are the cross-sensor transfer tasks; compare SVC_RBF against Dummy_prior.",
        "- A_to_A and B_to_B are same-sensor diagnostic controls, not cross-sensor transfer scores.",
        "- If same-sensor BA is high but cross-sensor BA is low, domain shift is the main suspect. If both are low, inspect labels, features and preprocessing first.",
        "- Inspect per-fold metrics, predictions and confusion_matrix.csv before drawing conclusions.",
        "- Results are exploratory until the reconstructed feature pipeline is checked against the organizers' original notebook and the exp-pair map is confirmed.",
        "- Do not pool class labels across Packs.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Metric rows: {len(results_df)}")
    print(f"Fold errors: {len(errors_df)}")
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
