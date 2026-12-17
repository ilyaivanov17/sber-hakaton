#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-006: rerun baseline with a time-based TRAIN embargo.

This is a sensitivity analysis, not session-independent cross-validation.
TEST is never filtered. With embargo=0, no TRAIN records are removed.
The primary baseline trainer and feature cache are not modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def nearest_test_interval_gaps(train_intervals: np.ndarray, test_intervals: np.ndarray) -> np.ndarray:
    """Minimum non-negative interval distance from each TRAIN interval to any TEST interval."""
    train = np.asarray(train_intervals, dtype=np.float64)
    test = np.asarray(test_intervals, dtype=np.float64)
    if train.ndim != 2 or train.shape[1] != 2:
        raise ValueError(f"train_intervals must have shape (n, 2), got {train.shape}")
    if test.ndim != 2 or test.shape[1] != 2 or len(test) == 0:
        raise ValueError(f"test_intervals must have non-empty shape (m, 2), got {test.shape}")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("interval bounds must be finite")
    if (train[:, 0] > train[:, 1]).any() or (test[:, 0] > test[:, 1]).any():
        raise ValueError("interval start must not exceed interval end")
    gaps = np.maximum(
        0.0,
        np.maximum(
            test[None, :, 0] - train[:, None, 1],
            train[:, None, 0] - test[None, :, 1],
        ),
    )
    return gaps.min(axis=1)


def apply_train_embargo(
    train_sample_ids: list[str],
    test_sample_ids: list[str],
    interval_map: dict[str, tuple[float, float]],
    embargo_minutes: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return retained TRAIN IDs and nearest-TEST gap records."""
    missing = sorted((set(train_sample_ids) | set(test_sample_ids)) - set(interval_map))
    if missing:
        raise ValueError(f"missing intervals for {len(missing)} fold samples; examples={missing[:5]}")
    train_bounds = np.asarray([interval_map[sid] for sid in train_sample_ids], dtype=np.float64)
    test_bounds = np.asarray([interval_map[sid] for sid in test_sample_ids], dtype=np.float64)
    nearest_gaps = nearest_test_interval_gaps(train_bounds, test_bounds)
    threshold_seconds = embargo_minutes * 60.0
    retained: list[str] = []
    records: list[dict[str, Any]] = []
    for sample_id, gap in zip(train_sample_ids, nearest_gaps):
        removed = embargo_minutes > 0 and float(gap) <= threshold_seconds
        if not removed:
            retained.append(sample_id)
        records.append({
            "sample_id": sample_id,
            "nearest_test_interval_gap_sec": float(gap),
            "nearest_test_interval_gap_minutes": float(gap) / 60.0,
            "removed_by_embargo": bool(removed),
        })
    return retained, records


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline SVC/Dummy with a TRAIN-only time embargo.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--intervals", default="reports/exp005_session_integrity/measurement_intervals.csv")
    parser.add_argument("--embargo-minutes", type=int, required=True,
                        help="0 disables filtering; positive values remove TRAIN samples near TEST intervals.")
    parser.add_argument("--out", required=True, help="Separate output directory for this EXP-006 run.")
    args = parser.parse_args()
    if args.embargo_minutes < 0:
        parser.error("--embargo-minutes must be >= 0")

    feature_dir = Path(args.feature_dir).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    intervals_path = Path(args.intervals).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    for path in (feature_dir, folds_path, config_path, intervals_path, feature_dir / "feature_manifest.csv"):
        if not path.exists():
            print(f"ERROR: required path not found: {path}", file=sys.stderr)
            return 2

    config = json.loads(config_path.read_text(encoding="utf-8"))
    fold_df = pd.read_csv(folds_path, encoding="utf-8-sig", dtype=str)
    feature_df = pd.read_csv(feature_dir / "feature_manifest.csv", encoding="utf-8-sig", dtype=str)
    interval_df = pd.read_csv(intervals_path, encoding="utf-8-sig")

    required_folds = {"fold_id", "pack", "test_date", "sample_id", "class_label", "split"}
    required_intervals = {"sample_id", "pair_start_epoch_sec", "pair_end_epoch_sec"}
    if missing := required_folds - set(fold_df.columns):
        print(f"ERROR: fold file missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    if missing := required_intervals - set(interval_df.columns):
        print(f"ERROR: intervals file missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    if interval_df["sample_id"].astype(str).duplicated().any():
        print("ERROR: duplicate sample_id in intervals file.", file=sys.stderr)
        return 2

    interval_df["sample_id"] = interval_df["sample_id"].astype(str)
    interval_map = {
        str(row.sample_id): (float(row.pair_start_epoch_sec), float(row.pair_end_epoch_sec))
        for row in interval_df.itertuples(index=False)
    }
    required_ids = set(fold_df["sample_id"].astype(str))
    missing_intervals = sorted(required_ids - set(interval_map))
    extra_intervals = sorted(set(interval_map) - required_ids)
    if missing_intervals or extra_intervals:
        print(
            f"ERROR: interval/fold mismatch; missing_intervals={len(missing_intervals)}, "
            f"extra_intervals={len(extra_intervals)}", file=sys.stderr,
        )
        return 2

    feature_df = feature_df[feature_df["status"].isin(["ok", "cached"])].copy()
    feature_map = dict(zip(feature_df["sample_id"].astype(str), feature_df["feature_file"].astype(str)))
    missing_features = sorted(required_ids - set(feature_map))
    if missing_features:
        print(f"ERROR: incomplete feature cache; missing {len(missing_features)} samples. "
              f"Examples: {missing_features[:10]}", file=sys.stderr)
        return 2

    class_order_by_pack = {
        pack: [f"{pack}::{name}" for name in config.get("classes", [])]
        for pack in sorted(fold_df["pack"].astype(str).unique())
    }
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def load_pair(sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        if sample_id in cache:
            return cache[sample_id]
        with np.load(feature_dir / feature_map[sample_id], allow_pickle=False) as archive:
            x_a = np.asarray(archive["X_A"], dtype=np.float32)
            x_b = np.asarray(archive["X_B"], dtype=np.float32)
        if x_a.shape != (36, 100) or x_b.shape != (36, 100):
            raise ValueError(f"{sample_id}: invalid cached shapes A={x_a.shape}, B={x_b.shape}")
        if not np.isfinite(x_a).all() or not np.isfinite(x_b).all():
            raise ValueError(f"{sample_id}: non-finite cached features")
        cache[sample_id] = (x_a.reshape(-1), x_b.reshape(-1))
        return cache[sample_id]

    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    fold_errors: list[dict[str, Any]] = []
    fold_count_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []

    for fold_id in sorted(fold_df["fold_id"].astype(str).unique()):
        fold = fold_df[fold_df["fold_id"].astype(str) == fold_id]
        packs = fold["pack"].astype(str).unique().tolist()
        if len(packs) != 1:
            fold_errors.append({"fold_id": fold_id, "pack": ";".join(packs),
                                "error": f"fold contains multiple Packs: {packs}"})
            continue
        pack = packs[0]
        class_order = class_order_by_pack[pack]
        train_before = fold[fold["split"].astype(str) == "TRAIN"]
        test_rows = fold[fold["split"].astype(str) == "TEST"]
        train_ids_before = train_before["sample_id"].astype(str).tolist()
        test_ids = test_rows["sample_id"].astype(str).tolist()

        try:
            retained_ids, distances = apply_train_embargo(
                train_ids_before, test_ids, interval_map, args.embargo_minutes
            )
            retained_set = set(retained_ids)
            train_rows = train_before[train_before["sample_id"].astype(str).isin(retained_set)].copy()
            exclusions = [r for r in distances if r["removed_by_embargo"]]
            for record in exclusions:
                row = train_before[train_before["sample_id"].astype(str) == record["sample_id"]].iloc[0]
                exclusion_rows.append({
                    "fold_id": fold_id, "pack": pack, "sample_id": record["sample_id"],
                    "class_label": str(row["class_label"]),
                    "nearest_test_interval_gap_sec": record["nearest_test_interval_gap_sec"],
                    "nearest_test_interval_gap_minutes": record["nearest_test_interval_gap_minutes"],
                    "embargo_minutes": args.embargo_minutes,
                })

            y_train = train_rows["class_label"].astype(str).to_numpy()
            y_test = test_rows["class_label"].astype(str).to_numpy()
            missing_train = sorted(set(class_order) - set(y_train.tolist()))
            missing_test = sorted(set(class_order) - set(y_test.tolist()))
            if missing_train or missing_test:
                raise ValueError(f"class coverage: train missing={missing_train}, test missing={missing_test}")
            if train_rows.empty or test_rows.empty:
                raise ValueError("empty TRAIN or TEST after split/embargo")

            train_items = []
            for row in train_rows.itertuples(index=False):
                x_a, x_b = load_pair(str(row.sample_id))
                train_items.append((str(row.sample_id), str(row.class_label), x_a, x_b))
            test_items = []
            for row in test_rows.itertuples(index=False):
                x_a, x_b = load_pair(str(row.sample_id))
                test_items.append((str(row.sample_id), str(row.class_label), x_a, x_b))

            train_counts = {label: int(np.sum(y_train == label)) for label in class_order}
            test_counts = {label: int(np.sum(y_test == label)) for label in class_order}
            fold_count_rows.append({
                "fold_id": fold_id, "pack": pack, "test_date": str(fold.iloc[0]["test_date"]),
                "embargo_minutes": args.embargo_minutes,
                "n_train_before": len(train_before), "n_train_removed": len(exclusions),
                "n_train_after": len(train_rows), "n_test": len(test_rows),
                "train_class_counts_json": json.dumps(train_counts, ensure_ascii=False),
                "test_class_counts_json": json.dumps(test_counts, ensure_ascii=False),
                "all_six_train_classes_present": len(missing_train) == 0,
            })

            x_train_a = np.vstack([item[2] for item in train_items])
            x_train_b = np.vstack([item[3] for item in train_items])
            x_test_a = np.vstack([item[2] for item in test_items])
            x_test_b = np.vstack([item[3] for item in test_items])
            for direction in ("A_to_B", "B_to_A", "A_to_A", "B_to_B"):
                if direction == "A_to_B":
                    x_train, x_test = x_train_a, x_test_b
                elif direction == "B_to_A":
                    x_train, x_test = x_train_b, x_test_a
                elif direction == "A_to_A":
                    x_train, x_test = x_train_a, x_test_a
                else:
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
                        "embargo_minutes": args.embargo_minutes,
                        "n_train_before": len(train_before),
                        "n_train": int(len(y_train)), "n_train_removed": len(exclusions),
                        "n_test": int(len(y_test)),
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
                                "embargo_minutes": args.embargo_minutes,
                            })
                    for item, prediction in zip(test_items, y_pred):
                        prediction_rows.append({
                            "fold_id": fold_id, "pack": pack, "direction": direction,
                            "model": model_name, "sample_id": item[0],
                            "true_label": item[1], "predicted_label": str(prediction),
                            "embargo_minutes": args.embargo_minutes,
                        })
        except Exception as exc:
            fold_errors.append({"fold_id": fold_id, "pack": pack,
                                "error": f"{type(exc).__name__}: {exc}"})

    out_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(result_rows)
    summary_df = (
        results_df.groupby(["pack", "direction", "model"], as_index=False)
        .agg(
            folds=("fold_id", "nunique"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            precision_macro_mean=("precision_macro", "mean"),
            recall_macro_mean=("recall_macro", "mean"),
            n_train_mean=("n_train", "mean"),
            n_train_removed_mean=("n_train_removed", "mean"),
        )
        if not results_df.empty else pd.DataFrame()
    )
    write_csv(out_dir / "metrics_by_fold.csv", result_rows)
    write_csv(out_dir / "metrics_summary.csv", summary_df.to_dict("records"))
    write_csv(out_dir / "predictions.csv", prediction_rows)
    write_csv(out_dir / "confusion_matrix.csv", confusion_rows)
    write_csv(out_dir / "fold_errors.csv", fold_errors, ["fold_id", "pack", "error"])
    write_csv(out_dir / "fold_sample_counts.csv", fold_count_rows)
    write_csv(out_dir / "embargo_exclusions.csv", exclusion_rows)

    lines = [
        "# EXP-006 — baseline sensitivity to temporal TRAIN embargo", "",
        f"- Embargo: **{args.embargo_minutes} minutes**",
        f"- Metric rows: **{len(results_df)}**",
        f"- Fold errors: **{len(fold_errors)}**",
        f"- Prediction rows: **{len(prediction_rows)}**",
        f"- Fold sample-count rows: **{len(fold_count_rows)}**",
        f"- TRAIN exclusion rows: **{len(exclusion_rows)}**", "",
        "## Protocol", "",
        "- Same feature cache, original date folds, SVC RBF, Dummy_prior and four directions as the baseline.",
        "- TEST is unchanged. Only TRAIN samples are filtered.",
        "- A TRAIN sample is excluded when its paired A/B interval is no farther than the embargo threshold from any TEST paired interval.",
        "- StandardScaler and classifier are fitted only on retained source-side TRAIN samples.",
        "- At 0 minutes, filtering is disabled and the run should reproduce the historical baseline.",
        "- This is a temporal-adjacency sensitivity test, not session-independent CV; full multi-day candidate sessions are not held out.", "",
        "## Mean results by Pack and direction", "",
        "| Pack | Direction | Model | Folds | Mean BA | Std BA | Mean TRAIN | Mean removed |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_df.itertuples(index=False):
        std = "" if pd.isna(row.balanced_accuracy_std) else f"{row.balanced_accuracy_std:.4f}"
        lines.append(
            f"| {row.pack} | {row.direction} | {row.model} | {row.folds} | "
            f"{row.balanced_accuracy_mean:.4f} | {std} | {row.n_train_mean:.1f} | "
            f"{row.n_train_removed_mean:.1f} |"
        )
    lines += [
        "", "## Interpretation limits", "",
        "- Compare each embargo run against the 0-minute reproduction control and the historical baseline.",
        "- A score change indicates sensitivity to nearby TRAIN samples; it does not prove or disprove dependence on a physical multi-day session.",
        "- Do not replace the primary folds until physical session identities and organizer evaluation rules are confirmed.",
        "- Do not overwrite the baseline results or feature cache.", "",
        "## Files", "",
        "- metrics_by_fold.csv / metrics_summary.csv — results.",
        "- fold_sample_counts.csv — TRAIN/TEST sizes and class counts per fold.",
        "- embargo_exclusions.csv — exact TRAIN samples removed and nearest TEST time gap.",
        "- confusion_matrix.csv / predictions.csv — prediction diagnostics.",
        "- fold_errors.csv — fold-level failures.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Metric rows: {len(results_df)}")
    print(f"Fold errors: {len(fold_errors)}")
    print(f"Prediction rows: {len(prediction_rows)}")
    print(f"TRAIN exclusions: {len(exclusion_rows)}")
    print(f"Results: {out_dir}")
    if len(fold_errors) or len(results_df) != 96 or len(fold_count_rows) != 12:
        print("ERROR: EXP-006 run incomplete; inspect fold_errors.csv and report.md.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
