#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-009: fold-local, source-TRAIN-only channel ablation."""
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

PHASES = (("cooling", 0, 17), ("heating", 18, 35))
CHANNELS = tuple(f"R{i}" for i in range(1, 18))
MIN_VALID_POINTS = 3
MIN_CLASS_SAMPLES = 5
EPS = 1e-12
VARIANTS = (("train_top2", 2), ("train_all_scored", 0))
DIRECTIONS = (
    ("A_to_B", "A", "B"), ("B_to_A", "B", "A"),
    ("A_to_A", "A", "A"), ("B_to_B", "B", "B"),
)


def read_table(path: Path, required: set[str], description: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{description} missing columns: {sorted(missing)}")
    return frame


def load_inputs(feature_dir: Path, folds_path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    manifest = read_table(
        feature_dir / "feature_manifest.csv",
        {"sample_id", "pack", "class_label", "feature_file", "status"},
        "Feature manifest",
    )
    manifest = manifest[manifest["status"].isin(["ok", "cached"])].copy()
    if manifest.empty or manifest["sample_id"].duplicated().any():
        raise ValueError("Feature manifest must be non-empty with unique sample_id values.")

    folds = read_table(
        folds_path,
        {"sample_id", "pack", "class_label", "fold_id", "test_date", "split"},
        "Fold assignments",
    )
    folds["split"] = folds["split"].astype(str).str.upper()
    if not folds["split"].isin(["TRAIN", "TEST"]).all():
        raise ValueError("Fold assignments contain unknown split values.")
    if folds.duplicated(["fold_id", "sample_id"]).any():
        raise ValueError("Duplicate sample_id within a fold.")
    if folds[["sample_id", "pack", "class_label", "fold_id", "test_date", "split"]].isna().any().any():
        raise ValueError("Fold assignments contain missing required values.")

    test_meta = folds[folds["split"].eq("TEST")][
        ["sample_id", "pack", "class_label", "fold_id", "test_date"]
    ].copy()
    if test_meta.empty or test_meta["sample_id"].duplicated().any():
        raise ValueError("Each measurement must occur in exactly one TEST fold.")

    required_ids = set(folds["sample_id"].astype(str))
    available_ids = set(manifest["sample_id"].astype(str))
    missing_ids = sorted(required_ids - available_ids)
    if missing_ids:
        raise ValueError(f"Incomplete feature cache: {len(missing_ids)} missing; examples={missing_ids[:5]}")

    selected = manifest[manifest["sample_id"].isin(required_ids)].copy()
    joined = selected.merge(
        test_meta, on="sample_id", how="inner", suffixes=("_manifest", "_fold"),
        validate="one_to_one",
    )
    for field in ("pack", "class_label"):
        left = joined[f"{field}_manifest"].astype(str).reset_index(drop=True)
        right = joined[f"{field}_fold"].astype(str).reset_index(drop=True)
        if not left.equals(right):
            raise ValueError(f"Feature manifest and TEST folds disagree on {field}.")

    feature_map = dict(zip(manifest["sample_id"].astype(str), manifest["feature_file"].astype(str)))
    missing_files = [
        str(feature_dir / Path(relative))
        for sample_id, relative in feature_map.items()
        if sample_id in required_ids and not (feature_dir / Path(relative)).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(f"{len(missing_files)} cache files missing; examples={missing_files[:5]}")
    return folds, feature_map


def load_pair(feature_dir: Path, feature_file: str, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(feature_dir / Path(feature_file), allow_pickle=False) as archive:
        if "X_A" not in archive or "X_B" not in archive:
            raise ValueError(f"{sample_id}: NPZ must contain X_A and X_B.")
        x_a = np.asarray(archive["X_A"], dtype=np.float32)
        x_b = np.asarray(archive["X_B"], dtype=np.float32)
    for sensor, tensor in (("A", x_a), ("B", x_b)):
        if tensor.shape != (36, 100) or not np.isfinite(tensor).all():
            raise ValueError(f"{sample_id}: invalid shape or non-finite features for sensor {sensor}.")
        for mask_index in (17, 35):
            mask = tensor[mask_index]
            if np.any((mask < -EPS) | (mask > 1.0 + EPS)):
                raise ValueError(f"{sample_id}: sensor {sensor} mask outside [0,1].")
    return x_a, x_b


def channel_score(
    train_items: list[tuple[str, str, np.ndarray, np.ndarray]],
    source_sensor: str,
    class_order: list[str],
    value_row: int,
    mask_row: int,
) -> float:
    by_class: dict[str, list[float]] = {label: [] for label in class_order}
    for _, label, x_a, x_b in train_items:
        tensor = x_a if source_sensor == "A" else x_b
        mask = tensor[mask_row] > 0.5
        values = tensor[value_row, mask]
        if values.size >= MIN_VALID_POINTS:
            by_class[label].append(float(np.median(values)))
    if any(len(by_class[label]) < MIN_CLASS_SAMPLES for label in class_order):
        return float("nan")

    medians, within_iqrs = [], []
    for label in class_order:
        values = np.asarray(by_class[label], dtype=np.float64)
        q25, q75 = np.quantile(values, [0.25, 0.75])
        medians.append(float(np.median(values)))
        within_iqrs.append(float(q75 - q25))
    within = float(np.median(within_iqrs))
    if not np.isfinite(within) or within <= EPS:
        return float("nan")
    score = (max(medians) - min(medians)) / within
    return float(score) if np.isfinite(score) else float("nan")


def select_top_channels(
    train_items: list[tuple[str, str, np.ndarray, np.ndarray]],
    source_sensor: str,
    class_order: list[str],
    k: int,
) -> tuple[dict[str, list[int]], list[dict[str, Any]]]:
    """Rank channels by source-sensor TRAIN labels only, independently per phase."""
    if source_sensor not in {"A", "B"} or k not in {0, 2}:
        raise ValueError("source_sensor must be A/B and k must be 0 (all scored) or 2.")
    selections: dict[str, list[int]] = {}
    audit_rows: list[dict[str, Any]] = []
    for phase, value_start, mask_index in PHASES:
        scored = []
        for channel_index, channel in enumerate(CHANNELS):
            score = channel_score(
                train_items, source_sensor, class_order,
                value_start + channel_index, mask_index,
            )
            if np.isfinite(score):
                scored.append((channel_index, channel, score))
        scored.sort(key=lambda item: (-item[2], item[0]))
        required = 2 if k == 0 else k
        if len(scored) < required:
            raise ValueError(
                f"{source_sensor}/{phase}: only {len(scored)} channels have finite "
                f"TRAIN scores; at least {required} are required."
            )
        chosen = scored if k == 0 else scored[:k]
        selections[phase] = [item[0] for item in chosen]
        for rank, (channel_index, channel, score) in enumerate(chosen, start=1):
            audit_rows.append({
                "phase": phase, "source_sensor": source_sensor, "channel": channel,
                "channel_index_zero_based": channel_index, "train_selection_rank": rank,
                "train_between_within_score": float(score),
                "selection_scope": "source_sensor_labeled_TRAIN_only",
            })
    return selections, audit_rows


def feature_vector(tensor: np.ndarray, selections: dict[str, list[int]] | None = None) -> np.ndarray:
    if tensor.shape != (36, 100):
        raise ValueError(f"Expected (36,100), got {tensor.shape}.")
    if selections is None:
        return tensor.reshape(-1).astype(np.float32, copy=True)
    rows: list[int] = []
    for phase, value_start, mask_index in PHASES:
        if phase not in selections or not selections[phase]:
            raise ValueError(f"Missing selected channels for {phase}.")
        indices = selections[phase]
        if len(set(indices)) != len(indices) or any(i < 0 or i >= 17 for i in indices):
            raise ValueError(f"Invalid channel indices for {phase}: {indices}")
        rows.extend(value_start + i for i in indices)
        rows.append(mask_index)
    return tensor[rows, :].reshape(-1).astype(np.float32, copy=True)


def make_model(model_name: str, config: dict[str, Any]):
    if model_name == "Dummy_prior":
        return DummyClassifier(strategy="prior")
    model_cfg = config.get("baseline_model", {})
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel=str(model_cfg.get("kernel", "rbf")),
            C=float(model_cfg.get("C", 1.0)),
            gamma=model_cfg.get("gamma", "scale"),
            class_weight=model_cfg.get("class_weight", "balanced"),
        )),
    ])


def compare_baseline_reference(results: pd.DataFrame, reference_path: Path) -> tuple[int, float | None]:
    if not reference_path.is_file():
        return 0, None
    reference = read_table(
        reference_path,
        {"fold_id", "pack", "direction", "model", "balanced_accuracy"},
        "Baseline metrics reference",
    )
    current = results[results["variant"].eq("baseline_full")].copy()
    keys = ["fold_id", "pack", "direction", "model"]
    reference["balanced_accuracy"] = pd.to_numeric(reference["balanced_accuracy"], errors="coerce")
    current["balanced_accuracy"] = pd.to_numeric(current["balanced_accuracy"], errors="coerce")
    merged = current.merge(
        reference[keys + ["balanced_accuracy"]],
        on=keys, how="inner", suffixes=("_exp009", "_baseline"), validate="one_to_one",
    )
    if merged.empty:
        return 0, None
    delta = (merged["balanced_accuracy_exp009"] - merged["balanced_accuracy_baseline"]).abs()
    return int(len(merged)), float(delta.max())


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the EXP-009 train-only channel ablation.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--baseline-metrics", default="reports/baseline/model_results_with_controls/metrics_by_fold.csv")
    parser.add_argument("--out", default="reports/exp009_channel_ablation")
    parser.add_argument("--max-folds", type=int, default=0, help="Smoke-test limit; 0 processes all folds.")
    args = parser.parse_args()
    if args.max_folds < 0:
        print("ERROR: --max-folds must be >= 0.", file=sys.stderr)
        return 2

    feature_dir = Path(args.feature_dir).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    baseline_path = Path(args.baseline_metrics).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    try:
        for path in (feature_dir, folds_path, config_path):
            if not path.exists():
                raise FileNotFoundError(f"Required path not found: {path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        folds_df, feature_map = load_inputs(feature_dir, folds_path)
        fold_ids = sorted(folds_df["fold_id"].unique())
        if args.max_folds:
            fold_ids = fold_ids[:args.max_folds]
        if not fold_ids:
            raise ValueError("No folds selected.")

        class_order_by_pack = {
            pack: [f"{pack}::{name}" for name in config.get("classes", [])]
            for pack in sorted(folds_df["pack"].unique())
        }
        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def cached_pair(sample_id: str) -> tuple[np.ndarray, np.ndarray]:
            if sample_id not in cache:
                cache[sample_id] = load_pair(feature_dir, feature_map[sample_id], sample_id)
            return cache[sample_id]

        metric_rows, prediction_rows, confusion_rows = [], [], []
        selection_rows, error_rows = [], []

        for fold_index, fold_id in enumerate(fold_ids, start=1):
            fold = folds_df[folds_df["fold_id"].eq(fold_id)]
            packs = fold["pack"].unique().tolist()
            if len(packs) != 1:
                error_rows.append({
                    "fold_id": fold_id, "pack": "", "direction": "all",
                    "variant": "all", "model": "all", "error": f"Expected one Pack, got {packs}",
                })
                continue
            pack = str(packs[0])
            train_rows, test_rows = fold[fold["split"].eq("TRAIN")], fold[fold["split"].eq("TEST")]
            try:
                train_items = []
                for row in train_rows.itertuples(index=False):
                    xa, xb = cached_pair(str(row.sample_id))
                    train_items.append((str(row.sample_id), str(row.class_label), xa, xb))
                test_items = []
                for row in test_rows.itertuples(index=False):
                    xa, xb = cached_pair(str(row.sample_id))
                    test_items.append((str(row.sample_id), str(row.class_label), xa, xb))
                y_train = np.asarray([item[1] for item in train_items], dtype=str)
                y_test = np.asarray([item[1] for item in test_items], dtype=str)
                class_order = class_order_by_pack[pack]
                missing_train = sorted(set(class_order) - set(y_train.tolist()))
                missing_test = sorted(set(class_order) - set(y_test.tolist()))
                if missing_train or missing_test:
                    raise ValueError(f"Class coverage missing: TRAIN={missing_train}, TEST={missing_test}")
            except Exception as exc:
                error_rows.append({
                    "fold_id": fold_id, "pack": pack, "direction": "all",
                    "variant": "all", "model": "all", "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            for direction, source_sensor, target_sensor in DIRECTIONS:
                source_index = 2 if source_sensor == "A" else 3
                target_index = 2 if target_sensor == "A" else 3
                variants: list[tuple[str, dict[str, list[int]] | None]] = [("baseline_full", None)]
                for variant_name, k in VARIANTS:
                    try:
                        selections, selected_audit = select_top_channels(
                            train_items, source_sensor, class_order, k
                        )
                        variants.append((variant_name, selections))
                        for item in selected_audit:
                            selection_rows.append({
                                "pack": pack, "fold_id": fold_id,
                                "direction": direction, "variant": variant_name, **item,
                            })
                    except Exception as exc:
                        error_rows.append({
                            "fold_id": fold_id, "pack": pack, "direction": direction,
                            "variant": variant_name, "model": "all",
                            "error": f"{type(exc).__name__}: {exc}",
                        })

                for variant_name, selections in variants:
                    try:
                        x_train = np.vstack([
                            feature_vector(item[source_index], selections) for item in train_items
                        ])
                        x_test = np.vstack([
                            feature_vector(item[target_index], selections) for item in test_items
                        ])
                        selected_cooling = (
                            ",".join(CHANNELS[i] for i in selections["cooling"]) if selections else "ALL"
                        )
                        selected_heating = (
                            ",".join(CHANNELS[i] for i in selections["heating"]) if selections else "ALL"
                        )
                        for model_name in ("SVC_RBF", "Dummy_prior"):
                            model = make_model(model_name, config)
                            model.fit(x_train, y_train)
                            y_pred = model.predict(x_test)
                            metric_rows.append({
                                "fold_id": fold_id, "pack": pack,
                                "test_date": str(fold.iloc[0]["test_date"]),
                                "direction": direction, "variant": variant_name,
                                "model": model_name, "n_train": int(len(y_train)),
                                "n_test": int(len(y_test)), "n_features": int(x_train.shape[1]),
                                "selected_cooling": selected_cooling,
                                "selected_heating": selected_heating,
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
                                        "variant": variant_name, "model": model_name,
                                        "true_label": true_label, "predicted_label": predicted_label,
                                        "count": int(cm[i, j]),
                                    })
                            for item, prediction in zip(test_items, y_pred):
                                prediction_rows.append({
                                    "fold_id": fold_id, "pack": pack, "direction": direction,
                                    "variant": variant_name, "model": model_name,
                                    "sample_id": item[0], "true_label": item[1],
                                    "predicted_label": str(prediction),
                                })
                    except Exception as exc:
                        error_rows.append({
                            "fold_id": fold_id, "pack": pack, "direction": direction,
                            "variant": variant_name, "model": "all",
                            "error": f"{type(exc).__name__}: {exc}",
                        })
            print(f"Processed fold {fold_index}/{len(fold_ids)}: {fold_id}")

        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df = pd.DataFrame(metric_rows)
        predictions_df = pd.DataFrame(prediction_rows)
        confusion_df = pd.DataFrame(confusion_rows)
        selections_df = pd.DataFrame(selection_rows)
        errors_df = pd.DataFrame(error_rows)
        metrics_df.to_csv(out_dir / "metrics_by_fold.csv", index=False, encoding="utf-8-sig")
        predictions_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
        confusion_df.to_csv(out_dir / "confusion_matrix.csv", index=False, encoding="utf-8-sig")
        selections_df.to_csv(out_dir / "selected_channels_by_fold.csv", index=False, encoding="utf-8-sig")
        errors_df.to_csv(out_dir / "fold_errors.csv", index=False, encoding="utf-8-sig")

        if not metrics_df.empty:
            summary_df = metrics_df.groupby(
                ["pack", "direction", "variant", "model"], as_index=False
            ).agg(
                folds=("fold_id", "nunique"),
                balanced_accuracy_mean=("balanced_accuracy", "mean"),
                balanced_accuracy_std=("balanced_accuracy", "std"),
                precision_macro_mean=("precision_macro", "mean"),
                recall_macro_mean=("recall_macro", "mean"),
                mean_n_features=("n_features", "mean"),
            )
        else:
            summary_df = pd.DataFrame()
        summary_df.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

        reference_rows, reference_delta = compare_baseline_reference(metrics_df, baseline_path)
        lines = [
            "# EXP-009 - fold-local source-TRAIN channel ablation", "",
            f"- Folds processed: **{len(fold_ids)}**",
            f"- Metric rows: **{len(metrics_df)}**",
            f"- Prediction rows: **{len(predictions_df)}**",
            f"- Confusion-matrix cells: **{len(confusion_df)}**",
            f"- Selected-channel audit rows: **{len(selections_df)}**",
            f"- Fold/variant errors: **{len(errors_df)}**",
            "",
            "## Protocol",
            "",
            "- baseline_full uses the unchanged 36x100 tensor flattened to 3,600 features.",
            "- train_top2 selects the two strongest channels; train_all_scored retains every channel with a finite score (at least two per phase). Both are selected independently for cooling/heating from source-sensor TRAIN labels only within each fold.",
            "- Selection score is range of six class medians divided by median within-class IQR of per-measurement channel medians; each class needs at least five valid TRAIN measurements.",
            "- Selected physical channel IDs are applied unchanged to source TRAIN and target TEST; one phase validity-mask row is retained for each phase.",
            "- StandardScaler and SVC are fitted only on source TRAIN. A_to_B/B_to_A are transfer tasks; A_to_A/B_to_B are controls.",
            "- Dummy_prior is included as a feature-independent control.",
            "- No production preprocessing, feature cache or baseline file is modified.",
            "",
            "## Metrics summary",
            "",
            "| Pack | Direction | Variant | Model | Folds | Mean BA | SD BA | Features |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        for row in summary_df.itertuples(index=False):
            sd = "" if pd.isna(row.balanced_accuracy_std) else f"{row.balanced_accuracy_std:.4f}"
            lines.append(
                f"| {row.pack} | {row.direction} | {row.variant} | {row.model} | "
                f"{row.folds} | {row.balanced_accuracy_mean:.4f} | {sd} | {row.mean_n_features:.0f} |"
            )
        lines += ["", "## Baseline parity check", ""]
        if reference_delta is None:
            lines.append(f"No comparison performed; baseline reference not found or no matching rows: {baseline_path}.")
        else:
            lines.append(
                f"Compared **{reference_rows}** baseline_full rows with saved EXP-001 metrics; "
                f"maximum absolute BA difference = **{reference_delta:.12g}**."
            )
            lines.append("Zero difference confirms the unchanged full-feature branch reproduces saved baseline on matched folds.")
        lines += [
            "",
            "## Interpretation limits",
            "",
            "- Selection is fold-local and source-sensor TRAIN-only; target TEST labels and target TRAIN features do not determine selected channels.",
            "- A higher mean alone is insufficient: inspect every fold, both transfer directions and Pack-specific results.",
            "- The univariate selection score can be unstable when within-class IQR is small; review selected_channels_by_fold.csv.",
            "- Each Pack has only 2-4 date folds; fold means are not precise population estimates.",
            "- Physical A/B pairings, class semantics and inference-time sensor availability remain unconfirmed.",
            "- The reconstructed preprocessing still requires comparison with the organizers' original notebook.",
            "- No raw CSV, NPZ cache or feature tensor is written to the report directory.",
        ]
        (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Metric rows: {len(metrics_df)}")
        print(f"Fold errors: {len(errors_df)}")
        print(f"Predictions: {len(predictions_df)}")
        print(f"Results: {out_dir}")
        return 0 if errors_df.empty else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
