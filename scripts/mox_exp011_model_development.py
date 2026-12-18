#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-011: nested, date-aware model comparison for cross-sensor transfer."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

try:
    from scripts.mox_exp009_channel_ablation import (
        DIRECTIONS,
        CHANNELS,
        feature_vector,
        load_inputs,
        load_pair,
        read_table,
        select_top_channels,
    )
except ModuleNotFoundError:
    from mox_exp009_channel_ablation import (
        DIRECTIONS,
        CHANNELS,
        feature_vector,
        load_inputs,
        load_pair,
        read_table,
        select_top_channels,
    )


VARIANTS = ("baseline_full", "train_top2")
MODEL_NAMES = ("SVC_RBF_baseline", "SVC_RBF_tuned", "LinearSVC_fixed", "ExtraTrees")
SENSOR_INDEX = {"A": 2, "B": 3}
ATOL = 1e-12
RBF_C_GRID = (0.1, 1.0, 10.0, 100.0)
RBF_GAMMA_GRID = ("scale", 1e-4, 1e-3, 1e-2)


def measurement_date_from_id(sample_id: str) -> str:
    """Extract the acquisition date from the stable sample_id timestamp suffix."""
    match = re.search(r"__(\d{8})(?:_|$)", str(sample_id))
    if not match:
        raise ValueError(f"Cannot extract YYYYMMDD acquisition date from sample_id={sample_id!r}")
    value = match.group(1)
    return f"{value[:4]}-{value[4:6]}-{value[6:8]}"


def date_group_splits(sample_ids: list[str]) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Leave one TRAIN acquisition date out inside the outer TRAIN partition."""
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Inner-CV sample IDs must be unique.")
    groups = np.asarray([measurement_date_from_id(x) for x in sample_ids], dtype=str)
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return [], n_groups
    splitter = GroupKFold(n_splits=n_groups)
    dummy = np.zeros(len(sample_ids), dtype=np.int8)
    return list(splitter.split(dummy, groups=groups)), n_groups


def make_estimator(model_name: str, params: dict[str, Any], config: dict[str, Any]):
    model_cfg = config.get("baseline_model", {})
    if model_name in {"SVC_RBF_baseline", "SVC_RBF_tuned"}:
        if model_name == "SVC_RBF_baseline":
            c_value = float(model_cfg.get("C", 1.0))
            gamma_value = model_cfg.get("gamma", "scale")
        else:
            c_value = float(params["C"])
            gamma_value = params["gamma"]
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=c_value,
                gamma=gamma_value,
                class_weight=model_cfg.get("class_weight", "balanced"),
            )),
        ])
    if model_name == "LinearSVC_fixed":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(
                C=float(params.get("C", 1.0)),
                class_weight="balanced",
                max_iter=20000,
                tol=1e-3,
                dual=True,
                random_state=int(config.get("seed", 42)),
            )),
        ])
    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=int(config.get("seed", 42)),
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def candidate_grid(model_name: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Small predeclared TRAIN-only search spaces."""
    if model_name == "SVC_RBF_tuned":
        model_cfg = config.get("baseline_model", {})
        c_values = list(dict.fromkeys([float(model_cfg.get("C", 1.0)), *RBF_C_GRID]))
        gamma_values = list(dict.fromkeys([model_cfg.get("gamma", "scale"), *RBF_GAMMA_GRID]))
        return [{"C": c, "gamma": gamma} for c in c_values for gamma in gamma_values]
    raise ValueError(f"No parameter grid for {model_name}")


def build_inner_data(
    train_items: list[tuple[str, str, np.ndarray, np.ndarray]],
    source_sensor: str,
    class_order: list[str],
    variant: str,
) -> tuple[list[dict[str, Any]], int, str]:
    """Build leakage-safe inner folds, redoing train_top2 selection inside each split."""
    splits, n_groups = date_group_splits([item[0] for item in train_items])
    if n_groups < 2:
        return [], n_groups, "fewer_than_two_acquisition_dates_in_outer_train"

    y_all = np.asarray([item[1] for item in train_items], dtype=str)
    inner_data: list[dict[str, Any]] = []
    skipped_reasons: list[str] = []
    for train_idx, valid_idx in splits:
        inner_train = [train_items[int(i)] for i in train_idx]
        inner_valid = [train_items[int(i)] for i in valid_idx]
        y_train = np.asarray([item[1] for item in inner_train], dtype=str)
        y_valid = np.asarray([item[1] for item in inner_valid], dtype=str)
        if set(y_train) != set(class_order) or set(y_valid) != set(class_order):
            skipped_reasons.append("inner_split_missing_one_or_more_classes")
            continue
        selections = None
        if variant == "train_top2":
            try:
                selections, _ = select_top_channels(inner_train, source_sensor, class_order, 2)
            except Exception as exc:
                skipped_reasons.append(f"inner_top2_selection_failed:{type(exc).__name__}")
                continue
        source_index = SENSOR_INDEX[source_sensor]
        x_train = np.vstack([feature_vector(item[source_index], selections) for item in inner_train])
        x_valid = np.vstack([feature_vector(item[source_index], selections) for item in inner_valid])
        train_dates = sorted({measurement_date_from_id(item[0]) for item in inner_train})
        valid_dates = sorted({measurement_date_from_id(item[0]) for item in inner_valid})
        inner_data.append({
            "x_train": x_train, "y_train": y_train,
            "x_valid": x_valid, "y_valid": y_valid,
            "inner_train_dates": train_dates,
            "inner_validation_dates": valid_dates,
        })

    if len(inner_data) != len(splits):
        reason = ";".join(sorted(set(skipped_reasons))) or "incomplete_inner_cv"
        return [], n_groups, reason
    return inner_data, n_groups, "ok"


def tune_parameters(
    model_name: str,
    inner_data: list[dict[str, Any]],
    n_inner_groups: int,
    fallback: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], float | None, str, int, int]:
    """Select parameters using only date-blocked inner folds from outer TRAIN."""
    grid = candidate_grid(model_name, config)
    if not inner_data:
        return fallback, None, "fallback_no_valid_inner_date_cv", 0, len(grid)

    best_params: dict[str, Any] | None = None
    best_score = -np.inf
    for params in grid:
        scores = []
        for split in inner_data:
            estimator = make_estimator(model_name, params, config)
            estimator.fit(split["x_train"], split["y_train"])
            predicted = estimator.predict(split["x_valid"])
            score = recall_score(
                split["y_valid"], predicted, labels=sorted(set(split["y_train"])),
                average="macro", zero_division=0,
            )
            scores.append(float(score))
        mean_score = float(np.mean(scores))
        if mean_score > best_score + ATOL:
            best_score = mean_score
            best_params = dict(params)

    if best_params is None:
        return fallback, None, "fallback_search_failed", len(inner_data), len(grid)
    status = "tuned_inner_date_cv"
    return best_params, best_score, status, len(inner_data), len(grid)


def metric_row(
    pack: str, fold_id: str, test_date: str, direction: str, variant: str,
    model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
    n_train: int, n_features: int, params: dict[str, Any], tuning_status: str,
) -> dict[str, Any]:
    classes = sorted(set(y_true.tolist()))
    return {
        "pack": pack, "fold_id": fold_id, "test_date": test_date,
        "direction": direction, "variant": variant, "model": model_name,
        "n_train": int(n_train), "n_test": int(len(y_true)),
        "n_features": int(n_features),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "params_json": json.dumps(params, sort_keys=True, default=str),
        "tuning_status": tuning_status,
    }


def compare_baseline_reference(results: pd.DataFrame, reference_path: Path) -> tuple[int, float | None]:
    if not reference_path.is_file():
        return 0, None
    reference = read_table(
        reference_path,
        {"fold_id", "pack", "direction", "model", "balanced_accuracy"},
        "Baseline metrics reference",
    )
    current = results[
        results["variant"].eq("baseline_full") &
        results["model"].eq("SVC_RBF_baseline")
    ].copy()
    reference = reference[
        reference["model"].eq("SVC_RBF")
    ].copy()
    keys = ["fold_id", "pack", "direction"]
    reference["balanced_accuracy"] = pd.to_numeric(reference["balanced_accuracy"], errors="coerce")
    current["balanced_accuracy"] = pd.to_numeric(current["balanced_accuracy"], errors="coerce")
    merged = current.merge(
        reference[keys + ["balanced_accuracy"]],
        on=keys, how="inner", suffixes=("_exp011", "_baseline"), validate="one_to_one",
    )
    if merged.empty:
        return 0, None
    delta = (merged["balanced_accuracy_exp011"] - merged["balanced_accuracy_baseline"]).abs()
    return int(len(merged)), float(delta.max())


def build_report(
    metrics: pd.DataFrame, tuning: pd.DataFrame, errors: pd.DataFrame,
    parity_rows: int, parity_delta: float | None,
) -> str:
    lines = [
        "# EXP-011 — date-aware model development", "",
        f"- Metric rows: **{len(metrics)}**",
        f"- Prediction rows: **{0 if metrics.empty else 'saved locally; not included in this report'}**",
        f"- Fold errors: **{len(errors)}**",
        f"- Tuning rows: **{len(tuning)}**",
        "",
        "## Protocol",
        "",
        "- Outer evaluation reuses the 12 EXP-001/009 leave-one-acquisition-date-out folds within each Pack.",
        "- A_to_B and B_to_A are evaluated separately; A_to_A and B_to_B remain diagnostic controls.",
        "- Candidate feature variants are baseline_full (3,600 features) and train_top2 (600 features).",
        "- train_top2 is selected only from labeled source TRAIN. During inner CV, selection is recomputed using the inner TRAIN only.",
        "- Inner validation leaves one acquisition date out from the outer TRAIN. Acquisition dates are parsed from the timestamp suffix in sample_id.",
        "- If fewer than two dates or a valid six-class inner split are available, tuned estimators use their declared fallback parameters and record the reason.",
        "- StandardScaler is fitted inside each Pipeline on the relevant training partition only.",
        "- No target TEST samples or labels participate in inner tuning, channel selection, scaling or model fitting.",
        "",
        "## Models",
        "",
        "- SVC_RBF_baseline: unchanged EXP-001 parameters; parity control.",
        "- SVC_RBF_tuned: C in {0.1, 1, 10, 100} plus the baseline C; gamma in {scale, 1e-4, 1e-3, 1e-2} plus baseline gamma.",
        "- LinearSVC_fixed: C=1, fixed a priori; no inner search. The linear model is retained as a reference while avoiding repeated expensive liblinear fits.",
        "- ExtraTrees: 300 trees, sqrt feature sampling, min_samples_leaf=2, balanced class weights.",
        "",
        "SVC_RBF_tuned is selected by inner-fold macro recall over the six Pack-scoped classes. LinearSVC_fixed and ExtraTrees use predeclared settings.",
        "",
        "## Mean outer-fold Balanced Accuracy",
        "",
        "| Pack | Direction | Variant | Model | Folds | Mean BA | SD BA |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    if not metrics.empty:
        summary = metrics.groupby(
            ["pack", "direction", "variant", "model"], as_index=False
        ).agg(
            folds=("fold_id", "nunique"),
            mean_ba=("balanced_accuracy", "mean"),
            sd_ba=("balanced_accuracy", "std"),
        )
        for row in summary.itertuples(index=False):
            sd = "" if pd.isna(row.sd_ba) else f"{row.sd_ba:.4f}"
            lines.append(
                f"| {row.pack} | {row.direction} | {row.variant} | {row.model} | "
                f"{row.folds} | {row.mean_ba:.4f} | {sd} |"
            )
    else:
        lines.append("| — | — | — | — | 0 | — | — |")
    lines += ["", "## Baseline parity", ""]
    if parity_delta is None:
        lines.append("EXP-001 reference comparison was not available or had no matching rows.")
    else:
        lines.append(
            f"Compared **{parity_rows}** baseline_full/SVC_RBF_baseline rows with EXP-001; "
            f"maximum absolute BA difference = **{parity_delta:.12g}**."
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- The number of independent acquisition dates is small; outer-fold means are exploratory.",
        "- Hyperparameter selection is nested within outer TRAIN, but a small number of TRAIN dates may force fallback parameters.",
        "- Physical A/B pairing, analyte semantics and the official inference-time data availability remain unconfirmed.",
        "- Preprocessing remains a reconstruction pending comparison with the organizers' original notebook.",
        "- Do not select a final model solely from pooled metrics; inspect each Pack, direction and outer date.",
        "- Same-sensor controls are not transfer scores.",
        "",
        "## Local outputs",
        "",
        "- metrics_summary.csv; metrics_by_fold.csv; predictions.csv; confusion_matrix.csv; tuning_by_fold.csv; selected_channels_by_fold.csv; fold_errors.csv.",
        "- Keep predictions.csv and all raw/cache files local; publish only compact reports and approved aggregate tables.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EXP-011 date-aware model development.")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--baseline-metrics", default="reports/baseline/model_results_with_controls/metrics_by_fold.csv")
    parser.add_argument("--out", default="reports/exp011_model_development")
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

        classes_by_pack = {
            pack: [f"{pack}::{name}" for name in config.get("classes", [])]
            for pack in sorted(folds_df["pack"].unique())
        }
        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def cached_pair(sample_id: str):
            if sample_id not in cache:
                cache[sample_id] = load_pair(feature_dir, feature_map[sample_id], sample_id)
            return cache[sample_id]

        metrics_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        confusion_rows: list[dict[str, Any]] = []
        tuning_rows: list[dict[str, Any]] = []
        selection_rows: list[dict[str, Any]] = []
        error_rows: list[dict[str, Any]] = []

        for fold_index, fold_id in enumerate(fold_ids, start=1):
            fold = folds_df[folds_df["fold_id"].eq(fold_id)]
            packs = fold["pack"].unique().tolist()
            if len(packs) != 1:
                error_rows.append({"fold_id": fold_id, "pack": "", "error": f"Expected one Pack, got {packs}"})
                continue
            pack = str(packs[0])
            test_date = str(fold.iloc[0]["test_date"])
            train_rows = fold[fold["split"].eq("TRAIN")]
            test_rows = fold[fold["split"].eq("TEST")]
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
                class_order = classes_by_pack[pack]
                if set(y_train) != set(class_order) or set(y_test) != set(class_order):
                    raise ValueError("Outer TRAIN/TEST must both contain all six Pack-scoped classes.")

                for source_sensor in ("A", "B"):
                    source_index = SENSOR_INDEX[source_sensor]
                    for variant in VARIANTS:
                        selections = None
                        if variant == "train_top2":
                            selections, audit_rows = select_top_channels(
                                train_items, source_sensor, class_order, 2
                            )
                            for audit in audit_rows:
                                selection_rows.append({
                                    "pack": pack, "fold_id": fold_id,
                                    "source_sensor": source_sensor, "variant": variant, **audit,
                                })
                        x_train = np.vstack([
                            feature_vector(item[source_index], selections) for item in train_items
                        ])
                        x_test_by_sensor = {
                            sensor: np.vstack([
                                feature_vector(item[SENSOR_INDEX[sensor]], selections) for item in test_items
                            ])
                            for sensor in ("A", "B")
                        }

                        inner_data, n_inner_groups, inner_status = build_inner_data(
                            train_items, source_sensor, class_order, variant
                        )
                        outer_train_dates = sorted({
                            measurement_date_from_id(item[0]) for item in train_items
                        })
                        inner_fold_dates = json.dumps([
                            {
                                "inner_train_dates": split["inner_train_dates"],
                                "inner_validation_dates": split["inner_validation_dates"],
                            }
                            for split in inner_data
                        ], sort_keys=True)
                        model_params: dict[str, dict[str, Any]] = {}
                        tuning_status: dict[str, str] = {}

                        baseline_cfg = config.get("baseline_model", {})
                        fallback_rbf = {
                            "C": float(baseline_cfg.get("C", 1.0)),
                            "gamma": baseline_cfg.get("gamma", "scale"),
                        }
                        fallback_linear = {"C": 1.0}
                        rbf_params, rbf_score, rbf_status, rbf_folds, rbf_candidates = tune_parameters(
                            "SVC_RBF_tuned", inner_data, n_inner_groups,
                            fallback_rbf, config,
                        )
                        # Keep a fixed linear reference model. Inner-CV grid search for
                        # LinearSVC caused hundreds of slow liblinear fits and did not
                        # change the outer-fold evaluation protocol.
                        linear_params = fallback_linear
                        linear_score = np.nan
                        linear_status = "fixed_predeclared"
                        linear_folds = 0
                        linear_candidates = 1
                        model_params["SVC_RBF_tuned"] = rbf_params
                        model_params["LinearSVC_fixed"] = linear_params
                        model_params["ExtraTrees"] = {}
                        model_params["SVC_RBF_baseline"] = fallback_rbf
                        tuning_status["SVC_RBF_tuned"] = rbf_status
                        tuning_status["LinearSVC_fixed"] = linear_status
                        tuning_status["ExtraTrees"] = "fixed_predeclared"
                        tuning_status["SVC_RBF_baseline"] = "fixed_exp001_reference"

                        tuning_rows.extend([
                            {
                                "pack": pack, "fold_id": fold_id, "source_sensor": source_sensor,
                                "variant": variant, "model": "SVC_RBF_tuned",
                                "selected_params": json.dumps(rbf_params, sort_keys=True),
                                "best_inner_macro_recall": rbf_score,
                                "n_inner_dates": n_inner_groups, "n_inner_folds": rbf_folds,
                                "n_candidates": rbf_candidates, "status": rbf_status,
                                "inner_cv_status": inner_status,
                                "outer_train_dates": json.dumps(outer_train_dates),
                                "inner_fold_dates": inner_fold_dates,
                            },
                            {
                                "pack": pack, "fold_id": fold_id, "source_sensor": source_sensor,
                                "variant": variant, "model": "LinearSVC_fixed",
                                "selected_params": json.dumps(linear_params, sort_keys=True),
                                "best_inner_macro_recall": linear_score,
                                "n_inner_dates": n_inner_groups, "n_inner_folds": linear_folds,
                                "n_candidates": linear_candidates, "status": linear_status,
                                "inner_cv_status": inner_status,
                                "outer_train_dates": json.dumps(outer_train_dates),
                                "inner_fold_dates": inner_fold_dates,
                            },
                            {
                                "pack": pack, "fold_id": fold_id, "source_sensor": source_sensor,
                                "variant": variant, "model": "ExtraTrees",
                                "selected_params": json.dumps({
                                    "n_estimators": 300, "max_features": "sqrt",
                                    "min_samples_leaf": 2, "class_weight": "balanced",
                                }, sort_keys=True),
                                "best_inner_macro_recall": np.nan,
                                "n_inner_dates": n_inner_groups, "n_inner_folds": 0,
                                "n_candidates": 1, "status": "fixed_predeclared",
                                "inner_cv_status": inner_status,
                                "outer_train_dates": json.dumps(outer_train_dates),
                                "inner_fold_dates": inner_fold_dates,
                            },
                        ])

                        for model_name in MODEL_NAMES:
                            estimator = make_estimator(
                                model_name, model_params[model_name], config
                            )
                            estimator.fit(x_train, y_train)
                            for target_sensor in ("A", "B"):
                                direction = f"{source_sensor}_to_{target_sensor}"
                                x_test = x_test_by_sensor[target_sensor]
                                y_pred = estimator.predict(x_test)
                                metrics_rows.append(metric_row(
                                    pack, str(fold_id), test_date, direction, variant,
                                    model_name, y_test, y_pred, len(y_train),
                                    x_train.shape[1], model_params[model_name],
                                    tuning_status[model_name],
                                ))
                                cm = confusion_matrix(y_test, y_pred, labels=class_order)
                                for i, true_label in enumerate(class_order):
                                    for j, predicted_label in enumerate(class_order):
                                        confusion_rows.append({
                                            "pack": pack, "fold_id": fold_id,
                                            "direction": direction, "variant": variant,
                                            "model": model_name, "true_label": true_label,
                                            "predicted_label": predicted_label, "count": int(cm[i, j]),
                                        })
                                for item, prediction in zip(test_items, y_pred):
                                    prediction_rows.append({
                                        "pack": pack, "fold_id": fold_id,
                                        "direction": direction, "variant": variant,
                                        "model": model_name, "sample_id": item[0],
                                        "true_label": item[1], "predicted_label": str(prediction),
                                    })
                print(f"Processed fold {fold_index}/{len(fold_ids)}: {fold_id}")
            except Exception as exc:
                error_rows.append({
                    "fold_id": fold_id, "pack": pack,
                    "error": f"{type(exc).__name__}: {exc}",
                })

        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df = pd.DataFrame(metrics_rows)
        predictions_df = pd.DataFrame(prediction_rows)
        confusion_df = pd.DataFrame(confusion_rows)
        tuning_df = pd.DataFrame(tuning_rows)
        selections_df = pd.DataFrame(selection_rows)
        errors_df = pd.DataFrame(error_rows)

        metrics_df.to_csv(out_dir / "metrics_by_fold.csv", index=False, encoding="utf-8-sig")
        predictions_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
        confusion_df.to_csv(out_dir / "confusion_matrix.csv", index=False, encoding="utf-8-sig")
        tuning_df.to_csv(out_dir / "tuning_by_fold.csv", index=False, encoding="utf-8-sig")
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
            )
        else:
            summary_df = pd.DataFrame()
        summary_df.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

        parity_rows, parity_delta = compare_baseline_reference(metrics_df, baseline_path)
        report = build_report(metrics_df, tuning_df, errors_df, parity_rows, parity_delta)
        (out_dir / "report.md").write_text(report, encoding="utf-8")
        print(f"Metric rows: {len(metrics_df)}")
        print(f"Prediction rows: {len(predictions_df)}")
        print(f"Tuning rows: {len(tuning_df)}")
        print(f"Fold errors: {len(errors_df)}")
        print(f"Baseline parity rows: {parity_rows}; max |delta|={parity_delta}")
        print(f"Results: {out_dir}")
        return 0 if errors_df.empty else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
