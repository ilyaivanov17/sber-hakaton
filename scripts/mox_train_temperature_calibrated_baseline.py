#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate train-only temperature calibration in cross-sensor classification.

For each Pack/date fold:
1. Fit an unlabeled source->target temperature mapping on paired TRAIN files only.
2. Keep the existing feature cache for identity and target TEST features.
3. Rebuild only source TRAIN features with the learned temperature coordinate.
4. Evaluate the unchanged SVC and Dummy baselines on the same held-out TEST fold.

This is a diagnostic transductive protocol. Confirm paired unlabeled calibration
data are permitted by the organizers before treating it as a final solution.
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
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mox_temperature_calibration_diagnostics import (  # noqa: E402
    align_one_to_one,
    fit_mapping,
    groups_by_key,
    resolve,
)
from src.preprocessing import preprocess_frame, read_measurement_csv  # noqa: E402

VARIANTS = ("identity", "affine_direction", "isotonic_direction")
MODELS = ("SVC_RBF", "Dummy_prior")


def load_temperature_pair(
    data_root: Path, row: dict[str, Any], tolerance: float
) -> dict[str, Any]:
    """Load timestamp-aligned temperatures only for a paired measurement."""
    path_a = resolve(data_root, str(row["file_A"]))
    path_b = resolve(data_root, str(row["file_B"]))
    if not path_a.is_file() or not path_b.is_file():
        raise FileNotFoundError(
            f"Missing pair files: A={path_a.is_file()}, B={path_b.is_file()}"
        )

    frame_a = read_measurement_csv(path_a)
    frame_b = read_measurement_csv(path_b)
    groups_a, groups_b = groups_by_key(frame_a), groups_by_key(frame_b)
    if set(groups_a) != set(groups_b) or list(groups_a) != list(groups_b):
        raise ValueError(
            f"Segment keys/order differ: A={list(groups_a)}, B={list(groups_b)}"
        )

    segments: list[dict[str, np.ndarray]] = []
    for key in groups_a:
        group_a, group_b = groups_a[key], groups_b[key]
        ia, ib, _ = align_one_to_one(group_a, group_b, tolerance)
        if len(ia) < 4:
            raise ValueError(
                f"Segment {key}: only {len(ia)} aligned rows within {tolerance:.3f}s"
            )
        ta = group_a["T_mean"].to_numpy(dtype=np.float32)[ia]
        tb = group_b["T_mean"].to_numpy(dtype=np.float32)[ib]
        segments.append({"A": ta, "B": tb})

    return {
        "sample_id": str(row["sample_id"]),
        "pack": str(row["pack"]),
        "measurement_date": str(row["measurement_date"]),
        "segments": segments,
    }


def make_temperature_mapper(variant: str, fitted: dict[str, Any]):
    """Create a mapper applied after original heating/cooling run selection."""
    if variant == "identity":
        return None

    def mapper(values: np.ndarray, direction: str) -> np.ndarray:
        code = 1 if direction == "heating" else -1
        if variant == "affine_direction":
            slope, intercept = fitted["affine_direction"].get(
                code, fitted["affine_all"]
            )
            # A negative/degenerate slope would reverse the physical direction.
            if not np.isfinite(slope) or slope <= 0:
                slope, intercept = fitted["affine_all"]
            if not np.isfinite(slope) or slope <= 0:
                raise ValueError("No positive finite affine temperature mapping.")
            return slope * values + intercept

        if variant == "isotonic_direction":
            model = fitted["isotonic_direction"].get(code)
            if model is None:
                model = fitted["isotonic_all"]
            if model is None:
                raise ValueError("Isotonic temperature mapping could not be fitted.")
            return np.asarray(model.predict(values), dtype=np.float64)

        raise ValueError(f"Unknown calibration variant: {variant}")

    return mapper


def load_cached_pair(
    sample_id: str,
    feature_dir: Path,
    feature_map: dict[str, str],
    cache: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    if sample_id in cache:
        return cache[sample_id]
    if sample_id not in feature_map:
        raise FileNotFoundError(
            f"{sample_id}: absent from successful feature_manifest entries"
        )
    cache_path = feature_dir / feature_map[sample_id]
    if not cache_path.is_file():
        raise FileNotFoundError(f"Feature cache not found: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as archive:
        x_a = np.asarray(archive["X_A"], dtype=np.float32)
        x_b = np.asarray(archive["X_B"], dtype=np.float32)
    if x_a.shape != (36, 100) or x_b.shape != (36, 100):
        raise ValueError(f"{sample_id}: invalid cache shapes A={x_a.shape}, B={x_b.shape}")
    if not np.isfinite(x_a).all() or not np.isfinite(x_b).all():
        raise ValueError(f"{sample_id}: non-finite cached features")
    cache[sample_id] = (x_a.reshape(-1), x_b.reshape(-1))
    return cache[sample_id]


def build_source_features(
    rows: list[dict[str, Any]],
    source_sensor: str,
    variants: tuple[str, ...],
    fitted: dict[str, Any],
    data_root: Path,
) -> dict[str, np.ndarray | Exception]:
    """Build calibrated variants while reading each source CSV only once."""
    requested = [
        variant for variant in variants
        if variant in ("affine_direction", "isotonic_direction")
    ]
    mappers = {
        variant: make_temperature_mapper(variant, fitted)
        for variant in requested
    }
    features: dict[str, list[np.ndarray]] = {variant: [] for variant in requested}
    errors: dict[str, Exception] = {}

    for row in rows:
        sample_id = str(row["sample_id"])
        source_path = resolve(data_root, str(row[f"file_{source_sensor}"]))
        try:
            if not source_path.is_file():
                raise FileNotFoundError(f"{sample_id}: source file not found: {source_path}")
            raw = read_measurement_csv(source_path)
        except Exception as exc:
            for variant in requested:
                errors.setdefault(
                    variant,
                    RuntimeError(f"{sample_id}: cannot load {source_path}: {exc}"),
                )
            continue

        for variant in requested:
            if variant in errors:
                continue
            try:
                tensor, _ = preprocess_frame(
                    raw, str(source_path), temperature_mapper=mappers[variant]
                )
                if tensor.shape != (36, 100) or not np.isfinite(tensor).all():
                    raise ValueError(f"{sample_id}: invalid calibrated tensor")
                features[variant].append(
                    tensor.reshape(-1).astype(np.float32)
                )
            except Exception as exc:
                errors[variant] = exc

    result: dict[str, np.ndarray | Exception] = {}
    for variant in requested:
        if variant in errors:
            result[variant] = errors[variant]
        elif not features[variant]:
            result[variant] = ValueError(
                f"No source training features were constructed for {variant}."
            )
        else:
            result[variant] = np.vstack(features[variant])
    return result

def build_target_features(
    rows: list[dict[str, Any]],
    target_sensor: str,
    feature_dir: Path,
    feature_map: dict[str, str],
    feature_cache: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    features: list[np.ndarray] = []
    for row in rows:
        pair = load_cached_pair(
            str(row["sample_id"]), feature_dir, feature_map, feature_cache
        )
        feature = pair[0] if target_sensor == "A" else pair[1]
        features.append(feature)
    if not features:
        raise ValueError("No target test features were loaded.")
    return np.vstack(features)


def calibration_parameter_rows(
    fold_id: str,
    pack: str,
    test_date: str,
    direction_name: str,
    fitted: dict[str, Any],
) -> list[dict[str, Any]]:
    global_slope, global_intercept = fitted["affine_all"]
    row: dict[str, Any] = {
        "fold_id": fold_id,
        "pack": pack,
        "test_date": test_date,
        "transfer_direction": direction_name,
        "train_pairs": fitted["train_pairs"],
        "train_points": fitted["train_points"],
        "train_heating_points": fitted["train_heating_points"],
        "train_cooling_points": fitted["train_cooling_points"],
        "global_affine_slope": global_slope,
        "global_affine_intercept": global_intercept,
    }
    for code, label in ((1, "heating"), (-1, "cooling")):
        params = fitted["affine_direction"].get(code, (np.nan, np.nan))
        row[f"{label}_affine_slope"] = params[0]
        row[f"{label}_affine_intercept"] = params[1]
        row[f"{label}_isotonic_available"] = code in fitted["isotonic_direction"]
    return [row]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate train-only temperature calibration for cross-sensor SVC."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default="reports/baseline/measurement_manifest.csv")
    parser.add_argument("--folds", default="reports/baseline/fold_assignments.csv")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--feature-dir", default="data/processed/baseline_features")
    parser.add_argument("--out", default="reports/temperature_calibrated_baseline")
    parser.add_argument(
        "--smoke-per-class-date",
        type=int,
        default=0,
        help="For a smoke test, retain N measurements per Pack/date/class; 0 means full data.",
    )
    parser.add_argument("--max-time-delta-sec", type=float, default=1.0)
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    folds_path = Path(args.folds).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    feature_dir = Path(args.feature_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    feature_manifest_path = feature_dir / "feature_manifest.csv"

    required_paths = (
        data_root, manifest_path, folds_path, config_path, feature_manifest_path
    )
    for path in required_paths:
        if not path.exists():
            print(f"ERROR: required path not found: {path}", file=sys.stderr)
            return 2
    if args.max_time_delta_sec <= 0 or args.smoke_per_class_date < 0:
        print("ERROR: invalid time tolerance or smoke-test sample count.", file=sys.stderr)
        return 2

    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig", low_memory=False)
    folds = pd.read_csv(folds_path, encoding="utf-8-sig", low_memory=False, dtype=str)
    feature_manifest = pd.read_csv(
        feature_manifest_path, encoding="utf-8-sig", low_memory=False, dtype=str
    )

    manifest_required = {
        "sample_id", "pack", "measurement_date", "file_A", "file_B",
        "primary_cv_eligible",
    }
    missing = manifest_required - set(manifest.columns)
    if missing:
        print(f"ERROR: manifest missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    fold_required = {"fold_id", "pack", "test_date", "sample_id", "class_label", "split"}
    missing = fold_required - set(folds.columns)
    if missing:
        print(f"ERROR: fold file missing columns: {sorted(missing)}", file=sys.stderr)
        return 2
    feature_required = {"sample_id", "feature_file", "status"}
    missing = feature_required - set(feature_manifest.columns)
    if missing:
        print(f"ERROR: feature manifest missing columns: {sorted(missing)}", file=sys.stderr)
        return 2

    fold_sample_ids = set(folds["sample_id"].astype(str))
    manifest = manifest[
        manifest["primary_cv_eligible"].astype(str).str.lower().eq("true")
        & manifest["sample_id"].astype(str).isin(fold_sample_ids)
    ].copy()
    manifest = manifest.sort_values(
        ["pack", "measurement_date", "sample_id"]
    ).drop_duplicates("sample_id")

    if args.smoke_per_class_date:
        manifest = (
            manifest.sort_values(["pack", "measurement_date", "class_label", "sample_id"])
            .groupby(
                ["pack", "measurement_date", "class_label"],
                sort=False,
                group_keys=False,
            )
            .head(args.smoke_per_class_date)
            .copy()
        )
    if manifest.empty:
        print("ERROR: no eligible samples selected.", file=sys.stderr)
        return 2

    selected_ids = set(manifest["sample_id"].astype(str))
    folds = folds[folds["sample_id"].astype(str).isin(selected_ids)].copy()
    manifest_lookup = {
        str(row["sample_id"]): row
        for row in manifest.to_dict("records")
    }
    feature_manifest = feature_manifest[
        feature_manifest["status"].isin(["ok", "cached"])
    ].copy()
    feature_map = dict(zip(
        feature_manifest["sample_id"].astype(str),
        feature_manifest["feature_file"].astype(str),
    ))
    missing_features = sorted(selected_ids - set(feature_map))
    if missing_features:
        print(
            f"ERROR: {len(missing_features)} selected samples lack successful feature cache; "
            f"examples={missing_features[:5]}",
            file=sys.stderr,
        )
        return 2

    date_counts = manifest.groupby("pack")["measurement_date"].nunique()
    if (date_counts < 2).any():
        print(
            "ERROR: every Pack needs at least two selected acquisition dates; "
            f"found {date_counts.to_dict()}",
            file=sys.stderr,
        )
        return 2

    # Load paired temperature-only arrays once. Fitting below receives TRAIN
    # sample IDs only; TEST arrays are never passed to fit_mapping().
    temperature_samples: dict[str, dict[str, Any]] = {}
    load_errors: list[dict[str, str]] = []
    records = manifest.to_dict("records")
    for index, row in enumerate(records, start=1):
        sample_id = str(row["sample_id"])
        try:
            temperature_samples[sample_id] = load_temperature_pair(
                data_root, row, args.max_time_delta_sec
            )
        except Exception as exc:
            load_errors.append({
                "sample_id": sample_id,
                "pack": str(row["pack"]),
                "stage": "load_temperature_pair",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if index % 50 == 0 or index == len(records):
            print(f"Loaded paired temperatures {index}/{len(records)}")

    if load_errors:
        print(
            f"ERROR: paired temperature loading failed for {len(load_errors)} samples. "
            "See temperature_pair_errors.csv in the output folder.",
            file=sys.stderr,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(load_errors).to_csv(
            out_dir / "temperature_pair_errors.csv",
            index=False, encoding="utf-8-sig",
        )
        return 2

    feature_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    fold_errors: list[dict[str, str]] = []
    parameter_rows: list[dict[str, Any]] = []

    class_names = [str(x) for x in config.get("classes", [])]
    class_order_by_pack = {
        pack: [f"{pack}::{name}" for name in class_names]
        for pack in sorted(manifest["pack"].astype(str).unique())
    }

    fold_ids = sorted(folds["fold_id"].astype(str).unique())
    for fold_number, fold_id in enumerate(fold_ids, start=1):
        fold = folds[folds["fold_id"].astype(str) == fold_id]
        pack = str(fold.iloc[0]["pack"])
        test_date = str(fold.iloc[0]["test_date"])
        class_order = class_order_by_pack[pack]
        train_rows = fold[fold["split"] == "TRAIN"].sort_values("sample_id")
        test_rows = fold[fold["split"] == "TEST"].sort_values("sample_id")
        # Fold assignments hold IDs/labels/splits; enrich them with local
        # manifest paths and measurement metadata for raw paired-file access.
        def enrich_fold_row(row: dict[str, Any]) -> dict[str, Any]:
            sample_id = str(row["sample_id"])
            if sample_id not in manifest_lookup:
                raise KeyError(f"{sample_id}: missing from selected measurement manifest")
            return {**manifest_lookup[sample_id], **row}

        train_records = [
            enrich_fold_row(row) for row in train_rows.to_dict("records")
        ]
        test_records = [
            enrich_fold_row(row) for row in test_rows.to_dict("records")
        ]

        y_train = np.asarray([str(row["class_label"]) for row in train_records], dtype=str)
        y_test = np.asarray([str(row["class_label"]) for row in test_records], dtype=str)
        missing_train = sorted(set(class_order) - set(y_train.tolist()))
        missing_test = sorted(set(class_order) - set(y_test.tolist()))
        if missing_train or missing_test or not len(train_records) or not len(test_records):
            fold_errors.append({
                "fold_id": fold_id,
                "pack": pack,
                "direction": "",
                "variant": "",
                "stage": "class_coverage",
                "error": (
                    f"train missing={missing_train}; test missing={missing_test}; "
                    f"n_train={len(train_records)}; n_test={len(test_records)}"
                ),
            })
            continue

        train_temperature = [
            temperature_samples[str(row["sample_id"])] for row in train_records
        ]

        for source_sensor, target_sensor, direction_name in (
            ("A", "B", "A_to_B"),
            ("B", "A", "B_to_A"),
        ):
            try:
                # The fitted map sees paired temperature arrays from TRAIN
                # only. No TEST pair or class label enters this operation.
                fitted = fit_mapping(
                    train_temperature, source_sensor, target_sensor
                )
                parameter_rows.extend(calibration_parameter_rows(
                    fold_id, pack, test_date, direction_name, fitted
                ))
            except Exception as exc:
                fold_errors.append({
                    "fold_id": fold_id,
                    "pack": pack,
                    "direction": direction_name,
                    "variant": "",
                    "stage": "fit_calibration",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            try:
                x_test = build_target_features(
                    test_records,
                    target_sensor,
                    feature_dir,
                    feature_map,
                    feature_cache,
                )
            except Exception as exc:
                fold_errors.append({
                    "fold_id": fold_id,
                    "pack": pack,
                    "direction": direction_name,
                    "variant": "",
                    "stage": "load_target_test_features",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

            calibrated_features = build_source_features(
                train_records,
                source_sensor,
                ("affine_direction", "isotonic_direction"),
                fitted,
                data_root,
            )

            for variant in VARIANTS:
                try:
                    if variant == "identity":
                        identity_pairs = [
                            load_cached_pair(
                                str(row["sample_id"]),
                                feature_dir,
                                feature_map,
                                feature_cache,
                            )
                            for row in train_records
                        ]
                        x_train = np.vstack([
                            pair[0] if source_sensor == "A" else pair[1]
                            for pair in identity_pairs
                        ])
                    else:
                        calibrated_result = calibrated_features[variant]
                        if isinstance(calibrated_result, Exception):
                            raise calibrated_result
                        x_train = calibrated_result
                    if x_train.shape[0] != len(y_train) or x_test.shape[0] != len(y_test):
                        raise ValueError(
                            f"feature/label size mismatch: train={x_train.shape}, "
                            f"labels={len(y_train)}, test={x_test.shape}, labels={len(y_test)}"
                        )
                    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
                        raise ValueError("non-finite feature matrix")
                except Exception as exc:
                    fold_errors.append({
                        "fold_id": fold_id,
                        "pack": pack,
                        "direction": direction_name,
                        "variant": variant,
                        "stage": "build_features",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue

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
                    try:
                        model.fit(x_train, y_train)
                        y_pred = model.predict(x_test)
                        metric_rows.append({
                            "fold_id": fold_id,
                            "pack": pack,
                            "test_date": test_date,
                            "transfer_direction": direction_name,
                            "variant": variant,
                            "model": model_name,
                            "n_train": int(len(y_train)),
                            "n_test": int(len(y_test)),
                            "balanced_accuracy": float(
                                balanced_accuracy_score(y_test, y_pred)
                            ),
                            "precision_macro": float(precision_score(
                                y_test, y_pred, labels=class_order,
                                average="macro", zero_division=0,
                            )),
                            "recall_macro": float(recall_score(
                                y_test, y_pred, labels=class_order,
                                average="macro", zero_division=0,
                            )),
                        })
                        cm = confusion_matrix(y_test, y_pred, labels=class_order)
                        for i, true_label in enumerate(class_order):
                            for j, predicted_label in enumerate(class_order):
                                confusion_rows.append({
                                    "fold_id": fold_id,
                                    "pack": pack,
                                    "transfer_direction": direction_name,
                                    "variant": variant,
                                    "model": model_name,
                                    "true_label": true_label,
                                    "predicted_label": predicted_label,
                                    "count": int(cm[i, j]),
                                })
                        for row, prediction in zip(test_records, y_pred):
                            prediction_rows.append({
                                "fold_id": fold_id,
                                "pack": pack,
                                "test_date": test_date,
                                "transfer_direction": direction_name,
                                "variant": variant,
                                "model": model_name,
                                "sample_id": str(row["sample_id"]),
                                "true_label": str(row["class_label"]),
                                "predicted_label": str(prediction),
                            })
                    except Exception as exc:
                        fold_errors.append({
                            "fold_id": fold_id,
                            "pack": pack,
                            "direction": direction_name,
                            "variant": variant,
                            "stage": f"fit_{model_name}",
                            "error": f"{type(exc).__name__}: {exc}",
                        })

        print(f"Processed folds {fold_number}/{len(fold_ids)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    metric_columns = [
        "fold_id", "pack", "test_date", "transfer_direction", "variant",
        "model", "n_train", "n_test", "balanced_accuracy",
        "precision_macro", "recall_macro",
    ]
    prediction_columns = [
        "fold_id", "pack", "test_date", "transfer_direction", "variant",
        "model", "sample_id", "true_label", "predicted_label",
    ]
    confusion_columns = [
        "fold_id", "pack", "transfer_direction", "variant", "model",
        "true_label", "predicted_label", "count",
    ]
    error_columns = [
        "fold_id", "pack", "direction", "variant", "stage", "error"
    ]
    parameter_columns = [
        "fold_id", "pack", "test_date", "transfer_direction",
        "train_pairs", "train_points", "train_heating_points",
        "train_cooling_points", "global_affine_slope",
        "global_affine_intercept", "heating_affine_slope",
        "heating_affine_intercept", "heating_isotonic_available",
        "cooling_affine_slope", "cooling_affine_intercept",
        "cooling_isotonic_available",
    ]

    metrics = pd.DataFrame(metric_rows, columns=metric_columns)
    predictions = pd.DataFrame(prediction_rows, columns=prediction_columns)
    confusion = pd.DataFrame(confusion_rows, columns=confusion_columns)
    errors = pd.DataFrame(fold_errors, columns=error_columns)
    parameters = pd.DataFrame(parameter_rows, columns=parameter_columns)

    metrics.to_csv(out_dir / "metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(out_dir / "confusion_matrix.csv", index=False, encoding="utf-8-sig")
    errors.to_csv(out_dir / "fold_errors.csv", index=False, encoding="utf-8-sig")
    parameters.to_csv(
        out_dir / "calibration_parameters_by_fold.csv",
        index=False, encoding="utf-8-sig",
    )

    if not metrics.empty:
        summary = metrics.groupby(
            ["pack", "transfer_direction", "variant", "model"], as_index=False
        ).agg(
            folds=("fold_id", "nunique"),
            prediction_rows=("n_test", "sum"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            precision_macro_mean=("precision_macro", "mean"),
            recall_macro_mean=("recall_macro", "mean"),
        )
    else:
        summary = pd.DataFrame(columns=[
            "pack", "transfer_direction", "variant", "model", "folds",
            "prediction_rows", "balanced_accuracy_mean", "balanced_accuracy_std",
            "precision_macro_mean", "recall_macro_mean",
        ])
    summary.to_csv(
        out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig"
    )

    report = [
        "# Temperature-calibrated cross-sensor classification",
        "",
        f"- Selected paired measurements: **{len(manifest)}**",
        f"- Successfully loaded paired temperature records: **{len(temperature_samples)}**",
        f"- Metric rows: **{len(metrics)}**",
        f"- Prediction rows: **{len(predictions)}**",
        f"- Fold/feature/model errors: **{len(errors)}**",
        f"- Timestamp alignment tolerance: **{args.max_time_delta_sec:.3f} sec**",
        "",
        "## Protocol and leakage control",
        "",
        "The existing date-blocked folds are reused. For each fold and transfer direction,",
        "temperature mappings are fitted only on paired, unlabeled TRAIN measurements.",
        "The source-side TRAIN features are rebuilt with that mapping. The target-side",
        "TEST features are taken from the unchanged, native-temperature feature cache.",
        "No TEST temperature pair or TEST label is used to fit calibration. The scaler",
        "and classifier are fitted only on source TRAIN features.",
        "",
        "Direction runs are selected using the original sensor temperature trace before",
        "the optional coordinate mapping. The mapping changes only the temperature",
        "coordinate used for interpolation onto the canonical grid.",
        "",
        "Variants: identity, direction-specific affine, and direction-specific isotonic.",
        "Models: the configured RBF SVC and Dummy prior baseline.",
        "",
        "IMPORTANT: this is a paired-unlabeled TRAIN calibration protocol. It is valid",
        "for the competition only if the organizers permit using paired target-sensor",
        "TRAIN measurements without analyte labels for calibration.",
        "",
        "## Results",
        "",
        "| Pack | Direction | Variant | Model | Folds | Predictions | Mean BA | Std BA | Macro precision | Macro recall |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        std = "" if pd.isna(row.balanced_accuracy_std) else f"{row.balanced_accuracy_std:.4f}"
        report.append(
            f"| {row.pack} | {row.transfer_direction} | {row.variant} | "
            f"{row.model} | {row.folds} | {row.prediction_rows} | "
            f"{row.balanced_accuracy_mean:.4f} | {std} | "
            f"{row.precision_macro_mean:.4f} | {row.recall_macro_mean:.4f} |"
        )
    report += [
        "",
        "## Interpretation cautions",
        "",
        "- These are exploratory classification results using reconstructed preprocessing.",
        "- Compare each calibrated variant with identity using the same Pack/date folds.",
        "- Compare with same-sensor controls from EXP-001; do not treat them as transfer scores.",
        "- Temperature MAE improvement does not guarantee class-separation improvement.",
        "- Confirm experimental pair mapping, class semantics and organizer permission for",
        "  paired unlabeled TRAIN calibration before promoting this approach.",
        "- No raw CSV or feature cache is written to the repository by this script.",
    ]
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(
        f"Finished: measurements={len(manifest)}, "
        f"loaded={len(temperature_samples)}, metric_rows={len(metrics)}, "
        f"predictions={len(predictions)}, errors={len(errors)}"
    )
    print(f"Reports: {out_dir}")
    return 0 if errors.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
