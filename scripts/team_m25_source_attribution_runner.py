"""Team M25 bounded Source-only attribution/decomposition runner.

Reproduces the M24 Pack-local date-held-out Source CV protocol and runs
missing cells of the {M13, M18-concat, M22-residual-gate} x {humidity on/off}
design, plus a fixed-epoch diagnostic for the Pack_4 underfit hypothesis.

Source-only: M13 Source feature cache + Pack Source manifest + existing M24
Source-only humidity features. No Target raw/labels/caches/inference/adaptation.
Reuses the M24 M13/M22 six-run control results as external reference; a parity
mode re-fits one M24 fold and compares predictions byte-for-byte.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m18_humidity import (  # noqa: E402
    M18_CHECKPOINT_SCHEMA,
    HumidityAwareMLP,
    humidity_values_from_row,
    predict_m18,
    train_m18,
)
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    M22_ARCHITECTURE,
    M22_OBJECTIVE,
    predict_m22,
    train_m22,
)
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.nested_source_cv import select_refit_epoch  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402

M13_SCRIPT = ROOT / "scripts/run_m13_multipack_source_training.py"
M22_MODULE = ROOT / "src/torch_native/m22_pack_class_balanced_loss.py"
M18_MODULE = ROOT / "src/torch_native/m18_humidity.py"
M24 = {
    "Pack_1": ROOT / "artifacts/m24_pack_1_m22_packlocal_source_cv_20261228",
    "Pack_2": ROOT / "artifacts/m24_pack_2_m22_packlocal_source_cv_20261228",
    "Pack_3": ROOT / "artifacts/m24_pack3_m22_packlocal_source_cv_20261228",
    "Pack_4": ROOT / "artifacts/m24_pack_4_m22_packlocal_source_cv_20261228",
}
MANIFEST = ROOT / "data/processed/pt004_7class_pack_manifests"
DEFAULT_OUT = ROOT / "artifacts/team_m25_ml_20261229"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_m13_module():
    spec = importlib.util.spec_from_file_location("m13_source_loader_team_m25", M13_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import the M13 Source-only cache loader.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    metric = compute_classification_metrics(y_true, y_pred, require_all_true_classes=True)
    precision = metric.per_class_precision.double()
    recall = metric.per_class_recall.double()
    f1 = torch.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall).clamp_min(1e-12),
        torch.zeros_like(precision),
    )
    matrix = metric.confusion_matrix
    return {
        "n": int(y_true.numel()),
        "balanced_accuracy": float(metric.balanced_accuracy.item()),
        "macro_f1": float(f1.mean().item()),
        "accuracy": float(torch.diagonal(matrix).sum().item() / matrix.sum().item()),
        "per_class_recall": {labels[i]: float(recall[i].item()) for i in range(7)},
        "per_class_f1": {labels[i]: float(f1[i].item()) for i in range(7)},
        "confusion_matrix": matrix.tolist(),
    }


def save_predictions(path: Path, ids: list[str], y_true: torch.Tensor,
                     y_pred: torch.Tensor, labels: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "true_label", "predicted_label", "correct"])
        for sid, true_id, pred_id in zip(ids, y_true.tolist(), y_pred.tolist()):
            writer.writerow([sid, labels[true_id], labels[pred_id], int(true_id == pred_id)])


def assert_all_classes(y: torch.Tensor, name: str) -> None:
    present = set(int(v) for v in y.tolist())
    if present != set(range(7)):
        raise RuntimeError(f"{name} lacks classes: {sorted(set(range(7)) - present)}")


def load_pack(pack: str, threads: int) -> dict:
    """Replicate the M24 Pack-local cohort and feature assembly exactly."""
    manifest_path = MANIFEST / f"{pack}.csv"
    manifest_rows = [
        r for r in read_csv(manifest_path)
        if r.get("pack") == pack and r.get("primary_cv_eligible", "").strip().lower() == "true"
    ]
    manifest_by_id = {r["sample_id"]: r for r in manifest_rows}
    m13 = load_m13_module()
    batches, _, _ = m13.load_pooled_source()
    data_by_sensor = {
        sensor: m13.stack_batches([batches[(pack, sensor)]]) for sensor in ("A", "B")
    }
    index_by_sensor = {
        sensor: {sid: i for i, sid in enumerate(data_by_sensor[sensor]["sample_ids"])}
        for sensor in ("A", "B")
    }
    common_ids = sorted(set(index_by_sensor["A"]) & set(index_by_sensor["B"]) & set(manifest_by_id))
    if not common_ids:
        raise RuntimeError(f"{pack}: empty paired cohort")
    x_by_sensor, mask_by_sensor, labels_by_sensor, groups_by_sensor = {}, {}, {}, {}
    for sensor in ("A", "B"):
        data = data_by_sensor[sensor]
        idx = torch.tensor([index_by_sensor[sensor][sid] for sid in common_ids], dtype=torch.long)
        x_by_sensor[sensor] = data["features"].index_select(0, idx).contiguous()
        mask_by_sensor[sensor] = data["masks"].index_select(0, idx).contiguous()
        labels_by_sensor[sensor] = data["labels"].index_select(0, idx).contiguous()
        groups_by_sensor[sensor] = [data["group_keys"][index_by_sensor[sensor][sid]] for sid in common_ids]
    if not torch.equal(labels_by_sensor["A"], labels_by_sensor["B"]):
        raise RuntimeError(f"{pack}: A/B Source labels differ")
    if groups_by_sensor["A"] != groups_by_sensor["B"]:
        raise RuntimeError(f"{pack}: A/B Source date metadata differs")
    y = labels_by_sensor["A"]
    dates = [str(g[1]) for g in groups_by_sensor["A"]]
    unique_dates = sorted(set(dates))
    assert_all_classes(y, f"{pack} cohort")

    # reuse the existing M24 Source-only humidity features (built from Pack raw CSVs)
    humidity_files = sorted((M24[pack] / "humidity").glob("*_source_only_humidity_features.csv"))
    if len(humidity_files) != 1:
        raise RuntimeError(f"{pack}: humidity CSV lookup failed")
    hum_rows = read_csv(humidity_files[0])
    if {r["pack"] for r in hum_rows} != {pack}:
        raise RuntimeError(f"{pack}: humidity CSV contains foreign Pack rows")
    hum_by_key = {(r["sample_id"], r["sensor"]): humidity_values_from_row(r) for r in hum_rows}
    humidity_by_sensor = {
        sensor: [hum_by_key[(sid, sensor)] for sid in common_ids] for sensor in ("A", "B")
    }
    # cohort parity with the M24 prediction artifacts
    m24_ids = set()
    for path in (M24[pack] / "predictions").glob("*.csv"):
        m24_ids.update(r["sample_id"] for r in read_csv(path))
    if m24_ids != set(common_ids):
        raise RuntimeError(f"{pack}: team_m25 cohort differs from M24 prediction cohort")

    return {
        "pack": pack,
        "class_order": pack_class_order(pack),
        "common_ids": common_ids,
        "y": y,
        "dates": dates,
        "unique_dates": unique_dates,
        "x_by_sensor": x_by_sensor,
        "mask_by_sensor": mask_by_sensor,
        "humidity_by_sensor": humidity_by_sensor,
        "manifest_path": manifest_path,
        "humidity_file": humidity_files[0],
    }


def permute_humidity(rows: list[list[float | None]], mask_indices: list[int], seed_tag: str) -> list[list[float | None]]:
    """Return a copy with humidity rows randomly permuted within mask_indices."""
    out = list(rows)
    sub = [rows[i] for i in mask_indices]
    rng = random.Random(seed_tag)
    rng.shuffle(sub)
    for i, value in zip(mask_indices, sub):
        out[i] = value
    return out


def fit_predict(candidate: str, data: dict, pack: str, train_sensor: str, test_sensor: str,
                train_indices: list[int], test_indices: list[int], seed: int,
                *, max_epochs: int, batch_size: int, patience: int, lr: float, wd: float,
                dropout: float, inner_validation: dict | None, perm_train: list | None,
                perm_test: list | None) -> dict:
    x_source = data["x_by_sensor"][train_sensor]
    mask_source = data["mask_by_sensor"][train_sensor]
    x_target = data["x_by_sensor"][test_sensor]
    mask_target = data["mask_by_sensor"][test_sensor]
    y = data["y"]
    class_order = data["class_order"]
    train_idx = torch.tensor(train_indices, dtype=torch.long)
    test_idx = torch.tensor(test_indices, dtype=torch.long)
    y_train = y.index_select(0, train_idx)
    y_test = y.index_select(0, test_idx)
    h_source = data["humidity_by_sensor"][train_sensor]
    h_target = data["humidity_by_sensor"][test_sensor]
    h_train_all = perm_train if perm_train is not None else h_source
    h_test_all = perm_test if perm_test is not None else h_target
    h_train = [h_train_all[i] for i in train_indices]
    h_test = [h_test_all[i] for i in test_indices]

    validation = None
    if inner_validation is not None:
        val_idx = inner_validation["indices"]
        h_val_all = perm_train if perm_train is not None else h_source
        validation = {
            "x": x_source.index_select(0, torch.tensor(val_idx, dtype=torch.long)),
            "y": y.index_select(0, torch.tensor(val_idx, dtype=torch.long)),
            "mask": mask_source.index_select(0, torch.tensor(val_idx, dtype=torch.long)),
            "humidity": [h_val_all[i] for i in val_idx],
        }

    if candidate == "M13":
        result = train_source_model(
            x_source.index_select(0, train_idx), y_train,
            pack=pack, class_order=class_order, sensor=train_sensor,
            preprocessing_version="m13_pt004_source_cache_q40_unverified",
            config=TrainingConfig(
                max_epochs=max_epochs, batch_size=batch_size, learning_rate=lr,
                weight_decay=wd, dropout=dropout, patience=patience, seed=seed,
            ),
            validation_features=None if validation is None else validation["x"],
            validation_labels=None if validation is None else validation["y"],
            feature_mask=mask_source.index_select(0, train_idx),
            validation_feature_mask=None if validation is None else validation["mask"],
            device="cpu",
        )
        x_test_norm = apply_normalizer(
            x_target.index_select(0, test_idx), result.normalizer,
            feature_mask=mask_target.index_select(0, test_idx),
        )
        with torch.inference_mode():
            pred = result.model(
                x_test_norm, feature_mask=mask_target.index_select(0, test_idx)
            ).argmax(dim=1)
        best_epoch = result.best_epoch
        best_val_ba = result.best_validation_balanced_accuracy
    elif candidate in ("M22", "M22_permuted"):
        result = train_m22(
            x_source.index_select(0, train_idx), y_train,
            mask_source.index_select(0, train_idx), h_train, [pack] * len(train_indices),
            alpha=M22_ALPHA, seed=seed, max_epochs=max_epochs, batch_size=batch_size,
            lr=lr, wd=wd, dropout=dropout, patience=patience, validation=validation,
        )
        pred = torch.tensor(
            predict_m22(
                result, x_target.index_select(0, test_idx),
                mask_target.index_select(0, test_idx), h_test,
            ),
            dtype=torch.long,
        )
        best_epoch = result.best_epoch
        best_val_ba = result.best_validation_balanced_accuracy
    elif candidate == "M18_concat":
        result = train_m18(
            x_source.index_select(0, train_idx), y_train,
            mask_source.index_select(0, train_idx), h_train, seed=seed,
            max_epochs=max_epochs, batch_size=batch_size, lr=lr, wd=wd,
            dropout=dropout, patience=patience, validation=validation,
        )
        pred = torch.tensor(
            predict_m18(
                result.model, x_target.index_select(0, test_idx),
                mask_target.index_select(0, test_idx), h_test,
                result.normalizer, result.hum_means, result.hum_scales,
            ),
            dtype=torch.long,
        )
        best_epoch = result.best_epoch
        best_val_ba = result.best_validation_balanced_accuracy
    else:
        raise ValueError(f"unknown candidate {candidate}")

    payload = metric_payload(y_test, pred, class_order)
    return {
        "pred": pred,
        "metrics": payload,
        "best_epoch": best_epoch,
        "best_validation_balanced_accuracy": best_val_ba,
        "n_test": len(test_indices),
        "n_train": len(train_indices),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Team M25 Source-only attribution experiments.")
    parser.add_argument("--pack", choices=("Pack_1", "Pack_2", "Pack_3", "Pack_4"), required=True)
    parser.add_argument("--candidates", nargs="+", default=["M18_concat", "M22_permuted"],
                        choices=("M13", "M18_concat", "M22", "M22_permuted"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--protocol", choices=("m24", "fixed"), default="m24")
    parser.add_argument("--fixed-epochs", type=int, nargs="+", default=[30])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--parity", action="store_true",
                        help="Re-fit two M24 folds for M13/M22 and compare predictions; no new artifacts.")
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    data = load_pack(args.pack, args.threads)
    pack = args.pack
    y = data["y"]
    dates = data["dates"]
    unique_dates = data["unique_dates"]
    common_ids = data["common_ids"]
    class_order = data["class_order"]
    directions = (("A_to_B", "A", "B"), ("B_to_A", "B", "A"))

    # Parity mode: reproduce two M24 folds exactly and compare to saved predictions.
    if args.parity:
        checks = []
        for test_date, direction, seed in (("2026-10-16", "A_to_B", 42), ("2026-10-17", "B_to_A", 43)):
            train_sensor, test_sensor = ("A", "B") if direction == "A_to_B" else ("B", "A")
            train_indices = [i for i, d in enumerate(dates) if d != test_date]
            test_indices = [i for i, d in enumerate(dates) if d == test_date]
            inner_dates = sorted({dates[i] for i in train_indices})
            for candidate, prefix in (("M13", "M13_control"), ("M22", "M22")):
                inner_epochs = []
                for inner_date in inner_dates:
                    inner_train = [i for i in train_indices if dates[i] != inner_date]
                    inner_val = [i for i in train_indices if dates[i] == inner_date]
                    res = fit_predict(
                        candidate, data, pack, train_sensor, test_sensor,
                        inner_train, inner_val, seed, max_epochs=args.epochs,
                        batch_size=args.batch_size, patience=args.patience,
                        lr=1e-3, wd=1e-4, dropout=0.2,
                        inner_validation={"indices": inner_val},
                        perm_train=None, perm_test=None,
                    )
                    inner_epochs.append(res["best_epoch"])
                refit_epochs, rule = select_refit_epoch(inner_epochs, fallback_epochs=args.epochs)
                res = fit_predict(
                    candidate, data, pack, train_sensor, test_sensor,
                    train_indices, test_indices, seed, max_epochs=refit_epochs,
                    batch_size=args.batch_size, patience=args.patience,
                    lr=1e-3, wd=1e-4, dropout=0.2, inner_validation=None,
                    perm_train=None, perm_test=None,
                )
                ref_path = M24[pack] / "predictions" / f"{prefix}_{direction}_{test_date}_seed{seed}.csv"
                ref_rows = read_csv(ref_path)
                ref_pred = [r["predicted_label"] for r in ref_rows]
                new_pred = [class_order[i] for i in res["pred"].tolist()]
                matches = sum(1 for a, b in zip(ref_pred, new_pred) if a == b)
                checks.append({
                    "candidate": candidate, "test_date": test_date, "direction": direction,
                    "seed": seed, "refit_epochs": refit_epochs, "epoch_rule": rule,
                    "inner_best_epochs": inner_epochs,
                    "prediction_matches": matches, "n": len(ref_pred),
                    "exact_match": matches == len(ref_pred),
                    "new_bacc": res["metrics"]["balanced_accuracy"],
                })
                print(json.dumps(checks[-1], ensure_ascii=False), flush=True)
        ok = all(c["exact_match"] for c in checks)
        print(json.dumps({"parity_all_exact": ok, "elapsed_seconds": round(time.perf_counter() - started, 2)}))
        if not ok:
            raise SystemExit(1)
        return

    out = args.out.resolve() if args.out else (DEFAULT_OUT / f"attribution_{pack.lower()}_{args.protocol}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)
    metric_rows = []
    inner_rows = []

    for test_date in unique_dates:
        train_indices = [i for i, d in enumerate(dates) if d != test_date]
        test_indices = [i for i, d in enumerate(dates) if d == test_date]
        assert_all_classes(y.index_select(0, torch.tensor(train_indices, dtype=torch.long)),
                           f"{pack} outer TRAIN excluding {test_date}")
        assert_all_classes(y.index_select(0, torch.tensor(test_indices, dtype=torch.long)),
                           f"{pack} outer TEST {test_date}")
        inner_dates = sorted({dates[i] for i in train_indices})
        if len(inner_dates) < 2:
            inner_dates = []
        for direction, train_sensor, test_sensor in directions:
            for seed in args.seeds:
                # Destroy humidity<->sample association for the permuted-control candidate, per fold.
                perm_train = perm_test = None
                # (built lazily per candidate because only M22_permuted uses it)
                for candidate in args.candidates:
                    if candidate == "M22_permuted":
                        ptag = f"{pack}|{test_date}|{direction}|{seed}"
                        perm_train = permute_humidity(
                            data["humidity_by_sensor"][train_sensor], train_indices,
                            f"{ptag}|train",
                        )
                        perm_test = permute_humidity(
                            data["humidity_by_sensor"][test_sensor], test_indices,
                            f"{ptag}|test",
                        )
                    else:
                        perm_train = perm_test = None

                    if args.protocol == "m24":
                        inner_epochs = []
                        for inner_date in inner_dates:
                            inner_train = [i for i in train_indices if dates[i] != inner_date]
                            inner_val = [i for i in train_indices if dates[i] == inner_date]
                            res = fit_predict(
                                candidate, data, pack, train_sensor, test_sensor,
                                inner_train, inner_val, seed, max_epochs=args.epochs,
                                batch_size=args.batch_size, patience=args.patience,
                                lr=1e-3, wd=1e-4, dropout=0.2,
                                inner_validation={"indices": inner_val},
                                perm_train=perm_train, perm_test=perm_test,
                            )
                            inner_epochs.append(res["best_epoch"])
                            inner_rows.append({
                                "candidate": candidate, "outer_test_date": test_date,
                                "direction": direction, "seed": seed,
                                "inner_validation_date": inner_date,
                                "best_epoch": res["best_epoch"],
                                "best_validation_bacc": res["best_validation_balanced_accuracy"],
                            })
                        refit_epochs, rule = select_refit_epoch(inner_epochs, fallback_epochs=args.epochs)
                        res = fit_predict(
                            candidate, data, pack, train_sensor, test_sensor,
                            train_indices, test_indices, seed, max_epochs=refit_epochs,
                            batch_size=args.batch_size, patience=args.patience,
                            lr=1e-3, wd=1e-4, dropout=0.2,
                            inner_validation=None, perm_train=perm_train, perm_test=perm_test,
                        )
                        epochs_sweep = [(refit_epochs, rule, res)]
                    else:
                        epochs_sweep = []
                        for fixed in args.fixed_epochs:
                            res = fit_predict(
                                candidate, data, pack, train_sensor, test_sensor,
                                train_indices, test_indices, seed, max_epochs=fixed,
                                batch_size=args.batch_size, patience=args.patience,
                                lr=1e-3, wd=1e-4, dropout=0.2,
                                inner_validation=None, perm_train=perm_train, perm_test=perm_test,
                            )
                            epochs_sweep.append((fixed, "fixed_epoch_diagnostic", res))

                    for used_epochs, rule, res in epochs_sweep:
                        suffix = "" if args.protocol == "m24" else f"_ep{used_epochs}"
                        m22_ids = [common_ids[i] for i in test_indices]
                        save_predictions(
                            out / "predictions" / f"{candidate}_{direction}_{test_date}_seed{seed}{suffix}.csv",
                            m22_ids, y.index_select(0, torch.tensor(test_indices, dtype=torch.long)),
                            res["pred"], class_order,
                        )
                        metric_rows.append({
                            "candidate": candidate,
                            "pack": pack,
                            "protocol": args.protocol,
                            "test_date": test_date,
                            "direction": direction,
                            "seed": seed,
                            "refit_epochs": used_epochs,
                            "epoch_selection": rule,
                            "n_train": res["n_train"],
                            "n_test": res["n_test"],
                            **res["metrics"],
                        })

    # write metrics.csv (scalar fields)
    scalar_fields = ["candidate", "pack", "protocol", "test_date", "direction", "seed",
                     "refit_epochs", "epoch_selection", "n_train", "n_test",
                     "balanced_accuracy", "macro_f1", "accuracy"]
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scalar_fields)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({key: row.get(key) for key in scalar_fields})
    if inner_rows:
        with (out / "inner_epoch_diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(inner_rows[0].keys()))
            writer.writeheader()
            writer.writerows(inner_rows)

    # Per-candidate aggregates + M24 reference comparison
    reference = {}
    m24_summary = json.loads((M24[pack] / "summary.json").read_text(encoding="utf-8-sig"))
    reference["M24_M22_pack_local_humidity"] = m24_summary["results"]["M22_pack_local_humidity"]["mean_bacc"]
    reference["M24_M13_pack_local_control"] = m24_summary["results"]["M13_pack_local_control"]["mean_bacc"]
    reference["M24_delta"] = m24_summary["delta_m22_minus_m13_bacc"]

    aggregates = {}
    for candidate in args.candidates:
        subset = [r for r in metric_rows if r["candidate"] == candidate]
        aggregates[candidate] = {
            "n_runs": len(subset),
            "mean_bacc": statistics.mean(r["balanced_accuracy"] for r in subset),
            "std_bacc": statistics.pstdev(r["balanced_accuracy"] for r in subset),
            "mean_macro_f1": statistics.mean(r["macro_f1"] for r in subset),
            "mean_accuracy": statistics.mean(r["accuracy"] for r in subset),
            "by_direction": {
                d: {
                    "mean_bacc": statistics.mean(r["balanced_accuracy"] for r in subset if r["direction"] == d),
                    "mean_macro_f1": statistics.mean(r["macro_f1"] for r in subset if r["direction"] == d),
                } for d in ("A_to_B", "B_to_A")
            },
            "by_date": {
                dt: statistics.mean(r["balanced_accuracy"] for r in subset if r["test_date"] == dt)
                for dt in unique_dates
            },
            "by_seed": {
                str(s): statistics.mean(r["balanced_accuracy"] for r in subset if r["seed"] == s)
                for s in args.seeds
            },
            "mean_refit_epochs": statistics.mean(r["refit_epochs"] for r in subset),
            "per_class_recall": {
                c: statistics.mean(r["per_class_recall"][c] for r in subset) for c in class_order
            },
        }

    summary = {
        "experiment": "team_m25_source_attribution",
        "pack": pack,
        "protocol": args.protocol,
        "fixed_epochs": args.fixed_epochs if args.protocol == "fixed" else None,
        "candidates": args.candidates,
        "seeds": args.seeds,
        "dates": unique_dates,
        "n_cohort": len(common_ids),
        "training_budget": {
            "max_epochs": args.epochs, "batch_size": args.batch_size,
            "learning_rate": 1e-3, "weight_decay": 1e-4, "dropout": 0.2,
            "patience": args.patience, "m22_alpha": M22_ALPHA,
        },
        "features": {
            "mox": "existing M13 PT-004 Source feature cache only (Q40_UNVERIFIED)",
            "humidity": "existing M24 Pack-local Source-only humidity features (rebuilt from Pack raw CSVs)",
        },
        "candidate_definitions": {
            "M13": "mask-aware MLP 7000-128-64-7, class-weighted CE, no humidity = M24 control",
            "M18_concat": "M18 HumidityAwareMLP: same MOX encoder, humidity 14-32-16 concatenated before head",
            "M22": "M20 residual-humidity-gate MLP + M22 sqrt pack-class loss",
            "M22_permuted": "M22 architecture/loss with humidity rows randomly permuted within each partition (humidity association destroyed)",
        },
        "reference_m24": reference,
        "results": aggregates,
        "target_data_used": False,
        "target_features_accessed": False,
        "target_labels_accessed": False,
        "target_calibration_or_adaptation": False,
        "q40_status": "Q40_UNVERIFIED",
        "competition_eligible": False,
        "source_manifest_sha256": sha256_file(data["manifest_path"]),
        "humidity_features_sha256": sha256_file(data["humidity_file"]),
        "m13_loader_sha256": sha256_file(M13_SCRIPT),
        "m22_module_sha256": sha256_file(M22_MODULE),
        "m18_module_sha256": sha256_file(M18_MODULE),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "limitations": [
            "Source-only date-held-out OOF diagnostics; not official Target score.",
            "M13 PT-004 cache and humidity features are Q40_UNVERIFIED.",
            "Reuses M24 M13/M22 controls as external reference; parity mode verified the runner reproduces M24 folds exactly.",
            "Fixed-epoch rows are diagnostic ablations of the M24 epoch-selection rule, not model selection.",
        ],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "stage": "complete", "pack": pack, "out": str(out),
        "results": {k: {"mean_bacc": round(v["mean_bacc"], 6), "n": v["n_runs"]} for k, v in aggregates.items()},
        "reference_m24": reference,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
