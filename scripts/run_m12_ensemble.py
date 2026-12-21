#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M12 heterogeneous ensemble benchmark (seed 42; strict zero-shot only).

Experts: M0 original mask-aware MLP, M7 compact representation (shape+relative+
mask), M10 physics-aware R1/R2 shrinkage LDA. Common evaluation IDs are the
intersection of the three saved prediction manifests (M7 repeat-0 evaluation
cohort; M0/M10 full-cohort predictions restricted to those IDs by sample_id).

No backbone training, no production changes. Soft voting uses M0 checkpoint
softmax and M10 source-OOF temperature-scaled LDA probabilities; M7 model
checkpoints/probabilities were not saved, so M7 enters soft voting as a
one-hot pseudo-probability (uncalibrated diagnostic); hard voting uses classes.
Global weights are not fitted because source-side OOF probabilities are absent
for M0/M7 and retraining is prohibited; equal weights only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_p7_adaptation_modes import CHECKPOINT_DIRS, _load_context_batches  # noqa: E402
from src.torch_native.checkpoint import load_training_checkpoint  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.io import read_feature_manifest  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
SEED = 42
M7_REPEAT = 0
MODEL_KEYS = ("M0", "M7", "M10")
MODEL_LABELS = {"M0": "M0_original_MLP", "M7": "M7_compact_MLP", "M10": "M10_R1R2_LDA_shrinkage"}
SUBSETS = (
    ("M0",), ("M7",), ("M10",),
    ("M0", "M7"), ("M0", "M10"), ("M7", "M10"),
    ("M0", "M7", "M10"),
)


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def simple_class(value: str) -> str:
    return value.split("::")[-1]


def class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = compute_classification_metrics(
        torch.tensor(y_true, dtype=torch.long), torch.tensor(y_pred, dtype=torch.long), class_count=7
    )
    recall = result.per_class_recall.numpy()
    support = result.confusion_matrix.sum(dim=1).numpy()
    return {
        "balanced_accuracy": float(result.balanced_accuracy),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": result.confusion_matrix.tolist(),
        "support": [int(v) for v in support],
    }


def softmax_scores(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = scores / max(float(temperature), 1e-8)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(scores: np.ndarray, labels: np.ndarray) -> float:
    """Temperature minimizing NLL on source-side scores; no target labels."""
    best_t, best_nll = 1.0, float("inf")
    for temperature in np.linspace(0.2, 5.0, 97):
        probs = softmax_scores(scores, float(temperature))
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None))))
        if nll < best_nll:
            best_t, best_nll = float(temperature), nll
    return best_t


def fit_lda_scores(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Multiclass LDA scores; same fixed config as M10 shrinkage LDA."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    xtr = (x_train - mean) / std
    xev = (x_eval - mean) / std
    d = xtr.shape[1]
    means = np.stack([xtr[y_train == c].mean(axis=0) if np.any(y_train == c) else np.zeros(d) for c in range(7)])
    pooled = np.zeros((d, d), dtype=np.float64)
    total = 0
    for c in range(7):
        rows = xtr[y_train == c]
        if rows.shape[0] > 1:
            centered = rows - rows.mean(axis=0)
            pooled += centered.T @ centered
            total += rows.shape[0] - 1
    pooled = pooled / max(1, total)
    covariance = 0.8 * pooled + 0.2 * np.diag(np.diag(pooled)) + np.eye(d) * 1e-4
    inverse = np.linalg.inv(covariance)
    scores = xev @ inverse @ means.T - 0.5 * np.sum(means @ inverse * means, axis=1)
    return scores.astype(np.float64)


def reliability_metrics(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> dict:
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == labels).astype(float)
    ece = 0.0
    rows = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        if count == 0:
            rows.append({"bin_low": round(float(lower), 2), "bin_high": round(float(upper), 2), "n": 0, "accuracy": "", "confidence": ""})
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        ece += count / len(labels) * abs(accuracy - mean_confidence)
        rows.append({"bin_low": round(float(lower), 2), "bin_high": round(float(upper), 2), "n": count, "accuracy": round(accuracy, 6), "confidence": round(mean_confidence, 6)})
    nll = float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))
    onehot = np.eye(7)[labels]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return {"ece": float(ece), "nll": nll, "brier": brier, "reliability": rows}


def hard_vote(predictions: dict[str, np.ndarray], subset: tuple[str, ...]) -> np.ndarray:
    n = len(predictions[subset[0]])
    out = np.empty(n, dtype=int)
    priority = [predictions[name] for name in ("M0", "M10", "M7") if name in subset]
    for index in range(n):
        votes = [int(predictions[name][index]) for name in subset]
        counts = Counter(votes)
        best = max(counts.values())
        candidates = [v for v in votes if counts[v] == best]
        for chosen in [int(p[index]) for p in priority]:
            if chosen in candidates:
                out[index] = chosen
                break
    return out


def soft_vote(probabilities: dict[str, np.ndarray], subset: tuple[str, ...]) -> np.ndarray:
    average = np.mean([probabilities[name] for name in subset], axis=0)
    return average.argmax(axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-dir", default=str(PROJECT_ROOT / "data/processed/m11_physics_r12_20261222"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M12 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    manifest = {row["sample_id"]: row for row in read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")}
    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in PACKS:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    # Saved M0 predictions (full paired cohort).
    m0_rows = [
        row for row in read_csv(PROJECT_ROOT / "reports/competition_transfer_7class_eval_20261220/transfer_predictions.csv")
        if row["model"] == "mask_aware_mlp_7000_128_64_7_gelu" and row["variant"] == "primary_paired"
    ]
    m0_pred_by_id = {
        (row["pack"], row["direction"], row["sample_id"]): simple_class(row["predicted_class"])
        for row in m0_rows
    }
    # Saved M7 strict-zero-shot predictions: seed42, repeat 0 (predeclared; repeat selects evaluation IDs).
    m7_all = read_csv(PROJECT_ROOT / "reports/m7_representation_20261221/transfer_all/m7_transfer_predictions.csv")
    m7_rows = [
        row for row in m7_all
        if row["variant"] == "M0_strict_zero_shot" and row["checkpoint_seed"] == "42" and row["repeat"] == str(M7_REPEAT)
    ]
    m7_pred_by_id = {
        (row["pack"], row["direction"], row["sample_id"]): row["predicted_class"]
        for row in m7_rows
    }
    m7_ids_by_ctx = defaultdict(list)
    for row in m7_rows:
        m7_ids_by_ctx[(row["pack"], row["direction"])].append(row["sample_id"])

    # M0 probabilities from seed-42 checkpoints; audit argmax vs saved predictions.
    checkpoint_manifest = json.loads((CHECKPOINT_DIRS[SEED] / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    checkpoint_entries = {
        (entry["pack"], entry["direction"], entry["model"], entry["variant"]): entry
        for entry in checkpoint_manifest["checkpoints"]
        if entry["model"] == "mask_aware_mlp_7000_128_64_7_gelu" and entry["variant"] == "primary_paired"
    }
    m0_probs_by_id = {}
    m0_source_reliability = []
    m0_argmax_mismatches = 0
    raw_probs = {}
    for pack in PACKS:
        cache_root = PROJECT_ROOT / f"data/processed/pt004_7class_{pack}_20261220"
        feature_rows = read_feature_manifest(cache_root / "feature_manifest.csv")
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            entry = checkpoint_entries[(pack, direction, "mask_aware_mlp_7000_128_64_7_gelu", "primary_paired")]
            result = load_training_checkpoint(
                CHECKPOINT_DIRS[SEED] / entry["checkpoint_file"], expected_pack=pack,
                expected_class_order=tuple(f"{pack}::{name}" for name in CLASS_NAMES),
                expected_sensor=source_sensor, expected_preprocessing_version=entry["preprocessing_version"], device="cpu",
            )
            context = _load_context_batches(cache_root, feature_rows, pack, source_sensor, target_sensor)
            target = context["target"]
            target_norm = apply_normalizer(target.features.float(), result.normalizer, feature_mask=target.feature_masks.bool())
            with torch.no_grad():
                logits = result.model(target_norm, feature_mask=target.feature_masks.bool())
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            for sample_id, prob in zip(target.sample_ids, probs):
                m0_probs_by_id[(pack, direction, sample_id)] = prob
                saved = m0_pred_by_id[(pack, direction, sample_id)]
                if CLASS_NAMES[int(np.argmax(prob))] != saved:
                    m0_argmax_mismatches += 1
            # Source-train reliability only (source OOF checkpoint probabilities are not saved).
            source = context["source"]
            source_norm = apply_normalizer(source.features.float(), result.normalizer, feature_mask=source.feature_masks.bool())
            with torch.no_grad():
                source_probs = torch.softmax(result.model(source_norm, feature_mask=source.feature_masks.bool()), dim=1).cpu().numpy()
            m0_source_reliability.append({"pack": pack, "direction": direction, **reliability_metrics(source_probs, source.labels.numpy().astype(int))})
    if m0_argmax_mismatches:
        raise AssertionError(f"M0 checkpoint argmax mismatch vs saved predictions: {m0_argmax_mismatches}")

    # M10 R1/R2 LDA: deterministic scores, source-OOF temperature scaling, predictions/probabilities.
    features = {
        (pack, sensor): torch.load(Path(args.feature_dir) / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
        for pack in PACKS for sensor in ("A", "B")
    }
    m10_pred_by_id = {}
    m10_probs_by_id = {}
    m10_raw_probs_by_id = {}
    m10_source_oof_rows = []
    m10_calibration_rows = []
    m10_source_train_reliability = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            source = features[(pack, source_sensor)]
            target = features[(pack, target_sensor)]
            x_source = source["features"].numpy().astype(np.float32)
            y_source = source["labels"].numpy().astype(int)
            x_target = target["features"].numpy().astype(np.float32)
            # Source OOF scores for temperature scaling (date-grouped, only source sensor/labels).
            oof_scores = np.zeros((len(y_source), 7), dtype=np.float64)
            source_dates = np.asarray(source["dates"])
            for test_date in test_dates_by_pack[pack]:
                ev = source_dates == test_date
                tr = ~ev
                if not bool(ev.any()) or not bool(tr.any()):
                    continue
                oof_scores[ev] = fit_lda_scores(x_source[tr], y_source[tr], x_source[ev])
            source_oof = reliability_metrics(softmax_scores(oof_scores, 1.0), y_source)
            temperature = fit_temperature(oof_scores, y_source)
            source_oof_cal = reliability_metrics(softmax_scores(oof_scores, temperature), y_source)
            m10_source_oof_rows.append({
                "pack": pack, "direction": direction, "temperature": round(temperature, 6),
                "source_oof_ece_raw": round(source_oof["ece"], 6), "source_oof_ece_cal": round(source_oof_cal["ece"], 6),
                "source_oof_nll_raw": round(source_oof["nll"], 6), "source_oof_nll_cal": round(source_oof_cal["nll"], 6),
                "source_oof_brier_raw": round(source_oof["brier"], 6), "source_oof_brier_cal": round(source_oof_cal["brier"], 6),
            })
            target_scores = fit_lda_scores(x_source, y_source, x_target)
            raw_probs = softmax_scores(target_scores, 1.0)
            cal_probs = softmax_scores(target_scores, temperature)
            m10_calibration_rows.append({"pack": pack, "direction": direction, "temperature": round(temperature, 6)})
            source_train = fit_lda_scores(x_source, y_source, x_source)
            m10_source_train_reliability.append({"pack": pack, "direction": direction, **reliability_metrics(softmax_scores(source_train, temperature), y_source)})
            for sample_id, true_index, prob, raw_prob in zip(target["sample_ids"], target["labels"].numpy().astype(int), cal_probs, raw_probs):
                m10_probs_by_id[(pack, direction, sample_id)] = prob
                m10_raw_probs_by_id[(pack, direction, sample_id)] = raw_prob
                m10_pred_by_id[(pack, direction, sample_id)] = CLASS_NAMES[int(np.argmax(prob))]

    # Build common IDs by sample_id, then arrays for each context.
    context_ids = {}
    for pack in PACKS:
        for direction in DIRECTIONS:
            ids = sorted(set(m7_ids_by_ctx[(pack, direction)]) & set(sample_id for (p, d, sample_id) in m0_pred_by_id if p == pack and d == direction) & set(sample_id for (p, d, sample_id) in m10_pred_by_id if p == pack and d == direction))
            if not ids:
                raise AssertionError("Empty common evaluation ID set.")
            context_ids[(pack, direction)] = ids

    prediction_rows = []
    complementarity_rows = []
    calibration_rows = []
    reliability_rows = []
    hard_rows = []
    soft_rows = []
    oracle_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            ids = context_ids[(pack, direction)]
            y = np.array([CLASS_NAMES.index(simple_class(manifest[s]["class_label"])) for s in ids], dtype=int)
            preds = {
                "M0": np.array([CLASS_NAMES.index(m0_pred_by_id[(pack, direction, s)]) for s in ids]),
                "M7": np.array([CLASS_NAMES.index(m7_pred_by_id[(pack, direction, s)]) for s in ids]),
                "M10": np.array([CLASS_NAMES.index(m10_pred_by_id[(pack, direction, s)]) for s in ids]),
            }
            probs = {
                "M0": np.stack([m0_probs_by_id[(pack, direction, s)] for s in ids]),
                "M7": np.eye(7)[preds["M7"]],
                "M10": np.stack([m10_probs_by_id[(pack, direction, s)] for s in ids]),
            }
            for model_name in MODEL_KEYS:
                m = class_metrics(y, preds[model_name])
                prediction_rows.append({
                    "pack": pack, "direction": direction, "model": model_name, "n": len(ids),
                    "balanced_accuracy": round(m["balanced_accuracy"], 6),
                    "per_class_recall": json.dumps([round(v, 6) for v in m["per_class_recall"]]),
                    "confusion_matrix": json.dumps(m["confusion_matrix"]),
                    "support": json.dumps(m["support"]),
                })
                # Target reliability is diagnostic only; calibration fit was source-side.
                rel = reliability_metrics(probs[model_name], y)
                for bin_row in rel["reliability"]:
                    reliability_rows.append({"pack": pack, "direction": direction, "model": model_name, "probability": "one_hot" if model_name == "M7" else ("M10_calibrated" if model_name == "M10" else "M0_raw"), **bin_row})
                calibration_rows.append({
                    "pack": pack, "direction": direction, "model": model_name,
                    "target_ece": round(rel["ece"], 6), "target_nll": round(rel["nll"], 6), "target_brier": round(rel["brier"], 6),
                    "source_calibration": "M0 source-train only; M7 one-hot/unavailable; M10 source-OOF temperature-scaled",
                })
            # Error complementarity.
            correct = {name: preds[name] == y for name in MODEL_KEYS}
            patterns = {
                "only_M0": int((correct["M0"] & ~correct["M7"] & ~correct["M10"]).sum()),
                "only_M7": int((correct["M7"] & ~correct["M0"] & ~correct["M10"]).sum()),
                "only_M10": int((correct["M10"] & ~correct["M0"] & ~correct["M7"]).sum()),
                "M0_and_M7_only": int((correct["M0"] & correct["M7"] & ~correct["M10"]).sum()),
                "M0_and_M10_only": int((correct["M0"] & correct["M10"] & ~correct["M7"]).sum()),
                "M7_and_M10_only": int((correct["M7"] & correct["M10"] & ~correct["M0"]).sum()),
                "all_three": int((correct["M0"] & correct["M7"] & correct["M10"]).sum()),
                "none": int((~correct["M0"] & ~correct["M7"] & ~correct["M10"]).sum()),
            }
            complementarity_rows.append({"pack": pack, "direction": direction, "n": len(ids), **patterns})
            # Hard/soft voting for all 7 subsets.
            for subset in SUBSETS:
                label = "+".join(subset)
                hard_pred = hard_vote(preds, subset)
                soft_pred = soft_vote(probs, subset)
                for method, votes in (("hard", hard_pred), ("soft", soft_pred)):
                    m = class_metrics(y, votes)
                    row = {
                        "pack": pack, "direction": direction, "subset": label, "method": method, "n": len(ids),
                        "balanced_accuracy": round(m["balanced_accuracy"], 6),
                        "per_class_recall": json.dumps([round(v, 6) for v in m["per_class_recall"]]),
                        "confusion_matrix": json.dumps(m["confusion_matrix"]),
                        "support": json.dumps(m["support"]),
                        "M7_probability": "one_hot_unavailable" if "M7" in subset else "",
                    }
                    (hard_rows if method == "hard" else soft_rows).append(row)
            # Diagnostic oracle: choose M0 if correct, else M7 if correct, else M10 if correct, else M0.
            oracle = preds["M0"].copy()
            use7 = ~correct["M0"] & correct["M7"]
            use10 = ~correct["M0"] & ~correct["M7"] & correct["M10"]
            oracle[use7] = preds["M7"][use7]
            oracle[use10] = preds["M10"][use10]
            om = class_metrics(y, oracle)
            oracle_rows.append({
                "pack": pack, "direction": direction, "n": len(ids),
                "oracle_accuracy": round(float(np.mean(oracle == y)), 6),
                "oracle_bacc": round(om["balanced_accuracy"], 6),
                "note": "unreachable upper bound using evaluation labels for analysis only",
            })

    write_csv(out / "m12_pairwise_predictions.csv", prediction_rows)
    write_csv(out / "m12_error_complementarity.csv", complementarity_rows)
    write_csv(out / "m12_hard_voting_results.csv", hard_rows)
    write_csv(out / "m12_soft_voting_results.csv", soft_rows)
    write_csv(out / "m12_oracle_results.csv", oracle_rows)
    write_csv(out / "m12_target_calibration.csv", calibration_rows)
    write_csv(out / "m12_reliability_bins.csv", reliability_rows)
    write_csv(out / "m12_source_calibration.csv", [{"model": "M0", "source": "source-train in-sample only; OOF checkpoint probs unavailable", **r} for r in m0_source_reliability] + [{"model": "M10", "source": "source-date OOF; temperature scaling", **r} for r in m10_source_oof_rows] + [{"model": "M10", "source": "source-train in-sample (diagnostic)", **r} for r in m10_source_train_reliability])
    write_csv(out / "m12_m10_temperatures.csv", m10_calibration_rows)

    # Summaries over 8 contexts; deltas vs M0; class drops.
    def summarize(rows, label):
        grouped = defaultdict(list)
        for row in rows:
            grouped[(row.get("subset", row.get("model", "")), row.get("method", "single"))].append(row)
        output = []
        for (name, method), items in sorted(grouped.items()):
            bacc = [float(r["balanced_accuracy"]) for r in items]
            recalls = np.array([json.loads(r["per_class_recall"]) for r in items])
            output.append({
                "ensemble": name, "method": method, "n_contexts": len(items),
                "mean_bacc": round(float(np.mean(bacc)), 6),
                "sd_contexts": round(float(np.std(bacc, ddof=1)) if len(bacc) > 1 else 0.0, 6),
                "air_mean_recall": round(float(recalls[:, 0].mean()), 6),
                "A5_mean_recall": round(float(recalls[:, 5].mean()), 6),
                "A3_mean_recall": round(float(recalls[:, 3].mean()), 6),
                "A6_mean_recall": round(float(recalls[:, 6].mean()), 6),
                "per_class_mean": json.dumps([round(float(recalls[:, i].mean()), 6) for i in range(7)]),
            })
        return output
    single_rows = [{"pack": r["pack"], "direction": r["direction"], "subset": r["model"], "method": "single", **{k: r[k] for k in ("n", "balanced_accuracy", "per_class_recall", "confusion_matrix", "support")}} for r in prediction_rows]
    all_votes = single_rows + hard_rows + soft_rows
    summary = summarize(all_votes, "all")
    write_csv(out / "m12_ensemble_summary.csv", summary)
    # M0 reference on common IDs for deltas.
    m0_ref = {r["model"]: r for r in prediction_rows if r["model"] == "M0"}
    m0_by_ctx = {(r["pack"], r["direction"]): r for r in prediction_rows if r["model"] == "M0"}
    comparison = []
    for row in all_votes:
        m0 = m0_by_ctx[(row["pack"], row["direction"])]
        delta = float(row["balanced_accuracy"]) - float(m0["balanced_accuracy"])
        rec = np.array(json.loads(row["per_class_recall"])); rec0 = np.array(json.loads(m0["per_class_recall"]))
        comparison.append({
            "pack": row["pack"], "direction": row["direction"], "ensemble": row["subset"], "method": row["method"],
            "balanced_accuracy": row["balanced_accuracy"], "delta_vs_M0_common": round(delta, 6),
            "air_delta": round(float(rec[0] - rec0[0]), 6), "A5_delta": round(float(rec[5] - rec0[5]), 6),
            "A3_delta": round(float(rec[3] - rec0[3]), 6), "A6_delta": round(float(rec[6] - rec0[6]), 6),
        })
    write_csv(out / "m12_comparison_vs_M0.csv", comparison)
    # Go/no-go per ensemble/method.
    go = []
    for (ens, method), items in sorted(defaultdict(list, {k: [r for r in comparison if (r["ensemble"], r["method"]) == k] for k in set((r["ensemble"], r["method"]) for r in comparison)}).items()):
        mean_delta = float(np.mean([r["delta_vs_M0_common"] for r in items]))
        improved = sum(1 for r in items if r["delta_vs_M0_common"] > 0)
        go.append({
            "ensemble": ens, "method": method, "mean_delta_vs_M0": round(mean_delta, 6),
            "contexts_improved": improved, "n_contexts": len(items),
            "mean_air_delta": round(float(np.mean([r["air_delta"] for r in items])), 6),
            "mean_A5_delta": round(float(np.mean([r["A5_delta"] for r in items])), 6),
            "mean_A3_delta": round(float(np.mean([r["A3_delta"] for r in items])), 6),
            "go_criteria": "mean_delta>=.03 and >=6/8 improved and air/A5/A3 drops <=.05 and not driven by one Pack",
        })
    write_csv(out / "m12_go_no_go.csv", go)
    checks = {
        "seed": SEED,
        "m7_repeat": M7_REPEAT,
        "packs": list(PACKS),
        "directions": list(DIRECTIONS),
        "common_ids_by_context": {f"{k[0]}|{k[1]}": len(v) for k, v in context_ids.items()},
        "id_alignment": "sample_id intersection; M0/M10 full-cohort predictions restricted to M7 repeat-0 evaluation IDs; no array-index alignment",
        "m0_checkpoint_argmax_mismatches": m0_argmax_mismatches,
        "m0_probabilities": "seed42 p4 checkpoints, target inference only",
        "m10_probabilities": "R1/R2 LDA scores; temperature scaling fitted on source-date OOF only; no target labels",
        "m7_probabilities": "UNAVAILABLE: source compact model checkpoints were not saved; M7 enters soft voting as one-hot pseudo-probability (uncalibrated diagnostic); hard voting uses classes",
        "global_weights": "NOT fitted: source-side OOF probabilities unavailable for M0/M7; retraining prohibited; equal weights only; no target-label tuning",
        "few_shot": "not included; no M6 training; strict zero-shot only",
        "target_labels": "scoring only; oracle uses labels for analysis only and is explicitly unreachable",
        "production_changed": False,
    }
    (out / "m12_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "schema": "m12_ensemble_v1",
        "experts": {"M0": "original mask-aware MLP checkpoint seed42; softmax probabilities", "M7": "compact shape+relative+mask MLP predictions; probabilities unavailable; one-hot fallback", "M10": "R1/R2 physics LDA shrinkage; source-OOF temperature-scaled probabilities"},
        "common_eval_ids": "M7 repeat-0 evaluation IDs (N-35 per context); M0/M10 restricted by sample_id",
        "methods": ["single", "hard voting", "soft voting equal weight"],
        "fusion_weights": "equal only; no target-label weights; source OOF weights not feasible for all experts without retraining",
        "seed": SEED, "m7_repeat": M7_REPEAT,
        "production_changed": False,
    }
    (out / "m12_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "summaries": len(summary), "checks": len(checks)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
