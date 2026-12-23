#!/usr/bin/env python3
"""Audit paired -> source_only prediction transitions for Pack_4, seeds 42/43/44.

Reads only existing transfer_predictions.csv files. It does not train models,
read raw sensor CSVs, modify caches, or modify source reports.

Outputs (created only if absent):
  - summary.json
  - run_metrics.csv
  - aggregate_metrics.csv
  - class_recall_changes.csv
  - class_prediction_transitions.csv
  - confusion_counts.csv
  - changed_samples.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

PACK = "Pack_4"
CLASSES = [
    "Pack_4::air",
    "Pack_4::Analyte_1",
    "Pack_4::Analyte_2",
    "Pack_4::Analyte_3",
    "Pack_4::Analyte_4",
    "Pack_4::Analyte_5",
    "Pack_4::Analyte_6",
]
DIRECTIONS = ["A_to_B", "B_to_A"]
MODELS = [
    "mask_aware_mlp_7000_128_64_7_gelu",
    "cnn1d_70_32_16_7_gelu",
]
VARIANTS = ["primary_paired", "source_only"]
REQUIRED_COLUMNS = {
    "pack", "direction", "variant", "model", "sample_id",
    "true_class", "predicted_class",
}


def read_rows(path: Path) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fields
        if missing:
            raise ValueError(f"{path}: missing columns: {sorted(missing)}")
        rows = [dict(r) for r in reader]
    return rows


def safe_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sd(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def metric_for(pred_by_id: Mapping[str, str], true_by_id: Mapping[str, str]) -> Tuple[float, float, dict]:
    n = len(true_by_id)
    correct = sum(pred_by_id[sid] == true_by_id[sid] for sid in true_by_id)
    accuracy = correct / n if n else float("nan")
    recalls = {}
    for cls in CLASSES:
        ids = [sid for sid, label in true_by_id.items() if label == cls]
        recalls[cls] = (
            sum(pred_by_id[sid] == cls for sid in ids) / len(ids)
            if ids else float("nan")
        )
    ba = sum(recalls.values()) / len(CLASSES)
    return accuracy, ba, recalls


def load_seed(seed: int, path: Path, expected_n: int):
    rows = read_rows(path)
    rows = [r for r in rows if r["pack"].strip() == PACK]
    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for r in rows:
        key = (r["direction"].strip(), r["model"].strip(), r["variant"].strip())
        grouped[key].append(r)

    expected_keys = {
        (direction, model, variant)
        for direction in DIRECTIONS for model in MODELS for variant in VARIANTS
    }
    missing_keys = expected_keys - set(grouped)
    extra_keys = set(grouped) - expected_keys
    if missing_keys or extra_keys:
        raise ValueError(
            f"seed {seed}: unexpected run groups; missing={sorted(missing_keys)}, "
            f"extra={sorted(extra_keys)}. Check that this file is the intended Pack_4 transfer run."
        )

    by_group: Dict[Tuple[str, str, str], dict] = {}
    for key in sorted(expected_keys):
        group = grouped[key]
        if len(group) != expected_n:
            raise ValueError(f"seed {seed} {key}: expected {expected_n} rows, got {len(group)}")
        ids = [r["sample_id"].strip() for r in group]
        if len(ids) != len(set(ids)):
            raise ValueError(f"seed {seed} {key}: duplicate sample_id rows")
        true_by_id, pred_by_id = {}, {}
        for r in group:
            sid = r["sample_id"].strip()
            true = r["true_class"].strip()
            pred = r["predicted_class"].strip()
            if true not in CLASSES or pred not in CLASSES:
                raise ValueError(f"seed {seed} {key}: non-canonical label at {sid}: true={true!r}, pred={pred!r}")
            true_by_id[sid] = true
            pred_by_id[sid] = pred
        by_group[key] = {"true": true_by_id, "pred": pred_by_id, "run_ids": sorted({r.get("run_id", "") for r in group})}

    for direction in DIRECTIONS:
        for model in MODELS:
            paired = by_group[(direction, model, "primary_paired")]
            source = by_group[(direction, model, "source_only")]
            paired_ids, source_ids = set(paired["true"]), set(source["true"])
            if paired_ids != source_ids:
                only_paired = sorted(paired_ids - source_ids)[:5]
                only_source = sorted(source_ids - paired_ids)[:5]
                raise ValueError(
                    f"seed {seed} {direction} {model}: target IDs differ between variants; "
                    f"only_paired_examples={only_paired}, only_source_examples={only_source}"
                )
            for sid in paired_ids:
                if paired["true"][sid] != source["true"][sid]:
                    raise ValueError(f"seed {seed} {direction} {model}: true label differs for {sid}")

    return by_group


def build_audit(seed_data: Mapping[int, dict], expected_n: int):
    run_metrics, class_recall, transitions, confusion, changed_samples = [], [], [], [], []
    aggregate_values: Dict[Tuple[str, str, str], dict] = {}
    per_seed_deltas: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    per_seed_paired_ba: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    per_seed_source_ba: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    per_class_deltas: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
    per_class_improved: Counter = Counter()
    per_class_tied: Counter = Counter()
    per_class_worsened: Counter = Counter()
    prediction_change_totals = []

    # Ensure all seeds use the identical target set for each direction/model.
    for direction in DIRECTIONS:
        for model in MODELS:
            reference = set(seed_data[42][(direction, model, "primary_paired")]["true"])
            for seed in (43, 44):
                actual = set(seed_data[seed][(direction, model, "primary_paired")]["true"])
                if actual != reference:
                    raise ValueError(
                        f"Target ID set differs across seeds for {direction} {model}, seed {seed}; "
                        f"missing_from_seed={sorted(reference-actual)[:5]}, "
                        f"extra_in_seed={sorted(actual-reference)[:5]}"
                    )

    for seed in sorted(seed_data):
        data = seed_data[seed]
        for direction in DIRECTIONS:
            for model in MODELS:
                paired = data[(direction, model, "primary_paired")]
                source = data[(direction, model, "source_only")]
                truth = paired["true"]
                p_pred, s_pred = paired["pred"], source["pred"]
                p_acc, p_ba, p_recalls = metric_for(p_pred, truth)
                s_acc, s_ba, s_recalls = metric_for(s_pred, truth)
                delta_ba = s_ba - p_ba
                key = (direction, model, "all")
                per_seed_deltas[key].append(delta_ba)
                per_seed_paired_ba[key].append(p_ba)
                per_seed_source_ba[key].append(s_ba)
                for variant, acc, ba, preds, recalls in [
                    ("primary_paired", p_acc, p_ba, p_pred, p_recalls),
                    ("source_only", s_acc, s_ba, s_pred, s_recalls),
                ]:
                    run_metrics.append({
                        "seed": seed, "direction": direction, "model": model,
                        "variant": variant, "n_target": len(truth),
                        "accuracy": f"{acc:.9f}", "balanced_accuracy": f"{ba:.9f}",
                        "run_ids": ";".join(data[(direction, model, variant)]["run_ids"]),
                    })
                    for true_cls in CLASSES:
                        confusion_counter = Counter(
                            preds[sid] for sid, actual in truth.items() if actual == true_cls
                        )
                        for pred_cls in CLASSES:
                            confusion.append({
                                "seed": seed, "direction": direction, "model": model,
                                "variant": variant, "true_class": true_cls,
                                "predicted_class": pred_cls,
                                "count": confusion_counter.get(pred_cls, 0),
                            })

                total_changed = sum(p_pred[sid] != s_pred[sid] for sid in truth)
                wrong_to_correct = sum(p_pred[sid] != truth[sid] and s_pred[sid] == truth[sid] for sid in truth)
                correct_to_wrong = sum(p_pred[sid] == truth[sid] and s_pred[sid] != truth[sid] for sid in truth)
                prediction_change_totals.append({
                    "seed": seed, "direction": direction, "model": model,
                    "target_ids_compared": len(truth), "predictions_changed": total_changed,
                    "fraction_changed": total_changed / len(truth),
                    "wrong_to_correct": wrong_to_correct,
                    "correct_to_wrong": correct_to_wrong,
                    "net_correctness_change": wrong_to_correct - correct_to_wrong,
                    "paired_BA": p_ba, "source_only_BA": s_ba, "delta_BA": delta_ba,
                })

                # Transition table is stratified by true class, so class-specific
                # error flows (e.g. true Analyte_2 -> paired pred -> source pred) are explicit.
                transition_counter = Counter(
                    (truth[sid], p_pred[sid], s_pred[sid]) for sid in truth
                )
                for (true_cls, old_pred, new_pred), count in sorted(transition_counter.items()):
                    transitions.append({
                        "seed": seed, "direction": direction, "model": model,
                        "true_class": true_cls, "paired_prediction": old_pred,
                        "source_only_prediction": new_pred, "count": count,
                    })

                for true_cls in CLASSES:
                    ids = [sid for sid, label in truth.items() if label == true_cls]
                    p_correct = sum(p_pred[sid] == true_cls for sid in ids)
                    s_correct = sum(s_pred[sid] == true_cls for sid in ids)
                    w2c = sum(p_pred[sid] != true_cls and s_pred[sid] == true_cls for sid in ids)
                    c2w = sum(p_pred[sid] == true_cls and s_pred[sid] != true_cls for sid in ids)
                    p_recall = p_recalls[true_cls]
                    s_recall = s_recalls[true_cls]
                    delta = s_recall - p_recall
                    ckey = (direction, model, true_cls, "recall")
                    per_class_deltas[ckey].append(delta)
                    if delta > 1e-12:
                        per_class_improved[ckey] += 1
                    elif delta < -1e-12:
                        per_class_worsened[ckey] += 1
                    else:
                        per_class_tied[ckey] += 1
                    class_recall.append({
                        "seed": seed, "direction": direction, "model": model,
                        "true_class": true_cls, "n_true": len(ids),
                        "paired_correct": p_correct, "source_only_correct": s_correct,
                        "wrong_to_correct": w2c, "correct_to_wrong": c2w,
                        "paired_recall": f"{p_recall:.9f}",
                        "source_only_recall": f"{s_recall:.9f}",
                        "delta_recall": f"{delta:.9f}",
                    })

                for sid in sorted(truth):
                    if p_pred[sid] != s_pred[sid]:
                        changed_samples.append({
                            "seed": seed, "direction": direction, "model": model,
                            "sample_id": sid, "true_class": truth[sid],
                            "paired_prediction": p_pred[sid],
                            "source_only_prediction": s_pred[sid],
                            "paired_correct": int(p_pred[sid] == truth[sid]),
                            "source_only_correct": int(s_pred[sid] == truth[sid]),
                            "change": (
                                "wrong_to_correct" if p_pred[sid] != truth[sid] and s_pred[sid] == truth[sid]
                                else "correct_to_wrong" if p_pred[sid] == truth[sid] and s_pred[sid] != truth[sid]
                                else "wrong_to_different_wrong"
                            ),
                        })

    aggregate_metrics = []
    for direction in DIRECTIONS:
        for model in MODELS:
            key = (direction, model, "all")
            d = per_seed_deltas[key]
            p = per_seed_paired_ba[key]
            s = per_seed_source_ba[key]
            aggregate_metrics.append({
                "direction": direction, "model": model, "n_seeds": len(d),
                "paired_BA_mean": f"{statistics.mean(p):.9f}",
                "paired_BA_sd": f"{sd(p):.9f}",
                "source_only_BA_mean": f"{statistics.mean(s):.9f}",
                "source_only_BA_sd": f"{sd(s):.9f}",
                "delta_BA_mean": f"{statistics.mean(d):.9f}",
                "delta_BA_sd": f"{sd(d):.9f}",
                "seeds_source_only_better": sum(x > 1e-12 for x in d),
                "seeds_tied": sum(abs(x) <= 1e-12 for x in d),
                "seeds_source_only_worse": sum(x < -1e-12 for x in d),
            })

    aggregate_class_recall = []
    for direction in DIRECTIONS:
        for model in MODELS:
            for cls in CLASSES:
                key = (direction, model, cls, "recall")
                vals = per_class_deltas[key]
                aggregate_class_recall.append({
                    "direction": direction, "model": model, "true_class": cls,
                    "n_seeds": len(vals), "mean_delta_recall": f"{statistics.mean(vals):.9f}",
                    "sd_delta_recall": f"{sd(vals):.9f}",
                    "seeds_improved": per_class_improved[key],
                    "seeds_tied": per_class_tied[key],
                    "seeds_worsened": per_class_worsened[key],
                })

    return {
        "run_metrics": run_metrics,
        "aggregate_metrics": aggregate_metrics,
        "class_recall": class_recall,
        "aggregate_class_recall": aggregate_class_recall,
        "transitions": transitions,
        "confusion": confusion,
        "changed_samples": changed_samples,
        "prediction_change_totals": prediction_change_totals,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed42", type=Path, default=Path("reports/competition_transfer_7class_eval_20261220/transfer_predictions.csv"))
    parser.add_argument("--seed43", type=Path, default=Path("reports/p6_pack4_unpaired_ablation_seed43_20261221/transfer_predictions.csv"))
    parser.add_argument("--seed44", type=Path, default=Path("reports/p6_pack4_unpaired_ablation_seed44_20261221/transfer_predictions.csv"))
    parser.add_argument("--expected-target-n", type=int, default=485)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p6_pack4_unpaired_transition_audit_20261221"))
    args = parser.parse_args()

    sources = {42: args.seed42, 43: args.seed43, 44: args.seed44}
    seed_data = {}
    for seed, path in sources.items():
        print(f"[read] seed={seed} file={path}")
        seed_data[seed] = load_seed(seed, path, args.expected_target_n)

    result = build_audit(seed_data, args.expected_target_n)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "run_metrics.csv": (list(result["run_metrics"][0].keys()), result["run_metrics"]),
        "aggregate_metrics.csv": (list(result["aggregate_metrics"][0].keys()), result["aggregate_metrics"]),
        "class_recall_changes.csv": (list(result["class_recall"][0].keys()), result["class_recall"]),
        "aggregate_class_recall_changes.csv": (list(result["aggregate_class_recall"][0].keys()), result["aggregate_class_recall"]),
        "class_prediction_transitions.csv": (list(result["transitions"][0].keys()), result["transitions"]),
        "confusion_counts.csv": (list(result["confusion"][0].keys()), result["confusion"]),
        "changed_samples.csv": (list(result["changed_samples"][0].keys()) if result["changed_samples"] else [
            "seed", "direction", "model", "sample_id", "true_class", "paired_prediction",
            "source_only_prediction", "paired_correct", "source_only_correct", "change"
        ], result["changed_samples"]),
    }
    for name, (fields, rows) in outputs.items():
        safe_write_csv(args.out_dir / name, fields, rows)

    summary = {
        "status": "passed",
        "pack": PACK,
        "seeds": [42, 43, 44],
        "expected_target_n_per_run": args.expected_target_n,
        "source_files": {str(seed): str(path) for seed, path in sources.items()},
        "checks": [
            "all 3 seed files contain Pack_4 A_to_B/B_to_A, MLP/CNN, paired/source_only groups",
            "every run has the expected target row count and unique sample_id values",
            "paired and source_only target IDs and true labels match within each seed/direction/model",
            "the target ID set matches across all three seeds for each direction/model",
            "all true and predicted labels belong to the seven canonical Pack_4 classes",
        ],
        "aggregate_metrics": result["aggregate_metrics"],
        "prediction_change_totals": result["prediction_change_totals"],
        "aggregate_class_recall_changes": result["aggregate_class_recall"],
        "outputs": [str(args.out_dir / name) for name in outputs] + [str(args.out_dir / "summary.json")],
        "limitations": [
            "This is an analysis of saved predictions, not a new training or evaluation run.",
            "It does not establish the organizer-approved TRAIN/held-out/TEST split.",
            "Class-specific transitions describe prediction changes on the same local target IDs; they do not establish causal benefit of unpaired training data.",
        ],
    }
    summary_path = args.out_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {summary_path}")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote audit files to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
