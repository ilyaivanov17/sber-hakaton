#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detailed source-only M21/M22 paired confusion-transition diagnostics."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/m22_pack_class_balanced_loss_20261225/source_cv"
P21 = ROOT / "artifacts/m21_humidity_modality_dropout_20261225/source_cv/m21_inner_validation_predictions.csv"
P22 = BASE / "m22_inner_validation_predictions.csv"
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    p21, p22 = read_csv(P21), read_csv(P22)
    key = lambda r: (r["direction"], r["outer_fold_id"], r["inner_fold_id"], int(r["seed"]), r["sample_id"])
    d21 = {key(r): r for r in p21}
    d22 = {key(r): r for r in p22}
    if set(d21) != set(d22) or len(d21) != len(p21) or len(d22) != len(p22):
        raise RuntimeError("M21/M22 inner prediction key mismatch or duplicates")
    transitions = Counter()
    by_class = defaultdict(Counter)
    by_context = defaultdict(Counter)
    confusion_m21 = Counter()
    confusion_m22 = Counter()
    by_class_confusion = Counter()
    by_context_confusion = Counter()
    for k in sorted(d21):
        a, b = d21[k], d22[k]
        if a["true_class"] != b["true_class"]:
            raise RuntimeError(f"True-class mismatch: {k}")
        true = a["true_class"]
        pred21, pred22 = a["predicted_class"], b["predicted_class"]
        correct21, correct22 = true == pred21, true == pred22
        state = "both_correct" if correct21 and correct22 else (
            "M22_fixed" if correct22 else ("M22_broke" if correct21 else "both_wrong")
        )
        transitions[(true, pred21, pred22)] += 1
        by_class[true][state] += 1
        pack = k[1].split("_leave_date_", 1)[0]
        ctx = (pack, k[0])
        by_context[ctx][state] += 1
        if not correct21:
            confusion_m21[(true, pred21)] += 1
        if not correct22:
            confusion_m22[(true, pred22)] += 1
        if pred21 != pred22:
            by_class_confusion[(true, pred21, pred22)] += 1
            by_context_confusion[(pack, k[0], true, pred21, pred22)] += 1

    # Detailed true-class source transitions.
    class_rows = []
    for label in CLASSES:
        c = by_class[label]
        class_rows.append({
            "true_class": label,
            "n": sum(c.values()),
            "both_correct": c["both_correct"],
            "M22_fixed_M21_error": c["M22_fixed"],
            "M22_broke_M21_correct": c["M22_broke"],
            "both_wrong": c["both_wrong"],
            "net_M22_correct_delta": c["M22_fixed"] - c["M22_broke"],
            "M21_error_rate": (c["M22_fixed"] + c["both_wrong"]) / sum(c.values()),
            "M22_error_rate": (c["M22_fixed"] * 0 + c["both_wrong"] + c["M22_broke"]) / sum(c.values()),
        })

    # Most frequent class-to-class error shifts by true class.
    shift_rows = []
    for (true, pred21, pred22), n in by_class_confusion.most_common():
        shift_rows.append({
            "true_class": true,
            "M21_prediction": pred21,
            "M22_prediction": pred22,
            "count": n,
            "M21_correct": pred21 == true,
            "M22_correct": pred22 == true,
        })

    # Context-level paired correctness and net gains.
    context_rows = []
    for (pack, direction), c in sorted(by_context.items()):
        n = sum(c.values())
        fixed, broken = c["M22_fixed"], c["M22_broke"]
        context_rows.append({
            "pack": pack,
            "direction": direction,
            "n": n,
            "M22_fixed_M21_error": fixed,
            "M22_broke_M21_correct": broken,
            "both_correct": c["both_correct"],
            "both_wrong": c["both_wrong"],
            "net_M22_correct_delta": fixed - broken,
            "net_per_1000": 1000 * (fixed - broken) / n,
        })

    # Per-class confusion destinations (where remaining errors land).
    dest_rows = []
    for label in CLASSES:
        for model, counter in (("M21", confusion_m21), ("M22", confusion_m22)):
            errors = [(dst, count) for (truth, dst), count in counter.items() if truth == label]
            total = sum(v for _, v in errors)
            for dst, count in sorted(errors, key=lambda x: -x[1])[:5]:
                dest_rows.append({
                    "true_class": label,
                    "model": model,
                    "wrong_prediction": dst,
                    "count": count,
                    "share_of_errors": count / total if total else 0.0,
                    "all_error_count": total,
                })

    out = BASE / "inner_validation_posthoc"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "confusion_transition_by_class.csv", class_rows)
    write_csv(out / "confusion_prediction_shifts.csv", shift_rows)
    write_csv(out / "confusion_context_transitions.csv", context_rows)
    write_csv(out / "top_error_destinations.csv", dest_rows)
    report = {
        "status": "PASS",
        "scope": "Source inner validation predictions only; no target files read.",
        "prediction_rows_paired": len(d21),
        "unique_prediction_keys": len(d21),
        "overall_transition_counts": {
            "both_correct": sum(row["both_correct"] for row in class_rows),
            "M22_fixed_M21_error": sum(row["M22_fixed_M21_error"] for row in class_rows),
            "M22_broke_M21_correct": sum(row["M22_broke_M21_correct"] for row in class_rows),
            "both_wrong": sum(row["both_wrong"] for row in class_rows),
            "net_correct_delta": sum(row["net_M22_correct_delta"] for row in class_rows),
        },
        "per_class_transition": class_rows,
        "context_transition": context_rows,
        "largest_prediction_shifts": shift_rows[:40],
        "note": "Inner validation predictions participate in epoch selection; descriptive only, not an independent holdout estimate.",
    }
    (out / "CONFUSION_TRANSITIONS.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
