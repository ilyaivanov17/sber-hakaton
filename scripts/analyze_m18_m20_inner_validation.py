#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired M18/M20 inner-validation diagnostic; source-only, no training or selection."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
M20 = ROOT / "artifacts/m20_residual_humidity_gating_20261225"
OUTER_REPORT = M20 / "source_cv_comparison_M18_M20_20261225/source_cv_posthoc_summary.json"
EXPECTED = 216
SEEDS = (42, 43, 44)
DIRECTIONS = ("A_to_B", "B_to_A")


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def pearson(xs, ys):
    mx, my = mean(xs), mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    den = (sum(x*x for x in dx) * sum(y*y for y in dy)) ** 0.5
    return sum(x*y for x, y in zip(dx, dy)) / den if den else None


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and xs[order[j]] == xs[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2
        for k in range(i, j):
            out[order[k]] = rank
        i = j
    return out


def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys))


def load_rows(path):
    rows = read_csv(path)
    if len(rows) != EXPECTED:
        raise RuntimeError(f"Expected {EXPECTED} inner rows in {path}, got {len(rows)}")
    result = {}
    for r in rows:
        key = (r["direction"], r["outer_fold_id"], int(r["seed"]), r["inner_fold_id"])
        if key in result:
            raise RuntimeError(f"Duplicate inner-validation key: {path} {key}")
        if r["direction"] not in DIRECTIONS or int(r["seed"]) not in SEEDS:
            raise RuntimeError(f"Unexpected direction/seed in {path}: {r}")
        if str(r["outer_test_used_for_selection"]).casefold() != "false":
            raise RuntimeError(f"Outer TEST selection flag not false: {path} {key}")
        result[key] = r
    return result


def pack_from_fold(fold_id):
    m = re.fullmatch(r"(Pack_[1-4])_leave_date_\d{4}-\d{2}-\d{2}", fold_id)
    if not m:
        raise RuntimeError(f"Unexpected fold id: {fold_id}")
    return m.group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(M20 / "source_cv_comparison_M18_M20_20261225/inner_validation"))
    args = parser.parse_args()
    out = Path(args.out).resolve()

    p18 = M18 / "source_cv/m18_nested_inner_metrics.csv"
    p20 = M20 / "source_cv/m20_nested_inner_metrics.csv"
    r18, r20 = load_rows(p18), load_rows(p20)
    if set(r18) != set(r20):
        raise RuntimeError("M18/M20 inner validation keys differ.")

    fold_rows = []
    run_groups = defaultdict(list)
    for key in sorted(r18):
        a, b = r18[key], r20[key]
        ga, gb = json.loads(a["validation_groups"]), json.loads(b["validation_groups"])
        if ga != gb:
            raise RuntimeError(f"Inner validation groups differ for {key}")
        av, bv = float(a["best_validation_balanced_accuracy"]), float(b["best_validation_balanced_accuracy"])
        row = {
            "direction": key[0], "outer_fold_id": key[1],
            "pack": pack_from_fold(key[1]), "seed": key[2], "inner_fold_id": key[3],
            "M18_best_validation_bacc": av, "M20_best_validation_bacc": bv,
            "delta_M20_minus_M18": bv - av,
            "M18_best_epoch": int(a["best_epoch"]), "M20_best_epoch": int(b["best_epoch"]),
            "M18_epochs_run": int(a["epochs_run"]), "M20_epochs_run": int(b["epochs_run"]),
            "validation_groups": json.dumps(ga, ensure_ascii=False),
        }
        fold_rows.append(row)
        run_groups[(key[0], key[1], key[2])].append(row)
    write_csv(out / "inner_fold_comparison.csv", fold_rows)

    outer_rows = []
    for key, items in sorted(run_groups.items()):
        av = mean([r["M18_best_validation_bacc"] for r in items])
        bv = mean([r["M20_best_validation_bacc"] for r in items])
        outer_rows.append({
            "direction": key[0], "outer_fold_id": key[1], "pack": pack_from_fold(key[1]),
            "seed": key[2], "inner_fold_count": len(items),
            "M18_mean_inner_bacc": av, "M20_mean_inner_bacc": bv,
            "delta_inner_bacc": bv - av,
            "M18_mean_best_epoch": mean([r["M18_best_epoch"] for r in items]),
            "M20_mean_best_epoch": mean([r["M20_best_epoch"] for r in items]),
        })
    if len(outer_rows) != 72 or any(r["inner_fold_count"] != 3 for r in outer_rows):
        raise RuntimeError("Expected 72 outer run groups, each with three paired inner folds.")
    write_csv(out / "outer_run_inner_validation_comparison.csv", outer_rows)

    group_rows = []
    for level, key_fn in (
        ("overall", lambda r: ("ALL", "ALL")),
        ("direction", lambda r: ("ALL", r["direction"])),
        ("pack", lambda r: (r["pack"], "ALL")),
        ("pack_direction", lambda r: (r["pack"], r["direction"])),
    ):
        for k in sorted({key_fn(r) for r in outer_rows}):
            selected = [r for r in outer_rows if key_fn(r) == k]
            ds = [r["delta_inner_bacc"] for r in selected]
            group_rows.append({
                "level": level, "pack_or_all": k[0], "direction_or_all": k[1],
                "n_outer_run_seed_groups": len(selected),
                "M18_mean_inner_bacc": mean([r["M18_mean_inner_bacc"] for r in selected]),
                "M20_mean_inner_bacc": mean([r["M20_mean_inner_bacc"] for r in selected]),
                "delta_inner_bacc": mean(ds),
                "positive_groups": sum(d > 1e-12 for d in ds),
                "negative_groups": sum(d < -1e-12 for d in ds),
                "tie_groups": sum(abs(d) <= 1e-12 for d in ds),
            })
    write_csv(out / "inner_validation_aggregate.csv", group_rows)

    outer_summary = json.loads(OUTER_REPORT.read_text(encoding="utf-8-sig"))
    outer_run_metrics = read_csv(M20 / "source_cv_comparison_M18_M20_20261225/run_metrics_recomputed.csv")
    outer_map = {}
    for r in outer_run_metrics:
        outer_map[(r["model"], r["direction"], r["fold_id"], int(r["seed"]))] = float(r["balanced_accuracy"])
    inner_deltas, outer_deltas = [], []
    for r in outer_rows:
        key = (r["direction"], r["outer_fold_id"], r["seed"])
        inner_deltas.append(r["delta_inner_bacc"])
        outer_deltas.append(
            outer_map[("M20", *key)] - outer_map[("M18", *key)]
        )
    correlation = {
        "n_matched_outer_run_seed_groups": len(inner_deltas),
        "pearson_inner_delta_vs_outer_delta": pearson(inner_deltas, outer_deltas),
        "spearman_inner_delta_vs_outer_delta": spearman(inner_deltas, outer_deltas),
    }

    hashes = {
        "M18_inner_metrics_sha256": sha256(p18),
        "M20_inner_metrics_sha256": sha256(p20),
        "M20_source_comparison_summary_sha256": sha256(OUTER_REPORT),
    }
    diffs = [r["delta_M20_minus_M18"] for r in fold_rows]
    outer_run_diffs = [r["delta_inner_bacc"] for r in outer_rows]
    summary = {
        "stage": "M18_M20_INNER_VALIDATION_POSTHOC_DIAGNOSTIC",
        "status": "COMPLETE",
        "scope": "existing source nested inner-validation metrics only",
        "target_data_or_labels_used": False,
        "training_performed": False,
        "model_selection_performed": False,
        "target_selection_performed": False,
        "protocol": "paired_existing_nested_source_cv_inner_validation",
        "inner_rows_per_model": len(r18),
        "matched_inner_fold_keys": len(fold_rows),
        "matched_outer_run_seed_groups": len(outer_rows),
        "validation_groups_exact_match": True,
        "outer_test_used_for_selection_flags_false": True,
        "M18_mean_inner_best_validation_bacc": mean([r["M18_best_validation_bacc"] for r in fold_rows]),
        "M20_mean_inner_best_validation_bacc": mean([r["M20_best_validation_bacc"] for r in fold_rows]),
        "mean_inner_bacc_delta": mean(diffs),
        "inner_fold_positive_negative_tie_counts": {
            "positive": sum(d > 1e-12 for d in diffs),
            "negative": sum(d < -1e-12 for d in diffs),
            "tie": sum(abs(d) <= 1e-12 for d in diffs),
        },
        "outer_run_seed_inner_mean_positive_negative_tie_counts": {
            "positive": sum(d > 1e-12 for d in outer_run_diffs),
            "negative": sum(d < -1e-12 for d in outer_run_diffs),
            "tie": sum(abs(d) <= 1e-12 for d in outer_run_diffs),
        },
        "inner_vs_outer_delta_correlation": correlation,
        "input_hashes": hashes,
        "interpretation_guard": (
            "Inner validation values were already used in epoch selection and are not an independent holdout. "
            "This is descriptive consistency analysis only, not a basis for post-hoc tuning."
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "inner_validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = [
        "# M18 vs M20 nested inner-validation diagnostic",
        "",
        "**Status:** COMPLETE — existing source inner-validation results only; no training or tuning.",
        "",
        f"- Paired inner rows: {len(fold_rows)} (216/model); exact keys and validation-group assignments match.",
        f"- Paired outer run/seed groups: {len(outer_rows)} (72), each with three inner folds.",
        f"- Mean best inner validation BACC: M18 {summary['M18_mean_inner_best_validation_bacc']:.6f}; M20 {summary['M20_mean_inner_best_validation_bacc']:.6f}; delta {summary['mean_inner_bacc_delta']:+.6f}.",
        f"- Inner-fold BACC deltas: {summary['inner_fold_positive_negative_tie_counts']}.",
        f"- Mean of three inner folds per outer run/seed: {summary['outer_run_seed_inner_mean_positive_negative_tie_counts']}.",
        f"- Matched inner-vs-outer delta correlation: Pearson {correlation['pearson_inner_delta_vs_outer_delta']:.4f}; Spearman {correlation['spearman_inner_delta_vs_outer_delta']:.4f}.",
        "",
        "Interpretation: inner metrics were used by the original epoch-selection protocol, so this is not an independent validation set. The correlation is descriptive and cannot justify post-hoc tuning. Use it only to understand consistency between the already-frozen inner and outer source results.",
        "",
        "Outputs: inner_fold_comparison.csv, outer_run_inner_validation_comparison.csv, inner_validation_aggregate.csv, inner_validation_summary.json.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({
        "status": "COMPLETE",
        "out": str(out),
        "summary": summary,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
