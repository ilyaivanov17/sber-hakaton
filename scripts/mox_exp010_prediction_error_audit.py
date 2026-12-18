#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-010: read-only audit of existing EXP-009 OOF predictions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

VARIANTS = ("baseline_full", "train_top2", "train_all_scored")
COMPARE = ("train_top2", "train_all_scored")
DIRECTIONS = ("A_to_B", "B_to_A", "A_to_A", "B_to_B")
PHASES = ("cooling", "heating")
STATES = ("wrong_to_correct", "correct_to_wrong", "wrong_to_same_wrong",
          "wrong_to_different_wrong", "correct_to_correct")
ATOL = 1e-12
PRED = {"fold_id", "pack", "direction", "variant", "model", "sample_id", "true_label", "predicted_label"}
METRICS = {"fold_id", "pack", "test_date", "direction", "variant", "model", "n_test", "balanced_accuracy"}
CONFUSION = {"fold_id", "pack", "direction", "variant", "model", "true_label", "predicted_label", "count"}
SELECTION = {"pack", "fold_id", "direction", "variant", "phase", "source_sensor", "channel",
             "channel_index_zero_based", "train_selection_rank", "train_between_within_score", "selection_scope"}
GROUP = ["pack", "fold_id", "direction", "variant", "model"]
KEY = GROUP + ["sample_id"]
CM_KEY = GROUP + ["true_label", "predicted_label"]


def read_table(path: Path, required: set[str], name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{name} not found: {path}")
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    missing = required - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"{name}: missing columns={sorted(missing)}, rows={len(frame)}")
    return frame


def clean(frame: pd.DataFrame, required: set[str], name: str) -> None:
    for column in required:
        bad = frame[column].isna() | frame[column].astype(str).str.strip().eq("")
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} blank values in {column}")
        frame[column] = frame[column].astype(str).str.strip()


def pack_classes(pack: str, classes: list[str]) -> list[str]:
    return [f"{pack}::{label}" for label in classes]


def add_check(checks: list[dict], check_id: str, status: str, details: str,
              pack: str = "", fold: str = "", direction: str = "",
              variant: str = "", model: str = "") -> None:
    checks.append({"check_id": check_id, "pack": pack, "fold_id": fold,
                   "direction": direction, "variant": variant, "model": model,
                   "status": status, "details": details})


def validate(predictions: pd.DataFrame, metrics: pd.DataFrame, confusion: pd.DataFrame,
             selections: pd.DataFrame, class_names: list[str]):
    """Validate exact one-to-one alignment; all failures block analytical comparisons."""
    checks: list[dict] = []
    pred, met, cm, sel = (x.copy() for x in (predictions, metrics, confusion, selections))
    for frame, cols, name in ((pred, PRED, "predictions"), (met, METRICS, "metrics"),
                              (cm, CONFUSION, "confusion"), (sel, SELECTION, "selections")):
        clean(frame, cols, name)

    for name, frame in (("predictions", pred), ("metrics", met), ("confusion", cm)):
        bad_v = sorted(set(frame.variant) - set(VARIANTS))
        bad_d = sorted(set(frame.direction) - set(DIRECTIONS))
        add_check(checks, f"{name}_categories", "ERROR" if bad_v or bad_d else "PASS",
                  f"unknown variants={bad_v}; unknown directions={bad_d}")

    duplicate = pred.duplicated(KEY, keep=False)
    add_check(checks, "prediction_unique_key", "ERROR" if duplicate.any() else "PASS",
              f"duplicate prediction rows={int(duplicate.sum())}")
    repeated = pred.duplicated(["pack", "direction", "variant", "model", "sample_id"], keep=False)
    add_check(checks, "sample_single_test_fold", "ERROR" if repeated.any() else "PASS",
              f"sample rows repeated across test folds={int(repeated.sum())}")

    mixed_pack = int(pred.groupby("sample_id").pack.nunique().gt(1).sum())
    mixed_label = int(pred.groupby(["pack", "sample_id"]).true_label.nunique().gt(1).sum())
    add_check(checks, "sample_pack_label_consistency", "ERROR" if mixed_pack or mixed_label else "PASS",
              f"sample IDs in multiple Packs={mixed_pack}; conflicting true labels={mixed_label}")

    pack_error = False
    for pack, group in pred.groupby("pack", sort=True):
        allowed = set(pack_classes(str(pack), class_names))
        unexpected = (set(group.true_label) | set(group.predicted_label)) - allowed
        if unexpected:
            pack_error = True
            add_check(checks, "pack_scoped_classes", "ERROR",
                      f"labels outside this Pack class space={sorted(unexpected)}", pack=str(pack))
    if not pack_error:
        add_check(checks, "pack_scoped_classes", "PASS",
                  "all true/predicted labels belong to their own Pack::Analyte_1..6 space")

    alignment_errors = 0
    for (pack, fold, direction, model), group in pred.groupby(
        ["pack", "fold_id", "direction", "model"], sort=True
    ):
        problems = []
        expected_classes = set(pack_classes(str(pack), class_names))
        true_classes = set(group.true_label)
        if true_classes != expected_classes:
            problems.append(f"TEST class coverage missing={sorted(expected_classes-true_classes)}")
        found = set(group.variant)
        if found != set(VARIANTS):
            problems.append(f"variants found={sorted(found)}")
        if found == set(VARIANTS):
            by_variant = {v: group[group.variant.eq(v)].set_index("sample_id") for v in VARIANTS}
            ref_ids = set(by_variant["baseline_full"].index)
            for variant in COMPARE:
                current = by_variant[variant]
                ids = set(current.index)
                if ids != ref_ids:
                    problems.append(f"{variant}: missing={sorted(ref_ids-ids)[:8]}, extra={sorted(ids-ref_ids)[:8]}")
                elif not by_variant["baseline_full"].true_label.sort_index().equals(current.true_label.sort_index()):
                    problems.append(f"{variant}: true_label mismatch")
        if problems:
            alignment_errors += 1
        add_check(checks, "variant_sample_alignment", "ERROR" if problems else "PASS",
                  "; ".join(problems) if problems else f"all variants aligned for {len(group[group.variant.eq('baseline_full')])} samples",
                  str(pack), str(fold), str(direction), model=str(model))
    if alignment_errors == 0:
        add_check(checks, "variant_alignment_summary", "PASS", "all prediction groups have three aligned variants")

    # Every Pack/fold must contain all four protocol directions.
    direction_errors = 0
    for (pack, fold), group in pred.groupby(["pack", "fold_id"], sort=True):
        found_directions = set(group.direction)
        missing_directions = sorted(set(DIRECTIONS) - found_directions)
        unknown_directions = sorted(found_directions - set(DIRECTIONS))
        if missing_directions or unknown_directions:
            direction_errors += 1
            add_check(checks, "fold_direction_coverage", "ERROR",
                      f"missing directions={missing_directions}; unknown directions={unknown_directions}",
                      str(pack), str(fold))
    if direction_errors == 0:
        add_check(checks, "fold_direction_coverage", "PASS",
                  "all four A→B/B→A/A→A/B→B directions occur in every Pack/fold")

    metric_duplicate = met.duplicated(GROUP, keep=False)
    pred_groups = set(map(tuple, pred[GROUP].drop_duplicates().itertuples(index=False, name=None)))
    metric_groups = set(map(tuple, met[GROUP].drop_duplicates().itertuples(index=False, name=None)))
    add_check(checks, "metrics_group_alignment",
              "ERROR" if metric_duplicate.any() or pred_groups != metric_groups else "PASS",
              f"duplicate metric rows={int(metric_duplicate.sum())}; missing metric groups={len(pred_groups-metric_groups)}; extra metric groups={len(metric_groups-pred_groups)}")

    date_table = met[["pack", "fold_id", "test_date"]].drop_duplicates()
    date_duplicate = date_table.duplicated(["pack", "fold_id"], keep=False)
    add_check(checks, "fold_test_date_unique", "ERROR" if date_duplicate.any() else "PASS",
              f"Pack/fold combinations mapped to multiple test dates={int(date_duplicate.sum())}")

    metric_lookup = {tuple(row[k] for k in GROUP): row for row in met.to_dict("records")}
    reconciliation = []
    for key, group in pred.groupby(GROUP, sort=True):
        metric = metric_lookup.get(tuple(key))
        if metric is None:
            continue
        try:
            n_metric = int(float(metric["n_test"]))
            reported = float(metric["balanced_accuracy"])
            recalculated = float(balanced_accuracy_score(group.true_label, group.predicted_label))
            delta = abs(recalculated - reported)
            ok = n_metric == len(group) and delta <= ATOL
            details = (f"n_predictions={len(group)}, n_test={n_metric}, "
                       f"recalculated_BA={recalculated:.15g}, reported_BA={reported:.15g}, |delta|={delta:.3g}")
        except (ValueError, TypeError) as exc:
            n_metric = -1
            reported = recalculated = delta = float("nan")
            ok = False
            details = f"metric parse/recalculation error: {exc}"
        row = dict(zip(GROUP, key))
        row.update(test_date=metric["test_date"], n_predictions=len(group), n_test=n_metric,
                   recalculated_balanced_accuracy=recalculated, reported_balanced_accuracy=reported,
                   absolute_delta=delta, status="PASS" if ok else "ERROR")
        reconciliation.append(row)
        add_check(checks, "balanced_accuracy_reconciliation", "PASS" if ok else "ERROR",
                  details, str(key[0]), str(key[1]), str(key[2]), str(key[3]), str(key[4]))

    # Confusion table keys must be unique before checking all 36 cells per group.
    cm_dup = cm.duplicated(CM_KEY, keep=False)
    add_check(checks, "confusion_cell_uniqueness", "ERROR" if cm_dup.any() else "PASS",
              f"duplicate confusion cells={int(cm_dup.sum())}")
    # Compare every 6x6 confusion table, including zero-count cells.
    cm_groups = set(map(tuple, cm[GROUP].drop_duplicates().itertuples(index=False, name=None)))
    cm_group_errors = len(cm_groups - pred_groups)
    cm_cell_errors = 0
    cm["count_num"] = pd.to_numeric(cm["count"], errors="coerce")
    for key, group in pred.groupby(GROUP, sort=True):
        labels = pack_classes(str(key[0]), class_names)
        expected_cells = {(str(key[0]), str(key[1]), str(key[2]), str(key[3]), str(key[4]), t, p)
                          for t in labels for p in labels}
        part = cm
        for column, value in zip(GROUP, key):
            part = part[part[column].eq(value)]
        actual_cells = set(map(tuple, part[CM_KEY].itertuples(index=False, name=None)))
        expected_counts = group.groupby(["true_label", "predicted_label"]).size().to_dict()
        actual_counts = {
            (row.true_label, row.predicted_label): row.count_num
            for row in part.itertuples(index=False)
        }
        bad_count = (part.count_num.isna().any() or not np.isfinite(part.count_num).all()
                     or part.count_num.lt(0).any()
                     or not np.equal(part.count_num.fillna(-1), np.floor(part.count_num.fillna(-1))).all())
        mismatch_count = sum(
            actual_counts.get((t, p)) != int(expected_counts.get((t, p), 0))
            for t in labels for p in labels
        )
        bad = actual_cells != expected_cells or bad_count or mismatch_count > 0
        cm_cell_errors += int(bad)
        add_check(checks, "confusion_prediction_parity", "ERROR" if bad else "PASS",
                  f"expected cells=36, found={len(actual_cells)}, invalid counts={bool(bad_count)}, count mismatches={mismatch_count}",
                  str(key[0]), str(key[1]), str(key[2]), str(key[3]), str(key[4]))
    add_check(checks, "confusion_group_alignment",
              "ERROR" if cm_group_errors else "PASS", f"extra confusion groups={cm_group_errors}")

    # Validate selection source, phase coverage, channel order, and TRAIN-only scope.
    sel_dup = sel.duplicated(["pack", "fold_id", "direction", "variant", "phase", "channel"], keep=False)
    sel_errors = int(sel_dup.sum())
    for col in ("channel_index_zero_based", "train_selection_rank", "train_between_within_score"):
        values = pd.to_numeric(sel[col], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            sel_errors += 1
    for key, group in sel.groupby(["pack", "fold_id", "direction", "variant", "phase"], sort=True):
        pack, fold, direction, variant, phase = key
        expected_source = "A" if direction in ("A_to_B", "A_to_A") else "B"
        idx = pd.to_numeric(group.channel_index_zero_based, errors="coerce")
        ranks = pd.to_numeric(group.train_selection_rank, errors="coerce")
        problems = []
        if variant not in COMPARE or phase not in PHASES:
            problems.append("unexpected variant or phase")
        if group.source_sensor.nunique() != 1 or group.source_sensor.iloc[0] != expected_source:
            problems.append(f"source_sensor must be {expected_source}")
        if group.selection_scope.nunique() != 1 or group.selection_scope.iloc[0] != "source_sensor_labeled_TRAIN_only":
            problems.append("selection_scope is not source_sensor_labeled_TRAIN_only")
        idx_valid = (not idx.isna().any() and np.isfinite(idx).all()
                     and np.equal(idx, np.floor(idx)).all())
        if not idx_valid or idx.lt(0).any() or idx.gt(16).any():
            problems.append("channel indexes must be finite integers in 0..16")
        elif group.channel.tolist() != [f"R{int(i)+1}" for i in idx]:
            problems.append("channel names do not match channel indexes")
        ranks_valid = (not ranks.isna().any() and np.isfinite(ranks).all()
                       and np.equal(ranks, np.floor(ranks)).all())
        if not ranks_valid:
            problems.append("selection ranks must be finite integers")
        elif idx.nunique() != len(group) or sorted(ranks.astype(int).tolist()) != list(range(1, len(group)+1)):
            problems.append("duplicate channels or non-contiguous ranks")
        if variant == "train_top2" and len(group) != 2:
            problems.append("train_top2 must contain exactly two channels per phase")
        if variant == "train_all_scored" and len(group) < 2:
            problems.append("train_all_scored must contain at least two channels per phase")
        if problems:
            sel_errors += 1
        add_check(checks, "selection_scope_shape", "ERROR" if problems else "PASS",
                  "; ".join(problems) if problems else "source sensor, phase, channels and TRAIN-only scope valid",
                  str(pack), str(fold), str(direction), str(variant))

    selection_groups = ["pack", "fold_id", "direction", "variant"]
    expected_sel = set(map(tuple, pred[pred.variant.isin(COMPARE)][selection_groups]
                           .drop_duplicates().itertuples(index=False, name=None)))
    actual_sel = set(map(tuple, sel[selection_groups].drop_duplicates().itertuples(index=False, name=None)))
    phase_errors = 0
    for key in expected_sel:
        part = sel
        for column, value in zip(selection_groups, key):
            part = part[part[column].eq(value)]
        if set(part.phase) != set(PHASES):
            phase_errors += 1
    group_errors = len(expected_sel.symmetric_difference(actual_sel))
    add_check(checks, "selection_group_alignment",
              "ERROR" if group_errors or phase_errors or sel_errors else "PASS",
              f"missing/extra selection groups={group_errors}; groups missing a phase={phase_errors}; row/shape issues={sel_errors}")

    if not date_duplicate.any():
        pred = pred.merge(date_table, on=["pack", "fold_id"], how="left", validate="many_to_one")
    else:
        pred["test_date"] = ""
    missing_date = int(pred.test_date.isna().sum())
    add_check(checks, "prediction_test_date_join", "ERROR" if missing_date else "PASS",
              f"predictions without unique test_date={missing_date}")

    checks_df = pd.DataFrame(checks)
    return checks_df, pred, pd.DataFrame(reconciliation), met


def analyze(pred: pd.DataFrame, class_names: list[str]):
    recall_rows, dist_rows, transition_rows, pair_rows = [], [], [], []
    class_group = ["pack", "test_date", "fold_id", "direction", "variant", "model"]
    for key, group in pred.groupby(class_group, sort=True):
        pack, date, fold, direction, variant, model = key
        labels = pack_classes(str(pack), class_names)
        n = len(group)
        true_counts = group.true_label.value_counts().to_dict()
        predicted_counts = group.predicted_label.value_counts().to_dict()
        correct_counts = group[group.true_label.eq(group.predicted_label)].true_label.value_counts().to_dict()
        for label in labels:
            support = int(true_counts.get(label, 0))
            predicted = int(predicted_counts.get(label, 0))
            correct = int(correct_counts.get(label, 0))
            true_share = support / n if n else np.nan
            predicted_share = predicted / n if n else np.nan
            common = {"pack": pack, "test_date": date, "fold_id": fold, "direction": direction,
                      "variant": variant, "model": model, "class_label": label}
            recall_rows.append({**common, "support": support, "correct": correct,
                                "recall": correct / support if support else np.nan,
                                "test_class_share": true_share, "predicted_count": predicted,
                                "predicted_class_share": predicted_share,
                                "predicted_minus_true_share": predicted_share - true_share})
            dist_rows.append({**common, "true_count": support, "predicted_count": predicted,
                              "n_samples": n, "true_share": true_share, "predicted_share": predicted_share,
                              "predicted_minus_true_share": predicted_share - true_share})

    for (pack, fold, direction, model), group in pred.groupby(["pack", "fold_id", "direction", "model"], sort=True):
        base = group[group.variant.eq("baseline_full")]
        for variant in COMPARE:
            new = group[group.variant.eq(variant)]
            joined = base.merge(new, on=["pack", "fold_id", "direction", "model", "sample_id"],
                                suffixes=("_base", "_new"), validate="one_to_one")
            if len(joined) != len(base) or len(joined) != len(new):
                raise RuntimeError(f"Unpaired comparison: {pack}/{fold}/{direction}/{variant}")
            bc = joined.true_label_base.eq(joined.predicted_label_base).to_numpy()
            nc = joined.true_label_new.eq(joined.predicted_label_new).to_numpy()
            bp, npred = joined.predicted_label_base.to_numpy(), joined.predicted_label_new.to_numpy()
            states = np.select([~bc & nc, bc & ~nc, ~bc & ~nc & (bp == npred),
                                ~bc & ~nc & (bp != npred), bc & nc], STATES, default="UNCLASSIFIED")
            if np.any(states == "UNCLASSIFIED"):
                raise RuntimeError("Transition categories do not cover every sample pair")
            counts = Counter(states)
            n_pairs = len(joined)
            base_errors = int((~bc).sum())
            new_errors = int((~nc).sum())
            net = base_errors - new_errors
            date = str(joined.test_date_base.iloc[0])
            for state in STATES:
                transition_rows.append({"scope": "fold", "pack": pack, "test_date": date,
                    "fold_id": fold, "direction": direction, "model": model,
                    "comparison_variant": variant, "transition": state,
                    "count": int(counts.get(state, 0)), "share": counts.get(state, 0) / n_pairs,
                    "n_pairs": n_pairs, "baseline_errors": base_errors,
                    "variant_errors": new_errors, "net_correct_samples": net})
            # Per-fold off-diagonal confusion-pair counts.
            bcounts = base[base.true_label.ne(base.predicted_label)].groupby(
                ["true_label", "predicted_label"]).size().to_dict()
            ncounts = new[new.true_label.ne(new.predicted_label)].groupby(
                ["true_label", "predicted_label"]).size().to_dict()
            for true_label in pack_classes(str(pack), class_names):
                for predicted_label in pack_classes(str(pack), class_names):
                    if true_label == predicted_label:
                        continue
                    bcount = int(bcounts.get((true_label, predicted_label), 0))
                    ncount = int(ncounts.get((true_label, predicted_label), 0))
                    delta = ncount - bcount
                    change = ("new_error" if bcount == 0 and ncount else
                              "disappeared" if bcount and ncount == 0 else
                              "reduced" if delta < 0 else "increased" if delta > 0 else "unchanged")
                    pair_rows.append({"scope": "fold", "pack": pack, "test_date": date,
                        "fold_id": fold, "direction": direction, "model": model,
                        "comparison_variant": variant, "true_label": true_label,
                        "predicted_label": predicted_label, "baseline_count": bcount,
                        "variant_count": ncount, "count_delta": delta, "change_type": change})

    # Pooled OOF transitions and confusion pairs are sums of observations across folds.
    fold_trans = pd.DataFrame(transition_rows)
    if not fold_trans.empty:
        for key, group in fold_trans.groupby(["pack", "direction", "model", "comparison_variant", "transition"]):
            first = group.iloc[0]
            transition_rows.append({"scope": "pooled_oof", "pack": first.pack, "test_date": "",
                "fold_id": "POOLED_OOF", "direction": first.direction, "model": first.model,
                "comparison_variant": first.comparison_variant, "transition": first.transition,
                "count": int(group["count"].sum()), "share": float(group["count"].sum() / group.n_pairs.sum()),
                "n_pairs": int(group.n_pairs.sum()), "baseline_errors": int(group.baseline_errors.sum()),
                "variant_errors": int(group.variant_errors.sum()),
                "net_correct_samples": int(group.net_correct_samples.sum())})
    fold_pairs = pd.DataFrame(pair_rows)
    if not fold_pairs.empty:
        for key, group in fold_pairs.groupby(["pack", "direction", "model", "comparison_variant",
                                               "true_label", "predicted_label"]):
            pack, direction, model, variant, true_label, predicted_label = key
            bcount = int(group.baseline_count.sum())
            ncount = int(group.variant_count.sum())
            delta = ncount - bcount
            change = ("new_error" if bcount == 0 and ncount else
                      "disappeared" if bcount and ncount == 0 else
                      "reduced" if delta < 0 else "increased" if delta > 0 else "unchanged")
            pair_rows.append({"scope": "pooled_oof", "pack": pack, "test_date": "",
                "fold_id": "POOLED_OOF", "direction": direction, "model": model,
                "comparison_variant": variant, "true_label": true_label,
                "predicted_label": predicted_label, "baseline_count": bcount,
                "variant_count": ncount, "count_delta": delta, "change_type": change})

    return (pd.DataFrame(recall_rows), pd.DataFrame(dist_rows),
            pd.DataFrame(transition_rows), pd.DataFrame(pair_rows))


def build_report(pred: pd.DataFrame, metrics: pd.DataFrame, checks: pd.DataFrame,
                 recon: pd.DataFrame, recall: pd.DataFrame, dist: pd.DataFrame,
                 transitions: pd.DataFrame, pairs: pd.DataFrame) -> str:
    lines = ["# EXP-010 — prediction-level error transition audit", "",
        f"- Predictions checked: **{len(pred):,}**",
        f"- Prediction groups: **{len(pred[GROUP].drop_duplicates()):,}**",
        f"- Integrity checks: **{len(checks)}**; errors: **{int(checks.status.eq('ERROR').sum())}**",
        f"- BA rows reconciled: **{len(recon)}**",
        f"- Maximum |Δ Balanced Accuracy|: **{recon.absolute_delta.max():.12g}**",
        f"- Matched sample pairs per comparison: **{int(transitions[transitions.scope.eq('fold')].n_pairs.sum()):,}** (sum over two model/variant comparisons and folds)",
        "", "## Balanced Accuracy and sample-level net changes", "",
        "| Pack | Direction | Model | Variant | Folds | Mean BA | Better/worse/equal folds | Wrong→correct | Correct→wrong | Wrong→different wrong | Net correct |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|"]
    m = metrics.copy()
    m["balanced_accuracy"] = pd.to_numeric(m.balanced_accuracy)
    pooled_t = transitions[transitions.scope.eq("pooled_oof")]
    for (pack, direction, model), group in m.groupby(["pack", "direction", "model"], sort=True):
        base = group[group.variant.eq("baseline_full")].set_index("fold_id").balanced_accuracy
        for variant in COMPARE:
            new = group[group.variant.eq(variant)].set_index("fold_id").balanced_accuracy
            both = pd.concat([base.rename("base"), new.rename("new")], axis=1).dropna()
            delta = both.new - both.base
            better, worse, equal = int((delta > ATOL).sum()), int((delta < -ATOL).sum()), int((delta.abs() <= ATOL).sum())
            t = pooled_t[(pooled_t.pack.eq(pack)) & (pooled_t.direction.eq(direction)) &
                         (pooled_t.model.eq(model)) & (pooled_t.comparison_variant.eq(variant))]
            counts = t.set_index("transition")["count"].to_dict()
            net = int(t.net_correct_samples.iloc[0]) if not t.empty else 0
            lines.append(f"| {pack} | {direction} | {model} | {variant} | {len(both)} | {both.new.mean():.4f} | {better}/{worse}/{equal} | {counts.get('wrong_to_correct',0)} | {counts.get('correct_to_wrong',0)} | {counts.get('wrong_to_different_wrong',0)} | {net:+d} |")
    lines += ["", "## Fold-level Balanced Accuracy", "",
        "| Pack | Date | Fold | Direction | Model | Baseline | Top-2 | All-scored | Δ Top-2 | Δ All-scored |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for (pack, fold, direction, model), group in m.groupby(["pack", "fold_id", "direction", "model"], sort=True):
        values = group.set_index("variant").balanced_accuracy.to_dict()
        date_rows = recon[(recon.pack.eq(pack)) & (recon.fold_id.eq(fold))]
        date = str(date_rows.test_date.iloc[0]) if not date_rows.empty else ""
        b, t, a = (float(values.get(v, np.nan)) for v in VARIANTS)
        lines.append(f"| {pack} | {date} | {fold} | {direction} | {model} | {b:.4f} | {t:.4f} | {a:.4f} | {t-b:+.4f} | {a-b:+.4f} |")
    lines += ["", "## Class distribution bias", "",
        "Mean over folds of predicted_share - true_share; positive means the class is over-predicted.",
        "", "| Pack | Direction | Model | Variant | Most over-predicted | Δ share | Most under-predicted | Δ share |",
        "|---|---|---|---|---|---:|---|---:|"]
    for (pack, direction, model, variant), group in dist.groupby(["pack", "direction", "model", "variant"], sort=True):
        bias = group.groupby("class_label").predicted_minus_true_share.mean().sort_values()
        lines.append(f"| {pack} | {direction} | {model} | {variant} | {bias.index[-1].split('::')[-1]} | {bias.iloc[-1]:+.4f} | {bias.index[0].split('::')[-1]} | {bias.iloc[0]:+.4f} |")
    lines += ["", "## Confusion-pair changes (cross-sensor SVC_RBF)", "",
        "Pooled OOF counts sum samples across folds; they are not fold means.", ""]
    pooled_p = pairs[(pairs.scope.eq("pooled_oof")) & pairs.direction.isin(["A_to_B", "B_to_A"]) &
                     pairs.model.eq("SVC_RBF")]
    for (pack, direction), group in pooled_p.groupby(["pack", "direction"], sort=True):
        lines += [f"### {pack} {direction}", ""]
        for variant in COMPARE:
            q = group[group.comparison_variant.eq(variant)].copy()
            if q.empty:
                continue
            def short(x): return str(x).split("::")[-1]
            baseline_top = q.sort_values("baseline_count", ascending=False).head(5)
            variant_top = q.sort_values("variant_count", ascending=False).head(5)
            new_errors = q[q.change_type.eq("new_error")].sort_values("variant_count", ascending=False).head(5)
            reduced = q[q.change_type.eq("reduced")].sort_values("count_delta").head(5)
            disappeared = q[q.change_type.eq("disappeared")].sort_values("baseline_count", ascending=False).head(5)
            increased = q[q.change_type.eq("increased")].sort_values("count_delta", ascending=False).head(5)
            lines.append(f"**{variant} vs baseline_full**")
            for title, table, column in (("Most frequent baseline pairs", baseline_top, "baseline_count"),
                                         ("Most frequent variant pairs", variant_top, "variant_count"),
                                         ("New error pairs", new_errors, "variant_count"),
                                         ("Reduced error pairs", reduced, "count_delta"),
                                         ("Disappeared error pairs", disappeared, "baseline_count"),
                                         ("Increased error pairs", increased, "count_delta")):
                entries = [f"{short(r.true_label)}→{short(r.predicted_label)} ({int(getattr(r,column))})"
                           for r in table.itertuples()]
                lines.append(f"- {title}: " + ("; ".join(entries) if entries else "none") + ".")
            fold_view = pairs[(pairs.scope.eq("fold")) & pairs.pack.eq(pack) & pairs.direction.eq(direction) &
                              pairs.model.eq("SVC_RBF") & pairs.comparison_variant.eq(variant)]
            if not fold_view.empty:
                summary = fold_view.groupby(["fold_id", "test_date", "change_type"]).size().unstack(fill_value=0)
                changes = []
                for (fold, date), row in summary.iterrows():
                    changes.append(f"{fold}/{date}: reduced={int(row.get('reduced',0))}, new={int(row.get('new_error',0))}, disappeared={int(row.get('disappeared',0))}, increased={int(row.get('increased',0))}")
                lines.append("- Fold changes: " + "; ".join(changes) + ".")
            lines.append("")
    def pooled_pair(pack: str, direction: str, variant: str, true_suffix: str, pred_suffix: str, column: str) -> int:
        q = pairs[(pairs.scope.eq("pooled_oof")) & pairs.pack.eq(pack) & pairs.direction.eq(direction)
                  & pairs.model.eq("SVC_RBF") & pairs.comparison_variant.eq(variant)
                  & pairs.true_label.str.endswith("::" + true_suffix)
                  & pairs.predicted_label.str.endswith("::" + pred_suffix)]
        return int(q[column].sum()) if not q.empty else 0

    def pooled_inbound(pack: str, direction: str, variant: str, pred_suffix: str, column: str) -> int:
        q = pairs[(pairs.scope.eq("pooled_oof")) & pairs.pack.eq(pack) & pairs.direction.eq(direction)
                  & pairs.model.eq("SVC_RBF") & pairs.comparison_variant.eq(variant)
                  & pairs.predicted_label.str.endswith("::" + pred_suffix)]
        return int(q[column].sum()) if not q.empty else 0

    lines += ["## Проверка ранее замеченных сценариев", "",
              "Считаются только off-diagonal ошибки; истинные/предсказанные классы разных Pack не смешиваются.", ""]
    for variant in COMPARE:
        lines.append(
            f"- Pack_3 A→B, {variant}: ошибочные predictions в Analyte_6 "
            f"{pooled_inbound('Pack_3','A_to_B',variant,'Analyte_6','baseline_count')}→"
            f"{pooled_inbound('Pack_3','A_to_B',variant,'Analyte_6','variant_count')}; "
            f"в Analyte_5 "
            f"{pooled_inbound('Pack_3','A_to_B',variant,'Analyte_5','baseline_count')}→"
            f"{pooled_inbound('Pack_3','A_to_B',variant,'Analyte_5','variant_count')}."
        )
        lines.append(
            f"- Pack_3 B→A, {variant}: true Analyte_6→predicted Analyte_5 "
            f"{pooled_pair('Pack_3','B_to_A',variant,'Analyte_6','Analyte_5','baseline_count')}→"
            f"{pooled_pair('Pack_3','B_to_A',variant,'Analyte_6','Analyte_5','variant_count')}; "
            f"true Analyte_4→predicted Analyte_6 "
            f"{pooled_pair('Pack_3','B_to_A',variant,'Analyte_4','Analyte_6','baseline_count')}→"
            f"{pooled_pair('Pack_3','B_to_A',variant,'Analyte_4','Analyte_6','variant_count')}."
        )
        q = recall[(recall.pack.eq("Pack_2")) & recall.direction.eq("A_to_B")
                   & recall.model.eq("SVC_RBF") & recall.variant.eq(variant)]
        by_class = q.groupby("class_label")[["support", "correct"]].sum() if not q.empty else pd.DataFrame()
        if not by_class.empty:
            a1 = by_class.loc["Pack_2::Analyte_1"] if "Pack_2::Analyte_1" in by_class.index else pd.Series({"support":0,"correct":0})
            a2 = by_class.loc["Pack_2::Analyte_2"] if "Pack_2::Analyte_2" in by_class.index else pd.Series({"support":0,"correct":0})
            lines.append(
                f"- Pack_2 A→B, {variant}: pooled support/correct Analyte_1 "
                f"{int(a1.support)}/{int(a1.correct)}, Analyte_2 {int(a2.support)}/{int(a2.correct)}; "
                "доли и recall по каждому fold находятся в per_fold_class_recall.csv."
            )
    lines += ["",
        "", "## Ограничения", "",
        "- Pooled OOF recall/counts — суммы по sample, а не средние per-fold recall.",
        "- На Pack приходится только 2–4 date folds; устойчивость остаётся exploratory.",
        "- Пространства классов Pack не объединяются; A→A/B→B — диагностические controls.",
        "- wrong_to_different_wrong остаётся ошибкой, а не исправлением.",
        "- Скрипт не обучает модель и не меняет preprocessing/cache/baseline.",
        "", "## Локальные файлы", "",
        "- per_fold_class_recall.csv; class_distribution.csv; error_transitions.csv; confusion_pair_changes.csv; integrity_checks.csv; balanced_accuracy_reconciliation.csv."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only EXP-010 audit of EXP-009 predictions.")
    parser.add_argument("--input-dir", default="reports/exp009_channel_ablation")
    parser.add_argument("--config", default="configs/baseline_protocol.json")
    parser.add_argument("--out", default="reports/exp010_prediction_error_audit")
    args = parser.parse_args()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        classes = [str(x) for x in config.get("classes", [])]
        if len(classes) != 6 or len(set(classes)) != 6:
            raise ValueError("config must define six unique classes")
        root = Path(args.input_dir).expanduser().resolve()
        pred = read_table(root / "predictions.csv", PRED, "predictions")
        metrics = read_table(root / "metrics_by_fold.csv", METRICS, "metrics")
        cm = read_table(root / "confusion_matrix.csv", CONFUSION, "confusion matrix")
        sel = read_table(root / "selected_channels_by_fold.csv", SELECTION, "selected channels")
        checks, enriched, recon, metrics = validate(pred, metrics, cm, sel, classes)
    except Exception as exc:
        checks = pd.DataFrame([{"check_id":"input_loading","pack":"","fold_id":"","direction":"",
                                "variant":"","model":"","status":"ERROR","details":f"{type(exc).__name__}: {exc}"}])
        checks.to_csv(out / "integrity_checks.csv", index=False, encoding="utf-8-sig")
        (out / "report.md").write_text("# EXP-010 — BLOCKED\n\n" + checks.iloc[0].details + "\n", encoding="utf-8")
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    checks.to_csv(out / "integrity_checks.csv", index=False, encoding="utf-8-sig")
    errors = int(checks.status.eq("ERROR").sum())
    if errors:
        (out / "report.md").write_text(build_report(enriched, metrics, checks, recon,
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()) if False else
            "# EXP-010 — BLOCKED\n\nIntegrity checks failed; no comparisons were built.\n\n" +
            "| Check | Pack | Fold | Direction | Variant | Model | Details |\n" +
            "|---|---|---|---|---|---|---|\n" +
            "\n".join(
                f"| {r.check_id} | {r.pack} | {r.fold_id} | {r.direction} | {r.variant} | {r.model} | {str(r.details).replace('|', '/')} |"
                for r in checks[checks.status.eq("ERROR")].itertuples(index=False)
            ) + "\n", encoding="utf-8")
        print(f"Integrity errors: {errors}; comparisons blocked. Results: {out}", file=sys.stderr)
        return 1
    recall, dist, transitions, pairs = analyze(enriched, classes)
    outputs = {"per_fold_class_recall":recall, "class_distribution":dist,
               "error_transitions":transitions, "confusion_pair_changes":pairs,
               "balanced_accuracy_reconciliation":recon}
    for name, frame in outputs.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    (out / "report.md").write_text(build_report(enriched, metrics, checks, recon, recall, dist, transitions, pairs), encoding="utf-8")
    print(f"Predictions checked: {len(enriched)}")
    print(f"Prediction groups: {len(enriched[GROUP].drop_duplicates())}")
    print(f"Integrity checks: {len(checks)}; errors: 0")
    print(f"Balanced Accuracy rows reconciled: {len(recon)}")
    print(f"Maximum absolute BA delta: {recon.absolute_delta.max():.12g}")
    print(f"Results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
