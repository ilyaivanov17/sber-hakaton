from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/m21_humidity_modality_dropout_20261225"
SRC = OUT / "source_cv"
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv"
M20 = ROOT / "artifacts/m20_residual_humidity_gating_20261225"
WORKLOG = ROOT / "docs/RESEARCH_WORKLOG.md"
STATUS = ROOT / "docs/PROJECT_STATUS.md"
HANDOFF = ROOT / "docs/NEXT_CHAT_HANDOFF_2026-12-25.md"
CLASSES = ["air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6"]
CLASS_SET = set(CLASSES)

# Mandatory handoff/state check before starting a new diagnostic.
worklog_text = WORKLOG.read_text(encoding="utf-8")
status_text = STATUS.read_text(encoding="utf-8")
handoff_text = HANDOFF.read_text(encoding="utf-8")
final_summary_path = OUT / "M21_FINALIZATION_SUMMARY.json"
if "W0010 — M21 source-only implementation and results" not in worklog_text:
    raise RuntimeError("M21 W0010 closure is missing; complete the experiment log before starting a new analysis.")
if "M21 Source CV result — Research NO-GO" not in status_text:
    raise RuntimeError("PROJECT_STATUS does not yet contain the M21 closure.")
if "M21 closed — Research NO-GO" not in handoff_text:
    raise RuntimeError("NEXT_CHAT_HANDOFF does not yet contain the M21 closure.")
if not final_summary_path.exists():
    raise RuntimeError("M21 finalization summary is missing.")
final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
if final_summary.get("independent_audit_pass") is not True:
    raise RuntimeError("M21 independent audit is not recorded as PASS.")

def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def outer_key(row):
    return (row["direction"], row["fold_id"], int(row["seed"]), row["sample_id"])

def context(row):
    fold = str(row.get("fold_id", ""))
    pack = next((row[k] for k in ("pack", "pack_id", "source_pack", "outer_pack") if row.get(k)), None)
    if not pack:
        match = re.search(r"Pack_[1-4]", fold)
        pack = match.group(0) if match else "unknown"
    date = next((row[k] for k in ("measurement_date", "heldout_date", "test_date", "date") if row.get(k)), None)
    if not date:
        match = re.search(r"20\d{2}-\d{2}-\d{2}", fold)
        date = match.group(0) if match else "unknown"
    return str(pack), str(row["direction"]), str(date), str(row["fold_id"]), int(row["seed"])

def compute_metrics(rows):
    cm = [[0 for _ in CLASSES] for _ in CLASSES]
    for r in rows:
        t, p = r["true_class"], r["predicted_class"]
        if t not in CLASS_SET or p not in CLASS_SET:
            raise ValueError(f"Unknown class: true={t}, predicted={p}")
        cm[CLASSES.index(t)][CLASSES.index(p)] += 1
    recalls, precisions, f1s = [], [], []
    total = sum(sum(x) for x in cm)
    accuracy = sum(cm[i][i] for i in range(7)) / max(1, total)
    for i in range(7):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(cm[j][i] for j in range(7))
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = (2 * recall * precision / (recall + precision)) if recall + precision else 0.0
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
    return {
        "n": total,
        "accuracy": accuracy,
        "balanced_accuracy": mean(recalls),
        "macro_f1": mean(f1s),
        "per_class_recall": recalls,
        "per_class_precision": precisions,
        "per_class_f1": f1s,
        "confusion_matrix": cm,
    }

def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def average_rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks

def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = mean(xs), mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    den = math.sqrt(sum(x*x for x in dx) * sum(y*y for y in dy))
    return sum(x*y for x, y in zip(dx, dy)) / den if den else None

def spearman(xs, ys):
    if len(xs) < 3:
        return None
    return pearson(average_rank(xs), average_rank(ys))

models = {
    "M18": read_csv(M18 / "source_cv/m18_source_cv_predictions.csv"),
    "M20": read_csv(M20 / "source_cv/m20_source_cv_predictions.csv"),
    "M21": read_csv(SRC / "m21_source_cv_predictions.csv"),
}
metrics_paths = {
    "M18": M18 / "source_cv/m18_source_cv_metrics.csv",
    "M20": M20 / "source_cv/m20_source_cv_metrics.csv",
    "M21": SRC / "m21_source_cv_metrics.csv",
}
metrics_rows = {name: read_csv(path) for name, path in metrics_paths.items()}

keysets = {name: {outer_key(r) for r in rows} for name, rows in models.items()}
if not (keysets["M18"] == keysets["M20"] == keysets["M21"]):
    raise RuntimeError("M18/M20/M21 prediction keys differ; cannot perform paired source diagnosis.")
truths = {
    name: {outer_key(r): r["true_class"] for r in rows}
    for name, rows in models.items()
}
if not (truths["M18"] == truths["M20"] == truths["M21"]):
    raise RuntimeError("True labels differ across paired source predictions.")

# Use a single shared grouping based on the canonical M21 records.
meta_by_key = {outer_key(r): context(r) for r in models["M21"]}
pred_by_model = {
    name: {outer_key(r): r for r in rows}
    for name, rows in models.items()
}
groups = defaultdict(list)
for key, meta in meta_by_key.items():
    groups[(meta[0], meta[1], meta[2], meta[3], meta[4])].append(key)
if len(groups) != 72:
    raise RuntimeError(f"Expected 72 outer fold/seed groups, found {len(groups)}.")

fold_metric = {}
fold_class_recall = {}
for model in models:
    fold_metric[model] = {}
    fold_class_recall[model] = {}
    for group, keys in groups.items():
        rows = [pred_by_model[model][k] for k in keys]
        m = compute_metrics(rows)
        fold_metric[model][group] = m
        fold_class_recall[model][group] = m["per_class_recall"]

# Per fold/day/seed table with equal keys across models.
by_date_rows = []
for group in sorted(groups):
    pack, direction, date, fold_id, seed = group
    row = {"pack": pack, "direction": direction, "heldout_date": date, "fold_id": fold_id, "seed": seed}
    for model in ("M18", "M20", "M21"):
        m = fold_metric[model][group]
        row[f"{model}_bacc"] = m["balanced_accuracy"]
        row[f"{model}_macro_f1"] = m["macro_f1"]
        row[f"{model}_accuracy"] = m["accuracy"]
        row[f"{model}_n"] = m["n"]
    for baseline in ("M18", "M20"):
        row[f"delta_M21_vs_{baseline}_bacc"] = row["M21_bacc"] - row[f"{baseline}_bacc"]
        row[f"delta_M21_vs_{baseline}_macro_f1"] = row["M21_macro_f1"] - row[f"{baseline}_macro_f1"]
    by_date_rows.append(row)

# Aggregate Pack x direction over held-out dates and seeds, equal weight per fold run.
context_groups = defaultdict(list)
for row in by_date_rows:
    context_groups[(row["pack"], row["direction"])].append(row)
by_context_rows = []
for (pack, direction), rows in sorted(context_groups.items()):
    out = {"pack": pack, "direction": direction, "outer_run_count": len(rows)}
    for model in ("M18", "M20", "M21"):
        for metric in ("bacc", "macro_f1", "accuracy"):
            out[f"{model}_{metric}_mean"] = mean(r[f"{model}_{metric}"] for r in rows)
    for baseline in ("M18", "M20"):
        out[f"delta_M21_vs_{baseline}_bacc"] = out["M21_bacc_mean"] - out[f"{baseline}_bacc_mean"]
        out[f"delta_M21_vs_{baseline}_macro_f1"] = out["M21_macro_f1_mean"] - out[f"{baseline}_macro_f1_mean"]
    by_context_rows.append(out)

# Equal-weight mean-run class recalls, then compare per Pack x direction.
class_recall_rows = []
for model in ("M18", "M20", "M21"):
    for cidx, class_name in enumerate(CLASSES):
        all_values = [fold_class_recall[model][g][cidx] for g in groups]
        class_recall_rows.append({
            "model": model,
            "pack": "ALL",
            "direction": "ALL",
            "class": class_name,
            "mean_run_recall": mean(all_values),
        })
    for (pack, direction), rows in sorted(context_groups.items()):
        selected_groups = [
            (g, fold_class_recall[model][g])
            for g in groups
            if g[0] == pack and g[1] == direction
        ]
        for cidx, class_name in enumerate(CLASSES):
            values = [rec[cidx] for _, rec in selected_groups]
            class_recall_rows.append({
                "model": model,
                "pack": pack,
                "direction": direction,
                "class": class_name,
                "mean_run_recall": mean(values),
            })

class_lookup = {
    (r["model"], r["pack"], r["direction"], r["class"]): r["mean_run_recall"]
    for r in class_recall_rows
}
class_delta_rows = []
for pack, direction in sorted(context_groups):
    for class_name in CLASSES:
        r = {
            "pack": pack,
            "direction": direction,
            "class": class_name,
            "M18_mean_run_recall": class_lookup[("M18", pack, direction, class_name)],
            "M20_mean_run_recall": class_lookup[("M20", pack, direction, class_name)],
            "M21_mean_run_recall": class_lookup[("M21", pack, direction, class_name)],
        }
        r["delta_M21_vs_M18"] = r["M21_mean_run_recall"] - r["M18_mean_run_recall"]
        r["delta_M21_vs_M20"] = r["M21_mean_run_recall"] - r["M20_mean_run_recall"]
        class_delta_rows.append(r)

# Paired correctness transitions globally, by direction/pack and true class.
paired_rows = []
error_confusions = []
global_transition = Counter()
context_transition = defaultdict(Counter)
class_transition = defaultdict(Counter)
confusion_when_m21_loses = Counter()
confusion_when_m21_recovers = Counter()

for key in sorted(keysets["M21"]):
    row18 = pred_by_model["M18"][key]
    row20 = pred_by_model["M20"][key]
    row21 = pred_by_model["M21"][key]
    true = row21["true_class"]
    pred18, pred20, pred21 = row18["predicted_class"], row20["predicted_class"], row21["predicted_class"]
    ok18, ok20, ok21 = pred18 == true, pred20 == true, pred21 == true
    pack, direction, date, fold_id, seed = meta_by_key[key]
    meta = (pack, direction)
    for baseline, okbase, pred_base in (("M18", ok18, pred18), ("M20", ok20, pred20)):
        state = (
            "both_correct" if ok21 and okbase else
            "M21_only_correct" if ok21 and not okbase else
            "baseline_only_correct" if okbase and not ok21 else
            "both_wrong"
        )
        global_transition[(baseline, state)] += 1
        context_transition[(baseline, meta)][state] += 1
        class_transition[(baseline, true)][state] += 1
        if okbase and not ok21:
            confusion_when_m21_loses[(baseline, true, pred21)] += 1
        if ok21 and not okbase:
            confusion_when_m21_recovers[(baseline, true, pred_base)] += 1

transition_rows = []
for baseline in ("M18", "M20"):
    for state in ("both_correct", "M21_only_correct", "baseline_only_correct", "both_wrong"):
        transition_rows.append({
            "comparison": f"M21_vs_{baseline}",
            "scope": "ALL",
            "pack": "ALL",
            "direction": "ALL",
            "true_class": "ALL",
            "state": state,
            "count": global_transition[(baseline, state)],
        })
    for (pack, direction), _ in sorted(context_groups.items()):
        counts = context_transition[(baseline, (pack, direction))]
        for state in ("both_correct", "M21_only_correct", "baseline_only_correct", "both_wrong"):
            transition_rows.append({
                "comparison": f"M21_vs_{baseline}",
                "scope": "PACK_DIRECTION",
                "pack": pack,
                "direction": direction,
                "true_class": "ALL",
                "state": state,
                "count": counts[state],
            })
    for c in CLASSES:
        counts = class_transition[(baseline, c)]
        for state in ("both_correct", "M21_only_correct", "baseline_only_correct", "both_wrong"):
            transition_rows.append({
                "comparison": f"M21_vs_{baseline}",
                "scope": "TRUE_CLASS",
                "pack": "ALL",
                "direction": "ALL",
                "true_class": c,
                "state": state,
                "count": counts[state],
            })

for baseline in ("M18", "M20"):
    for (base, true, pred), count in confusion_when_m21_loses.items():
        if base == baseline:
            error_confusions.append({
                "comparison": f"M21_vs_{baseline}",
                "case": "baseline_correct_M21_wrong",
                "true_class": true,
                "M21_predicted_class": pred,
                "count": count,
            })
    for (base, true, pred), count in confusion_when_m21_recovers.items():
        if base == baseline:
            error_confusions.append({
                "comparison": f"M21_vs_{baseline}",
                "case": "M21_correct_baseline_wrong",
                "true_class": true,
                "baseline_predicted_class": pred,
                "count": count,
            })

# Descriptive relation of inner validation best BACC to its outer-fold BACC.
inner_rows = read_csv(SRC / "m21_nested_inner_metrics.csv")
inner_by_outer = defaultdict(list)
for row in inner_rows:
    k = (row["direction"], row["outer_fold_id"], int(row["seed"]))
    inner_by_outer[k].append(float(row["best_validation_balanced_accuracy"]))
outer_by_key = {}
for row in by_date_rows:
    outer_by_key[(row["direction"], row["fold_id"], int(row["seed"]))] = row["M21_bacc"]
inner_outer_pairs = []
for (direction, outer_fold, seed), values in sorted(inner_by_outer.items()):
    k = (direction, outer_fold, seed)
    if k in outer_by_key and len(values) == 3:
        inner_outer_pairs.append({
            "direction": direction,
            "outer_fold_id": outer_fold,
            "seed": seed,
            "mean_inner_validation_bacc": mean(values),
            "outer_source_test_bacc": outer_by_key[k],
        })
inner_x = [r["mean_inner_validation_bacc"] for r in inner_outer_pairs]
outer_y = [r["outer_source_test_bacc"] for r in inner_outer_pairs]
inner_outer_corr = {
    "n": len(inner_outer_pairs),
    "pearson": pearson(inner_x, outer_y),
    "spearman": spearman(inner_x, outer_y),
}
# Descriptive only: inner validation was used by the registered epoch selection.

# Gate distribution by whether an outer prediction was correct, where available.
gate_rows = [r for r in models["M21"] if r.get("gate_value") not in (None, "")]
gate_summary = {}
if gate_rows:
    vals_all = [float(r["gate_value"]) for r in gate_rows]
    vals_correct = [float(r["gate_value"]) for r in gate_rows if r["predicted_class"] == r["true_class"]]
    vals_wrong = [float(r["gate_value"]) for r in gate_rows if r["predicted_class"] != r["true_class"]]
    gate_summary = {
        "n": len(vals_all),
        "mean_all": mean(vals_all),
        "mean_correct": mean(vals_correct) if vals_correct else None,
        "mean_wrong": mean(vals_wrong) if vals_wrong else None,
    }

# Artifacts.
REPORT_DIR = SRC / "posthoc_error_structure"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
write_csv(REPORT_DIR / "source_metrics_by_pack_direction_date.csv", by_date_rows)
write_csv(REPORT_DIR / "source_metrics_by_pack_direction.csv", by_context_rows)
write_csv(REPORT_DIR / "class_recall_by_model.csv", class_recall_rows)
write_csv(REPORT_DIR / "class_recall_deltas_by_pack_direction.csv", class_delta_rows)
write_csv(REPORT_DIR / "paired_correctness_transitions.csv", transition_rows)
write_csv(REPORT_DIR / "m21_error_confusion_transitions.csv", error_confusions)
write_csv(REPORT_DIR / "inner_outer_alignment.csv", inner_outer_pairs)

# Source-only conclusions are descriptive; no M21 tuning or target access.
mean_bacc = {
    model: mean(m["balanced_accuracy"] for m in fold_metric[model].values())
    for model in ("M18", "M20", "M21")
}
mean_macro = {
    model: mean(m["macro_f1"] for m in fold_metric[model].values())
    for model in ("M18", "M20", "M21")
}
transitions_global = {
    baseline: {
        state: global_transition[(baseline, state)]
        for state in ("both_correct", "M21_only_correct", "baseline_only_correct", "both_wrong")
    }
    for baseline in ("M18", "M20")
}
pack_direction_lows = sorted(
    by_context_rows,
    key=lambda r: r["M21_bacc_mean"],
)
m21_class_global = {
    r["class"]: r["mean_run_recall"]
    for r in class_recall_rows
    if r["model"] == "M21" and r["pack"] == "ALL"
}
m21_context_class_drops = sorted(
    class_delta_rows,
    key=lambda r: r["delta_M21_vs_M18"],
)[:12]

inputs = {
    "M18_predictions": M18 / "source_cv/m18_source_cv_predictions.csv",
    "M20_predictions": M20 / "source_cv/m20_source_cv_predictions.csv",
    "M21_predictions": SRC / "m21_source_cv_predictions.csv",
    "M18_metrics": metrics_paths["M18"],
    "M20_metrics": metrics_paths["M20"],
    "M21_metrics": metrics_paths["M21"],
    "M21_inner_metrics": SRC / "m21_nested_inner_metrics.csv",
    "M21_independent_audit": SRC / "independent_integrity_audit.json",
    "M21_source_gate": OUT / "source_gate/source_gate.json",
    "M21_config": ROOT / "configs/m21_humidity_modality_dropout.json",
}
input_hashes = {k: {"path": str(v.relative_to(ROOT)), "sha256": sha(v)} for k, v in inputs.items()}

diagnostic = {
    "date": "2026-12-25",
    "purpose": "descriptive source-only outer-fold error structure; not tuning M21",
    "target_used": False,
    "target_features_or_labels_accessed": False,
    "models": ["M18", "M20", "M21"],
    "outer_prediction_key_count": len(keysets["M21"]),
    "fold_seed_group_count": len(groups),
    "mean_run_balanced_accuracy": mean_bacc,
    "mean_run_macro_f1": mean_macro,
    "paired_transitions": transitions_global,
    "inner_outer_validation_alignment": inner_outer_corr,
    "m21_outer_gate_summary": gate_summary,
    "m21_global_mean_run_class_recall": m21_class_global,
    "lowest_m21_pack_direction_contexts": pack_direction_lows,
    "largest_m21_vs_m18_class_recall_drops_by_context": m21_context_class_drops,
    "input_hashes": input_hashes,
}
(REPORT_DIR / "diagnostic_summary.json").write_text(
    json.dumps(diagnostic, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

report = [
    "# M18 / M20 / M21 source outer-fold error-structure diagnosis",
    "",
    "**Scope:** source data only; paired outer-fold predictions; descriptive diagnosis, not M21 tuning.",
    "**Target access:** none. No target features or labels were read.",
    "",
    "## Aggregate results",
    "",
    "| Model | Mean outer BACC | Mean outer macro-F1 |",
    "|---|---:|---:|",
]
for model in ("M18", "M20", "M21"):
    report.append(f"| {model} | {mean_bacc[model]:.6f} | {mean_macro[model]:.6f} |")
report += [
    "",
    "## Paired correctness transitions",
    "",
]
for baseline in ("M18", "M20"):
    c = transitions_global[baseline]
    report.append(
        f"- M21 vs {baseline}: both correct {c['both_correct']:,}; "
        f"M21-only correct {c['M21_only_correct']:,}; "
        f"{baseline}-only correct {c['baseline_only_correct']:,}; "
        f"both wrong {c['both_wrong']:,}; net M21 correct-row difference "
        f"{c['M21_only_correct'] - c['baseline_only_correct']:+,}."
    )
report += [
    "",
    "## Lowest M21 Pack-by-direction contexts",
    "",
    "| Pack | Direction | M21 BACC | M18 BACC | M20 BACC | Delta vs M18 | Delta vs M20 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for r in pack_direction_lows:
    report.append(
        f"| {r['pack']} | {r['direction']} | {r['M21_bacc_mean']:.6f} | "
        f"{r['M18_bacc_mean']:.6f} | {r['M20_bacc_mean']:.6f} | "
        f"{r['delta_M21_vs_M18_bacc']:+.6f} | {r['delta_M21_vs_M20_bacc']:+.6f} |"
    )
report += [
    "",
    "## Mean-run class recall",
    "",
    "| Class | M18 | M20 | M21 | Delta M21−M18 |",
    "|---|---:|---:|---:|---:|",
]
for c in CLASSES:
    vals = {}
    for model in ("M18", "M20", "M21"):
        vals[model] = next(
            r["mean_run_recall"] for r in class_recall_rows
            if r["model"] == model and r["pack"] == "ALL" and r["class"] == c
        )
    report.append(
        f"| {c} | {vals['M18']:.6f} | {vals['M20']:.6f} | {vals['M21']:.6f} | "
        f"{vals['M21']-vals['M18']:+.6f} |"
    )
report += [
    "",
    "## Inner-validation vs outer source-test alignment",
    "",
    f"- Paired outer runs with three inner-fold metrics: {inner_outer_corr['n']}.",
    f"- Pearson correlation: {inner_outer_corr['pearson']}.",
    f"- Spearman correlation: {inner_outer_corr['spearman']}.",
    "- This is descriptive only: inner validation BACC participated in the registered epoch-selection process, so it is not an independent holdout.",
    "",
    "## Interpretation boundary",
    "",
    "The tables describe where M21 source errors occur relative to frozen M18 and M20 predictions. They are not used to retune M21. "
    "Any M22 proposal must be a new preregistered source-only hypothesis, retain strict target isolation, and be evaluated on the frozen nested split policy. "
    "This diagnostic alone does not establish a causal mechanism or authorize target inference.",
    "",
]
(REPORT_DIR / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

print(json.dumps({
    "status": "M21_SOURCE_DIAGNOSTIC_COMPLETE",
    "outer_prediction_keys": len(keysets["M21"]),
    "outer_fold_seed_groups": len(groups),
    "mean_bacc": mean_bacc,
    "mean_macro_f1": mean_macro,
    "paired_transitions": transitions_global,
    "inner_outer_alignment": inner_outer_corr,
    "report": str(REPORT_DIR / "REPORT.md"),
    "diagnostic_dir": str(REPORT_DIR),
    "target_used": False,
    "m21_research_decision_unchanged": "NO-GO",
}, indent=2, ensure_ascii=False))
