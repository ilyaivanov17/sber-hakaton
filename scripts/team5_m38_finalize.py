"""M38 finalizer — aggregate control vs temperature-band candidate.

Reads artifacts/team5_m38/parts/*.csv + predictions/*.csv (strict M22 fixed-30,
clean E1 humidity, Packs 2 and 4), recomputes BACC from prediction files, builds
per-class metrics and pooled confusions, paired candidate-control deltas,
parity vs Team 4 M35 (Pack_2) and Team 4 expA (Pack_4) controls, and writes
summary.json, runs.csv, per_class_metrics.csv, confusions.json, REPORT.md.
No Target; no git writes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/team5_m38'
PACKS = ('Pack_2', 'Pack_4')
VARIANTS = ('control', 'band')
LABELS = ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6')
BAND_LOW_C, BAND_HIGH_C = 210.0, 360.0
GRID_MIN_C, GRID_MAX_C, GRID_POINTS = 168.0, 395.0, 100


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_parts(pack: str, variant: str) -> list[dict]:
    path = OUT / 'parts' / f'{pack}__{variant}.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def recompute_from_predictions(pack: str, variant: str, row: dict) -> dict:
    path = OUT / 'predictions' / f'{pack}__{variant}__{row["direction"]}__{row["test_date"]}__seed{row["seed"]}.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        preds = list(csv.DictReader(stream))
    idx = {name: i for i, name in enumerate(LABELS)}
    cm = [[0] * 7 for _ in range(7)]
    for p in preds:
        t = p['true_label'].split('::', 1)[1]
        q = p['predicted_label'].split('::', 1)[1]
        cm[idx[t]][idx[q]] += 1
    recalls = []
    for c in range(7):
        support = sum(cm[c])
        recalls.append(cm[c][c] / support if support else 0.0)
    bacc = sum(recalls) / 7.0
    n = sum(sum(r) for r in cm)
    acc = sum(cm[c][c] for c in range(7)) / n
    f1s = []
    for c in range(7):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(7)) - tp
        fn = sum(cm[c]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {'n': n, 'balanced_accuracy': bacc, 'macro_f1': sum(f1s) / 7.0, 'accuracy': acc}


def pooled_metrics(rows: list[dict]):
    n = 0
    cm = [[0] * 7 for _ in range(7)]
    for r in rows:
        c = json.loads(r['confusion_json'])
        for i in range(7):
            for j in range(7):
                cm[i][j] += int(c[i][j])
        n += int(r['n_test'])
    recalls, precisions, f1s, supports = [], [], [], []
    for c in range(7):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(7)) - tp
        fn = sum(cm[c]) - tp
        support = sum(cm[c])
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)
        supports.append(support)
    predicted = [sum(cm[r][c] for r in range(7)) for c in range(7)]
    return {'n': n, 'balanced_accuracy': sum(recalls) / 7.0, 'macro_f1': sum(f1s) / 7.0,
            'accuracy': sum(cm[c][c] for c in range(7)) / n,
            'per_class': {LABELS[c]: {'precision': precisions[c], 'recall': recalls[c], 'f1': f1s[c],
                                      'support': supports[c], 'predicted': predicted[c]} for c in range(7)},
            'confusion_matrix': cm}


def mean_std(values: list[float]) -> dict:
    return {'mean': statistics.mean(values), 'std': statistics.pstdev(values), 'n': len(values)}


def main() -> int:
    out = {}
    all_rows = []
    for pack in PACKS:
        for variant in VARIANTS:
            rows = read_parts(pack, variant)
            all_rows.extend(rows)
            out[(pack, variant)] = rows
    # Recompute from predictions and verify part rows.
    mismatches = []
    for pack in PACKS:
        for variant in VARIANTS:
            for r in out[(pack, variant)]:
                rc = recompute_from_predictions(pack, variant, r)
                for key in ('balanced_accuracy', 'macro_f1', 'accuracy'):
                    if abs(rc[key] - float(r[key])) > 1e-12:
                        mismatches.append({'pack': pack, 'variant': variant, 'test_date': r['test_date'],
                                           'direction': r['direction'], 'seed': r['seed'], 'key': key,
                                           'part': float(r[key]), 'recomputed': rc[key]})
                if rc['n'] != int(r['n_test']):
                    mismatches.append({'pack': pack, 'variant': variant, 'test_date': r['test_date'],
                                       'direction': r['direction'], 'seed': r['seed'], 'key': 'n_test'})
    runs_by = {}
    for pack in PACKS:
        for variant in VARIANTS:
            rows = out[(pack, variant)]
            runs_by[(pack, variant)] = {
                'n_runs': len(rows),
                'cohort_n': int(rows[0]['cohort_n']),
                'fixed_epochs': int(rows[0]['refit_epochs']),
                'bacc': mean_std([float(r['balanced_accuracy']) for r in rows]),
                'macro_f1': mean_std([float(r['macro_f1']) for r in rows]),
                'accuracy': mean_std([float(r['accuracy']) for r in rows]),
                'by_direction': {d: mean_std([float(r['balanced_accuracy']) for r in rows if r['direction'] == d])
                                 for d in ('A_to_B', 'B_to_A')},
                'by_date': {dt: mean_std([float(r['balanced_accuracy']) for r in rows if r['test_date'] == dt])
                            for dt in sorted({r['test_date'] for r in rows})},
            }
    # Paired candidate-control deltas (same pack/date/direction/seed).
    comparisons = {}
    for pack in PACKS:
        ctrl = {(r['test_date'], r['direction'], r['seed']): r for r in out[(pack, 'control')]}
        cand = {(r['test_date'], r['direction'], r['seed']): r for r in out[(pack, 'band')]}
        if set(ctrl) != set(cand):
            raise SystemExit(f'{pack}: fold keys differ between control and candidate')
        keys = sorted(ctrl)
        deltas_bacc = [float(cand[k]['balanced_accuracy']) - float(ctrl[k]['balanced_accuracy']) for k in keys]
        deltas_f1 = [float(cand[k]['macro_f1']) - float(ctrl[k]['macro_f1']) for k in keys]
        by_dir = {}
        for d in ('A_to_B', 'B_to_A'):
            ds = [float(cand[k]['balanced_accuracy']) - float(ctrl[k]['balanced_accuracy']) for k in keys if k[1] == d]
            by_dir[d] = {'delta_bacc': mean_std(ds), 'control_bacc': statistics.mean(float(ctrl[k]['balanced_accuracy']) for k in keys if k[1] == d),
                         'candidate_bacc': statistics.mean(float(cand[k]['balanced_accuracy']) for k in keys if k[1] == d)}
        by_date = {}
        for dt in sorted({k[0] for k in keys}):
            ds = [float(cand[k]['balanced_accuracy']) - float(ctrl[k]['balanced_accuracy']) for k in keys if k[0] == dt]
            by_date[dt] = {'delta_bacc': mean_std(ds), 'control_bacc': statistics.mean(float(ctrl[k]['balanced_accuracy']) for k in keys if k[0] == dt),
                           'candidate_bacc': statistics.mean(float(cand[k]['balanced_accuracy']) for k in keys if k[0] == dt)}
        # Fold-level (seed-averaged) delta: unit = pack x date x direction.
        folds = sorted({(k[0], k[1]) for k in keys})
        fold_deltas = []
        for dt, d in folds:
            cc = [float(ctrl[k]['balanced_accuracy']) for k in keys if k[0] == dt and k[1] == d]
            bb = [float(cand[k]['balanced_accuracy']) for k in keys if k[0] == dt and k[1] == d]
            fold_deltas.append({'test_date': dt, 'direction': d, 'control_mean_bacc': statistics.mean(cc),
                                'candidate_mean_bacc': statistics.mean(bb),
                                'delta_bacc': statistics.mean(bb) - statistics.mean(cc)})
        n_pos = sum(1 for x in deltas_bacc if x > 0)
        n_neg = sum(1 for x in deltas_bacc if x < 0)
        comparisons[pack] = {
            'paired_runs': len(keys),
            'delta_bacc': mean_std(deltas_bacc), 'delta_macro_f1': mean_std(deltas_f1),
            'n_positive_bacc': n_pos, 'n_negative_bacc': n_neg, 'n_tied_bacc': len(keys) - n_pos - n_neg,
            'by_direction': by_dir, 'by_date': by_date, 'fold_level_deltas': fold_deltas,
            'survives_both_directions': bool(by_dir['A_to_B']['delta_bacc']['mean'] > 0 and by_dir['B_to_A']['delta_bacc']['mean'] > 0),
            'direction_signs': {d: ('positive' if by_dir[d]['delta_bacc']['mean'] > 0 else 'negative' if by_dir[d]['delta_bacc']['mean'] < 0 else 'zero') for d in ('A_to_B', 'B_to_A')},
        }
    # Per-class pooled and mean per-run recall.
    pooled, per_class_rows = {}, []
    for pack in PACKS:
        for variant in VARIANTS:
            rows = out[(pack, variant)]
            pm = pooled_metrics(rows)
            pooled[(pack, variant)] = pm
            mean_recall = {LABELS[c]: statistics.mean(float(json.loads(r['per_class_json'])[f'{pack}::{LABELS[c]}']['recall']) for r in rows) for c in range(7)}
            for c in range(7):
                lname = LABELS[c]
                per_class_rows.append({
                    'pack': pack, 'variant': variant, 'class': lname,
                    'pooled_precision': pm['per_class'][lname]['precision'],
                    'pooled_recall': pm['per_class'][lname]['recall'],
                    'pooled_f1': pm['per_class'][lname]['f1'],
                    'pooled_support': pm['per_class'][lname]['support'],
                    'pooled_predicted': pm['per_class'][lname]['predicted'],
                    'mean_run_recall': mean_recall[lname],
                })
    # Per-class candidate-control deltas.
    per_class_delta = {}
    for pack in PACKS:
        per_class_delta[pack] = {}
        for c in range(7):
            lname = LABELS[c]
            ctrl_rows = out[(pack, 'control')]
            cand_rows = out[(pack, 'band')]
            ctrl_mr = statistics.mean(float(json.loads(r['per_class_json'])[f'{pack}::{lname}']['recall']) for r in ctrl_rows)
            cand_mr = statistics.mean(float(json.loads(r['per_class_json'])[f'{pack}::{lname}']['recall']) for r in cand_rows)
            per_class_delta[pack][lname] = {
                'mean_run_recall_control': ctrl_mr, 'mean_run_recall_candidate': cand_mr,
                'delta_recall': cand_mr - ctrl_mr,
                'pooled_recall_control': pooled[(pack, 'control')]['per_class'][lname]['recall'],
                'pooled_recall_candidate': pooled[(pack, 'band')]['per_class'][lname]['recall'],
                'pooled_recall_delta': pooled[(pack, 'band')]['per_class'][lname]['recall'] - pooled[(pack, 'control')]['per_class'][lname]['recall'],
                'pooled_predicted_control': pooled[(pack, 'control')]['per_class'][lname]['predicted'],
                'pooled_predicted_candidate': pooled[(pack, 'band')]['per_class'][lname]['predicted'],
            }
    # Parity checks: control vs existing Team 4 controls, and fold identity of candidate vs control.
    parity = {}
    # Pack_2 control vs team4_m35 parts.
    m35 = ROOT / 'artifacts/team4_m35/parts/Pack_2__M22_strict_E1_M18.csv'
    if m35.is_file():
        with m35.open(encoding='utf-8-sig', newline='') as stream:
            ref = {(r['test_date'], r['direction'], r['seed']): r for r in csv.DictReader(stream)}
        diffs = []
        for r in out[('Pack_2', 'control')]:
            k = (r['test_date'], r['direction'], r['seed'])
            if k not in ref:
                diffs.append({'key': k, 'error': 'missing_in_m35'})
                continue
            if abs(float(r['balanced_accuracy']) - float(ref[k]['balanced_accuracy'])) > 1e-12:
                diffs.append({'key': k, 'm38': float(r['balanced_accuracy']), 'm35': float(ref[k]['balanced_accuracy'])})
        parity['Pack_2_control_vs_team4_m35'] = {'reference': str(m35.relative_to(ROOT)), 'n_ref': len(ref), 'n_m38': len(out[('Pack_2', 'control')]), 'mismatches': diffs, 'exact': not diffs}
    # Pack_4 control vs team4_expA STRICT_E1_clean.
    expa = ROOT / 'artifacts/team4_expA/metrics.csv'
    if expa.is_file():
        with expa.open(encoding='utf-8-sig', newline='') as stream:
            ref = {(r['test_date'], r['direction'], r['seed']): r for r in csv.DictReader(stream) if r['variant'] == 'STRICT_E1_clean'}
        diffs = []
        for r in out[('Pack_4', 'control')]:
            k = (r['test_date'], r['direction'], r['seed'])
            if k not in ref:
                diffs.append({'key': k, 'error': 'missing_in_expA'})
                continue
            if abs(float(r['balanced_accuracy']) - float(ref[k]['balanced_accuracy'])) > 1e-12:
                diffs.append({'key': k, 'm38': float(r['balanced_accuracy']), 'expA': float(ref[k]['balanced_accuracy'])})
        parity['Pack_4_control_vs_team4_expA_STRICT_E1_clean'] = {'reference': str(expa.relative_to(ROOT)), 'n_ref': len(ref), 'n_m38': len(out[('Pack_4', 'control')]), 'mismatches': diffs, 'exact': not diffs}
    # Fold identity candidate vs control (test sample_ids + labels).
    identity = {}
    for pack in PACKS:
        bad = []
        for r in out[(pack, 'band')]:
            fname = f'{pack}__band__{r["direction"]}__{r["test_date"]}__seed{r["seed"]}.csv'
            fctrl = f'{pack}__control__{r["direction"]}__{r["test_date"]}__seed{r["seed"]}.csv'
            with (OUT / 'predictions' / fname).open(encoding='utf-8-sig', newline='') as s1, (OUT / 'predictions' / fctrl).open(encoding='utf-8-sig', newline='') as s2:
                a = [(x['sample_id'], x['true_label']) for x in csv.DictReader(s1)]
                b = [(x['sample_id'], x['true_label']) for x in csv.DictReader(s2)]
            if a != b:
                bad.append(fname)
        identity[pack] = {'folds_checked': len(out[(pack, 'band')]), 'mismatched_folds': bad, 'identical': not bad}
    summary = {
        'task': 'M38', 'team': 'Team 5 (ML Researcher)', 'hypothesis': (
            'Temperature-band feature focus: keep only the [210, 360] C mid band of the 100-point '
            'PT-005 sweep grid (drop low-T ADC-saturation-prone and high-T endpoint regions) for '
            'strict single-sensor M22 fixed-30 on the weakest Packs (Pack_2, Pack_4).'),
        'band': {'low_c': BAND_LOW_C, 'high_c': BAND_HIGH_C, 'grid_min_c': GRID_MIN_C, 'grid_max_c': GRID_MAX_C,
                 'grid_points': GRID_POINTS, 'kept_points': 65},
        'protocol': 'STRICT Source-only cross-sensor: fit on source-sensor Source-train dates only; no opposite-sensor labels; fixed-30; no Target; zero-shot-compatible.',
        'humidity': 'clean E1 14-feature M18-order Source humidity (reports/team4_data/humidity_E1_clean_14.csv)',
        'model': 'M22 (ResidualHumidityGateMLP + sqrt pack-class-balanced CE alpha=0.5), batch 128, lr 1e-3, wd 1e-4, dropout 0.2, fixed 30 epochs, seeds 42/43/44, M24 date-LODO folds',
        'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False, 'target_data_used': False,
        'packs': list(PACKS), 'variants': list(VARIANTS),
        'runs': {f'{p}__{v}': runs_by[(p, v)] for p in PACKS for v in VARIANTS},
        'comparisons': comparisons,
        'pooled_by_pack_variant': {f'{p}__{v}': {'n': pooled[(p, v)]['n'], 'balanced_accuracy': pooled[(p, v)]['balanced_accuracy'],
                                                    'macro_f1': pooled[(p, v)]['macro_f1'], 'accuracy': pooled[(p, v)]['accuracy'],
                                                    'per_class': pooled[(p, v)]['per_class'],
                                                    'confusion_matrix': pooled[(p, v)]['confusion_matrix']} for p in PACKS for v in VARIANTS},
        'per_class_delta': per_class_delta,
        'recompute_from_predictions_mismatches': mismatches,
        'control_parity': parity,
        'candidate_control_fold_identity': identity,
        'provenance': {
            'runner': 'scripts/team5_m38_temperature_band.py',
            'runner_sha256': sha256_file(ROOT / 'scripts/team5_m38_temperature_band.py'),
            'base_runner': 'scripts/team4_m35_clean_e1_p123.py',
            'base_runner_sha256': sha256_file(ROOT / 'scripts/team4_m35_clean_e1_p123.py'),
            'clean_humidity_sha256': sha256_file(ROOT / 'reports/team4_data/humidity_E1_clean_14.csv'),
        },
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    # runs.csv (all rows)
    fields = ['pack', 'variant', 'protocol', 'test_date', 'direction', 'seed', 'refit_epochs', 'epoch_selection',
              'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n', 'balanced_accuracy', 'macro_f1', 'accuracy']
    with (OUT / 'runs.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in sorted(all_rows, key=lambda x: (x['pack'], x['variant'], x['test_date'], x['direction'], x['seed'])):
            writer.writerow({k: r[k] for k in fields})
    # per_class_metrics.csv
    with (OUT / 'per_class_metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)
    # confusions.json
    confs = {f'{p}__{v}': {'labels': list(LABELS), 'pooled_confusion_matrix': pooled[(p, v)]['confusion_matrix'],
                           'per_run_confusion_matrices': {f'{r["test_date"]}__{r["direction"]}__seed{r["seed"]}': json.loads(r['confusion_json']) for r in out[(p, v)]}}
             for p in PACKS for v in VARIANTS}
    (OUT / 'confusions.json').write_text(json.dumps(confs, indent=2) + '\n', encoding='utf-8')
    # REPORT.md
    def pct(x):
        return f'{x:.4f}'
    lines = []
    lines.append('# Team 5 — M38: temperature-band feature focus (strict single-sensor M22, fixed-30)')
    lines.append('')
    lines.append('**Status:** executed; strict Source-only (no opposite-sensor labels); PT-005 fixed-30; clean E1 14-feature humidity; `Q40_UNVERIFIED`; research only; no Target.')
    lines.append('')
    lines.append('## Pre-declared hypothesis (single)')
    lines.append('')
    lines.append(summary['hypothesis'])
    lines.append('')
    lines.append('Control = identical harness/cohort/folds/seeds/fixed-30/humidity on the full 100-point grid. Candidate differs only by zeroing features and feature masks outside the 65 kept grid points (210–360 °C).')
    lines.append('')
    lines.append('## Headline (mean BACC over runs, ± population std)')
    lines.append('')
    lines.append('| Pack | Control mean BACC | Candidate mean BACC | ΔBACC (cand−ctrl) | paired runs | ± | positive runs | A→B Δ | B→A Δ | survives both directions? |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for pack in PACKS:
        c = runs_by[(pack, 'control')]['bacc']; b = runs_by[(pack, 'band')]['bacc']
        cmp = comparisons[pack]
        lines.append(f"| {pack} | {pct(c['mean'])} ± {pct(c['std'])} | {pct(b['mean'])} ± {pct(b['std'])} | {pct(b['mean']-c['mean'])} | {cmp['paired_runs']} | {pct(cmp['delta_bacc']['std'])} | {cmp['n_positive_bacc']}/{cmp['paired_runs']} | {pct(cmp['by_direction']['A_to_B']['delta_bacc']['mean'])} | {pct(cmp['by_direction']['B_to_A']['delta_bacc']['mean'])} | {'YES' if cmp['survives_both_directions'] else 'NO'} |")
    lines.append('')
    lines.append('Macro-F1 / accuracy (mean ± std):')
    lines.append('')
    lines.append('| Pack | Variant | macro-F1 | accuracy |')
    lines.append('|---|---|---:|---:|')
    for pack in PACKS:
        for variant in VARIANTS:
            r = runs_by[(pack, variant)]
            lines.append(f"| {pack} | {variant} | {pct(r['macro_f1']['mean'])} ± {pct(r['macro_f1']['std'])} | {pct(r['accuracy']['mean'])} ± {pct(r['accuracy']['std'])} |")
    lines.append('')
    lines.append('## Direction and date detail')
    lines.append('')
    for pack in PACKS:
        cmp = comparisons[pack]
        lines.append(f'**{pack}** (cohort {runs_by[(pack, "control")]["cohort_n"]}, {runs_by[(pack, "control")]["n_runs"]} runs/variant):')
        lines.append('- By direction (BACC control → candidate, Δ): ' + '; '.join(
            f"{d} {pct(cmp['by_direction'][d]['control_bacc'])} → {pct(cmp['by_direction'][d]['candidate_bacc'])} ({pct(cmp['by_direction'][d]['delta_bacc']['mean'])})" for d in ('A_to_B', 'B_to_A')))
        lines.append('- By date (BACC control → candidate, Δ): ' + '; '.join(
            f"{dt} {pct(v['control_bacc'])} → {pct(v['candidate_bacc'])} ({pct(v['delta_bacc']['mean'])})" for dt, v in cmp['by_date'].items()))
        neg_dates = [dt for dt, v in cmp['by_date'].items() if v['delta_bacc']['mean'] <= 0]
        lines.append(f"- Dates with non-positive Δ: {neg_dates if neg_dates else 'none'}")
        lines.append('')
    lines.append('## Per-class recall (mean over runs, control → candidate, Δ) and pooled predicted counts')
    lines.append('')
    lines.append('| Pack | Class | Control recall | Candidate recall | Δ recall | Pooled pred control → candidate |')
    lines.append('|---|---|---:|---:|---:|---|')
    for pack in PACKS:
        for lname in LABELS:
            d = per_class_delta[pack][lname]
            lines.append(f"| {pack} | {lname} | {pct(d['mean_run_recall_control'])} | {pct(d['mean_run_recall_candidate'])} | {pct(d['delta_recall'])} | {d['pooled_predicted_control']} → {d['pooled_predicted_candidate']} |")
    lines.append('')
    lines.append('## Pooled confusion matrices (all runs pooled; rows = true air, A1..A6)')
    lines.append('')
    for pack in PACKS:
        for variant in VARIANTS:
            lines.append(f'**{pack} / {variant}** (n={pooled[(pack, variant)]["n"]}):')
            lines.append('```')
            for row in pooled[(pack, variant)]['confusion_matrix']:
                lines.append(' '.join(f'{v:5d}' for v in row))
            lines.append('```')
            lines.append('')
    lines.append('## Verification and parity')
    lines.append('')
    lines.append(f"- Predictions recomputed vs part rows: {len(mismatches)} mismatches (BACC/macro-F1/accuracy/n_test, tolerance 1e-12).")
    for k, v in parity.items():
        lines.append(f"- {k}: exact={v['exact']}, n_m38={v['n_m38']}, n_ref={v['n_ref']}, mismatches={len(v['mismatches'])}.")
    for k, v in identity.items():
        lines.append(f"- {k}: candidate/control test IDs+labels identical on {v['folds_checked']} folds = {v['identical']}.")
    lines.append('')
    lines.append('## Verdict')
    lines.append('')
    surv = {p: comparisons[p]['survives_both_directions'] for p in PACKS}
    lines.append(f"- Direction survival: {surv}.")
    lines.append('- The hypothesis is supported only if ΔBACC > 0 on both A→B and B→A for a Pack (and ideally not driven by a single date). Full verdict is in the headline table; do not tune the band on these outer TEST numbers.')
    lines.append('')
    lines.append('## Limitations')
    lines.append('')
    lines.append('- Strict Source-only cross-sensor proxy (BA2-like); not official BA1/BA2/WASS, no Target, no same-sensor BA1.')
    lines.append('- BACC mean over 12 (P2) / 18 (P4) runs; seed spread large; direction/date heterogeneity shown above.')
    lines.append('- Q40_UNVERIFIED: PT-005 sweep selection and cleaned humidity are research, not competition-eligible. Band choice pre-declared from Data/Signal ADC audit; it was not tuned on outer TEST.')
    lines.append('- Control parity: Pack_2 control uses the same Team 4 M35 harness; Pack_4 control uses the same harness extended to P4 and is checked against Team 4 expA STRICT_E1_clean above.')
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'stage': 'finalize_complete', 'out': str(OUT), 'mismatches': len(mismatches),
                      'parity': {k: v['exact'] for k, v in parity.items()},
                      'survives_both_directions': surv}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
