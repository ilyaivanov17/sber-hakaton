"""Independent audit for M37 (team5): clean E1 vs V-sweep, M22 strict, P1-P3.

Recomputes every reported metric from prediction CSVs with an independent
implementation (own BACC/macro-F1/accuracy/per-class/confusion code), checks
cohort/fold/date/label integrity against the measurement manifest, re-derives
summary aggregates/comparisons/hashes, verifies E1-vs-V prediction divergence,
and runs trainer-parity checks against read-only M35 (strict E1) and P4 clean
ExpA (one strict V fold refit with the same runner code). No Target; no writes
to existing artifacts; writes only audit/audit.{json,md}.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

import team5_m37_common as c  # noqa: E402

SHORT = ['air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6']
TOL = 1e-9
PACK_ORDER = ['Pack_1', 'Pack_2', 'Pack_3', 'Pack_4']


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(a, b, tol=TOL) -> bool:
    return abs(float(a) - float(b)) <= tol


def own_metrics(rows: list[dict], labels: tuple[str, ...]) -> dict:
    """Independent BACC/macro-F1/accuracy/per-class/confusion from prediction rows."""
    index = {lab: i for i, lab in enumerate(labels)}
    cm = [[0] * 7 for _ in range(7)]
    for r in rows:
        cm[index[r['true_label']]][index[r['predicted_label']]] += 1
    per_class, recs, f1s = {}, [], []
    for i, lab in enumerate(labels):
        tp = cm[i][i]
        true_n = sum(cm[i])
        pred_n = sum(cm[r][i] for r in range(7))
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[lab] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': true_n}
        recs.append(recall)
        f1s.append(f1)
    total = sum(sum(row) for row in cm)
    return {'balanced_accuracy': sum(recs) / 7, 'macro_f1': sum(f1s) / 7,
            'accuracy': sum(cm[i][i] for i in range(7)) / total if total else 0.0,
            'confusion_matrix': cm, 'per_class': per_class, 'n': total}


def mean_std(vals):
    return statistics.mean(vals), statistics.pstdev(vals)


def main() -> int:
    parser = argparse.ArgumentParser(description='Independent M37 audit.')
    parser.add_argument('--out', type=Path, default=c.DEFAULT_OUT)
    parser.add_argument('--no-p4-parity', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.out.resolve()
    checks: list[dict] = []

    def check(name: str, ok: bool, detail='') -> bool:
        checks.append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
        print(('PASS ' if ok else 'FAIL ') + name + (f' :: {detail}' if detail else ''), flush=True)
        return bool(ok)

    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    metrics = read_csv(out / 'metrics.csv')
    per_class_rows = read_csv(out / 'per_class_metrics.csv')
    conf = json.loads((out / 'confusions.json').read_text(encoding='utf-8'))
    dates_rows = read_csv(out / 'dates.csv')
    pred_hash_rows = read_csv(out / 'predictions_sha256.csv')

    variants = list(summary['results'].keys())
    packs = list(summary['cohorts']['packs'])
    seeds = list(summary['profile']['seeds'])
    directions = list(summary['profile']['directions'])
    fixed_epochs = int(summary['profile']['fixed_epochs'])
    labels_by_pack = conf['labels_by_pack']
    class_orders = {p: tuple(labels_by_pack[p]) for p in packs}
    for p in packs:
        check(f'labels_order[{p}]', list(class_orders[p]) == [f'{p}::{s}' for s in SHORT])

    # ---- Manifest (independent of runner/finalizer helpers) ----
    manifest = read_csv(c.MEASUREMENT_MANIFEST)
    primary = {}
    for r in manifest:
        if r['primary_cv_eligible'].strip().lower() == 'true':
            primary[r['sample_id']] = (r['pack'], r['measurement_date'], r['run_type'])
    check('manifest_primary_counts',
          {p: sum(1 for v in primary.values() if v[0] == p) for p in packs} ==
          {p: c.COHORT_EXPECTED[p] + (4 if p == 'Pack_2' else 0) for p in packs},
          {p: sum(1 for v in primary.values() if v[0] == p) for p in packs})

    # ---- Expected run coverage ----
    expected_keys = []
    for p in packs:
        for v in variants:
            for dt in summary['cohorts']['dates'][p]:
                for d in directions:
                    for s in seeds:
                        expected_keys.append((p, v, dt, d, int(s)))
    got_keys = [(r['pack'], r['variant'], r['test_date'], r['direction'], int(r['seed'])) for r in metrics]
    check('metrics_expected_coverage', set(got_keys) == set(expected_keys) and len(got_keys) == len(set(got_keys)),
          f'{len(got_keys)} rows vs {len(expected_keys)} expected')
    check('metrics_no_extra_or_dup', len(got_keys) == len(set(got_keys)))
    metric_map = {(r['pack'], r['variant'], r['test_date'], r['direction'], int(r['seed'])): r for r in metrics}

    # ---- Recompute every run from predictions ----
    own_runs: list[dict] = []
    own_cm: dict[tuple, list] = {}
    preds: dict[tuple, dict] = {}
    test_ids_by_pack_date: dict[tuple, list] = {}
    for key in expected_keys:
        p, v, dt, d, s = key
        spec = c.VARIANTS[v]
        path = out / 'predictions' / c.prediction_filename(p, v, d, dt, s)
        if not path.is_file():
            check(f'prediction_file[{p},{v},{dt},{d},{s}]', False, 'missing')
            continue
        rows = read_csv(path)
        ids = [r['sample_id'] for r in rows]
        if key not in [k for k in []]:
            pass
        if (p, dt) not in test_ids_by_pack_date:
            test_ids_by_pack_date[(p, dt)] = ids
        if test_ids_by_pack_date[(p, dt)] != ids:
            check(f'test_ids_consistent[{p},{dt}]', False, f'{v},{d},{s}')
        yt, yp = [], []
        bad = 0
        for r in rows:
            sid = r['sample_id']
            if sid not in primary or primary[sid][0] != p or primary[sid][1] != dt or primary[sid][2] != r['true_label']:
                bad += 1
            if int(r['correct']) != int(r['true_label'] == r['predicted_label']):
                bad += 1
        if bad:
            check(f'prediction_rows_manifest[{p},{v},{dt},{d},{s}]', False, f'{bad} bad rows')
        m = own_metrics(rows, class_orders[p])
        own_cm[key] = m['confusion_matrix']
        row = metric_map.get(key)
        if row is None:
            check(f'row_present[{key}]', False)
            continue
        if row['variant'] != v or row['family'] != spec['family'] or row['protocol'] != spec['protocol'] or row['humidity'] != spec['humidity']:
            check(f'row_identity[{key}]', False)
        ok = all(close(row[f], m[f]) for f in ('balanced_accuracy', 'macro_f1', 'accuracy'))
        check(f'recompute_metrics[{p},{v},{dt},{d},{s}]', ok,
              f"bacc {float(row['balanced_accuracy']):.9f} vs {m['balanced_accuracy']:.9f}")
        n_test = m['n']
        n_tr = c.COHORT_EXPECTED[p] - n_test
        exp_tr = n_tr if spec['mode'] == 'strict' else 2 * n_tr
        check(f'row_arith[{p},{v},{dt},{d},{s}]',
              int(row['n_test']) == n_test and int(row['n_train_per_sensor']) == n_tr and int(row['n_train']) == exp_tr and
              int(row['refit_epochs']) == fixed_epochs and row['epoch_selection'] == 'predeclared_fixed_epoch',
              f'n_test={n_test} n_train={exp_tr} epochs={row["refit_epochs"]}')
        if spec['mode'] == 'both':
            check(f'row_sensor_mass[{key}]', close(row['sensor_mass_opposite_frac'], 0.5, 1e-6), row['sensor_mass_opposite_frac'])
        own_runs.append({**row, 'balanced_accuracy': m['balanced_accuracy'], 'macro_f1': m['macro_f1'],
                         'accuracy': m['accuracy']})
        preds[key] = {'ids': ids, 'pred': [class_orders[p].index(r['predicted_label']) for r in rows]}
    check('all_prediction_files_loaded', len(preds) == len(expected_keys))

    # ---- Per-class rows ----
    pc_map = {(r['pack'], r['variant'], r['test_date'], r['direction'], int(r['seed']), r['class_label']): r
              for r in per_class_rows}
    check('per_class_row_count', len(per_class_rows) == len(expected_keys) * 7,
          f'{len(per_class_rows)} vs {len(expected_keys) * 7}')
    pc_bad = 0
    for key in expected_keys:
        p, v, dt, d, s = key
        own = own_metrics([{'true_label': lab, 'predicted_label': lab} for lab in []] , class_orders[p]) if False else None
        # recompute per-class from own confusions
        cm = own_cm[key]
        for i, lab in enumerate(class_orders[p]):
            tp = cm[i][i]
            true_n = sum(cm[i])
            pred_n = sum(cm[r][i] for r in range(7))
            precision = tp / pred_n if pred_n else 0.0
            recall = tp / true_n if true_n else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            row = pc_map.get((p, v, dt, d, s, lab))
            if row is None or not (close(row['precision'], precision) and close(row['recall'], recall) and
                                   close(row['f1'], f1) and int(row['support']) == true_n):
                pc_bad += 1
    check('per_class_rows_recomputed', pc_bad == 0, f'{pc_bad} mismatches')

    # ---- Cohort / date integrity ----
    cohort_bad = []
    for p in packs:
        all_ids = set()
        for dt in summary['cohorts']['dates'][p]:
            ids = test_ids_by_pack_date.get((p, dt))
            if ids is None:
                cohort_bad.append(f'{p} {dt} missing')
                continue
            if len(ids) != len(set(ids)):
                cohort_bad.append(f'{p} {dt} duplicate IDs')
            if all_ids & set(ids):
                cohort_bad.append(f'{p} {dt} overlaps other dates')
            all_ids |= set(ids)
            if summary['cohorts']['n_test_by_date'][p][dt] != len(ids):
                cohort_bad.append(f'{p} {dt} n_test mismatch')
            for sid in ids:
                if sid not in primary or primary[sid][1] != dt:
                    cohort_bad.append(f'{p} {dt} ID not in manifest date: {sid}')
                    break
        if len(all_ids) != c.COHORT_EXPECTED[p]:
            cohort_bad.append(f'{p} union {len(all_ids)} != {c.COHORT_EXPECTED[p]}')
        if len(all_ids) > int(summary['cohorts']['cohort_n'][p]):
            cohort_bad.append(f'{p} union exceeds cohort_n')
    check('cohort_date_manifest_integrity', not cohort_bad, '; '.join(cohort_bad[:5]))

    # ---- Confusions ----
    run_cm = {(e['pack'], e['variant'], e['test_date'], e['direction'], int(e['seed'])): e['confusion_matrix']
              for e in conf['runs']}
    check('confusion_runs_cover', set(run_cm) == set(expected_keys))
    cm_bad = sum(1 for k in expected_keys if k in run_cm and run_cm[k] != own_cm[k])
    check('confusion_runs_recomputed', cm_bad == 0, f'{cm_bad} mismatches')
    pooled = conf['pooled']
    pooled_bad = []
    for v in variants:
        keys_v = [k for k in expected_keys if k[1] == v]
        for name, filt in (
            ('overall', lambda k: True),
            ('by_direction', lambda k: True),
            ('by_date', lambda k: True),
            ('by_pack', lambda k: True),
        ):
            pass
        agg = [[0] * 7 for _ in range(7)]
        for k in keys_v:
            for i in range(7):
                for j in range(7):
                    agg[i][j] += own_cm[k][i][j]
        if pooled[v]['overall'] != agg:
            pooled_bad.append(f'{v} overall')
        for d in directions:
            a = [[0] * 7 for _ in range(7)]
            for k in keys_v:
                if k[3] == d:
                    for i in range(7):
                        for j in range(7):
                            a[i][j] += own_cm[k][i][j]
            if pooled[v]['by_direction'][d] != a:
                pooled_bad.append(f'{v} dir {d}')
        for p in packs:
            a = [[0] * 7 for _ in range(7)]
            for k in keys_v:
                if k[0] == p:
                    for i in range(7):
                        for j in range(7):
                            a[i][j] += own_cm[k][i][j]
            if pooled[v]['by_pack'][p] != a:
                pooled_bad.append(f'{v} pack {p}')
        for dt in summary['cohorts']['dates'][packs[0]] if len(packs) == 1 else sorted({k[2] for k in keys_v}):
            a = [[0] * 7 for _ in range(7)]
            for k in keys_v:
                if k[2] == dt:
                    for i in range(7):
                        for j in range(7):
                            a[i][j] += own_cm[k][i][j]
            if pooled[v]['by_date'][dt] != a:
                pooled_bad.append(f'{v} date {dt}')
    check('pooled_confusions_recomputed', not pooled_bad, '; '.join(pooled_bad[:5]))

    # ---- dates.csv ----
    dates_bad = []
    for p in packs:
        for dt in summary['cohorts']['dates'][p]:
            exp = next((r for r in dates_rows if r['pack'] == p and r['test_date'] == dt), None)
            n_test = len(test_ids_by_pack_date[(p, dt)])
            n_tr = c.COHORT_EXPECTED[p] - n_test
            if exp is None or int(exp['n_test']) != n_test or int(exp['n_train_strict']) != n_tr or int(exp['n_train_both']) != 2 * n_tr or int(exp['cohort_n']) != c.COHORT_EXPECTED[p]:
                dates_bad.append(f'{p} {dt}')
    check('dates_csv_recomputed', not dates_bad, '; '.join(dates_bad))

    # ---- Prediction file hashes ----
    manifest_lines = []
    hash_bad = []
    for r in pred_hash_rows:
        path = out / r['file']
        if not path.is_file() or sha256_file(path) != r['sha256']:
            hash_bad.append(r['file'])
        manifest_lines.append(f"{r['file']} {r['sha256']}\n")
        exp = out / 'predictions' / c.prediction_filename(r['pack'], r['variant'], r['direction'], r['test_date'], int(r['seed']))
        if exp.resolve() != path.resolve():
            hash_bad.append(f"path {r['file']}")
    predictions_manifest_sha = hashlib.sha256(''.join(sorted(manifest_lines, key=lambda x: (PACK_ORDER.index(x.split('__', 1)[0]), x))).encode('utf-8')).hexdigest()
    # summary hash used exact order from finalizer; verify through stored manifest list order
    summary_lines = [f"{r['file']} {r['sha256']}\n" for r in pred_hash_rows]
    recomputed_manifest_sha = hashlib.sha256(''.join(summary_lines).encode('utf-8')).hexdigest()
    check('predictions_sha256_rows', not hash_bad, '; '.join(hash_bad[:5]))
    check('predictions_manifest_sha256', recomputed_manifest_sha == summary['hashes']['predictions_manifest_sha256'],
          recomputed_manifest_sha)
    check('prediction_file_count', len(pred_hash_rows) == len(expected_keys), f'{len(pred_hash_rows)} vs {len(expected_keys)}')

    # ---- Aggregate recomputation ----
    agg_bad = []

    def cmp(path, val, exp):
        if isinstance(exp, dict):
            for k, v in exp.items():
                if k in ('definition', 'source'):
                    continue
                if k not in val:
                    agg_bad.append(f'{path}.{k} missing')
                    continue
                cmp(f'{path}.{k}', val[k], v)
        elif isinstance(exp, (int, float)) and not isinstance(exp, bool):
            if not close(val, exp):
                agg_bad.append(f'{path}: {val} vs {exp}')

    for v in variants:
        sub = [r for r in own_runs if r['variant'] == v]
        spec = c.VARIANTS[v]
        exp = summary['results'][v]
        agg = {
            'n_outer_runs': len(sub),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'std_macro_f1': statistics.pstdev([r['macro_f1'] for r in sub]),
            'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
            'std_accuracy': statistics.pstdev([r['accuracy'] for r in sub]),
            'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d),
                                 'mean_accuracy': statistics.mean(r['accuracy'] for r in sub if r['direction'] == d),
                                 'n_runs': sum(1 for r in sub if r['direction'] == d)} for d in directions},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt),
                             'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['test_date'] == dt),
                             'n_runs': sum(1 for r in sub if r['test_date'] == dt)}
                        for dt in sorted({r['test_date'] for r in sub})},
            'by_seed': {str(s): {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['seed'] == s),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['seed'] == s)} for s in seeds},
            'by_pack': {p: {
                'n_outer_runs': sum(1 for r in sub if r['pack'] == p),
                'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['pack'] == p),
                'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub if r['pack'] == p]),
                'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['pack'] == p),
                'mean_accuracy': statistics.mean(r['accuracy'] for r in sub if r['pack'] == p),
                'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['pack'] == p and r['direction'] == d),
                                     'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['pack'] == p and r['direction'] == d)} for d in directions},
                'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['pack'] == p and r['test_date'] == dt),
                                 'n_test': len(test_ids_by_pack_date[(p, dt)]),
                                 'n_runs': sum(1 for r in sub if r['pack'] == p and r['test_date'] == dt)} for dt in summary['cohorts']['dates'][p]},
            } for p in packs},
        }
        # per-class means and pooled support
        pcs = [r for r in per_class_rows if r['variant'] == v]
        exp_pc = {}
        for short in SHORT:
            sub_pc = [r for r in pcs if r['class_short'] == short]
            cm_overall = pooled[v]['overall']
            exp_pc[short] = {'precision': statistics.mean(float(r['precision']) for r in sub_pc),
                             'recall': statistics.mean(float(r['recall']) for r in sub_pc),
                             'f1': statistics.mean(float(r['f1']) for r in sub_pc),
                             'pooled_support': sum(cm_overall[i][i] for i in [0]) if False else None}
        # fill pooled_support per short using class order
        for short in SHORT:
            idx = SHORT.index(short)
            exp_pc[short]['pooled_support'] = sum(pooled[v]['overall'][i][idx] for i in range(7))
        agg['per_class'] = exp_pc
        agg['aggregate_confusion_matrix'] = pooled[v]['overall']
        cmp(f'results.{v}', exp, agg)
        check(f'summary_results[{v}]', close(exp['mean_bacc'], agg['mean_bacc']) and close(exp['mean_macro_f1'], agg['mean_macro_f1']) and
              close(exp['mean_accuracy'], agg['mean_accuracy']) and exp['n_outer_runs'] == agg['n_outer_runs'],
              f"bacc {exp['mean_bacc']:.6f} (recomputed {agg['mean_bacc']:.6f}), f1 {exp['mean_macro_f1']:.6f}")
    check('summary_aggregates_recomputed', not agg_bad, '; '.join(agg_bad[:8]))

    # ---- Paired / comparison recomputation ----
    def paired(a, b, key_fields=('pack', 'test_date', 'direction', 'seed')):
        amap = {tuple(r[k] for k in key_fields): r['balanced_accuracy'] for r in own_runs if r['variant'] == a}
        bmap = {tuple(r[k] for k in key_fields): r['balanced_accuracy'] for r in own_runs if r['variant'] == b}
        diffs = [amap[k] - bmap[k] for k in sorted(set(amap) & set(bmap))]
        return {'n_pairs': len(diffs), 'mean_delta': statistics.mean(diffs), 'std_delta': statistics.pstdev(diffs),
                'n_positive': sum(1 for x in diffs if x > 0), 'n_negative': sum(1 for x in diffs if x < 0),
                'n_zero': sum(1 for x in diffs if x == 0)}

    def m_of(v, **f):
        return statistics.mean(r['balanced_accuracy'] for r in own_runs if r['variant'] == v and all(r[k] == val for k, val in f.items()))

    comp_bad = []
    for fam in ('STRICT', 'AUG', 'AUG_ALL'):
        a, b = f'{fam}_Vsweep_clean', f'{fam}_E1_clean'
        entry = summary['comparisons'].get('vsweep_minus_e1', {}).get(fam)
        if entry is None:
            continue
        exp = {'mean_bacc_delta': m_of(a) - m_of(b), 'mean_macro_f1_delta': statistics.mean(r['macro_f1'] for r in own_runs if r['variant'] == a) - statistics.mean(r['macro_f1'] for r in own_runs if r['variant'] == b),
               'by_pack': {p: m_of(a, pack=p) - m_of(b, pack=p) for p in packs},
               'by_direction': {d: m_of(a, direction=d) - m_of(b, direction=d) for d in directions},
               'paired': paired(a, b)}
        if not (close(entry['mean_bacc_delta'], exp['mean_bacc_delta']) and
                all(close(entry['by_pack'][p], exp['by_pack'][p]) for p in packs) and
                all(close(entry['by_direction'][d], exp['by_direction'][d]) for d in directions) and
                entry['paired'] == exp['paired']):
            comp_bad.append(f'vsweep_minus_e1.{fam}')
    if 'strict_vsweep_minus_historical_m35_e1' in summary['comparisons']:
        e = summary['comparisons']['strict_vsweep_minus_historical_m35_e1']
        m35 = read_csv_rows = []
        for p in c.PACKS_P123:
            path = c.M35_DIR / 'parts' / f'{p}__M22_strict_E1_M18.csv'
            m35 += read_csv(path)
        e1_pm = {p: statistics.mean(float(r['balanced_accuracy']) for r in m35 if r['pack'] == p) for p in packs}
        v_pm = {p: m_of('STRICT_Vsweep_clean', pack=p) for p in packs}
        checks_hist = [
            all(close(e['m35_e1_pack_means'][p], e1_pm[p]) for p in packs),
            all(close(e['vsweep_pack_means'][p], v_pm[p]) for p in packs),
            all(close(e['delta_by_pack'][p], v_pm[p] - e1_pm[p]) for p in packs),
            close(e['delta_mean_over_reported_packs'], statistics.mean(v_pm[p] - e1_pm[p] for p in packs)),
            all(close(e['delta_by_direction'][d], m_of('STRICT_Vsweep_clean', direction=d) -
                      statistics.mean(float(r['balanced_accuracy']) for r in m35 if r['direction'] == d)) for d in directions),
            all(close(e['delta_by_date'][dt], m_of('STRICT_Vsweep_clean', test_date=dt) -
                      statistics.mean(float(r['balanced_accuracy']) for r in m35 if r['test_date'] == dt))
                for dt in e['delta_by_date']),
        ]
        if not all(checks_hist):
            comp_bad.append('strict_vsweep_minus_historical_m35_e1')
        e1p4 = summary['p4_historical_clean_expa']['results']['STRICT_E1_clean']['mean_bacc']
        vp4 = summary['p4_historical_clean_expa']['results']['STRICT_Vsweep_clean']['mean_bacc']
        if not (close(e['p4_historical']['E1_clean'], e1p4) and close(e['p4_historical']['Vsweep_clean'], vp4) and
                close(e['p4_historical']['vsweep_minus_e1'], vp4 - e1p4)):
            comp_bad.append('strict p4_historical')
    if 'm35_historical_e1_reference' in summary['comparisons']:
        for name, m35_variant in (('STRICT_E1_clean', 'M22_strict_E1_M18'), ('AUG_E1_clean', 'M22_both_sensor_E1_M18')):
            e = summary['comparisons']['m35_historical_e1_reference'].get(name)
            if e is None:
                continue
            rows_m35 = []
            for p in c.PACKS_P123:
                rows_m35 += read_csv(c.M35_DIR / 'parts' / f'{p}__{m35_variant}.csv')
            ok = (e['n_runs'] == len(rows_m35) and
                  close(e['overall_mean_bacc'], statistics.mean(float(r['balanced_accuracy']) for r in rows_m35)) and
                  all(close(e['pack_means'][p], statistics.mean(float(r['balanced_accuracy']) for r in rows_m35 if r['pack'] == p)) for p in c.PACKS_P123) and
                  all(close(e['by_direction'][d], statistics.mean(float(r['balanced_accuracy']) for r in rows_m35 if r['direction'] == d)) for d in directions))
            if not ok:
                comp_bad.append(f'm35_ref {name}')
    if 'equal_pack' in summary['comparisons']:
        for v in variants:
            e = summary['comparisons']['equal_pack'][v]
            if not (close(e['mean_over_reported_packs_bacc'], statistics.mean(m_of(v, pack=p) for p in packs)) and
                    all(close(e['pack_means'][p], m_of(v, pack=p)) for p in packs)):
                comp_bad.append(f'equal_pack {v}')
    # E1 vs V prediction divergence (only when both variants were run here)
    for fam in ('STRICT', 'AUG', 'AUG_ALL'):
        a, b = f'{fam}_Vsweep_clean', f'{fam}_E1_clean'
        e = summary['comparisons'].get('e1_vs_vsweep_predictions', {}).get(fam)
        if e is None:
            continue
        runs_d = preds_d = total = 0
        for p in packs:
            for dt in summary['cohorts']['dates'][p]:
                for d in directions:
                    for s in seeds:
                        ka, kb = (p, a, dt, d, s), (p, b, dt, d, s)
                        if ka not in preds or kb not in preds:
                            continue
                        diffs = sum(1 for x, y in zip(preds[ka]['pred'], preds[kb]['pred']) if x != y)
                        runs_d += int(diffs > 0)
                        preds_d += diffs
                        total += len(preds[ka]['pred'])
        if e['runs_differing'] != runs_d or e['predictions_differing'] != preds_d or e['predictions_total'] != total:
            comp_bad.append(f'e1_vs_vsweep_predictions {fam}')
    if 'strict_e1_vs_vsweep_predictions_historical' in summary['comparisons']:
        e = summary['comparisons']['strict_e1_vs_vsweep_predictions_historical']
        runs_d = preds_d = total = 0
        for p in packs:
            for dt in summary['cohorts']['dates'][p]:
                for d in directions:
                    for s in seeds:
                        key = (p, 'STRICT_Vsweep_clean', dt, d, s)
                        m35_rows = read_csv(c.M35_DIR / 'predictions' / f'{p}__M22_strict_E1_M18__{d}__{dt}__seed{s}.csv')
                        e1p = [class_orders[p].index(r['predicted_label']) for r in m35_rows]
                        diffs = sum(1 for x, y in zip(e1p, preds[key]['pred']) if x != y)
                        runs_d += int(diffs > 0)
                        preds_d += diffs
                        total += len(e1p)
        if e['runs_differing'] != runs_d or e['predictions_differing'] != preds_d or e['predictions_total'] != total:
            comp_bad.append('strict_e1_vs_vsweep_predictions_historical')
    check('summary_comparisons_recomputed', not comp_bad, '; '.join(comp_bad))

    # ---- Hashes ----
    exp_hash = {
        'runner_sha256': sha256_file(ROOT / 'scripts/team5_m37_runner.py'),
        'common_sha256': sha256_file(ROOT / 'scripts/team5_m37_common.py'),
        'finalizer_sha256': sha256_file(ROOT / 'scripts/team5_m37_finalize.py'),
        'm22_module_sha256': sha256_file(c.M22_MODULE),
        'm18_module_sha256': sha256_file(c.M18_MODULE),
        'normalization_module_sha256': sha256_file(c.NORM_MODULE),
        'e1_clean_sha256': sha256_file(c.CLEAN_E1),
        'vsweep_clean_sha256': sha256_file(c.CLEAN_VS),
        'pt005_cache_manifest_sha256': sha256_file(c.PT005_CACHE / 'run_manifest.json'),
        'pt005_integrity_audit_sha256': sha256_file(c.PT005_AUDIT),
        'measurement_manifest_sha256': sha256_file(c.MEASUREMENT_MANIFEST),
        'protocol_sha256': sha256_file(c.PROTOCOL),
        'p4_expA_summary_sha256': sha256_file(c.EXPA_DIR / 'summary.json'),
    }
    h_bad = [k for k, v in exp_hash.items() if summary['hashes'].get(k) != v]
    for p in packs:
        for v in variants:
            part = out / 'parts' / c.part_filename(p, v)
            if summary['hashes']['parts_sha256'].get(part.name) != sha256_file(part):
                h_bad.append(f'part {part.name}')
    for name, h in summary['hashes']['m35_parts_sha256'].items():
        if (c.M35_DIR / 'parts' / name).is_file() and sha256_file(c.M35_DIR / 'parts' / name) != h:
            h_bad.append(f'm35 part {name}')
    check('hashes_recomputed', not h_bad, '; '.join(h_bad[:5]))

    # ---- Flags ----
    flags_ok = all(summary.get(k) is False for k in ('target_data_used', 'target_features_accessed', 'target_labels_accessed', 'target_calibration_or_adaptation')) and summary.get('q40_status') == 'Q40_UNVERIFIED' and summary.get('competition_eligible') is False
    check('target_flags_and_protocol', flags_ok)
    schema_bad = [v for v in variants if c.VARIANTS[v]['protocol'] == 'STRICT' and summary['results'][v]['protocol'] != 'STRICT'] + \
                 [v for v in variants if c.VARIANTS[v]['protocol'] == 'NON_STRICT' and summary['results'][v]['protocol'] != 'NON_STRICT']
    check('protocol_labels_separated', not schema_bad, str(schema_bad))

    # ---- Historical E1 parity using our own partial strict E1 predictions ----
    parity = {}
    m35_our_files = sorted((out / 'predictions').glob('Pack_*__STRICT_E1_clean__*.csv'))
    if m35_our_files:
        matched = total_rows = n_runs = 0
        per_pack = {}
        for path in m35_our_files:
            parts = path.stem.split('__')
            p, v, d, dt, seed = parts[0], parts[1], parts[2], parts[3], parts[4].replace('seed', '')
            ref = c.M35_DIR / 'predictions' / f'{p}__M22_strict_E1_M18__{d}__{dt}__seed{seed}.csv'
            if not ref.is_file():
                continue
            ours = read_csv(path)
            theirs = read_csv(ref)
            same_ids = [r['sample_id'] for r in ours] == [r['sample_id'] for r in theirs]
            same_pred = [r['predicted_label'] for r in ours] == [r['predicted_label'] for r in theirs]
            same_true = [r['true_label'] for r in ours] == [r['true_label'] for r in theirs]
            n_runs += 1
            total_rows += len(ours)
            if same_ids and same_pred and same_true:
                matched += len(ours)
            per_pack.setdefault(p, {'runs': 0, 'runs_exact': 0})
            per_pack[p]['runs'] += 1
            per_pack[p]['runs_exact'] += int(same_ids and same_pred and same_true)
        parity['m35_partial_strict_e1_ours_vs_m35'] = {'n_runs': n_runs, 'predictions_exact': matched,
                                                       'predictions_total': total_rows, 'per_pack': per_pack}
        check('parity_m35_partial_strict_e1', n_runs > 0 and matched == total_rows, f'{matched}/{total_rows} predictions exact in {n_runs} runs')

    # ---- P4 clean-ExpA parity: refit one strict V-sweep fold with our runner code ----
    if not args.no_p4_parity:
        try:
            import types
            import team5_m37_runner as runner
            torch.set_num_threads(2)
            e1 = c.load_clean_humidity(c.CLEAN_E1, ('Pack_4',), 'E1_clean')
            vs = c.load_clean_humidity(c.CLEAN_VS, ('Pack_4',), 'Vsweep_clean')
            data = c.load_pack_data('Pack_4', e1, vs, 2)
            date, direction, seed = '2026-10-19', 'A_to_B', 42
            tr = [i for i, d in enumerate(data['dates']) if d != date]
            te = [i for i, d in enumerate(data['dates']) if d == date]
            targs = types.SimpleNamespace(fixed_epochs=30, batch_size=128, patience=6)
            res = runner.fit_strict(data, c.VARIANTS['STRICT_Vsweep_clean'], 'A', 'B', tr, te, seed, targs)
            exp_path = c.EXPA_DIR / 'predictions' / 'STRICT_Vsweep_clean_A_to_B_2026-10-19_seed42.csv'
            theirs = read_csv(exp_path)
            ours_pred = [data['class_order'][int(i)] for i in res['pred'].tolist()]
            theirs_pred = [r['predicted_label'] for r in theirs]
            exp_ids = [r['sample_id'] for r in theirs]
            ours_ids = [data['common_ids'][i] for i in te]
            matches = sum(1 for a, b in zip(ours_pred, theirs_pred) if a == b)
            parity['p4_expA_strict_vsweep_fold_parity'] = {
                'fold': {'pack': 'Pack_4', 'test_date': date, 'direction': direction, 'seed': seed},
                'ref': str(exp_path.relative_to(ROOT)), 'prediction_exact': matches,
                'predictions_total': len(theirs_pred), 'ids_match': ours_ids == exp_ids,
                'n_train': res['n_train'], 'n_test': res['n_test'],
            }
            check('parity_p4_expA_strict_vsweep_one_fold',
                  ours_ids == exp_ids and matches == len(theirs_pred),
                  f'{matches}/{len(theirs_pred)} predictions exact')
        except Exception as exc:  # noqa: BLE001 - audit must report parity failure, not crash
            parity['p4_expA_strict_vsweep_fold_parity'] = {'error': f'{type(exc).__name__}: {exc}'}
            check('parity_p4_expA_strict_vsweep_one_fold', False, f'{type(exc).__name__}: {exc}')

    # ---- E1 vs V table difference evidence (clean tables differ on all rows) ----
    diffs = {}
    for p in packs:
        e1 = c.load_clean_humidity(c.CLEAN_E1, (p,), 'E1_clean')
        vs = c.load_clean_humidity(c.CLEAN_VS, (p,), 'Vsweep_clean')
        n_rows = n_diff = 0
        for (sid, sens), v1 in e1['by_pack'][p].items():
            n_rows += 1
            if v1 != vs['by_pack'][p][(sid, sens)]:
                n_diff += 1
        diffs[p] = {'rows': n_rows, 'rows_differing': n_diff}
    check('clean_tables_E1_vs_vsweep_differ', all(v['rows_differing'] == v['rows'] for v in diffs.values()), str(diffs))

    all_ok = all(ch['ok'] for ch in checks)
    failed = [ch['name'] for ch in checks if not ch['ok']]
    verdict = {'status': 'VERIFIED' if all_ok else 'FAILED', 'n_checks': len(checks),
               'n_failed': len(failed), 'failed': failed}
    audit = {
        'experiment': 'TEAM5_M37_INDEPENDENT_AUDIT',
        'created_utc': c.utc_now(),
        'out': str(out),
        'verdict': verdict,
        'checks': checks,
        'parity': parity,
        'clean_table_diff': diffs,
        'recomputed': {
            'variants': variants, 'packs': packs, 'n_runs': len(own_runs),
            'means': {v: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in own_runs if r['variant'] == v),
                          'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in own_runs if r['variant'] == v]),
                          'mean_macro_f1': statistics.mean(r['macro_f1'] for r in own_runs if r['variant'] == v),
                          'mean_accuracy': statistics.mean(r['accuracy'] for r in own_runs if r['variant'] == v)}
                      for v in variants},
            'pack_means': {v: {p: statistics.mean(r['balanced_accuracy'] for r in own_runs if r['variant'] == v and r['pack'] == p) for p in packs} for v in variants},
            'm35_strict_e1_historical': summary['comparisons'].get('m35_historical_e1_reference', {}).get('STRICT_E1_clean'),
            'strict_vsweep_minus_historical_m35_e1': summary['comparisons'].get('strict_vsweep_minus_historical_m35_e1'),
            'p4_historical': {k: v.get('mean_bacc') for k, v in summary['p4_historical_clean_expa']['results'].items()},
        },
        'artifact_hashes': {
            'summary_sha256': sha256_file(out / 'summary.json'),
            'metrics_sha256': sha256_file(out / 'metrics.csv'),
            'per_class_sha256': sha256_file(out / 'per_class_metrics.csv'),
            'confusions_sha256': sha256_file(out / 'confusions.json'),
            'dates_sha256': sha256_file(out / 'dates.csv'),
            'predictions_sha256_csv_sha256': sha256_file(out / 'predictions_sha256.csv'),
            'audit_script_sha256': sha256_file(Path(__file__).resolve()),
        },
        'target_data_used': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
    }
    audit_dir = out / 'audit'
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / 'audit.json'
    md_path = audit_dir / 'audit.md'
    if not args.overwrite and (audit_path.exists() or md_path.exists()):
        raise SystemExit(f'REFUSE: audit outputs exist: {audit_path}')
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    lines = [
        '# M37 independent audit (team5)', '',
        f"**Created:** {audit['created_utc']}  ",
        f"**Verdict:** **{verdict['status']}** — {verdict['n_checks'] - verdict['n_failed']}/{verdict['n_checks']} checks passed"
        + (f"; failed: {', '.join(failed)}" if failed else '') + '  ',
        f"**Runs recomputed:** {len(own_runs)} ({', '.join(variants)}; packs {', '.join(packs)})  ",
        '**Scope:** Source-only; no Target; Q40_UNVERIFIED; not competition-eligible.', '',
        '## Recomputed means', '',
        '| Variant | Mean BACC | Std BACC | Macro-F1 | Accuracy | Pack means |', '|---|---:|---:|---:|---:|---|',
    ]
    for v in variants:
        mm = audit['recomputed']['means'][v]
        lines.append(f"| {v} | {mm['mean_bacc']:.6f} | {mm['std_bacc']:.6f} | {mm['mean_macro_f1']:.6f} | {mm['mean_accuracy']:.6f} | "
                     + ', '.join(f'{p} {audit["recomputed"]["pack_means"][v][p]:.6f}' for p in packs) + ' |')
    lines += ['', '## Checks', '']
    for ch in checks:
        lines.append(f"- [{'x' if ch['ok'] else ' '}] `{ch['name']}`" + (f" — {ch['detail']}" if ch['detail'] else ''))
    lines += ['', '## Parity and E1/V evidence', '']
    for k, v in parity.items():
        lines.append(f"- **{k}:** {json.dumps(v, ensure_ascii=False)}")
    lines.append(f"- **clean tables differ:** {json.dumps(diffs, ensure_ascii=False)}")
    if 'strict_vsweep_minus_historical_m35_e1' in summary['comparisons']:
        e = summary['comparisons']['strict_vsweep_minus_historical_m35_e1']
        lines += ['', '## Strict E1 (M35 historical) vs V-sweep (this run)', '',
                  f"- reported packs: {e['reported_packs']}",
                  f"- vsweep pack means: {json.dumps(e['vsweep_pack_means'])}",
                  f"- M35 E1 pack means: {json.dumps(e['m35_e1_pack_means'])}",
                  f"- delta by pack: {json.dumps(e['delta_by_pack'])}",
                  f"- delta mean over reported packs: {e['delta_mean_over_reported_packs']:.6f}",
                  f"- delta by direction: {json.dumps(e['delta_by_direction'])}",
                  f"- P4 historical: {json.dumps(e['p4_historical'])}"]
    lines += ['', f"Artifact hashes: `{json.dumps(audit['artifact_hashes'])}`", '']
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'verdict': verdict, 'n_runs': len(own_runs), 'elapsed': audit['elapsed_seconds']}, ensure_ascii=False), flush=True)
    return 0 if all_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
