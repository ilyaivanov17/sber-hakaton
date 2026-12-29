"""Team5 M38b finalizer — recompute metrics from prediction CSVs only (no model fits).

LDA controls are complete (6 folds, deterministic). M22 compact runs are PARTIAL: only STRICT C2 for
2026-10-19 completed before the lead's CPU-saturation stop order. Writes artifacts/team5_m38b/.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/team5_m38b'
PRED = OUT / 'predictions'
LABELS = ['Pack_4::air', 'Pack_4::Analyte_1', 'Pack_4::Analyte_2', 'Pack_4::Analyte_3',
          'Pack_4::Analyte_4', 'Pack_4::Analyte_5', 'Pack_4::Analyte_6']
M25_FIXED = ROOT / 'artifacts/team_m25_ml_20261229/pt005_vs_pt004/p4_pt005_634_m22_fixed/metrics.csv'


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def payload(true, pred):
    idx = {l: i for i, l in enumerate(LABELS)}
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(true, pred):
        cm[idx[t]][idx[p]] += 1
    per_class, recs, f1s = {}, [], []
    for c in range(7):
        tp = cm[c][c]
        a = sum(cm[c])
        pr = sum(cm[r][c] for r in range(7))
        rec = tp / a if a else 0.0
        prec = tp / pr if pr else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[LABELS[c]] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': a}
        recs.append(rec)
        f1s.append(f1)
    return {'balanced_accuracy': sum(recs) / 7, 'macro_f1': sum(f1s) / 7,
            'accuracy': sum(cm[c][c] for c in range(7)) / len(true),
            'per_class': per_class, 'confusion_matrix': cm}


def main() -> int:
    runs, pcs, confs = [], [], []
    files = sorted(PRED.glob('*.csv'))
    for path in files:
        name = path.stem
        m_m22 = re.match(r'^(STRICT|AUG_ALL)_(.+)_(A_to_B|B_to_A)_(\d{4}-\d{2}-\d{2})_seed(\d+)$', name)
        m_lda = re.match(r'^(LDA_.+)_(A_to_B|B_to_A)_(\d{4}-\d{2}-\d{2})$', name)
        if m_m22:
            protocol, variant, direction, date, seed = m_m22.groups()
            family, seed_i = 'M22', int(seed)
        elif m_lda:
            variant, direction, date = m_lda.groups()
            protocol, family, seed_i = 'strict_lda', 'LDA', 0
        else:
            continue
        rows = read_csv(path)
        pl = payload([r['true_label'] for r in rows], [r['predicted_label'] for r in rows])
        runs.append({'variant': variant, 'family': family, 'protocol': protocol, 'test_date': date,
                     'direction': direction, 'seed': seed_i, 'n_test': len(rows),
                     'balanced_accuracy': pl['balanced_accuracy'], 'macro_f1': pl['macro_f1'],
                     'accuracy': pl['accuracy']})
        for label in LABELS:
            pcs.append({'variant': variant, 'protocol': protocol, 'test_date': date, 'direction': direction,
                        'seed': seed_i, 'class_label': label, **pl['per_class'][label]})
        confs.append({'variant': variant, 'protocol': protocol, 'test_date': date, 'direction': direction,
                      'seed': seed_i, 'confusion_matrix': pl['confusion_matrix']})

    def agg(key):
        sub = [r for r in runs if r['variant'] == key]
        b = [r['balanced_accuracy'] for r in sub]
        mean = sum(b) / len(b)
        cm = [[0] * 7 for _ in range(7)]
        for r in sub:
            c = next(x for x in confs if x['variant'] == key and x['test_date'] == r['test_date']
                     and x['direction'] == r['direction'] and x['seed'] == r['seed'])
            for i in range(7):
                for j in range(7):
                    cm[i][j] += c['confusion_matrix'][i][j]
        per_class = {}
        for c in range(7):
            tp = cm[c][c]
            a = sum(cm[c])
            pr = sum(cm[r][c] for r in range(7))
            rec = tp / a if a else 0.0
            prec = tp / pr if pr else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            per_class[LABELS[c]] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': a}
        return {'n_runs': len(sub), 'mean_bacc': mean,
                'std_bacc': math.sqrt(sum((v - mean) ** 2 for v in b) / len(b)),
                'mean_macro_f1': sum(r['macro_f1'] for r in sub) / len(sub),
                'mean_accuracy': sum(r['accuracy'] for r in sub) / len(sub),
                'by_direction': {d: sum(r['balanced_accuracy'] for r in sub if r['direction'] == d)
                                 / len([r for r in sub if r['direction'] == d])
                                 for d in ('A_to_B', 'B_to_A') if any(r['direction'] == d for r in sub)},
                'by_date': {dt: sum(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)
                            / len([r for r in sub if r['test_date'] == dt])
                            for dt in sorted({r['test_date'] for r in sub})},
                'pooled_per_class': per_class, 'pooled_confusion_matrix': cm}

    keys = sorted({r['variant'] for r in runs})
    aggregates = {k: agg(k) for k in keys}

    # paired partial contrast for STRICT C2 on 2026-10-19 vs M25 fixed-30 M22 (same date/direction/seed)
    m25 = read_csv(M25_FIXED)
    ref = {r['test_date'] + '|' + r['direction'] + '|' + r['seed']: r for r in m25
           if r['candidate'] == 'M22' and str(r['refit_epochs']) == '30' and r['test_date'] == '2026-10-19'}
    rows_c2 = [r for r in runs if r['variant'] == 'C2_REGIME_DYNAMIC' and r['protocol'] == 'STRICT']
    paired = []
    for r in rows_c2:
        k = r['test_date'] + '|' + r['direction'] + '|' + str(r['seed'])
        if k in ref:
            rb = float(ref[k]['balanced_accuracy'])
            paired.append({'direction': r['direction'], 'seed': r['seed'], 'candidate': r['balanced_accuracy'],
                           'ref_m25_m22_fixed30': rb, 'delta': r['balanced_accuracy'] - rb,
                           'ref_macro_f1': float(ref[k]['macro_f1']),
                           'candidate_macro_f1': r['macro_f1']})
    paired_summary = {}
    if paired:
        ds = [p['delta'] for p in paired]
        paired_summary = {'n': len(paired), 'mean_delta': sum(ds) / len(ds), 'positive': sum(1 for d in ds if d > 0),
                          'rows': paired}

    summary = {
        'experiment': 'TEAM5_M38B_COMPACT_REGIME_DYNAMIC_FEATURES',
        'status': 'PARTIAL — stopped on lead CPU-saturation order; no further fits',
        'scope': 'Source-only research, Pack_4 PT-005 634; no Target; Q40_UNVERIFIED; not competition-eligible.',
        'what_completed': {
            'LDA': 'all 4 predeclared compact summary LDA controls on all 3 dates x 2 directions (6 folds; deterministic)',
            'M22_STRICT_C2_REGIME_DYNAMIC_2026-10-19': '6 runs (2 directions x 3 seeds) completed',
            'NOT_RUN': ['M22 STRICT C2 other dates', 'M22 AUG_ALL C2 (both-sensor)', 'M22 C1 and C0 (STRICT/AUG_ALL)'],
        },
        'references': {
            'strict_M22_fixed30_raw_7000d': 0.3119727520637885,
            'strict_M13_fixed30_raw_7000d': 0.27206494971726064,
            'aug_all_vsweep_clean_raw_7000d': 0.6540777358792065,
            'M27_LDA_124summary_vsweep': 0.384685,
            'strict_M22_fixed30_macro_f1_mean_all': None,
        },
        'aggregates': aggregates,
        'paired_STRICT_C2_2026-10-19_vs_M25_M22_fixed30': paired_summary,
        'decision': {'beats_both_sensor_0.654078': 'NOT TESTED (AUG_ALL not run)',
                     'beats_strict_0.311973': 'PARTIAL only: 2026-10-19 subset compared to per-run M25 fixed30 reference'},
        'target_data_used': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
    }
    write_json(OUT / 'summary_partial.json', summary)
    write_json(OUT / 'predictions_metrics.json', {'runs': runs, 'confusions': confs, 'per_class': pcs})
    write_json(OUT / 'confusions.json', confs)
    write_json(OUT / 'per_class_metrics.json', pcs)
    with (OUT / 'runs.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['variant', 'family', 'protocol', 'test_date', 'direction', 'seed',
                                          'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy'])
        w.writeheader()
        w.writerows(runs)
    print(json.dumps({'status': 'ok', 'pred_files': len(files), 'aggregates':
                      {k: {'mean_bacc': round(v['mean_bacc'], 6), 'n_runs': v['n_runs'],
                           'by_date': {d: round(x, 4) for d, x in v['by_date'].items()}}
                       for k, v in aggregates.items()},
                      'paired': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in paired_summary.items()
                                 if k != 'rows'}}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
