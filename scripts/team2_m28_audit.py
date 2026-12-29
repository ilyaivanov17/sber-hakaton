"""Audit Team2 M28 fixed-30 artifacts (read-only + optional external-reference correction)."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/team2_m28'
CLASSES = ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def calc(labels, path):
    rows = read_csv(path)
    ids = [r['sample_id'] for r in rows]
    yt = [labels.index(r['true_label']) for r in rows]
    yp = [labels.index(r['predicted_label']) for r in rows]
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    rec = [cm[c][c] / sum(cm[c]) if sum(cm[c]) else 0.0 for c in range(7)]
    f1 = []
    for c in range(7):
        tp = cm[c][c]
        a = sum(cm[c])
        pr = sum(cm[r][c] for r in range(7))
        p = tp / pr if pr else 0.0
        r = rec[c]
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return ids, [labels[t] for t in yt], sum(rec) / 7, sum(f1) / 7, sum(cm[c][c] for c in range(7)) / len(rows)


def main():
    fix_external = '--fix-external' in sys.argv
    summary_path = OUT / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    findings = []
    for pack, labels in (('Pack_3', tuple(f'Pack_3::{c}' for c in CLASSES)), ('Pack_4', tuple(f'Pack_4::{c}' for c in CLASSES))):
        pdir = OUT / f'pt005_fixed30_{pack.lower()}'
        metrics = read_csv(pdir / 'metrics.csv')
        by_key = {(r['candidate'], r['test_date'], r['direction'], int(r['seed'])): r for r in metrics}
        preds = {}
        for path in sorted((pdir / 'predictions').glob('*.csv')):
            name = path.name
            rest = name
            candidate = next(c for c in ('M18_concat', 'M22_permuted', 'M22', 'M13') if rest.startswith(c + '_'))
            rest = rest[len(candidate) + 1:]
            direction, date, seed_part = rest.rsplit('_', 2)
            key = (candidate, date, direction, int(seed_part.removeprefix('seed').removesuffix('.csv')))
            ids, yt, bacc, f1, acc = calc(labels, path)
            preds[key] = (ids, yt, bacc)
            row = by_key.get(key)
            if row is None:
                findings.append(f'PRED_WITHOUT_METRIC:{key}')
                continue
            for field, val in (('balanced_accuracy', bacc), ('macro_f1', f1), ('accuracy', acc)):
                if abs(float(row[field]) - val) > 1e-9:
                    findings.append(f'METRIC_MISMATCH:{key}:{field}')
            if int(row['n_test']) != len(ids):
                findings.append(f'N_TEST_MISMATCH:{key}')
        if len(preds) != len(metrics):
            findings.append(f'COUNT_MISMATCH:{pack}:{len(preds)}!={len(metrics)}')
        # Parity: same IDs/true labels across candidates per (date, direction, seed).
        groups = defaultdict(dict)
        for (cand, date, direction, seed), (ids, yt, _) in preds.items():
            groups[(date, direction, seed)][cand] = (ids, yt)
        for gkey, variants in groups.items():
            base = next(iter(variants.values()))
            for cand, value in variants.items():
                if value[0] != base[0] or value[1] != base[1]:
                    findings.append(f'COHORT_PARITY_MISMATCH:{pack}:{gkey}:{cand}')
        # Fold union = cohort n.
        for cand in {k[0] for k in preds}:
            seen = set()
            for (c, date, direction, seed), (ids, _, _) in preds.items():
                if c == cand and direction == 'A_to_B' and seed == 42:
                    seen.update(ids)
            expected = summary['fixed30_results'][pack]['cohort_n']
            if len(seen) != expected:
                findings.append(f'FOLD_UNION:{pack}:{cand}:{len(seen)}!={expected}')
        # Summary aggregates.
        for cand, agg in summary['fixed30_results'][pack]['aggregates'].items():
            sub = [r for r in metrics if r['candidate'] == cand]
            if len(sub) != agg['n_outer_runs']:
                findings.append(f'RUN_COUNT:{pack}:{cand}')
            if abs(statistics.mean(float(r['balanced_accuracy']) for r in sub) - agg['mean_bacc']) > 1e-12:
                findings.append(f'MEAN:{pack}:{cand}')
            for direction in ('A_to_B', 'B_to_A'):
                vals = [float(r['balanced_accuracy']) for r in sub if r['direction'] == direction]
                if abs(statistics.mean(vals) - agg['by_direction'][direction]['mean_bacc']) > 1e-12:
                    findings.append(f'DIR:{pack}:{cand}:{direction}')
    if fix_external:
        e1 = json.loads((ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229/summary.json').read_text(encoding='utf-8'))
        ext = summary['external_reference']
        for name, key in (('P4_PT005_634_M22_selected', 'PT005_M22_humidity'), ('P4_PT005_634_M13_selected', 'PT005_M13_no_humidity')):
            r = e1['results'][key]
            ext[name]['mean_bacc'] = r['mean_bacc']
            ext[name]['by_direction'] = {d: {'mean_bacc': x['mean_bacc']} for d, x in r['by_direction'].items()}
            ext[name]['by_date'] = {d: {'mean_bacc': x['mean_bacc']} for d, x in r['by_date'].items()}
            ext[name]['note'] = 'corrected from E1 summary (M13 row previously used M22 value)'
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print('corrected external_reference entries')
    print('findings:', len(findings))
    for f in findings:
        print(' -', f)
    return 1 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
