"""Recompute M29 metrics from prediction CSVs and check summary/cohort parity."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/team2_m29'
LABELS = tuple(f'Pack_4::{c}' for c in ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6'))


def calc(path):
    rows = list(csv.DictReader(path.open(encoding='utf-8-sig', newline='')))
    ids = [r['sample_id'] for r in rows]
    yt = [LABELS.index(r['true_label']) for r in rows]
    yp = [LABELS.index(r['predicted_label']) for r in rows]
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
    return ids, [LABELS[t] for t in yt], sum(rec) / 7, sum(f1) / 7, sum(cm[c][c] for c in range(7)) / len(rows)


def main():
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    metrics = list(csv.DictReader((OUT / 'metrics.csv').open(encoding='utf-8-sig', newline='')))
    by_key = {(r['variant'], r['test_date'], r['direction'], int(r['seed'])): r for r in metrics}
    preds = {}
    findings = []
    for path in sorted((OUT / 'predictions').glob('*.csv')):
        name = path.name
        variant = next(v for v in ('M22_measurement_norm', 'M22_both_sensor_aug') if name.startswith(v + '_'))
        rest = name[len(variant) + 1:]
        direction, date, seed_part = rest.rsplit('_', 2)
        key = (variant, date, direction, int(seed_part.removeprefix('seed').removesuffix('.csv')))
        ids, yt, bacc, f1, acc = calc(path)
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
        findings.append(f'COUNT:{len(preds)}!={len(metrics)}')
    # Both-sensor aug must not see the test date: n_train must equal 2 * (cohort - n_test).
    for key, row in by_key.items():
        if key[0] == 'M22_both_sensor_aug' and int(row['n_train']) != 2 * (634 - int(row['n_test'])):
            findings.append(f'AUG_N_TRAIN_MISMATCH:{key}')
    for variant, agg in summary['results'].items():
        sub = [r for r in metrics if r['variant'] == variant]
        if abs(statistics.mean(float(r['balanced_accuracy']) for r in sub) - agg['mean_bacc']) > 1e-12:
            findings.append(f'MEAN_MISMATCH:{variant}')
        for d in ('A_to_B', 'B_to_A'):
            vals = [float(r['balanced_accuracy']) for r in sub if r['direction'] == d]
            if abs(statistics.mean(vals) - agg['by_direction'][d]['mean_bacc']) > 1e-12:
                findings.append(f'DIR_MISMATCH:{variant}:{d}')
        for dt in ('2026-10-19', '2026-10-20', '2026-10-21'):
            vals = [float(r['balanced_accuracy']) for r in sub if r['test_date'] == dt]
            if abs(statistics.mean(vals) - agg['by_date'][dt]['mean_bacc']) > 1e-12:
                findings.append(f'DATE_MISMATCH:{variant}:{dt}')
    # Cohort parity across variants per fold.
    groups = defaultdict(dict)
    for (variant, date, direction, seed), (ids, yt, _) in preds.items():
        groups[(date, direction, seed)][variant] = (ids, yt)
    for gkey, variants in groups.items():
        base = next(iter(variants.values()))
        for v, value in variants.items():
            if value != base:
                findings.append(f'COHORT_PARITY:{gkey}:{v}')
    print(f'findings: {len(findings)}')
    for f in findings:
        print(' -', f)
    return 1 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
