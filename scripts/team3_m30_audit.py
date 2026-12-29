"""Audit Team3 M30 pack artifacts: recompute metrics/per-class/confusion from predictions."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_OUT = ROOT / 'artifacts/team3_m30'
PACKS = ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4')
VARIANTS = ('M13_strict', 'M22_strict', 'M13_both_sensor_aug', 'M22_both_sensor_aug')
AUG = ('M13_both_sensor_aug', 'M22_both_sensor_aug')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calc(labels, path):
    rows = read_csv(path)
    ids = [r['sample_id'] for r in rows]
    yt = [labels.index(r['true_label']) for r in rows]
    yp = [labels.index(r['predicted_label']) for r in rows]
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    pc = {}
    recs, f1s = [], []
    for c in range(7):
        tp = cm[c][c]
        a = sum(cm[c])
        pr = sum(cm[r][c] for r in range(7))
        rec = tp / a if a else 0.0
        prec = tp / pr if pr else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        pc[labels[c]] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': a}
        recs.append(rec)
        f1s.append(f1)
    return {'ids': ids, 'true': [labels[t] for t in yt], 'cm': cm, 'pc': pc,
            'balanced_accuracy': sum(recs) / 7, 'macro_f1': sum(f1s) / 7,
            'accuracy': sum(cm[c][c] for c in range(7)) / len(rows), 'n': len(rows)}


def audit_pack(index: int, pack: str):
    d = ROOT_OUT / f'pack_{index}'
    findings = []
    notes = []
    summary = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    labels = tuple(f'{pack}::{c}' for c in ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6'))
    cohort = summary['cohort']['n']
    metrics = read_csv(d / 'metrics.csv')
    mkey = {(r['variant'], r['test_date'], r['direction'], int(r['seed'])): r for r in metrics}
    pcs = read_csv(d / 'per_class_metrics.csv')
    pckey = {(r['variant'], r['test_date'], r['direction'], int(r['seed']), r['class_label']): r for r in pcs}
    confs = json.loads((d / 'confusion_matrices.json').read_text(encoding='utf-8'))
    ckey = {(e['variant'], e['test_date'], e['direction'], int(e['seed'])): e for e in confs['runs']}
    preds = {}
    for path in sorted((d / 'predictions').glob('*.csv')):
        name = path.name
        variant = next(v for v in VARIANTS if name.startswith(v + '_'))
        rest = name[len(variant) + 1:]
        direction, date, seed_part = rest.rsplit('_', 2)
        key = (variant, date, direction, int(seed_part.removeprefix('seed').removesuffix('.csv')))
        p = calc(labels, path)
        preds[key] = p
        row = mkey.get(key)
        if row is None:
            findings.append(f'PRED_WITHOUT_METRIC:{key}')
            continue
        for field in ('balanced_accuracy', 'macro_f1', 'accuracy'):
            if abs(float(row[field]) - p[field]) > 1e-9:
                findings.append(f'METRIC_MISMATCH:{key}:{field}')
        if int(row['n_test']) != p['n']:
            findings.append(f'N_TEST_MISMATCH:{key}')
        n_train = int(row['n_train'])
        expected = 2 * (cohort - p['n']) if variant in AUG else cohort - p['n']
        if n_train != expected:
            findings.append(f'N_TRAIN_MISMATCH:{key}:{n_train}!={expected}')
        if row['protocol'] != ('non_strict_both_sensor_augmentation' if variant in AUG else 'strict_single_sensor'):
            findings.append(f'PROTOCOL_LABEL_MISMATCH:{key}')
        entry = ckey.get(key)
        if entry is None:
            findings.append(f'MISSING_CONFUSION:{key}')
        elif entry['confusion_matrix'] != p['cm']:
            findings.append(f'CONFUSION_MISMATCH:{key}')
        for label in labels:
            pc = pckey.get((*key, label))
            if pc is None:
                findings.append(f'MISSING_PER_CLASS:{key}:{label}')
                continue
            for field in ('precision', 'recall', 'f1'):
                if abs(float(pc[field]) - p['pc'][label][field]) > 1e-9:
                    findings.append(f'PER_CLASS_MISMATCH:{key}:{label}:{field}')
            if int(pc['support']) != p['pc'][label]['support']:
                findings.append(f'SUPPORT_MISMATCH:{key}:{label}')
    if len(preds) != len(metrics):
        findings.append(f'COUNT_MISMATCH:{len(preds)}!={len(metrics)}')
    # Parity across variants per fold.
    groups = defaultdict(dict)
    for (variant, date, direction, seed), p in preds.items():
        groups[(date, direction, seed)][variant] = (p['ids'], p['true'])
    for gkey, variants in groups.items():
        base = next(iter(variants.values()))
        for v, val in variants.items():
            if val != base:
                findings.append(f'COHORT_PARITY:{gkey}:{v}')
    # Fold union per variant present in this pack.
    variants_present = sorted({k[0] for k in preds})
    if set(variants_present) != set(summary['results']):
        findings.append(f'VARIANT_SET_MISMATCH:{variants_present}!={sorted(summary["results"])}')
    for variant in variants_present:
        for direction in ('A_to_B', 'B_to_A'):
            seen = set()
            for (v, date, dr, seed), p in preds.items():
                if v == variant and dr == direction and seed == 42:
                    seen.update(p['ids'])
            if len(seen) != cohort:
                findings.append(f'FOLD_UNION:{variant}:{direction}:{len(seen)}!={cohort}')
    # Summary aggregates.
    for variant, agg in summary['results'].items():
        sub = [r for r in metrics if r['variant'] == variant]
        if len(sub) != agg['n_outer_runs']:
            findings.append(f'RUN_COUNT:{variant}')
        if abs(statistics.mean(float(r['balanced_accuracy']) for r in sub) - agg['mean_bacc']) > 1e-12:
            findings.append(f'MEAN_BACC:{variant}')
        if abs(statistics.pstdev([float(r['balanced_accuracy']) for r in sub]) - agg['std_bacc']) > 1e-12:
            findings.append(f'STD_BACC:{variant}')
        for dname in ('A_to_B', 'B_to_A'):
            vals = [float(r['balanced_accuracy']) for r in sub if r['direction'] == dname]
            if abs(statistics.mean(vals) - agg['by_direction'][dname]['mean_bacc']) > 1e-12:
                findings.append(f'DIRECTION_BACC:{variant}:{dname}')
        for dt in {r['test_date'] for r in sub}:
            vals = [float(r['balanced_accuracy']) for r in sub if r['test_date'] == dt]
            if abs(statistics.mean(vals) - agg['by_date'][dt]['mean_bacc']) > 1e-12:
                findings.append(f'DATE_BACC:{variant}:{dt}')
        for label in labels:
            vals = [p['pc'][label]['recall'] for k, p in preds.items() if k[0] == variant]
            if abs(statistics.mean(vals) - agg['per_class'][label]['recall']) > 1e-12:
                findings.append(f'PER_CLASS_RECALL:{variant}:{label}')
    # Flags and hashes.
    for flag in ('target_data_used', 'target_features_accessed', 'target_labels_accessed', 'target_calibration_or_adaptation'):
        if summary.get(flag) is not False:
            findings.append(f'TARGET_FLAG:{flag}')
    if summary.get('q40_status') != 'Q40_UNVERIFIED' or summary.get('competition_eligible') is not False:
        findings.append('Q40_OR_ELIGIBILITY_FLAG')
    for key, rel in {
        'v_sweep_humidity_sha256': 'reports/team2_data/v_sweep_humidity_features.csv',
        'm13_script_sha256': 'scripts/run_m13_multipack_source_training.py',
        'm22_module_sha256': 'src/torch_native/m22_pack_class_balanced_loss.py',
        'm18_module_sha256': 'src/torch_native/m18_humidity.py',
        'measurement_manifest_sha256': 'reports/competition_transfer_7class/measurement_manifest.csv',
        'protocol_sha256': 'configs/competition_transfer_protocol.json',
    }.items():
        if summary['hashes'].get(key) != sha256_file(ROOT / rel):
            findings.append(f'HASH_MISMATCH:{key}')
    current_runner = sha256_file(ROOT / 'scripts/team3_m30_both_sensor.py')
    pre_edit_runner = '6b7b3557a69ce07c640cba1d3470b406f27966a039b4177be8c1e9208971efe2'
    recorded = summary['hashes'].get('runner_sha256')
    if recorded not in {current_runner, pre_edit_runner}:
        findings.append(f'RUNNER_HASH_UNKNOWN:{recorded}')
    elif recorded == pre_edit_runner:
        notes.append('runner hash = pre-edit revision (before --variants/--cache-root/--data-root and validity fields); M13/M22 math unchanged')
    return findings, notes


def main():
    all_findings = {}
    total = 0
    for i, pack in enumerate(PACKS, start=1):
        f, notes = audit_pack(i, pack)
        all_findings[pack] = f
        total += len(f)
        print(f'{pack}: findings={len(f)}')
        for item in f:
            print('  -', item)
        for note in notes:
            print('  note:', note)
    return 0 if total == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
