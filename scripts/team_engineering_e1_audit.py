"""Read-only audit of the Team M25/E1 Pack_4 PT-005 humidity run.

Recomputes all metrics from prediction CSVs, verifies raw SHA-256, humidity
parity with M24, M24 reference numbers, target flags and recorded hashes.
Usage: python scripts/team_engineering_e1_audit.py <run_dir> [<run_dir2> ...]
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_4.csv'
RAW_ROOT = ROOT / 'dataset'
M24 = ROOT / 'artifacts/m24_pack_4_m22_packlocal_source_cv_20261228'
CLASSES = ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6')
LABELS = tuple(f'Pack_4::{name}' for name in CLASSES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def predict_metrics(path: Path):
    rows = list(csv.DictReader(path.open(encoding='utf-8-sig', newline='')))
    ids = [row['sample_id'] for row in rows]
    yt = [LABELS.index(row['true_label']) for row in rows]
    yp = [LABELS.index(row['predicted_label']) for row in rows]
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    recalls, f1s = [], []
    for c in range(7):
        tp = cm[c][c]
        actual = sum(cm[c])
        pred = sum(cm[r][c] for r in range(7))
        rec = tp / actual if actual else 0.0
        prec = tp / pred if pred else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        recalls.append(rec)
        f1s.append(f1)
    n = len(rows)
    return {
        'n': n, 'ids': ids, 'true_labels': [LABELS[t] for t in yt],
        'balanced_accuracy': sum(recalls) / 7, 'macro_f1': sum(f1s) / 7,
        'accuracy': sum(cm[c][c] for c in range(7)) / n,
        'per_class_recall': {LABELS[c]: recalls[c] for c in range(7)},
        'missing_classes': [LABELS[c] for c in range(7) if sum(cm[c]) == 0],
    }


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def audit(run_dir: Path) -> list[str]:
    f: list[str] = []
    summary = load_json(run_dir / 'summary.json')
    metrics = list(csv.DictReader((run_dir / 'metrics.csv').open(encoding='utf-8-sig', newline='')))
    inner = list(csv.DictReader((run_dir / 'inner_epoch_diagnostics.csv').open(encoding='utf-8-sig', newline='')))
    manifest_rows = [r for r in csv.DictReader(MANIFEST.open(encoding='utf-8-sig', newline=''))
                     if r.get('pack') == 'Pack_4' and r.get('primary_cv_eligible', '').strip().lower() == 'true']
    manifest_by_id = {r['sample_id']: r for r in manifest_rows}
    date_by_id = {r['sample_id']: r['measurement_date'] for r in manifest_rows}

    # Flags / status.
    for flag in ('target_data_used', 'target_features_accessed', 'target_labels_accessed',
                 'target_calibration_or_adaptation'):
        if summary.get(flag) is not False:
            f.append(f'TARGET_FLAG_NOT_FALSE:{flag}')
    if summary.get('competition_eligible') is not False or summary.get('features', {}).get('q40_status') != 'Q40_UNVERIFIED':
        f.append('Q40_OR_ELIGIBILITY_FLAG_UNEXPECTED')
    if summary.get('cohort', {}).get('paired_common_ids') != 634:
        f.append('COHORT_NOT_634')
    if summary.get('cohort', {}).get('plan_train_ids') != 635:
        f.append('PLAN_NOT_635')

    # Metrics vs predictions.
    variant_map = {'PT005_M22_humidity': 'PT005_M22', 'PT005_M13_no_humidity': 'PT005_M13_control'}
    metric_by_key = {(r['variant'], r['test_date'], r['direction'], int(r['seed'])): r for r in metrics}
    preds = {}
    pred_dir = run_dir / 'predictions'
    for path in sorted(pred_dir.glob('*.csv')):
        name = path.name
        if name.startswith('PT005_M22_'):
            variant = 'PT005_M22_humidity'
            rest = name.removeprefix('PT005_M22_')
        elif name.startswith('PT005_M13_control_'):
            variant = 'PT005_M13_no_humidity'
            rest = name.removeprefix('PT005_M13_control_')
        else:
            f.append(f'UNEXPECTED_PREDICTION:{name}')
            continue
        direction, date, seed_part = rest.rsplit('_', 2)
        key = (variant, date, direction, int(seed_part.removeprefix('seed').removesuffix('.csv')))
        payload = predict_metrics(path)
        preds[key] = payload
        if payload['missing_classes']:
            f.append(f'MISSING_TRUE_CLASSES:{key}:{payload["missing_classes"]}')
        row = metric_by_key.get(key)
        if row is None:
            f.append(f'PREDICTION_WITHOUT_METRIC_ROW:{key}')
            continue
        for field in ('balanced_accuracy', 'macro_f1', 'accuracy'):
            if not close(payload[field], row[field]):
                f.append(f'METRIC_MISMATCH:{key}:{field}:pred={payload[field]:.12f}:csv={float(row[field]):.12f}')
        if payload['n'] != int(row['n_test']):
            f.append(f'N_TEST_MISMATCH:{key}')
        for sid in payload['ids']:
            if sid not in manifest_by_id:
                f.append(f'ID_NOT_ELIGIBLE:{sid}')
            elif date_by_id[sid] != date:
                f.append(f'ID_WRONG_DATE:{sid}:{date}')
    if len(preds) != len(metrics):
        f.append(f'PREDICTION_METRIC_COUNT_DIFF:{len(preds)}!={len(metrics)}')
    for key in set(metric_by_key) - set(preds):
        f.append(f'METRIC_WITHOUT_PREDICTION:{key}')

    # Summary aggregates from metrics.csv (and per-class recall from predictions).
    for variant in ('PT005_M22_humidity', 'PT005_M13_no_humidity'):
        rows = [r for r in metrics if r['variant'] == variant]
        stored = summary['results'][variant]
        baccs = [float(r['balanced_accuracy']) for r in rows]
        if stored['n_outer_runs'] != len(rows):
            f.append(f'RUN_COUNT_MISMATCH:{variant}')
        if not close(stored['mean_bacc'], statistics.mean(baccs)):
            f.append(f'MEAN_BACC_MISMATCH:{variant}')
        if not close(stored['std_bacc'], statistics.pstdev(baccs)):
            f.append(f'STD_BACC_MISMATCH:{variant}')
        for direction in ('A_to_B', 'B_to_A'):
            vals = [float(r['balanced_accuracy']) for r in rows if r['direction'] == direction]
            if not close(stored['by_direction'][direction]['mean_bacc'], statistics.mean(vals)):
                f.append(f'DIRECTION_BACC_MISMATCH:{variant}:{direction}')
            pvals = [p['balanced_accuracy'] for k, p in preds.items() if k[0] == variant and k[2] == direction]
            if not close(stored['by_direction'][direction]['mean_bacc'], statistics.mean(pvals)):
                f.append(f'DIRECTION_BACC_PRED_MISMATCH:{variant}:{direction}')
        for date in sorted({r['test_date'] for r in rows}):
            vals = [float(r['balanced_accuracy']) for r in rows if r['test_date'] == date]
            if not close(stored['by_date'][date]['mean_bacc'], statistics.mean(vals)):
                f.append(f'DATE_BACC_MISMATCH:{variant}:{date}')
        for label in LABELS:
            vals = [p['per_class_recall'][label] for k, p in preds.items() if k[0] == variant]
            if not close(stored['per_class_recall'][label], statistics.mean(vals), tol=1e-9):
                f.append(f'PER_CLASS_RECALL_MISMATCH:{variant}:{label}')
        # Inner diagnostics count: dates(3) x directions(2) x seeds(3) x inner dates(2) = 36 notes.
        if len(inner) != 36:
            f.append(f'INNER_ROW_COUNT:{len(inner)}')

    # Candidate/control parity and date-LODO union.
    for direction in ('A_to_B', 'B_to_A'):
        for seed in (42, 43, 44):
            seen = {}
            for date in ('2026-10-19', '2026-10-20', '2026-10-21'):
                a = preds.get(('PT005_M22_humidity', date, direction, seed))
                b = preds.get(('PT005_M13_no_humidity', date, direction, seed))
                if a is None or b is None:
                    f.append(f'MISSING_RUN:{date}:{direction}:{seed}')
                    continue
                if a['ids'] != b['ids'] or a['true_labels'] != b['true_labels']:
                    f.append(f'CANDIDATE_CONTROL_COHORT_MISMATCH:{date}:{direction}:{seed}')
                for sid in a['ids']:
                    if sid in seen:
                        f.append(f'ID_IN_MULTIPLE_FOLDS:{sid}:{direction}:{seed}')
                    seen[sid] = date
            if len(seen) != 634:
                f.append(f'FOLD_UNION_NOT_634:{direction}:{seed}:{len(seen)}')

    # Raw hashes.
    raw_rows = load_json(run_dir / 'source_raw_hashes.json')
    if len(raw_rows) != 1268:
        f.append(f'RAW_HASH_ROWS:{len(raw_rows)}')
    bad = missing = 0
    for row in raw_rows:
        raw_path = (RAW_ROOT / row['relative_path']).resolve()
        if not raw_path.is_file():
            missing += 1
        elif sha256_file(raw_path) != row['sha256'] or not row.get('pt005_cache_raw_sha256_match'):
            bad += 1
    if missing or bad:
        f.append(f'RAW_HASH_PROBLEM:missing={missing}:bad={bad}')

    # Recorded hashes vs current files.
    checks = {
        'runner_sha256': ROOT / 'scripts/team_engineering_m25_pack4_pt005.py',
        'm24_runner_sha256': ROOT / 'scripts/run_m24_packlocal_m22_source_cv.py',
        'm22_module_sha256': ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py',
        'm18_module_sha256': ROOT / 'src/torch_native/m18_humidity.py',
        'pt005_cache_reader_sha256': ROOT / 'src/torch_native/preprocessing/pt005_cache_reader.py',
        'source_manifest_sha256': MANIFEST,
        'measurement_manifest_sha256': ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv',
        'protocol_sha256': ROOT / 'configs/competition_transfer_protocol.json',
        'pt005_integrity_audit_sha256': ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json',
        'humidity_features_sha256': run_dir / 'humidity/pack4_source_only_humidity_features.csv',
        'raw_source_hashes_sha256': run_dir / 'source_raw_hashes.json',
        'm24_reference_summary_sha256': M24 / 'summary.json',
        'm24_reference_metrics_sha256': M24 / 'metrics.csv',
    }
    for key, path in checks.items():
        if not path.is_file():
            f.append(f'HASH_INPUT_MISSING:{key}:{path}')
        elif summary.get('hashes', {}).get(key) != sha256_file(path):
            f.append(f'RECORDED_HASH_MISMATCH:{key}')

    # M24 reference recompute.
    ref_rows = list(csv.DictReader((M24 / 'metrics.csv').open(encoding='utf-8-sig', newline='')))
    ref = summary['reference']['variants']
    for name, src in (('M24_PT004_M13', 'M13_pack_local_control'), ('M24_PT004_M22', 'M22_pack_local_humidity')):
        subset = [r for r in ref_rows if r['variant'] == src and r['pack'] == 'Pack_4']
        if not close(ref[name]['mean_bacc'], statistics.mean(float(r['balanced_accuracy']) for r in subset)):
            f.append(f'M24_REFERENCE_MISMATCH:{name}')

    # Humidity parity with M24 on the 485-pair overlap.
    old = {(r['sample_id'], r['sensor']): r for r in csv.DictReader((M24 / 'humidity/pack3_source_only_humidity_features.csv').open(encoding='utf-8-sig', newline=''))}
    new_path = run_dir / 'humidity/pack4_source_only_humidity_features.csv'
    new_rows = list(csv.DictReader(new_path.open(encoding='utf-8-sig', newline='')))
    new = {(r['sample_id'], r['sensor']): r for r in new_rows}
    overlap = sorted(set(old) & set(new))
    mismatch = 0
    for key in overlap:
        for column in ('h_delta', 'h_air_baseline', 'h_analyte', 'h_pre_air', 'h_post_air', 'h_reliability', 'h_available'):
            if old[key][column] != new[key][column]:
                mismatch += 1
                break
    if len(overlap) != 970 or mismatch:
        f.append(f'HUMIDITY_PARITY:overlap={len(overlap)}:mismatch={mismatch}')
    if len(new_rows) != 1268:
        f.append(f'HUMIDITY_ROWS:{len(new_rows)}')

    # Inner epoch diagnostics vs metrics refit epochs.
    inner_best = defaultdict(list)
    for row in inner:
        inner_best[(row['outer_test_date'], row['direction'], int(row['seed']))].append(int(row['m22_best_epoch']))
    for row in metrics:
        if row['variant'] != 'PT005_M22_humidity':
            continue
        key = (row['test_date'], row['direction'], int(row['seed']))
        expected = statistics.median_low(inner_best[key]) if inner_best[key] else 30
        if int(row['refit_epochs']) != expected:
            f.append(f'REFIT_EPOCH_RULE_MISMATCH:{key}:{row["refit_epochs"]}!={expected}')
    return f


def main() -> int:
    dirs = [Path(a) for a in sys.argv[1:]] or [ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229']
    overall = 0
    for run_dir in dirs:
        f = audit(run_dir)
        overall += len(f)
        print(f'=== {run_dir}: findings={len(f)}')
        for item in f:
            print('  -', item)
    return 0 if overall == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
