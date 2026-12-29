"""Non-invasive read-only audit of W0091 real Source-only artifacts (M23/M24).

Checks artifact reproducibility and internal consistency without touching shared
code, training, or Target data. Writes nothing unless --json-out is given.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / 'dataset'
MANIFEST_DIR = ROOT / 'data/processed/pt004_7class_pack_manifests'

ARTIFACTS = {
    'Pack_1': 'artifacts/m24_pack_1_m22_packlocal_source_cv_20261228',
    'Pack_2': 'artifacts/m24_pack_2_m22_packlocal_source_cv_20261228',
    'Pack_3': 'artifacts/m24_pack3_m22_packlocal_source_cv_20261228',
    'Pack_4': 'artifacts/m24_pack_4_m22_packlocal_source_cv_20261228',
}
M23_DIR = 'artifacts/m23_pack3_phase_residual_source_pilot_20261228'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
PT005_CONFIG = ROOT / 'configs/pt005_paired_vcycle_pipeline.json'

# Pack-local canonical order; mirrors src.torch_native.contracts.pack_class_order.
CLASS_NAMES = ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6')


def pack_class_order(pack: str) -> list[str]:
    return [f'{pack}::{name}' for name in CLASS_NAMES]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def has_bom(path: Path) -> bool:
    with path.open('rb') as stream:
        return stream.read(3) == b'\xef\xbb\xbf'


def metrics_from_predictions(path: Path, classes: list[str]):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'empty predictions: {path}')
    ids = [row['sample_id'] for row in rows]
    y_true = [classes.index(row['true_label']) for row in rows]
    y_pred = [classes.index(row['predicted_label']) for row in rows]
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    recalls, precisions, f1s = [], [], []
    for c in range(7):
        tp = cm[c][c]
        actual = sum(cm[c])
        predicted = sum(cm[r][c] for r in range(7))
        recall = tp / actual if actual else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
    n = len(rows)
    return {
        'n': n,
        'ids': ids,
        'true_labels': [classes[t] for t in y_true],
        'balanced_accuracy': sum(recalls) / 7,
        'macro_f1': sum(f1s) / 7,
        'accuracy': sum(cm[c][c] for c in range(7)) / n,
        'missing_true_classes': [classes[c] for c in range(7) if sum(cm[c]) == 0],
    }


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def audit_m24_pack(pack: str, rel_dir: str, verify_raw: bool) -> dict:
    d = ROOT / rel_dir
    findings: list[str] = []
    info: dict = {'pack': pack, 'dir': rel_dir}
    if not d.is_dir():
        return {'pack': pack, 'dir': rel_dir, 'findings': ['MISSING_ARTIFACT_DIR']}
    summary_path = d / 'summary.json'
    metrics_path = d / 'metrics.csv'
    summary = load_json(summary_path)
    classes = pack_class_order(pack)
    info['summary_bom'] = has_bom(summary_path)
    info['metrics_bom'] = has_bom(metrics_path)
    info['summary_mtime'] = summary_path.stat().st_mtime
    info['summary_exp_id'] = summary.get('experiment_id')
    # The M24 runner writes summary.json with encoding='utf-8' (no BOM) and
    # metrics.csv with encoding='utf-8-sig' (BOM). A BOM in summary.json means
    # the file was rewritten after the run by something other than the runner.
    if info['summary_bom']:
        findings.append('SUMMARY_BOM_NOT_FROM_CURRENT_RUNNER')
    info['label_scope'] = summary.get('label_scope')
    info['features_humidity'] = summary.get('features', {}).get('humidity')

    # Hardcoded Pack_3 metadata in non-Pack_3 artifacts.
    for field in ('experiment_id', 'source_cohort'):
        value = str(summary.get(field, ''))
        if pack != 'Pack_3' and 'Pack_3' in value:
            findings.append(f'HARDCODED_PACK3_METADATA:{field}={value!r}')
        if pack[5:] not in value and pack != 'Pack_3' and field == 'experiment_id':
            findings.append(f'EXPERIMENT_ID_PACK_MISMATCH:{field}={value!r}')
    if pack != 'Pack_3' and 'Pack_3' in str(summary.get('features', {}).get('humidity', '')):
        findings.append("HARDCODED_PACK3_METADATA:features.humidity")
    if pack != 'Pack_3' and 'Pack_3' in str(summary.get('label_scope', '')):
        findings.append('HARDCODED_PACK3_METADATA:label_scope')
    for i, text in enumerate(summary.get('limitations', [])):
        if pack != 'Pack_3' and 'Pack_3' in str(text):
            findings.append(f'HARDCODED_PACK3_METADATA:limitations[{i}]')
    humidity_dir = d / 'humidity'
    humidity_files = sorted(p.name for p in humidity_dir.glob('*')) if humidity_dir.is_dir() else []
    info['humidity_files'] = humidity_files
    if len(humidity_files) != 1:
        findings.append(f'HUMIDITY_FILE_COUNT:{humidity_files}')
    elif not humidity_files[0].lower().startswith(pack.lower().replace('_', '')):
        # Runner writes pack3_source_only_humidity_features.csv for every Pack.
        findings.append(f'HUMIDITY_FILENAME_HARDCODED:{humidity_files[0]}')

    # Target-flag claims.
    for flag in ('target_data_used', 'target_features_accessed', 'target_labels_accessed',
                 'target_calibration_or_adaptation'):
        if summary.get(flag) is not False:
            findings.append(f'TARGET_FLAG_NOT_FALSE:{flag}={summary.get(flag)!r}')
    if summary.get('competition_eligible') is not False:
        findings.append('COMPETITION_ELIGIBLE_NOT_FALSE')
    if summary.get('features', {}).get('q40_status') != 'Q40_UNVERIFIED':
        findings.append('Q40_STATUS_UNEXPECTED')

    rows = list(csv.DictReader(metrics_path.open(encoding='utf-8-sig', newline='')))
    info['metric_rows'] = len(rows)
    metrics_by_key = {}
    for row in rows:
        key = (row['variant'], row['direction'], row['test_date'], int(row['seed']))
        if key in metrics_by_key:
            findings.append(f'DUPLICATE_METRIC_KEY:{key}')
        metrics_by_key[key] = row

    pred_dir = d / 'predictions'
    preds = {}
    for path in sorted(pred_dir.glob('*.csv')):
        name = path.name
        variant = 'M22_pack_local_humidity' if name.startswith('M22_') else 'M13_pack_local_control'
        rest = name.removeprefix('M22_').removeprefix('M13_control_')
        # rest: <direction>_<date>_seed<seed>.csv
        direction, date_part, seed_part = rest.rsplit('_', 2)[0], rest.rsplit('_', 2)[1], rest.rsplit('_', 2)[2]
        seed = int(seed_part.removeprefix('seed').removesuffix('.csv'))
        key = (variant, direction, date_part, seed)
        try:
            payload = metrics_from_predictions(path, classes)
        except ValueError as exc:
            findings.append(f'PREDICTION_PARSE_ERROR:{name}:{exc}')
            continue
        preds[key] = payload
        if payload['missing_true_classes']:
            findings.append(f"MISSING_TRUE_CLASSES:{name}:{payload['missing_true_classes']}")
        row = metrics_by_key.get(key)
        if row is None:
            findings.append(f'PREDICTION_WITHOUT_METRIC_ROW:{key}')
            continue
        checks = (
            ('balanced_accuracy', 'balanced_accuracy'),
            ('macro_f1', 'macro_f1'),
            ('accuracy', 'accuracy'),
        )
        for pred_field, metric_field in checks:
            if not close(payload[pred_field], float(row[metric_field])):
                findings.append(
                    f'METRIC_MISMATCH:{key}:{pred_field} pred={payload[pred_field]:.12f} csv={float(row[metric_field]):.12f}'
                )
        if payload['n'] != int(row['n_test']):
            findings.append(f"N_TEST_MISMATCH:{key}:pred={payload['n']} csv={row['n_test']}")

    info['prediction_files'] = len(list(pred_dir.glob('*.csv')))
    info['checkpoint_files'] = len(list(d.glob('**/*.pt'))) + len(list(d.glob('**/*.pth')))
    pred_mtimes = [p.stat().st_mtime for p in pred_dir.glob('*.csv')]
    if pred_mtimes:
        lag = summary_path.stat().st_mtime - max(pred_mtimes)
        info['summary_lag_after_last_prediction_seconds'] = round(lag, 1)
        if lag > 60:
            findings.append(f'SUMMARY_REWRITTEN_AFTER_RUN_LAG_SECONDS={lag:.1f}')
    hash_path_pre = d / 'source_raw_hashes.json'
    if hash_path_pre.is_file():
        lag = summary_path.stat().st_mtime - hash_path_pre.stat().st_mtime
        if lag > 60:
            findings.append(f'SUMMARY_REWRITTEN_AFTER_HASHES_LAG_SECONDS={lag:.1f}')

    # Every metric row must have a matching prediction file, and vice versa.
    for key in sorted(set(metrics_by_key) - set(preds)):
        findings.append(f'METRIC_ROW_WITHOUT_PREDICTION:{key}')
    for key in sorted(set(preds) - set(metrics_by_key)):
        findings.append(f'PREDICTION_WITHOUT_METRIC_ROW:{key}')

    # Summary aggregates recomputed from metrics.csv.
    for variant in ('M22_pack_local_humidity', 'M13_pack_local_control'):
        subset = [row for row in rows if row['variant'] == variant]
        stored = summary.get('results', {}).get(variant, {})
        if not subset:
            findings.append(f'NO_METRIC_ROWS:{variant}')
            continue
        baccs = [float(row['balanced_accuracy']) for row in subset]
        f1s = [float(row['macro_f1']) for row in subset]
        mean_bacc = sum(baccs) / len(baccs)
        std_bacc = math.sqrt(sum((v - mean_bacc) ** 2 for v in baccs) / len(baccs))
        if len(subset) != stored.get('n_outer_runs'):
            findings.append(f"SUMMARY_RUN_COUNT_MISMATCH:{variant}:{len(subset)}!={stored.get('n_outer_runs')}")
        if not close(mean_bacc, float(stored.get('mean_bacc', 'nan'))):
            findings.append(f'SUMMARY_MEAN_BACC_MISMATCH:{variant}:{mean_bacc}!={stored.get("mean_bacc")}')
        if not close(std_bacc, float(stored.get('std_bacc', 'nan'))):
            findings.append(f'SUMMARY_STD_BACC_MISMATCH:{variant}:{std_bacc}!={stored.get("std_bacc")}')
        if not close(sum(f1s) / len(f1s), float(stored.get('mean_macro_f1', 'nan'))):
            findings.append(f'SUMMARY_MEAN_F1_MISMATCH:{variant}')
        for direction in ('A_to_B', 'B_to_A'):
            dsub = [float(row['balanced_accuracy']) for row in subset if row['direction'] == direction]
            sdir = stored.get('by_direction', {}).get(direction, {})
            if not close(sum(dsub) / len(dsub), float(sdir.get('mean_bacc', 'nan'))):
                findings.append(f'SUMMARY_DIRECTION_BACC_MISMATCH:{variant}:{direction}')
    delta = (summary.get('results', {}).get('M22_pack_local_humidity', {}).get('mean_bacc', 0.0)
             - summary.get('results', {}).get('M13_pack_local_control', {}).get('mean_bacc', 0.0))
    if not close(delta, float(summary.get('delta_m22_minus_m13_bacc', 'nan'))):
        findings.append('SUMMARY_DELTA_MISMATCH')

    # Split/parity checks from manifest + predictions.
    manifest_path = MANIFEST_DIR / f'{pack}.csv'
    manifest_rows = list(csv.DictReader(manifest_path.open(encoding='utf-8-sig', newline='')))
    manifest_rows = [row for row in manifest_rows
                     if row.get('pack') == pack and row.get('primary_cv_eligible', '').strip().lower() == 'true']
    manifest_by_id = {row['sample_id']: row for row in manifest_rows}
    dates = sorted({row['measurement_date'] for row in manifest_rows})
    if dates != summary.get('dates'):
        findings.append(f'DATES_MISMATCH:{dates}!={summary.get("dates")}')
    info['manifest_eligible_rows'] = len(manifest_rows)
    info['paired_count'] = summary.get('paired_source_measurement_count')
    info['raw_source_file_count'] = summary.get('raw_source_file_count')

    # Candidate/control parity and date-LODO disjointness.
    by_run = defaultdict(dict)
    for (variant, direction, date, seed), payload in preds.items():
        by_run[(direction, date, seed)][variant] = payload
    for run_key, variants in by_run.items():
        if set(variants) != {'M22_pack_local_humidity', 'M13_pack_local_control'}:
            findings.append(f'MISSING_CONTROL_OR_CANDIDATE:{run_key}:{sorted(variants)}')
            continue
        a = variants['M22_pack_local_humidity']
        b = variants['M13_pack_local_control']
        if a['ids'] != b['ids'] or a['true_labels'] != b['true_labels']:
            findings.append(f'CANDIDATE_CONTROL_COHORT_MISMATCH:{run_key}')
    for direction in ('A_to_B', 'B_to_A'):
        for seed in summary.get('seeds', []):
            seen = {}
            for date in dates:
                payload = preds.get((variant := 'M22_pack_local_humidity', direction, date, seed))
                if payload is None:
                    findings.append(f'MISSING_RUN:{variant}:{direction}:{date}:{seed}')
                    continue
                for sid in payload['ids']:
                    if sid in seen:
                        findings.append(f'TEST_ID_IN_MULTIPLE_FOLDS:{sid}:{direction}:{seed}:{seen[sid]}!={date}')
                    seen[sid] = date
            expected = summary.get('paired_source_measurement_count')
            if expected is not None and len(seen) != expected:
                findings.append(f'FOLD_UNION_SIZE_MISMATCH:{direction}:{seed}:{len(seen)}!={expected}')

    # Every predicted ID must belong to the Pack manifest on that date.
    bad_ids = 0
    bad_dates = 0
    for (variant, direction, date, seed), payload in preds.items():
        for sid in payload['ids']:
            row = manifest_by_id.get(sid)
            if row is None:
                bad_ids += 1
            elif row['measurement_date'] != date:
                bad_dates += 1
    if bad_ids:
        findings.append(f'PREDICTED_IDS_NOT_IN_ELIGIBLE_MANIFEST:{bad_ids}')
    if bad_dates:
        findings.append(f'PREDICTED_IDS_WRONG_DATE:{bad_dates}')

    # Raw hash inventory.
    hash_path = d / 'source_raw_hashes.json'
    raw_hashes = load_json(hash_path)
    info['raw_hash_rows'] = len(raw_hashes)
    info['raw_hashes_unique'] = len({(r['sample_id'], r['sensor']) for r in raw_hashes})
    if len(raw_hashes) != 2 * int(summary.get('paired_source_measurement_count', 0)):
        findings.append(f'RAW_HASH_COUNT_MISMATCH:{len(raw_hashes)}!=2*paired')
    if info['raw_hashes_unique'] != len(raw_hashes):
        findings.append('DUPLICATE_RAW_HASH_KEYS')
    bad_hash = 0
    missing_raw = 0
    wrong_pack_path = 0
    if verify_raw:
        for row in raw_hashes:
            raw_path = (RAW_ROOT / row['relative_path']).resolve()
            try:
                raw_path.relative_to((RAW_ROOT / pack).resolve())
            except ValueError:
                wrong_pack_path += 1
                continue
            if not raw_path.is_file():
                missing_raw += 1
                continue
            if sha256_file(raw_path) != row['sha256']:
                bad_hash += 1
        if wrong_pack_path:
            findings.append(f'RAW_HASH_PATH_OUTSIDE_PACK:{wrong_pack_path}')
        if missing_raw:
            findings.append(f'RAW_FILES_MISSING:{missing_raw}')
        if bad_hash:
            findings.append(f'RAW_SHA256_MISMATCH:{bad_hash}')
        info['raw_verified'] = len(raw_hashes) - bad_hash - missing_raw - wrong_pack_path

    # Recorded input hashes vs current files.
    current = {
        'source_manifest_sha256': sha256_file(manifest_path),
        'm13_loader_sha256': sha256_file(M13_SCRIPT),
        'm22_model_sha256': sha256_file(M22_MODULE),
    }
    for key, value in current.items():
        if summary.get(key) != value:
            findings.append(f'RECORDED_INPUT_HASH_STALE:{key}:recorded={summary.get(key)} current={value}')
    info['current_input_hashes_ok'] = all(summary.get(k) == v for k, v in current.items())
    info['findings'] = sorted(set(findings))
    return info


def audit_m23(verify_raw: bool) -> dict:
    d = ROOT / M23_DIR
    findings: list[str] = []
    info: dict = {'dir': M23_DIR}
    summary = load_json(d / 'summary.json')
    classes = pack_class_order('Pack_3')
    info['summary_bom'] = has_bom(d / 'summary.json')
    info['summary_keys'] = sorted(summary)
    hash_path = d / 'inputs_hashes.json'
    inputs = load_json(hash_path)
    raw_hashes = inputs['raw_source_files']
    info['raw_hash_rows'] = len(raw_hashes)
    info['raw_hashes_unique'] = len({(r['sample_id'], r['sensor_side']) for r in raw_hashes})
    info['raw_source_file_count'] = summary.get('raw_source_file_count')
    if len(raw_hashes) != summary.get('raw_source_file_count'):
        findings.append('RAW_HASH_COUNT_MISMATCH')
    if info['raw_hashes_unique'] != len(raw_hashes):
        findings.append('DUPLICATE_RAW_HASH_KEYS')
    # Recorded hashes vs current shared inputs.
    manifest_path = MANIFEST_DIR / 'Pack_3.csv'
    if sha256_file(manifest_path) != summary.get('manifest_sha256'):
        findings.append('MANIFEST_HASH_MISMATCH')
    if sha256_file(PT005_CONFIG) != summary.get('pt005_config_sha256'):
        findings.append('PT005_CONFIG_HASH_MISMATCH')
    if verify_raw:
        bad_hash = missing = 0
        for row in raw_hashes:
            raw_path = (RAW_ROOT / row['relative_path']).resolve()
            if not raw_path.is_file():
                missing += 1
                continue
            if sha256_file(raw_path) != row['sha256']:
                bad_hash += 1
        if missing:
            findings.append(f'RAW_FILES_MISSING:{missing}')
        if bad_hash:
            findings.append(f'RAW_SHA256_MISMATCH:{bad_hash}')
        info['raw_verified'] = len(raw_hashes) - bad_hash - missing

    # Checkpoints exist but their SHA-256 is not recorded in inputs_hashes.json.
    ckpts = sorted((d / 'research_checkpoints').glob('*.pt'))
    info['checkpoint_files'] = len(ckpts)
    info['checkpoint_hashes_recorded'] = any(
        'checkpoint' in str(key).lower() for key in inputs
    )
    if ckpts and not info['checkpoint_hashes_recorded']:
        findings.append('CHECKPOINT_SHA256_NOT_RECORDED')
    info['checkpoint_sha256'] = {p.name: sha256_file(p) for p in ckpts}

    pred_dir = d / 'predictions'
    pred_files = sorted(pred_dir.glob('*.csv'))
    info['prediction_files'] = len(pred_files)

    # Manifest test/train cohort.
    manifest_rows = list(csv.DictReader(manifest_path.open(encoding='utf-8-sig', newline='')))
    manifest_rows = [row for row in manifest_rows if row.get('primary_cv_eligible', '').strip().lower() == 'true']
    test_date = summary.get('test_date')
    manifest_test_ids = {row['sample_id'] for row in manifest_rows if row['measurement_date'] == test_date}
    info['manifest_test_ids'] = len(manifest_test_ids)
    info['paired_feature_ready'] = summary.get('paired_feature_ready_measurements')

    metrics = list(csv.DictReader((d / 'metrics.csv').open(encoding='utf-8-sig', newline='')))
    info['metric_rows'] = len(metrics)
    result_by_key = {(row['variant'], row['direction']): row for row in summary['results']}
    for path in pred_files:
        name = path.name
        if name.startswith('phase_residual_'):
            variant = 'Phase-Residual'
            rest = name.removeprefix('phase_residual_')
        else:
            variant = 'matched_PT005_control'
            rest = name.removeprefix('pt005_control_')
        direction, seed_part = rest.rsplit('_seed', 1)
        seed = int(seed_part.removesuffix('.csv'))
        payload = metrics_from_predictions(path, classes)
        if payload['missing_true_classes']:
            findings.append(f"MISSING_TRUE_CLASSES:{name}")
        row = result_by_key.get((variant, direction))
        if row is None:
            findings.append(f'PREDICTION_WITHOUT_RESULT:{variant}:{direction}')
            continue
        for field in ('balanced_accuracy', 'macro_f1', 'accuracy'):
            if not close(payload[field], float(row[field])):
                findings.append(f'SUMMARY_METRIC_MISMATCH:{variant}:{direction}:{field}')
        if payload['n'] != int(row['n_test']):
            findings.append(f'N_TEST_MISMATCH:{variant}:{direction}')
        if payload['n'] != len(manifest_test_ids):
            findings.append(f'TEST_COUNT_NOT_MANIFEST_DATE:{variant}:{direction}:{payload["n"]}!={len(manifest_test_ids)}')
        if set(payload['ids']) - manifest_test_ids:
            findings.append(f'PREDICTED_ID_NOT_IN_TEST_DATE:{variant}:{direction}')
        if set(payload['ids']) != manifest_test_ids and len(manifest_test_ids) == payload['n']:
            findings.append(f'TEST_ID_SET_MISMATCH:{variant}:{direction}')
        # Candidate/control parity is checked below after all payloads are grouped.
        preds_key = (direction, seed)
        if 'preds' not in info:
            info['preds'] = {}
        info['preds'].setdefault(preds_key, {})[variant] = payload

    # Results in summary must match metrics.csv rows.
    for row in metrics:
        key = (row['variant'], row['direction'])
        stored = result_by_key.get(key)
        if stored is None:
            findings.append(f'METRIC_ROW_WITHOUT_RESULT:{key}')
            continue
        for field in ('balanced_accuracy', 'macro_f1', 'accuracy'):
            if not close(float(row[field]), float(stored[field])):
                findings.append(f'SUMMARY_VS_METRICS_MISMATCH:{key}:{field}')

    for (direction, seed), variants in info.get('preds', {}).items():
        if set(variants) != {'Phase-Residual', 'matched_PT005_control'}:
            findings.append(f'MISSING_CONTROL_OR_CANDIDATE:{direction}:{seed}')
        else:
            a = variants['Phase-Residual']
            b = variants['matched_PT005_control']
            if a['ids'] != b['ids'] or a['true_labels'] != b['true_labels']:
                findings.append(f'CANDIDATE_CONTROL_COHORT_MISMATCH:{direction}:{seed}')

    # Split counts.
    if summary.get('train_count', 0) + summary.get('test_count', 0) != summary.get('paired_feature_ready_measurements'):
        findings.append('TRAIN_TEST_COUNT_MISMATCH')
    info['train_count'] = summary.get('train_count')
    info['test_count'] = summary.get('test_count')

    # No-overwrite and provenance controls are runner properties; record static checks separately.
    info['findings'] = sorted(set(findings))
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description='Read-only audit of W0091 M23/M24 artifacts.')
    parser.add_argument('--no-verify-raw', action='store_true', help='skip full SHA-256 verification of raw CSVs')
    parser.add_argument('--json-out', type=Path, default=None)
    args = parser.parse_args()
    os.chdir(ROOT)
    verify_raw = not args.no_verify_raw
    result = {'m24': {}, 'm23': {}, 'w0091_claims': {}}
    for pack, rel_dir in ARTIFACTS.items():
        info = audit_m24_pack(pack, rel_dir, verify_raw)
        result['m24'][pack] = info
        print(f"=== M24 {pack}: findings={len(info.get('findings', []))}")
        for finding in info.get('findings', []):
            print('  -', finding)
    info = audit_m23(verify_raw)
    info.pop('preds', None)
    result['m23'] = info
    print(f"=== M23: findings={len(info.get('findings', []))}")
    for finding in info.get('findings', []):
        print('  -', finding)

    # W0091 table claims vs artifact summaries.
    claims = {'equal_pack_mean_M13': 0.264771, 'equal_pack_mean_M22': 0.285208,
              'delta': 0.020437, 'pack3_M13': 0.300937, 'pack3_M22': 0.369682,
              'pack4_M13': 0.190543, 'pack4_M22': 0.182643,
              'm23_phase_residual_AB': 0.142857, 'm23_phase_residual_BA': 0.267060,
              'm23_pt005_AB': 0.281106, 'm23_pt005_BA': 0.173616}
    # Recompute means from artifacts directly.
    m13_means, m22_means = [], []
    for pack, rel_dir in ARTIFACTS.items():
        s = load_json(ROOT / rel_dir / 'summary.json')
        m13_means.append(s['results']['M13_pack_local_control']['mean_bacc'])
        m22_means.append(s['results']['M22_pack_local_humidity']['mean_bacc'])
    computed = {
        'equal_pack_mean_M13': sum(m13_means) / 4,
        'equal_pack_mean_M22': sum(m22_means) / 4,
        'delta': sum(m22_means) / 4 - sum(m13_means) / 4,
    }
    for pack in ('Pack_3', 'Pack_4'):
        s = load_json(ROOT / ARTIFACTS[pack] / 'summary.json')
        pack_tag = pack.replace('_', '').lower()
        computed[f'{pack_tag}_M13'] = s['results']['M13_pack_local_control']['mean_bacc']
        computed[f'{pack_tag}_M22'] = s['results']['M22_pack_local_humidity']['mean_bacc']
    m23 = result['m23']
    m23_summary = load_json(ROOT / M23_DIR / 'summary.json')
    for row in m23_summary['results']:
        tag = 'phase_residual' if row['variant'] == 'Phase-Residual' else 'pt005'
        computed[f"m23_{tag}_{'AB' if row['direction'] == 'A_to_B' else 'BA'}"] = row['balanced_accuracy']
    for key, expected in claims.items():
        if key in computed:
            if not close(computed[key], expected, tol=1e-6):
                result['w0091_claims'][key] = {'claimed': expected, 'computed': computed[key], 'match': False}
            else:
                result['w0091_claims'][key] = {'claimed': expected, 'computed': computed[key], 'match': True}
    print('=== W0091 table claims:', json.dumps(result['w0091_claims'], ensure_ascii=False))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
        print('wrote', args.json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
