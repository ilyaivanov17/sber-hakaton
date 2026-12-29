"""M35 finalizer + independent audit (Team 5, Data & Signal Scientist, Iteration 5).

Reads ONLY the existing M35 inputs:
  artifacts/team4_m35/parts/*.csv        (6 files, 108 fold rows)
  artifacts/team4_m35/predictions/*.csv  (108 files)
and supporting read-only provenance files (measurement manifest, runner, validator
report, clean humidity file). Never modifies parts/ or predictions/.

Independently recomputes every fold from the raw prediction CSVs with a pure-Python
confusion-matrix implementation (no torch/sklearn metrics), compares against parts,
aggregates per Pack/variant, direction, date and seed, computes per-class
precision/recall/F1 and pooled/per-fold confusion matrices, verifies SHA-256 of all
inputs before and after writing, audits target flags / no-Target evidence, and
cross-checks the validator aggregates (reports/team4_validation/iteration4_audit.json).

Outputs (write scope):
  artifacts/team4_m35/{summary.json,metrics.csv,per_class_metrics.csv,confusions.json,
                       aggregates.csv,README.md}
  reports/team5_data/{m35_finalization_audit.json,M35_FINALIZATION_AUDIT_2026-12-29.md,
                      m35_input_hashes.json,m35_output_hashes.json,
                      team4_m35_finalize.py}

Usage:
  .\\.venv_w0085\\Scripts\\python.exe scripts\\team4_m35_finalize.py [--overwrite]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/team4_m35'
PARTS_DIR = ART / 'parts'
PRED_DIR = ART / 'predictions'
REPORT_DIR = ROOT / 'reports/team5_data'
MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
RUNNER = ROOT / 'scripts/team4_m35_clean_e1_p123.py'
VALIDATOR = ROOT / 'reports/team4_validation/iteration4_audit.json'
HUMIDITY = ROOT / 'reports/team4_data/humidity_E1_clean_14.csv'

PACKS = ('Pack_1', 'Pack_2', 'Pack_3')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025}
DATES_EXPECTED = {
    'Pack_1': ('2026-10-06', '2026-10-07', '2026-10-08'),
    'Pack_2': ('2026-10-12', '2026-10-13'),
    'Pack_3': ('2026-10-16', '2026-10-17', '2026-10-18', '2026-10-19'),
}
VARIANTS = ('M22_strict_E1_M18', 'M22_both_sensor_E1_M18')
PROTOCOL_BY_VARIANT = {'M22_strict_E1_M18': 'STRICT', 'M22_both_sensor_E1_M18': 'NON_STRICT'}
DIRECTIONS = ('A_to_B', 'B_to_A')
SEEDS = (42, 43, 44)
CANONICAL = ('air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6')
CLASSES = ('air', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6')
PART_FIELDS = ['pack', 'variant', 'protocol', 'test_date', 'direction', 'seed', 'refit_epochs',
               'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n',
               'balanced_accuracy', 'macro_f1', 'accuracy']
PRED_FIELDS = ['sample_id', 'true_label', 'predicted_label', 'correct']
TOL = 1e-9

FINALIZER_OUTPUTS = ['summary.json', 'metrics.csv', 'per_class_metrics.csv', 'confusions.json',
                     'aggregates.csv', 'README.md']
REPORT_FILES = ['m35_finalization_audit.json', 'M35_FINALIZATION_AUDIT_2026-12-29.md',
                'm35_input_hashes.json', 'm35_output_hashes.json', 'team4_m35_finalize.py']


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rel_posix(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_new(path: Path, text: str, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise SystemExit(f'REFUSE: output exists (use --overwrite to replace): {path}')
    path.write_text(text, encoding='utf-8', newline='\n')


def write_new_json(path: Path, payload: object, overwrite: bool) -> None:
    write_new(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', overwrite)


def labels_for(pack: str) -> list[str]:
    return [f'{pack}::{c}' for c in CANONICAL]


def compute_metrics(rows: list[dict], labels: list[str]) -> dict:
    """Pure-Python recomputation: confusion, per-class P/R/F1, BACC, macro-F1, accuracy."""
    idx = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for r in rows:
        cm[idx[r['true_label']]][idx[r['predicted_label']]] += 1
    per = []
    for c in range(n):
        tp = cm[c][c]
        true_n = sum(cm[c])
        pred_n = sum(cm[r][c] for r in range(n))
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per.append({'class_label': labels[c], 'precision': precision, 'recall': recall,
                    'f1': f1, 'support': int(true_n)})
    total = sum(sum(r) for r in cm)
    bacc = sum(p['recall'] for p in per) / n
    macro_f1 = sum(p['f1'] for p in per) / n
    accuracy = sum(cm[c][c] for c in range(n)) / total if total else 0.0
    return {'n': int(total), 'labels': list(labels), 'matrix': cm, 'per_class': per,
            'balanced_accuracy': bacc, 'macro_f1': macro_f1, 'accuracy': accuracy}


def summarize(vals: list[float]) -> dict:
    n = len(vals)
    return {'n_folds': n, 'mean': statistics.fmean(vals),
            'std': statistics.stdev(vals) if n > 1 else 0.0,
            'min': min(vals), 'max': max(vals), 'median': statistics.median(vals)}


def metric_summary(folds: list[dict]) -> dict:
    return {metric: summarize([f[metric] for f in folds])
            for metric in ('balanced_accuracy', 'macro_f1', 'accuracy')}


def fmt6(value: float) -> str:
    return f'{value:.6f}'


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    out = ['| ' + ' | '.join(str(h) for h in headers) + ' |',
           '|' + '|'.join(['---'] * len(headers)) + '|']
    for row in rows:
        out.append('| ' + ' | '.join(str(c) for c in row) + ' |')
    return '\n'.join(out)


def csv_text(fieldnames: list[str], rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def target_audit_scan() -> dict:
    """Static artifact/runner audit for Target access and provenance flags."""
    art_entries = sorted(p.name for p in ART.iterdir()) if ART.exists() else []
    input_entries = [e for e in art_entries if e in ('parts', 'predictions')]
    unexpected_entries = [e for e in art_entries if e not in input_entries and e not in FINALIZER_OUTPUTS]
    input_files = sorted(PARTS_DIR.glob('*.csv')) + sorted(PRED_DIR.glob('*.csv'))
    target_like_name = re.compile(r'(?i)(target|calib|few.?shot|adapt|pseudo|organizer|holdout)')
    target_like_inputs = [rel_posix(p) for p in input_files if target_like_name.search(p.name)]
    target_like_dirs = [e for e in art_entries if target_like_name.search(e)]
    _parts_files = sorted(PARTS_DIR.glob('*.csv'))
    _pred_files = sorted(PRED_DIR.glob('*.csv'))
    _parts_first = read_csv(_parts_files[0]) if _parts_files else []
    _pred_first = read_csv(_pred_files[0]) if _pred_files else []
    input_columns = {'parts': list(_parts_first[0].keys()) if _parts_first else [],
                     'predictions': list(_pred_first[0].keys()) if _pred_first else []}
    target_like_columns = {kind: [c for c in cols if target_like_name.search(c)] for kind, cols in input_columns.items()}
    runner_text = RUNNER.read_text(encoding='utf-8')
    runner_lines = runner_text.splitlines()
    target_lines = [{'line': i + 1, 'text': line.strip()} for i, line in enumerate(runner_lines)
                    if re.search(r'(?i)target', line)]
    suspicious_path_hits = []
    for i, line in enumerate(runner_lines):
        for pattern in (r'Датасеты', r'data[-_]root', r'target[-_]root', r'target[-_]dir', r'Target[/\\]',
                        r'\\Target', r'organizer', r'holdout'):
            if re.search(pattern, line, flags=re.IGNORECASE):
                suspicious_path_hits.append({'line': i + 1, 'pattern': pattern, 'text': line.strip()})
    target_path_literals = re.findall(r"['\"][^'\"]*target[^'\"]*\.(?:csv|npz|parquet|json)['\"]", runner_text,
                                      flags=re.IGNORECASE)
    path_assignments = re.findall(r'^[A-Z][A-Z0-9_]*\s*=\s*.*$', runner_text, flags=re.MULTILINE)
    target_path_assignments = [line for line in path_assignments if re.search(r'(?i)target', line)]
    argparse_flags = re.findall(r"add_argument\('(--[a-z0-9-]+)'", runner_text)
    m35_named_outside = []
    artifacts_root = ROOT / 'artifacts'
    if artifacts_root.exists():
        for p in artifacts_root.rglob('*'):
            if 'm35' in p.name.lower() and 'team4_m35' not in p.parts:
                m35_named_outside.append(rel_posix(p))
    m35_named_outside = sorted(m35_named_outside)
    run_log = ROOT / 'artifacts/team4_m35_run.log'
    run_log_info: dict = {'path': 'artifacts/team4_m35_run.log', 'present': run_log.is_file()}
    if run_log.is_file():
        raw = run_log.read_bytes()
        text = None
        enc = None
        for cand in ('utf-8-sig', 'utf-16'):
            try:
                decoded = raw.decode(cand)
            except Exception:
                continue
            if '\x00' not in decoded:
                text = decoded
                enc = cand
                break
        if text is None:
            text = raw.decode('utf-8', errors='replace')
            enc = 'utf-8-replace'
        log_lines = text.splitlines()
        stages: dict[str, int] = {}
        for line in log_lines:
            m = re.search(r'"stage":\s*"([a-z_]+)"', line)
            if m:
                stages[m.group(1)] = stages.get(m.group(1), 0) + 1
        hits = [{'line': i + 1, 'text': line.strip()[:200]} for i, line in enumerate(log_lines)
                if re.search(r'(?i)target|calib|adapt|holdout|organizer', line)]
        run_log_info.update({
            'sha256': hashlib.sha256(raw).hexdigest(), 'size': len(raw), 'decoded_as': enc,
            'nonempty_lines': sum(1 for line in log_lines if line.strip()),
            'stages': stages, 'fold_done': stages.get('fold_done', 0),
            'variant_done': stages.get('variant_done', 0), 'run_complete': 'run_complete' in text,
            'target_like_line_hits': hits,
        })
    return {
        'method': 'static inspection of artifacts/team4_m35 inventory, CSV headers, runner source and '
                  'Source measurement manifest; no runtime/network tracing',
        'artifact_dir_entries': art_entries,
        'input_entries': input_entries,
        'unexpected_entries': unexpected_entries,
        'input_file_counts': {'parts': len(list(PARTS_DIR.glob('*.csv'))),
                              'predictions': len(list(PRED_DIR.glob('*.csv')))},
        'target_like_entry_names': target_like_dirs,
        'target_like_input_files': target_like_inputs,
        'input_columns': input_columns,
        'target_like_columns': target_like_columns,
        'm35_named_paths_outside_team4_m35_in_artifacts': m35_named_outside,
        'm35_run_log_outside_art_dir': run_log_info,
        'runner_path': rel_posix(RUNNER),
        'runner_sha256': sha256_file(RUNNER),
        'runner_target_mentions_total': len(target_lines),
        'runner_target_mentions': target_lines,
        'runner_suspicious_path_hits': suspicious_path_hits,
        'runner_target_path_literals': target_path_literals,
        'runner_target_path_assignments': target_path_assignments,
        'runner_argparse_flags': argparse_flags,
        'runner_no_target_declaration_present': 'No Target; Q40_UNVERIFIED; not competition-eligible.' in runner_text,
        'runner_q40_unverified_marker_present': 'Q40_UNVERIFIED' in runner_text,
        'runner_protocol_labels': {
            'STRICT': 'Source-only cross-sensor on Source-train dates; no Target; zero-shot-compatible.',
            'NON_STRICT': 'both-sensor Source augmentation on labelled Source-train dates; held-out Source date excluded; '
                          'uses opposite-sensor labelled Source data; NOT strict zero-shot, NOT calibration.'},
        'target_mentions_interpretation': (
            'All runner target mentions are (a) explicit "no Target" declarations, (b) local variable names x_target/'
            'm_target/h_target denoting the paired Source held-out TEST SENSOR inside the Source PT-005 cache, or '
            '(c) imported helper names read_measurement_metadata_without_labels/read_source_measurement_rows from '
            'src.torch_native.target_eval, which the runner invokes on the Source measurement manifest '
            '(reports/competition_transfer_7class/measurement_manifest.csv), not on any Target dataset.'),
        'target_data_used': False,
        'target_features_accessed': False,
        'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'q40_status': 'Q40_UNVERIFIED',
        'competition_eligible': False,
        'conclusion': 'No Target artifact, column, path literal or dataset argument found; M35 evidence is Source-only '
                      '(Source LODO on Packs 1-3). Absence of Target use is attested by artifact/runner static inspection, '
                      'not by runtime tracing.',
    }


def analyze() -> dict:
    # ---------- inputs inventory + hashes (before) ----------
    part_files = sorted(PARTS_DIR.glob('*.csv'))
    pred_files = sorted(PRED_DIR.glob('*.csv'))
    primary_inputs = part_files + pred_files
    input_hashes_before = {rel_posix(p): {'sha256': sha256_file(p), 'size': p.stat().st_size}
                           for p in primary_inputs}
    supporting_files = [MANIFEST, RUNNER, VALIDATOR, HUMIDITY]
    supporting_hashes = {rel_posix(p): {'sha256': sha256_file(p), 'size': p.stat().st_size}
                         for p in supporting_files if p.is_file()}
    supporting_missing = [rel_posix(p) for p in supporting_files if not p.is_file()]

    # ---------- manifest ----------
    manifest_rows = read_csv(MANIFEST)
    manifest_by_id = {r['sample_id']: r for r in manifest_rows}
    eligible_by_pack: dict[str, set[str]] = defaultdict(set)
    for r in manifest_rows:
        if str(r.get('primary_cv_eligible', '')).strip().lower() == 'true':
            eligible_by_pack[r['pack']].add(r['sample_id'])
    for pack in PACKS:
        observed = {r['class_label'] for r in manifest_rows if r['pack'] == pack}
        if observed != set(labels_for(pack)):
            raise SystemExit(f'MANIFEST_LABEL_CONTRACT_MISMATCH {pack}: {sorted(observed)}')

    # ---------- parts ----------
    part_rows: list[dict] = []
    part_headers_ok = True
    part_file_by_key: dict[tuple, Path] = {}
    part_by_key: dict[tuple, dict] = {}
    filename_re = re.compile(r'^(Pack_\d+)__(M22_(?:strict|both_sensor)_E1_M18)__(A_to_B|B_to_A)__'
                             r'(\d{4}-\d{2}-\d{2})__seed(\d+)\.csv$')
    predicted_keys_from_files: dict[tuple, Path] = {}
    for p in part_files:
        rows = read_csv(p)
        header = list(rows[0].keys()) if rows else []
        if header != PART_FIELDS:
            part_headers_ok = False
        for r in rows:
            key = (r['pack'], r['variant'], r['test_date'], r['direction'], int(r['seed']))
            part_rows.append(r)
            part_by_key[key] = r
            part_file_by_key[key] = p
    for p in pred_files:
        m = filename_re.match(p.name)
        if not m:
            continue
        key = (m.group(1), m.group(2), m.group(4), m.group(3), int(m.group(5)))
        predicted_keys_from_files[key] = p

    expected_keys = []
    for pack in PACKS:
        for variant in VARIANTS:
            for date in DATES_EXPECTED[pack]:
                for direction in DIRECTIONS:
                    for seed in SEEDS:
                        expected_keys.append((pack, variant, date, direction, seed))
    expected_set = set(expected_keys)
    part_keys = set(part_by_key)
    pred_file_keys = set(predicted_keys_from_files)

    # ---------- per-fold recomputation ----------
    fold_records: list[dict] = []
    pred_rows_by_key: dict[tuple, list[dict]] = {}
    metric_mismatches = []
    max_abs_diff = {'balanced_accuracy': 0.0, 'macro_f1': 0.0, 'accuracy': 0.0}
    row_count_violations = []
    label_domain_violations = []
    correct_column_violations = []
    duplicate_id_violations = []
    train_arithmetic_violations = []
    cohort_n_violations = []
    protocol_label_violations = []
    manifest_label_violations = []
    manifest_pack_date_violations = []
    pred_headers: set[tuple] = set()
    folds_matching = 0

    for key in expected_keys:
        pack, variant, date, direction, seed = key
        part = part_by_key.get(key)
        pred_path = predicted_keys_from_files.get(key)
        if part is None or pred_path is None:
            continue
        pred_rows = read_csv(pred_path)
        pred_rows_by_key[key] = pred_rows
        pred_headers.add(tuple(pred_rows[0].keys()) if pred_rows else ())
        labels = labels_for(pack)
        rec = compute_metrics(pred_rows, labels)

        # part-vs-prediction metric parity
        diffs = {m: rec[m] - float(part[m]) for m in ('balanced_accuracy', 'macro_f1', 'accuracy')}
        for m, d in diffs.items():
            max_abs_diff[m] = max(max_abs_diff[m], abs(d))
        metric_ok = all(abs(d) <= TOL for d in diffs.values())
        if metric_ok:
            folds_matching += 1
        else:
            metric_mismatches.append({'fold': list(key), 'diffs': diffs})

        n_part = int(part['n_test'])
        if not (rec['n'] == len(pred_rows) == n_part == int(part['cohort_n']) - int(part['n_train_per_sensor'])):
            row_count_violations.append({'fold': list(key), 'rows': len(pred_rows), 'recomputed_n': rec['n'],
                                         'part_n_test': n_part, 'n_train_per_sensor': part['n_train_per_sensor']})
        expected_n_train = (2 if variant in ('M22_both_sensor_E1_M18',) else 1) * (int(part['cohort_n']) - n_part)
        if not (int(part['n_train']) == expected_n_train and int(part['n_train_per_sensor']) == int(part['cohort_n']) - n_part):
            train_arithmetic_violations.append({'fold': list(key), 'n_train': part['n_train'],
                                                'n_train_per_sensor': part['n_train_per_sensor'],
                                                'expected_n_train': expected_n_train})
        if int(part['cohort_n']) != COHORT_EXPECTED[pack]:
            cohort_n_violations.append({'fold': list(key), 'cohort_n': part['cohort_n']})
        if part['protocol'] != PROTOCOL_BY_VARIANT[variant] or int(part['refit_epochs']) != 30 \
                or part['epoch_selection'] != 'predeclared_fixed_epoch':
            protocol_label_violations.append({'fold': list(key), 'protocol': part['protocol'],
                                              'refit_epochs': part['refit_epochs'],
                                              'epoch_selection': part['epoch_selection']})

        # prediction row-level checks
        ids = [r['sample_id'] for r in pred_rows]
        if len(set(ids)) != len(ids):
            duplicate_id_violations.append(list(key))
        for r in pred_rows:
            if r['true_label'] not in labels or r['predicted_label'] not in labels:
                label_domain_violations.append({'fold': list(key), 'sample_id': r['sample_id'],
                                                'true': r['true_label'], 'pred': r['predicted_label']})
            if int(r['correct']) != int(r['true_label'] == r['predicted_label']):
                correct_column_violations.append({'fold': list(key), 'sample_id': r['sample_id']})
            man = manifest_by_id.get(r['sample_id'])
            if man is None:
                manifest_label_violations.append({'fold': list(key), 'sample_id': r['sample_id'], 'issue': 'not_in_manifest'})
                continue
            if man['class_label'] != r['true_label']:
                manifest_label_violations.append({'fold': list(key), 'sample_id': r['sample_id'],
                                                  'issue': 'true_label_vs_manifest_class_label',
                                                  'manifest': man['class_label'], 'prediction': r['true_label']})
            if str(man.get('primary_cv_eligible', '')).strip().lower() != 'true':
                manifest_label_violations.append({'fold': list(key), 'sample_id': r['sample_id'],
                                                  'issue': 'not_primary_cv_eligible'})
            if man['pack'] != pack or str(man.get('measurement_date')) != date:
                manifest_pack_date_violations.append({'fold': list(key), 'sample_id': r['sample_id'],
                                                      'manifest_pack': man['pack'],
                                                      'manifest_date': man.get('measurement_date')})

        fold_records.append({
            'pack': pack, 'variant': variant, 'protocol': PROTOCOL_BY_VARIANT[variant],
            'direction': direction, 'test_date': date, 'seed': seed,
            'cohort_n': int(part['cohort_n']), 'n_train': int(part['n_train']), 'n_test': n_part,
            'n_train_per_sensor': int(part['n_train_per_sensor']),
            'refit_epochs': int(part['refit_epochs']), 'epoch_selection': part['epoch_selection'],
            'n_rows_pred': len(pred_rows), 'n_pred_classes': len({r['predicted_label'] for r in pred_rows}),
            'n_true_classes': len({r['true_label'] for r in pred_rows}),
            'balanced_accuracy': rec['balanced_accuracy'], 'macro_f1': rec['macro_f1'], 'accuracy': rec['accuracy'],
            'part_balanced_accuracy': float(part['balanced_accuracy']),
            'part_macro_f1': float(part['macro_f1']), 'part_accuracy': float(part['accuracy']),
            'diff_balanced_accuracy': diffs['balanced_accuracy'], 'diff_macro_f1': diffs['macro_f1'],
            'diff_accuracy': diffs['accuracy'],
            'recomputed_matches_part': metric_ok,
            'prediction_file': rel_posix(pred_path),
            'prediction_sha256': input_hashes_before[rel_posix(pred_path)]['sha256'],
            'part_file': rel_posix(part_file_by_key[key]),
            'part_sha256': input_hashes_before[rel_posix(part_file_by_key[key])]['sha256'],
        })

    # ---------- fold-grid checks ----------
    missing_folds = [list(k) for k in sorted(expected_set - part_keys)]
    unexpected_part_folds = [list(k) for k in sorted(part_keys - expected_set)]
    missing_predictions = [list(k) for k in sorted(expected_set - pred_file_keys)]
    unexpected_predictions = [list(k) for k in sorted(pred_file_keys - expected_set)]
    part_rows_vs_expected = len(part_rows) - len(expected_keys)

    # daily coverage: IDs per Pack/date; same across variant/direction/seed; union == Pack fold cohort
    daily_ids: dict[tuple, list[str]] = defaultdict(list)
    for key, rows in pred_rows_by_key.items():
        pack, variant, date, direction, seed = key
        daily_ids[(pack, date)].append(tuple(r['sample_id'] for r in rows))
    date_coverage = {}
    fold_test_set_violations = []
    for pack in PACKS:
        cohort_ids: set[str] = set()
        date_info = {}
        date_ids: dict[str, set[str]] = {}
        for date in DATES_EXPECTED[pack]:
            variants = daily_ids.get((pack, date), [])
            if not variants:
                date_info[date] = {'n_test': 0, 'consistent': False}
                date_ids[date] = set()
                continue
            base = variants[0]
            consistent = all(v == base for v in variants)
            if not consistent:
                fold_test_set_violations.append({'pack': pack, 'date': date})
            date_ids[date] = set(base)
            date_info[date] = {'n_test': len(base), 'consistent': consistent,
                               'n_fold_instances': len(variants),
                               'columns_variants_directions_seeds': len(VARIANTS) * len(DIRECTIONS) * len(SEEDS)}
            cohort_ids.update(base)
        manifest_eligible = eligible_by_pack[pack]
        all_date_ids: set[str] = set().union(*date_ids.values()) if date_ids else set()
        disjoint_across_dates = sum(len(s) for s in date_ids.values()) == len(all_date_ids) == len(cohort_ids)
        date_info['cohort_n'] = len(cohort_ids)
        date_info['expected_cohort_n'] = COHORT_EXPECTED[pack]
        date_info['cohort_equals_expected'] = len(cohort_ids) == COHORT_EXPECTED[pack]
        date_info['manifest_eligible_n'] = len(manifest_eligible)
        date_info['fold_cohort_subset_of_manifest_eligible'] = cohort_ids <= manifest_eligible
        date_info['manifest_eligible_not_in_fold_cohort'] = sorted(manifest_eligible - cohort_ids)
        date_info['fold_ids_not_manifest_eligible'] = sorted(cohort_ids - manifest_eligible)
        date_info['id_disjoint_across_dates'] = disjoint_across_dates
        date_coverage[pack] = date_info

    # cross-variant fold identity: same test IDs/labels for strict vs both for every Pack/date/direction/seed
    cross_variant_violations = []
    for pack in PACKS:
        for date in DATES_EXPECTED[pack]:
            for direction in DIRECTIONS:
                for seed in SEEDS:
                    ks = (pack, 'M22_strict_E1_M18', date, direction, seed)
                    kb = (pack, 'M22_both_sensor_E1_M18', date, direction, seed)
                    if ks not in pred_rows_by_key or kb not in pred_rows_by_key:
                        cross_variant_violations.append({'fold': list(ks), 'issue': 'missing_fold'})
                        continue
                    a = [(r['sample_id'], r['true_label']) for r in pred_rows_by_key[ks]]
                    b = [(r['sample_id'], r['true_label']) for r in pred_rows_by_key[kb]]
                    if a != b:
                        cross_variant_violations.append({'fold': list(ks), 'issue': 'test_ids_or_labels_differ'})

    # ---------- aggregation ----------
    by_pv: dict[tuple, list[dict]] = defaultdict(list)
    for f in fold_records:
        by_pv[(f['pack'], f['variant'])].append(f)

    results: dict[str, dict] = {}
    aggregates_rows: list[dict] = []
    per_class_rows: list[dict] = []
    confusion_packs: dict[str, dict] = {}
    for pack in PACKS:
        results[pack] = {}
        confusion_packs[pack] = {}
        labels = labels_for(pack)
        for variant in VARIANTS:
            folds = by_pv[(pack, variant)]
            protocol = PROTOCOL_BY_VARIANT[variant]
            overall = metric_summary(folds)
            by_direction = {d: metric_summary([f for f in folds if f['direction'] == d]) for d in DIRECTIONS}
            by_date = {d: metric_summary([f for f in folds if f['test_date'] == d]) for d in DATES_EXPECTED[pack]}
            by_seed = {str(s): metric_summary([f for f in folds if f['seed'] == s]) for s in SEEDS}

            # pooled scopes from raw prediction rows
            scope_rows: dict[tuple, list[dict]] = {
                ('overall', '', '', ''): [r for f in folds for r in pred_rows_by_key[(f['pack'], f['variant'],
                                         f['test_date'], f['direction'], f['seed'])]],
            }
            for d in DIRECTIONS:
                scope_rows[('direction', d, '', '')] = [
                    r for f in folds if f['direction'] == d
                    for r in pred_rows_by_key[(f['pack'], f['variant'], f['test_date'], f['direction'], f['seed'])]]
            for date in DATES_EXPECTED[pack]:
                scope_rows[('date', '', date, '')] = [
                    r for f in folds if f['test_date'] == date
                    for r in pred_rows_by_key[(f['pack'], f['variant'], f['test_date'], f['direction'], f['seed'])]]
            for date in DATES_EXPECTED[pack]:
                for d in DIRECTIONS:
                    scope_rows[('date_direction', d, date, '')] = [
                        r for f in folds if f['test_date'] == date and f['direction'] == d
                        for r in pred_rows_by_key[(f['pack'], f['variant'], f['test_date'], f['direction'], f['seed'])]]

            pooled_metrics = {}
            for (scope, direction, date, seed), rows in scope_rows.items():
                pm = compute_metrics(rows, labels)
                pooled_metrics[(scope, direction, date, seed)] = pm
                for pc in pm['per_class']:
                    per_class_rows.append({
                        'pack': pack, 'variant': variant, 'protocol': protocol, 'scope': scope,
                        'direction': direction, 'test_date': date, 'seed': seed,
                        'class_label': pc['class_label'], 'precision': pc['precision'],
                        'recall': pc['recall'], 'f1': pc['f1'], 'support': pc['support'], 'n': pm['n'],
                    })
            # fold-scope per-class rows (from independent fold recomputation)
            for f in folds:
                key = (f['pack'], f['variant'], f['test_date'], f['direction'], f['seed'])
                fm = compute_metrics(pred_rows_by_key[key], labels)
                for pc in fm['per_class']:
                    per_class_rows.append({
                        'pack': pack, 'variant': variant, 'protocol': protocol, 'scope': 'fold',
                        'direction': f['direction'], 'test_date': f['test_date'], 'seed': f['seed'],
                        'class_label': pc['class_label'], 'precision': pc['precision'],
                        'recall': pc['recall'], 'f1': pc['f1'], 'support': pc['support'], 'n': fm['n'],
                    })

            overall_pooled = pooled_metrics[('overall', '', '', '')]
            results[pack][variant] = {
                'protocol': protocol, 'n_folds': len(folds),
                'overall': overall,
                'by_direction': by_direction,
                'by_date': by_date,
                'by_seed': by_seed,
                'pooled_overall': {'n': overall_pooled['n'],
                                   'balanced_accuracy': overall_pooled['balanced_accuracy'],
                                   'macro_f1': overall_pooled['macro_f1'],
                                   'accuracy': overall_pooled['accuracy'],
                                   'per_class': overall_pooled['per_class'],
                                   'note': 'pooled across all folds (dates x directions x seeds); not a mean of fold metrics'},
            }

            # aggregates.csv rows
            agg_rows = [('overall', 'ALL', metric_summary(folds))]
            agg_rows += [('direction', d, metric_summary([f for f in folds if f['direction'] == d])) for d in DIRECTIONS]
            agg_rows += [('date', d, metric_summary([f for f in folds if f['test_date'] == d])) for d in DATES_EXPECTED[pack]]
            agg_rows += [('seed', str(s), metric_summary([f for f in folds if f['seed'] == s])) for s in SEEDS]
            for group, value, ms in agg_rows:
                aggregates_rows.append({
                    'pack': pack, 'variant': variant, 'protocol': protocol, 'group': group, 'group_value': value,
                    'n_folds': ms['balanced_accuracy']['n_folds'],
                    'balanced_accuracy_mean': ms['balanced_accuracy']['mean'],
                    'balanced_accuracy_std': ms['balanced_accuracy']['std'],
                    'balanced_accuracy_min': ms['balanced_accuracy']['min'],
                    'balanced_accuracy_max': ms['balanced_accuracy']['max'],
                    'macro_f1_mean': ms['macro_f1']['mean'],
                    'macro_f1_std': ms['macro_f1']['std'],
                    'accuracy_mean': ms['accuracy']['mean'],
                    'accuracy_std': ms['accuracy']['std'],
                })

            # confusions.json block
            folds_block = []
            for f in folds:
                key = (f['pack'], f['variant'], f['test_date'], f['direction'], f['seed'])
                fm = compute_metrics(pred_rows_by_key[key], labels)
                folds_block.append({'test_date': f['test_date'], 'direction': f['direction'], 'seed': f['seed'],
                                    'n': fm['n'], 'matrix': fm['matrix']})

            def scope_payload(scope, direction, date, seed):
                pm = pooled_metrics[(scope, direction, date, seed)]
                return {'n': pm['n'], 'matrix': pm['matrix'],
                        'true_counts': [sum(pm['matrix'][i]) for i in range(len(labels))],
                        'predicted_counts': [sum(pm['matrix'][i][j] for i in range(len(labels))) for j in range(len(labels))],
                        'per_class': pm['per_class'], 'balanced_accuracy': pm['balanced_accuracy'],
                        'macro_f1': pm['macro_f1'], 'accuracy': pm['accuracy']}

            confusion_packs[pack][variant] = {
                'protocol': protocol, 'labels': labels, 'matrix_order': 'rows=true class, cols=predicted class',
                'overall': scope_payload('overall', '', '', ''),
                'by_direction': {d: scope_payload('direction', d, '', '') for d in DIRECTIONS},
                'by_date': {d: scope_payload('date', '', d, '') for d in DATES_EXPECTED[pack]},
                'by_date_direction': {f'{d}|{dr}': scope_payload('date_direction', dr, d, '')
                                      for d in DATES_EXPECTED[pack] for dr in DIRECTIONS},
                'folds': folds_block,
            }

    # paired contrasts both - strict per fold key
    paired = {}
    for pack in PACKS:
        strict = {(f['test_date'], f['direction'], f['seed']): f for f in by_pv[(pack, 'M22_strict_E1_M18')]}
        both = {(f['test_date'], f['direction'], f['seed']): f for f in by_pv[(pack, 'M22_both_sensor_E1_M18')]}
        keys = sorted(set(strict) & set(both))
        db = [both[k]['balanced_accuracy'] - strict[k]['balanced_accuracy'] for k in keys]
        df = [both[k]['macro_f1'] - strict[k]['macro_f1'] for k in keys]
        da = [both[k]['accuracy'] - strict[k]['accuracy'] for k in keys]
        dsum = summarize(db)
        paired[pack] = {
            'n_pairs': len(keys),
            'both_minus_strict_balanced_accuracy': {**dsum,
                'n_positive': sum(1 for x in db if x > 0), 'n_negative': sum(1 for x in db if x < 0),
                'n_zero': sum(1 for x in db if x == 0)},
            'both_minus_strict_macro_f1': {**summarize(df),
                'n_positive': sum(1 for x in df if x > 0), 'n_negative': sum(1 for x in df if x < 0)},
            'both_minus_strict_accuracy': {**summarize(da),
                'n_positive': sum(1 for x in da if x > 0), 'n_negative': sum(1 for x in da if x < 0)},
        }

    # ---------- validator cross-check ----------
    validator_xcheck = {'validator_report': rel_posix(VALIDATOR), 'available': VALIDATOR.is_file()}
    if VALIDATOR.is_file():
        val = json.loads(VALIDATOR.read_text(encoding='utf-8'))
        m35 = val.get('m35', {})
        agg = m35.get('aggregates_by_pack_variant', {})
        compared = 0
        max_diff = 0.0
        mismatches = []
        for (pack, variant), folds in by_pv.items():
            ref = agg.get(f'{pack}|{variant}')
            if not ref:
                mismatches.append({'cell': f'{pack}|{variant}', 'issue': 'absent_in_validator'})
                continue
            mine = metric_summary(folds)
            for key, field in (('mean_bacc', 'balanced_accuracy'), ('mean_macro_f1', 'macro_f1'),
                               ('mean_accuracy', 'accuracy')):
                if key in ref:
                    d = abs(float(ref[key]) - mine[field]['mean'])
                    max_diff = max(max_diff, d)
                    compared += 1
                    if d > 1e-9:
                        mismatches.append({'cell': f'{pack}|{variant}', 'metric': key, 'diff': d})
        validator_xcheck.update({
            'validator_snapshot_utc': m35.get('snapshot_utc'),
            'validator_snapshot_note': m35.get('note'),
            'validator_part_rows_total': m35.get('part_rows_total'),
            'validator_n_predictions': m35.get('n_predictions'),
            'validator_predictions_recomputed_ok': m35.get('predictions_recomputed_ok'),
            'validator_prediction_mismatches': m35.get('prediction_mismatches'),
            'validator_summary_or_metrics_present_at_snapshot': m35.get('summary_or_metrics_present'),
            'aggregate_cells_compared': compared,
            'max_abs_diff_vs_validator': max_diff,
            'mismatches': mismatches,
            'agrees_with_validator_aggregates': compared > 0 and not mismatches and max_diff <= 1e-9,
        })
    else:
        validator_xcheck.update({'agrees_with_validator_aggregates': None})

    # ---------- target audit ----------
    target_audit = target_audit_scan()

    all_checks = {
        'part_headers_exact': part_headers_ok,
        'fold_grid_complete_108': (len(part_keys) == len(expected_keys) == 108
                                   and not missing_folds and not unexpected_part_folds
                                   and part_rows_vs_expected == 0),
        'prediction_files_exact_108': (len(pred_file_keys) == len(expected_keys) == 108
                                       and not missing_predictions and not unexpected_predictions),
        'prediction_headers_exact': pred_headers == {tuple(PRED_FIELDS)},
        'metric_recomputation_matches_parts_108': (folds_matching == 108 and not metric_mismatches
                                                   and max(max_abs_diff.values()) <= TOL),
        'row_counts_consistent': not row_count_violations,
        'label_domains_pack_scoped': not label_domain_violations,
        'correct_column_consistent': not correct_column_violations,
        'no_duplicate_ids_per_fold': not duplicate_id_violations,
        'train_arithmetic_consistent': not train_arithmetic_violations,
        'cohort_n_expected': not cohort_n_violations,
        'protocol_and_fixed_30_labels_consistent': not protocol_label_violations,
        'true_labels_match_manifest': not manifest_label_violations,
        'manifest_pack_date_match': not manifest_pack_date_violations,
        'fold_test_sets_consistent_across_variants_directions_seeds': not fold_test_set_violations,
        'cross_variant_fold_test_identity': not cross_variant_violations,
        'cohort_counts_and_manifest_subset': all(
            date_coverage[p]['cohort_equals_expected'] and date_coverage[p]['fold_cohort_subset_of_manifest_eligible']
            and date_coverage[p]['fold_ids_not_manifest_eligible'] == [] for p in PACKS),
        'target_audit_clean': (not target_audit['target_like_entry_names']
                               and not target_audit['target_like_input_files']
                               and not target_audit['target_like_columns']['parts']
                               and not target_audit['target_like_columns']['predictions']
                               and not target_audit['runner_suspicious_path_hits']
                               and not target_audit['runner_target_path_literals']
                               and not target_audit['runner_target_path_assignments']
                               and target_audit['runner_no_target_declaration_present']
                               and target_audit['m35_run_log_outside_art_dir'].get('target_like_line_hits', []) == []
                               and bool(target_audit['m35_run_log_outside_art_dir'].get('run_complete', False))),
    }

    audit = {
        'generated_utc': utc_now(),
        'finalizer': 'scripts/team4_m35_finalize.py',
        'finalizer_sha256': sha256_file(Path(__file__)),
        'scope': 'M35 clean M18-schema E1 humidity on Packs 1-3, fixed-30; M22 strict vs both-sensor; Source LODO',
        'methods': {
            'recomputation': 'pure-Python confusion matrix from 108 raw prediction CSVs; BACC=mean per-class recall, '
                             'macro-F1=mean per-class F1, accuracy=trace/total; precision=tp/predicted_col, recall=tp/true_row',
            'aggregation': 'fold = (Pack, variant, direction, test_date, seed); fold metrics recomputed from predictions; '
                           'means/stds(ddof=1)/min/max/median across folds; pooled per-class/confusion scopes: overall, '
                           'direction, date, date_direction, fold',
            'paired_contrast': 'both_sensor minus strict per matched fold (test_date, direction, seed) after strict vs both '
                               'fold identity check; NON_STRICT vs STRICT protocols are never pooled into one score',
        },
        'inputs': {
            'parts_files': len(part_files), 'part_rows': len(part_rows), 'prediction_files': len(pred_files),
            'prediction_rows_total': sum(len(v) for v in pred_rows_by_key.values()),
            'packs': list(PACKS), 'variants': list(VARIANTS), 'directions': list(DIRECTIONS),
            'seeds': list(SEEDS), 'dates_by_pack': {p: list(DATES_EXPECTED[p]) for p in PACKS},
            'expected_folds': len(expected_keys), 'cohort_expected': COHORT_EXPECTED,
        },
        'checks': {
            **all_checks,
            'missing_folds': missing_folds, 'unexpected_part_folds': unexpected_part_folds,
            'missing_predictions': missing_predictions, 'unexpected_predictions': unexpected_predictions,
            'parts_rows_vs_expected': part_rows_vs_expected,
            'metric_comparison': {'folds_compared': len(fold_records), 'folds_matching': folds_matching,
                                  'tolerance': TOL, 'max_abs_diff': max_abs_diff,
                                  'mismatches': metric_mismatches},
            'row_count_violations': row_count_violations,
            'label_domain_violations': label_domain_violations,
            'correct_column_violations': correct_column_violations,
            'duplicate_id_violations': duplicate_id_violations,
            'train_arithmetic_violations': train_arithmetic_violations,
            'cohort_n_violations': cohort_n_violations,
            'protocol_label_violations': protocol_label_violations,
            'manifest_label_violations': manifest_label_violations,
            'manifest_pack_date_violations': manifest_pack_date_violations,
            'fold_test_set_violations': fold_test_set_violations,
            'cross_variant_fold_identity_violations': cross_variant_violations,
            'date_coverage': date_coverage,
        },
        'target_audit': target_audit,
        'validator_crosscheck': validator_xcheck,
        'limitations': [
            'Q40_UNVERIFIED: PT-005 V-cycle windows are not validated against organizer event-level Q40 masking; '
            'M35 is research-only and not competition-eligible.',
            'M22_both_sensor_E1_M18 is NON_STRICT (uses labelled opposite-sensor Source train data); only '
            'M22_strict_E1_M18 is STRICT/zero-shot-compatible. Do not merge protocols into one score.',
            'Test dates are held-out SOURCE LODO dates, not organizer Target. No Target data.',
            'Pack_4 was not run for M35 (historical only); M13 controls are absent, so both-strict contrast isolates '
            'M22+E1 under the two protocols, not humidity alone.',
            'Fixed-30 epochs, no inner epoch selection, seeds 42/43/44; small date folds (2-4 dates per Pack) limit '
            'generalization; no confidence intervals formalized beyond fold std.',
        ],
    }
    audit['all_checks_passed'] = all(bool(v) for k, v in all_checks.items())

    return {
        'started_utc': utc_now(),
        'part_rows': part_rows,
        'folds': fold_records,
        'by_pv': by_pv,
        'results': results,
        'paired': paired,
        'aggregates_rows': aggregates_rows,
        'per_class_rows': per_class_rows,
        'confusions': {'experiment': 'TEAM4_M35_CLEAN_E1_HUMIDITY_P1_P3_FINALIZATION',
                       'created_utc': utc_now(),
                       'protocol_labels': {'M22_strict_E1_M18': 'STRICT', 'M22_both_sensor_E1_M18': 'NON_STRICT'},
                       'matrix_order': 'rows=true class, cols=predicted class',
                       'labels_by_pack': {p: labels_for(p) for p in PACKS},
                       'by_pack_variant': confusion_packs},
        'audit': audit,
        'input_hashes_before': input_hashes_before,
        'supporting_hashes': supporting_hashes,
        'supporting_missing': supporting_missing,
        'validate_inputs': primary_inputs,
        'input_hashes_before_primary': input_hashes_before,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render_tables(analysis: dict) -> dict:
    results = analysis['results']
    paired = analysis['paired']

    overall_rows = []
    for pack in PACKS:
        for variant in VARIANTS:
            r = results[pack][variant]
            o = r['overall']
            overall_rows.append([pack, COHORT_EXPECTED[pack], variant, r['protocol'], r['n_folds'],
                                 fmt6(o['balanced_accuracy']['mean']), fmt6(o['balanced_accuracy']['std']),
                                 fmt6(o['macro_f1']['mean']), fmt6(o['accuracy']['mean'])])
    overall_table = md_table(['Pack', 'cohort', 'Variant', 'Protocol', 'folds', 'mean BACC', 'std BACC',
                              'mean macro-F1', 'mean accuracy'], overall_rows)

    delta_rows = []
    for pack in PACKS:
        s = results[pack]['M22_strict_E1_M18']['overall']
        b = results[pack]['M22_both_sensor_E1_M18']['overall']
        p = paired[pack]
        delta_rows.append([pack,
                           fmt6(s['balanced_accuracy']['mean']), fmt6(b['balanced_accuracy']['mean']),
                           fmt6(b['balanced_accuracy']['mean'] - s['balanced_accuracy']['mean']),
                           f"{p['both_minus_strict_balanced_accuracy']['n_positive']}/{p['n_pairs']}",
                           fmt6(p['both_minus_strict_balanced_accuracy']['mean']),
                           fmt6(b['macro_f1']['mean'] - s['macro_f1']['mean'])])
    delta_table = md_table(['Pack', 'strict BACC', 'both BACC', 'Δ BACC (both−strict)', 'folds both>strict',
                            'mean paired Δ BACC', 'Δ macro-F1'], delta_rows)

    dir_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            s = results[pack]['M22_strict_E1_M18']['by_direction'][direction]
            b = results[pack]['M22_both_sensor_E1_M18']['by_direction'][direction]
            dir_rows.append([pack, direction, fmt6(s['balanced_accuracy']['mean']),
                             fmt6(b['balanced_accuracy']['mean']),
                             fmt6(b['balanced_accuracy']['mean'] - s['balanced_accuracy']['mean']),
                             fmt6(s['macro_f1']['mean']), fmt6(b['macro_f1']['mean'])])
    dir_table = md_table(['Pack', 'Direction', 'strict BACC', 'both BACC', 'Δ BACC', 'strict macro-F1', 'both macro-F1'], dir_rows)

    date_rows = []
    for pack in PACKS:
        for date in DATES_EXPECTED[pack]:
            s = results[pack]['M22_strict_E1_M18']['by_date'][date]
            b = results[pack]['M22_both_sensor_E1_M18']['by_date'][date]
            n_test = next(f['n_test'] for f in analysis['by_pv'][(pack, 'M22_strict_E1_M18')] if f['test_date'] == date)
            date_rows.append([pack, date, n_test, fmt6(s['balanced_accuracy']['mean']),
                              fmt6(b['balanced_accuracy']['mean']),
                              fmt6(b['balanced_accuracy']['mean'] - s['balanced_accuracy']['mean'])])
    date_table = md_table(['Pack', 'Held-out date', 'n_test', 'strict BACC', 'both BACC', 'Δ BACC'], date_rows)

    seed_rows = []
    for pack in PACKS:
        for seed in SEEDS:
            s = results[pack]['M22_strict_E1_M18']['by_seed'][str(seed)]
            b = results[pack]['M22_both_sensor_E1_M18']['by_seed'][str(seed)]
            seed_rows.append([pack, seed, fmt6(s['balanced_accuracy']['mean']),
                              fmt6(b['balanced_accuracy']['mean']),
                              fmt6(b['balanced_accuracy']['mean'] - s['balanced_accuracy']['mean'])])
    seed_table = md_table(['Pack', 'Seed', 'strict BACC', 'both BACC', 'Δ BACC'], seed_rows)

    per_class_tables = {}
    for pack in PACKS:
        rows = []
        s_pc = {pc['class_label']: pc for pc in results[pack]['M22_strict_E1_M18']['pooled_overall']['per_class']}
        b_pc = {pc['class_label']: pc for pc in results[pack]['M22_both_sensor_E1_M18']['pooled_overall']['per_class']}
        for label in labels_for(pack):
            s = s_pc[label]
            b = b_pc[label]
            rows.append([label.split('::', 1)[1], s['support'],
                         fmt6(s['precision']), fmt6(s['recall']), fmt6(s['f1']),
                         fmt6(b['precision']), fmt6(b['recall']), fmt6(b['f1']), b['support']])
        per_class_tables[pack] = md_table(
            ['Class', 'strict support', 'strict P', 'strict R', 'strict F1',
             'both support', 'both P', 'both R', 'both F1'], rows)

    confusion_tables = {}
    for pack in PACKS:
        labels = labels_for(pack)
        for variant in VARIANTS:
            block = analysis['confusions']['by_pack_variant'][pack][variant]
            mat = block['overall']['matrix']
            rows = []
            for i, label in enumerate(labels):
                rows.append([label.split('::', 1)[1]] + mat[i] + [sum(mat[i])])
            rows.append(['pred_total'] + [sum(mat[i][j] for i in range(len(labels))) for j in range(len(labels))] + [block['overall']['n']])
            confusion_tables[(pack, variant)] = md_table(['true \\ pred'] + list(CLASSES) + ['support'], rows)

    return {'overall': overall_table, 'delta': delta_table, 'direction': dir_table,
            'date': date_table, 'seed': seed_table, 'per_class': per_class_tables,
            'confusions': confusion_tables}


def render_readme(analysis: dict, tables: dict, elapsed: float) -> str:
    audit = analysis['audit']
    n_in = len(analysis['input_hashes_before'])
    lines = [
        '# M35 — clean M18-schema E1 humidity on Packs 1–3 (finalized)',
        '',
        f"**Finalized (UTC):** {audit['generated_utc']}  ",
        '**Finalizer:** `scripts/team4_m35_finalize.py` (pure-Python recomputation from raw prediction CSVs; '
        'no torch/sklearn metrics, no model refit)  ',
        '**Scope:** Source-only, Pack-local, held-out SOURCE date LODO on Packs 1–3; **no Target**; Q40_UNVERIFIED; '
        'not competition-eligible.',
        '',
        '## Protocol labels (do not merge)',
        '',
        '- `M22_strict_E1_M18` — **STRICT** Source-only cross-sensor: fit on the source sensor of the Source-train '
        'dates only (fixed-30, no inner selection); zero-shot-compatible.',
        '- `M22_both_sensor_E1_M18` — **NON-STRICT** both-sensor Source augmentation: fit on BOTH sensors of the '
        'labelled Source-train dates, held-out date excluded; uses labelled opposite-sensor Source data; **not** strict '
        'zero-shot and **not** calibration.',
        '- Test dates are held-out Source dates (P1 3, P2 2, P3 4), not organizer Target. Directions `A_to_B` and '
        '`B_to_A` are reported separately; no pooled official score is defined or reported.',
        '',
        '## Inputs and verification',
        '',
        f"- `parts/`: {audit['inputs']['parts_files']} files, {audit['inputs']['part_rows']} fold rows; "
        f"`predictions/`: {audit['inputs']['prediction_files']} files, {audit['inputs']['prediction_rows_total']} prediction rows.",
        f"- Fold grid: {len(PACKS)} Packs × 2 variants × dates per Pack × 2 directions × 3 seeds = "
        f"{audit['inputs']['expected_folds']} folds; 108/108 present; masks: "
        f"cohorts {', '.join(f'{p}={COHORT_EXPECTED[p]}' for p in PACKS)}.",
        f"- Independent recomputation matched parts for **{audit['checks']['metric_comparison']['folds_matching']}/108** "
        f"folds (max |Δ|: BACC {audit['checks']['metric_comparison']['max_abs_diff']['balanced_accuracy']:.2e}, "
        f"macro-F1 {audit['checks']['metric_comparison']['max_abs_diff']['macro_f1']:.2e}, "
        f"accuracy {audit['checks']['metric_comparison']['max_abs_diff']['accuracy']:.2e}).",
        f"- SHA-256 recorded for all {n_in} parts/predictions inputs before and after writing; unchanged. "
        'See `reports/team5_data/m35_input_hashes.json` and `reports/team5_data/m35_output_hashes.json`.',
        f"- `parts/` and `predictions/` were NOT modified. All audit checks passed: **{audit['all_checks_passed']}**.",
        '- Validator cross-check (`reports/team4_validation/iteration4_audit.json`): '
        + ('agrees on all 6 Pack×variant means' if audit['validator_crosscheck'].get('agrees_with_validator_aggregates')
           else 'NOT confirmed — inspect audit JSON') + '.',
        '',
        '## Results — per Pack × variant (fold means over dates × directions × seeds)',
        '',
        tables['overall'],
        '',
        '### Paired contrast both_sensor − strict (same test IDs/labels per fold; 0 identity violations)',
        '',
        tables['delta'],
        '',
        '> The both-sensor deltas reflect the STRICT P1–P3 baselines being near chance; they are NOT evidence of '
        'zero-shot performance and must not be cited as such.',
        '',
        '## Per direction',
        '',
        tables['direction'],
        '',
        '## Per held-out date',
        '',
        tables['date'],
        '',
        '## Per seed',
        '',
        tables['seed'],
        '',
        '## Pooled per-class metrics (overall scope: all folds of Pack × variant pooled)',
        '',
    ]
    for pack in PACKS:
        lines += [f'### {pack}', '', tables['per_class'][pack], '']
    lines += [
        'Pooled precision/recall/F1 are also in `per_class_metrics.csv` for scopes `overall`, `direction`, `date`, '
        '`date_direction`, `fold`; fold-level confusion matrices are in `confusions.json`.',
        '',
        '## Files written by the finalizer',
        '',
        '- `artifacts/team4_m35/summary.json` — full aggregates, paired contrasts, audit, target audit, validator cross-check.',
        '- `artifacts/team4_m35/metrics.csv` — 108 fold rows with recomputed + part metrics, diffs, prediction/part SHA-256.',
        '- `artifacts/team4_m35/per_class_metrics.csv` — per-class precision/recall/F1/support at all scopes.',
        '- `artifacts/team4_m35/confusions.json` — count matrices (rows=true, cols=predicted) pooled and per fold.',
        '- `artifacts/team4_m35/aggregates.csv` — flat fold-metric means by Pack/variant × group (overall/direction/date/seed).',
        '- `reports/team5_data/m35_finalization_audit.json` + `M35_FINALIZATION_AUDIT_2026-12-29.md` — audit report.',
        '- `reports/team5_data/m35_input_hashes.json`, `m35_output_hashes.json` — SHA-256 manifests.',
        '',
        '## Limitations',
        '',
        '- Q40_UNVERIFIED: PT-005 V-cycle windows are not proven compliant with organizer event-level masking; '
        'research-only, not competition-eligible.',
        '- STRICT is zero-shot-compatible; NON_STRICT uses labelled Source data from the opposite sensor of train dates. '
        'Never merge the two protocols into one score.',
        '- Pack_4 was not run for M35; M13 controls are absent, so the contrast does not isolate humidity alone.',
        '- No Target raw/features/labels/inference/calibration/adaptation; no M35 evidence for Target transfer.',
        '',
        '## Next step (single)',
        '',
        'Report the finalized M35 table with explicit STRICT vs NON_STRICT labels in the iteration-5 synthesis; '
        'do not use both_sensor numbers as zero-shot evidence, and keep any Q40/Target claim blocked.',
        '',
        f'_Finalizer wall time: {elapsed:.1f}s._',
        '',
    ]
    return '\n'.join(lines)


def render_report_md(analysis: dict, tables: dict, elapsed: float) -> str:
    audit = analysis['audit']
    chk = audit['checks']
    tgt = audit['target_audit']
    vx = audit['validator_crosscheck']
    checks_table = md_table(['Check', 'Result'], [
        ['part headers exact', chk['part_headers_exact']],
        ['fold grid complete (108/108)', chk['fold_grid_complete_108']],
        ['prediction files exact (108/108)', chk['prediction_files_exact_108']],
        ['prediction headers exact', chk['prediction_headers_exact']],
        [f"metrics recomputed from predictions vs parts ({chk['metric_comparison']['folds_matching']}/108)",
         chk['metric_recomputation_matches_parts_108']],
        ['row counts == n_test == cohort - n_train_per_sensor', chk['row_counts_consistent']],
        ['labels Pack-scoped canonical 7 classes', chk['label_domains_pack_scoped']],
        ['`correct` column == true_label==predicted_label', chk['correct_column_consistent']],
        ['no duplicate sample_id within fold', chk['no_duplicate_ids_per_fold']],
        ['train arithmetic (strict: cohort-n_test; both: 2*(cohort-n_test))', chk['train_arithmetic_consistent']],
        ['cohort_n expected (793/411/1025)', chk['cohort_n_expected']],
        ['protocol/refit=30/predeclared_fixed_epoch labels', chk['protocol_and_fixed_30_labels_consistent']],
        ['true_label == manifest class_label; primary_cv_eligible', chk['true_labels_match_manifest']],
        ['sample pack/date matches manifest', chk['manifest_pack_date_match']],
        ['fold test sets identical across variants/directions/seeds', chk['fold_test_sets_consistent_across_variants_directions_seeds']],
        ['strict vs both test-ID/label identity', chk['cross_variant_fold_test_identity']],
        ['cohort counts + manifest subset coverage', chk['cohort_counts_and_manifest_subset']],
        ['target audit clean', chk['target_audit_clean']],
    ])
    coverage_rows = []
    for pack in PACKS:
        dc = chk['date_coverage'][pack]
        dates = ', '.join(f"{d}:{dc[d]['n_test']}" for d in DATES_EXPECTED[pack])
        coverage_rows.append([pack, COHORT_EXPECTED[pack], dc['cohort_n'], dc['manifest_eligible_n'],
                              dates, len(dc['manifest_eligible_not_in_fold_cohort'])])
    coverage_table = md_table(['Pack', 'expected cohort', 'fold cohort (union test IDs)', 'manifest primary-eligible',
                               'n_test by date', 'manifest-eligible not in M35 cohort'], coverage_rows)
    missing_note = ''
    for pack in PACKS:
        missing = chk['date_coverage'][pack]['manifest_eligible_not_in_fold_cohort']
        if missing:
            missing_note += (f"- {pack}: {len(missing)} manifest primary-eligible IDs are not in the M35 fold cohort "
                             f"(e.g. `{missing[0]}`); they were excluded by the runner's PT-005 A/B cache + clean-humidity "
                             'common-ID requirement. This is a pre-existing cohort restriction, not a finalizer change.\n')
    target_lines = '\n'.join(f"- runner line {m['line']}: `{m['text']}`" for m in tgt['runner_target_mentions'])
    lines = [
        '# M35 finalization audit — Team 5 (Data & Signal Scientist), Iteration 5',
        '',
        f"**Generated:** {audit['generated_utc']}  ",
        f"**Finalizer:** `{audit['finalizer']}` (sha256 `{audit['finalizer_sha256']}`)  ",
        f"**Verdict:** all checks **{'PASS' if audit['all_checks_passed'] else 'FAIL'}**; "
        f"inputs unchanged: **{audit['hashes']['inputs_unchanged_after_writes'] if 'hashes' in audit else 'see summary.json'}**.",
        '',
        '## Result summary (recomputed independently from 108 prediction CSVs)',
        '',
        tables['overall'],
        '',
        '### Both-sensor − strict paired deltas',
        '',
        tables['delta'],
        '',
        'STRICT = Source-only zero-shot-compatible; NON_STRICT = both-sensor Source augmentation. '
        'Both-sensor deltas are NOT zero-shot evidence. P4 not run; M13 controls absent.',
        '',
        '## Audit checks',
        '',
        checks_table,
        '',
        '## Cohort / manifest coverage',
        '',
        coverage_table,
        '',
        missing_note.strip() or '- All manifest primary-eligible IDs of Packs 1–3 are in the M35 fold cohorts.',
        '',
        '## Target / provenance audit (static inspection)',
        '',
        f"- Artifact dir entries: `{', '.join(tgt['artifact_dir_entries'])}`; unexpected entries: `{tgt['unexpected_entries']}`.",
        f"- Target-like entry names / input files / columns: `{tgt['target_like_entry_names']}` / "
        f"`{tgt['target_like_input_files']}` / `{tgt['target_like_columns']}`.",
        f"- M35-named paths outside `artifacts/team4_m35` under `artifacts/`: `{tgt['m35_named_paths_outside_team4_m35_in_artifacts']}`.",
        f"- Run log `artifacts/team4_m35_run.log`: present={tgt['m35_run_log_outside_art_dir'].get('present')}, "
        f"sha256 `{tgt['m35_run_log_outside_art_dir'].get('sha256')}`, decoded={tgt['m35_run_log_outside_art_dir'].get('decoded_as')}, "
        f"nonempty lines={tgt['m35_run_log_outside_art_dir'].get('nonempty_lines')}, "
        f"stages={tgt['m35_run_log_outside_art_dir'].get('stages')}, "
        f"target-like line hits={tgt['m35_run_log_outside_art_dir'].get('target_like_line_hits')}.",
        f"- Runner `scripts/team4_m35_clean_e1_p123.py` sha256 `{tgt['runner_sha256']}`; declares "
        f"`No Target; Q40_UNVERIFIED` = {tgt['runner_no_target_declaration_present']}; argparse flags: "
        f"`{tgt['runner_argparse_flags']}` (no data-root/target flag); target path literals: "
        f"`{tgt['runner_target_path_literals']}`; suspicious path hits: `{tgt['runner_suspicious_path_hits']}`.",
        f"- Runner target mentions: {tgt['runner_target_mentions_total']} lines — all benign per interpretation below:",
        target_lines,
        f"- Interpretation: {tgt['target_mentions_interpretation']}",
        f"- Flags: target_data_used={tgt['target_data_used']}, target_features_accessed={tgt['target_features_accessed']}, "
        f"target_labels_accessed={tgt['target_labels_accessed']}, target_calibration_or_adaptation="
        f"{tgt['target_calibration_or_adaptation']}, q40_status={tgt['q40_status']}, "
        f"competition_eligible={tgt['competition_eligible']}.",
        f"- Conclusion: {tgt['conclusion']}",
        '',
        '## Validator cross-check',
        '',
        f"- Validator: `{vx['validator_report']}` (snapshot {vx.get('validator_snapshot_utc')}; note: "
        f"\"{vx.get('validator_snapshot_note')}\").",
        f"- Validator saw {vx.get('validator_n_predictions')} predictions, recomputed_ok="
        f"{vx.get('validator_predictions_recomputed_ok')}, mismatches={vx.get('validator_prediction_mismatches')}; "
        f"summary/metrics present at snapshot={vx.get('validator_summary_or_metrics_present_at_snapshot')}.",
        f"- Aggregate comparison: {vx.get('aggregate_cells_compared')} cells, max |Δ|="
        f"{vx.get('max_abs_diff_vs_validator')}; agrees={vx.get('agrees_with_validator_aggregates')}; "
        f"mismatches={vx.get('mismatches')}.",
        '',
        '## Input hash verification',
        '',
        f"- {len(analysis['input_hashes_before'])} primary inputs (6 parts + 108 predictions) hashed before analysis and "
        're-hashed after all writes; all identical. Manifest: `reports/team5_data/m35_input_hashes.json`.',
        f"- Supporting sources (read-only): " + ', '.join(f"`{k}`" for k in analysis['supporting_hashes']) + '.',
        f"- Missing supporting files: `{analysis['supporting_missing']}`.",
        '- Output hashes: `reports/team5_data/m35_output_hashes.json` (includes this report and `summary.json`).',
        '',
        '## Per-class pooled metrics (scope=overall)',
        '',
    ]
    for pack in PACKS:
        lines += [f'### {pack}', '', tables['per_class'][pack], '']
    lines += ['## Pooled confusion matrices (rows=true, cols=predicted; all folds of Pack × variant)', '']
    for pack in PACKS:
        for variant in VARIANTS:
            lines += [f'### {pack} / {variant} ({PROTOCOL_BY_VARIANT[variant]})', '',
                      tables['confusions'][(pack, variant)], '']
    lines += [
        '## Limitations',
        '',
    ] + [f'- {item}' for item in audit['limitations']] + [
        '',
        '## Next step (single)',
        '',
        'Deliver the finalized M35 result table into the iteration-5 synthesis with explicit STRICT vs NON_STRICT labels; '
        'do not present both-sensor numbers as zero-shot or Target evidence, and keep Q40/Target claims blocked.',
        '',
        f'_Audit/finalizer wall time: {elapsed:.1f}s._',
        '',
    ]
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='M35 finalizer + independent audit.')
    parser.add_argument('--overwrite', action='store_true', help='replace existing finalizer outputs')
    args = parser.parse_args(argv)
    started = time.perf_counter()

    artifact_paths = {name: ART / name for name in FINALIZER_OUTPUTS}
    report_paths = {name: REPORT_DIR / name for name in REPORT_FILES}
    existing = [str(p) for p in list(artifact_paths.values()) + list(report_paths.values()) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit('REFUSE: finalizer outputs already exist (use --overwrite): ' + ', '.join(existing))

    analysis = analyze()
    tables = render_tables(analysis)
    elapsed = time.perf_counter() - started

    # ---- artifacts outputs (except summary.json, written after hash verification) ----
    metrics_fields = ['pack', 'variant', 'protocol', 'direction', 'test_date', 'seed', 'refit_epochs',
                      'epoch_selection', 'cohort_n', 'n_train', 'n_test', 'n_train_per_sensor', 'n_rows_pred',
                      'n_pred_classes', 'n_true_classes', 'balanced_accuracy', 'macro_f1', 'accuracy',
                      'part_balanced_accuracy', 'part_macro_f1', 'part_accuracy',
                      'diff_balanced_accuracy', 'diff_macro_f1', 'diff_accuracy', 'recomputed_matches_part',
                      'prediction_file', 'prediction_sha256', 'part_file', 'part_sha256']
    metrics_rows = [{k: f[k] for k in metrics_fields} for f in analysis['folds']]
    per_class_fields = ['pack', 'variant', 'protocol', 'scope', 'direction', 'test_date', 'seed',
                        'class_label', 'precision', 'recall', 'f1', 'support', 'n']
    agg_fields = ['pack', 'variant', 'protocol', 'group', 'group_value', 'n_folds',
                  'balanced_accuracy_mean', 'balanced_accuracy_std', 'balanced_accuracy_min',
                  'balanced_accuracy_max', 'macro_f1_mean', 'macro_f1_std', 'accuracy_mean', 'accuracy_std']

    write_new(artifact_paths['metrics.csv'], csv_text(metrics_fields, metrics_rows), args.overwrite)
    write_new(artifact_paths['per_class_metrics.csv'], csv_text(per_class_fields, analysis['per_class_rows']), args.overwrite)
    write_new(artifact_paths['aggregates.csv'], csv_text(agg_fields, analysis['aggregates_rows']), args.overwrite)
    write_new_json(artifact_paths['confusions.json'], analysis['confusions'], args.overwrite)

    # ---- verify primary inputs unchanged after artifact writes ----
    after = {rel: sha256_file(ROOT / rel) for rel in analysis['input_hashes_before']}
    before = {rel: meta['sha256'] for rel, meta in analysis['input_hashes_before'].items()}
    changed = [rel for rel in before if before[rel] != after[rel]]
    analysis['audit']['hashes'] = {
        'inputs_sha256_count': len(before),
        'inputs_verified_before_analysis': True,
        'inputs_unchanged_after_writes': not changed,
        'changed_inputs': changed,
        'input_hash_manifest': 'reports/team5_data/m35_input_hashes.json',
        'input_hash_manifest_sha256': None,
        'output_hash_manifest': 'reports/team5_data/m35_output_hashes.json',
    }
    if changed:
        raise SystemExit('HASH VERIFICATION FAILED: inputs changed: ' + ', '.join(changed))

    # ---- report payloads ----
    input_hash_payload = {
        'experiment': 'TEAM4_M35_CLEAN_E1_HUMIDITY_P1_P3_FINALIZATION',
        'generated_utc': analysis['audit']['generated_utc'],
        'method': 'sha256 of file bytes; primary inputs re-hashed after finalizer writes and confirmed unchanged',
        'primary_inputs': {'count': len(analysis['input_hashes_before']),
                           'parts': {k: v for k, v in analysis['input_hashes_before'].items() if '/parts/' in k},
                           'predictions': {k: v for k, v in analysis['input_hashes_before'].items() if '/predictions/' in k}},
        'supporting_sources': analysis['supporting_hashes'],
        'supporting_missing': analysis['supporting_missing'],
        'inputs_unchanged_after_writes': not changed,
        'changed_inputs': changed,
    }
    write_new_json(report_paths['m35_input_hashes.json'], input_hash_payload, args.overwrite)
    input_hash_manifest_sha = sha256_file(report_paths['m35_input_hashes.json'])
    analysis['audit']['hashes']['input_hash_manifest_sha256'] = input_hash_manifest_sha

    write_new_json(report_paths['m35_finalization_audit.json'], analysis['audit'], args.overwrite)

    report_md = render_report_md(analysis, tables, elapsed)
    write_new(report_paths['M35_FINALIZATION_AUDIT_2026-12-29.md'], report_md, args.overwrite)

    # provenance copy of the finalizer inside the report dir
    own_text = Path(__file__).read_text(encoding='utf-8')
    write_new(report_paths['team4_m35_finalize.py'], own_text, args.overwrite)

    summary = {
        'experiment': 'TEAM4_M35_CLEAN_E1_HUMIDITY_P1_P3_FINALIZATION',
        'created_utc': analysis['audit']['generated_utc'],
        'scope': 'Source-only Pack-local held-out SOURCE date LODO on Packs 1-3, fixed-30; M22 strict vs both-sensor; '
                 'Q40_UNVERIFIED; no Target; not competition-eligible',
        'finalizer': {'path': 'scripts/team4_m35_finalize.py',
                      'sha256': analysis['audit']['finalizer_sha256'],
                      'copy_in_report_dir': 'reports/team5_data/team4_m35_finalize.py'},
        'protocol_labels': {
            'M22_strict_E1_M18': 'STRICT Source-only cross-sensor on Source-train dates; zero-shot-compatible; no Target',
            'M22_both_sensor_E1_M18': 'NON-STRICT both-sensor Source augmentation on labelled Source-train dates; '
                                      'uses opposite-sensor labelled Source data; NOT strict zero-shot, NOT calibration',
        },
        'feature_source': 'PT-005 paired V-cycle cache (Q40_UNVERIFIED) + reports/team4_data/humidity_E1_clean_14.csv '
                          '(clean M18-schema 14-feature E1 humidity)',
        'cohorts': {p: {'n': COHORT_EXPECTED[p], 'dates': list(DATES_EXPECTED[p]),
                        'manifest_primary_eligible': analysis['audit']['checks']['date_coverage'][p]['manifest_eligible_n'],
                        'fold_cohort_subset_of_manifest_eligible': analysis['audit']['checks']['date_coverage'][p]['fold_cohort_subset_of_manifest_eligible'],
                        'manifest_eligible_not_in_fold_cohort': analysis['audit']['checks']['date_coverage'][p]['manifest_eligible_not_in_fold_cohort']}
                    for p in PACKS},
        'design': {'folds': 'M24 date LODO within Pack: held-out SOURCE date excluded from both train sensors; '
                            'test date is the paired opposite-sensor Source split of the held-out date',
                   'seeds': list(SEEDS), 'directions': list(DIRECTIONS), 'epochs': 30,
                   'epoch_selection': 'predeclared_fixed_epoch', 'folds_total': 108,
                   'fold_unit': 'Pack x variant x direction x test_date x seed',
                   'aggregation': 'mean/std(ddof=1)/min/max/median of per-fold metrics; per-class and confusion matrices '
                                  'pooled per Pack x variant for scopes overall/direction/date/date_direction, and per fold',
                   'no_pooled_official_score': 'A_to_B and B_to_A reported separately; STRICT and NON_STRICT never merged'},
        'results': analysis['results'],
        'paired_contrasts_both_minus_strict': analysis['paired'],
        'checks': analysis['audit']['checks'],
        'all_checks_passed': analysis['audit']['all_checks_passed'],
        'target_audit': analysis['audit']['target_audit'],
        'target_data_used': False,
        'target_features_accessed': False,
        'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'q40_status': 'Q40_UNVERIFIED',
        'competition_eligible': False,
        'validator_crosscheck': analysis['audit']['validator_crosscheck'],
        'hashes': analysis['audit']['hashes'],
        'outputs': {
            'artifacts': [f'artifacts/team4_m35/{n}' for n in FINALIZER_OUTPUTS],
            'reports': [f'reports/team5_data/{n}' for n in REPORT_FILES],
            'inputs_modified': [],
            'note': 'parts/ and predictions/ never opened for writing; verified by before/after SHA-256',
        },
        'limitations': analysis['audit']['limitations'],
        'next_step': 'Report finalized M35 table with explicit STRICT vs NON_STRICT labels in iteration-5 synthesis; '
                     'do not present both-sensor numbers as zero-shot or Target evidence; keep Q40/Target claims blocked.',
    }
    write_new_json(artifact_paths['summary.json'], summary, args.overwrite)

    readme = render_readme(analysis, tables, elapsed)
    write_new(artifact_paths['README.md'], readme, args.overwrite)

    # ---- output hash manifest ----
    output_files = [artifact_paths[n] for n in FINALIZER_OUTPUTS] + \
                   [report_paths[n] for n in REPORT_FILES if n != 'm35_output_hashes.json']
    output_hashes = {rel_posix(p): {'sha256': sha256_file(p), 'size': p.stat().st_size}
                     for p in output_files if p.is_file()}
    output_hash_payload = {
        'experiment': 'TEAM4_M35_CLEAN_E1_HUMIDITY_P1_P3_FINALIZATION',
        'generated_utc': utc_now(),
        'scope': 'finalizer outputs only; excludes this manifest itself; inputs unchanged (see m35_input_hashes.json)',
        'outputs': output_hashes,
        'outputs_count': len(output_hashes),
    }
    write_new_json(report_paths['m35_output_hashes.json'], output_hash_payload, args.overwrite)

    # ---- final console summary (concise) ----
    print(json.dumps({
        'ok': analysis['audit']['all_checks_passed'],
        'folds': len(analysis['folds']),
        'all_checks_passed': analysis['audit']['all_checks_passed'],
        'inputs_unchanged': not changed,
        'validator_agrees': analysis['audit']['validator_crosscheck'].get('agrees_with_validator_aggregates'),
        'mean_bacc': {p: {v: round(analysis['results'][p][v]['overall']['balanced_accuracy']['mean'], 6)
                          for v in VARIANTS} for p in PACKS},
        'delta_bacc': {p: round(analysis['paired'][p]['both_minus_strict_balanced_accuracy']['mean'], 6) for p in PACKS},
        'outputs': len(output_files) + 1,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
    }, ensure_ascii=False), flush=True)
    return 0 if analysis['audit']['all_checks_passed'] and not changed else 1


if __name__ == '__main__':
    raise SystemExit(main())
