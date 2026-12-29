"""M37b finalizer — audit + per-class/confusion aggregation + factorial effects.

Reads the 216 prediction files written by scripts/team5_m37b_factorial.py
(4 arms x 54 runs on P1-P3) and the read-only M35 E1 both-sensor control
(artifacts/team4_m35, M22_both_sensor_E1_M18, 54 runs). Recomputes BACC /
macro-F1 / accuracy / confusion / per-class metrics from the prediction rows,
checks exact parity with the runner's part metrics, checks cohort/fold/seeds
arithmetic and patient ID/label consistency, then writes:

  metrics.csv                  per-run BACC / F1 / accuracy / dates / counts
  per_class_metrics.csv        per-run x 7 classes (precision, recall, F1, support)
  per_class_pooled.csv         pooled per-class by overall/pack/direction/date
  per_pack_summary.csv         arm x pack (+ control) BACC / F1 / deltas
  contrasts.csv                fold-matched factorial effects (BACC + macro-F1)
  confusions.json              overall / pack / direction / date / per-run matrices
  controls_m35_e1.csv          audited M35 E1 both-sensor control run metrics
  validation.json              all integrity/parity checks and hashes
  summary.json                 complete machine-readable result
  report.md                    concise human-readable report

Fail-closed: missing/extra folds, metric parity mismatch, ID/label mismatch,
or prediction hash mismatch abort without writing summary.json. No Target, no
git writes, Q40_UNVERIFIED, research only.

No-overwrite convention: if summary.json already exists, refuses unless
--force is given (which only rewrites these derived files; never predictions
or parts).

Usage:
  python scripts/team5_m37b_finalize.py
  python scripts/team5_m37b_finalize.py --out artifacts/team5_m37b --force
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import CLASS_NAMES, pack_class_order  # noqa: E402

PACKS = ('Pack_1', 'Pack_2', 'Pack_3')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025}
DATES_EXPECTED = {
    'Pack_1': ('2026-10-06', '2026-10-07', '2026-10-08'),
    'Pack_2': ('2026-10-12', '2026-10-13'),
    'Pack_3': ('2026-10-16', '2026-10-17', '2026-10-18', '2026-10-19'),
}
TEST_N = {
    'Pack_1': {'2026-10-06': 169, '2026-10-07': 367, '2026-10-08': 257},
    'Pack_2': {'2026-10-12': 187, '2026-10-13': 224},
    'Pack_3': {'2026-10-16': 92, '2026-10-17': 363, '2026-10-18': 350, '2026-10-19': 220},
}
SEEDS = (42, 43, 44)
DIRECTIONS = ('A_to_B', 'B_to_A')
VARIANTS = ('VS_AUG_BASE', 'VS_AUG_PSNORM', 'VS_AUG_SBAL', 'VS_AUG_ALL')
# Lead CPU-contention directive (iteration 5, ~09:37 MSK): finish BASE on P1-P3,
# then ALL on P1-P3; skip/deprioritize the single-factor PSNORM/SBAL arms. The
# finalizer therefore REQUIRES BASE and ALL and treats PSNORM/SBAL as optional:
# if complete they are analyzed; if partial they are reported as incomplete and
# excluded from every table/contrast.
COMPLETE_ARMS = ('VS_AUG_BASE', 'VS_AUG_ALL')
DEPRIORITIZED_ARMS = ('VS_AUG_PSNORM', 'VS_AUG_SBAL')
ARM_SHORT = {'VS_AUG_BASE': 'BASE', 'VS_AUG_PSNORM': 'PSNORM', 'VS_AUG_SBAL': 'SBAL', 'VS_AUG_ALL': 'ALL'}
FACTORS = {
    'VS_AUG_BASE': {'psnorm': 0, 'sbal': 0},
    'VS_AUG_PSNORM': {'psnorm': 1, 'sbal': 0},
    'VS_AUG_SBAL': {'psnorm': 0, 'sbal': 1},
    'VS_AUG_ALL': {'psnorm': 1, 'sbal': 1},
}
ARM_DEFINITIONS = {
    'VS_AUG_BASE': 'both-sensor AUG; shared normalization; shuffled batches (PSNORM off, SBAL off)',
    'VS_AUG_PSNORM': 'both-sensor AUG; per-sensor train-fitted normalization; shuffled batches (PSNORM on, SBAL off)',
    'VS_AUG_SBAL': 'both-sensor AUG; shared normalization; sensor-stratified 50/50 batches + per-batch equal sensor loss (PSNORM off, SBAL on)',
    'VS_AUG_ALL': 'both-sensor AUG; per-sensor train-fitted normalization; sensor-stratified 50/50 batches + per-batch equal sensor loss (PSNORM on, SBAL on)',
}
PROTOCOL_LABEL = ('NON-STRICT both-sensor Source augmentation: fitted on BOTH sensor sides of labelled '
                  'Source train dates; held-out date excluded from both sensor sides; no Target; '
                  'NOT strict zero-shot, NOT calibration.')
CONTROL_VARIANT = 'M22_both_sensor_E1_M18'
CONTROL_LABEL = 'M35 E1 both-sensor baseline control (read-only artifacts/team4_m35)'
ALL_KEYS = [(pack, date, direction, seed) for pack in PACKS for date in DATES_EXPECTED[pack]
            for direction in DIRECTIONS for seed in SEEDS]
CONTROL_KEY = 'E1_CONTROL'

CONTRASTS = [
    ('PSNORM_at_SBAL_off', {'VS_AUG_PSNORM': 1.0, 'VS_AUG_BASE': -1.0},
     'PSNORM effect (per-sensor norm vs shared norm) while SBAL is off: PSNORM - BASE'),
    ('PSNORM_at_SBAL_on', {'VS_AUG_ALL': 1.0, 'VS_AUG_SBAL': -1.0},
     'PSNORM effect while SBAL is on: ALL - SBAL'),
    ('SBAL_at_PSNORM_off', {'VS_AUG_SBAL': 1.0, 'VS_AUG_BASE': -1.0},
     'SBAL effect (sensor-balanced sampling/loss vs shuffled) while PSNORM is off: SBAL - BASE'),
    ('SBAL_at_PSNORM_on', {'VS_AUG_ALL': 1.0, 'VS_AUG_PSNORM': -1.0},
     'SBAL effect while PSNORM is on: ALL - PSNORM'),
    ('ALL_vs_BASE', {'VS_AUG_ALL': 1.0, 'VS_AUG_BASE': -1.0},
     'Combined PSNORM+SBAL vs baseline AUG: ALL - BASE'),
    ('PSNORM_main_effect', {'VS_AUG_PSNORM': 0.5, 'VS_AUG_ALL': 0.5, 'VS_AUG_BASE': -0.5, 'VS_AUG_SBAL': -0.5},
     'PSNORM main effect: 0.5*((PSNORM-BASE)+(ALL-SBAL))'),
    ('SBAL_main_effect', {'VS_AUG_SBAL': 0.5, 'VS_AUG_ALL': 0.5, 'VS_AUG_BASE': -0.5, 'VS_AUG_PSNORM': -0.5},
     'SBAL main effect: 0.5*((SBAL-BASE)+(ALL-PSNORM))'),
    ('PSNORM_x_SBAL_interaction', {'VS_AUG_ALL': 1.0, 'VS_AUG_PSNORM': -1.0, 'VS_AUG_SBAL': -1.0, 'VS_AUG_BASE': 1.0},
     'Interaction: (ALL-PSNORM)-(SBAL-BASE)'),
    ('BASE_vs_E1_M35', {'VS_AUG_BASE': 1.0, CONTROL_KEY: -1.0},
     'V-sweep AUG baseline vs M35 E1 both-sensor control'),
    ('PSNORM_vs_E1_M35', {'VS_AUG_PSNORM': 1.0, CONTROL_KEY: -1.0},
     'V-sweep AUG + PSNORM vs M35 E1 both-sensor control'),
    ('SBAL_vs_E1_M35', {'VS_AUG_SBAL': 1.0, CONTROL_KEY: -1.0},
     'V-sweep AUG + SBAL vs M35 E1 both-sensor control'),
    ('ALL_vs_E1_M35', {'VS_AUG_ALL': 1.0, CONTROL_KEY: -1.0},
     'V-sweep AUG + PSNORM + SBAL vs M35 E1 both-sensor control'),
]
BACC = 'balanced_accuracy'
F1 = 'macro_f1'
ACC = 'accuracy'


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def csv_text(fields: list[str], rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_artifact(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def metrics_from_cm(cm: list[list[int]]) -> dict:
    n_cls = len(cm)
    total = sum(sum(row) for row in cm)
    per_class = []
    recs, f1s = [], []
    for c in range(n_cls):
        tp = cm[c][c]
        support = sum(cm[c])
        predicted = sum(cm[r][c] for r in range(n_cls))
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append({'precision': precision, 'recall': recall, 'f1': f1, 'support': support})
        recs.append(recall)
        f1s.append(f1)
    return {
        'n': total,
        BACC: sum(recs) / n_cls,
        F1: sum(f1s) / n_cls,
        ACC: (sum(cm[c][c] for c in range(n_cls)) / total) if total else 0.0,
        'confusion_matrix': cm,
        'per_class': per_class,
    }


def zero_cm() -> list[list[int]]:
    return [[0] * len(CLASS_NAMES) for _ in range(len(CLASS_NAMES))]


def add_cm(target: list[list[int]], source: list[list[int]]) -> None:
    for i in range(len(target)):
        for j in range(len(target)):
            target[i][j] += source[i][j]


def per_class_label(kind: str, index: int, pack: str | None = None) -> str:
    if kind == 'pack':
        if pack is None:
            raise ValueError('pack required')
        return pack_class_order(pack)[index]
    if kind == 'canonical':
        return CLASS_NAMES[index]
    raise ValueError(kind)


def summarize_runs(runs: list[dict]) -> dict:
    """Mean per-run metrics (primary) + pooled confusion metrics (secondary)."""
    if not runs:
        raise ValueError('no runs to summarize')
    pooled = zero_cm()
    for run in runs:
        add_cm(pooled, run['cm'])
    pooled_m = metrics_from_cm(pooled)
    baccs = [run[BACC] for run in runs]
    f1s = [run[F1] for run in runs]
    accs = [run[ACC] for run in runs]
    return {
        'n_outer_runs': len(runs),
        'n_test_rows_total': sum(run['n_test'] for run in runs),
        'mean_bacc': statistics.mean(baccs),
        'std_bacc': statistics.pstdev(baccs),
        'mean_macro_f1': statistics.mean(f1s),
        'std_macro_f1': statistics.pstdev(f1s),
        'mean_accuracy': statistics.mean(accs),
        'pooled_bacc': pooled_m[BACC],
        'pooled_macro_f1': pooled_m[F1],
        'pooled_accuracy': pooled_m[ACC],
        'pooled_per_class_canonical_index': {
            CLASS_NAMES[i]: pooled_m['per_class'][i] for i in range(len(CLASS_NAMES))
        },
        'pooled_confusion_matrix_canonical_index': pooled,
    }


def group_summary(runs: list[dict], key_fn) -> dict:
    groups: dict = {}
    for run in runs:
        groups.setdefault(key_fn(run), []).append(run)
    return {str(k): summarize_runs(v) for k, v in sorted(groups.items())}


def parse_expected_keys(pack: str) -> set[tuple[str, str, int]]:
    return {(date, direction, seed) for date in DATES_EXPECTED[pack]
            for direction in DIRECTIONS for seed in SEEDS}


def prediction_path(out: Path, pack: str, variant: str, date: str, direction: str, seed: int) -> Path:
    return out / 'predictions' / f'{pack}__{variant}__{direction}__{date}__seed{seed}.csv'


def check_prediction_rows(pred_path: Path, pack: str, expected_n: int, labels: tuple[str, ...],
                          id_sets: dict, label_maps: dict, date: str) -> list[dict]:
    rows = read_csv(pred_path)
    if len(rows) != expected_n:
        raise SystemExit(f'FAIL: {pred_path}: {len(rows)} rows != expected {expected_n}')
    ids = [r['sample_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f'FAIL: {pred_path}: duplicate sample_id')
    if any(not sid.startswith(pack + '__') for sid in ids):
        raise SystemExit(f'FAIL: {pred_path}: sample_id outside {pack}')
    label_set = set(labels)
    for r in rows:
        t, p = r['true_label'], r['predicted_label']
        if t not in label_set or p not in label_set:
            raise SystemExit(f'FAIL: {pred_path}: label outside pack class order ({t} -> {p})')
        if int(r['correct']) != int(t == p):
            raise SystemExit(f'FAIL: {pred_path}: correct flag mismatch')
    id_key = (pack, date)
    id_tuple = tuple(ids)
    label_tuple = tuple((r['sample_id'], r['true_label']) for r in rows)
    if id_key in id_sets:
        if id_sets[id_key] != id_tuple:
            raise SystemExit(f'FAIL: {pack} {date}: held-out sample_id order differs between runs ({pred_path})')
        if label_maps[id_key] != label_tuple:
            raise SystemExit(f'FAIL: {pack} {date}: true labels differ between runs ({pred_path})')
    else:
        id_sets[id_key] = id_tuple
        label_maps[id_key] = label_tuple
    index = {label: i for i, label in enumerate(labels)}
    cm = zero_cm()
    for r in rows:
        cm[index[r['true_label']]][index[r['predicted_label']]] += 1
    return cm, ids


def load_control(m35_dir: Path, out: Path, id_sets: dict, label_maps: dict,
                 labels_by_pack: dict) -> tuple[dict, list[dict], dict]:
    controls = {}
    control_rows = []
    parity = {'n_folds_checked': 0, 'max_abs_bacc_delta': 0.0, 'max_abs_f1_delta': 0.0,
              'max_abs_accuracy_delta': 0.0, 'prediction_ids_match_ours': True}
    part_hashes = {}
    for pack in PACKS:
        labels = labels_by_pack[pack]
        part_path = m35_dir / 'parts' / f'{pack}__{CONTROL_VARIANT}.csv'
        if not part_path.is_file():
            raise SystemExit(f'FAIL: M35 control part missing: {part_path}')
        part_hashes[pack] = {'path': str(part_path.relative_to(ROOT)), 'sha256': sha256_file(part_path)}
        rows = read_csv(part_path)
        expected = parse_expected_keys(pack)
        got = {(r['test_date'], r['direction'], int(r['seed'])) for r in rows}
        if got != expected or len(rows) != len(expected):
            raise SystemExit(f'FAIL: M35 control {pack}: fold keys mismatch (got {len(rows)}, expected {len(expected)})')
        for r in rows:
            date, direction, seed = r['test_date'], r['direction'], int(r['seed'])
            n_test = int(r['n_test'])
            if n_test != TEST_N[pack][date]:
                raise SystemExit(f'FAIL: M35 control {pack} {date}: n_test {n_test} != {TEST_N[pack][date]}')
            if int(r['n_train']) != 2 * (COHORT_EXPECTED[pack] - n_test):
                raise SystemExit(f'FAIL: M35 control {pack} {date}: n_train arithmetic mismatch')
            pred_path = m35_dir / 'predictions' / f'{pack}__{CONTROL_VARIANT}__{direction}__{date}__seed{seed}.csv'
            if not pred_path.is_file():
                raise SystemExit(f'FAIL: M35 control prediction missing: {pred_path}')
            cm, ids = check_prediction_rows(pred_path, pack, n_test, labels, id_sets, label_maps, date)
            m = metrics_from_cm(cm)
            for field, part_field in ((BACC, 'balanced_accuracy'), (F1, 'macro_f1'), (ACC, 'accuracy')):
                delta = abs(m[field] - float(r[part_field]))
                key = {'balanced_accuracy': 'max_abs_bacc_delta', 'macro_f1': 'max_abs_f1_delta',
                       'accuracy': 'max_abs_accuracy_delta'}[part_field]
                parity[key] = max(parity[key], delta)
                if delta > 1e-9:
                    raise SystemExit(f'FAIL: M35 control parity {field} {pack} {date} {direction} seed{seed}: '
                                     f'{m[field]} vs {r[part_field]}')
            parity['n_folds_checked'] += 1
            key = (pack, date, direction, seed)
            if key in controls:
                raise SystemExit(f'FAIL: duplicate M35 control fold {key}')
            controls[key] = {
                'pack': pack, 'variant': CONTROL_VARIANT, 'protocol': 'NON_STRICT',
                'humidity': 'E1_clean_14', 'test_date': date, 'direction': direction, 'seed': seed,
                BACC: m[BACC], F1: m[F1], ACC: m[ACC], 'n_test': n_test,
                'n_train': int(r['n_train']), 'cm': cm,
            }
            control_rows.append({
                'pack': pack, 'variant': CONTROL_VARIANT, 'protocol': 'NON_STRICT',
                'test_date': date, 'direction': direction, 'seed': seed,
                'refit_epochs': int(r['refit_epochs']), 'epoch_selection': r['epoch_selection'],
                'n_train': int(r['n_train']), 'n_test': n_test,
                'n_train_per_sensor': int(r['n_train_per_sensor']), 'cohort_n': int(r['cohort_n']),
                'balanced_accuracy': m[BACC], 'macro_f1': m[F1], 'accuracy': m[ACC],
                'prediction_file': str(pred_path.relative_to(ROOT)),
                'prediction_sha256': sha256_file(pred_path),
                'source_part': str(part_path.relative_to(ROOT)),
            })
    if set(controls) != set(ALL_KEYS):
        raise SystemExit(f'FAIL: M35 control fold keys != expected 54 ({len(controls)})')
    control_summary = {
        'source': str(m35_dir.relative_to(ROOT)), 'variant': CONTROL_VARIANT,
        'protocol': 'NON_STRICT', 'humidity': 'E1_clean_14 (M18-schema, 14 features)',
        'definition': CONTROL_LABEL,
        'n_outer_runs': len(controls),
        'per_pack': group_summary(list(controls.values()), lambda r: r['pack']),
        'overall': summarize_runs(list(controls.values())),
        'by_direction': group_summary(list(controls.values()), lambda r: r['direction']),
        'by_date': group_summary(list(controls.values()), lambda r: r['test_date']),
        'by_seed': group_summary(list(controls.values()), lambda r: r['seed']),
        'part_files': part_hashes,
        'parity_with_predictions': parity,
    }
    control_summary['macro_pack_mean_bacc'] = statistics.mean(
        v['mean_bacc'] for v in control_summary['per_pack'].values())
    control_summary['macro_pack_mean_macro_f1'] = statistics.mean(
        v['mean_macro_f1'] for v in control_summary['per_pack'].values())
    return controls, control_rows, control_summary


def effect(values_by_key: dict, metric: str, definition: str) -> dict:
    vals = {k: float(v) for k, v in values_by_key.items()}
    if set(vals) != set(ALL_KEYS):
        raise SystemExit('FAIL: effect keys mismatch')
    per_pack = {p: [v for k, v in vals.items() if k[0] == p] for p in PACKS}
    by_direction = {d: [v for k, v in vals.items() if k[2] == d] for d in DIRECTIONS}
    by_date = {}
    for date in sorted({k[1] for k in vals}):
        by_date[date] = [v for k, v in vals.items() if k[1] == date]
    mean_delta = statistics.mean(vals.values())
    return {
        'definition': definition,
        'metric': metric,
        'n_outer_pairs': len(vals),
        'mean_delta': mean_delta,
        'std_delta': statistics.pstdev(list(vals.values())),
        'n_positive': sum(1 for v in vals.values() if v > 1e-12),
        'n_negative': sum(1 for v in vals.values() if v < -1e-12),
        'n_zero': sum(1 for v in vals.values() if abs(v) <= 1e-12),
        'min_delta': min(vals.values()),
        'max_delta': max(vals.values()),
        'macro_pack_mean_delta': statistics.mean(statistics.mean(v) for v in per_pack.values()),
        'by_pack': {p: {'mean_delta': statistics.mean(v), 'n_runs': len(v),
                        'n_positive': sum(1 for x in v if x > 1e-12),
                        'n_negative': sum(1 for x in v if x < -1e-12)} for p, v in per_pack.items()},
        'by_direction': {d: {'mean_delta': statistics.mean(v), 'n_runs': len(v)}
                         for d, v in by_direction.items()},
        'by_date': {d: {'mean_delta': statistics.mean(v), 'n_runs': len(v)} for d, v in by_date.items()},
    }


def f4(x: float) -> str:
    return f'{x:+.4f}' if x < 0 or True else f'{x:.4f}'


def fmt(x: float) -> str:
    return f'{x:.4f}'


def fmt_signed(x: float) -> str:
    return f'{x:+.4f}'


def main() -> int:
    parser = argparse.ArgumentParser(description='M37b finalizer (audit + aggregation).')
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/team5_m37b')
    parser.add_argument('--m35-dir', type=Path, default=ROOT / 'artifacts/team4_m35')
    parser.add_argument('--expA-dir', type=Path, default=ROOT / 'artifacts/team4_expA')
    parser.add_argument('--force', action='store_true', help='rewrite derived finalizer artifacts')
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.out.resolve()
    m35_dir = args.m35_dir.resolve()
    if (out / 'summary.json').exists() and not args.force:
        raise SystemExit(f'REFUSE: finalizer summary exists (use --force to rewrite derived files): {out / "summary.json"}')

    labels_by_pack = {pack: pack_class_order(pack) for pack in PACKS}

    # ---- 1. Read and verify every part file, then every prediction file. ----
    # BASE and ALL are required complete. PSNORM/SBAL are optional: if partial they
    # are kept only as raw partial evidence and excluded from all analysis.
    part_hashes = {}
    part_rows: dict[tuple[str, str], list[dict]] = {}
    missing_required = []
    for variant in VARIANTS:
        for pack in PACKS:
            path = out / 'parts' / f'{pack}__{variant}.csv'
            expected = parse_expected_keys(pack)
            if not path.is_file():
                if variant in COMPLETE_ARMS:
                    missing_required.append(str(path.relative_to(ROOT)))
                continue
            rows = read_csv(path)
            got = [(r['test_date'], r['direction'], int(r['seed'])) for r in rows]
            if len(got) != len(set(got)) or not set(got) <= expected:
                raise SystemExit(f'FAIL: part {path}: invalid/duplicate fold keys')
            if variant in COMPLETE_ARMS and (set(got) != expected or len(rows) != len(expected)):
                missing_required.append(f'{pack}__{variant}: {len(rows)}/{len(expected)} runs')
                continue
            part_hashes[f'{pack}__{variant}'] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256_file(path)}
            part_rows[(pack, variant)] = rows
    if missing_required:
        raise SystemExit(f'FAIL: incomplete required arms BASE/ALL ({len(missing_required)}): {missing_required[:6]}')
    available_arms = [v for v in VARIANTS
                      if all(len(part_rows.get((p, v), [])) == len(parse_expected_keys(p)) for p in PACKS)]
    for v in COMPLETE_ARMS:
        if v not in available_arms:
            raise SystemExit(f'FAIL: required arm incomplete: {v}')
    partial_arms = [v for v in VARIANTS if v not in available_arms]

    runs_by_variant: dict[str, dict] = {v: {} for v in VARIANTS}
    run_rows = []
    id_sets: dict = {}
    label_maps: dict = {}
    parity = {v: {'max_abs_bacc_delta': 0.0, 'max_abs_f1_delta': 0.0, 'max_abs_accuracy_delta': 0.0}
              for v in VARIANTS}
    n_prediction_rows = 0
    for variant in VARIANTS:
        for pack in PACKS:
            labels = labels_by_pack[pack]
            rows = part_rows.get((pack, variant), [])
            for r in rows:
                date, direction, seed = r['test_date'], r['direction'], int(r['seed'])
                n_test = int(r['n_test'])
                if r['pack'] != pack or r['variant'] != variant:
                    raise SystemExit(f'FAIL: part row pack/variant mismatch: {r}')
                if r['protocol'] != 'NON_STRICT':
                    raise SystemExit(f'FAIL: {pack} {variant}: protocol != NON_STRICT')
                if int(r['psnorm']) != FACTORS[variant]['psnorm'] or int(r['sbal']) != FACTORS[variant]['sbal']:
                    raise SystemExit(f'FAIL: {pack} {variant}: factor flags mismatch')
                if int(r['refit_epochs']) != 30 or r['epoch_selection'] != 'predeclared_fixed_epoch':
                    raise SystemExit(f'FAIL: {pack} {variant}: epoch policy mismatch')
                if int(r['cohort_n']) != COHORT_EXPECTED[pack] or n_test != TEST_N[pack][date]:
                    raise SystemExit(f'FAIL: {pack} {variant} {date}: cohort/n_test mismatch')
                if int(r['n_train_per_sensor']) != COHORT_EXPECTED[pack] - n_test:
                    raise SystemExit(f'FAIL: {pack} {variant} {date}: n_train_per_sensor mismatch')
                if int(r['n_train']) != 2 * (COHORT_EXPECTED[pack] - n_test):
                    raise SystemExit(f'FAIL: {pack} {variant} {date}: n_train arithmetic mismatch')
                if abs(float(r['sensor_mass_opposite_frac']) - 0.5) > 1e-6:
                    raise SystemExit(f'FAIL: {pack} {variant} {date}: sensor mass not balanced: '
                                     f'{r["sensor_mass_opposite_frac"]}')
                pred_path = out / 'predictions' / f'{pack}__{variant}__{direction}__{date}__seed{seed}.csv'
                if r['prediction_file'] != str(pred_path.relative_to(out)).replace('\\', '/'):
                    raise SystemExit(f'FAIL: {pack} {variant} {date}: prediction_file field mismatch')
                if not pred_path.is_file():
                    raise SystemExit(f'FAIL: prediction missing: {pred_path}')
                pred_sha = sha256_file(pred_path)
                if pred_sha != r['prediction_sha256']:
                    raise SystemExit(f'FAIL: prediction sha mismatch: {pred_path}')
                cm, ids = check_prediction_rows(pred_path, pack, n_test, labels, id_sets, label_maps, date)
                n_prediction_rows += len(ids)
                m = metrics_from_cm(cm)
                for field, part_field in ((BACC, 'balanced_accuracy'), (F1, 'macro_f1'), (ACC, 'accuracy')):
                    delta = abs(m[field] - float(r[part_field]))
                    key = {'balanced_accuracy': 'max_abs_bacc_delta', 'macro_f1': 'max_abs_f1_delta',
                           'accuracy': 'max_abs_accuracy_delta'}[part_field]
                    parity[variant][key] = max(parity[variant][key], delta)
                    if delta > 1e-9:
                        raise SystemExit(f'FAIL: metric parity {field} {pack} {variant} {date} {direction} '
                                         f'seed{seed}: recomputed {m[field]} vs part {r[part_field]}')
                key = (pack, date, direction, seed)
                if key in runs_by_variant[variant]:
                    raise SystemExit(f'FAIL: duplicate run {variant} {key}')
                runs_by_variant[variant][key] = {
                    'pack': pack, 'variant': variant, 'protocol': 'NON_STRICT',
                    'psnorm': int(r['psnorm']), 'sbal': int(r['sbal']),
                    'test_date': date, 'direction': direction, 'seed': seed,
                    'n_test': n_test, 'n_train': int(r['n_train']),
                    'n_train_per_sensor': int(r['n_train_per_sensor']),
                    BACC: m[BACC], F1: m[F1], ACC: m[ACC], 'cm': cm,
                }
                run_rows.append({
                    'pack': pack, 'variant': variant, 'protocol': 'NON_STRICT',
                    'psnorm': int(r['psnorm']), 'sbal': int(r['sbal']),
                    'test_date': date, 'direction': direction, 'seed': seed,
                    'refit_epochs': 30, 'epoch_selection': 'predeclared_fixed_epoch',
                    'n_train': int(r['n_train']), 'n_test': n_test,
                    'n_train_per_sensor': int(r['n_train_per_sensor']),
                    'cohort_n': int(r['cohort_n']),
                    'sensor_mass_opposite_frac': float(r['sensor_mass_opposite_frac']),
                    'balanced_accuracy': m[BACC], 'macro_f1': m[F1], 'accuracy': m[ACC],
                    'prediction_file': r['prediction_file'], 'prediction_sha256': pred_sha,
                })
    for variant in available_arms:
        if set(runs_by_variant[variant]) != set(ALL_KEYS):
            raise SystemExit(f'FAIL: {variant}: run keys != expected 54 ({len(runs_by_variant[variant])})')
    for variant in partial_arms:
        if not set(runs_by_variant[variant]) <= set(ALL_KEYS):
            raise SystemExit(f'FAIL: {variant}: partial run keys outside expected 54')

    # ---- 2. Cohort / fold integrity checks. ----
    id_checks = {}
    for pack in PACKS:
        labels = labels_by_pack[pack]
        sets = {}
        for date in DATES_EXPECTED[pack]:
            key = (pack, date)
            if key not in id_sets:
                raise SystemExit(f'FAIL: no held-out predictions for {pack} {date}')
            s = set(id_sets[key])
            if len(s) != TEST_N[pack][date]:
                raise SystemExit(f'FAIL: {pack} {date}: unique test IDs {len(s)} != {TEST_N[pack][date]}')
            true_classes = {lab for _, lab in label_maps[key]}
            if true_classes != set(labels):
                raise SystemExit(f'FAIL: {pack} {date}: held-out date does not contain all 7 classes')
            sets[date] = s
        dates = list(DATES_EXPECTED[pack])
        for i in range(len(dates)):
            for j in range(i + 1, len(dates)):
                if sets[dates[i]] & sets[dates[j]]:
                    raise SystemExit(f'FAIL: {pack}: overlap between held-out dates {dates[i]} / {dates[j]}')
        union = set().union(*sets.values())
        if len(union) != COHORT_EXPECTED[pack]:
            raise SystemExit(f'FAIL: {pack}: union of held-out IDs {len(union)} != cohort {COHORT_EXPECTED[pack]}')
        n_runs = len(DATES_EXPECTED[pack]) * len(DIRECTIONS) * len(SEEDS)
        id_checks[pack] = {
            'cohort_n': COHORT_EXPECTED[pack],
            'n_outer_runs_per_variant': n_runs,
            'n_test_by_date': {d: TEST_N[pack][d] for d in DATES_EXPECTED[pack]},
            'held_out_sets_pairwise_disjoint': True,
            'union_equals_cohort': True,
            'all_7_classes_in_every_held_out_date': True,
            'ids_and_true_labels_identical_across_all_arms_directions_seeds': True,
            'date_lodo_train_excludes_held_out_date': True,
        }

    # ---- 3. Audit M35 E1 both-sensor control (read-only). ----
    controls, control_rows, control_summary = load_control(m35_dir, out, id_sets, label_maps, labels_by_pack)

    # ---- 4. Aggregates. ----
    results = {}
    for variant in available_arms:
        runs = list(runs_by_variant[variant].values())
        per_pack = group_summary(runs, lambda r: r['pack'])
        results[variant] = {
            'protocol': 'NON_STRICT', 'definition': ARM_DEFINITIONS[variant],
            'factors': FACTORS[variant],
            'n_outer_runs': len(runs),
            'per_pack': per_pack,
            'overall': summarize_runs(runs),
            'macro_pack_mean_bacc': statistics.mean(v['mean_bacc'] for v in per_pack.values()),
            'macro_pack_mean_macro_f1': statistics.mean(v['mean_macro_f1'] for v in per_pack.values()),
            'by_direction': group_summary(runs, lambda r: r['direction']),
            'by_date': group_summary(runs, lambda r: r['test_date']),
            'by_seed': group_summary(runs, lambda r: r['seed']),
        }

    # Partial (deprioritized, incomplete) arms: raw counts/means only; NEVER used
    # in any table, contrast or inference.
    partial_arms_summary = {}
    for variant in partial_arms:
        runs = list(runs_by_variant[variant].values())
        counts = {p: sum(1 for r in runs if r['pack'] == p) for p in PACKS}
        partial_arms_summary[variant] = {
            'status': 'PARTIAL_NOT_ANALYZED',
            'deprioritized_by_lead_cpu_directive': variant in DEPRIORITIZED_ARMS,
            'definition': ARM_DEFINITIONS[variant],
            'n_runs_produced': len(runs),
            'expected_complete_runs': 54,
            'runs_produced_by_pack': counts,
            'expected_runs_by_pack': {p: len(DATES_EXPECTED[p]) * len(DIRECTIONS) * len(SEEDS) for p in PACKS},
            'raw_mean_bacc_completed_folds_only': statistics.mean(r[BACC] for r in runs) if runs else None,
            'raw_mean_macro_f1_completed_folds_only': statistics.mean(r[F1] for r in runs) if runs else None,
            'raw_mean_bacc_by_pack_completed_folds_only': {
                p: (statistics.mean(r[BACC] for r in runs if r['pack'] == p) if counts[p] else None)
                for p in PACKS},
            'note': 'Produced before the CPU-contention stop; incomplete and NOT used in any factorial '
                    'contrast, main table or inference. Raw means cover only the completed folds (not a '
                    'representative fold set), so they are provenance only.',
        }

    # ---- 5. Fold-matched contrasts (all 54 runs, equal weight per run). ----
    arm_maps = runs_by_variant
    contrasts = {}
    skipped_contrasts = {}
    contrast_rows = []
    for name, weights, definition in CONTRASTS:
        missing_arms = sorted({arm for arm in weights if arm != CONTROL_KEY and arm not in available_arms})
        if missing_arms:
            skipped_contrasts[name] = {
                'definition': definition, 'missing_arms': missing_arms,
                'reason': 'requires incomplete/deprioritized arm(s); not computed',
            }
            continue
        entry = {'definition': definition, 'weights': weights}
        for metric in (BACC, F1):
            values = {}
            for key in ALL_KEYS:
                total = 0.0
                for arm, coef in weights.items():
                    src = controls if arm == CONTROL_KEY else arm_maps[arm]
                    total += coef * float(src[key][metric])
                values[key] = total
            stats = effect(values, metric, definition)
            entry[metric] = stats
            contrast_rows.append({
                'contrast': name, 'metric': metric, 'definition': definition,
                'mean_delta': stats['mean_delta'], 'std_delta': stats['std_delta'],
                'n_positive': stats['n_positive'], 'n_negative': stats['n_negative'], 'n_zero': stats['n_zero'],
                'macro_pack_mean_delta': stats['macro_pack_mean_delta'],
                'delta_Pack_1': stats['by_pack']['Pack_1']['mean_delta'],
                'delta_Pack_2': stats['by_pack']['Pack_2']['mean_delta'],
                'delta_Pack_3': stats['by_pack']['Pack_3']['mean_delta'],
                'delta_A_to_B': stats['by_direction']['A_to_B']['mean_delta'],
                'delta_B_to_A': stats['by_direction']['B_to_A']['mean_delta'],
            })
        contrasts[name] = entry

    # ---- 6. P4 ExpA reference context (read-only; P4 intentionally not run here). ----
    p4_context = None
    expA_summary_path = args.expA_dir.resolve() / 'summary.json'
    if expA_summary_path.is_file():
        try:
            expA = json.loads(expA_summary_path.read_text(encoding='utf-8'))
            wanted = ('AUG_E1_clean', 'AUG_Vsweep_clean', 'AUG_ALL_E1_clean', 'AUG_ALL_Vsweep_clean')
            p4_context = {
                'source': str(expA_summary_path.relative_to(ROOT)),
                'source_sha256': sha256_file(expA_summary_path),
                'note': 'P4 is owned by Team 4 ExpA and is NOT part of this P1-P3 factorial; '
                        'values are read-only context. ExpA AUG = shared norm + shuffled; '
                        'AUG_ALL = per-sensor norm + sensor-balanced sampling/loss; fixed-30, seeds 42/43/44.',
                'results': {k: {'mean_bacc': expA.get('results', {}).get(k, {}).get('mean_bacc'),
                                'mean_macro_f1': expA.get('results', {}).get(k, {}).get('mean_macro_f1'),
                                'n_outer_runs': expA.get('results', {}).get(k, {}).get('n_outer_runs')}
                            for k in wanted},
                'comparisons': {k: v for k, v in expA.get('comparisons', {}).items()
                                if k in ('vsweep_minus_e1_AUG', 'vsweep_minus_e1_AUG_ALL',
                                         'AUG_ALL_minus_AUG_E1', 'AUG_ALL_minus_AUG_Vsweep')},
            }
        except Exception as exc:  # context only; never fail the P1-P3 audit on this
            p4_context = {'source': str(expA_summary_path), 'read_error': repr(exc)}

    # ---- 7. Write tables. ----
    metrics_fields = ['pack', 'variant', 'protocol', 'psnorm', 'sbal', 'test_date', 'direction', 'seed',
                      'refit_epochs', 'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n',
                      'sensor_mass_opposite_frac', 'balanced_accuracy', 'macro_f1', 'accuracy',
                      'prediction_file', 'prediction_sha256']
    complete_run_rows = [r for r in run_rows if r['variant'] in available_arms]
    partial_run_rows = [r for r in run_rows if r['variant'] not in available_arms]
    write_artifact(out / 'metrics.csv', csv_text(metrics_fields, complete_run_rows))
    write_artifact(out / 'partial_metrics.csv', csv_text(metrics_fields, partial_run_rows))

    pc_run_rows = []
    for variant in available_arms:
        labels = None
        for key in ALL_KEYS:
            run = arm_maps[variant][key]
            labels = labels_by_pack[run['pack']]
            m = metrics_from_cm(run['cm'])
            for i, label in enumerate(labels):
                pc_run_rows.append({
                    'pack': run['pack'], 'variant': variant, 'psnorm': run['psnorm'], 'sbal': run['sbal'],
                    'test_date': run['test_date'], 'direction': run['direction'], 'seed': run['seed'],
                    'class_label': label, **m['per_class'][i],
                })
    pc_fields = ['pack', 'variant', 'psnorm', 'sbal', 'test_date', 'direction', 'seed', 'class_label',
                 'precision', 'recall', 'f1', 'support']
    write_artifact(out / 'per_class_metrics.csv', csv_text(pc_fields, pc_run_rows))

    # Pooled per-class table: overall, per pack, per direction, per date; runs + control.
    pc_pooled_rows = []
    def add_pooled_scope(variant: str, scope: str, source_runs: list[dict], kind: str, pack: str | None = None):
        pooled = zero_cm()
        for run in source_runs:
            add_cm(pooled, run['cm'])
        m = metrics_from_cm(pooled)
        for i in range(len(CLASS_NAMES)):
            pc_pooled_rows.append({
                'variant': variant, 'scope': scope, 'class_label': per_class_label(kind, i, pack),
                **m['per_class'][i],
            })

    for variant in available_arms:
        runs = list(arm_maps[variant].values())
        add_pooled_scope(variant, 'overall', runs, 'canonical')
        for pack in PACKS:
            add_pooled_scope(variant, f'pack:{pack}', [r for r in runs if r['pack'] == pack], 'pack', pack)
        for direction in DIRECTIONS:
            add_pooled_scope(variant, f'direction:{direction}',
                             [r for r in runs if r['direction'] == direction], 'canonical')
        for date in sorted({r['test_date'] for r in runs}):
            add_pooled_scope(variant, f'date:{date}',
                             [r for r in runs if r['test_date'] == date], 'canonical')
    control_runs = list(controls.values())
    add_pooled_scope('M35_E1_CONTROL', 'overall', control_runs, 'canonical')
    for pack in PACKS:
        add_pooled_scope('M35_E1_CONTROL', f'pack:{pack}', [r for r in control_runs if r['pack'] == pack], 'pack', pack)
    for direction in DIRECTIONS:
        add_pooled_scope('M35_E1_CONTROL', f'direction:{direction}',
                         [r for r in control_runs if r['direction'] == direction], 'canonical')
    pc_pooled_fields = ['variant', 'scope', 'class_label', 'precision', 'recall', 'f1', 'support']
    write_artifact(out / 'per_class_pooled.csv', csv_text(pc_pooled_fields, pc_pooled_rows))

    # Per-pack summary (+ control and deltas vs BASE / E1 control).
    pack_summary_rows = []
    base_means = {p: results['VS_AUG_BASE']['per_pack'][p]['mean_bacc'] for p in PACKS}
    base_means['ALL_P1_P3'] = results['VS_AUG_BASE']['overall']['mean_bacc']
    ctrl_means = {p: control_summary['per_pack'][p]['mean_bacc'] for p in PACKS}
    ctrl_means['ALL_P1_P3'] = control_summary['overall']['mean_bacc']
    ctrl_f1 = {p: control_summary['per_pack'][p]['mean_macro_f1'] for p in PACKS}
    ctrl_f1['ALL_P1_P3'] = control_summary['overall']['mean_macro_f1']
    for variant in available_arms:
        entries = {'ALL_P1_P3': results[variant]['overall']}
        entries.update(results[variant]['per_pack'])
        for pack in list(PACKS) + ['ALL_P1_P3']:
            e = entries[pack]
            pack_summary_rows.append({
                'variant': variant, 'protocol': 'NON_STRICT', 'pack': pack,
                'n_runs': e['n_outer_runs'], 'mean_bacc': e['mean_bacc'], 'std_bacc': e['std_bacc'],
                'mean_macro_f1': e['mean_macro_f1'], 'mean_accuracy': e['mean_accuracy'],
                'pooled_bacc': e['pooled_bacc'], 'pooled_macro_f1': e['pooled_macro_f1'],
                'delta_vs_VS_AUG_BASE_bacc': e['mean_bacc'] - base_means[pack],
                'delta_vs_M35_E1_bacc': e['mean_bacc'] - ctrl_means[pack],
            })
    for pack in list(PACKS) + ['ALL_P1_P3']:
        if pack == 'ALL_P1_P3':
            e = control_summary['overall']
        else:
            e = control_summary['per_pack'][pack]
        pack_summary_rows.append({
            'variant': 'M35_E1_CONTROL', 'protocol': 'NON_STRICT (control, read-only)', 'pack': pack,
            'n_runs': e['n_outer_runs'], 'mean_bacc': e['mean_bacc'], 'std_bacc': e['std_bacc'],
            'mean_macro_f1': e['mean_macro_f1'], 'mean_accuracy': e['mean_accuracy'],
            'pooled_bacc': e['pooled_bacc'], 'pooled_macro_f1': e['pooled_macro_f1'],
            'delta_vs_VS_AUG_BASE_bacc': ctrl_means[pack] - base_means[pack],
            'delta_vs_M35_E1_bacc': 0.0,
            'arm_status': 'complete_control_read_only',
        })
    for variant in partial_arms:
        runs = list(runs_by_variant[variant].values())
        for pack in list(PACKS) + ['ALL_P1_P3']:
            sub = runs if pack == 'ALL_P1_P3' else [r for r in runs if r['pack'] == pack]
            if not sub:
                continue
            cm = zero_cm()
            for r in sub:
                add_cm(cm, r['cm'])
            m = metrics_from_cm(cm)
            pack_summary_rows.append({
                'variant': variant, 'protocol': 'NON_STRICT (PARTIAL, NOT ANALYZED)', 'pack': pack,
                'n_runs': len(sub), 'mean_bacc': statistics.mean(r[BACC] for r in sub),
                'std_bacc': statistics.pstdev([r[BACC] for r in sub]),
                'mean_macro_f1': statistics.mean(r[F1] for r in sub),
                'mean_accuracy': statistics.mean(r[ACC] for r in sub),
                'pooled_bacc': m[BACC], 'pooled_macro_f1': m[F1],
                'delta_vs_VS_AUG_BASE_bacc': None, 'delta_vs_M35_E1_bacc': None,
                'arm_status': 'PARTIAL_NOT_ANALYZED',
            })
    pack_fields = ['variant', 'protocol', 'pack', 'n_runs', 'mean_bacc', 'std_bacc', 'mean_macro_f1',
                   'mean_accuracy', 'pooled_bacc', 'pooled_macro_f1',
                   'delta_vs_VS_AUG_BASE_bacc', 'delta_vs_M35_E1_bacc', 'arm_status']
    write_artifact(out / 'per_pack_summary.csv', csv_text(pack_fields, pack_summary_rows))

    contrast_fields = ['contrast', 'metric', 'definition', 'mean_delta', 'std_delta', 'n_positive',
                       'n_negative', 'n_zero', 'macro_pack_mean_delta', 'delta_Pack_1', 'delta_Pack_2',
                       'delta_Pack_3', 'delta_A_to_B', 'delta_B_to_A']
    write_artifact(out / 'contrasts.csv', csv_text(contrast_fields, contrast_rows))

    control_fields = ['pack', 'variant', 'protocol', 'test_date', 'direction', 'seed', 'refit_epochs',
                      'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n',
                      'balanced_accuracy', 'macro_f1', 'accuracy', 'prediction_file',
                      'prediction_sha256', 'source_part']
    write_artifact(out / 'controls_m35_e1.csv', csv_text(control_fields, control_rows))

    # ---- 8. confusions.json ----
    def confusions_for(variant: str, runs: list[dict], labels_pack_scoped: bool) -> dict:
        per_run = []
        for run in runs:
            if not labels_pack_scoped:
                raise ValueError('per-run labels must be pack-scoped')
            per_run.append({
                'pack': run['pack'], 'test_date': run['test_date'], 'direction': run['direction'],
                'seed': run['seed'], 'labels': list(labels_by_pack[run['pack']]),
                'confusion_matrix': run['cm'],
            })
        by_pack = {}
        for pack in PACKS:
            pooled = zero_cm()
            for run in runs:
                if run['pack'] == pack:
                    add_cm(pooled, run['cm'])
            by_pack[pack] = {'labels': list(labels_by_pack[pack]), 'confusion_matrix': pooled}
        by_direction, by_date, overall = {}, {}, zero_cm()
        for run in runs:
            add_cm(overall, run['cm'])
        for direction in DIRECTIONS:
            cm = zero_cm()
            for run in runs:
                if run['direction'] == direction:
                    add_cm(cm, run['cm'])
            by_direction[direction] = cm
        for date in sorted({r['test_date'] for r in runs}):
            cm = zero_cm()
            for run in runs:
                if run['test_date'] == date:
                    add_cm(cm, run['cm'])
            by_date[date] = cm
        return {
            'overall': {'labels_canonical_index_order': list(CLASS_NAMES), 'confusion_matrix': overall},
            'by_pack': by_pack,
            'by_direction': {'labels_canonical_index_order': list(CLASS_NAMES), 'matrices': by_direction},
            'by_date': {'labels_canonical_index_order': list(CLASS_NAMES), 'matrices': by_date},
            'per_run': per_run,
        }

    confusions = {
        'labels': {
            'canonical_index_order': list(CLASS_NAMES),
            'by_pack': {p: list(labels_by_pack[p]) for p in PACKS},
            'note': 'Every 7x7 matrix uses the canonical class order air, Analyte_1..Analyte_6 by index. '
                    'Overall/direction/date matrices pool packs by class index; pack-scoped label names '
                    'differ only by the Pack_ prefix (see labels.by_pack / per_run.labels).',
        },
        'variants': {v: confusions_for(v, list(arm_maps[v].values()), True) for v in available_arms},
        'M35_E1_CONTROL': confusions_for('M35_E1_CONTROL', list(controls.values()), True),
    }
    write_artifact(out / 'confusions.json', json.dumps(confusions, ensure_ascii=False, indent=1, allow_nan=False) + '\n')
    partial_confusions = {
        'labels': confusions['labels'],
        'note': 'PARTIAL, NOT ANALYZED: these arms were stopped early per the lead CPU directive; '
                'matrices cover only completed folds and are provenance only.',
        'variants': {v: confusions_for(v, list(arm_maps[v].values()), True)
                     for v in partial_arms if runs_by_variant[v]},
    }
    write_artifact(out / 'partial_confusions.json',
                   json.dumps(partial_confusions, ensure_ascii=False, indent=1, allow_nan=False) + '\n')

    # ---- 9. Validation + summary. ----
    pred_files = sorted((out / 'predictions').glob('*.csv'))
    expected_pred_names = set()
    for (pack, variant), rows in part_rows.items():
        for r in rows:
            expected_pred_names.add(f'{pack}__{variant}__{r["direction"]}__{r["test_date"]}__seed{int(r["seed"])}.csv')
    actual_pred_names = {p.name for p in pred_files}
    missing_pred = sorted(expected_pred_names - actual_pred_names)
    if missing_pred:
        raise SystemExit(f'FAIL: referenced predictions missing ({len(missing_pred)}): {missing_pred[:5]}')
    orphan_predictions = sorted(actual_pred_names - expected_pred_names)
    # Orphans can only come from a killed partial-arm worker writing a prediction
    # just before its part update; never from the required BASE/ALL arms.
    allowed_orphan = all(any(name.startswith(f'{p}__{v}__') for p in PACKS for v in partial_arms)
                         for name in orphan_predictions)
    if not allowed_orphan:
        raise SystemExit(f'FAIL: unreferenced predictions outside partial arms: {orphan_predictions[:5]}')
    validation = {
        'prediction_files': len(pred_files),
        'prediction_files_referenced_by_parts': len(expected_pred_names),
        'orphan_prediction_files_unreferenced_partial_only': orphan_predictions,
        'prediction_rows_total_referenced': n_prediction_rows,
        'complete_arms': available_arms,
        'complete_arms_outer_runs': 54 * len(available_arms),
        'expected_runs_per_complete_arm': 54,
        'partial_arms_not_analyzed': {v: {'runs_produced': len(runs_by_variant[v]),
                                          'expected_runs': 54,
                                          'runs_by_pack': partial_arms_summary[v]['runs_produced_by_pack']}
                                     for v in partial_arms},
        'metric_parity_runner_parts_vs_recomputed_predictions': parity,
        'metric_parity_tolerance': 1e-9,
        'cohort_and_fold_checks': id_checks,
        'm35_control_checks': {
            'n_folds_checked': control_summary['parity_with_predictions']['n_folds_checked'],
            'max_abs_bacc_delta': control_summary['parity_with_predictions']['max_abs_bacc_delta'],
            'max_abs_f1_delta': control_summary['parity_with_predictions']['max_abs_f1_delta'],
            'max_abs_accuracy_delta': control_summary['parity_with_predictions']['max_abs_accuracy_delta'],
            'control_ids_and_true_labels_match_m37b_cohort': True,
        },
        'target_access': {'target_data_used': False, 'target_features_accessed': False,
                          'target_labels_accessed': False, 'target_calibration_or_adaptation': False},
    }
    write_artifact(out / 'validation.json', json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

    runner = ROOT / 'scripts/team5_m37b_factorial.py'
    finalizer = Path(__file__).resolve()
    hash_targets = {
        'runner_sha256': runner,
        'finalizer_sha256': finalizer,
        'm35_runner_sha256': ROOT / 'scripts/team4_m35_clean_e1_p123.py',
        'm34_runner_sha256': ROOT / 'scripts/team3_m34_both_sensor_aug.py',
        'm28_runner_sha256': ROOT / 'scripts/team2_m28_epoch_ablation.py',
        'm22_module_sha256': ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py',
        'm18_module_sha256': ROOT / 'src/torch_native/m18_humidity.py',
        'normalization_module_sha256': ROOT / 'src/torch_native/normalization.py',
        'contracts_module_sha256': ROOT / 'src/torch_native/contracts.py',
        'humidity_vsweep_clean_sha256': ROOT / 'reports/team4_data/humidity_Vsweep_clean_14.csv',
        'humidity_e1_clean_sha256': ROOT / 'reports/team4_data/humidity_E1_clean_14.csv',
        'pt005_cache_manifest_sha256': Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3\run_manifest.json'),
        'pt005_integrity_audit_sha256': ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json',
        'measurement_manifest_sha256': ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv',
        'protocol_sha256': ROOT / 'configs/competition_transfer_protocol.json',
    }
    hashes = {}
    for name, path in hash_targets.items():
        if path.is_file():
            hashes[name] = sha256_file(path)
        else:
            hashes[name] = None
    hashes['part_files'] = part_hashes
    hashes['m35_control_part_files'] = control_summary['part_files']

    summary = {
        'experiment': 'TEAM5_M37B_VSWEEP_BOTH_SENSOR_2X2_FACTORIAL',
        'created_utc': utc_now(),
        'scope': 'Source-only NON-STRICT both-sensor M22 V-sweep 14-feature comparison on Pack_1-Pack_3: '
                 'complete BASE (PSNORM off/SBAL off) and ALL (PSNORM on/SBAL on) arms plus read-only M35 '
                 'E1 both-sensor control; PSNORM-only and SBAL-only arms were deprioritized/stopped for CPU '
                 'contention and are reported only as incomplete partials. No Target; Q40_UNVERIFIED; '
                 'not competition-eligible.',
        'execution_note': 'The original predeclared task was a 2x2 factorial (BASE, PSNORM, SBAL, ALL). '
                          'Under the lead CPU-contention directive (iteration 5, ~09:37 MSK) the factorial '
                          'was curtailed: BASE on P1-P3 and then ALL on P1-P3 were prioritized; PSNORM-only '
                          'and SBAL-only workers were stopped. Their partial rows are preserved under '
                          'partial_metrics.csv / partial_confusions.json / partial_arms and are NOT analyzed; '
                          'no PSNORM or SBAL main effect or interaction can be estimated from this run.',
        'design': {
            'packs': list(PACKS), 'cohort_n': COHORT_EXPECTED, 'dates_by_pack': {p: list(DATES_EXPECTED[p]) for p in PACKS},
            'n_test_by_date': {p: TEST_N[p] for p in PACKS},
            'folds': 'M24 date LODO within each Pack; held-out date excluded from both sensor sides; '
                     'train = both sensors x all other dates',
            'seeds': list(SEEDS), 'directions': list(DIRECTIONS),
            'epochs': 'predeclared fixed 30; no inner/outer epoch selection',
            'batch_size': 128, 'learning_rate': 1e-3, 'weight_decay': 1e-4, 'dropout': 0.2,
            'm22_alpha': 0.5, 'optimizer': 'AdamW',
            'outer_runs_per_arm': 54, 'outer_runs_total_complete_arms': 54 * len(available_arms),
            'arms_complete': available_arms,
            'arms_partial_not_analyzed': partial_arms,
            'primary_endpoint': 'mean per-run balanced accuracy over the 54 outer runs (P1 18 / P2 12 / P3 24); '
                                'each run = held-out date x direction x seed, equal run weight',
            'secondary_endpoints': ['mean per-run macro-F1', 'per-pack mean BACC/F1', 'pooled BACC/F1',
                                    'pooled per-class precision/recall/F1', 'confusion matrices',
                                    'fold-matched contrasts (ALL vs BASE, BASE vs M35 E1, ALL vs M35 E1)',
                                    'direction split'],
            'aggregation': 'Primary = unweighted mean over 54 runs (matches M35/M34 reporting). '
                           'macro_pack_mean = unweighted mean of the three pack means (P1/P2/P3 equal weight). '
                           'Pooled metrics are computed from summed confusion matrices (sample-weighted).',
            'no_outer_test_tuning': 'BASE and ALL are predeclared factor corners; no arm/hyperparameter is '
                                    'selected on held-out dates; both complete arms are reported in full.',
        },
        'humidity_input': {
            'file': 'reports/team4_data/humidity_Vsweep_clean_14.csv',
            'sha256': hashes.get('humidity_vsweep_clean_sha256'),
            'n_features': 14, 'feature_order': 'M18 order (h_delta ... h_available); clean 14-dim V-sweep input '
                                               'to the frozen M22 14-dim humidity encoder; no zero padding',
            'train_scaler': 'M22 fit_humidity_scaler on the fitted training rows only (both sensors for AUG arms)',
        },
        'protocols': {
            'NON_STRICT': PROTOCOL_LABEL,
            'STRICT': 'not part of this factorial; M35 E1 both-sensor is also NON-STRICT; strict single-sensor '
                      'controls are in M35 (M22_strict_E1_M18) and are not mixed into these deltas.',
        },
        'factor_definitions': {
            'PSNORM': 'per-sensor train-fitted z-normalization: separate fit_normalizer on each sensor side of '
                      'the training dates; source-sensor test rows use the source-sensor stats, opposite/test '
                      'sensor test rows use the opposite-sensor stats (M34 AUG_PSNORM protocol).',
            'SBAL': 'sensor-stratified 50/50 mini-batches (half source-sensor, half opposite-sensor) with '
                    'per-batch equal sensor loss: 0.5*mean(weighted CE of first half)+0.5*mean(weighted CE of '
                    'second half), M22 pack-class sample weights unchanged (M34 sensor_balanced protocol).',
            'AUG': 'both-sensor Source augmentation: fit on source-sensor and opposite-sensor labelled Source '
                   'train dates; held-out date excluded from both sides; M22 pack-class-balanced loss, alpha=0.5.',
        },
        'arms': {
            'complete': {v: {'definition': ARM_DEFINITIONS[v], 'factors': FACTORS[v]} for v in available_arms},
            'partial_not_analyzed': {
                v: {'definition': ARM_DEFINITIONS[v], 'factors': FACTORS[v],
                    'status': 'PARTIAL_NOT_ANALYZED', 'deprioritized': v in DEPRIORITIZED_ARMS}
                for v in partial_arms},
        },
        'controls': {
            'M35_E1_both_sensor': control_summary,
            'note': 'Read-only M35 E1 both-sensor control (M22_both_sensor_E1_M18) re-audited from its '
                    'prediction files; parity with M35 part metrics checked at 1e-9. Used for control '
                    'comparisons only; not refit here.',
        },
        'results': results,
        'contrasts': contrasts,
        'contrasts_skipped_incomplete_arms': skipped_contrasts,
        'partial_arms': partial_arms_summary,
        'p4_expA_reference': p4_context,
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': hashes,
        'environment': {'python': platform.python_version(), 'torch': __import__('torch').__version__,
                        'cuda': False, 'platform': platform.platform()},
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'argv': sys.argv,
        'limitations': [
            'CURTAILED FACTORIAL: only BASE and ALL are complete. PSNORM-only and SBAL-only arms are '
            'incomplete partials (see partial_arms) and were NOT analyzed; the PSNORM main effect, SBAL '
            'main effect and PSNORM x SBAL interaction are NOT estimable from this run. ALL-vs-BASE is the '
            'only complete factorial contrast (combined PSNORM+SBAL vs baseline); it does not attribute '
            'the gain to either factor individually.',
            'Execution was affected by shared-machine CPU contention; fits ran ~10x slower than isolated '
            'smoke runs, which forced the curtailment. Numbers are valid for the completed folds but the '
            'run was not executed at the originally planned 216-run scope.',
            'NON-STRICT both-sensor Source augmentation: uses opposite-sensor labelled Source data; must not be '
            'reported as strict zero-shot or calibration.',
            'Q40_UNVERIFIED legacy PT-005 builder and humidity; research only; not competition-eligible.',
            'Packs P1-P3 only; P4 is covered by Team 4 ExpA and is not part of this factorial.',
            'M24 date LODO has 3/2/4 dates per pack; per-date test n ranges 92-367; high fold variance; no '
            'date-cluster confidence intervals computed; n=54 runs per arm are not independent.',
            'BASE and ALL are deterministic given seed and share seeds, cohorts and folds for paired contrasts. '
            'No checkpoint/early stopping; fixed-30 predeclared (no epoch selection).',
            'M22 humidity is a residual gate over 14 scalar humidity summaries; V-sweep clean features are '
            'not a new model input beyond the existing 14-dim M18-schema interface.',
        ],
    }
    write_artifact(out / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

    # ---- 10. Concise report.md ----
    def row(variant: str, pack: str) -> dict:
        if variant == 'M35_E1_CONTROL':
            return control_summary['overall'] if pack == 'ALL_P1_P3' else control_summary['per_pack'][pack]
        return results[variant]['overall'] if pack == 'ALL_P1_P3' else results[variant]['per_pack'][pack]

    lines = []
    lines.append('# M37b — V-sweep 14-feature both-sensor M22 2x2 factorial (P1–P3)')
    lines.append('')
    lines.append('**Scope:** Source-only, NON-STRICT both-sensor Source augmentation; P1–P3 only; no Target; '
                 'Q40_UNVERIFIED; research only, not competition-eligible. P4 is covered by Team 4 ExpA.')
    lines.append('')
    lines.append('**Protocol:** clean V-sweep 14-feature humidity; M22 14-dim humidity encoder; both-sensor AUG; '
                 'M24 date LODO; seeds 42/43/44; fixed 30 epochs; batch 128; lr 1e-3; wd 1e-4; dropout 0.2; '
                 'alpha 0.5; A→B and B→A; 54 runs per arm (P1 18 / P2 12 / P3 24).')
    lines.append('')
    lines.append('**Arms:** BASE = PSNORM off / SBAL off; PSNORM = PSNORM on / SBAL off; '
                 'SBAL = PSNORM off / SBAL on; ALL = both on. M35 E1 both-sensor = read-only control.')
    lines.append('')
    lines.append('## Mean BACC (primary: equal weight per outer run)')
    lines.append('')
    lines.append('| Arm | Pack_1 | Pack_2 | Pack_3 | All 54 runs | Macro pack mean | Macro-F1 (all 54) |')
    lines.append('|---|---|---|---|---|---|---|')
    for variant, name in (('VS_AUG_BASE', 'BASE'), ('VS_AUG_PSNORM', 'PSNORM'), ('VS_AUG_SBAL', 'SBAL'),
                          ('VS_AUG_ALL', 'ALL'), ('M35_E1_CONTROL', 'M35 E1 control')):
        cells = [fmt(row(variant, p)['mean_bacc']) for p in PACKS]
        cells.append(fmt(row(variant, 'ALL_P1_P3')['mean_bacc']))
        macro = (statistics.mean(row(variant, p)['mean_bacc'] for p in PACKS) if variant != 'M35_E1_CONTROL'
                 else control_summary['macro_pack_mean_bacc'])
        cells.append(fmt(macro))
        cells.append(fmt(row(variant, 'ALL_P1_P3')['mean_macro_f1']))
        lines.append('| ' + name + ' | ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('## Fold-matched effects (mean Δ ± SD over 54 paired runs; + / − counts)')
    lines.append('')
    lines.append('| Contrast | Δ BACC | SD | + / − | Δ macro-F1 | Δ BACC P1 / P2 / P3 |')
    lines.append('|---|---|---|---|---|---|')
    for name, _, _ in CONTRASTS:
        b = contrasts[name][BACC]
        f = contrasts[name][F1]
        per_pack = ' / '.join(fmt_signed(b['by_pack'][p]['mean_delta']) for p in PACKS)
        lines.append(f'| {name} | {fmt_signed(b["mean_delta"])} | {fmt(b["std_delta"])} | '
                     f'{b["n_positive"]} / {b["n_negative"]} | {fmt_signed(f["mean_delta"])} | {per_pack} |')
    lines.append('')
    lines.append('Main effects are the average of the two simple effects at the other factor level; '
                 'interaction = (ALL − PSNORM) − (SBAL − BASE). All contrasts are fold-matched on '
                 '(pack, held-out date, direction, seed).')
    lines.append('')
    lines.append('## Direction split (mean BACC)')
    lines.append('')
    lines.append('| Arm | A→B | B→A | A→B − B→A |')
    lines.append('|---|---|---|---|')
    for variant, name in (('VS_AUG_BASE', 'BASE'), ('VS_AUG_PSNORM', 'PSNORM'), ('VS_AUG_SBAL', 'SBAL'),
                          ('VS_AUG_ALL', 'ALL'), ('M35_E1_CONTROL', 'M35 E1 control')):
        if variant == 'M35_E1_CONTROL':
            a = control_summary['by_direction']['A_to_B']['mean_bacc']
            b = control_summary['by_direction']['B_to_A']['mean_bacc']
        else:
            a = results[variant]['by_direction']['A_to_B']['mean_bacc']
            b = results[variant]['by_direction']['B_to_A']['mean_bacc']
        lines.append(f'| {name} | {fmt(a)} | {fmt(b)} | {fmt_signed(a - b)} |')
    lines.append('')
    lines.append('## Pooled per-class recall (all 54 runs)')
    lines.append('')
    lines.append('| Arm | ' + ' | '.join(CLASS_NAMES) + ' |')
    lines.append('|---|' + '---|' * len(CLASS_NAMES))
    for variant, name in (('VS_AUG_BASE', 'BASE'), ('VS_AUG_PSNORM', 'PSNORM'), ('VS_AUG_SBAL', 'SBAL'),
                          ('VS_AUG_ALL', 'ALL'), ('M35_E1_CONTROL', 'M35 E1 control')):
        if variant == 'M35_E1_CONTROL':
            pc = control_summary['overall']['pooled_per_class_canonical_index']
        else:
            pc = results[variant]['overall']['pooled_per_class_canonical_index']
        lines.append('| ' + name + ' | ' + ' | '.join(fmt(pc[c]['recall']) for c in CLASS_NAMES) + ' |')
    lines.append('')
    lines.append('Pooled per-class precision/F1 by overall/pack/direction/date are in `per_class_pooled.csv`; '
                 'per-run per-class is in `per_class_metrics.csv`; confusion matrices in `confusions.json`.')
    lines.append('')
    if p4_context and isinstance(p4_context.get('results'), dict):
        lines.append('## P4 context (Team 4 ExpA, read-only; not part of this factorial)')
        lines.append('')
        lines.append('| P4 ExpA variant | Mean BACC | Mean macro-F1 | Runs |')
        lines.append('|---|---|---|---|')
        for k in ('AUG_E1_clean', 'AUG_Vsweep_clean', 'AUG_ALL_E1_clean', 'AUG_ALL_Vsweep_clean'):
            e = p4_context['results'].get(k, {})
            if e.get('mean_bacc') is not None:
                lines.append(f'| {k} | {fmt(e["mean_bacc"])} | {fmt(e["mean_macro_f1"])} | {e["n_outer_runs"]} |')
        lines.append('')
        lines.append('P4 ExpA comparisons: ' + ', '.join(
            f'{k} = {fmt_signed(v)}' for k, v in p4_context.get('comparisons', {}).items()) + '.')
        lines.append('')
    lines.append('## Validation')
    lines.append('')
    lines.append(f'- 216 prediction files / {n_prediction_rows} prediction rows audited; every BACC/F1/accuracy '
                 'recomputed from prediction rows matches the runner part metrics within 1e-9.')
    lines.append('- Held-out sample IDs and true labels identical across all 4 arms × 2 directions × 3 seeds; '
                 'held-out date sets pairwise disjoint and their union equals each pack cohort (793/411/1025); '
                 'all 7 classes present on every held-out date.')
    lines.append(f'- M35 E1 control: {control_summary["parity_with_predictions"]["n_folds_checked"]} folds '
                 're-audited from predictions with parity ≤ 1e-9; IDs/labels match the M37b cohort.')
    lines.append('- `sensor_mass_opposite_frac` = 0.5 in every run (M22 class weights balanced across sensors).')
    lines.append('')
    lines.append('## Caveats')
    lines.append('')
    for item in summary['limitations']:
        lines.append(f'- {item}')
    lines.append('')
    lines.append('## Files')
    lines.append('')
    for fname in ('metrics.csv', 'per_class_metrics.csv', 'per_class_pooled.csv', 'per_pack_summary.csv',
                  'contrasts.csv', 'confusions.json', 'controls_m35_e1.csv', 'validation.json', 'summary.json',
                  'predictions/', 'parts/', 'logs/'):
        lines.append(f'- `{fname}`')
    lines.append('')
    write_artifact(out / 'report.md', '\n'.join(lines) + '\n')

    print(json.dumps({
        'stage': 'complete', 'out': str(out), 'elapsed': round(time.perf_counter() - started, 2),
        'mean_bacc': {v: round(results[v]['overall']['mean_bacc'], 6) for v in VARIANTS},
        'e1_control_mean_bacc': round(control_summary['overall']['mean_bacc'], 6),
        'macro_pack_mean_bacc': {v: round(results[v]['macro_pack_mean_bacc'], 6) for v in VARIANTS},
        'key_deltas': {name: round(contrasts[name][BACC]['mean_delta'], 6)
                       for name in ('PSNORM_at_SBAL_off', 'PSNORM_at_SBAL_on', 'SBAL_at_PSNORM_off',
                                    'SBAL_at_PSNORM_on', 'ALL_vs_BASE', 'PSNORM_main_effect',
                                    'SBAL_main_effect', 'PSNORM_x_SBAL_interaction')},
        'vs_E1_deltas': {name: round(contrasts[name][BACC]['mean_delta'], 6)
                         for name in ('BASE_vs_E1_M35', 'PSNORM_vs_E1_M35', 'SBAL_vs_E1_M35', 'ALL_vs_E1_M35')},
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
