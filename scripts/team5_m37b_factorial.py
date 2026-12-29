"""M37b (Team 5, Transfer Learning Researcher) — minimal 2x2 factorial for
both-sensor Source augmentation on P1-P3: clean V-sweep 14-feature M22.

Question: given the clean M18-order 14-feature V-sweep humidity available for
P1-P3 and the M35 E1 both-sensor baseline, do PSNORM (per-sensor train-fitted
normalization) and SBAL (sensor-stratified 50/50 batches + per-batch equal
sensor loss) help the both-sensor protocol, and do they combine (ALL)?

Design (predeclared, identical folds/cohorts/seeds for all four arms):
  * PT-005 source cohorts P1 793 / P2 411 / P3 1025 (same as M35);
  * M24 date LODO folds: P1 3 dates, P2 2 dates, P3 4 dates;
  * seeds 42/43/44, predeclared fixed 30 epochs, batch 128, lr 1e-3, wd 1e-4,
    dropout 0.2, alpha 0.5 (M22), both directions A->B and B->A;
  * 54 outer runs per arm (P1 18, P2 12, P3 24); 216 runs total;
  * humidity: clean M18-schema 14-feature V-sweep file
    reports/team4_data/humidity_Vsweep_clean_14.csv (clean 14-dim input to the
    frozen M22 14-dim humidity encoder; no zero padding);
  * factors: PSNORM off/on (shared vs per-sensor train-fitted normalizer),
    SBAL off/on (shuffled batches vs sensor-stratified 50/50 batches with
    per-batch equal sensor loss). All other choices fixed.
  Arms:
    VS_AUG_BASE    PSNORM off, SBAL off
    VS_AUG_PSNORM  PSNORM on,  SBAL off
    VS_AUG_SBAL    PSNORM off, SBAL on
    VS_AUG_ALL     PSNORM on,  SBAL on

Protocol labels (do not merge):
  * All four arms are NON-STRICT both-sensor Source augmentation: fitted on both
    sensor sides of the labelled Source train dates; the held-out date is
    excluded from both sensor sides. No Target data/features/labels accessed.
    Uses opposite-sensor labelled Source data -> NOT strict zero-shot and NOT
    calibration.
  * M35 E1 both-sensor (M22_both_sensor_E1_M18) is the read-only control
    baseline from artifacts/team4_m35 (same cohorts/folds/seeds/fixed30); it is
    parsed by scripts/team5_m37b_finalize.py, not refit here.
  * P4 is intentionally not run here; P4 clean V-sweep AUG / ALL are covered by
    Team 4 ExpA (artifacts/team4_expA).

Cohort loading and preprocessing reuse M35 (scripts/team4_m35_clean_e1_p123.py)
so cohorts/folds/seeds/PT-005 cache are identical; fitting reuses M34
(scripts/team3_m34_both_sensor_aug.py::fit_predict_aug), the same fit core used
by P4 ExpA. This script only reads source-side artifacts and writes under
--out (default artifacts/team5_m37b). No Target, no git writes, Q40_UNVERIFIED,
not competition-eligible.

Usage (one invocation may cover any subset of packs/variants; parts and
predictions are unique per pack/variant/fold, safe for parallel invocations):
  python scripts/team5_m37b_factorial.py --packs Pack_1 --variants VS_AUG_BASE VS_AUG_PSNORM
Finalizer: scripts/team5_m37b_finalize.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

import team3_m34_both_sensor_aug as m34  # noqa: E402
import team4_m35_clean_e1_p123 as m35  # noqa: E402

PACKS = ('Pack_1', 'Pack_2', 'Pack_3')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025}
DATES_EXPECTED = {
    'Pack_1': ('2026-10-06', '2026-10-07', '2026-10-08'),
    'Pack_2': ('2026-10-12', '2026-10-13'),
    'Pack_3': ('2026-10-16', '2026-10-17', '2026-10-18', '2026-10-19'),
}
SEEDS = (42, 43, 44)
DIRECTIONS = ('A_to_B', 'B_to_A')
CLEAN_VSWEEP = ROOT / 'reports/team4_data/humidity_Vsweep_clean_14.csv'
CLEAN_E1 = ROOT / 'reports/team4_data/humidity_E1_clean_14.csv'
DEFAULT_OUT = ROOT / 'artifacts/team5_m37b'

# 2x2 factorial: PSNORM = per-sensor train-fitted normalization; SBAL =
# sensor-stratified 50/50 batches + per-batch equal sensor loss.
VARIANTS = ('VS_AUG_BASE', 'VS_AUG_PSNORM', 'VS_AUG_SBAL', 'VS_AUG_ALL')
SPECS = {
    'VS_AUG_BASE': {'humidity': 'vsweep', 'norm': 'shared', 'sampling': 'shuffled',
                    'sensor_weight': 'equal', 'psnorm': 0, 'sbal': 0},
    'VS_AUG_PSNORM': {'humidity': 'vsweep', 'norm': 'per_sensor', 'sampling': 'shuffled',
                      'sensor_weight': 'equal', 'psnorm': 1, 'sbal': 0},
    'VS_AUG_SBAL': {'humidity': 'vsweep', 'norm': 'shared', 'sampling': 'sensor_balanced',
                    'sensor_weight': 'equal', 'psnorm': 0, 'sbal': 1},
    'VS_AUG_ALL': {'humidity': 'vsweep', 'norm': 'per_sensor', 'sampling': 'sensor_balanced',
                   'sensor_weight': 'equal', 'psnorm': 1, 'sbal': 1},
}
PROTOCOL = 'NON_STRICT'
PROTOCOL_LABEL = ('NON-STRICT both-sensor Source augmentation: fitted on BOTH sensor sides of labelled '
                  'Source train dates; held-out date excluded from both sensor sides; no Target; '
                  'NOT strict zero-shot, NOT calibration.')

PART_FIELDS = [
    'pack', 'variant', 'protocol', 'psnorm', 'sbal', 'test_date', 'direction', 'seed',
    'refit_epochs', 'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n',
    'sensor_mass_opposite_frac', 'balanced_accuracy', 'macro_f1', 'accuracy',
    'prediction_file', 'prediction_sha256',
]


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


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    """Local BACC / macro-F1 / accuracy / per-class / confusion (no sklearn)."""
    yt = y_true.tolist()
    yp = y_pred.tolist()
    n_cls = len(labels)
    cm = [[0] * n_cls for _ in range(n_cls)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    per_class = {}
    recs, f1s = [], []
    for c in range(n_cls):
        tp = cm[c][c]
        support = sum(cm[c])
        predicted = sum(cm[r][c] for r in range(n_cls))
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[labels[c]] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': support}
        recs.append(recall)
        f1s.append(f1)
    return {
        'n': len(yt),
        'balanced_accuracy': sum(recs) / n_cls,
        'macro_f1': sum(f1s) / n_cls,
        'accuracy': sum(cm[c][c] for c in range(n_cls)) / len(yt),
        'confusion_matrix': cm,
        'per_class': per_class,
    }


def check_vsweep_inputs(packs: tuple[str, ...], path: Path) -> dict:
    """Fail-closed readiness checks for the clean V-sweep 14-feature humidity."""
    if not path.is_file():
        raise SystemExit(f'NOT_READY: clean V-sweep humidity file missing: {path}')
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f'NOT_READY: clean V-sweep humidity file is empty: {path}')
    by_pack: dict[str, list[dict]] = {p: [] for p in packs}
    for row in rows:
        if row.get('pack') in by_pack:
            by_pack[row['pack']].append(row)
    summary = {}
    for pack in packs:
        prows = by_pack[pack]
        expected = 2 * COHORT_EXPECTED[pack]
        if len(prows) != expected:
            raise SystemExit(f'NOT_READY: {pack}: V-sweep clean rows {len(prows)} != {expected}')
        keys = {(r['sample_id'], r['sensor']) for r in prows}
        if len(keys) != expected:
            raise SystemExit(f'NOT_READY: {pack}: duplicate (sample_id, sensor) in V-sweep clean rows')
        bad_flag = [r for r in prows if str(r.get('v_selection_status', '')).strip() != 'ok']
        bad_rows = [r for r in prows if int(float(r.get('v_selected_rows', '0') or 0)) <= 0]
        if bad_flag or bad_rows:
            raise SystemExit(f'NOT_READY: {pack}: v_selection_status/v_selected_rows failures '
                             f'({len(bad_flag)}/{len(bad_rows)})')
        summary[pack] = {'rows': len(prows), 'v_selection_status_all_ok': True,
                         'v_selected_rows_positive': True}
    return {'path': str(path), 'sha256': sha256_file(path), 'size': path.stat().st_size,
            'per_pack': summary, 'columns': len(rows[0])}


def emit(log_path: Path | None, payload: dict) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    print(line, flush=True)
    if log_path is not None:
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')


def main() -> int:
    parser = argparse.ArgumentParser(description='M37b V-sweep 14-feature both-sensor 2x2 factorial (P1-P3).')
    parser.add_argument('--packs', nargs='+', default=list(PACKS), choices=PACKS)
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--dates', nargs='+', default=None,
                        help='optional date filter (smoke-test only; full run uses all M24 dates)')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--humidity', type=Path, default=CLEAN_VSWEEP)
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.fixed_epochs != 30 or args.batch_size != 128:
        raise SystemExit('REFUSE: M37b protocol is predeclared fixed 30 epochs / batch 128; '
                         'do not change it within this factorial.')
    if args.dates is not None and (args.seeds != list(SEEDS) or len(args.packs) != 3):
        # Explicitly a smoke/partial invocation; finalizer rejects incomplete artifacts.
        pass
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'predictions').mkdir(exist_ok=True)
    (out / 'parts').mkdir(exist_ok=True)
    (out / 'logs').mkdir(exist_ok=True)
    tag = f'{utc_now().replace(":", "").replace("-", "")}_{"_".join(args.packs)}__{"_".join(args.variants)}__{__import__("os").getpid()}'
    log_path = out / 'logs' / f'run_{tag}.log'
    if log_path.exists():
        raise SystemExit(f'REFUSE: log exists: {log_path}')
    emit(log_path, {'stage': 'start', 'utc': utc_now(), 'packs': args.packs, 'variants': args.variants,
                    'seeds': args.seeds, 'dates_filter': args.dates, 'fixed_epochs': args.fixed_epochs,
                    'batch_size': args.batch_size, 'threads': args.threads,
                    'humidity_file': str(args.humidity), 'out': str(out), 'argv': sys.argv})

    clean = m35.load_clean_humidity(tuple(args.packs), args.humidity.resolve())
    vs_info = check_vsweep_inputs(tuple(args.packs), args.humidity.resolve())
    emit(log_path, {'stage': 'humidity_ready', 'sha256': clean['sha256'],
                    'rows': clean['flags']['rows'], 'per_pack_rows': {p: len(clean['by_pack'][p]) for p in args.packs},
                    'vsweep_checks': vs_info['per_pack'], 'elapsed': round(time.perf_counter() - started, 1)})

    fit_args = argparse.Namespace(fixed_epochs=args.fixed_epochs, batch_size=args.batch_size,
                                  patience=args.patience, threads=args.threads)
    for pack in args.packs:
        data = m35.load_pack(pack, clean, args.threads)
        if data['unique_dates'] != list(DATES_EXPECTED[pack]):
            raise RuntimeError(f'{pack}: unexpected dates {data["unique_dates"]}')
        dates = list(data['unique_dates'])
        if args.dates is not None:
            unknown = [d for d in args.dates if d not in dates]
            if unknown:
                raise SystemExit(f'REFUSE: unknown dates for {pack}: {unknown}')
            dates = [d for d in dates if d in args.dates]
        # Both-sensor fitting core is shared with P4 ExpA (M34); it reads the
        # V-sweep humidity table under 'humidity_by_sensor_vsweep'.
        data_m34 = {**data, 'humidity_by_sensor_vsweep': data['humidity_by_sensor']}
        class_order = data['class_order']
        emit(log_path, {'stage': 'cohort_ready', 'pack': pack, 'n': len(data['common_ids']),
                        'dates': data['unique_dates'], 'run_dates': dates,
                        'n_test_by_date': {d: sum(1 for x in data['dates'] if x == d) for d in data['unique_dates']},
                        'elapsed': round(time.perf_counter() - started, 1)})
        for variant in args.variants:
            spec = SPECS[variant]
            part_path = out / 'parts' / f'{pack}__{variant}.csv'
            if part_path.exists():
                raise SystemExit(f'REFUSE: part exists (no overwrite): {part_path}')
            rows: list[dict] = []
            for test_date in dates:
                train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
                test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
                test_ids = [data['common_ids'][i] for i in test_indices]
                y_test = data['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long))
                for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
                    for seed in args.seeds:
                        res = m34.fit_predict_aug(data_m34, spec, train_sensor, test_sensor,
                                                  train_indices, test_indices, seed, fit_args)
                        pred = res['pred'].to(dtype=torch.long)
                        payload = metric_payload(y_test, pred, class_order)
                        pred_name = f'{pack}__{variant}__{direction}__{test_date}__seed{seed}.csv'
                        pred_path = out / 'predictions' / pred_name
                        if pred_path.exists():
                            raise SystemExit(f'REFUSE: prediction exists (no overwrite): {pred_path}')
                        with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                            writer = csv.writer(stream)
                            writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                            for sid, t, p in zip(test_ids, y_test.tolist(), pred.tolist()):
                                writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                        rows.append({
                            'pack': pack, 'variant': variant, 'protocol': PROTOCOL,
                            'psnorm': spec['psnorm'], 'sbal': spec['sbal'],
                            'test_date': test_date, 'direction': direction, 'seed': seed,
                            'refit_epochs': args.fixed_epochs, 'epoch_selection': 'predeclared_fixed_epoch',
                            'n_train': res['n_train'], 'n_test': res['n_test'],
                            'n_train_per_sensor': res['n_per_sensor'], 'cohort_n': len(data['common_ids']),
                            'sensor_mass_opposite_frac': round(float(res['sensor_mass_frac_opposite']), 9),
                            'balanced_accuracy': payload['balanced_accuracy'],
                            'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                            'prediction_file': f'predictions/{pred_name}',
                            'prediction_sha256': sha256_file(pred_path),
                        })
                        buffer = io.StringIO()
                        writer = csv.DictWriter(buffer, fieldnames=PART_FIELDS)
                        writer.writeheader()
                        writer.writerows(rows)
                        tmp = part_path.with_suffix('.csv.tmp')
                        tmp.write_text(buffer.getvalue(), encoding='utf-8')
                        tmp.replace(part_path)
                        emit(log_path, {'stage': 'fold_done', 'pack': pack, 'variant': variant,
                                        'test_date': test_date, 'direction': direction, 'seed': seed,
                                        'bacc': round(payload['balanced_accuracy'], 6),
                                        'elapsed': round(time.perf_counter() - started, 1)})
            mean_bacc = sum(r['balanced_accuracy'] for r in rows) / len(rows)
            emit(log_path, {'stage': 'variant_done', 'pack': pack, 'variant': variant,
                            'n_runs': len(rows), 'mean_bacc': round(mean_bacc, 6),
                            'elapsed': round(time.perf_counter() - started, 1)})
    emit(log_path, {'stage': 'run_complete', 'out': str(out), 'elapsed': round(time.perf_counter() - started, 1)})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
