"""Team3 M31 — P1/P2 epoch-policy generalization (fixed-30 vs repeated-inner vs M24 selected).

PREDECLARATION (written before any M31 fit was run; Source-only; no Target).

Scope
-----
PT-005 paired V-cycle Source cache (fingerprint 50d14f5d67895cc3), Packs 1 and 2
(cohorts 793 / 411 paired IDs), M24 Pack-local date-held-out folds, candidates
M22 (residual humidity gate + M22 sqrt pack-class loss) and M13 (mask-aware MLP,
no humidity), seeds 42/43/44, both directions A->B and B->A.
Humidity is V-sweep-only: the 14-dim v_h_* adapter subset from
`reports/team2_data/v_sweep_humidity_features.csv` (same adapter as Team3 M30),
fed to the M22 14-dim humidity branch. It is NOT the M18/E1 h_* 14-feature
schema and must not be compared numerically with M18/E1 humidity. M13 uses no
humidity. Every fit uses only Source TRAIN rows; outer TEST rows are used only
for the post-fit metric and are never used for epoch/hyperparameter selection.
All numbers are Q40_UNVERIFIED Source OOF research; not competition-eligible.

Epoch policies (all four are predeclared and all are reported; no policy is
selected using outer TEST metrics)
--------------------------------------------------------------------------
1. fixed30: every outer refit trains for exactly 30 epochs (no validation).
2. m24_selected: the frozen M24 protocol. For each (outer TEST date, direction,
   seed, candidate): inner leave-one-date-out over the dates in outer TRAIN;
   each inner fit uses max_epochs=30 with inner-date validation; refit epochs =
   `select_refit_epoch(inner_best_epochs, fallback_epochs=30)` = lower median
   (lower of the two values when two inner dates exist). If outer TRAIN has
   fewer than two dates there is no inner fold -> fallback 30.
3. repeated_inner_pooled (primary repeated-inner rule): for each Pack x
   candidate, pool the inner best epochs of ALL M24-protocol inner LODO runs
   (all outer folds x both directions x 3 seeds x inner validation dates;
   P1 = 3*2*3*2 = 36 values; P2 = 0 because every outer TRAIN has one date),
   take the lower median via `select_refit_epoch`, and refit every outer fold
   with that single epoch count. Fallback 30 when no inner runs exist.
   Disclosed cross-fold dependence: inner validation dates from other outer
   folds can include the current fold's outer TEST date; the pooled number is
   a protocol-level epoch budget computed only from Source inner validation
   labels (never from outer TEST predictions/labels), not a per-fold choice.
4. repeated_inner_outerfold (secondary, strictly leakage-free sensitivity):
   for each Pack x candidate x (outer TEST date, direction), pool the inner
   best epochs from that outer fold only (3 seeds x inner validation dates;
   P1 = 6 values; P2 = 0) and take the lower median; all three seeds are then
   refit with that count. Every value comes from outer TRAIN inner folds only.
   Fallback 30 when no inner runs exist.

For Pack_2 every outer TRAIN contains a single date, so there is no inner LODO
fold: m24_selected, repeated_inner_pooled and repeated_inner_outerfold all fall
back to 30 epochs and are the same refit as fixed30 (identical predictions by
construction; rows are still reported separately with the fallback rules).
Batch size 128, patience 6, Adam lr 1e-3, wd 1e-4, dropout 0.2 (M22/M13 M24
training budget). Fixed-30 is a predeclared schedule, not selection on outer
TEST.

Two modes:
  * default: run one (Pack, candidate) into --run-dir, writing per-run metrics,
    per-class metrics, confusions, inner-epoch diagnostics, epoch_policy.json,
    summary.json and prediction CSVs into --pred-dir.
  * --combine: merge all run dirs under --root into combined metrics/confusions/
    per-class files and summary.json (predictions already live in --root/predictions).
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

import team_m25_source_attribution_runner as attr  # noqa: E402
from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.nested_source_cv import FIXED_EPOCH_FALLBACK, select_refit_epoch  # noqa: E402
from src.torch_native.preprocessing.pt005_cache_reader import load_pt005_source_train_batch  # noqa: E402
from src.torch_native.source_plan import build_source_train_plan_from_measurements  # noqa: E402
from src.torch_native.target_eval import (  # noqa: E402
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
)

PACKS = ('Pack_1', 'Pack_2')
CANDIDATES = ('M22', 'M13')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411}
SEEDS = (42, 43, 44)
DIRECTIONS = (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A'))
POLICIES = ('fixed30', 'm24_selected', 'repeated_inner_pooled', 'repeated_inner_outerfold')
EPOCH_CAP = 30
BATCH_SIZE = 128
PATIENCE = 6
LR = 1e-3
WD = 1e-4
DROPOUT = 0.2
V_SWEEP = ROOT / 'reports/team2_data/v_sweep_humidity_features.csv'
# Same V-sweep-only 14-dim adapter subset as Team3 M30 (M22 humidity branch).
V_H_FEATURES = (
    'v_h_delta', 'v_h_air_baseline', 'v_h_analyte_median', 'v_h_purge_median', 'v_h_air_median',
    'v_h_purge_coverage', 'v_h_analyte_coverage', 'v_h_air_coverage', 'v_h_overall_coverage',
    'v_h_reliability', 'v_h_available', 'v_h_purge_count', 'v_h_analyte_count', 'v_h_air_count',
)
PT005_CACHE = Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3')
PT005_AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
MEASUREMENT_MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
PROTOCOL = ROOT / 'configs/competition_transfer_protocol.json'
MANIFEST_DIR = ROOT / 'data/processed/pt004_7class_pack_manifests'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
M24_DIRS = {
    'Pack_1': ROOT / 'artifacts/m24_pack_1_m22_packlocal_source_cv_20261228',
    'Pack_2': ROOT / 'artifacts/m24_pack_2_m22_packlocal_source_cv_20261228',
}
DEFAULT_ROOT = ROOT / 'artifacts/team3_m31'


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f'REFUSE: artifact exists (no overwrite): {path}')
    path.write_text(text, encoding='utf-8')


def write_new_json(path: Path, payload: object) -> None:
    write_new(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv_new(path: Path, rows: list[dict], fields: list[str]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    write_new(path, buffer.getvalue())


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_pack(pack: str) -> dict:
    """PT-005 paired V-cycle cohort + 14-dim V-sweep-only v_h_* adapter (Team3 M30 convention)."""
    manifest_path = MANIFEST_DIR / f'{pack}.csv'
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    excluded = tuple(str(v) for v in protocol.get('exclude_dates_from_primary_cv', {}).get(pack, []))
    metadata = read_measurement_metadata_without_labels(MEASUREMENT_MANIFEST)
    primary = [r for r in metadata if r.get('pack') == pack and str(r.get('primary_cv_eligible', '')).strip().lower() == 'true']
    primary_ids = {r['sample_id'] for r in primary}
    labels = {r['sample_id']: r for r in read_source_measurement_rows(MEASUREMENT_MANIFEST, expected_source_ids=primary_ids)}
    measurements = [{**r, **labels[r['sample_id']]} for r in primary]
    plan = build_source_train_plan_from_measurements(measurements, pack=pack, excluded_dates=excluded, plan_id=f'TEAM3_M31_{pack}_PT005_plan')
    cache_manifest = json.loads((PT005_CACHE / 'run_manifest.json').read_text(encoding='utf-8'))
    fingerprint = str(cache_manifest['run_fingerprint'])
    batches = {}
    for sensor in ('A', 'B'):
        batches[sensor] = load_pt005_source_train_batch(
            PT005_CACHE, plan, sensor=sensor, expected_run_fingerprint=fingerprint, audit_report_path=PT005_AUDIT,
        ).batch
    v_rows = [r for r in read_csv(V_SWEEP) if r['pack'] == pack]
    v_ids = {r['sample_id'] for r in v_rows}
    if not v_ids <= primary_ids:
        raise RuntimeError(f'{pack}: v-sweep humidity contains IDs outside the primary-eligible manifest cohort')
    if len(v_ids) != COHORT_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: expected {COHORT_EXPECTED[pack]} v-sweep IDs, got {len(v_ids)}')
    v_by_key = {}
    for r in v_rows:
        values = []
        for name in V_H_FEATURES:
            raw = r.get(name)
            if raw is None or raw == '':
                raise RuntimeError(f'{pack}: empty v-sweep humidity field {name} for {r["sample_id"]}/{r["sensor"]}')
            value = float(raw)
            if not math.isfinite(value):
                raise RuntimeError(f'{pack}: non-finite v-sweep humidity {name} for {r["sample_id"]}/{r["sensor"]}')
            values.append(value)
        v_by_key[(r['sample_id'], r['sensor'])] = values
    index = {s: {sid: i for i, sid in enumerate(batches[s].sample_ids)} for s in ('A', 'B')}
    common_ids = sorted(set(index['A']) & set(index['B']) & {sid for sid, _ in v_by_key})
    if len(common_ids) != COHORT_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: expected {COHORT_EXPECTED[pack]} pairs, got {len(common_ids)}')
    date_by_id = {r['sample_id']: r['measurement_date'] for r in primary}
    dates = [str(date_by_id[sid]) for sid in common_ids]
    unique_dates = sorted(set(dates))
    class_order = pack_class_order(pack)
    x_by_sensor, mask_by_sensor = {}, {}
    for sensor in ('A', 'B'):
        idx = torch.tensor([index[sensor][sid] for sid in common_ids], dtype=torch.long)
        x_by_sensor[sensor] = batches[sensor].features.index_select(0, idx).contiguous()
        mask_by_sensor[sensor] = batches[sensor].feature_masks.index_select(0, idx).contiguous()
    y = batches['A'].labels.index_select(0, torch.tensor([index['A'][sid] for sid in common_ids], dtype=torch.long))
    y_b = batches['B'].labels.index_select(0, torch.tensor([index['B'][sid] for sid in common_ids], dtype=torch.long))
    if not torch.equal(y, y_b):
        raise RuntimeError(f'{pack}: A/B labels differ')
    for date in unique_dates:
        present = {class_order[int(v)] for sid, v in zip(common_ids, y.tolist()) if date_by_id[sid] == date}
        if present != set(class_order):
            raise RuntimeError(f'{pack}: date {date} lacks classes')
    humidity_by_sensor = {s: [v_by_key[(sid, s)] for sid in common_ids] for s in ('A', 'B')}
    return {
        'pack': pack, 'class_order': class_order, 'common_ids': common_ids, 'y': y,
        'dates': dates, 'unique_dates': unique_dates, 'x_by_sensor': x_by_sensor,
        'mask_by_sensor': mask_by_sensor, 'humidity_by_sensor': humidity_by_sensor,
        'manifest_path': manifest_path, 'pt005_fingerprint': fingerprint,
        'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
        'a_loaded': len(batches['A'].sample_ids), 'b_loaded': len(batches['B'].sample_ids),
        'n_dates_per_class_check': True,
    }


def metrics_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    metric = compute_classification_metrics(y_true, y_pred, require_all_true_classes=True)
    precision = metric.per_class_precision.double()
    recall = metric.per_class_recall.double()
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall).clamp_min(1e-12), torch.zeros_like(precision))
    matrix = metric.confusion_matrix
    support = matrix.sum(dim=1)
    return {
        'n': int(y_true.numel()),
        'balanced_accuracy': float(metric.balanced_accuracy.item()),
        'macro_f1': float(f1.mean().item()),
        'accuracy': float(torch.diagonal(matrix).sum().item() / matrix.sum().item()),
        'labels': list(labels),
        'confusion_matrix': matrix.tolist(),
        'per_class': {
            labels[i]: {
                'precision': float(precision[i].item()), 'recall': float(recall[i].item()),
                'f1': float(f1[i].item()), 'support': int(support[i].item()),
            } for i in range(len(labels))
        },
    }


def fit_outer(candidate: str, data: dict, train_sensor: str, test_sensor: str,
              train_indices: list[int], test_indices: list[int], seed: int,
              epochs: int) -> dict:
    res = attr.fit_predict(
        candidate, data, data['pack'], train_sensor, test_sensor, train_indices, test_indices,
        seed, max_epochs=epochs, batch_size=BATCH_SIZE, patience=PATIENCE,
        lr=LR, wd=WD, dropout=DROPOUT, inner_validation=None, perm_train=None, perm_test=None,
    )
    y_test = data['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long))
    payload = metrics_payload(y_test, res['pred'], data['class_order'])
    return {'pred': res['pred'], 'payload': payload, 'n_train': res['n_train']}


def run_one(pack: str, candidate: str, args) -> dict:
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    run_dir = args.run_dir.resolve()
    pred_dir = args.pred_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in run_dir.iterdir() if p.name not in {'run.log'}]
    if unexpected:
        raise SystemExit(f'REFUSE: run dir not fresh: {unexpected[:8]}')
    seed_list = tuple(args.seeds)

    data = load_pack(pack)
    load_seconds = round(time.perf_counter() - started, 2)
    print(json.dumps({'stage': 'cohort_ready', 'pack': pack, 'candidate': candidate, 'n': len(data['common_ids']),
                      'dates': data['unique_dates'], 'elapsed': load_seconds}), flush=True)
    class_order = data['class_order']
    dates = data['dates']
    unique_dates = data['unique_dates']

    # ---- Phase A: M24-protocol inner LODO runs (only used for epoch selection) ----
    inner_rows = []
    inner_epochs_by_outer = defaultdict(list)   # (test_date, direction, seed) -> [best_epoch]
    inner_epochs_by_fold = defaultdict(list)    # (test_date, direction) -> [best_epoch] (outerfold pooling)
    inner_epochs_all = []
    inner_seconds = 0.0
    for test_date in unique_dates:
        train_indices = [i for i, d in enumerate(dates) if d != test_date]
        inner_dates = sorted({dates[i] for i in train_indices})
        if len(inner_dates) < 2:
            # M24 rule: leave-one-date-out inner validation needs >=2 dates in outer TRAIN.
            # With one date (Pack_2) there is no valid inner fold -> fallback 30.
            inner_dates = []
        for direction, train_sensor, test_sensor in DIRECTIONS:
            for seed in seed_list:
                for inner_date in inner_dates:
                    inner_train = [i for i in train_indices if dates[i] != inner_date]
                    inner_val = [i for i in train_indices if dates[i] == inner_date]
                    t0 = time.perf_counter()
                    res = attr.fit_predict(
                        candidate, data, pack, train_sensor, test_sensor, inner_train, inner_val, seed,
                        max_epochs=EPOCH_CAP, batch_size=BATCH_SIZE, patience=PATIENCE,
                        lr=LR, wd=WD, dropout=DROPOUT,
                        inner_validation={'indices': inner_val}, perm_train=None, perm_test=None,
                    )
                    inner_seconds += time.perf_counter() - t0
                    epoch = int(res['best_epoch'])
                    inner_epochs_by_outer[(test_date, direction, seed)].append(epoch)
                    inner_epochs_by_fold[(test_date, direction)].append(epoch)
                    inner_epochs_all.append(epoch)
                    inner_rows.append({
                        'candidate': candidate, 'pack': pack, 'outer_test_date': test_date,
                        'direction': direction, 'seed': seed,
                        'train_sensor': train_sensor, 'inner_validation_date': inner_date,
                        'inner_max_epochs': EPOCH_CAP, 'best_epoch': epoch,
                        'best_validation_bacc': float(res['best_validation_balanced_accuracy']),
                    })
        print(json.dumps({'stage': 'inner_fold_done', 'pack': pack, 'candidate': candidate, 'test_date': test_date,
                          'n_inner_runs': len(inner_rows), 'elapsed': round(time.perf_counter() - started, 1)}), flush=True)

    # ---- Phase B: predeclared policy epoch counts (computed from inner runs only) ----
    if inner_epochs_all:
        pooled_epochs, pooled_rule = select_refit_epoch(inner_epochs_all, fallback_epochs=FIXED_EPOCH_FALLBACK)
        pooled_rule = 'repeated_inner_pooled_lower_median_inner_best_epoch'
    else:
        pooled_epochs, pooled_rule = FIXED_EPOCH_FALLBACK, 'repeated_inner_pooled_fallback_no_inner_folds'
    policy_epochs = {}
    policy_rule = {}
    m24_detail = {}
    outerfold_detail = {}
    for test_date in unique_dates:
        train_indices = [i for i, d in enumerate(dates) if d != test_date]
        inner_dates = sorted({dates[i] for i in train_indices})
        for direction, _, _ in DIRECTIONS:
            if inner_epochs_by_fold[(test_date, direction)]:
                of_epoch, _ = select_refit_epoch(inner_epochs_by_fold[(test_date, direction)], fallback_epochs=FIXED_EPOCH_FALLBACK)
                of_rule = 'repeated_inner_outerfold_lower_median_inner_best_epoch'
            else:
                of_epoch, of_rule = FIXED_EPOCH_FALLBACK, 'repeated_inner_outerfold_fallback_no_inner_folds'
            outerfold_detail[f'{test_date}|{direction}'] = {
                'n_inner_epochs': len(inner_epochs_by_fold[(test_date, direction)]),
                'inner_best_epochs': inner_epochs_by_fold[(test_date, direction)],
                'pooled_epoch': of_epoch, 'rule': of_rule,
            }
            for seed in seed_list:
                key = (test_date, direction, seed)
                if inner_epochs_by_outer[key]:
                    m24_epoch, m24_rule = select_refit_epoch(inner_epochs_by_outer[key], fallback_epochs=FIXED_EPOCH_FALLBACK)
                else:
                    m24_epoch, m24_rule = FIXED_EPOCH_FALLBACK, 'fixed_epoch_fallback'
                m24_detail[f'{test_date}|{direction}|seed{seed}'] = {
                    'n_inner_epochs': len(inner_epochs_by_outer[key]),
                    'inner_best_epochs': inner_epochs_by_outer[key],
                    'refit_epochs': m24_epoch, 'rule': m24_rule,
                }
                policy_epochs[('fixed30', test_date, direction, seed)] = EPOCH_CAP
                policy_rule['fixed30'] = 'predeclared_fixed_30_epochs'
                policy_epochs[('m24_selected', test_date, direction, seed)] = m24_epoch
                policy_rule['m24_selected'] = 'lower_median_inner_best_epoch_per_outer_fold_seed'
                policy_epochs[('repeated_inner_pooled', test_date, direction, seed)] = pooled_epochs
                policy_rule['repeated_inner_pooled'] = pooled_rule
                policy_epochs[('repeated_inner_outerfold', test_date, direction, seed)] = of_epoch
                policy_rule['repeated_inner_outerfold'] = of_rule

    epoch_policy = {
        'candidate': candidate, 'pack': pack,
        'predeclaration': (
            'Epoch counts are computed before any outer refit and from inner-validation runs only; '
            'outer TEST predictions/labels are never used. fixed30 is predeclared; m24_selected is the '
            'frozen M24 lower-median rule; repeated_inner_pooled pools all inner best epochs across '
            'outer folds x directions x seeds and takes the lower median; repeated_inner_outerfold '
            'pools within each (outer TEST date, direction) across seeds x inner dates. fallback=30 '
            'when no inner folds exist.'
        ),
        'fixed_epoch_fallback': FIXED_EPOCH_FALLBACK,
        'inner_max_epochs': EPOCH_CAP,
        'pooled_epochs': {'value': pooled_epochs, 'n_inner_epochs': len(inner_epochs_all),
                          'inner_best_epochs': inner_epochs_all, 'rule': pooled_rule},
        'm24_selected': {'rule': policy_rule['m24_selected'], 'detail': m24_detail},
        'repeated_inner_outerfold': {'rule': policy_rule['repeated_inner_outerfold'], 'detail': outerfold_detail},
        'fixed30': {'rule': policy_rule['fixed30'], 'value': EPOCH_CAP},
        'outerfold_epochs_by_fold': {k: v['pooled_epoch'] for k, v in outerfold_detail.items()},
        'm24_refit_epochs_by_outer': {k: v['refit_epochs'] for k, v in m24_detail.items()},
    }

    # ---- Phase C: outer refits for all predeclared policies (dedup identical refits) ----
    metric_rows, per_class_rows, confusion_runs = [], [], []
    fit_cache = {}
    outer_seconds = 0.0
    new_fits = 0
    for test_date in unique_dates:
        train_indices = [i for i, d in enumerate(dates) if d != test_date]
        test_indices = [i for i, d in enumerate(dates) if d == test_date]
        test_ids = [data['common_ids'][i] for i in test_indices]
        for direction, train_sensor, test_sensor in DIRECTIONS:
            for seed in seed_list:
                for policy in args.policies:
                    epochs = int(policy_epochs[(policy, test_date, direction, seed)])
                    rule = policy_rule[policy]
                    cache_key = (direction, test_date, seed, epochs)
                    if cache_key in fit_cache:
                        res = fit_cache[cache_key]
                        reused = True
                    else:
                        t0 = time.perf_counter()
                        res = fit_outer(candidate, data, train_sensor, test_sensor, train_indices, test_indices, seed, epochs)
                        outer_seconds += time.perf_counter() - t0
                        fit_cache[cache_key] = res
                        reused = False
                        new_fits += 1
                    payload = res['payload']
                    pred_file = f'{pack}__{candidate}__{policy}__{direction}__{test_date}__seed{seed}.csv'
                    pred_path = pred_dir / pred_file
                    if pred_path.exists():
                        raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
                    with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['pack', 'candidate', 'policy', 'direction', 'test_date', 'seed',
                                         'sample_id', 'true_label', 'predicted_label', 'correct'])
                        for sid, t, p in zip(test_ids, data['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long)).tolist(), res['pred'].tolist()):
                            writer.writerow([pack, candidate, policy, direction, test_date, seed, sid,
                                             class_order[t], class_order[p], int(t == p)])
                    metric_rows.append({
                        'pack': pack, 'candidate': candidate, 'policy': policy,
                        'feature_source': 'pt005', 'humidity_mode': 'V-sweep-only v_h_* 14-dim adapter',
                        'cohort_n': len(data['common_ids']), 'test_date': test_date, 'direction': direction,
                        'seed': seed, 'refit_epochs': epochs, 'epoch_rule': rule,
                        'reused_identical_refit': int(reused),
                        'n_train': res['n_train'], 'n_test': len(test_indices),
                        'balanced_accuracy': payload['balanced_accuracy'], 'macro_f1': payload['macro_f1'],
                        'accuracy': payload['accuracy'],
                        'prediction_file': str(pred_path.relative_to(ROOT)).replace('\\', '/'),
                    })
                    for label in class_order:
                        row = payload['per_class'][label]
                        per_class_rows.append({
                            'pack': pack, 'candidate': candidate, 'policy': policy,
                            'test_date': test_date, 'direction': direction, 'seed': seed,
                            'class_label': label, **row,
                        })
                    confusion_runs.append({
                        'pack': pack, 'candidate': candidate, 'policy': policy,
                        'test_date': test_date, 'direction': direction, 'seed': seed,
                        'labels': class_order, 'confusion_matrix': payload['confusion_matrix'],
                    })
            print(json.dumps({'stage': 'outer_fold_done', 'pack': pack, 'candidate': candidate,
                              'test_date': test_date, 'direction': direction,
                              'bacc': {r['policy']: round(r['balanced_accuracy'], 6) for r in metric_rows
                                       if r['test_date'] == test_date and r['direction'] == direction and r['seed'] == seed_list[0]},
                              'elapsed': round(time.perf_counter() - started, 1)}), flush=True)

    metric_fields = ['pack', 'candidate', 'policy', 'feature_source', 'humidity_mode', 'cohort_n', 'test_date',
                     'direction', 'seed', 'refit_epochs', 'epoch_rule', 'reused_identical_refit', 'n_train', 'n_test',
                     'balanced_accuracy', 'macro_f1', 'accuracy', 'prediction_file']
    write_csv_new(run_dir / 'metrics.csv', metric_rows, metric_fields)
    pc_fields = ['pack', 'candidate', 'policy', 'test_date', 'direction', 'seed', 'class_label',
                 'precision', 'recall', 'f1', 'support']
    write_csv_new(run_dir / 'per_class_metrics.csv', per_class_rows, pc_fields)
    write_new_json(run_dir / 'confusions.json', {'labels': class_order, 'runs': confusion_runs})
    inner_fields = ['candidate', 'pack', 'outer_test_date', 'direction', 'seed', 'train_sensor',
                    'inner_validation_date', 'inner_max_epochs', 'best_epoch', 'best_validation_bacc']
    write_csv_new(run_dir / 'inner_epoch_diagnostics.csv', inner_rows, inner_fields)
    write_new_json(run_dir / 'epoch_policy.json', epoch_policy)

    # ---- run-level aggregates ----
    results = {}
    for policy in args.policies:
        sub = [r for r in metric_rows if r['policy'] == policy]
        pc = [r for r in per_class_rows if r['policy'] == policy]
        agg_cm = [[0] * 7 for _ in range(7)]
        for entry in confusion_runs:
            if entry['policy'] == policy:
                for i in range(7):
                    for j in range(7):
                        agg_cm[i][j] += entry['confusion_matrix'][i][j]
        results[policy] = {
            'n_outer_runs': len(sub),
            'n_distinct_refits': len({(r['test_date'], r['direction'], r['seed'], r['refit_epochs']) for r in sub}),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
            'by_direction': {d: {
                'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d),
            } for d in ('A_to_B', 'B_to_A')},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)}
                        for dt in sorted({r['test_date'] for r in sub})},
            'by_seed': {str(s): statistics.mean(r['balanced_accuracy'] for r in sub if r['seed'] == s) for s in seed_list},
            'mean_refit_epochs': statistics.mean(r['refit_epochs'] for r in sub),
            'min_refit_epochs': min(r['refit_epochs'] for r in sub),
            'max_refit_epochs': max(r['refit_epochs'] for r in sub),
            'per_class': {label: {
                'precision': statistics.mean(r['precision'] for r in pc if r['class_label'] == label),
                'recall': statistics.mean(r['recall'] for r in pc if r['class_label'] == label),
                'f1': statistics.mean(r['f1'] for r in pc if r['class_label'] == label),
            } for label in class_order},
            'aggregate_confusion_matrix': agg_cm,
        }
    comparisons = {}
    for policy in args.policies:
        if policy == 'fixed30':
            continue
        comparisons[f'{policy}_minus_fixed30'] = results[policy]['mean_bacc'] - results['fixed30']['mean_bacc']
    if 'm24_selected' in results:
        comparisons['repeated_inner_pooled_minus_m24_selected'] = results['repeated_inner_pooled']['mean_bacc'] - results['m24_selected']['mean_bacc']
        comparisons['repeated_inner_outerfold_minus_m24_selected'] = results['repeated_inner_outerfold']['mean_bacc'] - results['m24_selected']['mean_bacc']
    hashes = {
        'runner_sha256': sha256_file(Path(__file__).resolve()),
        'v_sweep_humidity_sha256': sha256_file(V_SWEEP),
        'pt005_cache_manifest_sha256': data['pt005_cache_manifest_sha256'],
        'pt005_integrity_audit_sha256': sha256_file(PT005_AUDIT),
        'source_manifest_sha256': sha256_file(data['manifest_path']),
        'measurement_manifest_sha256': sha256_file(MEASUREMENT_MANIFEST),
        'protocol_sha256': sha256_file(PROTOCOL),
        'm13_script_sha256': sha256_file(M13_SCRIPT),
        'm22_module_sha256': sha256_file(M22_MODULE),
        'm18_module_sha256': sha256_file(M18_MODULE),
        'm24_summary_sha256': sha256_file(M24_DIRS[pack] / 'summary.json'),
        'm24_metrics_sha256': sha256_file(M24_DIRS[pack] / 'metrics.csv'),
        'pt005_run_fingerprint': data['pt005_fingerprint'],
    }
    run_summary = {
        'experiment': 'TEAM3_M31_EPOCH_POLICY_P1P2',
        'created_utc': utc_now(), 'pack': pack, 'candidate': candidate,
        'feature_source': 'PT-005 paired V-cycle Source cache',
        'humidity_source': str(V_SWEEP.relative_to(ROOT)),
        'humidity_adapter': {
            'features': list(V_H_FEATURES),
            'note': '14-dim V-sweep-only v_h_* adapter subset fed to the M22 14-dim humidity branch (Team3 M30 convention); NOT the M18/E1 14-feature schema; no M18/E1 humidity used.',
        },
        'cohort': {'n': len(data['common_ids']), 'dates': unique_dates, 'a_loaded': data['a_loaded'], 'b_loaded': data['b_loaded']},
        'protocol': {
            'folds': 'M24 Pack-local date-held-out Source CV (leave-one-Source-date-out)',
            'seeds': list(seed_list), 'directions': ['A_to_B', 'B_to_A'],
            'candidates': [candidate], 'policies': list(args.policies),
            'fixed_budget': {'batch_size': BATCH_SIZE, 'lr': LR, 'weight_decay': WD, 'dropout': DROPOUT,
                             'patience': PATIENCE, 'epoch_cap': EPOCH_CAP, 'm22_alpha': attr.M22_ALPHA},
            'epoch_policy_note': 'All epoch counts are predeclared/derived from inner-validation folds only; no outer TEST used for selection.',
        },
        'epoch_policy': epoch_policy,
        'results': results, 'comparisons': comparisons,
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': hashes,
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'cuda': torch.cuda.is_available(), 'threads': args.threads},
        'timing': {
            'load_seconds': load_seconds,
            'inner_seconds': round(inner_seconds, 2),
            'outer_seconds': round(outer_seconds, 2),
            'elapsed_seconds': round(time.perf_counter() - started, 2),
            'inner_fits': len(inner_rows), 'new_outer_fits': new_fits,
            'outer_metric_rows': len(metric_rows),
        },
        'argv': sys.argv,
        'limitations': [
            'Source-only OOF research; Q40_UNVERIFIED PT-005 cache / V-sweep humidity; not competition-eligible.',
            'repeated_inner_pooled pools inner epochs across outer folds, so a fold epoch can depend on inner-validation dates that are outer TEST in another fold; repeated_inner_outerfold is the strictly leakage-free sensitivity.',
            'Pack_2 has one date per outer TRAIN, so no inner LODO exists and all policies fall back to 30 epochs (same refits).',
            'No selection among epoch policies is made on outer TEST; all four policies are reported.',
            'No checkpoints saved; no Target access.',
        ],
    }
    write_new_json(run_dir / 'summary.json', run_summary)
    print(json.dumps({'stage': 'complete', 'pack': pack, 'candidate': candidate, 'run_dir': str(run_dir),
                      'means': {k: round(v['mean_bacc'], 6) for k, v in results.items()},
                      'pooled_epochs': pooled_epochs, 'm24_mean_epochs': results['m24_selected']['mean_refit_epochs'],
                      'elapsed': run_summary['timing']['elapsed_seconds']}), flush=True)
    return run_summary


def combine(root: Path, run_names: list[str]) -> dict:
    root = root.resolve()
    runs = []
    for name in run_names:
        d = root / 'runs' / name
        if not (d / 'summary.json').is_file():
            raise SystemExit(f'REFUSE: missing run summary: {d}')
        runs.append(d)
    metric_rows, pc_rows, conf_runs, run_summaries = [], [], [], {}
    dir_keys = {}
    for d in runs:
        rows = read_csv(d / 'metrics.csv')
        for r in rows:
            for field in ('balanced_accuracy', 'macro_f1', 'accuracy'):
                r[field] = float(r[field])
            for field in ('refit_epochs', 'n_train', 'n_test', 'cohort_n', 'seed', 'reused_identical_refit'):
                r[field] = int(float(r[field]))
        metric_rows.extend(rows)
        for p in read_csv(d / 'per_class_metrics.csv'):
            for field in ('precision', 'recall', 'f1'):
                p[field] = float(p[field])
            p['support'] = int(p['support'])
            p['seed'] = int(p['seed'])
            pc_rows.append(p)
        conf = json.loads((d / 'confusions.json').read_text(encoding='utf-8'))
        conf_runs.extend(conf['runs'])
        s = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
        run_summaries[f"{s['pack']}|{s['candidate']}"] = s
        dir_keys[d.name] = f"{s['pack']}|{s['candidate']}"
        ep = json.loads((d / 'epoch_policy.json').read_text(encoding='utf-8'))
        run_summaries[f"{s['pack']}|{s['candidate']}"]['_epoch_policy'] = ep
    key = lambda r: (r['pack'], r['candidate'], r['policy'], r['test_date'], r['direction'], int(r['seed']))
    metric_rows.sort(key=key)
    pc_rows.sort(key=lambda r: (r['pack'], r['candidate'], r['policy'], r['test_date'], r['direction'], int(r['seed']), r['class_label']))
    conf_runs.sort(key=lambda r: (r['pack'], r['candidate'], r['policy'], r['test_date'], r['direction'], int(r['seed'])))
    metric_fields = ['pack', 'candidate', 'policy', 'feature_source', 'humidity_mode', 'cohort_n', 'test_date',
                     'direction', 'seed', 'refit_epochs', 'epoch_rule', 'reused_identical_refit', 'n_train', 'n_test',
                     'balanced_accuracy', 'macro_f1', 'accuracy', 'prediction_file']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=metric_fields)
    writer.writeheader()
    writer.writerows(metric_rows)
    (root / 'metrics.csv').write_text(buffer.getvalue(), encoding='utf-8')
    pc_fields = ['pack', 'candidate', 'policy', 'test_date', 'direction', 'seed', 'class_label',
                 'precision', 'recall', 'f1', 'support']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=pc_fields)
    writer.writeheader()
    writer.writerows(pc_rows)
    (root / 'per_class_metrics.csv').write_text(buffer.getvalue(), encoding='utf-8')
    labels0 = list(next(iter(run_summaries.values()))['results'].values())[0]['per_class'].keys()
    (root / 'confusions.json').write_text(json.dumps({'labels': list(labels0), 'runs': conf_runs},
                                                       ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    # Aggregates: pack x candidate x policy (from rows) and cross-pack macro means.
    cells = {}
    for pack in PACKS:
        for candidate in CANDIDATES:
            for policy in POLICIES:
                sub = [r for r in metric_rows if r['pack'] == pack and r['candidate'] == candidate and r['policy'] == policy]
                if not sub:
                    continue
                pc = [r for r in pc_rows if r['pack'] == pack and r['candidate'] == candidate and r['policy'] == policy]
                agg_cm = [[0] * 7 for _ in range(7)]
                for entry in conf_runs:
                    if entry['pack'] == pack and entry['candidate'] == candidate and entry['policy'] == policy:
                        for i in range(7):
                            for j in range(7):
                                agg_cm[i][j] += entry['confusion_matrix'][i][j]
                labels = None
                for entry in conf_runs:
                    if entry['pack'] == pack and entry['candidate'] == candidate and entry['policy'] == policy:
                        labels = entry['labels']
                        break
                cells[f'{pack}|{candidate}|{policy}'] = {
                    'n_outer_runs': len(sub),
                    'n_distinct_refits': len({(r['test_date'], r['direction'], r['seed'], r['refit_epochs']) for r in sub}),
                    'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
                    'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
                    'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
                    'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
                    'by_direction': {d: {
                        'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                        'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d),
                    } for d in ('A_to_B', 'B_to_A')},
                    'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)}
                                for dt in sorted({r['test_date'] for r in sub})},
                    'by_seed': {str(s): statistics.mean(r['balanced_accuracy'] for r in sub if r['seed'] == s) for s in SEEDS},
                    'mean_refit_epochs': statistics.mean(r['refit_epochs'] for r in sub),
                    'min_refit_epochs': min(r['refit_epochs'] for r in sub),
                    'max_refit_epochs': max(r['refit_epochs'] for r in sub),
                    'per_class': {label: {
                        'precision': statistics.mean(r['precision'] for r in pc if r['class_label'] == label),
                        'recall': statistics.mean(r['recall'] for r in pc if r['class_label'] == label),
                        'f1': statistics.mean(r['f1'] for r in pc if r['class_label'] == label),
                    } for label in labels},
                    'aggregate_confusion_matrix': agg_cm,
                }
    comparisons = {}
    for pack in PACKS:
        for candidate in CANDIDATES:
            base = f'{pack}|{candidate}|'
            if f'{base}fixed30' not in cells:
                continue
            for policy in POLICIES:
                k = f'{base}{policy}'
                if k in cells:
                    comparisons[f'{pack}|{candidate}|{policy}_minus_fixed30'] = cells[k]['mean_bacc'] - cells[f'{base}fixed30']['mean_bacc']
            if f'{base}m24_selected' in cells:
                comparisons[f'{pack}|{candidate}|repeated_inner_pooled_minus_m24_selected'] = cells[f'{base}repeated_inner_pooled']['mean_bacc'] - cells[f'{base}m24_selected']['mean_bacc']
                comparisons[f'{pack}|{candidate}|repeated_inner_outerfold_minus_m24_selected'] = cells[f'{base}repeated_inner_outerfold']['mean_bacc'] - cells[f'{base}m24_selected']['mean_bacc']
            if all(f'{base}{p}' in cells for p in ('fixed30', 'm24_selected')):
                comparisons[f'{pack}|{candidate}|m24_selected_minus_fixed30'] = cells[f'{base}m24_selected']['mean_bacc'] - cells[f'{base}fixed30']['mean_bacc']
        for policy in POLICIES:
            a, b = f'{pack}|M22|{policy}', f'{pack}|M13|{policy}'
            if a in cells and b in cells:
                comparisons[f'{pack}|{policy}|M22_minus_M13'] = cells[a]['mean_bacc'] - cells[b]['mean_bacc']
    # cross-pack equal-weight means per candidate x policy (diagnostic only)
    cross_pack = {}
    for candidate in CANDIDATES:
        for policy in POLICIES:
            vals = [cells[f'{p}|{candidate}|{policy}']['mean_bacc'] for p in PACKS if f'{p}|{candidate}|{policy}' in cells]
            if vals:
                cross_pack[f'{candidate}|{policy}'] = {'mean_bacc': statistics.mean(vals), 'packs': len(vals)}
    # External context: M24/M27 selected rawH4 references from existing artifacts (different humidity source; not a parity check).
    external = {}
    for pack in PACKS:
        m24 = json.loads((M24_DIRS[pack] / 'summary.json').read_text(encoding='utf-8-sig'))
        external[f'{pack}|M24_rawH4_selected'] = {
            'source': str((M24_DIRS[pack] / 'summary.json').relative_to(ROOT)),
            'M22_mean_bacc': m24['results']['M22_pack_local_humidity']['mean_bacc'],
            'M13_mean_bacc': m24['results']['M13_pack_local_control']['mean_bacc'],
            'note': 'M24 selected (lower-median inner epochs), rawH4 M24 humidity; different humidity source from M31 V-sweep-only.',
        }
    m27_dirs = {'Pack_1': ROOT / 'artifacts/team2_m27/m22m13_pt005_pack1', 'Pack_2': ROOT / 'artifacts/team2_m27/m22m13_pt005_pack2'}
    for pack, d in m27_dirs.items():
        if (d / 'summary.json').is_file():
            s = json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))
            external[f'{pack}|M27_PT005_rawH4_selected'] = {
                'source': str((d / 'summary.json').relative_to(ROOT)),
                'M22_mean_bacc': s['results']['M22']['mean_bacc'],
                'M13_mean_bacc': s['results']['M13']['mean_bacc'],
                'note': 'M27 P1/P2 PT-005 M24-protocol reference with rawH4 (M24 rebuild) humidity; different humidity source from M31 V-sweep-only.',
            }
    pred_count = len(metric_rows)
    expected_files = {r['prediction_file'] for r in metric_rows}
    missing = sorted(f for f in expected_files if not (ROOT / f).is_file())
    summary = {
        'experiment': 'TEAM3_M31_EPOCH_POLICY_P1P2',
        'created_utc': utc_now(),
        'predeclaration': {
            'written_before_runs': True,
            'source': 'scripts/team3_m31_epoch_policy.py docstring (predeclared policies and fallbacks)',
            'fixed30': 'predeclared 30-epoch outer refits; no validation; not outer-TEST selection',
            'm24_selected': 'frozen M24 inner-LODO lower-median refit epoch per outer fold/direction/seed',
            'repeated_inner_pooled': 'single Pack x candidate epoch count = lower median of all inner best epochs pooled across folds x directions x seeds; fallback 30',
            'repeated_inner_outerfold': 'per (outer TEST date, direction) lower median pooled across seeds x inner dates, within outer TRAIN only; fallback 30',
            'no_outer_test_selection': True,
        },
        'scope': {'packs': list(PACKS), 'cohort_n': COHORT_EXPECTED, 'candidates': list(CANDIDATES),
                  'seeds': list(SEEDS), 'directions': ['A_to_B', 'B_to_A'],
                  'feature_source': 'PT-005 paired V-cycle Source cache',
                  'humidity': 'V-sweep-only v_h_* 14-dim adapter (Team3 M30 convention); M13 no humidity',
                  'folds': 'M24 Pack-local date-held-out Source CV'},
        'epoch_policy_by_run': {k: v['_epoch_policy'] for k, v in run_summaries.items()},
        'results': cells, 'comparisons': comparisons, 'cross_pack_equal_weight': cross_pack,
        'external_reference': external,
        'coverage': {'metric_rows': pred_count, 'unique_prediction_files': len(expected_files),
                     'missing_prediction_files': missing, 'per_class_rows': len(pc_rows),
                     'confusion_runs': len(conf_runs)},
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': {
            'runner_sha256': sha256_file(ROOT / 'scripts/team3_m31_epoch_policy.py'),
            'v_sweep_humidity_sha256': sha256_file(V_SWEEP),
            'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
            'pt005_integrity_audit_sha256': sha256_file(PT005_AUDIT),
            'measurement_manifest_sha256': sha256_file(MEASUREMENT_MANIFEST),
            'protocol_sha256': sha256_file(PROTOCOL),
            'm13_script_sha256': sha256_file(M13_SCRIPT),
            'm22_module_sha256': sha256_file(M22_MODULE),
            'm18_module_sha256': sha256_file(M18_MODULE),
            'm24_summaries': {p: sha256_file(M24_DIRS[p] / 'summary.json') for p in PACKS},
            'run_summaries': {k: sha256_file(root / 'runs' / n / 'summary.json') for n, k in dir_keys.items()},
            'run_metrics': {k: sha256_file(root / 'runs' / n / 'metrics.csv') for n, k in dir_keys.items()},
        },
        'timing': {
            'run_elapsed_seconds': {k: v['timing']['elapsed_seconds'] for k, v in run_summaries.items()},
            'run_timing_full': {k: v['timing'] for k, v in run_summaries.items()},
            'sum_run_elapsed_seconds': round(sum(v['timing']['elapsed_seconds'] for v in run_summaries.values()), 2),
            'wall_note': 'runs were executed as parallel per-(pack, candidate) processes; sum_run_elapsed_seconds is CPU-process time, not wall time.',
        },
        'run_dirs': [str((root / 'runs' / n).relative_to(ROOT)).replace('\\', '/') for n in run_names],
        'limitations': [
            'Source-only OOF research; Q40_UNVERIFIED PT-005 cache / V-sweep humidity; not competition-eligible.',
            'V-sweep 14-dim adapter is not the M18/E1 h_* schema; external M24/M27 rawH4 references are context only, not parity checks.',
            'repeated_inner_pooled pools across outer folds (cross-fold dependence disclosed); repeated_inner_outerfold is the strictly leakage-free sensitivity.',
            'Pack_2 has one date per outer TRAIN: no inner LODO exists, so m24_selected / repeated_inner_* all fall back to 30 epochs and equal fixed30 refits.',
            'All four policies are reported; no epoch policy is selected using M31 outer TEST BACC.',
            'No checkpoints saved; no Target access.',
        ],
        'argv': sys.argv,
    }
    (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'stage': 'combined', 'root': str(root), 'cells': len(cells),
                      'results': {k: round(v['mean_bacc'], 6) for k, v in cells.items()},
                      'missing_prediction_files': len(missing), 'sum_run_elapsed_seconds': summary['timing']['sum_run_elapsed_seconds']}), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description='Team3 M31 P1/P2 epoch-policy comparison (fixed30 / repeated-inner / M24 selected).')
    parser.add_argument('--pack', choices=PACKS)
    parser.add_argument('--candidate', choices=CANDIDATES)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--pred-dir', type=Path)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--policies', nargs='+', default=list(POLICIES), choices=POLICIES)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--combine', action='store_true')
    parser.add_argument('--runs', nargs='+', default=['p1_m22', 'p1_m13', 'p2_m22', 'p2_m13'])
    args = parser.parse_args()
    if args.combine:
        combine(args.root, args.runs)
        return 0
    if not (args.pack and args.candidate and args.run_dir and args.pred_dir):
        parser.error('--pack, --candidate, --run-dir and --pred-dir are required unless --combine is used')
    run_one(args.pack, args.candidate, args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
