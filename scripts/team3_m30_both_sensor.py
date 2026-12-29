"""Team3 M30 — fixed-30 strict single-sensor vs both-sensor Source augmentation, all Packs.

Uses PT-005 paired V-cycle Source features and V-sweep-only humidity
(`reports/team2_data/v_sweep_humidity_features.csv`, v_h_* columns only).
Variants per Pack: M13_strict, M22_strict (strict single-sensor), and
M13_both_sensor_aug, M22_both_sensor_aug (NON-STRICT: opposite-sensor labelled
Source dates are used for fit). M24 date folds, seeds 42/43/44, fixed 30 epochs,
A->B and B->A. No Target; Q40_UNVERIFIED research only.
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

import torch  # noqa: E402

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import M22_ALPHA, predict_m22, train_m22  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.preprocessing.pt005_cache_reader import load_pt005_source_train_batch  # noqa: E402
from src.torch_native.source_plan import build_source_train_plan_from_measurements  # noqa: E402
from src.torch_native.target_eval import (  # noqa: E402
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
)
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402

PACKS = ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025, 'Pack_4': 634}
V_SWEEP = ROOT / 'reports/team2_data/v_sweep_humidity_features.csv'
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
VARIANTS = ('M13_strict', 'M22_strict', 'M13_both_sensor_aug', 'M22_both_sensor_aug')
STRICT = ('M13_strict', 'M22_strict')
AUG = ('M13_both_sensor_aug', 'M22_both_sensor_aug')
REFERENCE = {
    'Pack_4': {
        'M29_E1_M22_both_sensor_aug_E1_humidity': 0.593165,
        'M28_P4_M22_fixed30_E1_humidity': 0.311973,
        'M28_P4_M13_fixed30_E1_humidity': 0.272065,
        'M29_P4_M22_measurement_norm_E1_humidity': 0.313219,
    },
    'Pack_3': {
        'M28_P3_M22_fixed30_M18_humidity_1024': 0.365277,
        'M28_P3_M13_fixed30_1024': 0.287107,
    },
}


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


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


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


def load_pack(pack: str, *, cache_root: Path | None = None, data_root: Path | None = None, audit_path: Path | None = None) -> dict:
    cache_root = (cache_root or PT005_CACHE).expanduser().resolve()
    data_root = (data_root or (ROOT / 'dataset')).expanduser().resolve()
    audit_path = (audit_path or PT005_AUDIT).expanduser().resolve()
    if not data_root.is_dir():
        raise RuntimeError(f'data-root does not exist: {data_root}')
    manifest_path = MANIFEST_DIR / f'{pack}.csv'
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    excluded = tuple(str(v) for v in protocol.get('exclude_dates_from_primary_cv', {}).get(pack, []))
    metadata = read_measurement_metadata_without_labels(MEASUREMENT_MANIFEST)
    primary = [r for r in metadata if r.get('pack') == pack and str(r.get('primary_cv_eligible', '')).strip().lower() == 'true']
    primary_ids = {r['sample_id'] for r in primary}
    labels = {r['sample_id']: r for r in read_source_measurement_rows(MEASUREMENT_MANIFEST, expected_source_ids=primary_ids)}
    measurements = [{**r, **labels[r['sample_id']]} for r in primary]
    plan = build_source_train_plan_from_measurements(measurements, pack=pack, excluded_dates=excluded, plan_id=f'TEAM3_M30_{pack}_PT005_plan')
    cache_manifest = json.loads((cache_root / 'run_manifest.json').read_text(encoding='utf-8'))
    fingerprint = str(cache_manifest['run_fingerprint'])
    batches = {}
    for sensor in ('A', 'B'):
        batches[sensor] = load_pt005_source_train_batch(
            cache_root, plan, sensor=sensor, expected_run_fingerprint=fingerprint, audit_report_path=audit_path,
        ).batch
    v_rows = [r for r in read_csv(V_SWEEP) if r['pack'] == pack]
    v_ids = {r['sample_id'] for r in v_rows}
    if not v_ids <= primary_ids:
        raise RuntimeError(f'{pack}: v-sweep humidity contains IDs outside the primary-eligible manifest cohort')
    if len(v_ids) != COHORT_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: expected {COHORT_EXPECTED[pack]} v-sweep IDs, got {len(v_ids)}')
    v_by_key = {(r['sample_id'], r['sensor']): [float(r[name]) for name in V_H_FEATURES] for r in v_rows}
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
        'pt005_cache_manifest_sha256': sha256_file(cache_root / 'run_manifest.json'),
        'a_loaded': len(batches['A'].sample_ids), 'b_loaded': len(batches['B'].sample_ids),
        'cache_root': str(cache_root), 'data_root': str(data_root), 'audit_path': str(audit_path),
    }


def fit_variant(variant: str, data: dict, train_sensor: str, test_sensor: str,
                train_indices: list[int], test_indices: list[int], seed: int, args) -> dict:
    pack = data['pack']
    class_order = data['class_order']
    y = data['y']
    x_train_t = torch.tensor(train_indices, dtype=torch.long)
    x_test_t = torch.tensor(test_indices, dtype=torch.long)
    y_train = y.index_select(0, x_train_t)
    y_test = y.index_select(0, x_test_t)
    x_source, m_source = data['x_by_sensor'][train_sensor], data['mask_by_sensor'][train_sensor]
    x_target, m_target = data['x_by_sensor'][test_sensor], data['mask_by_sensor'][test_sensor]
    h_source, h_target = data['humidity_by_sensor'][train_sensor], data['humidity_by_sensor'][test_sensor]
    preprocessing = f'pt005_paired_vcycle_v2_vsweep_humidity_q40_unverified:{data["pt005_fingerprint"][:16]}'
    base_cfg = dict(max_epochs=args.fixed_epochs, batch_size=args.batch_size, learning_rate=1e-3, weight_decay=1e-4, dropout=0.2, patience=args.patience, seed=seed)

    if variant.endswith('_both_sensor_aug'):
        x_train = torch.cat([x_source.index_select(0, x_train_t), x_target.index_select(0, x_train_t)], dim=0)
        m_train = torch.cat([m_source.index_select(0, x_train_t), m_target.index_select(0, x_train_t)], dim=0)
        y_fit = torch.cat([y_train, y_train], dim=0)
        h_fit = [h_source[i] for i in train_indices] + [h_target[i] for i in train_indices]
        n_fit = 2 * len(train_indices)
    else:
        x_train = x_source.index_select(0, x_train_t)
        m_train = m_source.index_select(0, x_train_t)
        y_fit = y_train
        h_fit = [h_source[i] for i in train_indices]
        n_fit = len(train_indices)

    if variant.startswith('M13'):
        result = train_source_model(
            x_train, y_fit, pack=pack, class_order=class_order, sensor=train_sensor,
            preprocessing_version=preprocessing, config=TrainingConfig(**base_cfg),
            feature_mask=m_train, device='cpu',
        )
        x_test_norm = apply_normalizer(x_target.index_select(0, x_test_t), result.normalizer, feature_mask=m_target.index_select(0, x_test_t))
        with torch.inference_mode():
            pred = result.model(x_test_norm, feature_mask=m_target.index_select(0, x_test_t)).argmax(dim=1)
    else:
        result = train_m22(
            x_train, y_fit, m_train, h_fit, [pack] * n_fit, alpha=M22_ALPHA, seed=seed,
            max_epochs=args.fixed_epochs, batch_size=args.batch_size, lr=1e-3, wd=1e-4,
            dropout=0.2, patience=args.patience, validation=None,
        )
        h_test = [h_target[i] for i in test_indices]
        pred = torch.tensor(
            predict_m22(result, x_target.index_select(0, x_test_t), m_target.index_select(0, x_test_t), h_test),
            dtype=torch.long,
        )
    payload = metrics_payload(y_test, pred, class_order)
    return {'pred': pred, 'payload': payload, 'y_test': y_test, 'n_train': n_fit}


def main() -> int:
    parser = argparse.ArgumentParser(description='M30 strict vs both-sensor Source augmentation (fixed-30, all Packs).')
    parser.add_argument('--pack', required=True, choices=PACKS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=VARIANTS,
                        help='variants to run; M22 V-sweep variants are INVALID_WITHHELD (adapter bug) and should be omitted')
    parser.add_argument('--cache-root', type=Path, default=PT005_CACHE)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--audit', type=Path, default=PT005_AUDIT)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in out.iterdir() if p.name not in {'run.log'}]
    if unexpected:
        raise SystemExit(f'REFUSE: output dir not fresh: {unexpected[:8]}')

    data = load_pack(args.pack, cache_root=args.cache_root, data_root=args.data_root, audit_path=args.audit)
    print(json.dumps({'stage': 'cohort_ready', 'pack': args.pack, 'n': len(data['common_ids']),
                      'dates': data['unique_dates'], 'a_loaded': data['a_loaded'], 'b_loaded': data['b_loaded'],
                      'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    class_order = data['class_order']
    pred_dir = out / 'predictions'
    pred_dir.mkdir(exist_ok=True)
    metric_rows = []
    per_class_rows = []
    confusion = []
    for test_date in data['unique_dates']:
        train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
        test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
        test_ids = [data['common_ids'][i] for i in test_indices]
        for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
            for seed in args.seeds:
                for variant in args.variants:
                    res = fit_variant(variant, data, train_sensor, test_sensor, train_indices, test_indices, seed, args)
                    payload = res['payload']
                    pred_path = pred_dir / f'{variant}_{direction}_{test_date}_seed{seed}.csv'
                    if pred_path.exists():
                        raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
                    with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                        for sid, t, p in zip(test_ids, res['y_test'].tolist(), res['pred'].tolist()):
                            writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                    protocol_label = 'strict_single_sensor' if variant in STRICT else 'non_strict_both_sensor_augmentation'
                    metric_rows.append({
                        'variant': variant, 'protocol': protocol_label, 'pack': args.pack,
                        'cohort_n': len(data['common_ids']), 'test_date': test_date, 'direction': direction,
                        'seed': seed, 'refit_epochs': args.fixed_epochs, 'n_train': res['n_train'],
                        'n_test': len(test_indices), 'balanced_accuracy': payload['balanced_accuracy'],
                        'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                    })
                    for label in class_order:
                        row = payload['per_class'][label]
                        per_class_rows.append({
                            'variant': variant, 'protocol': protocol_label, 'pack': args.pack,
                            'test_date': test_date, 'direction': direction, 'seed': seed,
                            'class_label': label, **row,
                        })
                    confusion.append({
                        'variant': variant, 'protocol': protocol_label, 'test_date': test_date,
                        'direction': direction, 'seed': seed, 'labels': class_order,
                        'confusion_matrix': payload['confusion_matrix'],
                    })
                print(json.dumps({'stage': 'fold_done', 'pack': args.pack, 'test_date': test_date, 'direction': direction,
                                  'seed': seed, 'bacc': {r['variant']: round(r['balanced_accuracy'], 6) for r in metric_rows if r['test_date'] == test_date and r['direction'] == direction and r['seed'] == seed}}), flush=True)

    fields = ['variant', 'protocol', 'pack', 'cohort_n', 'test_date', 'direction', 'seed', 'refit_epochs', 'n_train', 'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(metric_rows)
    write_new(out / 'metrics.csv', buffer.getvalue())
    pc_fields = ['variant', 'protocol', 'pack', 'test_date', 'direction', 'seed', 'class_label', 'precision', 'recall', 'f1', 'support']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=pc_fields)
    writer.writeheader()
    writer.writerows(per_class_rows)
    write_new(out / 'per_class_metrics.csv', buffer.getvalue())
    write_new_json(out / 'confusion_matrices.json', {'labels': class_order, 'runs': confusion})

    results = {}
    for variant in args.variants:
        sub = [r for r in metric_rows if r['variant'] == variant]
        pc = [r for r in per_class_rows if r['variant'] == variant]
        agg_cm = [[0] * 7 for _ in range(7)]
        for entry in confusion:
            if entry['variant'] == variant:
                for i in range(7):
                    for j in range(7):
                        agg_cm[i][j] += entry['confusion_matrix'][i][j]
        results[variant] = {
            'protocol': 'strict_single_sensor' if variant in STRICT else 'non_strict_both_sensor_augmentation',
            'n_outer_runs': len(sub),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
            'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d)} for d in ('A_to_B', 'B_to_A')},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt),
                             'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['test_date'] == dt)} for dt in sorted({r['test_date'] for r in sub})},
            'per_class': {label: {
                'precision': statistics.mean(r['precision'] for r in pc if r['class_label'] == label),
                'recall': statistics.mean(r['recall'] for r in pc if r['class_label'] == label),
                'f1': statistics.mean(r['f1'] for r in pc if r['class_label'] == label),
            } for label in class_order},
            'aggregate_confusion_matrix': agg_cm,
        }
    comparisons = {}
    if 'M22_both_sensor_aug' in results and 'M22_strict' in results:
        comparisons['M22_aug_minus_strict'] = results['M22_both_sensor_aug']['mean_bacc'] - results['M22_strict']['mean_bacc']
    if 'M13_both_sensor_aug' in results and 'M13_strict' in results:
        comparisons['M13_aug_minus_strict'] = results['M13_both_sensor_aug']['mean_bacc'] - results['M13_strict']['mean_bacc']
    if 'M22_strict' in results and 'M13_strict' in results:
        comparisons['M22_strict_minus_M13_strict'] = results['M22_strict']['mean_bacc'] - results['M13_strict']['mean_bacc']
    if 'M22_both_sensor_aug' in results and 'M13_both_sensor_aug' in results:
        comparisons['M22_aug_minus_M13_aug'] = results['M22_both_sensor_aug']['mean_bacc'] - results['M13_both_sensor_aug']['mean_bacc']
    withheld = [v for v in ('M22_strict', 'M22_both_sensor_aug') if v in args.variants]
    validity = {
        'm13_variants': 'VALID (M13 does not use humidity; unchanged by the adapter bug)',
        'm22_v_sweep_variants': 'INVALID_WITHHELD: V_H_FEATURES order did not match M18 HUMIDITY_FEATURES (dims 5-13 shifted); do not use these M22 V-sweep numbers as V-sweep-M18 evidence; M22 E1/M28/M29 references use M18-schema humidity',
        'valid_variants': [v for v in args.variants if v.startswith('M13')],
        'withheld_variants': withheld,
    }
    if withheld:
        validity['m22_withheld_note'] = 'M22 rows retained only for audit/withholding; excluded from valid conclusions.'
    summary = {
        'experiment': 'TEAM3_M30_BOTH_SENSOR_AUGMENTATION', 'created_utc': utc_now(), 'pack': args.pack,
        'feature_source': 'PT-005 paired V-cycle Source cache', 'humidity_source': str(V_SWEEP.relative_to(ROOT)),
        'humidity_adapter': {
            'features': list(V_H_FEATURES),
            'note': '14-dim adapter subset of v_h_* fed to the M22 14-dim humidity branch; NOT the M18/E1 14-feature schema; no M18/E1 humidity used.',
        },
        'cohort': {'n': len(data['common_ids']), 'dates': data['unique_dates'], 'a_loaded': data['a_loaded'], 'b_loaded': data['b_loaded']},
        'protocols': {
            'strict_single_sensor': {'variants': list(STRICT), 'definition': 'fit on the source sensor only; zero-shot-compatible; no opposite-sensor labelled Source data in fit'},
            'non_strict_both_sensor_augmentation': {'variants': list(AUG), 'definition': 'fit on both sensor sides of labelled Source dates; held-out test date excluded; NOT strict zero-shot; report separately'},
        },
        'fixed_budget': {'epochs': args.fixed_epochs, 'batch_size': args.batch_size, 'lr': 1e-3, 'weight_decay': 1e-4, 'dropout': 0.2, 'patience': args.patience, 'm22_alpha': M22_ALPHA, 'seeds': args.seeds},
        'variants': list(args.variants),
        'validity': validity,
        'paths': {'cache_root': data['cache_root'], 'data_root': data['data_root'], 'audit': data['audit_path'], 'v_sweep': str(V_SWEEP)},
        'results': results, 'comparisons': comparisons, 'reference': REFERENCE.get(args.pack, {}),
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': {
            'runner_sha256': sha256_file(Path(__file__).resolve()),
            'v_sweep_humidity_sha256': sha256_file(V_SWEEP),
            'pt005_cache_manifest_sha256': data['pt005_cache_manifest_sha256'],
            'pt005_integrity_audit_sha256': sha256_file(args.audit),
            'source_manifest_sha256': sha256_file(data['manifest_path']),
            'measurement_manifest_sha256': sha256_file(MEASUREMENT_MANIFEST),
            'protocol_sha256': sha256_file(PROTOCOL),
            'm13_script_sha256': sha256_file(M13_SCRIPT),
            'm22_module_sha256': sha256_file(M22_MODULE),
            'm18_module_sha256': sha256_file(M18_MODULE),
            'pt005_run_fingerprint': data['pt005_fingerprint'],
        },
        'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.cuda.is_available(), 'threads': args.threads},
        'elapsed_seconds': round(time.perf_counter() - started, 2), 'argv': sys.argv,
        'limitations': [
            'Q40_UNVERIFIED legacy PT-005 / V-sweep humidity research; not competition-eligible.',
            'Both-sensor augmentation is non-strict: opposite-sensor labelled Source records are used for fit; it must not be reported as strict zero-shot or calibration.',
            'Humidity adapter is a 14-dim subset of v_h_*; not numerically comparable to M18/E1 humidity except as a separate feature-source comparison.',
            'No checkpoints saved; no Target access.',
        ],
    }
    write_new_json(out / 'summary.json', summary)
    print(json.dumps({'stage': 'complete', 'pack': args.pack, 'out': str(out),
                      'means': {k: round(v['mean_bacc'], 6) for k, v in results.items()},
                      'comparisons': {k: round(v, 6) for k, v in comparisons.items()},
                      'elapsed': summary['elapsed_seconds']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
