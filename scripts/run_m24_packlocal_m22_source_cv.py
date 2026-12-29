from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.torch_native.contracts import pack_class_order
from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_values_from_row
from src.torch_native.m22_pack_class_balanced_loss import M22_ALPHA, predict_m22, train_m22
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.nested_source_cv import select_refit_epoch
from src.torch_native.normalization import apply_normalizer
from src.torch_native.preprocessing.normalization import PHASE_ALIASES
from src.torch_native.training import TrainingConfig, train_source_model


PACK = 'Pack_3'
MANIFEST = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_3.csv'
RAW_ROOT = ROOT / 'dataset'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
OUT_DEFAULT = ROOT / 'artifacts/m24_pack3_m22_packlocal_source_cv_20261228'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def finite_number(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {'nan', 'na', 'n/a', 'none', 'null'}:
        return None
    try:
        result = float(text)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def population_std(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def extract_source_humidity(path: Path, sample_id: str, sensor: str) -> dict:
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        has_h = 'BME688_H' in columns
        phase_h = defaultdict(list)
        phase_total = Counter()
        h_values, t_values, p_values = [], [], []
        row_count = 0
        for row in reader:
            row_count += 1
            h = finite_number(row.get('BME688_H'))
            t = finite_number(row.get('BME688_T'))
            p = finite_number(row.get('BME688_P'))
            if h is not None:
                h_values.append(h)
            if t is not None:
                t_values.append(t)
            if p is not None:
                p_values.append(p)
            label = (row.get('UserLabel') or '').strip()
            phase_token = label.split(',', 1)[0].strip().casefold() if label else ''
            phase = PHASE_ALIASES.get(phase_token)
            if phase in {'purge', 'analyte', 'air'}:
                phase_total[phase] += 1
                if h is not None:
                    phase_h[phase].append(h)

    medians = {
        phase: statistics.median(phase_h[phase]) if phase_h[phase] else None
        for phase in ('purge', 'analyte', 'air')
    }
    coverage = {
        phase: (len(phase_h[phase]) / phase_total[phase] if phase_total[phase] else 0.0)
        for phase in ('purge', 'analyte', 'air')
    }
    all_zero_htp = bool(
        row_count > 0 and len(h_values) == row_count and len(t_values) == row_count
        and len(p_values) == row_count
        and all(value == 0.0 for value in h_values)
        and all(value == 0.0 for value in t_values)
        and all(value == 0.0 for value in p_values)
    )
    constant_h = bool(h_values and len(set(h_values)) == 1)
    available = bool(
        has_h and h_values and not all_zero_htp and not constant_h
        and all(medians[phase] is not None for phase in ('purge', 'analyte', 'air'))
        and all(coverage[phase] > 0 for phase in ('purge', 'analyte', 'air'))
    )
    purge, analyte, air = medians['purge'], medians['analyte'], medians['air']
    air_baseline = (purge + air) / 2.0 if purge is not None and air is not None else None
    h_delta = analyte - air_baseline if analyte is not None and air_baseline is not None else None
    record = {
        'sample_id': sample_id,
        'pack': PACK,
        'sensor': sensor,
        'humidity_available': int(available),
        'h_available': int(available),
        'h_delta': h_delta,
        'h_air_baseline': air_baseline,
        'h_analyte': analyte,
        'h_pre_air': purge,
        'h_post_air': air,
        'h_pre_post_diff': purge - air if purge is not None and air is not None else None,
        'h_within_analyte_std': population_std(phase_h['analyte']) if phase_h['analyte'] else None,
        'h_within_air_std': population_std(phase_h['air']) if phase_h['air'] else None,
        'h_purge_coverage': coverage['purge'],
        'h_analyte_coverage': coverage['analyte'],
        'h_air_coverage': coverage['air'],
        'h_overall_coverage': len(h_values) / row_count if row_count else 0.0,
        'h_reliability': min(coverage.values()) if not constant_h else 0.0,
        'h_constant': int(constant_h),
        'all_zero_htp': int(all_zero_htp),
        'raw_rows': row_count,
    }
    record['model_values'] = humidity_values_from_row(record)
    return record


def load_m13_module():
    spec = importlib.util.spec_from_file_location('m13_source_loader_m24', M13_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import the M13 Source-only cache loader.')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    metric = compute_classification_metrics(y_true, y_pred, require_all_true_classes=True)
    precision = metric.per_class_precision.double()
    recall = metric.per_class_recall.double()
    f1 = torch.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall).clamp_min(1e-12),
        torch.zeros_like(precision),
    )
    matrix = metric.confusion_matrix
    return {
        'n': int(y_true.numel()),
        'balanced_accuracy': float(metric.balanced_accuracy.item()),
        'macro_f1': float(f1.mean().item()),
        'accuracy': float(torch.diagonal(matrix).sum().item() / matrix.sum().item()),
        'per_class_recall': {labels[i]: float(recall[i].item()) for i in range(7)},
        'per_class_f1': {labels[i]: float(f1[i].item()) for i in range(7)},
        'confusion_matrix': matrix.tolist(),
    }


def save_predictions(path: Path, ids: list[str], y_true: torch.Tensor,
                     y_pred: torch.Tensor, labels: tuple[str, ...]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
        for sid, true_id, pred_id in zip(ids, y_true.tolist(), y_pred.tolist()):
            writer.writerow([sid, labels[true_id], labels[pred_id], int(true_id == pred_id)])


def assert_all_classes(y: torch.Tensor, split_name: str) -> None:
    present = set(int(value) for value in y.tolist())
    if present != set(range(7)):
        raise RuntimeError(f'{split_name} lacks {PACK} classes: {sorted(set(range(7)) - present)}')


def main() -> None:
    global PACK, MANIFEST
    parser = argparse.ArgumentParser(description='Pack-local M22 Source CV; humidity is rebuilt from the selected Pack Source raw CSVs only.')
    parser.add_argument('--pack', choices=('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4'), default='Pack_3')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    args = parser.parse_args()
    PACK = args.pack
    MANIFEST = ROOT / Path('data/processed/pt004_7class_pack_manifests') / f'{PACK}.csv'
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or any(seed < 0 for seed in args.seeds):
        raise ValueError('Invalid training budget or seed.')
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    out = args.out.resolve() if args.out else ROOT / Path('artifacts') / f'm24_{PACK.lower()}_m22_packlocal_source_cv_20261228'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'predictions').mkdir(exist_ok=True)
    (out / 'humidity').mkdir(exist_ok=True)

    manifest_hash = sha256_file(MANIFEST)
    with MANIFEST.open('r', encoding='utf-8-sig', newline='') as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_rows = [
        row for row in manifest_rows
        if row.get('pack') == PACK and row.get('primary_cv_eligible', '').strip().lower() == 'true'
    ]
    manifest_by_id = {row['sample_id']: row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise RuntimeError('Pack_3 Source manifest contains duplicate sample IDs.')

    # M13 loader reads Source caches and Source labels only. No Target feature
    # loader, Target labels, Target evaluation IDs or Target humidity file is used.
    m13 = load_m13_module()
    batches, _, _ = m13.load_pooled_source()
    if (PACK, 'A') not in batches or (PACK, 'B') not in batches:
        raise RuntimeError('M13 Source cache is missing Pack_3 A/B batches.')
    data_by_sensor = {
        sensor: m13.stack_batches([batches[(PACK, sensor)]])
        for sensor in ('A', 'B')
    }
    index_by_sensor = {
        sensor: {sid: index for index, sid in enumerate(data_by_sensor[sensor]['sample_ids'])}
        for sensor in ('A', 'B')
    }
    common_ids = sorted(
        set(index_by_sensor['A']) & set(index_by_sensor['B']) & set(manifest_by_id)
    )
    if not common_ids:
        raise RuntimeError('No paired Pack_3 Source IDs align across M13 sensor caches and Source manifest.')

    labels_by_sensor = {}
    groups_by_sensor = {}
    x_by_sensor = {}
    mask_by_sensor = {}
    for sensor in ('A', 'B'):
        data = data_by_sensor[sensor]
        indices = torch.tensor([index_by_sensor[sensor][sid] for sid in common_ids], dtype=torch.long)
        x_by_sensor[sensor] = data['features'].index_select(0, indices).contiguous()
        mask_by_sensor[sensor] = data['masks'].index_select(0, indices).contiguous()
        labels_by_sensor[sensor] = data['labels'].index_select(0, indices).contiguous()
        groups_by_sensor[sensor] = [data['group_keys'][index_by_sensor[sensor][sid]] for sid in common_ids]
    if not torch.equal(labels_by_sensor['A'], labels_by_sensor['B']):
        raise RuntimeError('Pack_3 A/B Source labels differ for paired sample IDs.')
    if groups_by_sensor['A'] != groups_by_sensor['B']:
        raise RuntimeError('Pack_3 A/B Source date metadata differs for paired sample IDs.')
    y_all = labels_by_sensor['A']
    class_order = pack_class_order(PACK)
    dates = [str(group[1]) for group in groups_by_sensor['A']]
    unique_dates = sorted(set(dates))
    if len(unique_dates) < 2:
        raise RuntimeError(f'{PACK} requires at least two eligible Source dates for date CV.')
    assert_all_classes(y_all, 'Pack_3 paired Source cohort')

    # Rebuild humidity features exclusively from Pack_3 Source files. The
    # historical M18 mixed-cohort humidity CSV is intentionally not opened.
    humidity_by_sensor = {'A': [], 'B': []}
    humidity_csv_rows = []
    raw_hash_rows = []
    for position, sample_id in enumerate(common_ids, start=1):
        row = manifest_by_id[sample_id]
        for sensor, field in (('A', 'file_A'), ('B', 'file_B')):
            relative = Path(row[field])
            raw_path = (RAW_ROOT / relative).resolve()
            try:
                raw_path.relative_to((RAW_ROOT / PACK).resolve())
            except ValueError as exc:
                raise RuntimeError(f'Source raw path escaped {PACK}: {relative}') from exc
            if not raw_path.is_file():
                raise FileNotFoundError(raw_path)
            raw_hash_rows.append({
                'sample_id': sample_id,
                'sensor': sensor,
                'relative_path': str(relative).replace('\\', '/'),
                'sha256': sha256_file(raw_path),
            })
            humidity_record = extract_source_humidity(raw_path, sample_id, sensor)
            humidity_by_sensor[sensor].append(humidity_record['model_values'])
            humidity_csv_rows.append({
                key: value for key, value in humidity_record.items()
                if key != 'model_values'
            })
        if position % 100 == 0 or position == len(common_ids):
            print(json.dumps({
                'stage': 'source_only_humidity_build',
                'measurements_done': position,
                'measurements_total': len(common_ids),
                'raw_source_files_done': position * 2,
                'target_access': 'NONE',
            }), flush=True)

    with (out / 'humidity' / f'{PACK.lower()}_source_only_humidity_features.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = [key for key in humidity_csv_rows[0].keys()]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(humidity_csv_rows)

    y = y_all
    pack_ids = [PACK] * len(common_ids)
    metric_rows = []
    inner_rows = []
    prediction_dir = out / 'predictions'
    directions = (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A'))

    for test_date in unique_dates:
        train_indices = [i for i, date in enumerate(dates) if date != test_date]
        test_indices = [i for i, date in enumerate(dates) if date == test_date]
        train_idx = torch.tensor(train_indices, dtype=torch.long)
        test_idx = torch.tensor(test_indices, dtype=torch.long)
        y_train = y.index_select(0, train_idx)
        y_test = y.index_select(0, test_idx)
        assert_all_classes(y_train, f'outer TRAIN excluding {test_date}')
        assert_all_classes(y_test, f'outer TEST {test_date}')
        inner_dates = sorted({dates[i] for i in train_indices})
        if len(inner_dates) < 2:
            inner_dates = []

        for direction, train_sensor, test_sensor in directions:
            x_source = x_by_sensor[train_sensor]
            mask_source = mask_by_sensor[train_sensor]
            x_target = x_by_sensor[test_sensor]
            mask_target = mask_by_sensor[test_sensor]
            humidity_source = humidity_by_sensor[train_sensor]
            humidity_target = humidity_by_sensor[test_sensor]
            for seed in args.seeds:
                m22_inner_epochs = []
                m13_inner_epochs = []
                for inner_date in inner_dates:
                    inner_train_indices = [i for i in train_indices if dates[i] != inner_date]
                    inner_valid_indices = [i for i in train_indices if dates[i] == inner_date]
                    inner_train_idx = torch.tensor(inner_train_indices, dtype=torch.long)
                    inner_valid_idx = torch.tensor(inner_valid_indices, dtype=torch.long)
                    y_inner_train = y.index_select(0, inner_train_idx)
                    y_inner_valid = y.index_select(0, inner_valid_idx)
                    assert_all_classes(y_inner_train, f'inner TRAIN {test_date}/{inner_date}')
                    assert_all_classes(y_inner_valid, f'inner VALIDATION {test_date}/{inner_date}')
                    h_inner_train = [humidity_source[i] for i in inner_train_indices]
                    h_inner_valid = [humidity_source[i] for i in inner_valid_indices]

                    m22_inner = train_m22(
                        x_source.index_select(0, inner_train_idx),
                        y_inner_train,
                        mask_source.index_select(0, inner_train_idx),
                        h_inner_train,
                        [PACK] * len(inner_train_indices),
                        alpha=M22_ALPHA,
                        seed=seed,
                        max_epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=1e-3,
                        wd=1e-4,
                        dropout=0.2,
                        patience=args.patience,
                        validation={
                            'x': x_source.index_select(0, inner_valid_idx),
                            'y': y_inner_valid,
                            'mask': mask_source.index_select(0, inner_valid_idx),
                            'humidity': h_inner_valid,
                        },
                    )
                    m22_inner_epochs.append(m22_inner.best_epoch)

                    m13_inner = train_source_model(
                        x_source.index_select(0, inner_train_idx),
                        y_inner_train,
                        pack=PACK,
                        class_order=class_order,
                        sensor=train_sensor,
                        preprocessing_version='m13_pt004_source_cache_q40_unverified',
                        config=TrainingConfig(
                            max_epochs=args.epochs,
                            batch_size=args.batch_size,
                            learning_rate=1e-3,
                            weight_decay=1e-4,
                            dropout=0.2,
                            patience=args.patience,
                            seed=seed,
                        ),
                        validation_features=x_source.index_select(0, inner_valid_idx),
                        validation_labels=y_inner_valid,
                        feature_mask=mask_source.index_select(0, inner_train_idx),
                        validation_feature_mask=mask_source.index_select(0, inner_valid_idx),
                        device='cpu',
                    )
                    m13_inner_epochs.append(m13_inner.best_epoch)
                    inner_rows.append({
                        'outer_test_date': test_date,
                        'direction': direction,
                        'seed': seed,
                        'inner_validation_date': inner_date,
                        'm22_best_epoch': m22_inner.best_epoch,
                        'm13_best_epoch': m13_inner.best_epoch,
                        'm22_validation_bacc': m22_inner.best_validation_balanced_accuracy,
                        'm13_validation_bacc': m13_inner.best_validation_balanced_accuracy,
                    })

                m22_epochs, m22_epoch_rule = select_refit_epoch(m22_inner_epochs, fallback_epochs=args.epochs)
                m13_epochs, m13_epoch_rule = select_refit_epoch(m13_inner_epochs, fallback_epochs=args.epochs)
                outer_humidity_train = [humidity_source[i] for i in train_indices]
                outer_humidity_test = [humidity_target[i] for i in test_indices]

                m22_outer = train_m22(
                    x_source.index_select(0, train_idx),
                    y_train,
                    mask_source.index_select(0, train_idx),
                    outer_humidity_train,
                    [PACK] * len(train_indices),
                    alpha=M22_ALPHA,
                    seed=seed,
                    max_epochs=m22_epochs,
                    batch_size=args.batch_size,
                    lr=1e-3,
                    wd=1e-4,
                    dropout=0.2,
                    patience=args.patience,
                    validation=None,
                )
                m22_predictions = torch.tensor(
                    predict_m22(
                        m22_outer,
                        x_target.index_select(0, test_idx),
                        mask_target.index_select(0, test_idx),
                        outer_humidity_test,
                    ),
                    dtype=torch.long,
                )
                m22_metrics = metric_payload(y_test, m22_predictions, class_order)
                m22_ids = [common_ids[i] for i in test_indices]
                save_predictions(
                    prediction_dir / f'M22_{direction}_{test_date}_seed{seed}.csv',
                    m22_ids, y_test, m22_predictions, class_order,
                )
                metric_rows.append({
                    'variant': 'M22_pack_local_humidity',
                    'pack': PACK,
                    'test_date': test_date,
                    'direction': direction,
                    'seed': seed,
                    'refit_epochs': m22_epochs,
                    'epoch_selection': m22_epoch_rule,
                    'n_train': len(train_indices),
                    'n_test': len(test_indices),
                    'humidity_available_train_fraction': sum(
                        1 for row in outer_humidity_train if row[-1] is not None and row[-1] > 0.5
                    ) / max(1, len(outer_humidity_train)),
                    **m22_metrics,
                })

                m13_outer = train_source_model(
                    x_source.index_select(0, train_idx),
                    y_train,
                    pack=PACK,
                    class_order=class_order,
                    sensor=train_sensor,
                    preprocessing_version='m13_pt004_source_cache_q40_unverified',
                    config=TrainingConfig(
                        max_epochs=m13_epochs,
                        batch_size=args.batch_size,
                        learning_rate=1e-3,
                        weight_decay=1e-4,
                        dropout=0.2,
                        patience=args.patience,
                        seed=seed,
                    ),
                    feature_mask=mask_source.index_select(0, train_idx),
                    device='cpu',
                )
                x_test_normalized = apply_normalizer(
                    x_target.index_select(0, test_idx),
                    m13_outer.normalizer,
                    feature_mask=mask_target.index_select(0, test_idx),
                )
                with torch.inference_mode():
                    m13_predictions = m13_outer.model(
                        x_test_normalized,
                        feature_mask=mask_target.index_select(0, test_idx),
                    ).argmax(dim=1)
                m13_metrics = metric_payload(y_test, m13_predictions, class_order)
                save_predictions(
                    prediction_dir / f'M13_control_{direction}_{test_date}_seed{seed}.csv',
                    m22_ids, y_test, m13_predictions, class_order,
                )
                metric_rows.append({
                    'variant': 'M13_pack_local_control',
                    'pack': PACK,
                    'test_date': test_date,
                    'direction': direction,
                    'seed': seed,
                    'refit_epochs': m13_epochs,
                    'epoch_selection': m13_epoch_rule,
                    'n_train': len(train_indices),
                    'n_test': len(test_indices),
                    'humidity_available_train_fraction': None,
                    **m13_metrics,
                })
                print(json.dumps({
                    'stage': 'outer_fold_complete',
                    'test_date': test_date,
                    'direction': direction,
                    'seed': seed,
                    'm22_bacc': m22_metrics['balanced_accuracy'],
                    'm13_bacc': m13_metrics['balanced_accuracy'],
                    'm22_refit_epochs': m22_epochs,
                    'm13_refit_epochs': m13_epochs,
                }), flush=True)

    with (out / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = [
            'variant', 'pack', 'test_date', 'direction', 'seed', 'refit_epochs',
            'epoch_selection', 'n_train', 'n_test', 'balanced_accuracy',
            'macro_f1', 'accuracy', 'humidity_available_train_fraction',
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({key: row.get(key) for key in fields})
    with (out / 'inner_epoch_diagnostics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = list(inner_rows[0].keys()) if inner_rows else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(inner_rows)

    summaries = {}
    for variant in ('M22_pack_local_humidity', 'M13_pack_local_control'):
        subset = [row for row in metric_rows if row['variant'] == variant]
        summaries[variant] = {
            'n_outer_runs': len(subset),
            'mean_bacc': statistics.mean(row['balanced_accuracy'] for row in subset),
            'std_bacc': statistics.pstdev(row['balanced_accuracy'] for row in subset),
            'mean_macro_f1': statistics.mean(row['macro_f1'] for row in subset),
            'by_direction': {
                direction: {
                    'mean_bacc': statistics.mean(row['balanced_accuracy'] for row in subset if row['direction'] == direction),
                    'mean_macro_f1': statistics.mean(row['macro_f1'] for row in subset if row['direction'] == direction),
                }
                for direction in ('A_to_B', 'B_to_A')
            },
        }
    summary = {
        'experiment_id': f'M24_{PACK}_M22_PackLocal_SourceCV',
        'status': 'COMPLETED_SOURCE_ONLY_CV',
        'pack': PACK,
        'source_cohort': 'intersection of selected Pack A/B M13 Source feature-cache IDs and primary_cv_eligible Source manifest IDs',
        'dates': unique_dates,
        'seeds': args.seeds,
        'outer_runs_per_variant': len(unique_dates) * 2 * len(args.seeds),
        'inner_validation': 'leave-one-remaining-Source-date-out when possible; lower-median inner best epoch, otherwise fixed-epoch fallback',
        'training_budget': {
            'max_epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'dropout': 0.2,
            'patience': args.patience,
            'm22_alpha': M22_ALPHA,
        },
        'features': {
            'mox': 'existing M13 PT-004 Source feature cache only',
            'humidity': 'rebuilt from selected Pack Source raw CSVs only; historical mixed-cohort M18 humidity CSV not opened',
            'q40_status': 'Q40_UNVERIFIED',
        },
        'label_scope': f'{PACK} labels only; no cross-Pack pooling',
        'target_data_used': False,
        'target_features_accessed': False,
        'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'competition_eligible': False,
        'results': summaries,
        'delta_m22_minus_m13_bacc': summaries['M22_pack_local_humidity']['mean_bacc'] - summaries['M13_pack_local_control']['mean_bacc'],
        'humidity_available_fraction_overall': statistics.mean(
            row['humidity_available_train_fraction']
            for row in metric_rows if row['variant'] == 'M22_pack_local_humidity'
        ),
        'source_manifest_sha256': manifest_hash,
        'm13_loader_sha256': sha256_file(M13_SCRIPT),
        'm22_model_sha256': sha256_file(M22_MODULE),
        'raw_source_file_count': len(raw_hash_rows),
        'paired_source_measurement_count': len(common_ids),
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'limitations': [
            'M13 PT-004 cache and legacy preprocessing are not Q40-validated.',
            'One Pack only; no cross-Pack generalization claim.',
            'This is Source OOF model selection evidence, not official Target WASS/BACC.',
            f'{PACK} label names remain Pack-local and are never pooled with other Packs.',
        ],
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'source_raw_hashes.json').write_text(json.dumps(raw_hash_rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'stage': 'complete',
        'summary': str(out / 'summary.json'),
        'target_data_used': False,
        'q40_status': 'Q40_UNVERIFIED',
        'results': summaries,
        'delta_m22_minus_m13_bacc': summary['delta_m22_minus_m13_bacc'],
        'elapsed_seconds': summary['elapsed_seconds'],
    }, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()





