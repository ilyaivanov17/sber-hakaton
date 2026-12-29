from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.torch_native.contracts import pack_class_order
from src.torch_native.metrics import compute_classification_metrics
from src.torch_native.normalization import apply_normalizer
from src.torch_native.phase_residual_builder import build_phase_residual_sample_from_csv_pt005
from src.torch_native.phase_residual_normalization import apply_phase_residual_normalizer
from src.torch_native.phase_residual_training import train_phase_residual_model
from src.torch_native.preprocessing.paired_vcycle import load_paired_vcycle_config
from src.torch_native.training import TrainingConfig, train_source_model


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_3.csv'
RAW_ROOT = ROOT / 'dataset'
PT005_CONFIG = ROOT / 'configs/pt005_paired_vcycle_pipeline.json'
DEFAULT_OUT = ROOT / 'artifacts/m23_pack3_phase_residual_source_pilot_20261228'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def metrics_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    metrics = compute_classification_metrics(y_true, y_pred, require_all_true_classes=True)
    precision = metrics.per_class_precision
    recall = metrics.per_class_recall
    f1 = torch.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall).clamp_min(1e-12),
        torch.zeros_like(precision),
    )
    cm = metrics.confusion_matrix
    return {
        'n': int(y_true.numel()),
        'balanced_accuracy': float(metrics.balanced_accuracy.item()),
        'macro_f1': float(f1.mean().item()),
        'accuracy': float(torch.diagonal(cm).sum().item() / cm.sum().item()),
        'per_class_recall': {labels[i]: float(recall[i].item()) for i in range(len(labels))},
        'per_class_f1': {labels[i]: float(f1[i].item()) for i in range(len(labels))},
        'confusion_matrix': cm.tolist(),
    }


def save_predictions(path: Path, sample_ids: list[str], y_true: torch.Tensor,
                     y_pred: torch.Tensor, labels: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
        for sid, yt, yp in zip(sample_ids, y_true.tolist(), y_pred.tolist()):
            writer.writerow([sid, labels[yt], labels[yp], int(yt == yp)])


def main() -> None:
    parser = argparse.ArgumentParser(description='Pack-local Source-only Phase-Residual pilot; Q40_UNVERIFIED research only.')
    parser.add_argument('--test-date', default='2026-10-19')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pack = 'Pack_3'
    labels = pack_class_order(pack)
    label_to_index = {name: index for index, name in enumerate(labels)}
    manifest_hash = sha256_file(MANIFEST)
    config_hash = sha256_file(PT005_CONFIG)
    config = load_paired_vcycle_config(PT005_CONFIG)

    with MANIFEST.open('r', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError('Pack_3 source manifest is empty.')
    if any(row.get('pack') != pack for row in rows):
        raise RuntimeError('Pack_3 manifest contains a foreign Pack.')
    rows = [row for row in rows if row.get('primary_cv_eligible', '').strip().lower() == 'true']
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise RuntimeError('Pack_3 manifest contains duplicate sample IDs.')
    if any(row['class_label'] not in label_to_index for row in rows):
        raise RuntimeError('Pack_3 manifest contains labels outside the Pack-local seven-class contract.')
    if args.test_date not in {row['measurement_date'] for row in rows}:
        raise RuntimeError(f'No eligible Source samples for test date {args.test_date}.')

    tensors = {
        sensor: {'residual': [], 'residual_mask': [], 'control': [], 'control_mask': []}
        for sensor in ('A', 'B')
    }
    sample_meta: dict[str, dict] = {}
    raw_hashes: list[dict] = []
    failures: list[dict] = []
    total_files = len(rows) * 2
    processed_files = 0

    print(json.dumps({
        'stage': 'build_source_features',
        'pack': pack,
        'eligible_measurements': len(rows),
        'raw_source_files': total_files,
        'test_date': args.test_date,
        'q40_status': 'Q40_UNVERIFIED',
        'target_access': 'NONE',
    }), flush=True)

    for index, row in enumerate(rows, start=1):
        pair_results = {}
        for sensor, field in (('A', 'file_A'), ('B', 'file_B')):
            relative = Path(row[field])
            raw_path = (RAW_ROOT / relative).resolve()
            try:
                raw_path.relative_to((RAW_ROOT / pack).resolve())
            except ValueError as exc:
                raise RuntimeError(f'Raw path escaped {pack}: {relative}') from exc
            if not raw_path.is_file():
                raise FileNotFoundError(raw_path)
            raw_digest = sha256_file(raw_path)
            result = build_phase_residual_sample_from_csv_pt005(raw_path, config, pack=pack)
            processed_files += 1
            raw_hashes.append({
                'sample_id': row['sample_id'],
                'sensor_side': sensor,
                'relative_path': str(relative).replace('\\', '/'),
                'sha256': raw_digest,
            })
            if not result.feature_ready:
                failures.append({
                    'sample_id': row['sample_id'],
                    'sensor_side': sensor,
                    'status': str(result.status),
                    'detail': result.diagnostic_detail,
                })
                pair_results[sensor] = None
            else:
                if result.q40_event_mask_status != 'Q40_UNVERIFIED' or result.target_feature_eligible:
                    raise RuntimeError('Legacy builder status unexpectedly changed; refusing ambiguous eligibility.')
                pair_results[sensor] = result

        # Keep a measurement only when both sensor-side files are feature-ready.
        # This gives A->B and B->A exactly the same paired measurement cohort.
        if pair_results['A'] is None or pair_results['B'] is None:
            continue
        sample_id = row['sample_id']
        sample_meta[sample_id] = {
            'label': label_to_index[row['class_label']],
            'date': row['measurement_date'],
            'class_label': row['class_label'],
        }
        for sensor in ('A', 'B'):
            result = pair_results[sensor]
            tensors[sensor]['residual'].append(result.residual_features.cpu().contiguous())
            tensors[sensor]['residual_mask'].append(result.residual_masks.cpu().contiguous())
            tensors[sensor]['control'].append(result.control_features.cpu().contiguous())
            tensors[sensor]['control_mask'].append(result.control_feature_mask.cpu().contiguous())

        if index % 50 == 0 or index == len(rows):
            print(json.dumps({
                'stage': 'build_progress',
                'measurements_done': index,
                'measurements_total': len(rows),
                'raw_files_done': processed_files,
                'feature_ready_pairs': len(sample_meta),
                'failed_sensor_files': len(failures),
                'elapsed_seconds': round(time.perf_counter() - started, 1),
            }), flush=True)

    sample_ids = list(sample_meta)
    if not sample_ids:
        raise RuntimeError('No paired Pack_3 measurements passed the legacy PT-005 feature builder.')
    y_all = torch.tensor([sample_meta[sid]['label'] for sid in sample_ids], dtype=torch.int64)
    dates = [sample_meta[sid]['date'] for sid in sample_ids]
    date_test = torch.tensor([value == args.test_date for value in dates], dtype=torch.bool)
    train_idx = torch.nonzero(~date_test, as_tuple=False).flatten()
    test_idx = torch.nonzero(date_test, as_tuple=False).flatten()
    y_train = y_all.index_select(0, train_idx)
    y_test = y_all.index_select(0, test_idx)

    expected = set(range(7))
    if set(y_train.tolist()) != expected:
        raise RuntimeError(f'Source TRAIN lacks Pack-local classes: {sorted(expected - set(y_train.tolist()))}')
    if set(y_test.tolist()) != expected:
        raise RuntimeError(f'Source outer TEST lacks Pack-local classes: {sorted(expected - set(y_test.tolist()))}')

    config_train = TrainingConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        patience=6,
        min_delta=0.0,
        seed=args.seed,
    )
    result_rows = []
    prediction_dir = out / 'predictions'
    checkpoint_dir = out / 'research_checkpoints'
    prediction_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for direction, train_sensor, test_sensor in (
        ('A_to_B', 'A', 'B'),
        ('B_to_A', 'B', 'A'),
    ):
        source = tensors[train_sensor]
        target = tensors[test_sensor]
        x_train = torch.stack(source['residual']).index_select(0, train_idx)
        m_train = torch.stack(source['residual_mask']).index_select(0, train_idx)
        x_test = torch.stack(target['residual']).index_select(0, test_idx)
        m_test = torch.stack(target['residual_mask']).index_select(0, test_idx)
        control_train = torch.stack(source['control']).index_select(0, train_idx)
        control_mask_train = torch.stack(source['control_mask']).index_select(0, train_idx)
        control_test = torch.stack(target['control']).index_select(0, test_idx)
        control_mask_test = torch.stack(target['control_mask']).index_select(0, test_idx)
        test_ids = [sample_ids[i] for i in test_idx.tolist()]

        print(json.dumps({
            'stage': 'train',
            'direction': direction,
            'train_sensor_side': train_sensor,
            'test_sensor_side': test_sensor,
            'n_train': int(train_idx.numel()),
            'n_test': int(test_idx.numel()),
            'seed': args.seed,
            'epochs': args.epochs,
        }), flush=True)

        phase_result = train_phase_residual_model(
            x_train, m_train, y_train,
            pack=pack, class_order=labels, sensor=train_sensor,
            preprocessing_version='pt005_legacy_q40_unverified_phase_residual_v2',
            config=config_train, device='cpu',
        )
        phase_x, phase_mask = apply_phase_residual_normalizer(x_test, m_test, phase_result.normalizer)
        with torch.inference_mode():
            phase_pred = phase_result.model(phase_x, phase_mask).argmax(dim=1)
        phase_metrics = metrics_payload(y_test, phase_pred, labels)
        save_predictions(prediction_dir / f'phase_residual_{direction}_seed{args.seed}.csv',
                         test_ids, y_test, phase_pred, labels)
        torch.save({
            'model_state_dict': phase_result.model.state_dict(),
            'normalizer_means': phase_result.normalizer.means,
            'normalizer_scales': phase_result.normalizer.scales,
            'normalizer_valid_counts': phase_result.normalizer.valid_counts,
            'metadata': {
                'pack': pack, 'direction': direction, 'seed': args.seed,
                'q40_status': 'Q40_UNVERIFIED', 'target_feature_eligible': False,
                'research_only': True, 'not_for_competition_inference': True,
                'class_order': list(labels), 'preprocessing_version': 'pt005_legacy_q40_unverified_phase_residual_v2',
                'epochs': args.epochs, 'batch_size': args.batch_size,
            },
        }, checkpoint_dir / f'phase_residual_{direction}_seed{args.seed}.pt')

        control_result = train_source_model(
            control_train, y_train,
            pack=pack, class_order=labels, sensor=train_sensor,
            preprocessing_version='pt005_legacy_matched_control_q40_unverified_v2',
            config=config_train, feature_mask=control_mask_train, device='cpu',
        )
        control_x = apply_normalizer(control_test, control_result.normalizer, feature_mask=control_mask_test)
        with torch.inference_mode():
            control_pred = control_result.model(control_x, feature_mask=control_mask_test).argmax(dim=1)
        control_metrics = metrics_payload(y_test, control_pred, labels)
        save_predictions(prediction_dir / f'pt005_control_{direction}_seed{args.seed}.csv',
                         test_ids, y_test, control_pred, labels)
        torch.save({
            'model_state_dict': control_result.model.state_dict(),
            'normalizer_means': control_result.normalizer.means,
            'normalizer_scales': control_result.normalizer.scales,
            'normalizer_valid_counts': control_result.normalizer.valid_counts,
            'metadata': {
                'pack': pack, 'direction': direction, 'seed': args.seed,
                'q40_status': 'Q40_UNVERIFIED', 'target_feature_eligible': False,
                'research_only': True, 'not_for_competition_inference': True,
                'class_order': list(labels), 'preprocessing_version': 'pt005_legacy_matched_control_q40_unverified_v2',
                'epochs': args.epochs, 'batch_size': args.batch_size,
            },
        }, checkpoint_dir / f'pt005_control_{direction}_seed{args.seed}.pt')

        result_rows.append({
            'variant': 'Phase-Residual',
            'direction': direction,
            'seed': args.seed,
            'n_train': int(train_idx.numel()),
            'n_test': int(test_idx.numel()),
            **phase_metrics,
        })
        result_rows.append({
            'variant': 'matched_PT005_control',
            'direction': direction,
            'seed': args.seed,
            'n_train': int(train_idx.numel()),
            'n_test': int(test_idx.numel()),
            **control_metrics,
        })
        print(json.dumps({
            'stage': 'direction_complete',
            'direction': direction,
            'phase_residual_bacc': phase_metrics['balanced_accuracy'],
            'pt005_control_bacc': control_metrics['balanced_accuracy'],
            'phase_residual_macro_f1': phase_metrics['macro_f1'],
            'pt005_control_macro_f1': control_metrics['macro_f1'],
        }), flush=True)

    summary = {
        'experiment_id': 'M23_Pack3_PhaseResidual_SourcePilot',
        'status': 'COMPLETED_RESEARCH_PILOT',
        'pack_scope': pack,
        'cohort': 'Pack-local primary_cv_eligible manifest rows; paired A/B feature-ready only',
        'test_date': args.test_date,
        'seeds': [args.seed],
        'training': {
            'epochs': args.epochs, 'batch_size': args.batch_size,
            'learning_rate': 1e-3, 'weight_decay': 1e-4, 'dropout': 0.2,
            'selection': 'fixed epochs; no outer-test early stopping or model selection',
        },
        'q40_status': 'Q40_UNVERIFIED',
        'competition_eligible': False,
        'target_data_used': False,
        'target_features_accessed': False,
        'target_labels_accessed': False,
        'outer_test': 'Source-only held-out Pack_3 date; labels scored after predictions',
        'manifest_sha256': manifest_hash,
        'pt005_config_sha256': config_hash,
        'raw_source_file_count': len(raw_hashes),
        'paired_feature_ready_measurements': len(sample_ids),
        'failed_sensor_files': len(failures),
        'train_count': int(train_idx.numel()),
        'test_count': int(test_idx.numel()),
        'train_class_counts': dict(Counter(labels[y] for y in y_train.tolist())),
        'test_class_counts': dict(Counter(labels[y] for y in y_test.tolist())),
        'results': result_rows,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'limitations': [
            'Legacy PT-005 selector is Q40_UNVERIFIED; this pilot is not a Q40-compliant candidate.',
            'One Pack, one held-out date and one seed are diagnostic only; not a full Source OOF estimate.',
            'No cross-Pack label pooling; Pack_3 class names remain Pack-scoped.',
            'No Target data, features, labels, calibration, adaptation or evaluation were accessed.',
        ],
    }
    write_json(out / 'summary.json', summary)
    write_json(out / 'inputs_hashes.json', {
        'manifest_sha256': manifest_hash,
        'pt005_config_sha256': config_hash,
        'raw_source_files': raw_hashes,
    })
    write_json(out / 'feature_build_failures.json', {'failures': failures})
    with (out / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['variant', 'direction', 'seed', 'n_train', 'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in result_rows:
            writer.writerow({key: row[key] for key in fields})
    print(json.dumps({
        'stage': 'complete',
        'summary': str(out / 'summary.json'),
        'q40_status': 'Q40_UNVERIFIED',
        'target_data_used': False,
        'elapsed_seconds': summary['elapsed_seconds'],
        'results': [
            {key: row[key] for key in ('variant', 'direction', 'balanced_accuracy', 'macro_f1', 'accuracy')}
            for row in result_rows
        ],
    }), flush=True)


if __name__ == '__main__':
    main()



