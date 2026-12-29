"""Team M25 / E1 — Pack_4 PT-005 full-cohort Source-only pilot with humidity (research only).

Protocol (mirrors M24 Pack-local M22 source CV):
  * Pack_4 only; Pack-local seven-class labels; date-held-out outer folds
    (2026-10-19/20/21); both directions A->B and B->A; seeds 42/43/44.
  * Inner leave-one-remaining-date-out validation selects the lower-median
    refit epoch (fixed-epoch fallback only when fewer than two dates remain).
  * Candidate: M22 classifier (residual-humidity-gate MLP + sqrt pack-class
    loss, alpha=0.5) on PT-005 paired V-cycle features + BME688_H features
    rebuilt from Pack_4 Source raw CSVs only.
  * Control: M13 mask-aware MLP (class-weighted CE) on the same PT-005
    features/cohort/folds/seeds, no humidity.
  * External reference: M24 PT-004 Pack_4 (485-pair cohort), not retrained.
  * PT-005 features come from the existing audited local PT-005 Source cache
    (fingerprint 50d14f5d...); its raw_sha256 is cross-checked against the
    current raw files. The 1 segmentation_not_ready sensor record is excluded,
    leaving 634 paired measurements (see reports/team_data_20261229/).

Q40_UNVERIFIED research diagnostic only; Source only; no Target access;
no checkpoints are saved (M24 parity) and the output directory must be fresh.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m18_humidity import humidity_values_from_row  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    predict_m22,
    train_m22,
)
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.nested_source_cv import select_refit_epoch  # noqa: E402
from src.torch_native.normalization import apply_normalizer  # noqa: E402
from src.torch_native.preprocessing.pt005_cache_reader import (  # noqa: E402
    load_pt005_source_train_batch,
)
from src.torch_native.source_plan import build_source_train_plan_from_measurements  # noqa: E402
from src.torch_native.target_eval import (  # noqa: E402
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
)
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402

PACK = 'Pack_4'
MANIFEST = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_4.csv'
MEASUREMENT_MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
PROTOCOL_PATH = ROOT / 'configs/competition_transfer_protocol.json'
RAW_ROOT = ROOT / 'dataset'
M24_SCRIPT = ROOT / 'scripts/run_m24_packlocal_m22_source_cv.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
PT005_READER_MODULE = ROOT / 'src/torch_native/preprocessing/pt005_cache_reader.py'
PT005_CACHE_DIR = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData/Local'))) / 'mox_pt005_source_cache_v2' / '50d14f5d67895cc3'
PT005_AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
M24_PACK4 = ROOT / 'artifacts/m24_pack_4_m22_packlocal_source_cv_20261228'
M24_HUMIDITY = M24_PACK4 / 'humidity/pack3_source_only_humidity_features.csv'
DEFAULT_OUT = ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229'
ALLOWED_EXISTING = {'run_manifest.json', 'run.log'}
VARIANTS = ('PT005_M22_humidity', 'PT005_M13_no_humidity')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f'REFUSE: artifact already exists (no overwrite): {path}')
    path.write_text(text, encoding='utf-8')


def write_new_json(path: Path, payload: object) -> None:
    write_new(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load_m24_module():
    spec = importlib.util.spec_from_file_location('m24_runner_for_pt005', M24_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import the M24 runner for the reusable humidity extractor.')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PACK = PACK
    module.RAW_ROOT = RAW_ROOT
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
        'per_class_recall': {labels[i]: float(recall[i].item()) for i in range(len(labels))},
        'per_class_f1': {labels[i]: float(f1[i].item()) for i in range(len(labels))},
        'confusion_matrix': matrix.tolist(),
    }


def save_predictions(path: Path, ids: list[str], y_true: torch.Tensor,
                     y_pred: torch.Tensor, labels: tuple[str, ...]) -> None:
    if path.exists():
        raise SystemExit(f'REFUSE: prediction already exists (no overwrite): {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
        for sid, true_id, pred_id in zip(ids, y_true.tolist(), y_pred.tolist()):
            writer.writerow([sid, labels[true_id], labels[pred_id], int(true_id == pred_id)])


def assert_all_classes(y: torch.Tensor, split_name: str) -> None:
    present = {int(value) for value in y.tolist()}
    if present != set(range(7)):
        raise RuntimeError(f'{split_name} lacks {PACK} classes: {sorted(set(range(7)) - present)}')


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    return mean, statistics.pstdev(values) if len(values) > 1 else 0.0


def aggregate_rows(rows: list[dict]) -> dict:
    baccs = [row['balanced_accuracy'] for row in rows]
    f1s = [row['macro_f1'] for row in rows]
    mean_bacc, std_bacc = mean_std(baccs)
    return {
        'n_outer_runs': len(rows),
        'mean_bacc': mean_bacc,
        'std_bacc': std_bacc,
        'mean_macro_f1': statistics.mean(f1s),
        'by_direction': {
            direction: {
                'mean_bacc': statistics.mean(row['balanced_accuracy'] for row in rows if row['direction'] == direction),
                'mean_macro_f1': statistics.mean(row['macro_f1'] for row in rows if row['direction'] == direction),
                'mean_accuracy': statistics.mean(row['accuracy'] for row in rows if row['direction'] == direction),
            }
            for direction in ('A_to_B', 'B_to_A')
        },
        'by_date': {
            date: {
                'mean_bacc': statistics.mean(row['balanced_accuracy'] for row in rows if row['test_date'] == date),
                'mean_macro_f1': statistics.mean(row['macro_f1'] for row in rows if row['test_date'] == date),
            }
            for date in sorted({row['test_date'] for row in rows})
        },
        'per_class_recall': {
            label: statistics.mean(row['per_class_recall'][label] for row in rows)
            for label in pack_class_order(PACK)
        },
    }


def m24_reference() -> dict:
    summary_path = M24_PACK4 / 'summary.json'
    metrics_path = M24_PACK4 / 'metrics.csv'
    summary = json.loads(summary_path.read_text(encoding='utf-8-sig'))
    rows = list(csv.DictReader(metrics_path.open(encoding='utf-8-sig', newline='')))
    if {row['pack'] for row in rows} != {PACK}:
        raise RuntimeError('M24 Pack_4 reference metrics contain a foreign Pack.')
    if summary.get('paired_source_measurement_count') != 485:
        raise RuntimeError('M24 Pack_4 reference cohort changed; expected 485.')
    out = {}
    for variant, source in (('M24_PT004_M13', 'M13_pack_local_control'), ('M24_PT004_M22', 'M22_pack_local_humidity')):
        subset = [row for row in rows if row['variant'] == source]
        out[variant] = {
            'n_outer_runs': len(subset),
            'mean_bacc': statistics.mean(float(row['balanced_accuracy']) for row in subset),
            'std_bacc': statistics.pstdev([float(row['balanced_accuracy']) for row in subset]),
            'mean_macro_f1': statistics.mean(float(row['macro_f1']) for row in subset),
            'by_direction': {
                direction: {
                    'mean_bacc': statistics.mean(float(row['balanced_accuracy']) for row in subset if row['direction'] == direction),
                }
                for direction in ('A_to_B', 'B_to_A')
            },
            'by_date': {
                date: {
                    'mean_bacc': statistics.mean(float(row['balanced_accuracy']) for row in subset if row['test_date'] == date),
                }
                for date in sorted({row['test_date'] for row in subset})
            },
            'cohort_paired': 485,
            'source_manifest': 'PT-004 M13 Source cache',
        }
    return {
        'artifact_dir': str(M24_PACK4),
        'summary_sha256': sha256_file(summary_path),
        'metrics_sha256': sha256_file(metrics_path),
        'cohort_paired': 485,
        'note': 'External reference on the 485-pair PT-004 cohort; not the same cohort as the 634-pair PT-005 run.',
        'variants': out,
    }


def load_pt005_data(threads: int, cache_dir: Path, audit_path: Path, dry_run: bool) -> dict:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
    excluded_dates = tuple(str(value) for value in protocol.get('exclude_dates_from_primary_cv', {}).get(PACK, []))
    metadata = read_measurement_metadata_without_labels(MEASUREMENT_MANIFEST)
    primary_metadata = [
        row for row in metadata
        if row.get('pack') == PACK and str(row.get('primary_cv_eligible', '')).strip().lower() == 'true'
    ]
    if not primary_metadata:
        raise RuntimeError('No primary-CV-eligible Pack_4 rows in the measurement manifest.')
    primary_ids = {row['sample_id'] for row in primary_metadata}
    label_rows = read_source_measurement_rows(MEASUREMENT_MANIFEST, expected_source_ids=primary_ids)
    labels_by_id = {row['sample_id']: row for row in label_rows}
    measurements = [{**row, **labels_by_id[row['sample_id']]} for row in primary_metadata]
    plan = build_source_train_plan_from_measurements(
        measurements,
        pack=PACK,
        excluded_dates=excluded_dates,
        plan_id='M25_E1_Pack_4_PT005_SourceTrainPlan',
    )
    date_by_id = {row['sample_id']: row['measurement_date'] for row in primary_metadata}
    file_by_id = {row['sample_id']: row for row in primary_metadata}

    cache_manifest_path = cache_dir / 'run_manifest.json'
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding='utf-8'))
    fingerprint = str(cache_manifest.get('run_fingerprint', ''))
    if not fingerprint:
        raise RuntimeError('PT-005 cache run_manifest.json has no run_fingerprint.')
    if audit_path.resolve() != (ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json').resolve():
        raise RuntimeError('Unexpected PT-005 integrity audit path; refusing an unaudited cache.')
    loaded = {}
    for sensor in ('A', 'B'):
        result = load_pt005_source_train_batch(
            cache_dir,
            plan,
            sensor=sensor,
            expected_run_fingerprint=fingerprint,
            audit_report_path=audit_path,
        )
        loaded[sensor] = result
    batches = {sensor: loaded[sensor].batch for sensor in ('A', 'B')}
    # Verify A/B label and date parity before intersecting.
    a_ids = set(batches['A'].sample_ids)
    b_ids = set(batches['B'].sample_ids)
    common_ids = sorted(a_ids & b_ids & set(date_by_id))
    if not common_ids:
        raise RuntimeError('No paired PT-005 Source IDs align across A/B and the manifest.')
    labels_by_sensor = {}
    for sensor in ('A', 'B'):
        index = {sid: i for i, sid in enumerate(batches[sensor].sample_ids)}
        labels_by_sensor[sensor] = {
            sid: int(batches[sensor].labels[index[sid]].item()) for sid in common_ids
        }
    for sid in common_ids:
        if labels_by_sensor['A'][sid] != labels_by_sensor['B'][sid]:
            raise RuntimeError(f'PT-005 A/B Source labels differ for {sid}.')
    class_order = pack_class_order(PACK)
    y_all = torch.tensor([labels_by_sensor['A'][sid] for sid in common_ids], dtype=torch.int64)
    dates = [str(date_by_id[sid]) for sid in common_ids]
    unique_dates = sorted(set(dates))
    if unique_dates != ['2026-10-19', '2026-10-20', '2026-10-21']:
        raise RuntimeError(f'Unexpected Pack_4 PT-005 eligible dates: {unique_dates}')
    assert_all_classes(y_all, 'Pack_4 PT-005 paired Source cohort')
    per_date_classes = {}
    for date in unique_dates:
        present = {class_order[int(y)] for sid, y in zip(common_ids, y_all.tolist()) if date_by_id[sid] == date}
        per_date_classes[date] = sorted(present)
        if present != set(class_order):
            raise RuntimeError(f'Pack_4 PT-005 date {date} lacks classes: {sorted(set(class_order) - present)}')
    cohort = {
        'plan_id': plan.plan_id,
        'plan_train_ids': len(plan.train_sample_ids),
        'sensor_a_loaded': len(batches['A'].sample_ids),
        'sensor_b_loaded': len(batches['B'].sample_ids),
        'sensor_a_excluded': list(loaded['A'].excluded_sample_ids),
        'sensor_b_excluded': list(loaded['B'].excluded_sample_ids),
        'paired_common_ids': len(common_ids),
        'dates': unique_dates,
        'per_date_classes': per_date_classes,
    }
    if dry_run:
        return {
            'cohort': cohort,
            'common_ids': common_ids,
            'dates': dates,
            'unique_dates': unique_dates,
            'y_all': y_all,
            'class_order': class_order,
            'batches': batches,
            'cache_manifest': cache_manifest,
            'fingerprint': fingerprint,
            'plan': plan,
            'file_by_id': file_by_id,
            'metadata_count': len(metadata),
            'primary_eligible': len(primary_metadata),
            'excluded_dates': excluded_dates,
        }
    return {
        'cohort': cohort,
        'common_ids': common_ids,
        'dates': dates,
        'unique_dates': unique_dates,
        'y_all': y_all,
        'class_order': class_order,
        'batches': batches,
        'cache_manifest': cache_manifest,
        'fingerprint': fingerprint,
        'cache_manifest_sha256': sha256_file(cache_manifest_path),
        'plan': plan,
        'file_by_id': file_by_id,
        'metadata_count': len(metadata),
        'primary_eligible': len(primary_metadata),
        'excluded_dates': excluded_dates,
    }


def build_source_humidity(data: dict, m24, out: Path, dry_run: bool) -> dict:
    # Read PT-005 ledger raw_sha256 for cross-check against current raw files.
    records_path = PT005_CACHE_DIR / 'records.jsonl'
    ledger = {}
    for line in records_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get('pack') == PACK:
            ledger[(record['sample_id'], record['sensor'])] = record
    common_ids = data['common_ids']
    file_by_id = data['file_by_id']
    humidity_by_sensor = {'A': [], 'B': []}
    humidity_rows = []
    raw_hash_rows = []
    raw_mismatch = []
    for position, sample_id in enumerate(common_ids, start=1):
        row = file_by_id[sample_id]
        for sensor, field in (('A', 'file_A'), ('B', 'file_B')):
            relative = Path(row[field])
            raw_path = (RAW_ROOT / relative).resolve()
            try:
                raw_path.relative_to((RAW_ROOT / PACK).resolve())
            except ValueError as exc:
                raise RuntimeError(f'Source raw path escaped {PACK}: {relative}') from exc
            if not raw_path.is_file():
                raise FileNotFoundError(raw_path)
            raw_digest = sha256_file(raw_path)
            ledger_record = ledger.get((sample_id, sensor))
            if ledger_record is None:
                raise RuntimeError(f'PT-005 ledger has no record for {sample_id}/{sensor}.')
            cached_digest = str(ledger_record.get('raw_sha256', '')).lower()
            matches = raw_digest == cached_digest
            if not matches:
                raw_mismatch.append({'sample_id': sample_id, 'sensor': sensor})
            raw_hash_rows.append({
                'sample_id': sample_id,
                'sensor': sensor,
                'relative_path': str(relative).replace('\\', '/'),
                'sha256': raw_digest,
                'pt005_cached_raw_sha256': cached_digest,
                'pt005_cache_raw_sha256_match': bool(matches),
            })
            record = m24.extract_source_humidity(raw_path, sample_id, sensor)
            humidity_by_sensor[sensor].append(record['model_values'])
            humidity_rows.append({key: value for key, value in record.items() if key != 'model_values'})
        if position % 100 == 0 or position == len(common_ids):
            print(json.dumps({
                'stage': 'source_only_humidity_build',
                'measurements_done': position,
                'measurements_total': len(common_ids),
                'raw_source_files_done': position * 2,
                'raw_hash_mismatches_so_far': len(raw_mismatch),
                'target_access': 'NONE',
            }), flush=True)
    if raw_mismatch:
        raise RuntimeError(f'PT-005 cached raw_sha256 mismatches current raw files: {raw_mismatch[:5]}')

    # Parity with the M24 humidity artifact on the 485 overlapping IDs (same builder).
    parity_overlap = 0
    parity_exact = 0
    parity_mismatch = []
    if M24_HUMIDITY.is_file():
        old_rows = list(csv.DictReader(M24_HUMIDITY.open(encoding='utf-8-sig', newline='')))
        old_by_key = {(r['sample_id'], r['sensor']): humidity_values_from_row(r) for r in old_rows}
        # humidity_by_sensor[sensor][i] corresponds to the i-th sample in common_ids.
        new_by_key = {}
        for sensor in ('A', 'B'):
            for index, sample_id in enumerate(common_ids):
                new_by_key[(sample_id, sensor)] = humidity_by_sensor[sensor][index]
        for key, old_values in old_by_key.items():
            if key not in new_by_key:
                continue
            parity_overlap += 1
            if old_values == new_by_key[key]:
                parity_exact += 1
            else:
                parity_mismatch.append({'sample_id': key[0], 'sensor': key[1]})
        if parity_overlap != 970:
            raise RuntimeError(f'Expected 970 (485 paired x 2 sensors) M24 humidity overlap rows, got {parity_overlap}.')
        if parity_mismatch:
            raise RuntimeError(f'M24 humidity parity mismatch for {len(parity_mismatch)} rows: {parity_mismatch[:5]}')

    if not dry_run:
        humidity_dir = out / 'humidity'
        humidity_dir.mkdir(parents=True, exist_ok=True)
        path = humidity_dir / 'pack4_source_only_humidity_features.csv'
        if path.exists():
            raise SystemExit(f'REFUSE: humidity artifact exists (no overwrite): {path}')
        fields = list(humidity_rows[0].keys())
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(humidity_rows)
        write_new_json(out / 'source_raw_hashes.json', raw_hash_rows)

    return {
        'humidity_by_sensor': humidity_by_sensor,
        'humidity_rows': humidity_rows,
        'raw_hash_rows': raw_hash_rows,
        'm24_humidity_parity': {
            'overlap_rows': parity_overlap,
            'exact_match_rows': parity_exact,
            'mismatch_rows': len(parity_mismatch),
            'm24_humidity_artifact_sha256': sha256_file(M24_HUMIDITY) if M24_HUMIDITY.is_file() else None,
        },
    }


def run_protocol(data: dict, humidity: dict, out: Path, args: argparse.Namespace, m24) -> dict:
    common_ids = data['common_ids']
    dates = data['dates']
    y = data['y_all']
    unique_dates = data['unique_dates']
    class_order = data['class_order']
    batches = data['batches']
    labels = tuple(class_order)
    index_by_sensor = {
        sensor: {sid: i for i, sid in enumerate(batches[sensor].sample_ids)}
        for sensor in ('A', 'B')
    }
    x_by_sensor = {}
    mask_by_sensor = {}
    for sensor in ('A', 'B'):
        indices = torch.tensor([index_by_sensor[sensor][sid] for sid in common_ids], dtype=torch.long)
        x_by_sensor[sensor] = batches[sensor].features.index_select(0, indices).contiguous()
        mask_by_sensor[sensor] = batches[sensor].feature_masks.index_select(0, indices).contiguous()
    humidity_by_sensor = humidity['humidity_by_sensor']

    prediction_dir = out / 'predictions'
    prediction_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    inner_rows = []
    directions = (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A'))
    preprocessing_version = f"pt005_paired_vcycle_v2_source_cache_q40_unverified:{data['fingerprint'][:16]}"
    m22_available = [1 if values[-1] is not None and values[-1] > 0.5 else 0 for values in humidity_by_sensor['A']]
    if m22_available != [1 if values[-1] is not None and values[-1] > 0.5 else 0 for values in humidity_by_sensor['B']]:
        raise RuntimeError('PT-005 humidity availability differs between A and B paired rows.')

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
                        preprocessing_version=preprocessing_version,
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

                m22_epochs, m22_rule = select_refit_epoch(m22_inner_epochs, fallback_epochs=args.epochs)
                m13_epochs, m13_rule = select_refit_epoch(m13_inner_epochs, fallback_epochs=args.epochs)
                outer_humidity_train = [humidity_source[i] for i in train_indices]
                outer_humidity_test = [humidity_target[i] for i in test_indices]
                test_ids = [common_ids[i] for i in test_indices]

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
                save_predictions(
                    prediction_dir / f'PT005_M22_{direction}_{test_date}_seed{seed}.csv',
                    test_ids, y_test, m22_predictions, class_order,
                )
                metric_rows.append({
                    'variant': 'PT005_M22_humidity',
                    'pack': PACK,
                    'test_date': test_date,
                    'direction': direction,
                    'seed': seed,
                    'refit_epochs': m22_epochs,
                    'epoch_selection': m22_rule,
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
                    preprocessing_version=preprocessing_version,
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
                    prediction_dir / f'PT005_M13_control_{direction}_{test_date}_seed{seed}.csv',
                    test_ids, y_test, m13_predictions, class_order,
                )
                metric_rows.append({
                    'variant': 'PT005_M13_no_humidity',
                    'pack': PACK,
                    'test_date': test_date,
                    'direction': direction,
                    'seed': seed,
                    'refit_epochs': m13_epochs,
                    'epoch_selection': m13_rule,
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
                    'm22_pt005_bacc': m22_metrics['balanced_accuracy'],
                    'm13_pt005_bacc': m13_metrics['balanced_accuracy'],
                    'm22_refit_epochs': m22_epochs,
                    'm13_refit_epochs': m13_epochs,
                }), flush=True)

    # Persist metrics and inner diagnostics.
    metric_fields = [
        'variant', 'pack', 'test_date', 'direction', 'seed', 'refit_epochs',
        'epoch_selection', 'n_train', 'n_test', 'balanced_accuracy',
        'macro_f1', 'accuracy', 'humidity_available_train_fraction',
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=metric_fields)
    writer.writeheader()
    for row in metric_rows:
        writer.writerow({key: row.get(key) for key in metric_fields})
    write_new(out / 'metrics.csv', buffer.getvalue())

    inner_fields = list(inner_rows[0].keys()) if inner_rows else []
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=inner_fields)
    if inner_fields:
        writer.writeheader()
        writer.writerows(inner_rows)
    write_new(out / 'inner_epoch_diagnostics.csv', buffer.getvalue())
    return {'metric_rows': metric_rows, 'inner_rows': inner_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description='Pack_4 PT-005 full-cohort + humidity Source-only pilot (Q40_UNVERIFIED research).')
    parser.add_argument('--cache-dir', type=Path, default=PT005_CACHE_DIR)
    parser.add_argument('--audit', type=Path, default=PT005_AUDIT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--dry-run', action='store_true', help='load and validate PT-005 cohort only; no artifacts, no training')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or any(seed < 0 for seed in args.seeds):
        raise ValueError('Invalid training budget or seed.')
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    cache_dir = args.cache_dir.expanduser().resolve()
    audit_path = args.audit.expanduser().resolve()
    out = args.out.resolve()
    data = load_pt005_data(args.threads, cache_dir, audit_path, dry_run=args.dry_run)
    print(json.dumps({'stage': 'pt005_cohort_loaded', **data['cohort'],
                      'cache_fingerprint': data['fingerprint'],
                      'elapsed_seconds': round(time.perf_counter() - started, 2)}, ensure_ascii=False), flush=True)
    if args.dry_run:
        print(json.dumps({'stage': 'dry_run_complete', 'training_performed': False,
                          'target_access': 'NONE', 'elapsed_seconds': round(time.perf_counter() - started, 2)}, ensure_ascii=False))
        return 0

    # Refuse to run in a directory with unexpected pre-existing files.
    out.mkdir(parents=True, exist_ok=True)
    unexpected = sorted(p.name for p in out.iterdir() if p.name not in ALLOWED_EXISTING)
    if unexpected:
        raise SystemExit(f'REFUSE: output directory has {len(unexpected)} unexpected entries (use fresh --out): {unexpected[:8]}')
    for name in ('metrics.csv', 'inner_epoch_diagnostics.csv', 'summary.json', 'effective_config.json', 'source_raw_hashes.json'):
        if (out / name).exists():
            raise SystemExit(f'REFUSE: artifact already exists (no overwrite): {out / name}')

    m24 = load_m24_module()
    humidity = build_source_humidity(data, m24, out, dry_run=False)
    runs = run_protocol(data, humidity, out, args, m24)
    metric_rows = runs['metric_rows']

    aggregates = {
        variant: aggregate_rows([row for row in metric_rows if row['variant'] == variant])
        for variant in VARIANTS
    }
    reference = m24_reference()
    elapsed = round(time.perf_counter() - started, 2)
    args_dict = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    summary = {
        'experiment_id': 'TEAM_M25_E1_PACK4_PT005_FULL_HUMIDITY_SOURCE_CV',
        'created_utc': utc_now(),
        'status': 'COMPLETED_SOURCE_ONLY_RESEARCH_PILOT',
        'pack': PACK,
        'protocol': 'M24-style Pack-local date LODO; inner leave-one-date-out lower-median refit epoch; fixed-epoch fallback when <2 dates remain',
        'feature_source': 'PT-005 paired V-cycle source cache (existing audited local cache)',
        'candidate': 'M22 residual-humidity-gate MLP + sqrt pack-class loss (alpha=0.5) on PT-005 features + rebuilt BME688_H features',
        'control': 'M13 mask-aware MLP, class-weighted CE, PT-005 features, no humidity',
        'reference': reference,
        'cohort': data['cohort'],
        'cohort_note': 'PT-005 recovers 149 of the 150 PT-004-missing pairs; the single 7.6 s-gap A record is segmentation_not_ready -> 634 paired. Reference M24 PT-004 is the 485-pair cohort.',
        'dates': data['unique_dates'],
        'seeds': args.seeds,
        'training_budget': {
            'max_epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'dropout': 0.2,
            'patience': args.patience,
            'm22_alpha': M22_ALPHA,
            'torch_threads': args.threads,
        },
        'features': {
            'mox': 'PT-005 paired V-cycle Source feature cache (Q40_UNVERIFIED)',
            'humidity': 'BME688_H features rebuilt from Pack_4 Source raw CSVs only; M18 14-feature schema; M24 parity checked on 485 overlap rows',
            'q40_status': 'Q40_UNVERIFIED',
        },
        'results': aggregates,
        'deltas': {
            'candidate_minus_control_pt005_bacc': aggregates['PT005_M22_humidity']['mean_bacc'] - aggregates['PT005_M13_no_humidity']['mean_bacc'],
            'candidate_minus_m24_pt004_m13_bacc': aggregates['PT005_M22_humidity']['mean_bacc'] - reference['variants']['M24_PT004_M13']['mean_bacc'],
            'candidate_minus_m24_pt004_m22_bacc': aggregates['PT005_M22_humidity']['mean_bacc'] - reference['variants']['M24_PT004_M22']['mean_bacc'],
            'control_minus_m24_pt004_m13_bacc': aggregates['PT005_M13_no_humidity']['mean_bacc'] - reference['variants']['M24_PT004_M13']['mean_bacc'],
            'note': 'PT-005 cohort is 634 pairs vs M24 reference 485 pairs; deltas mix representation, cohort and protocol effects.',
        },
        'target_data_used': False,
        'target_features_accessed': False,
        'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'competition_eligible': False,
        'checkpoints_saved': False,
        'checkpoint_note': 'No weights saved (M24 parity); predictions+metrics are reproducible from fixed seeds, PT-005 cache fingerprint and saved raw hashes.',
        'humidity_available_fraction': sum(
            1 for row in metric_rows if row['variant'] == 'PT005_M22_humidity' and row['humidity_available_train_fraction'] == 1.0
        ) / max(1, sum(1 for row in metric_rows if row['variant'] == 'PT005_M22_humidity')),
        'm24_humidity_parity': humidity['m24_humidity_parity'],
        'hashes': {
            'runner_sha256': sha256_file(Path(__file__).resolve()),
            'm24_runner_sha256': sha256_file(M24_SCRIPT),
            'm22_module_sha256': sha256_file(M22_MODULE),
            'm18_module_sha256': sha256_file(M18_MODULE),
            'pt005_cache_reader_sha256': sha256_file(PT005_READER_MODULE),
            'source_manifest_sha256': sha256_file(MANIFEST),
            'measurement_manifest_sha256': sha256_file(MEASUREMENT_MANIFEST),
            'protocol_sha256': sha256_file(PROTOCOL_PATH),
            'pt005_cache_manifest_sha256': data['cache_manifest_sha256'],
            'pt005_integrity_audit_sha256': sha256_file(PT005_AUDIT),
            'pt005_run_fingerprint': data['fingerprint'],
            'humidity_features_sha256': sha256_file(out / 'humidity/pack4_source_only_humidity_features.csv'),
            'raw_source_hashes_sha256': sha256_file(out / 'source_raw_hashes.json'),
            'm24_reference_summary_sha256': reference['summary_sha256'],
            'm24_reference_metrics_sha256': reference['metrics_sha256'],
        },
        'raw_source_file_count': len(humidity['raw_hash_rows']),
        'raw_hash_checks': {
            'rows': len(humidity['raw_hash_rows']),
            'pt005_cache_raw_sha256_matches': sum(1 for row in humidity['raw_hash_rows'] if row['pt005_cache_raw_sha256_match']),
            'pt005_cache_raw_sha256_mismatches': sum(1 for row in humidity['raw_hash_rows'] if not row['pt005_cache_raw_sha256_match']),
        },
        'environment': {
            'python_version': platform.python_version(),
            'torch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'platform': platform.platform(),
        },
        'argv': sys.argv,
        'elapsed_seconds': elapsed,
        'limitations': [
            'PT-005 and PT-004 are Q40_UNVERIFIED legacy preprocessing paths; not competition-eligible and not Q40-compliant.',
            'PT-005 cohort (634 pairs) differs from M24 PT-004 reference (485 pairs); deltas are not cohort-matched.',
            'No Target raw files, features, labels, predictions, calibration or adaptation were accessed; no Target score is implied.',
            'One Pack (Pack_4) only; fixed-date Source OOF diagnostics, not official WAGG/BACC.',
            'No checkpoints saved; research diagnostic only.',
        ],
    }
    effective_config = {
        'experiment_id': summary['experiment_id'],
        'args': args_dict,
        'environment': summary['environment'],
        'hashes': summary['hashes'],
        'cohort': data['cohort'],
        'dates': data['unique_dates'],
        'seeds': args.seeds,
        'training_budget': summary['training_budget'],
        'target_data_used': False,
        'q40_status': 'Q40_UNVERIFIED',
    }
    write_new_json(out / 'effective_config.json', effective_config)
    write_new_json(out / 'summary.json', summary)
    print(json.dumps({
        'stage': 'complete',
        'out': str(out),
        'summary': str(out / 'summary.json'),
        'results': {k: {'mean_bacc': round(v['mean_bacc'], 6), 'std_bacc': round(v['std_bacc'], 6), 'n': v['n_outer_runs']} for k, v in aggregates.items()},
        'reference': {k: round(v['mean_bacc'], 6) for k, v in reference['variants'].items()},
        'deltas': {k: round(v, 6) for k, v in summary['deltas'].items() if isinstance(v, float)},
        'elapsed_seconds': elapsed,
        'target_data_used': False,
        'q40_status': 'Q40_UNVERIFIED',
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
