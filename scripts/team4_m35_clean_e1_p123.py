"""M35 (Team 4, ML Researcher B) — clean M18-schema E1 humidity on P1-P3, fixed-30.

Compares strict single-sensor vs both-sensor Source augmentation for M13 (no
humidity) and M22 (+ clean M18-schema E1 humidity) on PT-005 cohorts
P1 793 / P2 411 / P3 1025, M24 date folds, seeds 42/43/44, fixed 30 epochs,
A->B and B->A. The held-out date is excluded from both sensor sides.

Humidity: reports/team4_data/humidity_E1_clean_14.csv (Signal Researcher), a
clean M18-schema 14-feature E1 humidity file (h_delta ... h_available), parsed
with the canonical M18 contract (`humidity_values_from_row`, which requires
`h_available` and `humidity_available`). This runner verifies readiness and
coverage before any fit; it does not build or modify humidity features.

Protocol labels (do not merge):
  * M13_strict / M22_strict_E1_M18 = STRICT Source-only cross-sensor: fit on the
    source sensor of the source-train dates only; no Target; zero-shot-compatible.
  * M13_both_sensor / M22_both_sensor_E1_M18 = NON-STRICT both-sensor Source
    augmentation: fit on BOTH sensor sides of the labelled Source train dates
    (held-out date excluded); uses opposite-sensor labelled Source data; NOT
    strict zero-shot and NOT calibration.
P4 is historical only (M29/M28/M30 artifacts) and is not run here.
No Target; Q40_UNVERIFIED; not competition-eligible.

Usage (per pack; several packs/variants may run concurrently into one out dir):
  python scripts/team4_m35_clean_e1_p123.py --packs Pack_3 --variants M22_strict_E1_M18 M22_both_sensor_E1_M18
Finalizer: scripts/team4_m35_finalize.py ; audit: scripts/team4_m35_audit.py.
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
from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_values_from_row  # noqa: E402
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

PACKS = ('Pack_1', 'Pack_2', 'Pack_3')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025}
DATES_EXPECTED = {
    'Pack_1': ('2026-10-06', '2026-10-07', '2026-10-08'),
    'Pack_2': ('2026-10-12', '2026-10-13'),
    'Pack_3': ('2026-10-16', '2026-10-17', '2026-10-18', '2026-10-19'),
}
CLEAN_HUMIDITY = ROOT / 'reports/team4_data/humidity_E1_clean_14.csv'
PT005_CACHE = Path(r'C:\Users\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3') if False else Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3')
PT005_AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
MEASUREMENT_MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
PROTOCOL = ROOT / 'configs/competition_transfer_protocol.json'
MANIFEST_DIR = ROOT / 'data/processed/pt004_7class_pack_manifests'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
DEFAULT_OUT = ROOT / 'artifacts/team4_m35'

VARIANTS = ('M13_strict', 'M13_both_sensor', 'M22_strict_E1_M18', 'M22_both_sensor_E1_M18')
VARIANTS_DEFAULT = ('M22_strict_E1_M18', 'M22_both_sensor_E1_M18')
STRICT = ('M13_strict', 'M22_strict_E1_M18')
AUG = ('M13_both_sensor', 'M22_both_sensor_E1_M18')
PROTOCOL_BY_VARIANT = {v: ('STRICT' if v in STRICT else 'NON_STRICT') for v in VARIANTS}
PROTOCOL_LABEL = {
    'STRICT': 'STRICT Source-only cross-sensor: fit on source-sensor Source-train dates only; fixed-30; no Target; zero-shot-compatible.',
    'NON_STRICT': 'NON-STRICT / separate protocol: both-sensor Source augmentation (fit on BOTH sensors of labelled Source-train dates; held-out date excluded; uses opposite-sensor labelled Source data; NOT strict zero-shot, NOT calibration).',
}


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


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f'REFUSE: artifact exists (no overwrite): {path}')
    path.write_text(text, encoding='utf-8')


def write_new_json(path: Path, payload: object) -> None:
    write_new(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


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
        'per_class': {labels[i]: {'precision': float(precision[i].item()), 'recall': float(recall[i].item()),
                                  'f1': float(f1[i].item()), 'support': int(support[i].item())} for i in range(len(labels))},
    }


def load_clean_humidity(needed_packs: tuple[str, ...], path: Path) -> dict:
    """Load and verify the clean M18-schema E1 humidity file (fail-closed)."""
    if not path.is_file():
        raise SystemExit(f'NOT_READY: clean humidity file missing: {path}')
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f'NOT_READY: clean humidity file is empty: {path}')
    columns = list(rows[0].keys())
    required = {'sample_id', 'sensor', 'humidity_available', 'h_available'} | set(HUMIDITY_FEATURES)
    missing_cols = sorted(required - set(columns))
    if missing_cols:
        raise SystemExit(f'CLEAN_HUMIDITY_SCHEMA_MISSING: {missing_cols}')
    by_pack: dict[str, dict[tuple[str, str], list[float | None]]] = {p: {} for p in needed_packs}
    flags = {'rows': 0, 'h_available_zero': 0, 'none_values': 0, 'foreign_pack_rows': 0}
    for row in rows:
        flags['rows'] += 1
        pack = row.get('pack', '')
        if pack not in needed_packs:
            flags['foreign_pack_rows'] += 1
            continue
        values = humidity_values_from_row(row)  # validates h_available/humidity_available contract
        if int(values[-1]) != 1:
            flags['h_available_zero'] += 1
        if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in values):
            flags['none_values'] += 1
        by_pack[pack][(row['sample_id'], row['sensor'])] = values
    if flags['h_available_zero'] or flags['none_values']:
        raise SystemExit(f'CLEAN_HUMIDITY_NOT_USABLE: {flags}')
    return {'path': path, 'columns': columns, 'by_pack': by_pack, 'flags': flags,
            'sha256': sha256_file(path), 'size': path.stat().st_size}


def load_pack(pack: str, clean: dict, threads: int) -> dict:
    manifest_path = MANIFEST_DIR / f'{pack}.csv'
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    excluded = tuple(str(v) for v in protocol.get('exclude_dates_from_primary_cv', {}).get(pack, []))
    metadata = read_measurement_metadata_without_labels(MEASUREMENT_MANIFEST)
    primary = [r for r in metadata if r.get('pack') == pack and str(r.get('primary_cv_eligible', '')).strip().lower() == 'true']
    primary_ids = {r['sample_id'] for r in primary}
    labels = {r['sample_id']: r for r in read_source_measurement_rows(MEASUREMENT_MANIFEST, expected_source_ids=primary_ids)}
    measurements = [{**r, **labels[r['sample_id']]} for r in primary]
    plan = build_source_train_plan_from_measurements(measurements, pack=pack, excluded_dates=excluded, plan_id=f'TEAM4_M35_{pack}_PT005_plan')
    cache_manifest = json.loads((PT005_CACHE / 'run_manifest.json').read_text(encoding='utf-8'))
    fingerprint = str(cache_manifest['run_fingerprint'])
    batches = {}
    for sensor in ('A', 'B'):
        batches[sensor] = load_pt005_source_train_batch(
            PT005_CACHE, plan, sensor=sensor, expected_run_fingerprint=fingerprint, audit_report_path=PT005_AUDIT,
        ).batch
    index = {s: {sid: i for i, sid in enumerate(batches[s].sample_ids)} for s in ('A', 'B')}
    h_table = clean['by_pack'][pack]
    h_ids = {sid for sid, _ in h_table}
    if not h_ids <= primary_ids:
        raise RuntimeError(f'{pack}: clean humidity contains IDs outside primary-eligible manifest cohort')
    common_ids = sorted(set(index['A']) & set(index['B']) & h_ids)
    if len(common_ids) != COHORT_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: expected {COHORT_EXPECTED[pack]} common IDs, got {len(common_ids)}')
    for sensor in ('A', 'B'):
        missing = [sid for sid in common_ids if (sid, sensor) not in h_table]
        if missing:
            raise RuntimeError(f'{pack}: clean humidity missing {len(missing)} {sensor} rows, e.g. {missing[:3]}')
    date_by_id = {r['sample_id']: r['measurement_date'] for r in primary}
    dates = [str(date_by_id[sid]) for sid in common_ids]
    unique_dates = tuple(sorted(set(dates)))
    if unique_dates != DATES_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: date folds {unique_dates} != M24 expected {DATES_EXPECTED[pack]}')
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
    humidity_by_sensor = {s: [h_table[(sid, s)] for sid in common_ids] for s in ('A', 'B')}
    return {
        'pack': pack, 'class_order': class_order, 'common_ids': common_ids, 'y': y,
        'dates': dates, 'unique_dates': list(unique_dates), 'x_by_sensor': x_by_sensor,
        'mask_by_sensor': mask_by_sensor, 'humidity_by_sensor': humidity_by_sensor,
        'manifest_path': manifest_path, 'pt005_fingerprint': fingerprint,
        'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
        'a_loaded': len(batches['A'].sample_ids), 'b_loaded': len(batches['B'].sample_ids),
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
    preprocessing = f'pt005_paired_vcycle_v2_clean_E1_clean14_q40_unverified:{data["pt005_fingerprint"][:16]}'
    base_cfg = dict(max_epochs=args.fixed_epochs, batch_size=args.batch_size, learning_rate=1e-3,
                    weight_decay=1e-4, dropout=0.2, patience=args.patience, seed=seed)
    is_aug = variant in AUG
    is_m13 = variant.startswith('M13')
    if is_aug:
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

    if is_m13:
        result = train_source_model(
            x_train, y_fit, pack=pack, class_order=class_order, sensor=train_sensor,
            preprocessing_version=preprocessing, config=TrainingConfig(**base_cfg),
            feature_mask=m_train, device='cpu',
        )
        x_test_norm = apply_normalizer(x_target.index_select(0, x_test_t), result.normalizer,
                                       feature_mask=m_target.index_select(0, x_test_t))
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
    parser = argparse.ArgumentParser(description='M35 clean M18-schema E1 humidity P1-P3 fixed-30 runner.')
    parser.add_argument('--packs', nargs='+', default=list(PACKS), choices=PACKS)
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS_DEFAULT), choices=VARIANTS)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--humidity', type=Path, default=CLEAN_HUMIDITY)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'predictions').mkdir(exist_ok=True)
    (out / 'parts').mkdir(exist_ok=True)
    clean = load_clean_humidity(tuple(args.packs), args.humidity.resolve())
    print(json.dumps({'stage': 'clean_humidity_ready', 'path': str(clean['path']), 'sha256': clean['sha256'],
                      'rows': clean['flags']['rows'], 'columns': len(clean['columns']),
                      'per_pack_rows': {p: len(clean['by_pack'][p]) for p in args.packs},
                      'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    for pack in args.packs:
        data = load_pack(pack, clean, args.threads)
        print(json.dumps({'stage': 'cohort_ready', 'pack': pack, 'n': len(data['common_ids']),
                          'dates': data['unique_dates'],
                          'n_test_by_date': {d: sum(1 for x in data['dates'] if x == d) for d in data['unique_dates']},
                          'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
        class_order = data['class_order']
        for variant in args.variants:
            part_path = out / 'parts' / f'{pack}__{variant}.csv'
            if part_path.exists():
                raise SystemExit(f'REFUSE: part exists: {part_path}')
            fields = ['pack', 'variant', 'protocol', 'test_date', 'direction', 'seed', 'refit_epochs',
                      'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n',
                      'balanced_accuracy', 'macro_f1', 'accuracy']
            rows: list[dict] = []
            for test_date in data['unique_dates']:
                train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
                test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
                test_ids = [data['common_ids'][i] for i in test_indices]
                for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
                    for seed in args.seeds:
                        res = fit_variant(variant, data, train_sensor, test_sensor, train_indices, test_indices, seed, args)
                        payload = res['payload']
                        pred_path = out / 'predictions' / f'{pack}__{variant}__{direction}__{test_date}__seed{seed}.csv'
                        if pred_path.exists():
                            raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
                        with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                            writer = csv.writer(stream)
                            writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                            for sid, t, p in zip(test_ids, res['y_test'].tolist(), res['pred'].tolist()):
                                writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                        rows.append({
                            'pack': pack, 'variant': variant, 'protocol': PROTOCOL_BY_VARIANT[variant],
                            'test_date': test_date, 'direction': direction, 'seed': seed,
                            'refit_epochs': args.fixed_epochs, 'epoch_selection': 'predeclared_fixed_epoch',
                            'n_train': res['n_train'], 'n_test': len(test_indices),
                            'n_train_per_sensor': len(train_indices), 'cohort_n': len(data['common_ids']),
                            'balanced_accuracy': payload['balanced_accuracy'],
                            'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                        })
                        # Incremental part write (safe if interrupted).
                        buffer = io.StringIO()
                        writer = csv.DictWriter(buffer, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                        tmp = part_path.with_suffix('.csv.tmp')
                        tmp.write_text(buffer.getvalue(), encoding='utf-8')
                        tmp.replace(part_path)
                        print(json.dumps({'stage': 'fold_done', 'pack': pack, 'variant': variant,
                                          'test_date': test_date, 'direction': direction, 'seed': seed,
                                          'bacc': round(payload['balanced_accuracy'], 6),
                                          'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
            print(json.dumps({'stage': 'variant_done', 'pack': pack, 'variant': variant,
                              'mean_bacc': round(statistics.mean(r['balanced_accuracy'] for r in rows), 6),
                              'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    print(json.dumps({'stage': 'run_complete', 'out': str(out), 'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
