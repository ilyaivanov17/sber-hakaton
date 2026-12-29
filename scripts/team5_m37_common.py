"""Shared Source-only helpers for M37 (team5): clean M18 14-feature E1 vs V-sweep on P1-P3.

M37 protocol (predeclared, no Target, Q40_UNVERIFIED, not competition-eligible):
  * PT-005 paired cohorts P1 793 / P2 411 / P3 1025 (local 1,025-ID P3 cohort),
    M24 date LODO folds, seeds 42/43/44, fixed 30 epochs, both directions;
  * clean M18-order 14-feature humidity tables
    reports/team4_data/humidity_E1_clean_14.csv and humidity_Vsweep_clean_14.csv;
  * M22 residual-humidity-gate MLP + sqrt Pack-by-class loss (alpha=0.5);
  * STRICT: fit on source sensor of Source-train dates only (zero-shot-compatible);
  * AUG: non-strict both-sensor Source augmentation (both sensors of Source-train
    dates, shared train normalizer, shuffled batches);
  * AUG_ALL: non-strict both-sensor Source augmentation + per-sensor train-fitted
    normalization + sensor-stratified 50/50 batches with per-batch equal sensor loss.
E1 vs V-sweep differ only in the humidity table fed to the identical 14-dim encoder.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_values_from_row  # noqa: E402
from src.torch_native.metrics import compute_classification_metrics  # noqa: E402
from src.torch_native.preprocessing.pt005_cache_reader import load_pt005_source_train_batch  # noqa: E402
from src.torch_native.source_plan import build_source_train_plan_from_measurements  # noqa: E402
from src.torch_native.target_eval import (  # noqa: E402
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
)

# P1-P3 are the M37 run packs. Pack_4 is listed only so the independent audit can
# reproduce one historical clean-ExpA fold for AUG_ALL code parity; it is never run
# as a new M37 result.
PACKS_P123 = ('Pack_1', 'Pack_2', 'Pack_3')
ALL_PACKS = ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4')
COHORT_EXPECTED = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025, 'Pack_4': 634}
DATES_EXPECTED = {
    'Pack_1': ('2026-10-06', '2026-10-07', '2026-10-08'),
    'Pack_2': ('2026-10-12', '2026-10-13'),
    'Pack_3': ('2026-10-16', '2026-10-17', '2026-10-18', '2026-10-19'),
    'Pack_4': ('2026-10-19', '2026-10-20', '2026-10-21'),
}
PT005_CACHE = Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3')
PT005_AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
MEASUREMENT_MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
PROTOCOL = ROOT / 'configs/competition_transfer_protocol.json'
MANIFEST_DIR = ROOT / 'data/processed/pt004_7class_pack_manifests'
CLEAN_E1 = ROOT / 'reports/team4_data/humidity_E1_clean_14.csv'
CLEAN_VS = ROOT / 'reports/team4_data/humidity_Vsweep_clean_14.csv'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
NORM_MODULE = ROOT / 'src/torch_native/normalization.py'
M35_DIR = ROOT / 'artifacts/team4_m35'
EXPA_DIR = ROOT / 'artifacts/team4_expA'
DEFAULT_OUT = ROOT / 'artifacts/team5_m37'

STRICT_LABEL = ('STRICT Source-only cross-sensor: fit on the source sensor of the Source-train '
                'dates only; fixed-30; no Target; zero-shot-compatible.')
NONSTRICT_LABEL = ('NON-STRICT / separate protocol: both-sensor Source augmentation (fit on BOTH '
                   'sensors of labelled Source-train dates; held-out date excluded; uses '
                   'opposite-sensor labelled Source data; NOT strict zero-shot, NOT calibration).')

VARIANTS = {
    'STRICT_E1_clean': {'family': 'STRICT', 'mode': 'strict', 'humidity': 'e1',
                        'norm': 'shared', 'sampling': 'shuffled', 'protocol': 'STRICT'},
    'STRICT_Vsweep_clean': {'family': 'STRICT', 'mode': 'strict', 'humidity': 'vsweep',
                            'norm': 'shared', 'sampling': 'shuffled', 'protocol': 'STRICT'},
    'AUG_E1_clean': {'family': 'AUG', 'mode': 'both', 'humidity': 'e1',
                     'norm': 'shared', 'sampling': 'shuffled', 'protocol': 'NON_STRICT'},
    'AUG_Vsweep_clean': {'family': 'AUG', 'mode': 'both', 'humidity': 'vsweep',
                         'norm': 'shared', 'sampling': 'shuffled', 'protocol': 'NON_STRICT'},
    'AUG_ALL_E1_clean': {'family': 'AUG_ALL', 'mode': 'both', 'humidity': 'e1',
                         'norm': 'per_sensor', 'sampling': 'sensor_balanced', 'protocol': 'NON_STRICT'},
    'AUG_ALL_Vsweep_clean': {'family': 'AUG_ALL', 'mode': 'both', 'humidity': 'vsweep',
                             'norm': 'per_sensor', 'sampling': 'sensor_balanced', 'protocol': 'NON_STRICT'},
}
CORE_VARIANTS = ('STRICT_E1_clean', 'STRICT_Vsweep_clean', 'AUG_ALL_E1_clean', 'AUG_ALL_Vsweep_clean')
ALL_VARIANTS = ('STRICT_E1_clean', 'STRICT_Vsweep_clean', 'AUG_E1_clean', 'AUG_Vsweep_clean',
                'AUG_ALL_E1_clean', 'AUG_ALL_Vsweep_clean')
EXPECTED_SEEDS = (42, 43, 44)
DIRECTIONS = ('A_to_B', 'B_to_A')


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


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    """Same BACC/macro-F1/accuracy/per-class/confusion contract used by M35/ExpA."""
    metric = compute_classification_metrics(y_true, y_pred, require_all_true_classes=True)
    precision = metric.per_class_precision.double()
    recall = metric.per_class_recall.double()
    f1 = torch.where(precision + recall > 0,
                     2 * precision * recall / (precision + recall).clamp_min(1e-12),
                     torch.zeros_like(precision))
    matrix = metric.confusion_matrix
    support = matrix.sum(dim=1)
    return {
        'n': int(y_true.numel()),
        'balanced_accuracy': float(metric.balanced_accuracy.item()),
        'macro_f1': float(f1.mean().item()),
        'accuracy': float(torch.diagonal(matrix).sum().item() / matrix.sum().item()),
        'labels': list(labels),
        'confusion_matrix': matrix.tolist(),
        'per_class': {labels[i]: {'precision': float(precision[i].item()),
                                  'recall': float(recall[i].item()),
                                  'f1': float(f1[i].item()),
                                  'support': int(support[i].item())} for i in range(len(labels))},
    }


def load_clean_humidity(path: Path, needed_packs: tuple[str, ...], label: str) -> dict:
    """Load and fail-closed verify a clean M18 14-feature humidity CSV."""
    if not path.is_file():
        raise SystemExit(f'NOT_READY: clean humidity file missing: {path}')
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f'NOT_READY: clean humidity file empty: {path}')
    columns = list(rows[0].keys())
    required = {'sample_id', 'sensor', 'pack', 'humidity_available', 'h_available'} | set(HUMIDITY_FEATURES)
    missing = sorted(required - set(columns))
    if missing:
        raise SystemExit(f'CLEAN_HUMIDITY_SCHEMA_MISSING({label}): {missing}')
    by_pack: dict[str, dict[tuple[str, str], list[float]]] = {p: {} for p in needed_packs}
    flags = {'rows': 0, 'h_available_zero': 0, 'none_values': 0, 'foreign_pack_rows': 0}
    for row in rows:
        flags['rows'] += 1
        pack = row.get('pack', '')
        if pack not in needed_packs:
            flags['foreign_pack_rows'] += 1
            continue
        try:
            values = humidity_values_from_row(row)
        except ValueError as exc:
            raise SystemExit(f'CLEAN_HUMIDITY_CONTRACT({label}): {exc}') from None
        if len(values) != len(HUMIDITY_FEATURES):
            raise SystemExit(f'CLEAN_HUMIDITY_WIDTH({label}): {len(values)}')
        if any(v is None or not math.isfinite(float(v)) for v in values):
            flags['none_values'] += 1
            raise SystemExit(f'CLEAN_HUMIDITY_NOT_USABLE({label}): {flags}')
        if int(values[-1]) != 1:
            flags['h_available_zero'] += 1
            raise SystemExit(f'CLEAN_HUMIDITY_NOT_AVAILABLE({label}): {flags}')
        key = (row['sample_id'], row['sensor'])
        if key in by_pack[pack]:
            raise SystemExit(f'CLEAN_HUMIDITY_DUPLICATE({label}): {pack} {key}')
        by_pack[pack][key] = [float(v) for v in values]
    return {
        'path': path, 'label': label, 'columns': columns, 'flags': flags,
        'by_pack': by_pack, 'sha256': sha256_file(path), 'size': path.stat().st_size,
        'pack_row_counts': {p: len(by_pack[p]) for p in needed_packs},
    }


def _source_metadata(pack: str) -> dict:
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    excluded = tuple(str(v) for v in protocol.get('exclude_dates_from_primary_cv', {}).get(pack, []))
    metadata = read_measurement_metadata_without_labels(MEASUREMENT_MANIFEST)
    primary = [r for r in metadata
               if r.get('pack') == pack and str(r.get('primary_cv_eligible', '')).strip().lower() == 'true']
    primary_ids = {r['sample_id'] for r in primary}
    labels = {r['sample_id']: r for r in read_source_measurement_rows(
        MEASUREMENT_MANIFEST, expected_source_ids=primary_ids)}
    measurements = [{**r, **labels[r['sample_id']]} for r in primary]
    return {'protocol': protocol, 'excluded': excluded, 'metadata': metadata, 'primary': primary,
            'primary_ids': primary_ids, 'labels': labels, 'measurements': measurements}


def load_pack_data(pack: str, e1: dict, vsweep: dict, threads: int = 8) -> dict:
    """Assemble the PT-005 cohort + both clean humidity tables for one Pack.

    Only Source metadata/cache and the two clean Source humidity tables are read.
    """
    meta = _source_metadata(pack)
    plan = build_source_train_plan_from_measurements(
        meta['measurements'], pack=pack, excluded_dates=meta['excluded'],
        plan_id=f'TEAM5_M37_{pack}_PT005_plan')
    cache_manifest = json.loads((PT005_CACHE / 'run_manifest.json').read_text(encoding='utf-8'))
    fingerprint = str(cache_manifest['run_fingerprint'])
    batches = {}
    for sensor in ('A', 'B'):
        batches[sensor] = load_pt005_source_train_batch(
            PT005_CACHE, plan, sensor=sensor, expected_run_fingerprint=fingerprint,
            audit_report_path=PT005_AUDIT).batch
    index = {s: {sid: i for i, sid in enumerate(batches[s].sample_ids)} for s in ('A', 'B')}
    e1_table = e1['by_pack'][pack]
    vs_table = vsweep['by_pack'][pack]
    e1_ids = {sid for sid, _ in e1_table}
    vs_ids = {sid for sid, _ in vs_table}
    if not e1_ids <= meta['primary_ids'] or not vs_ids <= meta['primary_ids']:
        raise RuntimeError(f'{pack}: clean humidity contains IDs outside primary-eligible manifest cohort')
    if e1_ids != vs_ids:
        raise RuntimeError(f'{pack}: E1 and V-sweep clean tables cover different IDs')
    common_ids = sorted(set(index['A']) & set(index['B']) & e1_ids)
    if len(common_ids) != COHORT_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: expected {COHORT_EXPECTED[pack]} common IDs, got {len(common_ids)}')
    for sensor in ('A', 'B'):
        for name, table in (('E1', e1_table), ('Vsweep', vs_table)):
            missing = [sid for sid in common_ids if (sid, sensor) not in table]
            if missing:
                raise RuntimeError(f'{pack}: {name} clean humidity missing {len(missing)} {sensor} rows, e.g. {missing[:3]}')
    date_by_id = {r['sample_id']: str(r['measurement_date']) for r in meta['primary']}
    dates = [date_by_id[sid] for sid in common_ids]
    unique_dates = tuple(sorted(set(dates)))
    if unique_dates != DATES_EXPECTED[pack]:
        raise RuntimeError(f'{pack}: date folds {unique_dates} != M24 expected {DATES_EXPECTED[pack]}')
    class_order = pack_class_order(pack)
    x_by_sensor, mask_by_sensor = {}, {}
    for sensor in ('A', 'B'):
        idx = torch.tensor([index[sensor][sid] for sid in common_ids], dtype=torch.long)
        x_by_sensor[sensor] = batches[sensor].features.index_select(0, idx).contiguous()
        mask_by_sensor[sensor] = batches[sensor].feature_masks.index_select(0, idx).contiguous()
    y = batches['A'].labels.index_select(
        0, torch.tensor([index['A'][sid] for sid in common_ids], dtype=torch.long))
    y_b = batches['B'].labels.index_select(
        0, torch.tensor([index['B'][sid] for sid in common_ids], dtype=torch.long))
    if not torch.equal(y, y_b):
        raise RuntimeError(f'{pack}: A/B labels differ')
    for date in unique_dates:
        present = {class_order[int(v)] for sid, v in zip(common_ids, y.tolist()) if date_by_id[sid] == date}
        if present != set(class_order):
            raise RuntimeError(f'{pack}: date {date} lacks classes')
    h_e1 = {s: [e1_table[(sid, s)] for sid in common_ids] for s in ('A', 'B')}
    h_vs = {s: [vs_table[(sid, s)] for sid in common_ids] for s in ('A', 'B')}
    diff_rows = sum(1 for s in ('A', 'B') for a, b in zip(h_e1[s], h_vs[s]) if a != b)
    diff_cells = sum(1 for s in ('A', 'B') for a, b in zip(h_e1[s], h_vs[s])
                     for x, z in zip(a, b) if x != z)
    feature_diff = {feature: sum(1 for s in ('A', 'B') for a, b in zip(h_e1[s], h_vs[s])
                                 if a[i] != b[i]) for i, feature in enumerate(HUMIDITY_FEATURES)}
    manifest_path = MANIFEST_DIR / f'{pack}.csv'
    return {
        'pack': pack, 'class_order': class_order, 'common_ids': common_ids, 'y': y,
        'dates': dates, 'unique_dates': list(unique_dates), 'x_by_sensor': x_by_sensor,
        'mask_by_sensor': mask_by_sensor,
        'humidity_e1': h_e1, 'humidity_vsweep': h_vs,
        'humidity_diff': {'rows_any_feature_diff': diff_rows, 'cells_diff': diff_cells,
                          'rows_total': 2 * len(common_ids), 'per_feature_diff_rows': feature_diff},
        'manifest_path': manifest_path,
        'pt005_fingerprint': fingerprint,
        'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
        'date_by_id': {sid: date_by_id[sid] for sid in common_ids},
        'label_by_id': {sid: class_order[int(v)] for sid, v in zip(common_ids, y.tolist())},
    }


def expected_manifest_labels(pack: str) -> dict:
    """Independent expected labels/dates for the primary manifest cohort of a Pack."""
    meta = _source_metadata(pack)
    class_order = pack_class_order(pack)
    date_by_id, label_by_id = {}, {}
    for r in meta['primary']:
        sid = r['sample_id']
        run_type = meta['labels'][sid]['run_type']
        label = f'{pack}::{run_type}'
        if label not in class_order:
            raise RuntimeError(f'{pack}: manifest run_type {run_type!r} not in Pack-local class order')
        date_by_id[sid] = str(r['measurement_date'])
        label_by_id[sid] = label
    return {'cohort_ids': sorted(meta['primary_ids']), 'date_by_id': date_by_id,
            'label_by_id': label_by_id, 'dates': DATES_EXPECTED[pack]}


def pack_runs(pack: str, seeds: tuple[int, ...] = EXPECTED_SEEDS) -> list[tuple[str, str, int]]:
    """All (test_date, direction, seed) outer runs for one Pack."""
    out = []
    for date in DATES_EXPECTED[pack]:
        for direction in DIRECTIONS:
            for seed in seeds:
                out.append((date, direction, int(seed)))
    return out


def n_test_by_date(pack: str) -> dict[str, int]:
    meta = _source_metadata(pack)
    counts: dict[str, int] = {}
    for r in meta['primary']:
        d = str(r['measurement_date'])
        counts[d] = counts.get(d, 0) + 1
    return {d: counts[d] for d in DATES_EXPECTED[pack]}


def prediction_filename(pack: str, variant: str, direction: str, test_date: str, seed: int) -> str:
    return f'{pack}__{variant}__{direction}__{test_date}__seed{seed}.csv'


def part_filename(pack: str, variant: str) -> str:
    return f'{pack}__{variant}.csv'


def environment(threads: int | None = None) -> dict:
    env = {'python': platform.python_version(), 'torch': torch.__version__,
           'cuda': torch.cuda.is_available(), 'platform': platform.platform()}
    if threads is not None:
        env['threads'] = threads
    return env
