"""M34 (Team 3, ML Researcher B) — improve both-sensor Source augmentation on Pack_4.

Question: can the M29 both-sensor Source-augmentation result (Pack_4, BACC .5932)
be improved by sensor-balanced sampling/loss, per-sensor normalization, and/or
V-sweep-only humidity instead of whole-phase E1 humidity?

Protocol (identical folds/cohort/seeds for every variant):
  * Pack_4 PT-005 634 cohort (M24 date LODO: 3 dates, held-out date excluded);
  * 3 seeds (42, 43, 44), predeclared fixed 30 epochs (no inner selection);
  * both directions A->B and B->A; 18 outer runs per variant;
  * NO Target access; Q40_UNVERIFIED; no outer-TEST tuning (all variants are
    predeclared and reported in full; none is selected on the held-out date).

Protocol labels (do not merge):
  * STRICT_E1_M22 — strict Source-only cross-sensor control: M22 + whole-phase
    E1 humidity (14 features), fit on the source sensor of the source-train dates
    only, fixed-30. Control value from M28/M29: BACC .3120.
  * AUG_* — NON-STRICT / separate protocol: the model is fit on BOTH sensor
    sides of the labelled Source train dates (source sensor + opposite sensor)
    and evaluated cross-sensor on the held-out date. The held-out date is
    excluded from both sensor sides. It uses labelled Source data only (no
    Target), but the opposite sensor's labelled records are in fit; therefore it
    must not be reported as strict zero-shot or as calibration. Control value
    from M29: BACC .5932 (AUG_E1_M22 reproduces the M29 protocol).

Default variants (controls reused read-only from audited artifacts; new variants trained here):
  AUG_E1_M22               both-sensor, whole-phase E1 humidity, shared norm, shuffled batches (= M29 protocol; reused from M29)
  AUG_VSWEEP_M22           both-sensor, V-sweep-only 4-dim humidity, shared norm, shuffled batches (trained here)
  AUG_SBAL_M22             both-sensor, E1, shared norm, sensor-stratified batches (50/50) + per-batch sensor-balanced loss (trained here)
  AUG_PSNORM_M22           both-sensor, E1, per-sensor train-fitted normalization, shuffled batches (trained here)
  AUG_ALL_M22              both-sensor, V-sweep, per-sensor normalization, sensor-stratified batches (trained here)
  STRICT_E1_M22            strict M22+E1 fixed-30 control (reused from M25/M28; = .3120)
Optional non-default variants (runner supports, not run by default):
  AUG_VSWEEP_PSNORM_M22    both-sensor, V-sweep, per-sensor normalization
  AUG_OPP_HI_M22           both-sensor, E1, M22 weights with opposite/test-side sensor mass 2/3

Humidity definitions:
  * whole-phase E1 = 14-feature M18-schema source humidity from
    artifacts/team_m25_pack4_pt005_h_20261229/humidity/pack4_source_only_humidity_features.csv
    (all-row whole-phase medians; the same humidity used by M25/E1, M28, M29).
  * V-sweep-only = the 4 raw V-sweep summaries used by M27
    (v_h_delta, v_h_purge_median, v_h_analyte_median, v_h_air_median) from
    reports/team2_data/v_sweep_humidity_features.csv. To feed the frozen
    14-dim M22 humidity encoder without modifying shared source modules, the 4
    values are placed in slots 0-3 and slots 4-13 are deterministic zeros; the
    train-only humidity scaler maps those constant slots to exactly 0, so the
    effective humidity input is 4-dimensional.

Output: artifacts/team3_m34/ (predictions, metrics.csv, confusions.json,
per_class_metrics.csv, summary.json, run.log; REPORT.md written after run).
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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import team2_m28_epoch_ablation as m28  # noqa: E402
import team_m25_source_attribution_runner as attr  # noqa: E402
from src.torch_native.m18_humidity import (  # noqa: E402
    HUMIDITY_FEATURES,
    fit_humidity_scaler,
    humidity_tensor,
)
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    M22Model,
    pack_balanced_cross_entropy,
    pack_class_sample_weights,
)
from src.torch_native.normalization import apply_normalizer, fit_normalizer  # noqa: E402

DEFAULT_OUT = ROOT / 'artifacts/team3_m34'
M29_OUT = ROOT / 'artifacts/team2_m29'
M28_OUT = ROOT / 'artifacts/team2_m28'
M25_FIXED = ROOT / 'artifacts/team_m25_ml_20261229/pt005_vs_pt004/p4_pt005_634_m22_fixed'
VSWEEP_CSV = ROOT / 'reports/team2_data/v_sweep_humidity_features.csv'
MANIFEST = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_4.csv'

# M27 V-sweep-only humidity definition (4 raw V-sweep summaries).
VSWEEP_COLUMNS = ('v_h_delta', 'v_h_purge_median', 'v_h_analyte_median', 'v_h_air_median')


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


STRICT_LABEL = ('STRICT Source-only cross-sensor control: M22 + whole-phase E1 humidity, '
                'fit on source-sensor Source-train dates only; fixed-30. Comparison only; '
                'not a both-sensor variant.')
NONSTRICT_LABEL = ('NON-STRICT / separate protocol: both-sensor Source augmentation. Model is fit on labelled '
                   'Source train dates from BOTH sensors (source sensor + opposite sensor); the held-out date is '
                   'excluded from both sensor sides. No Target used. Uses opposite-sensor labelled Source data, so '
                   'it is NOT strict zero-shot and NOT calibration; report separately from strict results.')

VARIANTS: dict[str, dict] = {
    # source = where the predictions/controls come from: 'train' (this runner) or a
    # pre-existing audited artifact (controls reused read-only; hashes recorded).
    'STRICT_E1_M22': {
        'mode': 'strict', 'humidity': 'e1', 'norm': 'shared', 'sampling': 'shuffled',
        'sensor_weight': 'equal', 'protocol': 'STRICT', 'label': STRICT_LABEL,
        'source': 'm25_fixed30',
    },
    'AUG_E1_M22': {
        'mode': 'aug', 'humidity': 'e1', 'norm': 'shared', 'sampling': 'shuffled',
        'sensor_weight': 'equal', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'm29_both',
    },
    'AUG_VSWEEP_M22': {
        'mode': 'aug', 'humidity': 'vsweep', 'norm': 'shared', 'sampling': 'shuffled',
        'sensor_weight': 'equal', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'train',
    },
    'AUG_SBAL_M22': {
        'mode': 'aug', 'humidity': 'e1', 'norm': 'shared', 'sampling': 'sensor_balanced',
        'sensor_weight': 'equal', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'train',
    },
    'AUG_PSNORM_M22': {
        'mode': 'aug', 'humidity': 'e1', 'norm': 'per_sensor', 'sampling': 'shuffled',
        'sensor_weight': 'equal', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'train',
    },
    'AUG_VSWEEP_PSNORM_M22': {
        'mode': 'aug', 'humidity': 'vsweep', 'norm': 'per_sensor', 'sampling': 'shuffled',
        'sensor_weight': 'equal', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'train',
    },
    'AUG_ALL_M22': {
        'mode': 'aug', 'humidity': 'vsweep', 'norm': 'per_sensor', 'sampling': 'sensor_balanced',
        'sensor_weight': 'equal', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'train',
    },
    'AUG_OPP_HI_M22': {
        'mode': 'aug', 'humidity': 'e1', 'norm': 'shared', 'sampling': 'shuffled',
        'sensor_weight': 'opp_2x', 'protocol': 'NON_STRICT', 'label': NONSTRICT_LABEL,
        'source': 'train',
    },
}
DEFAULT_VARIANTS = [
    'AUG_E1_M22', 'AUG_VSWEEP_M22', 'AUG_SBAL_M22', 'AUG_PSNORM_M22',
    'AUG_ALL_M22', 'STRICT_E1_M22',
]
CONTRASTS = [
    ('AUG_VSWEEP_M22', 'AUG_E1_M22'),
    ('AUG_SBAL_M22', 'AUG_E1_M22'),
    ('AUG_PSNORM_M22', 'AUG_E1_M22'),
    ('AUG_VSWEEP_PSNORM_M22', 'AUG_E1_M22'),
    ('AUG_ALL_M22', 'AUG_E1_M22'),
    ('AUG_OPP_HI_M22', 'AUG_E1_M22'),
    ('STRICT_E1_M22', 'AUG_E1_M22'),
]


def emit(log_path: Path | None, payload: dict) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    print(line, flush=True)
    if log_path is not None:
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')


def load_pack4(threads: int) -> dict:
    """Pack_4 634 cohort + PT-005 features + whole-phase E1 and V-sweep-only humidity."""
    if len(HUMIDITY_FEATURES) != 14:
        raise RuntimeError(f'expected 14 M18 humidity features, got {len(HUMIDITY_FEATURES)}')
    data = m28.pack_data('Pack_4', threads)
    if len(data['common_ids']) != 634:
        raise RuntimeError(f'expected Pack_4 634 cohort, got {len(data["common_ids"])}')
    for sensor in ('A', 'B'):
        if len(data['humidity_by_sensor'][sensor]) != 634:
            raise RuntimeError(f'{sensor}: E1 humidity rows != 634')
        if any(len(row) != 14 for row in data['humidity_by_sensor'][sensor]):
            raise RuntimeError(f'{sensor}: E1 humidity rows are not 14-dim')

    rows = read_csv(VSWEEP_CSV)
    p4 = [r for r in rows if r.get('pack') == 'Pack_4']
    by_key = {(r['sample_id'], r['sensor']): r for r in p4}
    if len(by_key) != 1268:
        raise RuntimeError(f'V-sweep Pack_4 rows expected 1268 (634x2), got {len(by_key)}')
    vsweep: dict[str, list[list[float]]] = {'A': [], 'B': []}
    for sensor in ('A', 'B'):
        for sid in data['common_ids']:
            row = by_key.get((sid, sensor))
            if row is None:
                raise RuntimeError(f'V-sweep humidity missing for {(sid, sensor)}')
            if str(row.get('v_h_available', '')).strip() not in ('1', '1.0'):
                raise RuntimeError(f'V-sweep humidity not available for {(sid, sensor)}')
            if int(float(row.get('v_selected_rows', '0'))) <= 0:
                raise RuntimeError(f'V-sweep humidity has no selected rows for {(sid, sensor)}')
            vals = []
            for column in VSWEEP_COLUMNS:
                raw = row.get(column)
                if raw in (None, ''):
                    raise RuntimeError(f'V-sweep column {column} missing for {(sid, sensor)}')
                value = float(raw)
                if not math.isfinite(value):
                    raise RuntimeError(f'V-sweep column {column} non-finite for {(sid, sensor)}')
                vals.append(value)
            vsweep[sensor].append(vals + [0.0] * (len(HUMIDITY_FEATURES) - len(vals)))
    data['humidity_by_sensor_vsweep'] = vsweep
    data['v_sweep_file'] = VSWEEP_CSV
    data['v_sweep_columns'] = list(VSWEEP_COLUMNS)
    return data


def fit_predict_aug(
    data: dict,
    spec: dict,
    train_sensor: str,
    test_sensor: str,
    train_indices: list[int],
    test_indices: list[int],
    seed: int,
    args,
) -> dict:
    """Both-sensor Source augmentation: fit on BOTH sensors of Source-train dates."""
    humidity_key = 'humidity_by_sensor_vsweep' if spec['humidity'] == 'vsweep' else 'humidity_by_sensor'
    h_all = data[humidity_key]
    tr = torch.tensor(train_indices, dtype=torch.long)
    te = torch.tensor(test_indices, dtype=torch.long)
    n = len(train_indices)

    # Concatenation order mirrors M29: first = source sensor, second = opposite/test-side sensor.
    x1 = data['x_by_sensor'][train_sensor].index_select(0, tr)
    m1 = data['mask_by_sensor'][train_sensor].index_select(0, tr)
    x2 = data['x_by_sensor'][test_sensor].index_select(0, tr)
    m2 = data['mask_by_sensor'][test_sensor].index_select(0, tr)
    y_tr = data['y'].index_select(0, tr)
    x_test = data['x_by_sensor'][test_sensor].index_select(0, te)
    m_test = data['mask_by_sensor'][test_sensor].index_select(0, te)
    h1 = [h_all[train_sensor][i] for i in train_indices]
    h2 = [h_all[test_sensor][i] for i in train_indices]
    h_test = [h_all[test_sensor][i] for i in test_indices]

    x_train = torch.cat([x1, x2], dim=0)
    m_train = torch.cat([m1, m2], dim=0)
    y_train = torch.cat([y_tr, y_tr], dim=0)
    h_train = h1 + h2
    pack_ids = ['Pack_4'] * (2 * n)

    weights, weight_diag = pack_class_sample_weights(y_train, pack_ids, alpha=M22_ALPHA)
    weights = weights.to(dtype=torch.float32)
    sensor_mass = {'source_sensor': float(weights[:n].sum().item()), 'opposite_sensor': float(weights[n:].sum().item())}
    if spec['sensor_weight'] == 'opp_2x':
        adjusted = weights.clone()
        adjusted[n:] *= 2.0
        adjusted = adjusted / adjusted.mean()
        if abs(float(adjusted.mean().item()) - 1.0) > 1e-6:
            raise RuntimeError('opp_2x sensor weights are not mean-1 normalized')
        # Equal class mass must be preserved by sensor reweighting.
        for class_id in range(7):
            mass = float(adjusted[y_train == class_id].sum().item())
            if abs(mass - 2 * n / 7) > 1e-3 * (2 * n / 7):
                raise RuntimeError(f'opp_2x sensor weights broke class mass for class {class_id}')
        weights = adjusted
        sensor_mass = {'source_sensor': float(weights[:n].sum().item()), 'opposite_sensor': float(weights[n:].sum().item())}
    sensor_mass_frac_opposite = sensor_mass['opposite_sensor'] / (sensor_mass['source_sensor'] + sensor_mass['opposite_sensor'])

    if spec['norm'] == 'shared':
        normalizer = fit_normalizer(x_train, feature_mask=m_train)
        x1n = apply_normalizer(x1, normalizer, feature_mask=m1)
        x2n = apply_normalizer(x2, normalizer, feature_mask=m2)
        x_test_n = apply_normalizer(x_test, normalizer, feature_mask=m_test)
    else:
        norm_source = fit_normalizer(x1, feature_mask=m1)
        norm_opposite = fit_normalizer(x2, feature_mask=m2)
        x1n = apply_normalizer(x1, norm_source, feature_mask=m1)
        x2n = apply_normalizer(x2, norm_opposite, feature_mask=m2)
        # test_sensor is the second/opposite sensor; use its own Source-train-fitted stats.
        x_test_n = apply_normalizer(x_test, norm_opposite, feature_mask=m_test)
    x_train_n = torch.cat([x1n, x2n], dim=0)

    hum_means, hum_scales = fit_humidity_scaler(h_train)
    hum_train_n = humidity_tensor(h_train, hum_means, hum_scales)
    hum_test_n = humidity_tensor(h_test, hum_means, hum_scales)

    torch.manual_seed(seed)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(seed)
    model = M22Model(dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    half = args.batch_size // 2
    if half < 1:
        raise RuntimeError('batch_size must be >= 2 for sensor-balanced batching')

    for _epoch in range(1, args.fixed_epochs + 1):
        model.train()
        if spec['sampling'] == 'sensor_balanced':
            # Sensor-stratified batches: first half from source sensor, second half from opposite sensor.
            perm_source = torch.randperm(n, generator=generator)
            perm_opposite = torch.randperm(n, generator=generator)
            for start in range(0, n, half):
                i1 = perm_source[start:start + half]
                i2 = perm_opposite[start:start + half] + n
                indices = torch.cat([i1, i2], dim=0)
                batch_x = x_train_n.index_select(0, indices)
                batch_y = y_train.index_select(0, indices)
                batch_mask = m_train.index_select(0, indices)
                batch_humidity = hum_train_n.index_select(0, indices)
                batch_weights = weights.index_select(0, indices)
                optimizer.zero_grad(set_to_none=True)
                logits, _gate = model(batch_x, batch_humidity, feature_mask=batch_mask, return_gate=True)
                weighted = F.cross_entropy(logits, batch_y, reduction='none') * batch_weights
                k = int(i1.numel())
                # Equal loss mass per sensor within the batch (per-batch sensor-balanced loss).
                loss = 0.5 * weighted[:k].mean() + 0.5 * weighted[k:].mean()
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError('non-finite sensor-balanced loss')
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
                        raise FloatingPointError('non-finite gradient in sensor-balanced run')
                optimizer.step()
        else:
            order = torch.randperm(2 * n, generator=generator)
            for start in range(0, 2 * n, args.batch_size):
                indices = order[start:start + args.batch_size]
                batch_x = x_train_n.index_select(0, indices)
                batch_y = y_train.index_select(0, indices)
                batch_mask = m_train.index_select(0, indices)
                batch_humidity = hum_train_n.index_select(0, indices)
                batch_weights = weights.index_select(0, indices)
                optimizer.zero_grad(set_to_none=True)
                logits, _gate = model(batch_x, batch_humidity, feature_mask=batch_mask, return_gate=True)
                loss = pack_balanced_cross_entropy(logits, batch_y, batch_weights)
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
                        raise FloatingPointError('non-finite gradient in augmented run')
                optimizer.step()

    model.eval()
    with torch.inference_mode():
        logits, _gate = model(x_test_n, hum_test_n, feature_mask=m_test, return_gate=True)
        predictions = logits.argmax(dim=1).cpu()
    return {
        'pred': predictions,
        'n_train': 2 * n,
        'n_test': len(test_indices),
        'sensor_mass': sensor_mass,
        'sensor_mass_frac_opposite': sensor_mass_frac_opposite,
        'n_per_sensor': n,
        'weight_diag': {'alpha': M22_ALPHA, 'n_train': 2 * n,
                        'sample_weight_min': float(weights.min().item()),
                        'sample_weight_max': float(weights.max().item())},
    }


def fit_predict_strict(data: dict, train_sensor: str, test_sensor: str, train_indices: list[int],
                       test_indices: list[int], seed: int, args) -> dict:
    """Strict Source-only control, identical to M28/M29 M22 fixed-30 protocol."""
    res = attr.fit_predict(
        'M22', data, 'Pack_4', train_sensor, test_sensor, train_indices, test_indices, seed,
        max_epochs=args.fixed_epochs, batch_size=args.batch_size, patience=args.patience,
        lr=1e-3, wd=1e-4, dropout=0.2, inner_validation=None, perm_train=None, perm_test=None,
    )
    return {'pred': res['pred'], 'n_train': len(train_indices), 'n_test': len(test_indices),
            'sensor_mass': None, 'sensor_mass_frac_opposite': None, 'n_per_sensor': len(train_indices),
            'weight_diag': None}


def load_reference_control(spec: dict, data: dict, direction: str, test_date: str, seed: int,
                           test_ids: list[str], y_test: torch.Tensor) -> dict:
    """Load a pre-existing audited control prediction file (read-only; parity-checked)."""
    class_order = data['class_order']
    n_test = len(test_ids)
    if spec['source'] == 'm29_both':
        pred_path = M29_OUT / 'predictions' / f'M22_both_sensor_aug_{direction}_{test_date}_seed{seed}.csv'
        mrow = next(r for r in read_csv(M29_OUT / 'metrics.csv') if r['variant'] == 'M22_both_sensor_aug'
                    and r['test_date'] == test_date and r['direction'] == direction and int(r['seed']) == seed)
        n_train = int(mrow['n_train'])
        n_test_ref = int(mrow['n_test'])
        if n_train != 2 * (634 - n_test) or n_test_ref != n_test:
            raise RuntimeError(f'M29 control row arithmetic mismatch: {(n_train, n_test_ref)} vs {(2 * (634 - n_test), n_test)}')
        provenance = 'reused_M29_both_sensor_aug_artifact'
        n_per_sensor = n_train // 2
        frac = 0.5
        expected_bacc = float(mrow['balanced_accuracy'])
        expected_f1 = float(mrow['macro_f1'])
        expected_acc = float(mrow['accuracy'])
    elif spec['source'] == 'm25_fixed30':
        pred_path = M25_FIXED / 'predictions' / f'M22_{direction}_{test_date}_seed{seed}_ep30.csv'
        mrow = next(r for r in read_csv(M25_FIXED / 'metrics.csv') if r['refit_epochs'] == '30'
                    and r['test_date'] == test_date and r['direction'] == direction and int(r['seed']) == seed)
        n_train = int(mrow['n_train'])
        n_test_ref = int(mrow['n_test'])
        if n_train != 634 - n_test or n_test_ref != n_test:
            raise RuntimeError(f'M25 fixed-30 control row arithmetic mismatch: {(n_train, n_test_ref)} vs {(634 - n_test, n_test)}')
        provenance = 'reused_M25_fixed30_M22_E1_artifact'
        n_per_sensor = n_train
        frac = None
        expected_bacc = float(mrow['balanced_accuracy'])
        expected_f1 = float(mrow['macro_f1'])
        expected_acc = float(mrow['accuracy'])
    else:
        raise ValueError(f'not a reference control: {spec["source"]}')

    rows = read_csv(pred_path)
    ids = [r['sample_id'] for r in rows]
    if ids != test_ids:
        raise RuntimeError(f'reference prediction IDs do not match held-out date: {pred_path}')
    true_idx = [class_order.index(r['true_label']) for r in rows]
    if true_idx != y_test.tolist():
        raise RuntimeError(f'reference true labels do not match cohort: {pred_path}')
    pred_idx = [class_order.index(r['predicted_label']) for r in rows]
    pred = torch.tensor(pred_idx, dtype=torch.long)
    payload = attr.metric_payload(y_test, pred, class_order)
    for field, expected in (('balanced_accuracy', expected_bacc), ('macro_f1', expected_f1), ('accuracy', expected_acc)):
        if abs(payload[field] - expected) > 1e-9:
            raise RuntimeError(f'reference metric parity mismatch {field}: {payload[field]} vs {expected} ({pred_path})')
    return {
        'pred': pred, 'n_train': n_train, 'n_test': n_test, 'n_per_sensor': n_per_sensor,
        'sensor_mass': None, 'sensor_mass_frac_opposite': frac,
        'provenance': provenance,
        'reference_prediction_file': str(pred_path.relative_to(ROOT)),
        'reference_prediction_sha256': sha256_file(pred_path),
        'reference_metrics_row': mrow,
    }


def per_class_from_confusion(cm: list[list[int]], labels: tuple[str, ...]) -> list[dict]:
    out = []
    for c, label in enumerate(labels):
        tp = cm[c][c]
        true_n = sum(cm[c])
        pred_n = sum(cm[r][c] for r in range(len(labels)))
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out.append({'class_label': label, 'precision': precision, 'recall': recall, 'f1': f1, 'support': true_n})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description='M34 both-sensor Source augmentation variants on Pack_4.')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--variants', nargs='+', default=DEFAULT_VARIANTS, choices=tuple(VARIANTS))
    args = parser.parse_args()

    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name not in {'run.log'} for p in out.iterdir()):
        raise SystemExit(f'REFUSE: output dir not fresh: {[p.name for p in out.iterdir()][:8]}')
    log_path = out / 'run.log'
    if log_path.exists():
        raise SystemExit(f'REFUSE: run.log exists: {log_path}')
    emit(log_path, {'stage': 'start', 'utc': utc_now(), 'variants': args.variants,
                    'seeds': args.seeds, 'fixed_epochs': args.fixed_epochs,
                    'batch_size': args.batch_size, 'argv': sys.argv})

    data = load_pack4(args.threads)
    class_order = data['class_order']
    emit(log_path, {'stage': 'cohort_ready', 'n': len(data['common_ids']), 'dates': data['unique_dates'],
                    'n_train_per_sensor': {d: len(data['common_ids']) - sum(1 for x in data['dates'] if x == d)
                                           for d in data['unique_dates']},
                    'vsweep_columns': data['v_sweep_columns'], 'elapsed': round(time.perf_counter() - started, 1)})

    pred_dir = out / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    confusions: dict[str, dict] = {v: {'overall': [[0] * 7 for _ in range(7)],
                                       'by_direction': {d: [[0] * 7 for _ in range(7)] for d in ('A_to_B', 'B_to_A')},
                                       'by_date': {dt: [[0] * 7 for _ in range(7)] for dt in data['unique_dates']}}
                                   for v in args.variants}

    for variant in args.variants:
        spec = VARIANTS[variant]
        for test_date in data['unique_dates']:
            train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
            test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
            if set(train_indices) & set(test_indices):
                raise RuntimeError('train/test overlap')
            test_ids = [data['common_ids'][i] for i in test_indices]
            y_test = data['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long))
            for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
                for seed in args.seeds:
                    if spec['source'] != 'train':
                        res = load_reference_control(spec, data, direction, test_date, seed, test_ids, y_test)
                    elif spec['mode'] == 'strict':
                        res = fit_predict_strict(data, train_sensor, test_sensor, train_indices, test_indices, seed, args)
                        res['provenance'] = 'trained_here'
                    else:
                        res = fit_predict_aug(data, spec, train_sensor, test_sensor, train_indices, test_indices, seed, args)
                        res['provenance'] = 'trained_here'
                    pred = res['pred'].to(dtype=torch.long)
                    payload = attr.metric_payload(y_test, pred, class_order)
                    pred_path = pred_dir / f'{variant}_{direction}_{test_date}_seed{seed}.csv'
                    if pred_path.exists():
                        raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
                    with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                        for sid, t, p in zip(test_ids, y_test.tolist(), pred.tolist()):
                            writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                    # Update pooled confusions for this variant.
                    cm = confusions[variant]
                    y_list = y_test.tolist()
                    p_list = pred.tolist()
                    for t, p in zip(y_list, p_list):
                        cm['overall'][t][p] += 1
                        cm['by_direction'][direction][t][p] += 1
                        cm['by_date'][test_date][t][p] += 1
                    rows.append({
                        'variant': variant, 'protocol': spec['protocol'], 'mode': spec['mode'],
                        'humidity_mode': spec['humidity'], 'norm_mode': spec['norm'],
                        'sampling_mode': spec['sampling'], 'sensor_weight_mode': spec['sensor_weight'],
                        'pack': 'Pack_4', 'cohort_n': len(data['common_ids']),
                        'test_date': test_date, 'direction': direction, 'seed': seed,
                        'refit_epochs': args.fixed_epochs, 'epoch_selection': 'predeclared_fixed_epoch',
                        'n_train': res['n_train'], 'n_test': res['n_test'],
                        'n_train_per_sensor': res['n_per_sensor'],
                        'sensor_mass_opposite_frac': res['sensor_mass_frac_opposite'],
                        'provenance': res['provenance'],
                        'reference_prediction_file': res.get('reference_prediction_file', ''),
                        'reference_prediction_sha256': res.get('reference_prediction_sha256', ''),
                        'balanced_accuracy': payload['balanced_accuracy'],
                        'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                    })
                emit(log_path, {'stage': 'fold_done', 'variant': variant, 'test_date': test_date,
                                'direction': direction,
                                'bacc': {r['seed']: round(r['balanced_accuracy'], 6) for r in rows
                                         if r['variant'] == variant and r['test_date'] == test_date and r['direction'] == direction},
                                'elapsed': round(time.perf_counter() - started, 1)})
        sub = [r for r in rows if r['variant'] == variant]
        emit(log_path, {'stage': 'variant_done', 'variant': variant,
                        'mean_bacc': round(statistics.mean(r['balanced_accuracy'] for r in sub), 6),
                        'elapsed': round(time.perf_counter() - started, 1)})

    fields = ['variant', 'protocol', 'mode', 'humidity_mode', 'norm_mode', 'sampling_mode',
              'sensor_weight_mode', 'pack', 'cohort_n', 'test_date', 'direction', 'seed',
              'refit_epochs', 'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor',
              'sensor_mass_opposite_frac', 'provenance', 'reference_prediction_file',
              'reference_prediction_sha256', 'balanced_accuracy', 'macro_f1', 'accuracy']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    write_new(out / 'metrics.csv', buffer.getvalue())

    # Pooled confusions and per-class metrics.
    conf_payload = {'labels': list(class_order), 'variants': confusions}
    write_new_json(out / 'confusions.json', conf_payload)
    pc_buffer = io.StringIO()
    pc_fields = ['variant', 'protocol', 'direction', 'class_label', 'precision', 'recall', 'f1', 'support']
    pc_writer = csv.DictWriter(pc_buffer, fieldnames=pc_fields)
    pc_writer.writeheader()
    for variant in args.variants:
        cmv = confusions[variant]
        for direction in ('overall', 'A_to_B', 'B_to_A'):
            matrix = cmv['overall'] if direction == 'overall' else cmv['by_direction'][direction]
            for item in per_class_from_confusion(matrix, class_order):
                pc_writer.writerow({'variant': variant, 'protocol': VARIANTS[variant]['protocol'],
                                    'direction': direction, **item})
    write_new(out / 'per_class_metrics.csv', pc_buffer.getvalue())

    # Aggregates.
    def aggregate(variant: str) -> dict:
        sub = [r for r in rows if r['variant'] == variant]
        agg = {
            'protocol': VARIANTS[variant]['protocol'],
            'definition': VARIANTS[variant]['label'],
            'n_outer_runs': len(sub),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
            'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d)}
                             for d in ('A_to_B', 'B_to_A')},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt),
                             'n_test': next(r['n_test'] for r in sub if r['test_date'] == dt)}
                        for dt in data['unique_dates']},
            'by_seed': {str(s): statistics.mean(r['balanced_accuracy'] for r in sub if r['seed'] == s) for s in args.seeds},
        }
        if sub[0]['mode'] == 'aug':
            agg['n_train'] = sorted({int(r['n_train']) for r in sub})
            agg['sensor_mass_opposite_frac'] = sorted({round(float(r['sensor_mass_opposite_frac']), 6) for r in sub})
        return agg

    aggregates = {v: aggregate(v) for v in args.variants}

    # Reference controls (read-only; hashes recorded).
    m29_summary = json.loads((M29_OUT / 'summary.json').read_text(encoding='utf-8'))
    m29_both = m29_summary['results']['M22_both_sensor_aug']
    m22_fixed30 = m29_summary['baseline_m28']['P4_PT005_634_fixed30']['M22']
    controls = {
        'm29_both_sensor_aug': {'mean_bacc': m29_both['mean_bacc'], 'std_bacc': m29_both['std_bacc'],
                                'by_direction': {d: m29_both['by_direction'][d]['mean_bacc'] for d in ('A_to_B', 'B_to_A')},
                                'by_date': {dt: m29_both['by_date'][dt]['mean_bacc'] for dt in m29_both['by_date']},
                                'source': 'artifacts/team2_m29/summary.json',
                                'summary_sha256': sha256_file(M29_OUT / 'summary.json')},
        'm22_fixed30_strict': {'mean_bacc': m22_fixed30['mean_bacc'], 'std_bacc': m22_fixed30['std_bacc'],
                               'by_direction': {d: m22_fixed30['by_direction'][d]['mean_bacc'] for d in ('A_to_B', 'B_to_A')},
                               'by_date': {dt: m22_fixed30['by_date'][dt]['mean_bacc'] for dt in m22_fixed30['by_date']},
                               'source': 'artifacts/team2_m28/summary.json via artifacts/team2_m29/summary.json',
                               'm28_summary_sha256': sha256_file(M28_OUT / 'summary.json')},
    }
    deltas = {}
    for v in args.variants:
        deltas[v] = {
            'vs_m29_both_sensor_aug': aggregates[v]['mean_bacc'] - controls['m29_both_sensor_aug']['mean_bacc'],
            'vs_m22_fixed30_strict': aggregates[v]['mean_bacc'] - controls['m22_fixed30_strict']['mean_bacc'],
        }
    paired_contrasts = {}
    for cand, base in CONTRASTS:
        if cand not in args.variants or base not in args.variants:
            continue
        key = lambda r: (r['test_date'], r['direction'], r['seed'])
        cmap = {key(r): r['balanced_accuracy'] for r in rows if r['variant'] == cand}
        bmap = {key(r): r['balanced_accuracy'] for r in rows if r['variant'] == base}
        diffs = [cmap[k] - bmap[k] for k in sorted(cmap) if k in bmap]
        paired_contrasts[f'{cand}_minus_{base}'] = {
            'n_pairs': len(diffs), 'mean_delta': statistics.mean(diffs),
            'std_delta': statistics.pstdev(diffs), 'n_positive': sum(1 for d in diffs if d > 0),
            'n_negative': sum(1 for d in diffs if d < 0),
        }

    # Reproduction checks against M29 (AUG_E1_M22) and M25/M28 strict fixed-30 (STRICT_E1_M22).
    def reproduction(ref_pred_dir: Path, ref_pattern: str, variant: str, ref_key_suffix: str = '') -> dict:
        ref_metrics_paths = []
        result = {'variant': variant, 'ref_dir': str(ref_pred_dir.relative_to(ROOT)), 'n_folds': 0,
                  'prediction_exact_matches': 0, 'prediction_total_rows': 0, 'max_abs_bacc_delta': None,
                  'per_fold_bacc_deltas': []}
        if variant not in args.variants:
            result['note'] = 'variant not run'
            return result
        for r in [x for x in rows if x['variant'] == variant]:
            ref_path = ref_pred_dir / f'{ref_pattern.format(direction=r["direction"], date=r["test_date"], seed=r["seed"])}'
            if not ref_path.is_file():
                result.setdefault('missing_refs', []).append(str(ref_path))
                continue
            ref_rows = read_csv(ref_path)
            new_rows = read_csv(pred_dir / f'{variant}_{r["direction"]}_{r["test_date"]}_seed{r["seed"]}.csv')
            ref_pred = [x['predicted_label'] for x in ref_rows]
            new_pred = [x['predicted_label'] for x in new_rows]
            same_ids = [x['sample_id'] for x in ref_rows] == [x['sample_id'] for x in new_rows]
            matches = sum(1 for a, b in zip(ref_pred, new_pred) if a == b) if same_ids else 0
            result['prediction_exact_matches'] += matches
            result['prediction_total_rows'] += len(ref_pred)
            result['n_folds'] += 1
            # Reference bacc from reference prediction CSV.
            labels = list(class_order)
            yt = [labels.index(x['true_label']) for x in ref_rows]
            yp = [labels.index(x['predicted_label']) for x in ref_rows]
            cm = [[0] * 7 for _ in range(7)]
            for t, p in zip(yt, yp):
                cm[t][p] += 1
            rec = [cm[c][c] / sum(cm[c]) if sum(cm[c]) else 0.0 for c in range(7)]
            ref_bacc = sum(rec) / 7
            delta = r['balanced_accuracy'] - ref_bacc
            result['per_fold_bacc_deltas'].append(delta)
            result['max_abs_bacc_delta'] = max(abs(delta), result['max_abs_bacc_delta'] or 0.0)
        return result

    repro = {
        'AUG_E1_M22_vs_M29': reproduction(M29_OUT / 'predictions', 'M22_both_sensor_aug_{direction}_{date}_seed{seed}.csv', 'AUG_E1_M22'),
        'STRICT_E1_M22_vs_M25_fixed_ep30': reproduction(
            M25_FIXED / 'predictions', 'M22_{direction}_{date}_seed{seed}_ep30.csv', 'STRICT_E1_M22'),
        'aug_e1_vs_m29_metrics_mean_abs_delta': None,
        'strict_vs_m25_ep30_metrics_mean_abs_delta': None,
    }
    if 'AUG_E1_M22' in args.variants:
        m29_rows = {(r['test_date'], r['direction'], int(r['seed'])): float(r['balanced_accuracy'])
                    for r in read_csv(M29_OUT / 'metrics.csv') if r['variant'] == 'M22_both_sensor_aug'}
        mine = {(r['test_date'], r['direction'], int(r['seed'])): r['balanced_accuracy']
                for r in rows if r['variant'] == 'AUG_E1_M22'}
        repro['aug_e1_vs_m29_metrics_mean_abs_delta'] = max(abs(mine[k] - m29_rows[k]) for k in mine)
    if 'STRICT_E1_M22' in args.variants:
        m25_rows = {(r['test_date'], r['direction'], int(r['seed'])): float(r['balanced_accuracy'])
                    for r in read_csv(M25_FIXED / 'metrics.csv') if r['refit_epochs'] == '30'}
        mine = {(r['test_date'], r['direction'], int(r['seed'])): r['balanced_accuracy']
                for r in rows if r['variant'] == 'STRICT_E1_M22'}
        repro['strict_vs_m25_ep30_metrics_mean_abs_delta'] = max(abs(mine[k] - m25_rows[k]) for k in mine)

    summary = {
        'experiment': 'TEAM3_M34_BOTH_SENSOR_AUG_IMPROVEMENT',
        'created_utc': utc_now(),
        'pack': 'Pack_4', 'feature_source': 'PT-005 paired V-cycle cache (Q40_UNVERIFIED)',
        'cohort': {'n': len(data['common_ids']), 'dates': data['unique_dates'],
                   'n_test_by_date': {d: sum(1 for x in data['dates'] if x == d) for d in data['unique_dates']},
                   'n_source_train_per_sensor_by_date': {d: sum(1 for x in data['dates'] if x != d) for d in data['unique_dates']}},
        'protocol': {
            'folds': 'M24 date LODO within Pack_4 (3 dates; held-out date excluded)',
            'seeds': args.seeds, 'epochs': 'predeclared fixed 30; no inner epoch selection',
            'directions': ['A_to_B', 'B_to_A'], 'outer_runs_per_variant': 18,
            'endpoint': 'Source BACC (7 Pack-scoped classes), macro-F1, accuracy; pooled confusions/per-class',
            'no_outer_test_tuning': 'All variants predeclared and reported in full; no variant selected on held-out dates.',
            'target': 'no Target raw/features/labels/cache/inference/calibration/adaptation accessed',
        },
        'humidity_definitions': {
            'e1_whole_phase': {
                'file': str(data['humidity_file'].relative_to(ROOT)),
                'features': list(HUMIDITY_FEATURES), 'n_features': len(HUMIDITY_FEATURES),
                'description': 'Whole-phase E1/M24 14-feature source-only humidity (all-row medians); same as M25/E1, M28, M29.',
                'sha256': sha256_file(data['humidity_file']),
            },
            'vsweep_only': {
                'file': str(VSWEEP_CSV.relative_to(ROOT)), 'columns': list(VSWEEP_COLUMNS),
                'n_features': len(VSWEEP_COLUMNS),
                'description': 'M27 V-sweep-only 4 raw summaries (v_h_delta, v_h_purge_median, v_h_analyte_median, v_h_air_median); slots 0-3 fed to the frozen 14-dim encoder, slots 4-13 deterministic zeros mapped to 0 by train-only scaler.',
                'data_checks': {'pack4_rows': 1268, 'ids': 634, 'v_h_available_all_1': True},
                'sha256': sha256_file(VSWEEP_CSV),
            },
        },
        'variant_definitions': {v: {k: val for k, val in VARIANTS[v].items()} for v in args.variants},
        'results': aggregates,
        'controls': controls,
        'control_provenance': {
            'AUG_E1_M22': 'reused read-only from artifacts/team2_m29 predictions/metrics (M29 both-sensor protocol); copied into predictions/ and parity-checked.',
            'STRICT_E1_M22': 'reused read-only from artifacts/team_m25_ml_20261229/pt005_vs_pt004/p4_pt005_634_m22_fixed ep30 predictions/metrics; equals M28/M29 fixed-30 M22 control .311973.',
            'note': 'Training of new variants uses scripts/team3_m34_both_sensor_aug.py; trainer parity with M29 and M25 reference was checked on one fold (A_to_B 2026-10-19 seed42: 75/75 predictions identical for both) before the run; audit script re-checks this.',
        },
        'deltas': deltas,
        'paired_contrasts': paired_contrasts,
        'reproduction_checks': repro,
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': {
            'runner_sha256': sha256_file(Path(__file__).resolve()),
            'm28_runner_sha256': sha256_file(ROOT / 'scripts/team2_m28_epoch_ablation.py'),
            'm29_runner_sha256': sha256_file(ROOT / 'scripts/team2_m29_norm_augmentation.py'),
            'm22_module_sha256': sha256_file(ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'),
            'm18_module_sha256': sha256_file(ROOT / 'src/torch_native/m18_humidity.py'),
            'm20_module_sha256': sha256_file(ROOT / 'src/torch_native/m20_residual_humidity.py'),
            'normalization_module_sha256': sha256_file(ROOT / 'src/torch_native/normalization.py'),
            'pt005_cache_manifest_sha256': data['pt005_cache_manifest_sha256'],
            'source_manifest_sha256': sha256_file(data['manifest_path']),
            'pack4_manifest_sha256': sha256_file(MANIFEST),
            'humidity_e1_file_sha256': sha256_file(data['humidity_file']),
            'humidity_vsweep_file_sha256': sha256_file(VSWEEP_CSV),
            'm29_summary_sha256': sha256_file(M29_OUT / 'summary.json'),
            'm28_summary_sha256': sha256_file(M28_OUT / 'summary.json'),
            'm25_fixed_metrics_sha256': sha256_file(M25_FIXED / 'metrics.csv'),
        },
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'cuda': torch.cuda.is_available(), 'threads': args.threads},
        'limitations': [
            'Q40_UNVERIFIED research only; PT-005 legacy builder; not competition-eligible; no Target access.',
            'AUG_E1_M22 (M29 .5932) and STRICT_E1_M22 (M22 fixed-30 .3120) are reused read-only from audited M29/M25 artifacts, not refit across all 18 folds here; trainer parity was checked on one fold and is re-checked by scripts/team3_m34_audit.py.',
            'All AUG_* variants are NON-STRICT both-sensor Source augmentation; they use opposite-sensor labelled Source data in fit and must not be reported as strict zero-shot or calibration.',
            'AUG_OPP_HI_M22 is a predeclared sensor-loss sensitivity (opposite/test-side sensor mass 2/3), not a tuned hyperparameter and not a selected result.',
            'STRICT_E1_M22 is the strict M22 fixed-30 control (.3120); it is not a both-sensor improvement.',
            'M24 date LODO has only 3 dates; 2026-10-19 test n=75; per-date swings are high variance; no date-cluster CI computed here.',
            'V-sweep-only humidity is padded with 10 deterministic zeros to reuse the frozen 14-dim M22 humidity encoder without modifying shared modules; effective humidity input is 4-dim.',
            'No checkpoints saved; predictions/confusions/per-class saved for verification.',
        ],
        'argv': sys.argv,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
    }
    write_new_json(out / 'summary.json', summary)
    emit(log_path, {'stage': 'complete', 'out': str(out),
                    'results': {k: round(v['mean_bacc'], 6) for k, v in aggregates.items()},
                    'deltas_vs_m29': {k: round(v['vs_m29_both_sensor_aug'], 6) for k, v in deltas.items()},
                    'elapsed': summary['elapsed_seconds']})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
