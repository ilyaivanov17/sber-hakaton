"""M37 (team5) runner: clean M18 14-feature E1 vs V-sweep, M22, P1-P3, fixed-30.

Variants (predeclared; see team5_m37_common):
  * STRICT_E1_clean / STRICT_Vsweep_clean  - strict single-sensor Source-only;
  * AUG_E1_clean / AUG_Vsweep_clean        - non-strict both-sensor, shared norm, shuffled;
  * AUG_ALL_E1_clean / AUG_ALL_Vsweep_clean- non-strict both-sensor, per-sensor norm,
                                             sensor-balanced batches/loss (AUG_ALL).
Defaults run the M37 core: STRICT and AUG_ALL for both humidity tables on P1-P3.
E1 vs V-sweep differ only in the humidity table; all folds/seeds/epochs are shared.
No Target; Q40_UNVERIFIED; not competition-eligible. Do not merge STRICT with AUG*.

Usage (one process per pack or pack/variant subset; parts/logs are per pack+variant):
  python scripts/team5_m37_runner.py --packs Pack_3 --variants STRICT_E1_clean STRICT_Vsweep_clean AUG_ALL_E1_clean AUG_ALL_Vsweep_clean
Resume a partially written part with --resume (completed folds are skipped).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import team5_m37_common as c  # noqa: E402
from src.torch_native.m18_humidity import fit_humidity_scaler, humidity_tensor  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    M22Model,
    pack_balanced_cross_entropy,
    pack_class_sample_weights,
    predict_m22,
    train_m22,
)
from src.torch_native.normalization import apply_normalizer, fit_normalizer  # noqa: E402

PART_FIELDS = [
    'pack', 'variant', 'family', 'protocol', 'humidity', 'test_date', 'direction', 'seed',
    'refit_epochs', 'epoch_selection', 'batch_size', 'n_train', 'n_test', 'n_train_per_sensor',
    'cohort_n', 'sensor_mass_opposite_frac', 'balanced_accuracy', 'macro_f1', 'accuracy',
]


def emit(log_path: Path, payload: dict) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    print(line, flush=True)
    with log_path.open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def _humidity_key(spec: dict) -> str:
    return 'humidity_e1' if spec['humidity'] == 'e1' else 'humidity_vsweep'


def fit_strict(data: dict, spec: dict, train_sensor: str, test_sensor: str,
               train_indices: list[int], test_indices: list[int], seed: int, args) -> dict:
    """Strict Source-only M22 fit on source-sensor Source-train dates (as M35/M25)."""
    pack = data['pack']
    h_all = data[_humidity_key(spec)]
    y = data['y']
    tr = torch.tensor(train_indices, dtype=torch.long)
    te = torch.tensor(test_indices, dtype=torch.long)
    x_source = data['x_by_sensor'][train_sensor].index_select(0, tr)
    m_source = data['mask_by_sensor'][train_sensor].index_select(0, tr)
    y_train = y.index_select(0, tr)
    x_target = data['x_by_sensor'][test_sensor].index_select(0, te)
    m_target = data['mask_by_sensor'][test_sensor].index_select(0, te)
    h_train = [h_all[train_sensor][i] for i in train_indices]
    h_test = [h_all[test_sensor][i] for i in test_indices]
    n = len(train_indices)
    result = train_m22(
        x_source, y_train, m_source, h_train, [pack] * n, alpha=M22_ALPHA, seed=seed,
        max_epochs=args.fixed_epochs, batch_size=args.batch_size, lr=1e-3, wd=1e-4,
        dropout=0.2, patience=args.patience, validation=None,
    )
    pred = torch.tensor(predict_m22(result, x_target, m_target, h_test), dtype=torch.long)
    return {'pred': pred, 'n_train': n, 'n_train_per_sensor': n,
            'sensor_mass_opposite_frac': None}


def fit_both(data: dict, spec: dict, train_sensor: str, test_sensor: str,
             train_indices: list[int], test_indices: list[int], seed: int, args) -> dict:
    """Both-sensor Source augmentation; AUG (shared norm/shuffled) or AUG_ALL (per-sensor/SBAL).

    Exact M34/ExpA training recipe, generalized to the pack under test.
    """
    pack = data['pack']
    h_all = data[_humidity_key(spec)]
    y = data['y']
    tr = torch.tensor(train_indices, dtype=torch.long)
    te = torch.tensor(test_indices, dtype=torch.long)
    n = len(train_indices)
    x1 = data['x_by_sensor'][train_sensor].index_select(0, tr)
    m1 = data['mask_by_sensor'][train_sensor].index_select(0, tr)
    x2 = data['x_by_sensor'][test_sensor].index_select(0, tr)
    m2 = data['mask_by_sensor'][test_sensor].index_select(0, tr)
    y_tr = y.index_select(0, tr)
    x_test = data['x_by_sensor'][test_sensor].index_select(0, te)
    m_test = data['mask_by_sensor'][test_sensor].index_select(0, te)
    h1 = [h_all[train_sensor][i] for i in train_indices]
    h2 = [h_all[test_sensor][i] for i in train_indices]
    h_test = [h_all[test_sensor][i] for i in test_indices]

    x_train = torch.cat([x1, x2], dim=0)
    m_train = torch.cat([m1, m2], dim=0)
    y_train = torch.cat([y_tr, y_tr], dim=0)
    h_train = h1 + h2
    weights, _weight_diag = pack_class_sample_weights(y_train, [pack] * (2 * n), alpha=M22_ALPHA)
    weights = weights.to(dtype=torch.float32)
    sensor_mass_frac_opposite = float(weights[n:].sum().item() / weights.sum().item())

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
        # test_sensor is the opposite/second sensor; use its Source-train-fitted stats.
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
    return {'pred': predictions, 'n_train': 2 * n, 'n_train_per_sensor': n,
            'sensor_mass_opposite_frac': sensor_mass_frac_opposite}


def run_variant(data: dict, variant: str, args, out: Path, log: Path) -> dict:
    spec = c.VARIANTS[variant]
    pack = data['pack']
    class_order = data['class_order']
    part_path = out / 'parts' / c.part_filename(pack, variant)
    expected = c.pack_runs(pack, tuple(args.seeds))
    expected_keys = set(expected)

    prior: dict[tuple[str, str, int], dict] = {}
    if part_path.exists():
        if not args.resume:
            raise SystemExit(f'REFUSE: part exists (use --resume to continue): {part_path}')
        for row in c.read_csv(part_path):
            key = (row['test_date'], row['direction'], int(row['seed']))
            if key not in expected_keys:
                raise SystemExit(f'REFUSE: unexpected row in part {part_path}: {key}')
            pred_path = out / 'predictions' / c.prediction_filename(pack, variant, *key)
            if not pred_path.is_file():
                raise SystemExit(f'REFUSE: part row without prediction file: {part_path} {key}')
            prior[key] = row
        emit(log, {'stage': 'resume_part', 'pack': pack, 'variant': variant,
                   'completed_folds': len(prior), 'elapsed': 0.0})
    else:
        stray = [k for k in expected if (out / 'predictions' / c.prediction_filename(pack, variant, *k)).exists()]
        if stray:
            raise SystemExit(f'REFUSE: prediction files exist without part for {pack} {variant}: {stray[:2]}')

    rows: dict[tuple[str, str, int], dict] = dict(prior)
    for test_date, direction, seed in expected:
        key = (test_date, direction, seed)
        if key in rows:
            continue
        train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
        test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
        train_sensor, test_sensor = ('A', 'B') if direction == 'A_to_B' else ('B', 'A')
        test_ids = [data['common_ids'][i] for i in test_indices]
        y_test = data['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long))
        if spec['mode'] == 'strict':
            res = fit_strict(data, spec, train_sensor, test_sensor, train_indices, test_indices, seed, args)
        else:
            res = fit_both(data, spec, train_sensor, test_sensor, train_indices, test_indices, seed, args)
        pred = res['pred'].to(dtype=torch.long)
        payload = c.metric_payload(y_test, pred, class_order)
        pred_path = out / 'predictions' / c.prediction_filename(pack, variant, direction, test_date, seed)
        if pred_path.exists():
            raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
        with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
            for sid, t, p in zip(test_ids, y_test.tolist(), pred.tolist()):
                writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
        rows[key] = {
            'pack': pack, 'variant': variant, 'family': spec['family'], 'protocol': spec['protocol'],
            'humidity': spec['humidity'], 'test_date': test_date, 'direction': direction, 'seed': seed,
            'refit_epochs': args.fixed_epochs, 'epoch_selection': 'predeclared_fixed_epoch',
            'batch_size': args.batch_size, 'n_train': res['n_train'], 'n_test': len(test_indices),
            'n_train_per_sensor': res['n_train_per_sensor'], 'cohort_n': len(data['common_ids']),
            'sensor_mass_opposite_frac': ('' if res['sensor_mass_opposite_frac'] is None
                                          else round(float(res['sensor_mass_opposite_frac']), 9)),
            'balanced_accuracy': payload['balanced_accuracy'], 'macro_f1': payload['macro_f1'],
            'accuracy': payload['accuracy'],
        }
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=PART_FIELDS)
        writer.writeheader()
        writer.writerows(rows[k] for k in expected if k in rows)
        c.atomic_write(part_path, buffer.getvalue())
        emit(log, {'stage': 'fold_done', 'pack': pack, 'variant': variant, 'test_date': test_date,
                   'direction': direction, 'seed': seed,
                   'bacc': round(payload['balanced_accuracy'], 6),
                   'macro_f1': round(payload['macro_f1'], 6),
                   'elapsed': round(time.perf_counter() - args.started, 1)})
    sub = list(rows.values())
    summary = {'stage': 'variant_done', 'pack': pack, 'variant': variant,
               'n_runs': len(sub),
               'mean_bacc': round(statistics.mean(float(r['balanced_accuracy']) for r in sub), 6),
               'mean_macro_f1': round(statistics.mean(float(r['macro_f1']) for r in sub), 6),
               'elapsed': round(time.perf_counter() - args.started, 1)}
    emit(log, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description='M37 clean M18 14-feature E1 vs V-sweep, M22, P1-P3, fixed-30.')
    parser.add_argument('--packs', nargs='+', default=list(c.PACKS_P123), choices=list(c.PACKS_P123))
    parser.add_argument('--variants', nargs='+', default=list(c.CORE_VARIANTS), choices=list(c.ALL_VARIANTS))
    parser.add_argument('--out', type=Path, default=c.DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(c.EXPECTED_SEEDS))
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--e1-csv', type=Path, default=c.CLEAN_E1)
    parser.add_argument('--vsweep-csv', type=Path, default=c.CLEAN_VS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    args.started = time.perf_counter()
    out = args.out.resolve()
    for sub in ('predictions', 'parts', 'logs'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    e1 = c.load_clean_humidity(args.e1_csv.resolve(), tuple(args.packs), 'E1_clean')
    vs = c.load_clean_humidity(args.vsweep_csv.resolve(), tuple(args.packs), 'Vsweep_clean')
    print(json.dumps({'stage': 'humidity_ready', 'e1_sha256': e1['sha256'], 'vsweep_sha256': vs['sha256'],
                      'e1_rows': e1['flags']['rows'], 'vsweep_rows': vs['flags']['rows'],
                      'pack_row_counts': e1['pack_row_counts']}), flush=True)
    for pack in args.packs:
        data = c.load_pack_data(pack, e1, vs, args.threads)
        print(json.dumps({'stage': 'cohort_ready', 'pack': pack, 'n': len(data['common_ids']),
                          'dates': data['unique_dates'],
                          'n_test_by_date': c.n_test_by_date(pack),
                          'humidity_diff': data['humidity_diff'],
                          'elapsed': round(time.perf_counter() - args.started, 1)}), flush=True)
        for variant in args.variants:
            log = out / 'logs' / f'{pack}__{variant}.log'
            if log.exists() and not args.resume:
                raise SystemExit(f'REFUSE: log exists (use --resume): {log}')
            run_variant(data, variant, args, out, log)
    print(json.dumps({'stage': 'run_complete', 'out': str(out),
                      'elapsed': round(time.perf_counter() - args.started, 1)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
