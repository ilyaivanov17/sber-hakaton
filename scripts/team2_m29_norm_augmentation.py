"""Team2 M29 — per-measurement normalization and both-sensor Source augmentation pilot.

Pack_4 PT-005 634 cohort, M24 date folds, 3 seeds, predeclared fixed 30 epochs:
  * M22_measurement_norm: per-sample per-channel z-score over each sample's
    valid grid cells (signal rows; supports/mask untouched), then M22 + H.
  * M22_both_sensor_aug: M22 + H trained on BOTH sensor sides of the labelled
    Source dates (source sensor + opposite sensor); evaluated on the held-out
    date in the usual cross-sensor direction. NOT strict zero-shot: the
    opposite sensor's labelled Source data is used for fit; label separately.
Baseline: M28 PT-005 fixed-30 M22/M13 (reused from artifacts/team2_m28).
Source-only; no Target; Q40_UNVERIFIED; research diagnostics only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

import team2_m28_epoch_ablation as m28  # noqa: E402
import team_m25_source_attribution_runner as attr  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import M22_ALPHA, predict_m22, train_m22  # noqa: E402

DEFAULT_OUT = ROOT / 'artifacts/team2_m29'
M28_OUT = ROOT / 'artifacts/team2_m28'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def per_measurement_normalize(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Z-score each signal channel of each measurement over its valid grid cells."""
    out = x.clone()
    n = x.shape[0]
    for i in range(n):
        for d in range(2):
            for c in range(17):
                row = d * 18 + c
                valid = mask[i, d, c]
                if not bool(valid.any().item()):
                    continue
                vals = x[i, row, valid]
                mean = vals.mean()
                std = vals.std(unbiased=False)
                out[i, row, valid] = (vals - mean) / std.clamp_min(1e-8)
    return out


def run_variant(name: str, data: dict, args, out: Path, *, mode: str, norm_data: dict | None = None) -> dict:
    pred_dir = out / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    class_order = data['class_order']
    if mode == 'measurement_norm':
        source = norm_data
    else:
        source = data
    for test_date in data['unique_dates']:
        train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
        test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
        test_ids = [data['common_ids'][i] for i in test_indices]
        train_idx = torch.tensor(train_indices, dtype=torch.long)
        test_idx = torch.tensor(test_indices, dtype=torch.long)
        for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
            for seed in args.seeds:
                if mode == 'measurement_norm':
                    res = attr.fit_predict(
                        'M22', source, 'Pack_4', train_sensor, test_sensor,
                        train_indices, test_indices, seed,
                        max_epochs=args.fixed_epochs, batch_size=args.batch_size,
                        patience=args.patience, lr=1e-3, wd=1e-4, dropout=0.2,
                        inner_validation=None, perm_train=None, perm_test=None,
                    )
                    pred, payload = res['pred'], res['metrics']
                else:
                    x_src = data['x_by_sensor'][train_sensor]
                    m_src = data['mask_by_sensor'][train_sensor]
                    x_opp = data['x_by_sensor'][test_sensor]
                    m_opp = data['mask_by_sensor'][test_sensor]
                    h_src = data['humidity_by_sensor'][train_sensor]
                    h_opp = data['humidity_by_sensor'][test_sensor]
                    h_train = [h_src[i] for i in train_indices] + [h_opp[i] for i in train_indices]
                    x_train = torch.cat([x_src.index_select(0, train_idx), x_opp.index_select(0, train_idx)], dim=0)
                    m_train = torch.cat([m_src.index_select(0, train_idx), m_opp.index_select(0, train_idx)], dim=0)
                    y_train = torch.cat([data['y'].index_select(0, train_idx), data['y'].index_select(0, train_idx)], dim=0)
                    result = train_m22(
                        x_train, y_train, m_train, h_train,
                        ['Pack_4'] * len(train_indices) * 2,
                        alpha=M22_ALPHA, seed=seed, max_epochs=args.fixed_epochs,
                        batch_size=args.batch_size, lr=1e-3, wd=1e-4, dropout=0.2,
                        patience=args.patience, validation=None,
                    )
                    h_test = [data['humidity_by_sensor'][test_sensor][i] for i in test_indices]
                    pred = torch.tensor(
                        predict_m22(result, x_opp.index_select(0, test_idx), m_opp.index_select(0, test_idx), h_test),
                        dtype=torch.long,
                    )
                    y_test = data['y'].index_select(0, test_idx)
                    payload = attr.metric_payload(y_test, pred, class_order)
                path = pred_dir / f'{name}_{direction}_{test_date}_seed{seed}.csv'
                if path.exists():
                    raise SystemExit(f'REFUSE: prediction exists: {path}')
                y_test = data['y'].index_select(0, test_idx)
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                    for sid, t, p in zip(test_ids, y_test.tolist(), pred.tolist()):
                        writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                rows.append({
                    'variant': name, 'mode': mode, 'pack': 'Pack_4', 'cohort_n': len(data['common_ids']),
                    'test_date': test_date, 'direction': direction, 'seed': seed,
                    'refit_epochs': args.fixed_epochs, 'n_train': len(train_indices) * (2 if mode == 'both_sensor_aug' else 1),
                    'n_test': len(test_indices), 'balanced_accuracy': payload['balanced_accuracy'],
                    'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                })
            print(json.dumps({'stage': 'm29_fold_done', 'variant': name, 'test_date': test_date, 'direction': direction,
                              'bacc': {r['seed']: round(r['balanced_accuracy'], 6) for r in rows if r['variant'] == name and r['test_date'] == test_date and r['direction'] == direction}}), flush=True)
    return {'rows': rows}


def aggregate(rows: list[dict], variant: str) -> dict:
    sub = [r for r in rows if r['variant'] == variant]
    return {
        'n_outer_runs': len(sub),
        'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
        'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
        'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
        'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d)} for d in ('A_to_B', 'B_to_A')},
        'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)} for dt in sorted({r['test_date'] for r in sub})},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='M29 per-measurement normalization and both-sensor Source augmentation pilot.')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--variants', nargs='+', default=['M22_measurement_norm', 'M22_both_sensor_aug'],
                        choices=('M22_measurement_norm', 'M22_both_sensor_aug'))
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in out.iterdir() if p.name not in {'run_manifest.json', 'run.log'}]
    if unexpected:
        raise SystemExit(f'REFUSE: output dir not fresh: {unexpected[:8]}')
    data = m28.pack_data('Pack_4', args.threads)
    print(json.dumps({'stage': 'cohort_ready', 'n': len(data['common_ids']), 'dates': data['unique_dates'],
                      'elapsed': round(time.perf_counter() - started, 1)}), flush=True)

    norm_data = None
    all_rows = []
    if 'M22_measurement_norm' in args.variants:
        norm_x = {s: per_measurement_normalize(data['x_by_sensor'][s], data['mask_by_sensor'][s]) for s in ('A', 'B')}
        norm_data = {**data, 'x_by_sensor': norm_x}
        res = run_variant('M22_measurement_norm', data, args, out, mode='measurement_norm', norm_data=norm_data)
        all_rows.extend(res['rows'])
        print(json.dumps({'stage': 'variant_complete', 'variant': 'M22_measurement_norm', 'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    if 'M22_both_sensor_aug' in args.variants:
        res = run_variant('M22_both_sensor_aug', data, args, out, mode='both_sensor_aug')
        all_rows.extend(res['rows'])
        print(json.dumps({'stage': 'variant_complete', 'variant': 'M22_both_sensor_aug', 'elapsed': round(time.perf_counter() - started, 1)}), flush=True)

    fields = ['variant', 'mode', 'pack', 'cohort_n', 'test_date', 'direction', 'seed', 'refit_epochs',
              'n_train', 'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(all_rows)
    m28.write_new(out / 'metrics.csv', buffer.getvalue())

    aggregates = {v: aggregate(all_rows, v) for v in args.variants}
    baseline = {}
    m28_summary_path = M28_OUT / 'summary.json'
    if m28_summary_path.is_file():
        payload = json.loads(m28_summary_path.read_text(encoding='utf-8'))
        baseline = {
            'm28_summary_sha256': sha256_file(m28_summary_path),
            'P4_PT005_634_fixed30': payload.get('fixed30_results', {}).get('Pack_4', {}).get('aggregates', {}),
        }
    else:
        baseline = {'note': 'M28 summary not found; compare with artifacts/team2_m28 later.'}

    summary = {
        'experiment': 'TEAM2_M29_NORM_AUGMENTATION_PILOT', 'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'pack': 'Pack_4', 'feature_source': 'PT-005 paired V-cycle cache', 'cohort': {'n': len(data['common_ids']), 'dates': data['unique_dates']},
        'protocol': 'M24 date LODO, 3 seeds, predeclared fixed 30 epochs; no inner selection',
        'variants': {
            'M22_measurement_norm': 'Per-measurement per-(direction,channel) z-score over valid grid cells of signal rows, then M22 + H. Strictly Source-only; normalization uses only the sample itself (no cross-sample/Target statistics).',
            'M22_both_sensor_aug': 'M22 + H trained on both sensor sides of labelled Source dates; evaluated on held-out date. NOT strict zero-shot: opposite-sensor labelled Source data used for fit; report separately.',
        },
        'results': aggregates,
        'baseline_m28': baseline,
        'deltas_vs_m28_m22_fixed30': {
            v: aggregates[v]['mean_bacc'] - baseline.get('P4_PT005_634_fixed30', {}).get('M22', {}).get('mean_bacc', float('nan'))
            for v in args.variants
        } if isinstance(baseline.get('P4_PT005_634_fixed30'), dict) and 'M22' in baseline.get('P4_PT005_634_fixed30', {}) else None,
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': {
            'runner_sha256': sha256_file(Path(__file__).resolve()),
            'm28_runner_sha256': sha256_file(ROOT / 'scripts/team2_m28_epoch_ablation.py'),
            'pt005_cache_manifest_sha256': data['pt005_cache_manifest_sha256'],
            'humidity_file_sha256': sha256_file(data['humidity_file']),
            'source_manifest_sha256': sha256_file(data['manifest_path']),
            'm22_module_sha256': sha256_file(ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'),
            'm18_module_sha256': sha256_file(ROOT / 'src/torch_native/m18_humidity.py'),
        },
        'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.cuda.is_available()},
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'limitations': [
            'Q40_UNVERIFIED research only; PT-005 is a legacy builder; not competition-eligible.',
            'M22_both_sensor_aug is not strict zero-shot; its number must be reported separately from strict Source-only cross-sensor results.',
            'Per-measurement normalization is fit on each sample individually (no Target/cross-sample statistics); the global normalizer is still fit on Source TRAIN only.',
            'No checkpoints saved; no Target access.',
        ],
        'argv': sys.argv,
    }
    m28.write_new_json(out / 'summary.json', summary)
    print(json.dumps({'stage': 'complete', 'out': str(out), 'results': {k: round(v['mean_bacc'], 6) for k, v in aggregates.items()},
                      'baseline': {k: round(v['mean_bacc'], 6) for k, v in baseline.get('P4_PT005_634_fixed30', {}).items()} if isinstance(baseline.get('P4_PT005_634_fixed30'), dict) else None,
                      'elapsed': summary['elapsed_seconds']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
