"""Team2 M28 — inner epoch-selection diagnosis + PT-005 fixed-30 ablation (Source-only).

Read-only diagnosis of M24 inner epoch selection (P1/P4 underfit) plus a
predeclared fixed-30-epoch protocol on PT-005 paired V-cycle features:
  * Pack_3 common cohort (1024): M13 no-H control, M22 + H.
  * Pack_4 full PT-005 cohort (634): M13 no-H, M18 concat + H, M22 residual
    gate + H, M22 with permuted H (gate/loss without H association).
All runs: M24 date folds, 3 seeds, 18 outer refits per variant, no inner
selection (fixed 30 epochs), A->B and B->A. No Target; Q40_UNVERIFIED.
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
from src.torch_native.m18_humidity import humidity_values_from_row  # noqa: E402
from src.torch_native.preprocessing.pt005_cache_reader import load_pt005_source_train_batch  # noqa: E402
from src.torch_native.source_plan import build_source_train_plan_from_measurements  # noqa: E402
from src.torch_native.target_eval import (  # noqa: E402
    read_measurement_metadata_without_labels,
    read_source_measurement_rows,
)

M24 = {
    'Pack_1': ROOT / 'artifacts/m24_pack_1_m22_packlocal_source_cv_20261228',
    'Pack_2': ROOT / 'artifacts/m24_pack_2_m22_packlocal_source_cv_20261228',
    'Pack_3': ROOT / 'artifacts/m24_pack3_m22_packlocal_source_cv_20261228',
    'Pack_4': ROOT / 'artifacts/m24_pack_4_m22_packlocal_source_cv_20261228',
}
M25R = ROOT / 'artifacts/team_m25_ml_20261229/pt005_vs_pt004'
M24_HUMIDITY = {
    'Pack_3': M24['Pack_3'] / 'humidity/pack3_source_only_humidity_features.csv',
    'Pack_4': ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229/humidity/pack4_source_only_humidity_features.csv',
}
HUMIDITY_ID = {'Pack_3': 1024, 'Pack_4': 634}
PT005_CACHE = Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3')
PT005_AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
MEASUREMENT_MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
PROTOCOL = ROOT / 'configs/competition_transfer_protocol.json'
MANIFEST_DIR = ROOT / 'data/processed/pt004_7class_pack_manifests'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
CANDIDATES = {'Pack_3': ['M13', 'M22'], 'Pack_4': ['M13', 'M18_concat', 'M22', 'M22_permuted']}
DEFAULT_OUT = ROOT / 'artifacts/team2_m28'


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


def pack_data(pack: str, threads: int) -> dict:
    """Build an attr.fit_predict-compatible data dict from the audited PT-005 cache."""
    manifest_path = MANIFEST_DIR / f'{pack}.csv'
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    excluded_dates = tuple(str(v) for v in protocol.get('exclude_dates_from_primary_cv', {}).get(pack, []))
    metadata = read_measurement_metadata_without_labels(MEASUREMENT_MANIFEST)
    primary_metadata = [r for r in metadata if r.get('pack') == pack and str(r.get('primary_cv_eligible', '')).strip().lower() == 'true']
    primary_ids = {r['sample_id'] for r in primary_metadata}
    labels = {r['sample_id']: r for r in read_source_measurement_rows(MEASUREMENT_MANIFEST, expected_source_ids=primary_ids)}
    measurements = [{**r, **labels[r['sample_id']]} for r in primary_metadata]
    plan = build_source_train_plan_from_measurements(measurements, pack=pack, excluded_dates=excluded_dates, plan_id=f'TEAM2_M28_{pack}_PT005_plan')
    cache_manifest = json.loads((PT005_CACHE / 'run_manifest.json').read_text(encoding='utf-8'))
    fingerprint = str(cache_manifest['run_fingerprint'])
    batches = {}
    for sensor in ('A', 'B'):
        res = load_pt005_source_train_batch(PT005_CACHE, plan, sensor=sensor, expected_run_fingerprint=fingerprint, audit_report_path=PT005_AUDIT)
        batches[sensor] = res.batch
    hum_rows = read_csv(M24_HUMIDITY[pack])
    if {r['pack'] for r in hum_rows} != {pack}:
        raise RuntimeError(f'{pack}: humidity CSV contains foreign Pack rows')
    hum_by_key = {(r['sample_id'], r['sensor']): humidity_values_from_row(r) for r in hum_rows}
    hum_ids = {sid for sid, _ in hum_by_key}
    index = {s: {sid: i for i, sid in enumerate(batches[s].sample_ids)} for s in ('A', 'B')}
    common_ids = sorted(set(index['A']) & set(index['B']) & hum_ids & {r['sample_id'] for r in primary_metadata})
    if len(common_ids) != HUMIDITY_ID[pack]:
        raise RuntimeError(f'{pack}: expected {HUMIDITY_ID[pack]} common IDs, got {len(common_ids)}')
    date_by_id = {r['sample_id']: r['measurement_date'] for r in primary_metadata}
    dates = [str(date_by_id[sid]) for sid in common_ids]
    unique_dates = sorted(set(dates))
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
        present = {pack_class_order(pack)[int(v)] for sid, v in zip(common_ids, y.tolist()) if date_by_id[sid] == date}
        if present != set(pack_class_order(pack)):
            raise RuntimeError(f'{pack}: date {date} lacks classes')
    humidity_by_sensor = {s: [hum_by_key[(sid, s)] for sid in common_ids] for s in ('A', 'B')}
    return {
        'pack': pack, 'class_order': pack_class_order(pack), 'common_ids': common_ids,
        'y': y, 'dates': dates, 'unique_dates': unique_dates,
        'x_by_sensor': x_by_sensor, 'mask_by_sensor': mask_by_sensor,
        'humidity_by_sensor': humidity_by_sensor,
        'manifest_path': manifest_path, 'humidity_file': M24_HUMIDITY[pack],
        'pt005_fingerprint': fingerprint,
        'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
    }


def run_fixed30(pack: str, data: dict, candidates: list[str], out: Path, args) -> dict:
    pack_out = out / f'pt005_fixed30_{pack.lower()}'
    pack_out.mkdir(parents=True, exist_ok=True)
    pred_dir = pack_out / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    class_order = data['class_order']
    for test_date in data['unique_dates']:
        train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
        test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
        test_ids = [data['common_ids'][i] for i in test_indices]
        for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
            for seed in args.seeds:
                for candidate in candidates:
                    model_candidate = 'M22' if candidate == 'M22_permuted' else candidate
                    perm_train = perm_test = None
                    if candidate == 'M22_permuted':
                        perm_train = attr.permute_humidity(data['humidity_by_sensor'][train_sensor], train_indices, f'{pack}:{test_date}:{direction}:{seed}:train')
                        perm_test = attr.permute_humidity(data['humidity_by_sensor'][test_sensor], test_indices, f'{pack}:{test_date}:{direction}:{seed}:test')
                    res = attr.fit_predict(
                        model_candidate, data, pack, train_sensor, test_sensor,
                        train_indices, test_indices, seed,
                        max_epochs=args.fixed_epochs, batch_size=args.batch_size,
                        patience=args.patience, lr=1e-3, wd=1e-4, dropout=0.2,
                        inner_validation=None, perm_train=perm_train, perm_test=perm_test,
                    )
                    payload = res['metrics']
                    pred_path = pred_dir / f'{candidate}_{direction}_{test_date}_seed{seed}.csv'
                    if pred_path.exists():
                        raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
                    with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                        y_test = data['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long))
                        for sid, t, p in zip(test_ids, y_test.tolist(), res['pred'].tolist()):
                            writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                    rows.append({
                        'candidate': candidate, 'pack': pack, 'feature_source': 'pt005',
                        'cohort_n': len(data['common_ids']), 'test_date': test_date, 'direction': direction,
                        'seed': seed, 'refit_epochs': args.fixed_epochs,
                        'epoch_selection': 'predeclared_fixed_epoch', 'n_train': len(train_indices),
                        'n_test': len(test_indices),
                        'balanced_accuracy': payload['balanced_accuracy'], 'macro_f1': payload['macro_f1'],
                        'accuracy': payload['accuracy'],
                    })
                print(json.dumps({'stage': 'fixed30_fold_done', 'pack': pack, 'test_date': test_date,
                                  'direction': direction, 'seed': seed,
                                  'bacc': {r['candidate']: round(r['balanced_accuracy'], 6) for r in rows if r['test_date'] == test_date and r['direction'] == direction and r['seed'] == seed}}), flush=True)

    fields = ['candidate', 'pack', 'feature_source', 'cohort_n', 'test_date', 'direction', 'seed',
              'refit_epochs', 'epoch_selection', 'n_train', 'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    write_new(pack_out / 'metrics.csv', buffer.getvalue())
    aggregates = {}
    for candidate in candidates:
        sub = [r for r in rows if r['candidate'] == candidate]
        aggregates[candidate] = {
            'n_outer_runs': len(sub),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d)}
                             for d in ('A_to_B', 'B_to_A')},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)}
                        for dt in sorted({r['test_date'] for r in sub})},
        }
    summary = {
        'experiment': 'TEAM2_M28_PT005_FIXED30', 'pack': pack, 'feature_source': 'PT-005 paired V-cycle cache',
        'cohort': {'n': len(data['common_ids']), 'dates': data['unique_dates'], 'humidity_file': str(data['humidity_file'])},
        'protocol': 'predeclared fixed 30 epochs; M24 date LODO; 3 seeds; no inner epoch selection',
        'candidates': candidates, 'results': aggregates, 'target_data_used': False,
        'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'pt005_fingerprint': data['pt005_fingerprint'],
        'hashes': {
            'pt005_cache_manifest_sha256': data['pt005_cache_manifest_sha256'],
            'pt005_audit_sha256': sha256_file(PT005_AUDIT),
            'humidity_file_sha256': sha256_file(data['humidity_file']),
            'm13_script_sha256': sha256_file(M13_SCRIPT),
            'm22_module_sha256': sha256_file(M22_MODULE),
            'm18_module_sha256': sha256_file(M18_MODULE),
            'runner_sha256': sha256_file(Path(__file__).resolve()),
            'source_manifest_sha256': sha256_file(data['manifest_path']),
            'measurement_manifest_sha256': sha256_file(MEASUREMENT_MANIFEST),
            'protocol_sha256': sha256_file(PROTOCOL),
        },
        'argv': sys.argv, 'created_utc': utc_now(),
    }
    write_new_json(pack_out / 'summary.json', summary)
    return {'rows': rows, 'aggregates': aggregates, 'summary': summary}


def epoch_diagnosis() -> dict:
    """Quantify M24 inner-epoch selection underfit (P1/P4) from existing artifacts."""
    records = []
    per_pack = {}
    for pack, directory in M24.items():
        metrics = read_csv(directory / 'metrics.csv')
        inner = read_csv(directory / 'inner_epoch_diagnostics.csv')
        pack_out = {'packs': pack}
        for variant, inner_key, outer_key in (('M22', 'm22_validation_bacc', 'M22_pack_local_humidity'), ('M13', 'm13_validation_bacc', 'M13_pack_local_control')):
            outer = [r for r in metrics if r['variant'] == outer_key]
            epochs = [int(r['refit_epochs']) for r in outer]
            baccs = [float(r['balanced_accuracy']) for r in outer]
            inner_bacc = [float(r[inner_key]) for r in inner]
            low = [float(r['balanced_accuracy']) for r in outer if int(r['refit_epochs']) <= 5]
            high = [float(r['balanced_accuracy']) for r in outer if int(r['refit_epochs']) > 5]
            rec = {
                'pack': pack, 'variant': variant, 'n_outer_runs': len(outer),
                'mean_refit_epochs': statistics.mean(epochs), 'median_refit_epochs': statistics.median(epochs),
                'min_epochs': min(epochs), 'max_epochs': max(epochs),
                'n_epochs_le_3': sum(1 for e in epochs if e <= 3),
                'n_epochs_le_5': sum(1 for e in epochs if e <= 5),
                'n_epochs_le_10': sum(1 for e in epochs if e <= 10),
                'mean_outer_bacc': statistics.mean(baccs),
                'mean_outer_bacc_epochs_le5': statistics.mean(low) if low else None,
                'mean_outer_bacc_epochs_gt5': statistics.mean(high) if high else None,
                'mean_inner_validation_bacc': statistics.mean(inner_bacc) if inner_bacc else None,
                'inner_minus_outer_bacc': (statistics.mean(inner_bacc) - statistics.mean(baccs)) if inner_bacc else None,
            }
            records.append(rec)
        pack_out['variants'] = {r['variant']: r for r in records if r['pack'] == pack}
        per_pack[pack] = pack_out
    return {'records': records, 'by_pack': per_pack}


def main() -> int:
    parser = argparse.ArgumentParser(description='M28 inner epoch diagnosis + PT-005 fixed-30 ablation.')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--packs', nargs='+', default=['Pack_3', 'Pack_4'], choices=('Pack_3', 'Pack_4'))
    parser.add_argument('--epoch-only', action='store_true', help='write epoch diagnosis only; no training')
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in out.iterdir() if p.name not in {'run_manifest.json', 'run.log'}]
    if unexpected and not args.epoch_only:
        raise SystemExit(f'REFUSE: output dir not fresh: {unexpected[:8]}')

    diag = epoch_diagnosis()
    # Persist diagnosis CSV.
    fields = ['pack', 'variant', 'n_outer_runs', 'mean_refit_epochs', 'median_refit_epochs', 'min_epochs', 'max_epochs',
              'n_epochs_le_3', 'n_epochs_le_5', 'n_epochs_le_10', 'mean_outer_bacc',
              'mean_outer_bacc_epochs_le5', 'mean_outer_bacc_epochs_gt5', 'mean_inner_validation_bacc', 'inner_minus_outer_bacc']
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(diag['records'])
    if not (out / 'epoch_selection_analysis.csv').exists():
        write_new(out / 'epoch_selection_analysis.csv', buffer.getvalue())

    # External PT-005 selected/fixed reference (M25/E1 artifacts; read-only, hashes recorded).
    external = {}
    ext_paths = {
        'P3_PT005_1024_M22_selected': M25R / 'p3_pt005_common_m22/summary.json',
        'P3_PT005_1024_M13_selected': M25R / 'p3_pt005_common_m13/summary.json',
        'P4_PT005_634_M22_selected': ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229/summary.json',
        'P4_PT005_634_M13_selected': ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229/summary.json',
        'P4_PT005_634_M22_fixed30_M25': M25R / 'p4_pt005_634_m22_fixed/summary.json',
        'P4_PT005_634_M22_perm_selected_M25': M25R / 'p4_pt005_634_m22perm/summary.json',
        'P4_PT004_485_M22_fixed30_M25': M25R / 'p4_pt004_common_m22_fixed/summary.json',
    }
    for name, path in ext_paths.items():
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
        external[name] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256_file(path)}
        if 'fixed30' in name and (path.parent / 'metrics.csv').is_file():
            rows = [r for r in read_csv(path.parent / 'metrics.csv') if int(r['refit_epochs']) == 30]
            external[name]['mean_bacc'] = statistics.mean(float(r['balanced_accuracy']) for r in rows)
            external[name]['by_direction'] = {d: statistics.mean(float(r['balanced_accuracy']) for r in rows if r['direction'] == d) for d in ('A_to_B', 'B_to_A')}
            external[name]['n_outer_runs'] = len(rows)
        elif 'results' in payload:
            results = payload['results']
            if 'M22_pack_local_humidity' in results:
                external[name]['mean_bacc'] = results['M22_pack_local_humidity']['mean_bacc']
            elif 'PT005_M22_humidity' in results:
                key = 'PT005_M13_no_humidity' if 'M13' in name else 'PT005_M22_humidity'
                external[name]['mean_bacc'] = results[key]['mean_bacc']
                external[name]['by_direction'] = results[key].get('by_direction')
                external[name]['by_date'] = results[key].get('by_date')
            elif 'M22_permuted' in results:
                external[name]['mean_bacc'] = results['M22_permuted']['mean_bacc']
            elif 'M22' in results:
                external[name]['mean_bacc'] = results['M22']['mean_bacc']
            elif 'M13' in results:
                external[name]['mean_bacc'] = results['M13']['mean_bacc']
        if 'aggregates' in payload and 'M22' in payload['aggregates']:
            external[name]['mean_bacc'] = payload['aggregates']['M22']['mean_bacc']
    if args.epoch_only:
        write_new_json(out / 'epoch_selection_summary.json', {'diagnosis': diag, 'external_reference': external, 'target_data_used': False, 'q40_status': 'Q40_UNVERIFIED'})
        print(json.dumps({'stage': 'epoch_only_complete', 'out': str(out)}, ensure_ascii=False))
        return 0

    run_manifest = {
        'experiment': 'TEAM2_M28_EPOCH_ABLATION', 'created_utc': utc_now(), 'argv': sys.argv,
        'target_data_used': False, 'q40_status': 'Q40_UNVERIFIED',
        'runner_sha256': sha256_file(Path(__file__).resolve()),
        'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
        'pt005_audit_sha256': sha256_file(PT005_AUDIT),
        'm24_artifacts': {p: {'summary_sha256': sha256_file(d / 'summary.json'), 'metrics_sha256': sha256_file(d / 'metrics.csv')} for p, d in M24.items()},
        'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.cuda.is_available()},
    }
    if not (out / 'run_manifest.json').exists():
        write_new_json(out / 'run_manifest.json', run_manifest)

    results = {}
    for pack in args.packs:
        data = pack_data(pack, args.threads)
        print(json.dumps({'stage': 'pt005_cohort_ready', 'pack': pack, 'n': len(data['common_ids']), 'dates': data['unique_dates'],
                          'candidates': CANDIDATES[pack], 'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
        results[pack] = run_fixed30(pack, data, CANDIDATES[pack], out, args)
        print(json.dumps({'stage': 'pack_complete', 'pack': pack,
                          'means': {k: round(v['mean_bacc'], 6) for k, v in results[pack]['aggregates'].items()},
                          'elapsed': round(time.perf_counter() - started, 1)}), flush=True)

    summary = {
        'experiment': 'TEAM2_M28_EPOCH_ABLATION', 'created_utc': utc_now(), 'target_data_used': False,
        'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'epoch_selection_diagnosis': diag,
        'external_reference': external,
        'fixed30_results': {pack: {'cohort_n': results[pack]['summary']['cohort']['n'],
                                   'aggregates': results[pack]['aggregates']} for pack in results},
        'notes': [
            'Fixed-30 is a predeclared schedule; it is not model selection on outer TEST.',
            'M13 control uses the same PT-005 features/cohort/folds/seeds and no humidity.',
            'M18_concat adds humidity by concatenation (no residual gate); M22 adds the residual gate; M22_permuted uses the M22 architecture/loss with humidity rows permuted within each outer partition.',
            'All results are Q40_UNVERIFIED Source-only research diagnostics; no Target access.',
        ],
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'argv': sys.argv,
    }
    write_new_json(out / 'summary.json', summary)
    print(json.dumps({'stage': 'complete', 'out': str(out), 'elapsed': summary['elapsed_seconds'],
                      'fixed30': {pack: {k: round(v['mean_bacc'], 6) for k, v in results[pack]['aggregates'].items()} for pack in results},
                      'external': {k: (round(v['mean_bacc'], 6) if 'mean_bacc' in v else None) for k, v in external.items()}}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
