"""Team4 Experiment A — clean M18-order 14-feature humidity ablation (E1 vs V-sweep).

Pack_4 PT-005 634 cohort, M24 date folds, seeds 42/43/44, predeclared fixed 30
epochs, both directions. EXACT same M22 14-feature encoder/protocol for E1_clean
and Vsweep_clean under each of: STRICT (single-sensor), AUG (plain both-sensor),
AUG_ALL (per-sensor norm + sensor-balanced batching). Non-strict AUG variants
are labelled separately from STRICT. No Target; Q40_UNVERIFIED; research only.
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
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

import team2_m28_epoch_ablation as m28  # noqa: E402
import team3_m34_both_sensor_aug as m34  # noqa: E402
from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_values_from_row  # noqa: E402

DEFAULT_OUT = ROOT / 'artifacts/team4_expA'
CLEAN_E1 = ROOT / 'reports/team4_data/humidity_E1_clean_14.csv'
CLEAN_VS = ROOT / 'reports/team4_data/humidity_Vsweep_clean_14.csv'
E1_ARTIFACT = ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229/humidity/pack4_source_only_humidity_features.csv'
VSWEEP_RAW = ROOT / 'reports/team2_data/v_sweep_humidity_features.csv'
M28 = ROOT / 'artifacts/team2_m28'
M29 = ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229'
M34 = ROOT / 'artifacts/team3_m34'
PT005_CACHE = Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3')
AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
MEASUREMENT_MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
PROTOCOL = ROOT / 'configs/competition_transfer_protocol.json'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'

# M18 order for reference: h_delta, h_air_baseline, h_analyte, h_pre_air, h_post_air,
# h_pre_post_diff, h_within_analyte_std, h_within_air_std, h_purge_coverage,
# h_analyte_coverage, h_air_coverage, h_overall_coverage, h_reliability, h_available
VS_FALLBACK_MAP = {
    'h_delta': ('v_h_delta', None),
    'h_air_baseline': ('v_h_air_baseline', None),
    'h_analyte': ('v_h_analyte_median', None),
    'h_pre_air': ('v_h_purge_median', None),
    'h_post_air': ('v_h_air_median', None),
    'h_pre_post_diff': ('v_h_purge_median', 'v_h_air_median'),
    'h_within_analyte_std': (None, None),
    'h_within_air_std': (None, None),
    'h_purge_coverage': ('v_h_purge_coverage', None),
    'h_analyte_coverage': ('v_h_analyte_coverage', None),
    'h_air_coverage': ('v_h_air_coverage', None),
    'h_overall_coverage': ('v_h_overall_coverage', None),
    'h_reliability': ('v_h_reliability', None),
    'h_available': ('v_h_available', None),
}
VARIANTS = ('STRICT_E1_clean', 'STRICT_Vsweep_clean', 'AUG_E1_clean', 'AUG_Vsweep_clean', 'AUG_ALL_E1_clean', 'AUG_ALL_Vsweep_clean')
STRICT = ('STRICT_E1_clean', 'STRICT_Vsweep_clean')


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


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    # Local BACC/F1/accuracy/per-class/confusion; no sklearn.
    yt = y_true.tolist()
    yp = y_pred.tolist()
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    pc = {}
    recs, f1s = [], []
    for c in range(7):
        tp = cm[c][c]
        a = sum(cm[c])
        pr = sum(cm[r][c] for r in range(7))
        rec = tp / a if a else 0.0
        prec = tp / pr if pr else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        pc[labels[c]] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': a}
        recs.append(rec)
        f1s.append(f1)
    return {'balanced_accuracy': sum(recs) / 7, 'macro_f1': sum(f1s) / 7,
            'accuracy': sum(cm[c][c] for c in range(7)) / len(yt),
            'confusion_matrix': cm, 'per_class': pc}


def load_clean_humidity(path: Path, cohort_ids: list[str], *, kind: str, source_label: str) -> tuple[dict, dict]:
    """Load a 14-feature M18-order humidity CSV (or fallback for V-sweep)."""
    if path.is_file():
        rows = read_csv(path)
        mapping = 'direct_clean_14_csv'
        file_sha = sha256_file(path)
        if {r.get('pack') for r in rows} != {'Pack_4'}:
            raise RuntimeError(f'{path}: expected only Pack_4 rows')
        by_key = {(r['sample_id'], r['sensor']): r for r in rows}
        if len(by_key) != 1268:
            raise RuntimeError(f'{path}: expected 1268 (634x2) rows, got {len(by_key)}')
        vectors = {'A': [], 'B': []}
        for sensor in ('A', 'B'):
            for sid in cohort_ids:
                row = by_key.get((sid, sensor))
                if row is None:
                    raise RuntimeError(f'{path}: missing {(sid, sensor)}')
                vals = []
                for feature in HUMIDITY_FEATURES:
                    raw = row.get(feature)
                    if raw in (None, ''):
                        raise RuntimeError(f'{path}: column {feature} missing for {(sid, sensor)}')
                    value = float(raw)
                    if not math.isfinite(value):
                        raise RuntimeError(f'{path}: non-finite {feature} for {(sid, sensor)}')
                    vals.append(value)
                vectors[sensor].append(vals)
        return vectors, {'path': str(path.relative_to(ROOT)), 'sha256': file_sha, 'mapping': mapping,
                         'source_label': source_label, 'is_fallback': 'team4_expA/inputs' in str(path)}
    if kind == 'e1':
        rows = read_csv(E1_ARTIFACT)
        by_key = {(r['sample_id'], r['sensor']): humidity_values_from_row(r) for r in rows}
        vectors = {'A': [], 'B': []}
        for sensor in ('A', 'B'):
            for sid in cohort_ids:
                vals = by_key.get((sid, sensor))
                if vals is None or len(vals) != len(HUMIDITY_FEATURES):
                    raise RuntimeError(f'E1 artifact missing {sid}/{sensor}')
                vectors[sensor].append([float(v) for v in vals])
        return vectors, {'path': str(E1_ARTIFACT.relative_to(ROOT)), 'sha256': sha256_file(E1_ARTIFACT),
                         'mapping': 'fallback_E1_artifact_M18_order (clean CSVs absent at run time)', 'source_label': source_label}
    # Fallback V-sweep: map raw v_h_* to M18 order; within-analyte/air std absent -> 0.0.
    rows = [r for r in read_csv(VSWEEP_RAW) if r.get('pack') == 'Pack_4']
    by_key = {(r['sample_id'], r['sensor']): r for r in rows}
    vectors = {'A': [], 'B': []}
    for sensor in ('A', 'B'):
        for sid in cohort_ids:
            row = by_key.get((sid, sensor))
            if row is None:
                raise RuntimeError(f'v-sweep raw missing {sid}/{sensor}')
            vals = []
            for feature in HUMIDITY_FEATURES:
                a, b = VS_FALLBACK_MAP[feature]
                if a is None:
                    vals.append(0.0)
                elif b is None:
                    vals.append(float(row[a]))
                else:
                    vals.append(float(row[a]) - float(row[b]))
            vectors[sensor].append(vals)
    return vectors, {'path': str(VSWEEP_RAW.relative_to(ROOT)), 'sha256': sha256_file(VSWEEP_RAW),
                     'mapping': 'fallback_v_h_to_M18_order; within-analyte/air std unavailable -> 0.0 (clean CSVs absent at run time)',
                     'source_label': source_label}


def main() -> int:
    parser = argparse.ArgumentParser(description='Team4 ExpA: clean M18-order 14-feature E1 vs V-sweep ablation.')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--e1-csv', type=Path, default=CLEAN_E1)
    parser.add_argument('--vsweep-csv', type=Path, default=CLEAN_VS)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in out.iterdir() if p.name not in {'run.log'}]
    if unexpected:
        raise SystemExit(f'REFUSE: output dir not fresh: {unexpected[:8]}')

    e1_present = args.e1_csv.is_file()
    vs_present = args.vsweep_csv.is_file()
    official_e1_present = CLEAN_E1.is_file()
    official_vs_present = CLEAN_VS.is_file()
    print(json.dumps({'stage': 'input_check', 'e1_clean_present': e1_present, 'vsweep_clean_present': vs_present,
                      'official_signal_researcher_e1_present': official_e1_present,
                      'official_signal_researcher_vsweep_present': official_vs_present,
                      'e1_path': str(args.e1_csv), 'vsweep_path': str(args.vsweep_csv)}), flush=True)

    base = m28.pack_data('Pack_4', args.threads)
    cohort_ids = base['common_ids']
    if len(cohort_ids) != 634:
        raise RuntimeError(f'expected 634 cohort, got {len(cohort_ids)}')
    hum_e1, prov_e1 = load_clean_humidity(args.e1_csv, cohort_ids, kind='e1', source_label='E1_clean')
    hum_vs, prov_vs = load_clean_humidity(args.vsweep_csv, cohort_ids, kind='vsweep', source_label='Vsweep_clean')
    print(json.dumps({'stage': 'humidity_loaded', 'e1': prov_e1, 'vsweep': prov_vs,
                      'e1_vs_vsweep_feature_diff_rows': sum(1 for s in ('A', 'B') for a, b in zip(hum_e1[s], hum_vs[s]) if a != b)}), flush=True)

    data = {**base, 'humidity_by_sensor': hum_e1, 'humidity_by_sensor_vsweep': hum_vs}
    data_e1 = {**base, 'humidity_by_sensor': hum_e1}
    data_vs = {**base, 'humidity_by_sensor': hum_vs}
    class_order = base['class_order']
    specs = {
        'AUG_E1_clean': {'mode': 'aug', 'humidity': 'e1', 'norm': 'shared', 'sampling': 'shuffled', 'sensor_weight': 'equal'},
        'AUG_Vsweep_clean': {'mode': 'aug', 'humidity': 'vsweep', 'norm': 'shared', 'sampling': 'shuffled', 'sensor_weight': 'equal'},
        'AUG_ALL_E1_clean': {'mode': 'aug', 'humidity': 'e1', 'norm': 'per_sensor', 'sampling': 'sensor_balanced', 'sensor_weight': 'equal'},
        'AUG_ALL_Vsweep_clean': {'mode': 'aug', 'humidity': 'vsweep', 'norm': 'per_sensor', 'sampling': 'sensor_balanced', 'sensor_weight': 'equal'},
    }
    pred_dir = out / 'predictions'
    pred_dir.mkdir(exist_ok=True)
    metric_rows, per_class_rows, confusions = [], [], []
    for test_date in base['unique_dates']:
        train_indices = [i for i, d in enumerate(base['dates']) if d != test_date]
        test_indices = [i for i, d in enumerate(base['dates']) if d == test_date]
        test_ids = [cohort_ids[i] for i in test_indices]
        for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
            for seed in args.seeds:
                for variant in VARIANTS:
                    if variant.startswith('STRICT_'):
                        h_data = data_e1 if variant == 'STRICT_E1_clean' else data_vs
                        res = m34.fit_predict_strict(h_data, train_sensor, test_sensor, train_indices, test_indices, seed, args)
                        protocol_label = 'strict_single_sensor'
                        family = 'STRICT'
                        humidity_label = 'e1_clean' if variant == 'STRICT_E1_clean' else 'vsweep_clean'
                    else:
                        res = m34.fit_predict_aug(data, specs[variant], train_sensor, test_sensor, train_indices, test_indices, seed, args)
                        protocol_label = 'non_strict_both_sensor_augmentation'
                        family = 'AUG_ALL' if variant.startswith('AUG_ALL_') else 'AUG'
                        humidity_label = 'e1_clean' if 'E1_clean' in variant else 'vsweep_clean'
                    y_test = base['y'].index_select(0, torch.tensor(test_indices, dtype=torch.long))
                    pred = res['pred'].to(dtype=torch.long)
                    payload = metric_payload(y_test, pred, class_order)
                    path = pred_dir / f'{variant}_{direction}_{test_date}_seed{seed}.csv'
                    if path.exists():
                        raise SystemExit(f'REFUSE: prediction exists: {path}')
                    with path.open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                        for sid, t, p in zip(test_ids, y_test.tolist(), pred.tolist()):
                            writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                    metric_rows.append({
                        'variant': variant, 'family': family, 'protocol': protocol_label, 'humidity': humidity_label,
                        'pack': 'Pack_4', 'cohort_n': len(cohort_ids), 'test_date': test_date, 'direction': direction,
                        'seed': seed, 'refit_epochs': args.fixed_epochs, 'n_train': res['n_train'], 'n_test': len(test_indices),
                        'balanced_accuracy': payload['balanced_accuracy'], 'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                    })
                    for label in class_order:
                        row = payload['per_class'][label]
                        per_class_rows.append({'variant': variant, 'protocol': protocol_label, 'humidity': humidity_label,
                                               'test_date': test_date, 'direction': direction, 'seed': seed,
                                               'class_label': label, **row})
                    confusions.append({'variant': variant, 'protocol': protocol_label, 'humidity': humidity_label,
                                       'test_date': test_date, 'direction': direction, 'seed': seed,
                                       'labels': class_order, 'confusion_matrix': payload['confusion_matrix']})
                print(json.dumps({'stage': 'fold_done', 'test_date': test_date, 'direction': direction, 'seed': seed,
                                  'bacc': {r['variant']: round(r['balanced_accuracy'], 6) for r in metric_rows if r['test_date'] == test_date and r['direction'] == direction and r['seed'] == seed}}), flush=True)

    fields = ['variant', 'family', 'protocol', 'humidity', 'pack', 'cohort_n', 'test_date', 'direction', 'seed', 'refit_epochs', 'n_train', 'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy']
    buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=fields); writer.writeheader(); writer.writerows(metric_rows)
    write_new(out / 'metrics.csv', buffer.getvalue())
    pc_fields = ['variant', 'protocol', 'humidity', 'test_date', 'direction', 'seed', 'class_label', 'precision', 'recall', 'f1', 'support']
    buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=pc_fields); writer.writeheader(); writer.writerows(per_class_rows)
    write_new(out / 'per_class_metrics.csv', buffer.getvalue())
    write_new_json(out / 'confusion_matrices.json', {'labels': class_order, 'runs': confusions})

    results = {}
    for variant in VARIANTS:
        sub = [r for r in metric_rows if r['variant'] == variant]
        pc = [r for r in per_class_rows if r['variant'] == variant]
        agg_cm = [[0] * 7 for _ in range(7)]
        for entry in confusions:
            if entry['variant'] == variant:
                for i in range(7):
                    for j in range(7):
                        agg_cm[i][j] += entry['confusion_matrix'][i][j]
        results[variant] = {
            'family': sub[0]['family'], 'protocol': sub[0]['protocol'], 'humidity': sub[0]['humidity'],
            'n_outer_runs': len(sub),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
            'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d)} for d in ('A_to_B', 'B_to_A')},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt),
                             'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['test_date'] == dt)} for dt in sorted({r['test_date'] for r in sub})},
            'per_class': {label: {'precision': statistics.mean(r['precision'] for r in pc if r['class_label'] == label),
                                  'recall': statistics.mean(r['recall'] for r in pc if r['class_label'] == label),
                                  'f1': statistics.mean(r['f1'] for r in pc if r['class_label'] == label)} for label in class_order},
            'aggregate_confusion_matrix': agg_cm,
        }

    def delta(a: str, b: str, field: str = 'mean_bacc') -> float:
        return results[a][field] - results[b][field]

    comparisons = {
        'vsweep_minus_e1_STRICT': delta('STRICT_Vsweep_clean', 'STRICT_E1_clean'),
        'vsweep_minus_e1_AUG': delta('AUG_Vsweep_clean', 'AUG_E1_clean'),
        'vsweep_minus_e1_AUG_ALL': delta('AUG_ALL_Vsweep_clean', 'AUG_ALL_E1_clean'),
        'AUG_minus_STRICT_E1': delta('AUG_E1_clean', 'STRICT_E1_clean'),
        'AUG_ALL_minus_AUG_E1': delta('AUG_ALL_E1_clean', 'AUG_E1_clean'),
        'AUG_ALL_minus_AUG_Vsweep': delta('AUG_ALL_Vsweep_clean', 'AUG_Vsweep_clean'),
    }
    reference = {}
    for name, path in {
        'M29_AUG_E1_M22': M29 / 'summary.json',
        'M34_AUG_ALL_custom_4dim_vsweep': M34 / 'summary.json',
        'M28_STRICT_E1_M22_fixed30': M28 / 'summary.json',
    }.items():
        if path.is_file():
            reference[name] = {'sha256': sha256_file(path)}
    summary = {
        'experiment': 'TEAM4_EXPA_CLEAN14_HUMIDITY_ABLATION', 'created_utc': utc_now(),
        'pack': 'Pack_4', 'cohort': {'n': 634, 'dates': base['unique_dates'], 'feature_source': 'PT-005 paired V-cycle cache'},
        'design': 'E1_clean vs Vsweep_clean under identical M22 14-feature encoder/protocol (STRICT, AUG, AUG_ALL); fixed-30 predeclared from M28 inner-underfit diagnosis; M24 date LODO; seeds 42/43/44; A->B and B->A; 18 outer runs/variant.',
        'protocols': {
            'STRICT': 'M22 + humidity fit on source sensor only; zero-shot-compatible',
            'AUG': 'both-sensor Source augmentation, shared normalization, shuffled batches; NON-STRICT (opposite-sensor labelled Source dates in fit; test date excluded); report separately',
            'AUG_ALL': 'both-sensor Source augmentation + per-sensor train-fitted normalization + sensor-stratified 50/50 batches with per-batch sensor-balanced loss; NON-STRICT; report separately',
        },
        'humidity_inputs': {
            'E1_clean': prov_e1, 'Vsweep_clean': prov_vs,
            'note': 'Both are 14-feature M18-order vectors fed to the exact same M22 14-dim humidity encoder; no custom 4-dim adapter, no zero-padding. If clean CSVs were absent at run start, fallback provenance is recorded above (E1 artifact / v_h->M18 mapping with within-std=0) and must be reported as such.',
        },
        'm22_encoder': 'M22 residual-humidity-gate MLP, humidity_dim=14 (HUMIDITY_FEATURES order); identical for E1_clean and Vsweep_clean; alpha=0.5; fixed 30 epochs; batch 128; lr 1e-3; wd 1e-4; dropout 0.2.',
        'results': results, 'comparisons': comparisons, 'references': reference,
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': {
            'runner_sha256': sha256_file(Path(__file__).resolve()),
            'e1_clean_sha256': prov_e1.get('sha256'), 'vsweep_clean_sha256': prov_vs.get('sha256'),
            'pt005_cache_manifest_sha256': sha256_file(PT005_CACHE / 'run_manifest.json'),
            'pt005_integrity_audit_sha256': sha256_file(AUDIT),
            'measurement_manifest_sha256': sha256_file(MEASUREMENT_MANIFEST),
            'protocol_sha256': sha256_file(PROTOCOL),
            'm22_module_sha256': sha256_file(M22_MODULE),
            'm18_module_sha256': sha256_file(M18_MODULE),
            'm13_script_sha256': sha256_file(M13_SCRIPT),
            'm34_script_sha256': sha256_file(ROOT / 'scripts/team3_m34_both_sensor_aug.py'),
            'm28_script_sha256': sha256_file(ROOT / 'scripts/team2_m28_epoch_ablation.py'),
            'm29_summary_sha256': sha256_file(M29 / 'summary.json') if (M29 / 'summary.json').is_file() else None,
            'm34_summary_sha256': sha256_file(M34 / 'summary.json') if (M34 / 'summary.json').is_file() else None,
            'm28_summary_sha256': sha256_file(M28 / 'summary.json') if (M28 / 'summary.json').is_file() else None,
        },
        'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.cuda.is_available(), 'threads': args.threads},
        'elapsed_seconds': round(time.perf_counter() - started, 2), 'argv': sys.argv,
        'limitations': [
            'STRICT is zero-shot-compatible; AUG and AUG_ALL are NON-STRICT (opposite-sensor labelled Source data in fit) and must not be reported as zero-shot/calibration.',
            'Q40_UNVERIFIED legacy PT-005 and V-sweep humidity; not competition-eligible.',
            'If clean CSVs were absent, fallback mapping is recorded in humidity_inputs; do not present fallback as Signal-Researcher clean-14 evidence.',
            'No checkpoints saved; no Target access.',
        ],
    }
    write_new_json(out / 'summary.json', summary)
    print(json.dumps({'stage': 'complete', 'out': str(out),
                      'means': {k: round(v['mean_bacc'], 6) for k, v in results.items()},
                      'vsweep_minus_e1': {k: round(v, 6) for k, v in comparisons.items() if 'vsweep_minus_e1' in k},
                      'inputs': {'e1_clean_present': e1_present, 'vsweep_clean_present': vs_present,
                                 'e1_mapping': prov_e1['mapping'], 'vsweep_mapping': prov_vs['mapping']},
                      'elapsed': summary['elapsed_seconds']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
