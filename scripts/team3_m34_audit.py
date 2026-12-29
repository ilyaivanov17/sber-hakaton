"""Independent audit of M34 artifacts (artifacts/team3_m34/).

Checks:
  1. Prediction/metrics/confusion/per-class consistency from raw prediction CSVs.
  2. Cohort parity across variants and against the audited M29 fold cohort.
  3. Held-out-date exclusion arithmetic: AUG_* n_train == 2*(634 - n_test);
     n_train_per_sensor == 634 - n_test; STRICT n_train == 634 - n_test;
     predicted IDs all belong to the asserted held-out date (per Pack_4 manifest)
     and exactly fill that date's 634 cohort (75/303/256).
  4. Control reuse parity: AUG_E1_M22 vs M29 both-sensor predictions; STRICT_E1_M22
     vs M25 fixed-30 ep30 predictions; control values vs M29/M28 summaries.
  5. Summary aggregates, deltas and paired contrasts recomputed from metrics.csv.
  6. One-fold trainer reproduction: refit A_to_B 2026-10-19 seed42 with the M34
     trainer for AUG_E1 and STRICT and compare predictions to M29/M25 references.
  7. Provenance flags: no Target, Q40_UNVERIFIED, non-strict label for AUG_*.

Writes artifacts/team3_m34/audit.json; exit code 1 if any finding.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

OUT = ROOT / 'artifacts/team3_m34'
M29_OUT = ROOT / 'artifacts/team2_m29'
M28_OUT = ROOT / 'artifacts/team2_m28'
M25_FIXED = ROOT / 'artifacts/team_m25_ml_20261229/pt005_vs_pt004/p4_pt005_634_m22_fixed'
VSWEEP_CSV = ROOT / 'reports/team2_data/v_sweep_humidity_features.csv'
MANIFEST = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_4.csv'
EXPECTED_N_TEST = {'2026-10-19': 75, '2026-10-20': 303, '2026-10-21': 256}
COHORT_N = 634
SEEDS = (42, 43, 44)
DATES = ('2026-10-19', '2026-10-20', '2026-10-21')
DIRECTIONS = ('A_to_B', 'B_to_A')


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def calc_from_rows(rows: list[dict], labels: list[str]):
    ids = [r['sample_id'] for r in rows]
    yt = [labels.index(r['true_label']) for r in rows]
    yp = [labels.index(r['predicted_label']) for r in rows]
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    rec = [cm[c][c] / sum(cm[c]) if sum(cm[c]) else 0.0 for c in range(7)]
    f1 = []
    for c in range(7):
        tp = cm[c][c]
        true_n = sum(cm[c])
        pred_n = sum(cm[r][c] for r in range(7))
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    bacc = sum(rec) / 7
    macro_f1 = sum(f1) / 7
    acc = sum(cm[c][c] for c in range(7)) / max(1, len(rows))
    return {'ids': ids, 'y_true': yt, 'y_pred': yp, 'bacc': bacc, 'macro_f1': macro_f1, 'accuracy': acc, 'cm': cm}


def per_class(cm, labels):
    out = []
    for c, label in enumerate(labels):
        tp = cm[c][c]
        true_n = sum(cm[c])
        pred_n = sum(cm[r][c] for r in range(7))
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out.append({'class_label': label, 'precision': precision, 'recall': recall, 'f1': f1, 'support': true_n})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description='Audit M34 artifacts.')
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--no-refit', action='store_true', help='skip one-fold trainer reproduction check')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    started = time.perf_counter()
    findings: list[str] = []
    checks: dict = {}

    def finding(message: str) -> None:
        findings.append(message)

    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    metrics = read_csv(out / 'metrics.csv')
    confusions = json.loads((out / 'confusions.json').read_text(encoding='utf-8'))
    pc_rows = read_csv(out / 'per_class_metrics.csv')
    labels = [str(x) for x in summary['class_order']] if 'class_order' in summary else [str(x) for x in confusions['labels']]
    variants = list(summary['variant_definitions'].keys())
    checks['variants'] = variants
    checks['n_metric_rows'] = len(metrics)

    # ---- 1. Recompute per-run metrics from prediction CSVs -------------------
    pred_dir = out / 'predictions'
    pred_files = sorted(pred_dir.glob('*.csv'))
    expected_files = len(variants) * len(DATES) * len(DIRECTIONS) * len(SEEDS)
    if len(pred_files) != expected_files:
        finding(f'PRED_FILE_COUNT:{len(pred_files)}!={expected_files}')
    keyed_metrics = {}
    for row in metrics:
        key = (row['variant'], row['test_date'], row['direction'], int(row['seed']))
        keyed_metrics[key] = row
    if len(keyed_metrics) != len(metrics):
        finding('DUPLICATE_METRIC_KEYS')
    per_run = {}
    for path in pred_files:
        name = path.name
        variant = next((v for v in sorted(variants, key=len, reverse=True) if name.startswith(v + '_')), None)
        if variant is None:
            finding(f'UNKNOWN_PREDICTION_VARIANT:{name}')
            continue
        rest = name[len(variant) + 1:].removesuffix('.csv')
        direction, test_date, seed_part = rest.rsplit('_', 2)
        seed = int(seed_part.removeprefix('seed'))
        key = (variant, test_date, direction, seed)
        if key not in keyed_metrics:
            finding(f'PRED_WITHOUT_METRIC:{key}')
            continue
        rows = read_csv(path)
        res = calc_from_rows(rows, labels)
        per_run[key] = res
        m = keyed_metrics[key]
        for field, value in (('balanced_accuracy', res['bacc']), ('macro_f1', res['macro_f1']), ('accuracy', res['accuracy'])):
            if abs(float(m[field]) - value) > 1e-9:
                finding(f'METRIC_MISMATCH:{key}:{field}:{m[field]}!={value}')
        if int(m['n_test']) != len(rows):
            finding(f'N_TEST_MISMATCH:{key}')
        if res['ids'] != sorted(res['ids']):
            pass
        if len(set(res['ids'])) != len(res['ids']):
            finding(f'DUPLICATE_TEST_IDS:{key}')
    if len(per_run) != len(metrics):
        finding(f'PRED_METRIC_COUNT:{len(per_run)}!={len(metrics)}')

    # ---- 2. Cohort parity + held-out date membership -------------------------
    manifest = {r['sample_id']: r for r in read_csv(MANIFEST) if r.get('primary_cv_eligible', '').strip().lower() == 'true'}
    date_ids = defaultdict(set)
    for sid, row in manifest.items():
        date_ids[row['measurement_date']].add(sid)
    # Manifest has 635 primary-eligible Pack_4 records (75/303/257); the PT-005 cache
    # cohort is 634 pairs (one 2026-10-21 A record was segmentation-rejected), so the
    # held-out date count must be checked against the audited reference cohort, not
    # against the full manifest. Manifest full-eligible counts are recorded for context.
    manifest_date_counts = {dt: len(date_ids[dt]) for dt in DATES}
    if manifest_date_counts != {'2026-10-19': 75, '2026-10-20': 303, '2026-10-21': 257}:
        finding(f'MANIFEST_DATE_COUNTS_UNEXPECTED:{manifest_date_counts}')
    checks['manifest_primary_eligible_counts'] = manifest_date_counts
    # Cohort = union of test IDs across dates in the audited reference (M29 M22_both_sensor_aug).
    ref_cohort = set()
    for dt in DATES:
        for direction in DIRECTIONS:
            for seed in SEEDS:
                ref = read_csv(M29_OUT / 'predictions' / f'M22_both_sensor_aug_{direction}_{dt}_seed{seed}.csv')
                ref_cohort.update(r['sample_id'] for r in ref)
    checks['reference_cohort_n'] = len(ref_cohort)
    if len(ref_cohort) != COHORT_N:
        finding(f'REFERENCE_COHORT:{len(ref_cohort)}!={COHORT_N}')
    if not ref_cohort <= set(manifest):
        finding('REFERENCE_COHORT_NOT_IN_MANIFEST')
    if any(len(ref_cohort & date_ids[dt]) != EXPECTED_N_TEST[dt] for dt in DATES):
        finding('REFERENCE_COHORT_DATE_SPLIT')
    checks['reference_cohort_date_split'] = {dt: len(ref_cohort & date_ids[dt]) for dt in DATES}
    groups = defaultdict(dict)
    for key, res in per_run.items():
        _, test_date, direction, seed = key
        # Held-out date membership and full date cohort.
        if set(res['ids']) != set(ref_cohort & date_ids[test_date]):
            finding(f'TEST_COHORT_MISMATCH:{key}')
        if any(manifest.get(sid, {}).get('measurement_date') != test_date for sid in res['ids']):
            finding(f'TEST_DATE_LEAK:{key}')
        if len(res['ids']) != EXPECTED_N_TEST[test_date]:
            finding(f'TEST_COUNT:{key}:{len(res["ids"])}')
        groups[(test_date, direction, seed)][key[0]] = (tuple(res['ids']), tuple(res['y_true']))
    for gkey, by_variant in groups.items():
        base_name, base = next(iter(by_variant.items()))
        for v, value in by_variant.items():
            if value != base:
                finding(f'COHORT_PARITY:{gkey}:{base_name}!={v}')

    # ---- 3. Held-out exclusion arithmetic and sensor metadata ----------------
    for key, row in keyed_metrics.items():
        variant, test_date, direction, seed = key
        n_train = int(row['n_train'])
        n_test = int(row['n_test'])
        n_per_sensor = int(row['n_train_per_sensor']) if row['n_train_per_sensor'] != '' else None
        protocol = summary['variant_definitions'][variant]['protocol']
        if protocol == 'NON_STRICT':
            if n_train != 2 * (COHORT_N - n_test):
                finding(f'AUG_N_TRAIN_ARITH:{key}:{n_train}')
            if n_per_sensor != COHORT_N - n_test:
                finding(f'AUG_N_PER_SENSOR:{key}:{n_per_sensor}')
            frac = row['sensor_mass_opposite_frac']
            if frac == '' or abs(float(frac) - 0.5) > 1e-9:
                finding(f'AUG_SENSOR_MASS_FRAC:{key}:{frac}')
        else:
            if n_train != COHORT_N - n_test:
                finding(f'STRICT_N_TRAIN_ARITH:{key}:{n_train}')
            if n_per_sensor != COHORT_N - n_test:
                finding(f'STRICT_N_PER_SENSOR:{key}:{n_per_sensor}')
        if int(row['cohort_n']) != COHORT_N:
            finding(f'COHORT_N:{key}')
        if int(row['refit_epochs']) != 30:
            finding(f'EPOCHS:{key}')
        if row['epoch_selection'] != 'predeclared_fixed_epoch':
            finding(f'EPOCH_SELECTION:{key}')
        if row['protocol'] != protocol:
            finding(f'PROTOCOL_FIELD:{key}')

    # ---- 4. Control reuse parity ---------------------------------------------
    reuse_pairs = {
        'AUG_E1_M22': (M29_OUT / 'predictions', 'M22_both_sensor_aug_{direction}_{date}_seed{seed}.csv'),
        'STRICT_E1_M22': (M25_FIXED / 'predictions', 'M22_{direction}_{date}_seed{seed}_ep30.csv'),
    }
    reuse_report = {}
    for variant, (ref_dir, pattern) in reuse_pairs.items():
        if variant not in variants:
            continue
        total = 0
        matched = 0
        for dt in DATES:
            for direction in DIRECTIONS:
                for seed in SEEDS:
                    ref = read_csv(ref_dir / pattern.format(direction=direction, date=dt, seed=seed))
                    mine = read_csv(pred_dir / f'{variant}_{direction}_{dt}_seed{seed}.csv')
                    total += len(ref)
                    if [(r['sample_id'], r['true_label'], r['predicted_label']) for r in ref] == \
                       [(r['sample_id'], r['true_label'], r['predicted_label']) for r in mine]:
                        matched += len(ref)
        reuse_report[variant] = {'rows_matched': matched, 'rows_total': total, 'exact': matched == total}
        if matched != total:
            finding(f'CONTROL_REUSE_PARITY:{variant}:{matched}/{total}')
    checks['control_reuse_parity'] = reuse_report

    # Control reference values (M29 both-sensor .5932; M28/M29 fixed-30 M22 .3120).
    m29 = json.loads((M29_OUT / 'summary.json').read_text(encoding='utf-8'))
    m28 = json.loads((M28_OUT / 'summary.json').read_text(encoding='utf-8'))
    m29_both = m29['results']['M22_both_sensor_aug']['mean_bacc']
    m28_fixed = m28['fixed30_results']['Pack_4']['aggregates']['M22']['mean_bacc']
    checks['controls_reference'] = {'m29_both_sensor_aug': m29_both, 'm28_m22_fixed30': m28_fixed}
    if abs(summary['controls']['m29_both_sensor_aug']['mean_bacc'] - m29_both) > 1e-12:
        finding('CONTROL_M29_VALUE')
    if abs(summary['controls']['m22_fixed30_strict']['mean_bacc'] - m28_fixed) > 1e-12:
        finding('CONTROL_M28_VALUE')
    # Recomputed means of reused controls must equal reference values.
    for variant, ref_value in (('AUG_E1_M22', m29_both), ('STRICT_E1_M22', m28_fixed)):
        if variant in variants:
            sub = [float(r['balanced_accuracy']) for r in metrics if r['variant'] == variant]
            if len(sub) != 18 or abs(statistics.mean(sub) - ref_value) > 1e-12:
                finding(f'REUSED_CONTROL_MEAN:{variant}:{statistics.mean(sub) if sub else None}!={ref_value}')

    # ---- 5. Aggregates, confusions, per-class, deltas, contrasts -------------
    results = summary['results']
    for variant in variants:
        sub = [r for r in metrics if r['variant'] == variant]
        agg = results[variant]
        if len(sub) != 18:
            finding(f'N_RUNS:{variant}:{len(sub)}')
            continue
        baccs = [float(r['balanced_accuracy']) for r in sub]
        if abs(statistics.mean(baccs) - agg['mean_bacc']) > 1e-12:
            finding(f'MEAN_BACC:{variant}')
        if abs(statistics.pstdev(baccs) - agg['std_bacc']) > 1e-12:
            finding(f'STD_BACC:{variant}')
        if abs(statistics.mean(float(r['macro_f1']) for r in sub) - agg['mean_macro_f1']) > 1e-12:
            finding(f'MEAN_F1:{variant}')
        for d in DIRECTIONS:
            if abs(statistics.mean(float(r['balanced_accuracy']) for r in sub if r['direction'] == d)
                   - agg['by_direction'][d]['mean_bacc']) > 1e-12:
                finding(f'DIR_MEAN:{variant}:{d}')
        for dt in DATES:
            if abs(statistics.mean(float(r['balanced_accuracy']) for r in sub if r['test_date'] == dt)
                   - agg['by_date'][dt]['mean_bacc']) > 1e-12:
                finding(f'DATE_MEAN:{variant}:{dt}')
        for s in SEEDS:
            if abs(statistics.mean(float(r['balanced_accuracy']) for r in sub if int(r['seed']) == s)
                   - agg['by_seed'][str(s)]) > 1e-12:
                finding(f'SEED_MEAN:{variant}:{s}')
        # Confusions recomputed from prediction CSVs.
        cm = confusions['variants'][variant]
        rec = {'overall': [[0] * 7 for _ in range(7)],
               'by_direction': {d: [[0] * 7 for _ in range(7)] for d in DIRECTIONS},
               'by_date': {dt: [[0] * 7 for _ in range(7)] for dt in DATES}}
        for key, res in per_run.items():
            if key[0] != variant:
                continue
            _, dt, direction, _seed = key
            for t, p in zip(res['y_true'], res['y_pred']):
                rec['overall'][t][p] += 1
                rec['by_direction'][direction][t][p] += 1
                rec['by_date'][dt][t][p] += 1
        if cm['overall'] != rec['overall']:
            finding(f'CONFUSION_OVERALL:{variant}')
        for d in DIRECTIONS:
            if cm['by_direction'][d] != rec['by_direction'][d]:
                finding(f'CONFUSION_DIR:{variant}:{d}')
        for dt in DATES:
            if cm['by_date'][dt] != rec['by_date'][dt]:
                finding(f'CONFUSION_DATE:{variant}:{dt}')
        # Per-class CSV from pooled confusion.
        csv_map = {(r['variant'], r['direction'], r['class_label']): r for r in pc_rows}
        for direction in ('overall', 'A_to_B', 'B_to_A'):
            matrix = cm['overall'] if direction == 'overall' else cm['by_direction'][direction]
            for item in per_class(matrix, labels):
                row = csv_map.get((variant, direction, item['class_label']))
                if row is None:
                    finding(f'PERCLASS_MISSING:{variant}:{direction}:{item["class_label"]}')
                    continue
                for field in ('precision', 'recall', 'f1', 'support'):
                    if abs(float(row[field]) - item[field]) > 1e-9:
                        finding(f'PERCLASS_MISMATCH:{variant}:{direction}:{item["class_label"]}:{field}')
        # Deltas and contrasts.
        if abs(summary['deltas'][variant]['vs_m29_both_sensor_aug'] - (agg['mean_bacc'] - m29_both)) > 1e-12:
            finding(f'DELTA_M29:{variant}')
        if abs(summary['deltas'][variant]['vs_m22_fixed30_strict'] - (agg['mean_bacc'] - m28_fixed)) > 1e-12:
            finding(f'DELTA_M28:{variant}')
    # Per-class row count.
    if len(pc_rows) != len(variants) * 3 * 7:
        finding(f'PERCLASS_ROW_COUNT:{len(pc_rows)}!={len(variants) * 21}')
    # Contrasts recomputed.
    base = 'AUG_E1_M22'
    for name, entry in summary['paired_contrasts'].items():
        cand, _, ref = name.partition('_minus_')
        if cand not in variants or ref not in variants:
            finding(f'CONTRAST_UNKNOWN:{name}')
            continue
        cmap = {(r['test_date'], r['direction'], int(r['seed'])): float(r['balanced_accuracy'])
                for r in metrics if r['variant'] == cand}
        bmap = {(r['test_date'], r['direction'], int(r['seed'])): float(r['balanced_accuracy'])
                for r in metrics if r['variant'] == ref}
        diffs = [cmap[k] - bmap[k] for k in sorted(cmap) if k in bmap]
        if len(diffs) != 18 or abs(statistics.mean(diffs) - entry['mean_delta']) > 1e-12 \
                or abs(statistics.pstdev(diffs) - entry['std_delta']) > 1e-12 \
                or sum(1 for d in diffs if d > 0) != entry['n_positive']:
            finding(f'CONTRAST_RECOMPUTE:{name}')

    # ---- 6. Provenance flags and hashes --------------------------------------
    for flag in ('target_data_used', 'target_features_accessed', 'target_labels_accessed',
                 'target_calibration_or_adaptation'):
        if summary.get(flag) is not False:
            finding(f'TARGET_FLAG:{flag}')
    if summary.get('q40_status') != 'Q40_UNVERIFIED':
        finding('Q40_STATUS')
    if summary.get('competition_eligible') is not False:
        finding('COMPETITION_ELIGIBLE_FLAG')
    if summary['cohort']['n'] != COHORT_N:
        finding('SUMMARY_COHORT_N')
    if summary['cohort']['n_test_by_date'] != EXPECTED_N_TEST:
        finding('SUMMARY_N_TEST_BY_DATE')
    for variant in variants:
        spec = summary['variant_definitions'][variant]
        if variant.startswith('AUG') and spec['protocol'] != 'NON_STRICT':
            finding(f'NONSTRICT_LABEL:{variant}')
        if variant == 'STRICT_E1_M22' and spec['protocol'] != 'STRICT':
            finding('STRICT_LABEL')
    hashes = summary.get('hashes', {})
    for key, path in (
        ('runner_sha256', ROOT / 'scripts/team3_m34_both_sensor_aug.py'),
        ('m28_runner_sha256', ROOT / 'scripts/team2_m28_epoch_ablation.py'),
        ('m29_runner_sha256', ROOT / 'scripts/team2_m29_norm_augmentation.py'),
        ('m22_module_sha256', ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'),
        ('m18_module_sha256', ROOT / 'src/torch_native/m18_humidity.py'),
        ('normalization_module_sha256', ROOT / 'src/torch_native/normalization.py'),
        ('humidity_e1_file_sha256', ROOT / 'artifacts/team_m25_pack4_pt005_h_20261229/humidity/pack4_source_only_humidity_features.csv'),
        ('humidity_vsweep_file_sha256', VSWEEP_CSV),
        ('m29_summary_sha256', M29_OUT / 'summary.json'),
        ('m28_summary_sha256', M28_OUT / 'summary.json'),
        ('m25_fixed_metrics_sha256', M25_FIXED / 'metrics.csv'),
    ):
        if hashes.get(key) != sha256_file(path):
            finding(f'HASH_MISMATCH:{key}')
    if summary.get('target_data_used') is not False or summary.get('target_features_accessed') is not False:
        pass
    # V-sweep availability checks.
    vs_rows = [r for r in read_csv(VSWEEP_CSV) if r.get('pack') == 'Pack_4']
    if len(vs_rows) != 1268 or any(str(r.get('v_h_available', '')).strip() not in ('1', '1.0') for r in vs_rows):
        finding('VSWEEP_DATA')
    # Reused control predictions must not contain non-Pack_4 IDs.
    for key, res in per_run.items():
        if any(not sid.startswith('Pack_4__') for sid in res['ids']):
            finding(f'NON_PACK4_ID:{key}')

    # ---- 7. One-fold trainer reproduction ------------------------------------
    refit = {}
    if not args.no_refit:
        import argparse as _argparse
        torch.set_num_threads(max(1, args.threads))
        import team3_m34_both_sensor_aug as m34
        fit_args = _argparse.Namespace(fixed_epochs=30, batch_size=128, patience=6, threads=args.threads)
        data = m34.load_pack4(args.threads)
        dt = '2026-10-19'
        tr = [i for i, d in enumerate(data['dates']) if d != dt]
        te = [i for i, d in enumerate(data['dates']) if d == dt]
        class_order = list(data['class_order'])
        # AUG_E1 custom trainer vs M29.
        res = m34.fit_predict_aug(data, m34.VARIANTS['AUG_E1_M22'], 'A', 'B', tr, te, 42, fit_args)
        ref = read_csv(M29_OUT / 'predictions' / f'M22_both_sensor_aug_A_to_B_{dt}_seed42.csv')
        ref_pred = [r['predicted_label'] for r in ref]
        new_pred = [class_order[i] for i in res['pred'].tolist()]
        counts = {}
        for a, b in zip(ref_pred, new_pred):
            counts[(a, b)] = counts.get((a, b), 0) + 1
        matches = sum(1 for a, b in zip(ref_pred, new_pred) if a == b)
        refit['AUG_E1_M22_A_to_B_2026-10-19_seed42'] = {'matches': matches, 'n': len(ref_pred), 'exact': matches == len(ref_pred)}
        if matches != len(ref_pred):
            finding(f'TRAINER_REFIT_AUG:{matches}/{len(ref_pred)}')
        # STRICT custom trainer vs M25 fixed-30 ep30.
        res2 = m34.fit_predict_strict(data, 'A', 'B', tr, te, 42, fit_args)
        ref2 = read_csv(M25_FIXED / 'predictions' / f'M22_A_to_B_{dt}_seed42_ep30.csv')
        ref2_pred = [r['predicted_label'] for r in ref2]
        new2_pred = [class_order[i] for i in res2['pred'].tolist()]
        matches2 = sum(1 for a, b in zip(ref2_pred, new2_pred) if a == b)
        refit['STRICT_E1_M22_A_to_B_2026-10-19_seed42'] = {'matches': matches2, 'n': len(ref2_pred), 'exact': matches2 == len(ref2_pred)}
        if matches2 != len(ref2_pred):
            finding(f'TRAINER_REFIT_STRICT:{matches2}/{len(ref2_pred)}')
    else:
        refit['skipped'] = True
    checks['trainer_one_fold_refit'] = refit

    audit = {
        'audited_dir': str(out.relative_to(ROOT)),
        'n_findings': len(findings),
        'findings': findings,
        'checks': checks,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
    }
    audit_path = out / 'audit.json'
    if audit_path.exists():
        raise SystemExit(f'REFUSE: audit exists: {audit_path}')
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'n_findings': len(findings), 'findings': findings,
                      'trainer_one_fold_refit': refit,
                      'controls_reference': checks.get('controls_reference'),
                      'elapsed': audit['elapsed_seconds']}, ensure_ascii=False, indent=2))
    return 1 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
