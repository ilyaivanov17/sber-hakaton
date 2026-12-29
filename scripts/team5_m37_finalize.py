"""M37 (team5) finalizer: recompute clean E1 vs V-sweep P1-P3 results from predictions.

Reads parts/ + predictions/ (written by team5_m37_runner.py), independently
recomputes every run metric from the saved predictions, cross-checks the parts,
then writes metrics.csv, per_class_metrics.csv, confusions.json, dates.csv,
predictions_sha256.csv and summary.json. P4 clean ExpA is read-only historical
context; P4 is not rerun. No Target; Q40_UNVERIFIED; not competition-eligible.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402

import team5_m37_common as c  # noqa: E402

METRIC_TOL = 1e-9
SHORT = ['air', 'Analyte_1', 'Analyte_2', 'Analyte_3', 'Analyte_4', 'Analyte_5', 'Analyte_6']


def stats(values: list[float]) -> dict:
    return {'mean': statistics.mean(values), 'std': statistics.pstdev(values), 'n': len(values)}


def per_class_from_cm(matrix: list[list[int]], labels: tuple[str, ...]) -> list[dict]:
    out = []
    for idx, label in enumerate(labels):
        tp = matrix[idx][idx]
        true_n = sum(matrix[idx])
        pred_n = sum(matrix[r][idx] for r in range(len(labels)))
        precision = tp / pred_n if pred_n else 0.0
        recall = tp / true_n if true_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out.append({'class_label': label, 'precision': precision, 'recall': recall, 'f1': f1,
                    'support': true_n})
    return out


def empty_cm() -> list[list[int]]:
    return [[0] * 7 for _ in range(7)]


def add_cm(dst: list[list[int]], src: list[list[int]]) -> None:
    for i in range(7):
        for j in range(7):
            dst[i][j] += src[i][j]


def paired_delta(rows: list[dict], var_a: str, var_b: str) -> dict:
    key_fields = ('pack', 'test_date', 'direction', 'seed')
    amap = {tuple(r[k] for k in key_fields): float(r['balanced_accuracy']) for r in rows if r['variant'] == var_a}
    bmap = {tuple(r[k] for k in key_fields): float(r['balanced_accuracy']) for r in rows if r['variant'] == var_b}
    if set(amap) != set(bmap):
        raise SystemExit(f'paired contrast keys differ: {var_a} vs {var_b}')
    diffs = [amap[k] - bmap[k] for k in sorted(amap)]
    return {'n_pairs': len(diffs), 'mean_delta': statistics.mean(diffs),
            'std_delta': statistics.pstdev(diffs),
            'n_positive': sum(1 for d in diffs if d > 0),
            'n_negative': sum(1 for d in diffs if d < 0),
            'n_zero': sum(1 for d in diffs if d == 0)}


def mean_of(rows: list[dict], field: str, **filters) -> float:
    sub = [float(r[field]) for r in rows if all(r[k] == v for k, v in filters.items())]
    if not sub:
        raise SystemExit(f'no rows for {field} {filters}')
    return statistics.mean(sub)


def filter_rows(rows: list[dict], **filters) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def main() -> int:
    parser = argparse.ArgumentParser(description='M37 finalizer.')
    parser.add_argument('--out', type=Path, default=c.DEFAULT_OUT)
    parser.add_argument('--packs', nargs='+', default=list(c.PACKS_P123))
    parser.add_argument('--variants', nargs='+', default=None, choices=list(c.ALL_VARIANTS))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(c.EXPECTED_SEEDS))
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--threads-per-process', type=int, default=6)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.out.resolve()
    packs = tuple(args.packs)
    seeds = tuple(args.seeds)
    expected_runs_per_variant = sum(len(c.pack_runs(p, seeds)) for p in packs)

    part_files = sorted((out / 'parts').glob('*.csv'))
    present_parts: dict[str, set[str]] = {}
    for path in part_files:
        pack, variant = path.stem.split('__', 1)
        present_parts.setdefault(variant, set()).add(pack)
    inferred = [v for v in c.ALL_VARIANTS if v in present_parts]
    required = set(args.variants) if args.variants else set(c.CORE_VARIANTS)
    missing_required = [v for v in c.ALL_VARIANTS if v in required and v not in inferred]
    if missing_required:
        raise SystemExit(f'NOT_READY: required variants missing parts: {missing_required}')
    variants = [v for v in c.ALL_VARIANTS if v in inferred and (args.variants is None or v in set(args.variants))]
    if not variants:
        raise SystemExit('NOT_READY: no variants with parts')
    for v in variants:
        missing_packs = [p for p in packs if p not in present_parts.get(v, set())]
        if missing_packs:
            raise SystemExit(f'NOT_READY: variant {v} missing packs {missing_packs}')

    # ---- Load and validate parts ----
    part_rows: dict[tuple[str, str], list[dict]] = {}
    for pack in packs:
        for variant in variants:
            path = out / 'parts' / c.part_filename(pack, variant)
            if not path.is_file():
                raise SystemExit(f'NOT_READY: missing part {path}')
            rows = c.read_csv(path)
            expected = c.pack_runs(pack, seeds)
            keys = [(r['test_date'], r['direction'], int(r['seed'])) for r in rows]
            if len(keys) != len(set(keys)):
                raise SystemExit(f'duplicate runs in part {path}')
            if set(keys) != set(expected):
                raise SystemExit(f'run coverage mismatch in part {path}: {len(keys)} vs {len(expected)}')
            for r in rows:
                if r['variant'] != variant or r['pack'] != pack:
                    raise SystemExit(f'part identity mismatch: {path}')
                spec = c.VARIANTS[variant]
                for field in ('family', 'protocol', 'humidity'):
                    if r[field] != spec[field]:
                        raise SystemExit(f'part {field} mismatch: {path} {r}')
                if int(r['refit_epochs']) != args.fixed_epochs:
                    raise SystemExit(f'part epochs mismatch: {path}')
                if r['epoch_selection'] != 'predeclared_fixed_epoch':
                    raise SystemExit(f'part epoch selection mismatch: {path}')
                if int(r['cohort_n']) != c.COHORT_EXPECTED[pack]:
                    raise SystemExit(f'part cohort_n mismatch: {path}')
            part_rows[(pack, variant)] = rows

    # ---- Recompute every run from predictions ----
    expected_labels_by_pack = {p: c.expected_manifest_labels(p) for p in packs}
    class_orders = {p: c.pack_class_order(p) for p in packs}
    run_metrics: list[dict] = []
    per_class_rows: list[dict] = []
    confusions_runs: list[dict] = []
    predictions: dict[tuple[str, str, str, str, int], dict] = {}
    test_ids_by_pack_date: dict[tuple[str, str], list[str]] = {}
    prediction_files: list[tuple[str, str, str, str, int, str, str, int]] = []
    pack_n_test: dict[tuple[str, str], int] = {}

    for pack in packs:
        class_order = class_orders[pack]
        labels_short = [label.split('::')[-1] for label in class_order]
        if labels_short != SHORT:
            raise SystemExit(f'{pack}: unexpected class order {class_order}')
        expected = expected_labels_by_pack[pack]
        for date in c.DATES_EXPECTED[pack]:
            key_pd = (pack, date)
            for variant in variants:
                for direction in c.DIRECTIONS:
                    for seed in seeds:
                        pred_path = out / 'predictions' / c.prediction_filename(pack, variant, direction, date, seed)
                        if not pred_path.is_file():
                            raise SystemExit(f'NOT_READY: missing prediction {pred_path}')
                        rows = c.read_csv(pred_path)
                        ids = [r['sample_id'] for r in rows]
                        if len(ids) != len(set(ids)):
                            raise SystemExit(f'duplicate sample IDs in {pred_path}')
                        if key_pd not in test_ids_by_pack_date:
                            test_ids_by_pack_date[key_pd] = ids
                        elif test_ids_by_pack_date[key_pd] != ids:
                            raise SystemExit(f'test IDs differ across runs for {pack} {date}')
                        n_test = len(ids)
                        if n_test != pack_n_test.get(key_pd, n_test):
                            raise SystemExit(f'n_test differs for {pack} {date}')
                        pack_n_test[key_pd] = n_test
                        yt, yp = [], []
                        for r in rows:
                            sid = r['sample_id']
                            if expected['date_by_id'].get(sid) != date:
                                raise SystemExit(f'prediction ID outside manifest date: {sid} in {pred_path}')
                            if expected['label_by_id'].get(sid) != r['true_label']:
                                raise SystemExit(f'true_label disagrees with manifest: {sid} in {pred_path}')
                            if r['true_label'] not in class_order or r['predicted_label'] not in class_order:
                                raise SystemExit(f'label outside Pack-local class order in {pred_path}')
                            t = class_order.index(r['true_label'])
                            p = class_order.index(r['predicted_label'])
                            if int(r['correct']) != int(t == p):
                                raise SystemExit(f'correct flag mismatch in {pred_path}')
                            yt.append(t)
                            yp.append(p)
                        yt_t = torch.tensor(yt, dtype=torch.long)
                        yp_t = torch.tensor(yp, dtype=torch.long)
                        payload = c.metric_payload(yt_t, yp_t, class_order)
                        part = next(r for r in part_rows[(pack, variant)]
                                    if r['test_date'] == date and r['direction'] == direction and int(r['seed']) == seed)
                        spec = c.VARIANTS[variant]
                        n_train_per_sensor = c.COHORT_EXPECTED[pack] - n_test
                        n_train = n_train_per_sensor if spec['mode'] == 'strict' else 2 * n_train_per_sensor
                        checks = {
                            'n_test': (int(part['n_test']), n_test),
                            'n_train': (int(part['n_train']), n_train),
                            'n_train_per_sensor': (int(part['n_train_per_sensor']), n_train_per_sensor),
                        }
                        for name, (a, b) in checks.items():
                            if a != b:
                                raise SystemExit(f'part arithmetic mismatch {name} {a}!={b} for {pred_path}')
                        if spec['mode'] == 'both':
                            frac = float(part['sensor_mass_opposite_frac'])
                            if abs(frac - 0.5) > 1e-6:
                                raise SystemExit(f'sensor mass not balanced ({frac}) for {pred_path}')
                        else:
                            if part['sensor_mass_opposite_frac'] != '':
                                raise SystemExit(f'strict run has sensor mass field: {pred_path}')
                        for field in ('balanced_accuracy', 'macro_f1', 'accuracy'):
                            if abs(float(part[field]) - payload[field]) > METRIC_TOL:
                                raise SystemExit(f'part {field} mismatch for {pred_path}: '
                                                 f'{part[field]} vs {payload[field]}')
                        key = (pack, variant, date, direction, seed)
                        run_metrics.append({
                            'pack': pack, 'variant': variant, 'family': spec['family'],
                            'protocol': spec['protocol'], 'humidity': spec['humidity'],
                            'test_date': date, 'direction': direction, 'seed': seed,
                            'refit_epochs': args.fixed_epochs, 'epoch_selection': 'predeclared_fixed_epoch',
                            'batch_size': int(part['batch_size']), 'cohort_n': c.COHORT_EXPECTED[pack],
                            'n_train': n_train, 'n_test': n_test,
                            'n_train_per_sensor': n_train_per_sensor,
                            'sensor_mass_opposite_frac': part['sensor_mass_opposite_frac'],
                            'balanced_accuracy': payload['balanced_accuracy'],
                            'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                        })
                        for idx, label in enumerate(class_order):
                            item = payload['per_class'][label]
                            per_class_rows.append({
                                'pack': pack, 'variant': variant, 'family': spec['family'],
                                'protocol': spec['protocol'], 'humidity': spec['humidity'],
                                'test_date': date, 'direction': direction, 'seed': seed,
                                'class_label': label, 'class_short': labels_short[idx],
                                'precision': item['precision'], 'recall': item['recall'],
                                'f1': item['f1'], 'support': item['support'],
                            })
                        confusions_runs.append({
                            'pack': pack, 'variant': variant, 'family': spec['family'],
                            'protocol': spec['protocol'], 'humidity': spec['humidity'],
                            'test_date': date, 'direction': direction, 'seed': seed,
                            'labels': list(class_order), 'confusion_matrix': payload['confusion_matrix'],
                        })
                        predictions[key] = {'ids': ids, 'true': yt, 'pred': yp}
                        prediction_files.append((pack, variant, date, direction, seed, str(pred_path.relative_to(out)),
                                                 c.sha256_file(pred_path), n_test))

    # Pack/date cohort arithmetic.
    pack_dates: dict[str, list[dict]] = {}
    for pack in packs:
        pack_dates[pack] = []
        all_ids: set[str] = set()
        for date in c.DATES_EXPECTED[pack]:
            ids = test_ids_by_pack_date[(pack, date)]
            if all_ids & set(ids):
                raise SystemExit(f'overlapping test IDs across dates for {pack}')
            all_ids |= set(ids)
            pack_dates[pack].append({'test_date': date, 'n_test': len(ids)})
        if len(all_ids) != c.COHORT_EXPECTED[pack]:
            raise SystemExit(f'{pack}: cohort union {len(all_ids)} != expected {c.COHORT_EXPECTED[pack]}')
        # Every prediction ID must be a primary-eligible manifest ID.
        if not all_ids <= set(expected_labels_by_pack[pack]['cohort_ids']):
            raise SystemExit(f'{pack}: prediction IDs outside primary manifest cohort')

    run_metrics.sort(key=lambda r: (c.PACKS_P123.index(r['pack']),
                                    c.ALL_VARIANTS.index(r['variant']),
                                    r['test_date'], c.DIRECTIONS.index(r['direction']), r['seed']))
    per_class_rows.sort(key=lambda r: (c.PACKS_P123.index(r['pack']), c.ALL_VARIANTS.index(r['variant']),
                                       r['test_date'], c.DIRECTIONS.index(r['direction']), r['seed'],
                                       r['class_label']))

    # ---- Aggregates ----
    def aggregate(variant: str) -> dict:
        spec = c.VARIANTS[variant]
        sub = filter_rows(run_metrics, variant=variant)
        out = {
            'family': spec['family'], 'protocol': spec['protocol'], 'humidity': spec['humidity'],
            'definition': c.STRICT_LABEL if spec['protocol'] == 'STRICT' else c.NONSTRICT_LABEL,
            'n_outer_runs': len(sub),
            'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
            'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
            'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub),
            'std_macro_f1': statistics.pstdev([r['macro_f1'] for r in sub]),
            'mean_accuracy': statistics.mean(r['accuracy'] for r in sub),
            'std_accuracy': statistics.pstdev([r['accuracy'] for r in sub]),
            'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['direction'] == d),
                                 'mean_accuracy': statistics.mean(r['accuracy'] for r in sub if r['direction'] == d),
                                 'n_runs': sum(1 for r in sub if r['direction'] == d)}
                             for d in c.DIRECTIONS},
            'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt),
                             'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['test_date'] == dt),
                             'n_runs': sum(1 for r in sub if r['test_date'] == dt)}
                        for dt in sorted({r['test_date'] for r in sub})},
            'by_seed': {str(s): {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub if r['seed'] == s),
                                 'mean_macro_f1': statistics.mean(r['macro_f1'] for r in sub if r['seed'] == s)}
                        for s in seeds},
            'by_pack': {},
        }
        pc_sub = filter_rows(per_class_rows, variant=variant)
        cm_overall = empty_cm()
        for entry in confusions_runs:
            if entry['variant'] == variant:
                add_cm(cm_overall, entry['confusion_matrix'])
        out['per_class'] = {short: {'precision': statistics.mean(r['precision'] for r in pc_sub if r['class_short'] == short),
                                    'recall': statistics.mean(r['recall'] for r in pc_sub if r['class_short'] == short),
                                    'f1': statistics.mean(r['f1'] for r in pc_sub if r['class_short'] == short),
                                    'pooled_support': next(x['support'] for x in
                                                           per_class_from_cm(cm_overall, class_orders[packs[0]]) if x['class_label'].split('::')[-1] == short)}
                            for short in SHORT}
        out['aggregate_confusion_matrix'] = cm_overall
        out['aggregate_confusion_labels'] = [f'Pack::<any>::{s}' for s in SHORT]
        for pack in packs:
            psub = filter_rows(sub, pack=pack)
            out['by_pack'][pack] = {
                'n_outer_runs': len(psub),
                'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in psub),
                'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in psub]),
                'mean_macro_f1': statistics.mean(r['macro_f1'] for r in psub),
                'mean_accuracy': statistics.mean(r['accuracy'] for r in psub),
                'by_direction': {d: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in psub if r['direction'] == d),
                                     'mean_macro_f1': statistics.mean(r['macro_f1'] for r in psub if r['direction'] == d)}
                                 for d in c.DIRECTIONS},
                'by_date': {dt: {'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in psub if r['test_date'] == dt),
                                 'n_test': pack_n_test[(pack, dt)],
                                 'n_runs': sum(1 for r in psub if r['test_date'] == dt)}
                            for dt in c.DATES_EXPECTED[pack]},
            }
        return out

    results = {v: aggregate(v) for v in variants}

    # ---- Comparisons ----
    def pack_means(variant: str, field: str = 'balanced_accuracy') -> dict:
        return {p: mean_of(run_metrics, field, variant=variant, pack=p) for p in packs}

    comparisons: dict[str, object] = {}
    families = [f for f in ('STRICT', 'AUG', 'AUG_ALL') if f'{f}_E1_clean' in variants and f'{f}_Vsweep_clean' in variants]
    comparisons['vsweep_minus_e1'] = {}
    for fam in families:
        a, b = f'{fam}_Vsweep_clean', f'{fam}_E1_clean'
        comparisons['vsweep_minus_e1'][fam] = {
            'mean_bacc_delta': mean_of(run_metrics, 'balanced_accuracy', variant=a) - mean_of(run_metrics, 'balanced_accuracy', variant=b),
            'mean_macro_f1_delta': mean_of(run_metrics, 'macro_f1', variant=a) - mean_of(run_metrics, 'macro_f1', variant=b),
            'by_pack': {p: mean_of(run_metrics, 'balanced_accuracy', variant=a, pack=p) -
                        mean_of(run_metrics, 'balanced_accuracy', variant=b, pack=p) for p in packs},
            'by_direction': {d: mean_of(run_metrics, 'balanced_accuracy', variant=a, direction=d) -
                             mean_of(run_metrics, 'balanced_accuracy', variant=b, direction=d) for d in c.DIRECTIONS},
            'paired': paired_delta(run_metrics, a, b),
        }
    comparisons['both_minus_strict'] = {}
    for hum in ('E1', 'Vsweep'):
        base = f'STRICT_{hum}_clean'
        comparisons['both_minus_strict'][hum] = {}
        for fam in ('AUG', 'AUG_ALL'):
            cand = f'{fam}_{hum}_clean'
            if cand in variants and base in variants:
                comparisons['both_minus_strict'][hum][fam] = {
                    'mean_bacc_delta': mean_of(run_metrics, 'balanced_accuracy', variant=cand) -
                                       mean_of(run_metrics, 'balanced_accuracy', variant=base),
                    'by_pack': {p: mean_of(run_metrics, 'balanced_accuracy', variant=cand, pack=p) -
                                mean_of(run_metrics, 'balanced_accuracy', variant=base, pack=p) for p in packs},
                    'by_direction': {d: mean_of(run_metrics, 'balanced_accuracy', variant=cand, direction=d) -
                                     mean_of(run_metrics, 'balanced_accuracy', variant=base, direction=d) for d in c.DIRECTIONS},
                    'paired': paired_delta(run_metrics, cand, base),
                }
    if 'AUG_ALL_E1_clean' in variants and 'AUG_E1_clean' in variants:
        comparisons['aug_all_minus_aug'] = {}
        for hum in ('E1', 'Vsweep'):
            a, b = f'AUG_ALL_{hum}_clean', f'AUG_{hum}_clean'
            if a in variants and b in variants:
                comparisons['aug_all_minus_aug'][hum] = {
                    'mean_bacc_delta': mean_of(run_metrics, 'balanced_accuracy', variant=a) -
                                       mean_of(run_metrics, 'balanced_accuracy', variant=b),
                    'by_pack': {p: mean_of(run_metrics, 'balanced_accuracy', variant=a, pack=p) -
                                mean_of(run_metrics, 'balanced_accuracy', variant=b, pack=p) for p in packs},
                    'paired': paired_delta(run_metrics, a, b),
                }

    # Equal-Pack means over P1-P3 and P4 clean-ExpA historical context.
    expa_summary_path = c.EXPA_DIR / 'summary.json'
    expa = json.loads(expa_summary_path.read_text(encoding='utf-8')) if expa_summary_path.is_file() else None
    p4_hist = {}
    if expa is not None:
        for v in c.ALL_VARIANTS:
            if v in expa.get('results', {}):
                r = expa['results'][v]
                p4_hist[v] = {
                    'mean_bacc': r['mean_bacc'], 'std_bacc': r['std_bacc'],
                    'mean_macro_f1': r['mean_macro_f1'], 'mean_accuracy': r['mean_accuracy'],
                    'by_direction': {d: r['by_direction'][d]['mean_bacc'] for d in ('A_to_B', 'B_to_A')},
                    'n_outer_runs': r['n_outer_runs'],
                    'source': 'artifacts/team4_expA/summary.json',
                }
    equal_pack = {}
    all_p123 = set(packs) == set(c.PACKS_P123)
    for v in variants:
        pm = pack_means(v)
        entry = {'reported_packs': list(packs), 'pack_means': pm,
                 'mean_over_reported_packs_bacc': statistics.mean(pm[p] for p in packs)}
        if all_p123:
            entry['p123_mean_bacc'] = entry['mean_over_reported_packs_bacc']
        if expa is not None and v in p4_hist:
            p4 = p4_hist[v]['mean_bacc']
            entry['p4_historical_mean_bacc'] = p4
            entry['reported_packs_p4_mean_bacc'] = statistics.mean([*(pm[p] for p in packs), p4])
            entry['reported_packs_vs_p4_delta'] = statistics.mean(pm[p] for p in packs) - p4
            if all_p123:
                entry['p123_p4_mean_bacc'] = entry['reported_packs_p4_mean_bacc']
                entry['p123_vs_p4_delta'] = entry['reported_packs_vs_p4_delta']
        equal_pack[v] = entry
    comparisons['equal_pack'] = equal_pack

    # Read-only historical M35 E1 (strict and plain both-sensor) reference.
    # M35 is the same clean-14 M22 fixed-30/3-seed/2-direction protocol on P1-P3;
    # it is historical context and is never rerun or merged into our per-run rows.
    def m35_stats(m35_variant: str) -> dict | None:
        pack_means_m35, rows_all = {}, []
        for p in c.PACKS_P123:
            path = c.M35_DIR / 'parts' / f'{p}__{m35_variant}.csv'
            if path.is_file():
                rows = c.read_csv(path)
                rows_all += rows
                pack_means_m35[p] = statistics.mean(float(r['balanced_accuracy']) for r in rows)
        if not rows_all:
            return None
        return {
            'm35_variant': m35_variant,
            'pack_means': pack_means_m35,
            'p123_mean_bacc': statistics.mean(pack_means_m35.values()),
            'overall_mean_bacc': statistics.mean(float(r['balanced_accuracy']) for r in rows_all),
            'mean_macro_f1': statistics.mean(float(r['macro_f1']) for r in rows_all),
            'n_runs': len(rows_all),
            'by_direction': {d: statistics.mean(float(r['balanced_accuracy']) for r in rows_all if r['direction'] == d)
                             for d in c.DIRECTIONS},
            'by_date': {dt: statistics.mean(float(r['balanced_accuracy']) for r in rows_all if r['test_date'] == dt)
                        for dt in sorted({r['test_date'] for r in rows_all})},
            'source': 'artifacts/team4_m35/parts/*.csv (read-only historical; verified in iteration 4)',
        }

    m35_ref = {}
    for name, m35_variant in (('STRICT_E1_clean', 'M22_strict_E1_M18'),
                              ('AUG_E1_clean', 'M22_both_sensor_E1_M18')):
        stats = m35_stats(m35_variant)
        if stats is not None:
            m35_ref[name] = stats
    comparisons['m35_historical_e1_reference'] = m35_ref

    # When E1 is taken from M35 history (lead-agreed M37 core scope: STRICT_Vsweep
    # trained here; E1 strict/both from M35; AUG/AUG_ALL V from transfer5), give
    # the strict E1-vs-V contrast explicitly and label the E1 provenance.
    if 'STRICT_E1_clean' not in variants and 'STRICT_Vsweep_clean' in variants and 'STRICT_E1_clean' in m35_ref:
        ref = m35_ref['STRICT_E1_clean']
        vpm = {p: mean_of(run_metrics, 'balanced_accuracy', variant='STRICT_Vsweep_clean', pack=p) for p in packs}
        e1pm = {p: ref['pack_means'][p] for p in packs if p in ref['pack_means']}
        common_packs = [p for p in packs if p in e1pm]
        v_dates = {r['test_date'] for r in run_metrics if r['variant'] == 'STRICT_Vsweep_clean'}
        ref_dates = set(ref['by_date'])
        common_dates = sorted(v_dates & ref_dates)
        strict_hist = {
            'note': 'M37 core scope: STRICT_Vsweep_clean trained here; STRICT_E1_clean is read-only historical from M35 (same clean-14 M22 fixed-30/3-seed/2-direction protocol). P4 clean ExpA is also historical. E1 and V strict runs are not mixed in one mean.',
            'reported_packs': list(packs),
            'vsweep_pack_means': vpm,
            'm35_e1_pack_means': e1pm,
            'delta_by_pack': {p: vpm[p] - e1pm[p] for p in common_packs},
            'delta_mean_over_reported_packs': statistics.mean(vpm[p] - e1pm[p] for p in common_packs),
            'delta_by_direction': {d: mean_of(run_metrics, 'balanced_accuracy', variant='STRICT_Vsweep_clean', direction=d)
                                   - ref['by_direction'][d] for d in c.DIRECTIONS},
            'delta_by_date': {dt: mean_of(run_metrics, 'balanced_accuracy', variant='STRICT_Vsweep_clean', test_date=dt)
                              - ref['by_date'][dt] for dt in common_dates},
            'p4_historical': {
                'E1_clean': p4_hist.get('STRICT_E1_clean', {}).get('mean_bacc'),
                'Vsweep_clean': p4_hist.get('STRICT_Vsweep_clean', {}).get('mean_bacc'),
                'vsweep_minus_e1': (p4_hist['STRICT_Vsweep_clean']['mean_bacc'] - p4_hist['STRICT_E1_clean']['mean_bacc'])
                                   if 'STRICT_E1_clean' in p4_hist and 'STRICT_Vsweep_clean' in p4_hist else None,
            },
        }
        comparisons['strict_vsweep_minus_historical_m35_e1'] = strict_hist

    # ---- E1 vs V-sweep prediction difference (bug guard) ----
    e1_vs_v = {}
    for fam in families:
        a, b = f'{fam}_Vsweep_clean', f'{fam}_E1_clean'
        n_runs_diff = 0
        n_pred_diff = 0
        n_pred_total = 0
        by_pack = {}
        for pack in packs:
            pruns, ppreds, ptotal = 0, 0, 0
            for date in c.DATES_EXPECTED[pack]:
                for direction in c.DIRECTIONS:
                    for seed in seeds:
                        ka = (pack, a, date, direction, seed)
                        kb = (pack, b, date, direction, seed)
                        pa, pb = predictions[ka], predictions[kb]
                        if pa['ids'] != pb['ids']:
                            raise SystemExit(f'E1/V test IDs differ: {ka}')
                        diffs = sum(1 for x, y in zip(pa['pred'], pb['pred']) if x != y)
                        if diffs:
                            pruns += 1
                        ppreds += diffs
                        ptotal += len(pa['pred'])
            by_pack[pack] = {'runs_differing': pruns, 'predictions_differing': ppreds,
                             'predictions_total': ptotal, 'n_runs': len(c.pack_runs(pack, seeds))}
            n_runs_diff += pruns
            n_pred_diff += ppreds
            n_pred_total += ptotal
        e1_vs_v[fam] = {'runs_differing': n_runs_diff, 'predictions_differing': n_pred_diff,
                        'predictions_total': n_pred_total, 'by_pack': by_pack}
    comparisons['e1_vs_vsweep_predictions'] = e1_vs_v

    # Historic E1 (M35) vs our V-sweep predictions: confirms the two tables lead to
    # different predictions on the same folds (not an identical-table rerun).
    if 'STRICT_Vsweep_clean' in variants and 'STRICT_E1_clean' not in variants:
        h_runs = h_preds = h_total = 0
        h_by_pack = {}
        for pack in packs:
            pruns = ppreds = ptotal = 0
            for date in c.DATES_EXPECTED[pack]:
                for direction in c.DIRECTIONS:
                    for seed in seeds:
                        key = (pack, 'STRICT_Vsweep_clean', date, direction, seed)
                        m35_path = (c.M35_DIR / 'predictions' /
                                    f'{pack}__M22_strict_E1_M18__{direction}__{date}__seed{seed}.csv')
                        if not m35_path.is_file():
                            raise SystemExit(f'M35 strict E1 prediction missing for comparison: {m35_path}')
                        m35_rows = c.read_csv(m35_path)
                        m35_ids = [r['sample_id'] for r in m35_rows]
                        if m35_ids != predictions[key]['ids']:
                            raise SystemExit(f'M35 strict E1 test IDs differ from our V run: {m35_path}')
                        e1_pred = [class_orders[pack].index(r['predicted_label']) for r in m35_rows]
                        diffs = sum(1 for a, b in zip(e1_pred, predictions[key]['pred']) if a != b)
                        if diffs:
                            pruns += 1
                        ppreds += diffs
                        ptotal += len(e1_pred)
            h_by_pack[pack] = {'runs_differing': pruns, 'predictions_differing': ppreds,
                               'predictions_total': ptotal, 'n_runs': len(c.pack_runs(pack, seeds))}
            h_runs += pruns
            h_preds += ppreds
            h_total += ptotal
        comparisons['strict_e1_vs_vsweep_predictions_historical'] = {
            'e1_source': 'artifacts/team4_m35/predictions/*M22_strict_E1_M18* (read-only historical)',
            'runs_differing': h_runs, 'predictions_differing': h_preds,
            'predictions_total': h_total, 'by_pack': h_by_pack,
        }

    # ---- Confusions payload ----
    pooled: dict[str, dict] = {}
    for variant in variants:
        sub = filter_rows(run_metrics, variant=variant)
        cm_overall, cm_dirs, cm_dates, cm_packs = empty_cm(), {d: empty_cm() for d in c.DIRECTIONS}, {}, {}
        cm_pack_dir = {p: {d: empty_cm() for d in c.DIRECTIONS} for p in packs}
        for entry in confusions_runs:
            if entry['variant'] != variant:
                continue
            add_cm(cm_overall, entry['confusion_matrix'])
            add_cm(cm_dirs[entry['direction']], entry['confusion_matrix'])
            add_cm(cm_dates.setdefault(entry['test_date'], empty_cm()), entry['confusion_matrix'])
            add_cm(cm_packs.setdefault(entry['pack'], empty_cm()), entry['confusion_matrix'])
            add_cm(cm_pack_dir[entry['pack']][entry['direction']], entry['confusion_matrix'])
        pooled[variant] = {
            'overall': cm_overall,
            'by_direction': cm_dirs,
            'by_date': {k: cm_dates[k] for k in sorted(cm_dates)},
            'by_pack': {p: cm_packs[p] for p in packs},
            'by_pack_direction': cm_pack_dir,
            'labels_by_pack': {p: list(class_orders[p]) for p in packs},
            'semantic_order': SHORT,
        }
    confusions_payload = {
        'experiment': 'TEAM5_M37_CLEAN14_E1_VSWEEP_P123',
        'semantic_order': SHORT,
        'labels_by_pack': {p: list(class_orders[p]) for p in packs},
        'runs': confusions_runs,
        'pooled': pooled,
    }

    # ---- dates.csv / predictions manifest ----
    dates_rows = []
    for pack in packs:
        for date in c.DATES_EXPECTED[pack]:
            n_test = pack_n_test[(pack, date)]
            n_tr = c.COHORT_EXPECTED[pack] - n_test
            dates_rows.append({'pack': pack, 'test_date': date, 'n_test': n_test,
                               'cohort_n': c.COHORT_EXPECTED[pack],
                               'n_train_per_sensor': n_tr, 'n_train_strict': n_tr, 'n_train_both': 2 * n_tr})
    pred_manifest_rows = []
    manifest_lines = []
    for pack, variant, date, direction, seed, relpath, sha, nrows in sorted(
            prediction_files, key=lambda x: (c.PACKS_P123.index(x[0]), c.ALL_VARIANTS.index(x[1]),
                                             x[2], c.DIRECTIONS.index(x[3]), x[4])):
        pred_manifest_rows.append({'pack': pack, 'variant': variant, 'test_date': date,
                                   'direction': direction, 'seed': seed, 'file': relpath,
                                   'sha256': sha, 'rows': nrows})
        manifest_lines.append(f'{relpath} {sha}\n')
    predictions_manifest_sha256 = c.sha256_text(''.join(manifest_lines))
    if len(pred_manifest_rows) != len(variants) * expected_runs_per_variant:
        raise SystemExit('prediction file count mismatch')

    # ---- Write tables ----
    out.mkdir(parents=True, exist_ok=True)
    targets = ['metrics.csv', 'per_class_metrics.csv', 'confusions.json', 'dates.csv',
               'predictions_sha256.csv', 'summary.json']
    if not args.overwrite:
        existing = [name for name in targets if (out / name).exists()]
        if existing:
            raise SystemExit(f'REFUSE: outputs exist (no overwrite; use --overwrite): {existing}')

    metric_fields = ['pack', 'variant', 'family', 'protocol', 'humidity', 'test_date', 'direction',
                     'seed', 'refit_epochs', 'epoch_selection', 'batch_size', 'cohort_n', 'n_train',
                     'n_test', 'n_train_per_sensor', 'sensor_mass_opposite_frac',
                     'balanced_accuracy', 'macro_f1', 'accuracy']
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=metric_fields)
    w.writeheader()
    w.writerows(run_metrics)
    c.atomic_write(out / 'metrics.csv', buf.getvalue())

    pc_fields = ['pack', 'variant', 'family', 'protocol', 'humidity', 'test_date', 'direction', 'seed',
                 'class_label', 'class_short', 'precision', 'recall', 'f1', 'support']
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=pc_fields)
    w.writeheader()
    w.writerows(per_class_rows)
    c.atomic_write(out / 'per_class_metrics.csv', buf.getvalue())

    c.atomic_write(out / 'confusions.json', json.dumps(confusions_payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=['pack', 'test_date', 'n_test', 'cohort_n',
                                        'n_train_per_sensor', 'n_train_strict', 'n_train_both'])
    w.writeheader()
    w.writerows(dates_rows)
    c.atomic_write(out / 'dates.csv', buf.getvalue())

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=['pack', 'variant', 'test_date', 'direction', 'seed',
                                        'file', 'sha256', 'rows'])
    w.writeheader()
    w.writerows(pred_manifest_rows)
    c.atomic_write(out / 'predictions_sha256.csv', buf.getvalue())

    # ---- Summary ----
    summary = {
        'experiment': 'TEAM5_M37_CLEAN14_E1_VSWEEP_P123',
        'title': 'M37: clean M18 14-feature E1 vs V-sweep, M22, P1-P3, strict vs both-sensor (AUG/AUG_ALL)',
        'created_utc': c.utc_now(),
        'scope': 'Source-only; PT-005 paired cohorts P1/P2/P3; no Target; Q40_UNVERIFIED; not competition-eligible.',
        'status': 'predeclared fixed-30 core run; all variants reported in full; no variant selected on held-out dates.',
        'cohorts': {
            'packs': list(packs),
            'cohort_n': {p: c.COHORT_EXPECTED[p] for p in packs},
            'dates': {p: list(c.DATES_EXPECTED[p]) for p in packs},
            'n_test_by_date': {p: {d['test_date']: d['n_test'] for d in pack_dates[p]} for p in packs},
            'n_train_per_sensor_by_date': {p: {d['test_date']: c.COHORT_EXPECTED[p] - d['n_test'] for d in pack_dates[p]} for p in packs},
            'note': 'P3 uses the confirmed local 1,025 paired-ID working cohort (not the unresolved official 1,024-pair core). P2 manifest has 415 primary-eligible rows; the audited PT-005 cache/NPZ intersection gives the 411 paired cohort.',
        },
        'profile': {
            'folds': 'M24 date LODO within each Pack (held-out date excluded from both sensor sides)',
            'seeds': list(seeds), 'fixed_epochs': args.fixed_epochs, 'batch_size': 128,
            'epoch_selection': 'predeclared fixed 30 epochs; no inner selection; no early stopping',
            'directions': list(c.DIRECTIONS), 'outer_runs_per_variant': expected_runs_per_variant,
            'n_seeds': len(seeds),
            'model': 'M22 residual-humidity-gate MLP, humidity_dim=14 (M18 HUMIDITY_FEATURES order), alpha=0.5, lr=1e-3, wd=1e-4, dropout=0.2',
            'loss': 'sqrt Pack-by-class balanced cross-entropy (M22_ALPHA=0.5)',
            'no_outer_test_tuning': 'All variants predeclared and reported in full; no variant selected on held-out dates.',
            'target': 'no Target raw/features/labels/cache/inference/calibration/adaptation accessed',
        },
        'variant_definitions': {v: {**c.VARIANTS[v],
                                    'definition': c.STRICT_LABEL if c.VARIANTS[v]['protocol'] == 'STRICT' else c.NONSTRICT_LABEL}
                                for v in variants},
        'humidity_inputs': {
            'E1_clean': {'path': str(c.CLEAN_E1.relative_to(c.ROOT)), 'sha256': c.sha256_file(c.CLEAN_E1),
                         'rows': c.load_clean_humidity(c.CLEAN_E1, packs, 'E1_clean')['flags']['rows'],
                         'mapping': 'direct_clean_14_csv; columns h_delta..h_available in M18 order'},
            'Vsweep_clean': {'path': str(c.CLEAN_VS.relative_to(c.ROOT)), 'sha256': c.sha256_file(c.CLEAN_VS),
                             'rows': c.load_clean_humidity(c.CLEAN_VS, packs, 'Vsweep_clean')['flags']['rows'],
                             'mapping': 'direct_clean_14_csv; columns h_delta..h_available in M18 order'},
            'note': 'Both clean tables are 14-feature M18-order vectors fed to the identical 14-dim M22 humidity encoder; no fallback, no padding. E1 and V-sweep differ in raw-row selection (see humidity_clean_summary.json / reports/team4_data).',
            'is_fallback': False,
        },
        'results': results,
        'comparisons': comparisons,
        'p4_historical_clean_expa': {
            'source': 'artifacts/team4_expA/summary.json (read-only; not rerun in M37)',
            'summary_sha256': c.sha256_file(expa_summary_path) if expa is not None else None,
            'created_utc': expa.get('created_utc') if expa is not None else None,
            'results': p4_hist,
            'note': 'P4 clean-14 ExpA uses the same M22/fixed-30/3-seed/2-direction clean humidity protocol; P4 pack-specific CSV subsets are exact subsets of the full clean CSVs. P4 is historical context only and is not pooled with P1-P3 per-run statistics.',
        },
        'hashes': {
            'common_sha256': c.sha256_file(ROOT / 'scripts/team5_m37_common.py'),
            'runner_sha256': c.sha256_file(ROOT / 'scripts/team5_m37_runner.py'),
            'finalizer_sha256': c.sha256_file(Path(__file__).resolve()),
            'm22_module_sha256': c.sha256_file(c.M22_MODULE),
            'm18_module_sha256': c.sha256_file(c.M18_MODULE),
            'normalization_module_sha256': c.sha256_file(c.NORM_MODULE),
            'e1_clean_sha256': c.sha256_file(c.CLEAN_E1),
            'vsweep_clean_sha256': c.sha256_file(c.CLEAN_VS),
            'pt005_cache_manifest_sha256': c.sha256_file(c.PT005_CACHE / 'run_manifest.json'),
            'pt005_integrity_audit_sha256': c.sha256_file(c.PT005_AUDIT),
            'measurement_manifest_sha256': c.sha256_file(c.MEASUREMENT_MANIFEST),
            'protocol_sha256': c.sha256_file(c.PROTOCOL),
            'p4_expA_summary_sha256': c.sha256_file(expa_summary_path) if expa is not None else None,
            'm35_parts_sha256': {p.name: c.sha256_file(p) for p in sorted((c.M35_DIR / 'parts').glob('*.csv'))},
            'parts_sha256': {f'{pack}__{variant}.csv': c.sha256_file(out / 'parts' / c.part_filename(pack, variant))
                             for pack in packs for variant in variants},
            'predictions_manifest_sha256': predictions_manifest_sha256,
            'predictions_manifest_note': 'sha256 over sorted lines "<relative file> <sha256>\\n" (see predictions_sha256.csv)',
        },
        'files': {
            'predictions': 'predictions/<pack>__<variant>__<direction>__<test_date>__seed<seed>.csv',
            'metrics': 'metrics.csv', 'per_class': 'per_class_metrics.csv',
            'confusions': 'confusions.json', 'dates': 'dates.csv',
            'prediction_hashes': 'predictions_sha256.csv', 'parts': 'parts/<pack>__<variant>.csv',
            'logs': 'logs/',
        },
        'verification': {
            'all_parts_recomputed_exact': True,
            'n_outer_runs_total': len(run_metrics),
            'n_prediction_files': len(pred_manifest_rows),
            'n_prediction_rows': sum(int(r['rows']) for r in pred_manifest_rows),
            'recompute_tolerance': METRIC_TOL,
            'note': 'Finalizer recomputed every run metric from prediction CSVs and required exact agreement with runner parts; independent audit is scripts/team5_m37_audit.py -> artifacts/team5_m37/audit/.',
        },
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'environment': {**c.environment(), 'execution': {'parallel_pack_processes': len(packs),
                                                         'threads_per_process': args.threads_per_process,
                                                         'note': 'runner was invoked one process per Pack with --threads 6'}},
        'limitations': [
            'Q40_UNVERIFIED legacy PT-005/V-sweep humidity and features; research only; not competition-eligible; no Target access.',
            'STRICT is zero-shot-compatible; AUG and AUG_ALL are NON-STRICT (opposite-sensor labelled Source data in fit) and must not be reported as zero-shot/calibration.',
            'P4 historical results come from artifacts/team4_expA and were not rerun; only P1-P3 are M37 runs.',
            'P3 is the local 1,025-ID cohort; official-core membership (1,024) is unresolved.',
            'Clean E1 vs V-sweep differ in raw-row selection as well as values, so this is a humidity-definition comparison, not a same-rows feature swap.',
            'M24 date LODO has 2-4 dates per Pack; per-date swings are high variance; no date-cluster CI computed here.',
            'No checkpoints saved; predictions/confusions/per-class/dates/hashes retained for verification.',
        ],
        'argv': sys.argv,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
    }
    c.atomic_write(out / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({
        'stage': 'complete', 'out': str(out), 'variants': variants,
        'n_runs': len(run_metrics),
        'means': {v: round(results[v]['mean_bacc'], 6) for v in variants},
        'vsweep_minus_e1': {f: round(comparisons['vsweep_minus_e1'][f]['mean_bacc_delta'], 6) for f in families},
        'elapsed': summary['elapsed_seconds'],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
