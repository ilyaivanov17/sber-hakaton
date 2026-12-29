"""Team3 M31 finalize — validity labels after the V-sweep humidity-adapter correction.

Direction (Data Scientist / lead, 2026-12-29): the 14-dim v_h_* adapter fed to the
M22 14-dim humidity branch does NOT match the M18 HUMIDITY_FEATURES semantic order
(medians/counts placed in pre/post-air and within-analyte/air-std slots). Therefore
all M22 V-sweep results in M30/M31 are INVALID and are withheld from formal claims.
M13 uses no humidity and is unaffected.

This script keeps the full M31 results table for transparency, marks M22 V-sweep
cells invalid/withheld, and writes a `formal_*` block restricted to M13, preferring
`repeated_inner_outerfold` (strictly leakage-free: inner epochs pooled within each
outer TRAIN fold across seeds x inner dates) as the repeated-inner rule for formal
claims. All input artifacts are read-only; writes only at artifacts/team3_m31/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_ART = ROOT / 'artifacts/team3_m31'
PACKS = ('Pack_1', 'Pack_2')
POLICIES = ('fixed30', 'm24_selected', 'repeated_inner_pooled', 'repeated_inner_outerfold')
M27_DIRS = {'Pack_1': ROOT / 'artifacts/team2_m27/m22m13_pt005_pack1', 'Pack_2': ROOT / 'artifacts/team2_m27/m22m13_pt005_pack2'}
M30 = ROOT / 'artifacts/team3_m30'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    root = ROOT_ART
    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    metrics = read_csv(root / 'metrics.csv')
    for r in metrics:
        r['balanced_accuracy'] = float(r['balanced_accuracy'])
        r['refit_epochs'] = int(float(r['refit_epochs']))
        r['seed'] = int(float(r['seed']))

    validity = {
        'M22_vsweep_14dim_adapter': {
            'valid': False,
            'status': 'INVALID_WITHHELD',
            'reason': (
                '14-dim v_h_* adapter is not the M18 HUMIDITY_FEATURES schema: v_h_analyte_median/v_h_purge_median/'
                'v_h_air_median and count fields were placed in the pre/post-air and within-analyte/air-std slots of '
                'the M22 14-dim humidity branch. M22 V-sweep results from M30/M31 are therefore invalid and withheld '
                'from formal claims (Data Scientist + lead direction, 2026-12-29).'
            ),
            'cells_withheld': [f'{p}|M22|{pol}' for p in PACKS for pol in POLICIES],
        },
        'M13': {
            'valid': True,
            'reason': 'M13 uses no humidity; unaffected by the M22 humidity-adapter issue.',
        },
        'formal_claims_use': 'M13 only, Pack_1 and Pack_2, V-sweep humidity source irrelevant for M13',
        'preferred_repeated_inner_rule': 'repeated_inner_outerfold',
        'preferred_rule_reason': (
            'Strictly leakage-free: pools inner best epochs only within each outer TRAIN fold across seeds x inner '
            'dates (inner validation never equals outer TEST); repeated_inner_pooled pools across outer folds and '
            'therefore has a disclosed cross-fold dependence.'
        ),
    }

    # Formal (valid) M13 results per Pack x policy.
    formal_results = {}
    for pack in PACKS:
        for pol in POLICIES:
            sub = [r for r in metrics if r['pack'] == pack and r['candidate'] == 'M13' and r['policy'] == pol]
            if not sub:
                continue
            formal_results[f'{pack}|M13|{pol}'] = {
                'n_outer_runs': len(sub),
                'mean_bacc': statistics.mean(r['balanced_accuracy'] for r in sub),
                'std_bacc': statistics.pstdev([r['balanced_accuracy'] for r in sub]),
                'by_direction': {d: statistics.mean(r['balanced_accuracy'] for r in sub if r['direction'] == d)
                                 for d in ('A_to_B', 'B_to_A')},
                'by_date': {dt: statistics.mean(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)
                            for dt in sorted({r['test_date'] for r in sub})},
                'mean_refit_epochs': statistics.mean(r['refit_epochs'] for r in sub),
                'min_refit_epochs': min(r['refit_epochs'] for r in sub),
                'max_refit_epochs': max(r['refit_epochs'] for r in sub),
            }
    formal_comparisons = {}
    for pack in PACKS:
        base = f'{pack}|M13|'
        if f'{base}fixed30' not in formal_results:
            continue
        for pol in POLICIES:
            if f'{base}{pol}' in formal_results:
                formal_comparisons[f'{pack}|M13|{pol}_minus_fixed30'] = (
                    formal_results[f'{base}{pol}']['mean_bacc'] - formal_results[f'{base}fixed30']['mean_bacc'])
        formal_comparisons[f'{pack}|M13|repeated_inner_outerfold_minus_m24_selected'] = (
            formal_results[f'{base}repeated_inner_outerfold']['mean_bacc'] - formal_results[f'{base}m24_selected']['mean_bacc'])
        formal_comparisons[f'{pack}|M13|repeated_inner_outerfold_minus_repeated_inner_pooled'] = (
            formal_results[f'{base}repeated_inner_outerfold']['mean_bacc'] - formal_results[f'{base}repeated_inner_pooled']['mean_bacc'])
        formal_comparisons[f'{pack}|M13|m24_selected_minus_fixed30'] = (
            formal_results[f'{base}m24_selected']['mean_bacc'] - formal_results[f'{base}fixed30']['mean_bacc'])

    # Epoch evidence for the valid candidate.
    epoch_ev = {}
    for pack in PACKS:
        e = summary['epoch_policy_by_run'][f'{pack}|M13']
        epoch_ev[f'{pack}|M13'] = {
            'inner_fits': e['pooled_epochs']['n_inner_epochs'],
            'inner_best_epochs': e['pooled_epochs']['inner_best_epochs'],
            'pooled_lower_median_epoch': e['pooled_epochs']['value'],
            'outerfold_epochs_by_fold': e['outerfold_epochs_by_fold'],
            'm24_refit_epochs_by_outer': e['m24_refit_epochs_by_outer'],
            'mean_m24_refit_epochs': statistics.mean(e['m24_refit_epochs_by_outer'].values()),
            'fixed30': 30,
        }

    # Validity checks / cross-evidence for the report.
    cross = {}
    for pack, d in M27_DIRS.items():
        if (d / 'summary.json').is_file():
            s = json.loads((d / 'summary.json').read_text(encoding='utf-8-sig'))
            cross[f'{pack}|M27_rawH4_M13_selected'] = s['results']['M13']['mean_bacc']
            cross[f'{pack}|M27_rawH4_M22_selected_context_only'] = s['results']['M22']['mean_bacc']
    for pack in PACKS:
        s = json.loads((M30 / pack.lower() / 'summary.json').read_text(encoding='utf-8-sig')) if (M30 / pack.lower() / 'summary.json').is_file() else None
        if s and 'M13_strict' in s.get('results', {}):
            cross[f'{pack}|M30_M13_strict_fixed30'] = s['results']['M13_strict']['mean_bacc']
            cross[f'{pack}|M30_M22_strict_fixed30_invalid_adapter'] = s['results']['M22_strict']['mean_bacc']
    cross['P1_M13_m24_selected_matches_M27_rawH4_selected'] = (
        abs(formal_results['Pack_1|M13|m24_selected']['mean_bacc'] - cross.get('Pack_1|M27_rawH4_M13_selected', float('nan'))) <= 1e-9)
    cross['P2_M13_fixed30_matches_M30_M13_strict'] = (
        abs(formal_results['Pack_2|M13|fixed30']['mean_bacc'] - cross.get('Pack_2|M30_M13_strict_fixed30', float('nan'))) <= 1e-9)
    cross['P2_M22_fixed30_matches_M30_M22_strict_invalid_adapter'] = (
        abs(summary['results']['Pack_2|M22|fixed30']['mean_bacc'] - cross.get('Pack_2|M30_M22_strict_fixed30_invalid_adapter', float('nan'))) <= 1e-9)

    # Formal GO/freeze summary (no outer-TEST selection).
    formal = {
        'valid_candidate': 'M13',
        'pack1_cohort_n': 793,
        'pack2_cohort_n': 411,
        'folds': 'M24 leave-one-Source-date-out; seeds 42/43/44; A->B and B->A',
        'results': formal_results,
        'comparisons': formal_comparisons,
        'epoch_evidence': epoch_ev,
        'formal_repeated_inner_rule': 'repeated_inner_outerfold',
        'formal_numbers_by_direction': {
            k: v['by_direction'] for k, v in formal_results.items()
        },
        'no_outer_test_selection': True,
        'note': (
            'P2 has one date per outer TRAIN: no inner LODO fold exists, so m24_selected / repeated_inner_* all fall '
            'back to 30 epochs and are the same refit as fixed30. P2 M13 .262245 is therefore the fixed-30 fallback '
            'for every policy (not evidence for/against repeated-inner).'
        ),
    }

    summary['validity'] = validity
    summary['formal_results_M13'] = formal_results
    summary['formal_comparisons_M13'] = formal_comparisons
    summary['formal_epoch_evidence'] = epoch_ev
    summary['cross_evidence'] = cross
    summary['formal_go_summary'] = formal
    summary['withheld_results_M22'] = {
        'status': 'INVALID_WITHHELD_NOT_FOR_FORMAL_CLAIMS',
        'cells': {f'{p}|M22|{pol}': summary['results'][f'{p}|M22|{pol}'] for p in PACKS for pol in POLICIES},
        'note': 'M22 V-sweep numbers are kept only to document the invalid adapter run; do not cite as valid M22 results.',
    }
    summary['finalized_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    summary['provenance'] = {
        'combine_note': (
            'A numeric-casting and hash-path bug in the --combine branch was fixed after the four runs completed; '
            'the run logic, predeclared policies, folds, epochs and predictions were not changed. Each run summary '
            'records the runner hash at run time; the combined summary records the current runner hash.'
        ),
        'runner_sha256_current': sha256_file(ROOT / 'scripts/team3_m31_epoch_policy.py'),
        'finalize_script_sha256': sha256_file(Path(__file__).resolve()),
        'audit_script_sha256': sha256_file(ROOT / 'scripts/team3_m31_audit.py'),
    }
    # collect run-time runner hashes from run dirs
    run_hashes = {}
    for name in ('p1_m22', 'p1_m13', 'p2_m22', 'p2_m13'):
        p = root / 'runs' / name / 'summary.json'
        if p.is_file():
            rs = json.loads(p.read_text(encoding='utf-8'))
            run_hashes[f"{rs['pack']}|{rs['candidate']}"] = rs['hashes']['runner_sha256']
    summary['provenance']['run_summary_runner_hashes'] = run_hashes

    (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (root / 'validity.json').write_text(json.dumps({'validity': validity, 'formal_go_summary': formal, 'cross_evidence': cross},
                                                    ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({
        'status': 'finalized',
        'valid_M13': {k: round(v['mean_bacc'], 6) for k, v in formal_results.items()},
        'M13_by_direction': {k: {d: round(x, 6) for d, x in v['by_direction'].items()} for k, v in formal_results.items()},
        'comparisons': {k: round(v, 6) for k, v in formal_comparisons.items()},
        'epoch_evidence': {
            'P1_pooled': epoch_ev['Pack_1|M13']['pooled_lower_median_epoch'],
            'P1_outerfold': epoch_ev['Pack_1|M13']['outerfold_epochs_by_fold'],
            'P1_m24_mean': round(epoch_ev['Pack_1|M13']['mean_m24_refit_epochs'], 3),
            'P2': {k: epoch_ev['Pack_2|M13'][k] for k in ('inner_fits', 'pooled_lower_median_epoch')},
        },
        'cross_evidence': {k: (round(v, 6) if isinstance(v, float) else v) for k, v in cross.items()},
        'withheld_M22': {k: round(v['mean_bacc'], 6) for k, v in summary['withheld_results_M22']['cells'].items()},
    }, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
