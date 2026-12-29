"""M30 finalizer: mark M22 V-sweep results INVALID_WITHHELD and build valid M13 top-level summary."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/team3_m30'
PACKS = ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4')
M22_WITHHELD = ('M22_strict', 'M22_both_sensor_aug')
M13_VALID = ('M13_strict', 'M13_both_sensor_aug')
BUG = {
    'summary': 'M22 V-sweep humidity adapter used V_H_FEATURES in the wrong order relative to M18 HUMIDITY_FEATURES.',
    'wrong_adapter': ['v_h_delta', 'v_h_air_baseline', 'v_h_analyte_median', 'v_h_purge_median', 'v_h_air_median',
                      'v_h_purge_coverage', 'v_h_analyte_coverage', 'v_h_air_coverage', 'v_h_overall_coverage',
                      'v_h_reliability', 'v_h_available', 'v_h_purge_count', 'v_h_analyte_count', 'v_h_air_count'],
    'm18_order': ['h_delta', 'h_air_baseline', 'h_analyte', 'h_pre_air', 'h_post_air', 'h_pre_post_diff',
                  'h_within_analyte_std', 'h_within_air_std', 'h_purge_coverage', 'h_analyte_coverage',
                  'h_air_coverage', 'h_overall_coverage', 'h_reliability', 'h_available'],
    'effect': 'dims 5-13 are shifted: V-sweep coverage/reliability/counts occupy positions where M18 expects pre_post_diff/within-std/coverage; M22 humidity MLP validates only length 14, so runs are internally consistent but are NOT M18-schema V-sweep humidity evidence.',
    'code_locations': ['scripts/team3_m30_both_sensor.py V_H_FEATURES', 'src/torch_native/m18_humidity.py:18-20 HUMIDITY_FEATURES', 'src/torch_native/m22_pack_class_balanced_loss.py train_m22 (length check only)'],
    'unaffected': 'M13_strict and M13_both_sensor_aug use no humidity; their results are valid.',
    'action': 'M22 V-sweep results are withheld and must not be cited. M22 references below use M18/E1-schema humidity (M28/M29/E1 artifacts).',
    'possible_fix': 'Map v_h_* to M18 order (v_h_delta, v_h_air_baseline, v_h_analyte_median, v_h_purge_median, v_h_air_median, purge-air diff, within-analyte/air std (unavailable in v-sweep report; would need raw recompute), coverages, reliability, available) or rerun M22 with E1/M24 M18-schema humidity.',
}
REFERENCE = {
    'Pack_4': {
        'M29_E1_M22_both_sensor_aug_E1_humidity': 0.593165,
        'M28_P4_M22_fixed30_E1_humidity': 0.311973,
        'M28_P4_M13_fixed30_E1_humidity': 0.272065,
        'M29_P4_M22_measurement_norm_E1_humidity': 0.313219,
    },
    'Pack_3': {
        'M28_P3_M22_fixed30_M18_humidity_1024': 0.365277,
        'M28_P3_M13_fixed30_1024': 0.287107,
    },
    'Pack_1': {'M24_PT004_M22_selected_793': 0.316464, 'M24_PT004_M13_selected_793': 0.300212},
    'Pack_2': {'M24_PT004_M22_selected_415': 0.272044, 'M24_PT004_M13_selected_415': 0.267392},
}


def main() -> int:
    packs = {}
    hashes = {}
    elapsed = {}
    for index, pack in enumerate(PACKS, start=1):
        path = OUT / f'pack_{index}' / 'summary.json'
        if not path.is_file():
            raise SystemExit(f'missing pack summary: {path}')
        s = json.loads(path.read_text(encoding='utf-8'))
        present = list(s.get('variants') or s['results'].keys())
        withheld = [v for v in M22_WITHHELD if v in present]
        valid = [v for v in M13_VALID if v in present]
        s['variants'] = present
        s['validity'] = {
            'valid_variants': valid,
            'withheld_variants': withheld,
            'm13_variants': 'VALID (no humidity; unaffected by adapter bug)',
            'm22_v_sweep_variants': 'INVALID_WITHHELD (V-sweep adapter order != M18 HUMIDITY_FEATURES; dims 5-13 shifted); do not cite',
            'bug': BUG,
        }
        path.write_text(json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        packs[pack] = {
            'variants_run': present, 'valid_variants': valid, 'withheld_variants': withheld,
            'cohort': s['cohort'], 'valid_results': {v: s['results'][v] for v in valid},
            'withheld_results': {v: s['results'][v] for v in withheld},
            'comparisons_valid': {k: v for k, v in s['comparisons'].items() if 'M22' not in k},
            'reference': s.get('reference', {}),
            'summary_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        hashes.update({f'{pack}:{k}': v for k, v in s['hashes'].items()})
        elapsed[pack] = s['elapsed_seconds']
    # Equal-Pack M13 summaries across Packs that completed both M13 variants.
    agg = {}
    for variant in M13_VALID:
        vals = [packs[p]['valid_results'][variant]['mean_bacc'] for p in PACKS
                if variant in packs[p]['valid_results']]
        if vals:
            agg[variant] = {'n_packs': len(vals), 'equal_pack_mean_bacc': sum(vals) / len(vals), 'by_pack': {
                p: packs[p]['valid_results'][variant]['mean_bacc'] for p in PACKS if variant in packs[p]['valid_results']}}
    deltas = {p: packs[p]['comparisons_valid'].get('M13_aug_minus_strict') for p in PACKS}
    combined = {
        'experiment': 'TEAM3_M30_BOTH_SENSOR_AUGMENTATION_VALID_M13_ONLY',
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'status': 'M13 VALID; M22 V-SWEEP INVALID_WITHHELD',
        'validity_correction': BUG,
        'protocols': {
            'strict_single_sensor': 'M13_strict: fit on source sensor only; zero-shot-compatible; no humidity',
            'non_strict_both_sensor_augmentation': 'M13_both_sensor_aug: fit on both sensor sides of labelled Source dates; held-out test date excluded; NOT strict zero-shot; report separately; no humidity',
        },
        'feature_source': 'PT-005 paired V-cycle Source cache',
        'budget': {'epochs': 30, 'batch_size': 128, 'seeds': [42, 43, 44], 'fixed': True},
        'packs': list(PACKS),
        'valid_m13': {p: packs[p]['valid_results'] for p in PACKS},
        'valid_m13_comparisons': {
            'M13_aug_minus_strict_by_pack': deltas,
            'm13_strict_equal_pack_mean': agg.get('M13_strict'),
            'm13_both_sensor_aug_equal_pack_mean': agg.get('M13_both_sensor_aug'),
        },
        'invalid_withheld_m22_v_sweep': {p: packs[p]['withheld_results'] for p in PACKS if packs[p]['withheld_results']},
        'references_m22_m18_schema_humidity': REFERENCE,
        'target_data_used': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'hashes': hashes,
        'elapsed_seconds_by_pack': elapsed,
        'notes': [
            'Only M13_strict / M13_both_sensor_aug are valid M30 evidence.',
            'M22 V-sweep numbers are retained only for audit/withholding; do not cite them as V-sweep-M18 evidence.',
            'P4 M13_strict .272065 equals M28 P4 M13 fixed-30 .272065 exactly (harness parity check).',
            'M29 E1 .5932 and M28 .311973 are M22 with M18/E1-schema humidity; they are the valid M22 P4 references.',
            'No Target access; no checkpoints saved.',
        ],
    }
    out = OUT / 'summary.json'
    if out.exists():
        raise SystemExit(f'REFUSE: aggregate exists: {out}')
    out.write_text(json.dumps(combined, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'stage': 'finalized', 'out': str(out),
                      'valid_m13': {p: {k: round(v['mean_bacc'], 6) for k, v in packs[p]['valid_results'].items()} for p in PACKS},
                      'deltas': {p: (round(v, 6) if v is not None else None) for p, v in deltas.items()},
                      'agg': {k: round(v['equal_pack_mean_bacc'], 6) for k, v in agg.items()},
                      'withheld_m22': {p: {k: round(v['mean_bacc'], 6) for k, v in packs[p]['withheld_results'].items()} for p in PACKS if packs[p]['withheld_results']}}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
