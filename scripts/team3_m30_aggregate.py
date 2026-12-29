"""Aggregate Team3 M30 per-Pack summaries into artifacts/team3_m30/summary.json."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_OUT = ROOT / 'artifacts/team3_m30'
PACKS = ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4')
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
}


def main() -> int:
    packs = {}
    hashes = {}
    elapsed = {}
    for index, pack in enumerate(PACKS, start=1):
        path = ROOT_OUT / f'pack_{index}' / 'summary.json'
        if not path.is_file():
            raise SystemExit(f'missing pack summary: {path}')
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('pack') != pack:
            raise SystemExit(f'pack mismatch in {path}: {payload.get("pack")}')
        packs[pack] = {
            'cohort': payload['cohort'],
            'results': payload['results'],
            'comparisons': payload['comparisons'],
            'reference': payload.get('reference', {}),
            'summary_sha256': __import__('hashlib').sha256(path.read_bytes()).hexdigest(),
        }
        hashes.update({f'{pack}:{k}': v for k, v in payload['hashes'].items()})
        elapsed[pack] = payload['elapsed_seconds']
    combined = {
        'experiment': 'TEAM3_M30_BOTH_SENSOR_AUGMENTATION_ALL_PACKS',
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'packs': list(PACKS),
        'protocols': {
            'strict_single_sensor': 'M13_strict, M22_strict: fit on the source sensor only; zero-shot-compatible',
            'non_strict_both_sensor_augmentation': 'M13_both_sensor_aug, M22_both_sensor_aug: opposite-sensor labelled Source dates used in fit; NOT strict zero-shot; report separately',
        },
        'feature_source': 'PT-005 paired V-cycle Source cache',
        'humidity_source': 'reports/team2_data/v_sweep_humidity_features.csv (v_h_* 14-dim adapter)',
        'budget': {'epochs': 30, 'batch_size': 128, 'seeds': [42, 43, 44], 'fixed': True},
        'target_data_used': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'packs_detail': packs,
        'reference': REFERENCE,
        'hashes': hashes,
        'elapsed_seconds_by_pack': elapsed,
        'limitations': [
            'Q40_UNVERIFIED legacy PT-005 + V-sweep humidity research; not competition-eligible.',
            'Both-sensor augmentation is NON-STRICT: opposite-sensor labelled Source data is used for fit; never report as strict zero-shot/calibration.',
            'v_h_* adapter is not the M18/E1 humidity schema; M29 E1 .5932 and M28 .311973 references used E1/M18 humidity and are different feature-source comparators.',
            'No Target access; no checkpoints saved.',
        ],
    }
    out = ROOT_OUT / 'summary.json'
    if out.exists():
        raise SystemExit(f'REFUSE: aggregate summary exists: {out}')
    out.write_text(json.dumps(combined, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'stage': 'aggregated', 'out': str(out), 'packs': {
        p: {k: round(v['mean_bacc'], 6) for k, v in packs[p]['results'].items()} for p in PACKS
    }}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
