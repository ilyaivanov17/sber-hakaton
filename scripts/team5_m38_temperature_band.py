"""M38 (Team 5, ML Researcher) — strict single-sensor M22 on a focused temperature band.

PRE-DECLARED HYPOTHESIS (single, before any candidate run):
  Under strict single-sensor (source-sensor-only fit) cross-sensor transfer on
  PT-005 fixed-30 clean-E1 M22, the 100-point sweep grid (168..395 C) carries a
  low-temperature region below ~210 C where R1/R2 hit ADC saturation
  (Data/Signal audit: below-200 rows are 21% of rows; P4 R1/R2 ceiling hits
  ~50%/25%) and a high-temperature endpoint (>360 C) with weak analyte
  differential. Keeping only the mid band [210, 360] C (65/100 grid points)
  should reduce sensor-specific artefacts and lift strict balanced accuracy,
  most visibly on the weakest Packs (Pack_2, Pack_4).
  Control: identical harness/cohort/folds/seeds/fixed-30/clean-E1 humidity on
  the full 100-point grid.
  No Target, no opposite-sensor labels in fit; Q40_UNVERIFIED; research only.

Implementation: imports the audited Team 4 M35 PT-005 clean-E1 fixed-30 harness
(`scripts/team4_m35_clean_e1_p123.py`) and only transforms the model input:
features and feature_mask are zeroed/false outside the pre-declared band.
Model, loss, normalizer, folds, seeds, epochs and humidity are unchanged.

Usage (one process per Pack, disjoint files):
  python scripts/team5_m38_temperature_band.py --packs Pack_2 --variants control band
  python scripts/team5_m38_temperature_band.py --packs Pack_4 --variants control band
Finalizer: scripts/team5_m38_finalize.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

BAND_LOW_C = 210.0
BAND_HIGH_C = 360.0
GRID_MIN_C = 168.0
GRID_MAX_C = 395.0
GRID_POINTS = 100
DECLARED_PACKS = ('Pack_2', 'Pack_4')
DEFAULT_OUT = ROOT / 'artifacts/team5_m38'
VARIANTS = ('control', 'band')
PROTOCOL = 'STRICT Source-only cross-sensor: fit on source-sensor Source-train dates only; fixed-30; no Target; zero-shot-compatible.'
HYPOTHESIS = (
    'Temperature-band feature focus: keep only the [210, 360] C mid band of the 100-point '
    'PT-005 sweep grid (drop low-T ADC-saturation-prone and high-T endpoint regions) for '
    'strict single-sensor M22 fixed-30 on the weakest Packs (Pack_2, Pack_4).'
)


def load_base():
    path = ROOT / 'scripts/team4_m35_clean_e1_p123.py'
    spec = importlib.util.spec_from_file_location('team4_m35_clean_e1_p123', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # P4 constants for the same harness (P2/P3/P1 already present there).
    module.COHORT_EXPECTED['Pack_4'] = 634
    module.DATES_EXPECTED['Pack_4'] = ('2026-10-19', '2026-10-20', '2026-10-21')
    return module


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def band_keep() -> torch.Tensor:
    grid = torch.linspace(GRID_MIN_C, GRID_MAX_C, GRID_POINTS, dtype=torch.float64)
    keep = (grid >= BAND_LOW_C) & (grid <= BAND_HIGH_C)
    if int(keep.sum().item()) != 65:
        raise RuntimeError(f'unexpected band size {int(keep.sum().item())}')
    return keep


def apply_band(data: dict, keep: torch.Tensor) -> tuple[dict, dict]:
    out = dict(data)
    x_by_sensor, mask_by_sensor = {}, {}
    stats = {}
    out_of_band = ~keep
    for sensor in ('A', 'B'):
        x = data['x_by_sensor'][sensor].clone()
        m = data['mask_by_sensor'][sensor].clone()
        if x.shape[-1] != GRID_POINTS or m.shape[-1] != GRID_POINTS:
            raise RuntimeError(f'unexpected feature grid {tuple(x.shape)} / {tuple(m.shape)}')
        x[:, :, out_of_band] = 0.0
        m[:, :, :, out_of_band] = False
        if not bool(m.flatten(1).any(dim=1).all().item()):
            raise RuntimeError('band transform left a sample without feature support')
        x_by_sensor[sensor] = x.contiguous()
        mask_by_sensor[sensor] = m.contiguous()
        stats[sensor] = {
            'support_points_before': int(data['mask_by_sensor'][sensor].sum().item()),
            'support_points_after': int(m.sum().item()),
            'samples_without_support_after': int((~m.flatten(1).any(dim=1)).sum().item()),
        }
    out['x_by_sensor'] = x_by_sensor
    out['mask_by_sensor'] = mask_by_sensor
    return out, stats


def main() -> int:
    parser = argparse.ArgumentParser(description='M38 temperature-band feature focus (strict M22 fixed-30).')
    parser.add_argument('--packs', nargs='+', default=list(DECLARED_PACKS), choices=['Pack_1', 'Pack_2', 'Pack_3', 'Pack_4'])
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--fixed-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--humidity', type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    base = load_base()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'predictions').mkdir(exist_ok=True)
    (out / 'parts').mkdir(exist_ok=True)
    clean_path = (args.humidity or base.CLEAN_HUMIDITY).resolve()
    clean = base.load_clean_humidity(tuple(args.packs), clean_path)
    keep = band_keep()
    grid = torch.linspace(GRID_MIN_C, GRID_MAX_C, GRID_POINTS, dtype=torch.float64)
    print(json.dumps({'stage': 'config', 'hypothesis': HYPOTHESIS, 'band_c': [BAND_LOW_C, BAND_HIGH_C],
                      'kept_grid_points': int(keep.sum().item()),
                      'kept_temperature_first_last_c': [float(grid[keep][0]), float(grid[keep][-1])],
                      'declared_packs': list(DECLARED_PACKS), 'packs': args.packs, 'variants': args.variants,
                      'seeds': args.seeds, 'fixed_epochs': args.fixed_epochs,
                      'clean_humidity_path': str(clean_path), 'clean_humidity_sha256': clean['sha256'],
                      'm35_runner_sha256': sha256_file(ROOT / 'scripts/team4_m35_clean_e1_p123.py'),
                      'team5_runner_sha256': sha256_file(Path(__file__).resolve()),
                      'q40_status': 'Q40_UNVERIFIED', 'target_used': False}),
          flush=True)
    for pack in args.packs:
        data = base.load_pack(pack, clean, args.threads)
        band_data, band_stats = apply_band(data, keep)
        print(json.dumps({'stage': 'cohort_ready', 'pack': pack, 'n': len(data['common_ids']),
                          'dates': data['unique_dates'], 'band_stats': band_stats,
                          'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
        class_order = data['class_order']
        for variant in args.variants:
            part_path = out / 'parts' / f'{pack}__{variant}.csv'
            if part_path.exists():
                raise SystemExit(f'REFUSE: part exists: {part_path}')
            run_data = data if variant == 'control' else band_data
            fields = ['pack', 'variant', 'protocol', 'test_date', 'direction', 'seed', 'refit_epochs',
                      'epoch_selection', 'n_train', 'n_test', 'n_train_per_sensor', 'cohort_n',
                      'balanced_accuracy', 'macro_f1', 'accuracy',
                      'per_class_json', 'confusion_json']
            rows: list[dict] = []
            for test_date in data['unique_dates']:
                train_indices = [i for i, d in enumerate(data['dates']) if d != test_date]
                test_indices = [i for i, d in enumerate(data['dates']) if d == test_date]
                test_ids = [data['common_ids'][i] for i in test_indices]
                for direction, train_sensor, test_sensor in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
                    for seed in args.seeds:
                        res = base.fit_variant('M22_strict_E1_M18', run_data, train_sensor, test_sensor,
                                               train_indices, test_indices, seed, args)
                        payload = res['payload']
                        pred_path = out / 'predictions' / f'{pack}__{variant}__{direction}__{test_date}__seed{seed}.csv'
                        if pred_path.exists():
                            raise SystemExit(f'REFUSE: prediction exists: {pred_path}')
                        with pred_path.open('w', encoding='utf-8-sig', newline='') as stream:
                            writer = csv.writer(stream)
                            writer.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                            for sid, t, p in zip(test_ids, res['y_test'].tolist(), res['pred'].tolist()):
                                writer.writerow([sid, class_order[t], class_order[p], int(t == p)])
                        rows.append({
                            'pack': pack, 'variant': variant, 'protocol': PROTOCOL,
                            'test_date': test_date, 'direction': direction, 'seed': seed,
                            'refit_epochs': args.fixed_epochs, 'epoch_selection': 'predeclared_fixed_epoch',
                            'n_train': res['n_train'], 'n_test': len(test_indices),
                            'n_train_per_sensor': len(train_indices), 'cohort_n': len(data['common_ids']),
                            'balanced_accuracy': payload['balanced_accuracy'],
                            'macro_f1': payload['macro_f1'], 'accuracy': payload['accuracy'],
                            'per_class_json': json.dumps(payload['per_class'], sort_keys=True),
                            'confusion_json': json.dumps(payload['confusion_matrix']),
                        })
                        buffer = io.StringIO()
                        writer = csv.DictWriter(buffer, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                        tmp = part_path.with_suffix('.csv.tmp')
                        tmp.write_text(buffer.getvalue(), encoding='utf-8')
                        tmp.replace(part_path)
                        print(json.dumps({'stage': 'fold_done', 'pack': pack, 'variant': variant,
                                          'test_date': test_date, 'direction': direction, 'seed': seed,
                                          'bacc': round(payload['balanced_accuracy'], 6),
                                          'macro_f1': round(payload['macro_f1'], 6),
                                          'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
            print(json.dumps({'stage': 'variant_done', 'pack': pack, 'variant': variant,
                              'mean_bacc': round(statistics.mean(r['balanced_accuracy'] for r in rows), 6),
                              'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    print(json.dumps({'stage': 'run_complete', 'out': str(out), 'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
