"""Team4 Signal — clean M18-schema 14-feature humidity CSVs, all four Packs (Source-only).

Builds TWO humidity tables for every paired PT-005 Source ID (Pack_1 793, Pack_2 411,
Pack_3 1025, Pack_4 634 -> 2863 IDs x sensors A/B = 5726 rows), keyed
(sample_id, sensor, pack), with the exact M18 feature order/definitions from
`src/torch_native/m18_humidity.py::HUMIDITY_FEATURES` and
`scripts/run_m24_packlocal_m22_source_cv.py::extract_source_humidity`:
  h_delta, h_air_baseline, h_analyte, h_pre_air, h_post_air, h_pre_post_diff,
  h_within_analyte_std, h_within_air_std, h_purge_coverage, h_analyte_coverage,
  h_air_coverage, h_overall_coverage, h_reliability, h_available
plus `humidity_available` (must equal `h_available` for the M18 CSV contract).

Service-zone exclusion is IDENTICAL in both tables:
  a row/group is excluded when the timestamp group's mean chip temperature
  (normalization temperature source: T_mean, else mean(Chip_T0_C, Chip_T1_C),
  else mean(Chip_T(R1), Chip_T(R2))) is in the closed band [295, 305] C.
  The group temperature equals normalization `_mean_temperature(group)` exactly
  (verified: raw timestamp mean of per-row chip-column means == normalized group
  mean, 0 mismatches on sampled files).

Variants
--------
1. E1_clean (whole-phase labeled rows): every raw row whose UserLabel maps to a
   labeled phase purge/analyte/air (PHASE_ALIASES), excluding:
     * unlabeled rows and rows whose label is not a purge/analyte/air phase;
     * rows in timestamp groups whose mean chip temperature is in [295, 305] C.
   Medians / population std / coverages are computed from the retained raw H
   rows exactly as M24 `extract_source_humidity` does (per-row H, unrounded),
   except that all denominators/availability use the clean eligible rows.
   `h_overall_coverage` = eligible H rows / eligible rows (M24's raw version
   used all rows including unlabeled; that definition difference is reported).
2. V_sweep_clean (PT-005 selected cooling+heating sweeps only): per file, run the
   PT-005 paired V-cycle selection on the raw timestamp groups
   (normalize -> segment -> select_paired_vcycle_bounds, same config as
   reports/team2_data/v_sweep_humidity_features.csv), keep only rows inside the
   selected cooling+heating sweep intervals that are LABELED in the matching
   phase and outside the same [295, 305] C service band. One group-level humidity
   observation per eligible selected timestamp (mean of raw H at that timestamp
   in that phase); medians/std/coverages are computed from those observations.
   h_overall_coverage = phase H observations / eligible selected rows;
   phase coverage = phase H observations / phase eligible selected rows
   (identical to the existing v_h_* coverage definition).

No Target access; Q40_UNVERIFIED research; Source only. Writes only
reports/team4_data/ (two CSVs, summary JSON, REPORT.md). No model training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_values_from_row  # noqa: E402
from src.torch_native.preprocessing.normalization import (  # noqa: E402
    PHASE_ALIASES,
    normalize_timestamp_groups_csv,
)
from src.torch_native.preprocessing.paired_vcycle import (  # noqa: E402
    load_paired_vcycle_config,
    select_paired_vcycle_bounds,
)
from src.torch_native.preprocessing.pipeline import _mean_temperature  # noqa: E402
from src.torch_native.preprocessing.segmentation import segment_timestamp_groups  # noqa: E402

PHASES = ('purge', 'analyte', 'air')
SERVICE_LOW = 295.0
SERVICE_HIGH = 305.0
EXPECTED_IDS = {'Pack_1': 793, 'Pack_2': 411, 'Pack_3': 1025, 'Pack_4': 634}
M24_DIRS = {
    'Pack_1': 'artifacts/m24_pack_1_m22_packlocal_source_cv_20261228/humidity/pack3_source_only_humidity_features.csv',
    'Pack_2': 'artifacts/m24_pack_2_m22_packlocal_source_cv_20261228/humidity/pack3_source_only_humidity_features.csv',
    'Pack_3': 'artifacts/m24_pack3_m22_packlocal_source_cv_20261228/humidity/pack3_source_only_humidity_features.csv',
    'Pack_4': 'artifacts/m24_pack_4_m22_packlocal_source_cv_20261228/humidity/pack3_source_only_humidity_features.csv',
}
E1_P4_CSV = 'artifacts/team_m25_pack4_pt005_h_20261229/humidity/pack4_source_only_humidity_features.csv'
V_SWEEP_CSV = 'reports/team2_data/v_sweep_humidity_features.csv'
PT005_CACHE_DEFAULT = Path(os.environ.get('LOCALAPPDATA', '')) / 'mox_pt005_source_cache_v2' / '50d14f5d67895cc3'
MANIFEST_DEFAULT = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
CONFIG_DEFAULT = ROOT / 'configs/pt005_paired_vcycle_pipeline.json'
OUT_DEFAULT = ROOT / 'reports/team4_data'

M18_CORE = list(HUMIDITY_FEATURES)  # exact M18 order, h_available last
KEY_COLS = ['sample_id', 'sensor', 'pack', 'measurement_date', 'class_label', 'raw_path']
CORE_ORDER = KEY_COLS + M18_CORE + ['humidity_available']
E1_EXTRA = ['h_constant', 'all_zero_htp', 'e1_raw_rows', 'e1_labeled_phase_rows', 'e1_eligible_rows',
            'e1_eligible_h_rows', 'e1_service_excluded_rows', 'e1_unlabeled_or_other_rows',
            'e1_missing_temperature_rows', 'e1_purge_eligible_rows', 'e1_analyte_eligible_rows',
            'e1_air_eligible_rows']
V_EXTRA = ['h_constant', 'all_zero_htp', 'v_selection_status', 'v_duplicate_phase_segments', 'v_selected_rows',
           'v_eligible_rows', 'v_service_excluded_rows', 'v_unlabeled_selected_rows', 'v_missing_h_rows',
           'v_cooling_rows', 'v_heating_rows', 'v_purge_eligible_rows', 'v_analyte_eligible_rows',
           'v_air_eligible_rows', 'v_purge_h_count', 'v_analyte_h_count', 'v_air_h_count']
E1_FIELDS = CORE_ORDER + E1_EXTRA
V_FIELDS = CORE_ORDER + V_EXTRA

_CONFIG = None
_DATA_ROOT = None


def _init(config_path: str, data_root: str) -> None:
    global _CONFIG, _DATA_ROOT
    _CONFIG = load_paired_vcycle_config(config_path)
    _DATA_ROOT = data_root


def _num(text):
    if text is None:
        return None
    if isinstance(text, (int, float)):
        value = float(text)
        return value if math.isfinite(value) else None
    text = str(text).strip()
    if not text or text.casefold() in {'na', 'n/a', 'nan', 'none', 'null'}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _raw_phase(label: str):
    if not label or not label.strip():
        return None
    token = label.split(',', 1)[0].strip().casefold()
    return PHASE_ALIASES.get(token)


def _temperature_columns(header) -> tuple[str, ...]:
    """Same precedence as normalization._temperature_source."""
    observed = set(header)
    if 'T_mean' in observed:
        return ('T_mean',)
    if {'Chip_T0_C', 'Chip_T1_C'}.issubset(observed):
        return ('Chip_T0_C', 'Chip_T1_C')
    if {'Chip_T(R1)', 'Chip_T(R2)'}.issubset(observed):
        return ('Chip_T(R1)', 'Chip_T(R2)')
    raise RuntimeError(f'No temperature source columns in header: {sorted(observed)[:20]}')


def _row_temperature(row, columns) -> float | None:
    """Per-row mean of the temperature source columns; None if any is missing/non-finite."""
    values = []
    for column in columns:
        value = _num(row.get(column))
        if value is None:
            return None
        values.append(value)
    return sum(values) / len(values)


def _population_std(values) -> float:
    """Population std; 0.0 for <2 values (matches M24 extract_source_humidity)."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _median_or_none(values, ndigits=None):
    if not values:
        return None
    value = statistics.median(values)
    return round(value, ndigits) if ndigits is not None else value


def _cov(num: int, den: int, ndigits=None):
    if den <= 0:
        return 0.0
    value = num / den
    return round(value, ndigits) if ndigits is not None else value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def process_file(task: tuple) -> dict:
    """Compute both clean variants for one (sample_id, sensor) raw file."""
    sample_id, sensor, pack, relative_path, meta = task
    assert _CONFIG is not None and _DATA_ROOT is not None
    raw_path = Path(_DATA_ROOT) / relative_path.replace('\\', '/')
    resolved = _CONFIG.resolve_for_pack(pack)
    row = {
        'sample_id': sample_id, 'sensor': sensor, 'pack': pack,
        'measurement_date': meta['measurement_date'], 'class_label': meta['class_label'],
        'raw_path': relative_path,
    }
    with raw_path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        rows = list(reader)
    temp_columns = _temperature_columns(header)
    has_h = 'BME688_H' in header
    raw_rows = len(rows)

    # ---- one compact pass: per-row fields + timestamp group temperature/H ----
    compact = []  # (ts, h, t, p, phase)
    ts_temps = defaultdict(list)
    ts_h_by_phase = {p: defaultdict(list) for p in PHASES}
    for raw in rows:
        ts_text = (raw.get('Timestamp') or '').strip()
        ts = _num(ts_text)
        h = _num(raw.get('BME688_H'))
        t = _num(raw.get('BME688_T'))
        p_ = _num(raw.get('BME688_P'))
        label = (raw.get('UserLabel') or '').strip()
        phase = _raw_phase(label)
        tv = _row_temperature(raw, temp_columns)
        if tv is not None and ts is not None:
            ts_temps[ts].append(tv)
        if h is not None and phase in PHASES and ts is not None:
            ts_h_by_phase[phase][ts].append(h)
        compact.append((ts, h, t, p_, phase))

    # ================= E1_clean: all labeled phase rows, service/transition excluded =================
    ts_mean_temp = {ts: sum(values) / len(values) for ts, values in ts_temps.items() if values}
    e1_phase_rows = Counter()
    e1_phase_h = {p: [] for p in PHASES}
    e1_h_all = []
    e1_service_excluded = 0
    e1_service_by_phase = Counter()
    e1_labeled = 0
    e1_unlabeled_or_other = 0
    e1_missing_temp = 0
    e1_eligible = 0
    e1_htp_complete = True
    e1_any_nonzero = False
    for ts, h, t, p_, phase in compact:
        if phase not in PHASES:
            e1_unlabeled_or_other += 1
            continue
        e1_labeled += 1
        mean_t = ts_mean_temp.get(ts) if ts is not None else None
        if mean_t is None:
            e1_missing_temp += 1
        if mean_t is not None and SERVICE_LOW <= mean_t <= SERVICE_HIGH:
            e1_service_excluded += 1
            e1_service_by_phase[phase] += 1
            continue
        e1_eligible += 1
        e1_phase_rows[phase] += 1
        if h is not None:
            e1_phase_h[phase].append(h)
            e1_h_all.append(h)
        if h is None or t is None or p_ is None:
            e1_htp_complete = False
        elif h != 0.0 or t != 0.0 or p_ != 0.0:
            e1_any_nonzero = True
    e1_medians = {p: _median_or_none(e1_phase_h[p]) for p in PHASES}
    e1_coverage = {p: _cov(len(e1_phase_h[p]), e1_phase_rows[p]) for p in PHASES}
    e1_constant = bool(e1_h_all and len(set(e1_h_all)) == 1)
    e1_all_zero_htp = bool(e1_eligible > 0 and e1_htp_complete and not e1_any_nonzero)
    e1_available = bool(
        has_h and e1_h_all and not e1_all_zero_htp and not e1_constant
        and all(e1_medians[p] is not None for p in PHASES)
        and all(e1_coverage[p] > 0 for p in PHASES)
    )
    purge, analyte, air = e1_medians['purge'], e1_medians['analyte'], e1_medians['air']
    e1_baseline = (purge + air) / 2.0 if purge is not None and air is not None else None
    e1_delta = analyte - e1_baseline if analyte is not None and e1_baseline is not None else None
    row.update({
        'h_delta': e1_delta,
        'h_air_baseline': e1_baseline,
        'h_analyte': analyte,
        'h_pre_air': purge,
        'h_post_air': air,
        'h_pre_post_diff': (purge - air) if purge is not None and air is not None else None,
        'h_within_analyte_std': _population_std(e1_phase_h['analyte']) if e1_phase_h['analyte'] else None,
        'h_within_air_std': _population_std(e1_phase_h['air']) if e1_phase_h['air'] else None,
        'h_purge_coverage': e1_coverage['purge'],
        'h_analyte_coverage': e1_coverage['analyte'],
        'h_air_coverage': e1_coverage['air'],
        'h_overall_coverage': _cov(len(e1_h_all), e1_eligible),
        'h_reliability': min(e1_coverage.values()) if not e1_constant else 0.0,
        'h_available': int(e1_available),
        'humidity_available': int(e1_available),
    })
    row.update({
        'h_constant': int(e1_constant), 'all_zero_htp': int(e1_all_zero_htp),
        'e1_raw_rows': raw_rows, 'e1_labeled_phase_rows': e1_labeled, 'e1_eligible_rows': e1_eligible,
        'e1_eligible_h_rows': len(e1_h_all), 'e1_service_excluded_rows': e1_service_excluded,
        'e1_unlabeled_or_other_rows': e1_unlabeled_or_other, 'e1_missing_temperature_rows': e1_missing_temp,
        'e1_purge_eligible_rows': e1_phase_rows['purge'],
        'e1_analyte_eligible_rows': e1_phase_rows['analyte'],
        'e1_air_eligible_rows': e1_phase_rows['air'],
    })
    # Preserve the E1 core values before the V-sweep block overwrites h_* on the same row.
    row['_e1_snapshot'] = {key: row[key] for key in CORE_ORDER + ['h_constant', 'all_zero_htp']}

    # ================= V_sweep_clean: PT-005 selected cooling/heating rows only =================
    v = {key: None for key in V_EXTRA}
    try:
        grouped = normalize_timestamp_groups_csv(raw_path, repair_policy=resolved.spec.csv_repair_policy)
        segmentation = segment_timestamp_groups(
            grouped, tie_break_policy=resolved.spec.sweep_tie_break_policy,
            threshold_c=resolved.spec.direction_threshold_c,
            max_timestamp_gap_ms=resolved.max_timestamp_gap_ms,
        )
    except Exception as exc:  # noqa: BLE001
        v['v_selection_status'] = f'normalize_error:{type(exc).__name__}'
        row.update(v)
        return row
    phase_selection = {}
    rejected = []
    duplicate_phases = 0
    for segment in segmentation.segments:
        temperatures = [float(_mean_temperature(g)) for g in segment.groups]
        timestamps_ms = [float(g.numeric.timestamp_ms) for g in segment.groups]
        if len(temperatures) < 9:
            rejected.append(f'{segment.phase}/{segment.cycle}:phase_too_short')
            continue
        try:
            selection = select_paired_vcycle_bounds(
                _torch_tensor(temperatures), _torch_tensor(timestamps_ms), _CONFIG.selection,
            )
        except Exception as exc:  # noqa: BLE001
            rejected.append(f'{segment.phase}/{segment.cycle}:selection_error:{type(exc).__name__}')
            continue
        if not selection.accepted or selection.cooling is None or selection.heating is None:
            rejected.append(f'{segment.phase}/{segment.cycle}:{selection.reason}')
            continue
        if segment.phase in phase_selection:
            duplicate_phases += 1
        phase_selection[segment.phase] = (segment, selection)  # last segment per phase (matches PT-005 builder)
    if rejected or set(phase_selection) != set(PHASES):
        v.update({
            'v_selection_status': ('rejected:' + '|'.join(sorted(rejected)))[:300],
            'v_duplicate_phase_segments': duplicate_phases,
        })
        row.update(v)
        return row

    v_obs = {p: [] for p in PHASES}
    v_count = Counter()
    v_eligible = Counter()
    v_selected = Counter()
    v_service = Counter()
    v_unlabeled = Counter()
    v_missing_h = Counter()
    cooling_rows = 0
    heating_rows = 0
    for phase in PHASES:
        segment, selection = phase_selection[phase]
        cooling, heating = selection.cooling, selection.heating
        cooling_rows += cooling.stop - cooling.start
        heating_rows += heating.stop - heating.start
        indices = sorted(set(range(cooling.start, cooling.stop)) | set(range(heating.start, heating.stop)))
        for index in indices:
            group = segment.groups[index]
            annotation = group.annotation
            v_selected[phase] += 1
            if annotation.status.value != 'LABELED' or annotation.phase != phase:
                v_unlabeled[phase] += 1
                continue
            temperature = float(_mean_temperature(group))
            if SERVICE_LOW <= temperature <= SERVICE_HIGH:
                v_service[phase] += 1
                continue
            v_eligible[phase] += 1
            ts = float(group.numeric.timestamp_ms)
            values = ts_h_by_phase[phase].get(ts, [])
            if values:
                v_obs[phase].append(sum(values) / len(values))
                v_count[phase] += 1
            else:
                v_missing_h[phase] += 1

    all_obs = v_obs['purge'] + v_obs['analyte'] + v_obs['air']
    v_medians = {p: _median_or_none(v_obs[p], 9) for p in PHASES}
    v_constant = bool(all_obs and len(set(round(x, 9) for x in all_obs)) == 1)
    v_coverage = {p: _cov(v_count[p], v_eligible[p], 6) for p in PHASES}
    v_available = bool(
        not v_constant and all(v_medians[p] is not None for p in PHASES)
        and all(v_count[p] > 0 for p in PHASES)
    )
    vp, va, vr = v_medians['purge'], v_medians['analyte'], v_medians['air']
    v_baseline = round(0.5 * (vp + vr), 9) if vp is not None and vr is not None else None
    v_eligible_total = sum(v_eligible.values())
    v_h_total = sum(v_count.values())
    # all-zero-HT check on raw rows (M24 all_zero_htp semantics over raw rows).
    v_all_zero = bool(raw_rows > 0 and all(h == 0.0 and t == 0.0 and p_ == 0.0 for _ts, h, t, p_, _ph in compact if h is not None and t is not None and p_ is not None) and all(h is not None and t is not None and p_ is not None for _ts, h, t, p_, _ph in compact))
    row.update({
        'h_delta': round(va - 0.5 * (vp + vr), 9) if vp is not None and va is not None and vr is not None else None,
        'h_air_baseline': v_baseline,
        'h_analyte': va,
        'h_pre_air': vp,
        'h_post_air': vr,
        'h_pre_post_diff': round(vp - vr, 9) if vp is not None and vr is not None else None,
        'h_within_analyte_std': _population_std(v_obs['analyte']) if v_obs['analyte'] else None,
        'h_within_air_std': _population_std(v_obs['air']) if v_obs['air'] else None,
        'h_purge_coverage': v_coverage['purge'],
        'h_analyte_coverage': v_coverage['analyte'],
        'h_air_coverage': v_coverage['air'],
        'h_overall_coverage': _cov(v_h_total, v_eligible_total, 6),
        'h_reliability': min(v_coverage.values()) if not v_constant else 0.0,
        'h_available': int(v_available),
        'humidity_available': int(v_available),
        'h_constant': int(v_constant),
        'all_zero_htp': int(v_all_zero),
        'v_selection_status': 'ok',
        'v_duplicate_phase_segments': duplicate_phases,
        'v_selected_rows': sum(v_selected.values()),
        'v_eligible_rows': v_eligible_total,
        'v_service_excluded_rows': sum(v_service.values()),
        'v_unlabeled_selected_rows': sum(v_unlabeled.values()),
        'v_missing_h_rows': sum(v_missing_h.values()),
        'v_cooling_rows': cooling_rows,
        'v_heating_rows': heating_rows,
        'v_purge_eligible_rows': v_eligible['purge'],
        'v_analyte_eligible_rows': v_eligible['analyte'],
        'v_air_eligible_rows': v_eligible['air'],
        'v_purge_h_count': v_count['purge'],
        'v_analyte_h_count': v_count['analyte'],
        'v_air_h_count': v_count['air'],
    })
    return row


def _torch_tensor(values):
    import torch
    return torch.tensor(values, dtype=torch.float64)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _num_or_none(value):
    if value is None or value == '':
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


CORE_COMPARE = [
    'h_delta', 'h_air_baseline', 'h_analyte', 'h_pre_air', 'h_post_air', 'h_pre_post_diff',
    'h_within_analyte_std', 'h_within_air_std', 'h_purge_coverage', 'h_analyte_coverage',
    'h_air_coverage', 'h_reliability', 'h_available', 'h_constant',
]


def _parity(ref_csv: Path, ref_label: str, clean_rows: list[dict], clean_by_key: dict,
            service_key: str, pack_filter: str | None = None) -> dict:
    """Compare E1_clean core features against an M24/E1 raw extractor artifact."""
    if not ref_csv.is_file():
        return {'reference': ref_label, 'status': 'missing'}
    ref = list(csv.DictReader(ref_csv.open(encoding='utf-8-sig', newline='')))
    overlap = 0
    exact_match = 0
    service_zero_rows = 0
    service_zero_violations = 0
    service_positive_rows = 0
    mismatch_examples = []
    diff_stats = {field: {'n_diff': 0, 'max_abs': 0.0, 'sum_abs': 0.0} for field in CORE_COMPARE}
    overall_cov = {'n_diff': 0, 'max_abs': 0.0, 'sum_abs': 0.0}
    availability_match = 0
    for r in ref:
        if pack_filter is not None and r.get('pack') != pack_filter:
            continue
        key = (r['sample_id'], r['sensor'])
        c = clean_by_key.get(key)
        if c is None:
            continue
        overlap += 1
        row_diff = False
        for field in CORE_COMPARE:
            a = _num_or_none(c.get(field))
            b = _num_or_none(r.get(field))
            if a is None and b is None:
                continue
            ok = a is not None and b is not None and abs(a - b) <= 1e-9
            if field == 'h_available' and a is not None and b is not None and a == b:
                availability_match += 1
            if not ok:
                row_diff = True
                diff_stats[field]['n_diff'] += 1
                if a is not None and b is not None:
                    diff = abs(a - b)
                    diff_stats[field]['max_abs'] = max(diff_stats[field]['max_abs'], diff)
                    diff_stats[field]['sum_abs'] += diff
                if len(mismatch_examples) < 8:
                    mismatch_examples.append({'sample_id': key[0], 'sensor': key[1], 'field': field,
                                              'clean': c.get(field), 'ref': r.get(field),
                                              'clean_service_excluded_rows': c.get(service_key)})
        # h_overall_coverage is expected to differ: M24 counts all rows (incl. unlabeled) vs eligible clean rows.
        a = _num_or_none(c.get('h_overall_coverage'))
        b = _num_or_none(r.get('h_overall_coverage'))
        if a is not None and b is not None and abs(a - b) > 1e-9:
            overall_cov['n_diff'] += 1
            overall_cov['max_abs'] = max(overall_cov['max_abs'], abs(a - b))
            overall_cov['sum_abs'] += abs(a - b)
        if row_diff:
            if int(float(c.get(service_key, 0))) == 0:
                service_zero_violations += 1
            else:
                service_positive_rows += 1
        else:
            exact_match += 1
            if int(float(c.get(service_key, 0))) == 0:
                service_zero_rows += 1
    return {
        'reference': ref_label,
        'overlap_rows': overlap,
        'core_exact_match_rows': exact_match,
        'core_diff_rows': service_positive_rows + service_zero_violations,
        'diff_rows_with_service_excluded_gt0': service_positive_rows,
        'diff_rows_with_service_excluded_eq0': service_zero_violations,
        'match_rows_with_service_excluded_eq0': service_zero_rows,
        'per_field_diff': {k: {'n_diff': v['n_diff'], 'max_abs': round(v['max_abs'], 12),
                               'mean_abs_on_diff': round(v['sum_abs'] / v['n_diff'], 12) if v['n_diff'] else 0.0}
                           for k, v in diff_stats.items()},
        'h_overall_coverage_definition_diff': {'n_diff': overall_cov['n_diff'],
                                               'max_abs': round(overall_cov['max_abs'], 12),
                                               'mean_abs_on_diff': round(overall_cov['sum_abs'] / overall_cov['n_diff'], 12) if overall_cov['n_diff'] else 0.0,
                                               'note': 'Expected definition difference: M24 raw overall coverage counts all rows (including unlabeled); E1_clean uses eligible labeled non-service rows.'},
        'availability_match_rows': availability_match,
        'mismatch_examples': mismatch_examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Build clean M18-schema E1 and V-sweep humidity features (all Packs, Source-only).')
    parser.add_argument('--data-root', default=str(ROOT / 'dataset'))
    parser.add_argument('--manifest', default=str(MANIFEST_DEFAULT))
    parser.add_argument('--pt005-cache', default=str(PT005_CACHE_DEFAULT))
    parser.add_argument('--config', default=str(CONFIG_DEFAULT))
    parser.add_argument('--out-dir', default=str(OUT_DEFAULT))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    started = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ('humidity_E1_clean_14.csv', 'humidity_Vsweep_clean_14.csv', 'humidity_clean_summary.json', 'REPORT.md'):
        if (out_dir / name).exists():
            raise SystemExit(f'REFUSE: output exists (no overwrite): {out_dir / name}')

    manifest = {}
    with Path(args.manifest).open('r', encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if (row.get('primary_cv_eligible') or '').strip().lower() == 'true':
                manifest[row['sample_id']] = row
    records = {}
    with (Path(args.pt005_cache) / 'records.jsonl').open('r', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            records[(rec['sample_id'], rec['sensor'])] = rec
    ids_by_pack = defaultdict(list)
    for sample_id in manifest:
        a = records.get((sample_id, 'A'), {})
        b = records.get((sample_id, 'B'), {})
        if a.get('status') == 'feature_ready' and b.get('status') == 'feature_ready':
            ids_by_pack[manifest[sample_id]['pack']].append(sample_id)
    for pack in ids_by_pack:
        ids_by_pack[pack] = sorted(ids_by_pack[pack])
    cohort = {p: len(ids_by_pack[p]) for p in ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4')}
    if cohort != EXPECTED_IDS:
        raise RuntimeError(f'cohort mismatch: {cohort} vs {EXPECTED_IDS}')
    tasks = []
    for pack in ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4'):
        for sample_id in ids_by_pack[pack]:
            meta = manifest[sample_id]
            for sensor in ('A', 'B'):
                rec = records[(sample_id, sensor)]
                tasks.append((sample_id, sensor, pack, rec['relative_path'],
                              {'measurement_date': meta['measurement_date'], 'class_label': meta['class_label']}))
    print(f'ids={cohort} total={sum(cohort.values())} files={len(tasks)}', flush=True)

    rows = []
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.config, args.data_root)) as pool:
        for i, item in enumerate(pool.map(process_file, tasks, chunksize=8), start=1):
            rows.append(item)
            if item.get('v_selection_status') != 'ok':
                errors.append({'sample_id': item['sample_id'], 'sensor': item['sensor'],
                               'pack': item['pack'], 'v_selection_status': item.get('v_selection_status')})
            if i % 1000 == 0 or i == len(tasks):
                print(f'processed {i}/{len(tasks)} ({time.time() - started:.1f}s) v_errors={len(errors)}', flush=True)
    rows.sort(key=lambda r: (r['pack'], r['sample_id'], r['sensor']))

    e1_rows = [{**r, **r.get('_e1_snapshot', {})} for r in rows]
    v_rows = [{**r} for r in rows]
    _write_csv(out_dir / 'humidity_E1_clean_14.csv', e1_rows, E1_FIELDS)
    _write_csv(out_dir / 'humidity_Vsweep_clean_14.csv', v_rows, V_FIELDS)

    # ---- validation ----
    keys = [(r['sample_id'], r['sensor']) for r in rows]
    duplicates = len(keys) - len(set(keys))
    ids_set = {r['sample_id'] for r in rows}
    expected_ids = set().union(*[set(v) for v in ids_by_pack.values()])
    sensors_ok = all({r['sensor'] for r in rows if r['sample_id'] == sid} == {'A', 'B'} for sid in expected_ids)
    schema_ok = {}
    missing_by_field = {}
    for table_name, table_rows in (('E1_clean', e1_rows), ('Vsweep_clean', v_rows)):
        bad = 0
        try:
            for r in table_rows:
                vals = humidity_values_from_row(r)
                if len(vals) != len(M18_CORE):
                    bad += 1
        except Exception as exc:  # noqa: BLE001
            bad = -1
            errors.append({'schema_parse_error': str(exc)})
        schema_ok[table_name] = {'rows_parsed': len(table_rows), 'parse_errors': bad,
                                 'feature_order': M18_CORE}
        missing_by_field[table_name] = {f: sum(1 for r in table_rows if r.get(f) in (None, '')) for f in M18_CORE}
    by_pack = {}
    for pack in ('Pack_1', 'Pack_2', 'Pack_3', 'Pack_4'):
        e = [r for r in e1_rows if r['pack'] == pack]
        v = [r for r in v_rows if r['pack'] == pack]
        by_pack[pack] = {
            'ids': cohort[pack], 'rows': len(e),
            'E1_clean': {
                'h_available': sum(int(r['h_available']) for r in e),
                'missing_core_values': {f: sum(1 for r in e if r.get(f) in (None, '')) for f in M18_CORE},
                'service_excluded_rows_sum': sum(r['e1_service_excluded_rows'] for r in e),
                'unlabeled_or_other_rows_sum': sum(r['e1_unlabeled_or_other_rows'] for r in e),
                'eligible_rows_sum': sum(r['e1_eligible_rows'] for r in e),
                'eligible_h_rows_sum': sum(r['e1_eligible_h_rows'] for r in e),
                'files_with_service_exclusions': sum(1 for r in e if r['e1_service_excluded_rows'] > 0),
                'raw_rows_sum': sum(r['e1_raw_rows'] for r in e),
                'overall_coverage_min': min(r['h_overall_coverage'] for r in e if r['h_available']),
                'reliability_min': min(r['h_reliability'] for r in e if r['h_available']),
            },
            'Vsweep_clean': {
                'h_available': sum(int(r['h_available']) for r in v),
                'missing_core_values': {f: sum(1 for r in v if r.get(f) in (None, '')) for f in M18_CORE},
                'v_selection_ok': sum(1 for r in v if r['v_selection_status'] == 'ok'),
                'service_excluded_rows_sum': sum(r['v_service_excluded_rows'] for r in v if r.get('v_service_excluded_rows') is not None),
                'unlabeled_selected_rows_sum': sum(r['v_unlabeled_selected_rows'] for r in v if r.get('v_unlabeled_selected_rows') is not None),
                'eligible_rows_sum': sum(r['v_eligible_rows'] for r in v if r.get('v_eligible_rows') is not None),
                'selected_rows_sum': sum(r['v_selected_rows'] for r in v if r.get('v_selected_rows') is not None),
                'cooling_rows_sum': sum(r['v_cooling_rows'] for r in v if r.get('v_cooling_rows') is not None),
                'heating_rows_sum': sum(r['v_heating_rows'] for r in v if r.get('v_heating_rows') is not None),
                'files_with_service_exclusions': sum(1 for r in v if (r.get('v_service_excluded_rows') or 0) > 0),
                'overall_coverage_min': min(r['h_overall_coverage'] for r in v if r['h_available']),
                'reliability_min': min(r['h_reliability'] for r in v if r['h_available']),
            },
        }

    # ---- parity: E1_clean vs M24/E1 raw extractor ----
    clean_by_key = {(r['sample_id'], r['sensor']): r for r in e1_rows}
    v_by_key = {(r['sample_id'], r['sensor']): r for r in v_rows}
    parity = {}
    for pack, rel in M24_DIRS.items():
        parity[f'E1_clean_vs_M24_raw|{pack}'] = _parity(
            ROOT / rel, f'M24 raw E1 ({rel})', e1_rows, clean_by_key, 'e1_service_excluded_rows', pack_filter=pack)
    parity['E1_clean_vs_E1_P4_artifact|Pack_4'] = _parity(
        ROOT / E1_P4_CSV, f'E1 P4 rawH4 ({E1_P4_CSV})', e1_rows, clean_by_key, 'e1_service_excluded_rows', pack_filter='Pack_4')

    # ---- parity: V_sweep_clean vs existing v_h_* artifact ----
    v_parity = {'status': 'missing'}
    v_ref_path = ROOT / V_SWEEP_CSV
    if v_ref_path.is_file():
        vref = {(r['sample_id'], r['sensor']): r for r in csv.DictReader(v_ref_path.open(encoding='utf-8-sig', newline=''))}
        pairs = [('h_delta', 'v_h_delta'), ('h_pre_air', 'v_h_purge_median'), ('h_analyte', 'v_h_analyte_median'),
                 ('h_post_air', 'v_h_air_median'), ('h_air_baseline', 'v_h_air_baseline'),
                 ('h_purge_coverage', 'v_h_purge_coverage'), ('h_analyte_coverage', 'v_h_analyte_coverage'),
                 ('h_air_coverage', 'v_h_air_coverage'), ('h_overall_coverage', 'v_h_overall_coverage'),
                 ('h_reliability', 'v_h_reliability'), ('h_available', 'v_h_available')]
        overlap = 0
        diff_counts = {a: 0 for a, _ in pairs}
        max_abs = {a: 0.0 for a, _ in pairs}
        examples = []
        for key, r in vref.items():
            c = v_by_key.get(key)
            if c is None:
                continue
            overlap += 1
            for a, b in pairs:
                x = _num_or_none(c.get(a))
                y = _num_or_none(r.get(b))
                if x is None and y is None:
                    continue
                if x is None or y is None or abs(x - y) > 1e-9:
                    diff_counts[a] += 1
                    if x is not None and y is not None:
                        max_abs[a] = max(max_abs[a], abs(x - y))
                    if len(examples) < 8:
                        examples.append({'sample_id': key[0], 'sensor': key[1], 'field': a, 'clean': c.get(a), 'v_ref': r.get(b)})
        v_parity = {'reference': V_SWEEP_CSV, 'overlap_rows': overlap, 'diff_counts': diff_counts,
                    'max_abs_diff': {k: round(v, 12) for k, v in max_abs.items()},
                    'mismatch_examples': examples,
                    'note': 'v_h_* reference has medians/baseline/delta/coverage rounded to 9/6 decimals; V_sweep_clean matches those definitions exactly (std and pre_post_diff are new).'}

    # ---- cross-variant descriptives ----
    both = [(c, v_by_key[k]) for k, c in clean_by_key.items() if k in v_by_key]
    delta_diffs = [abs(float(c['h_delta']) - float(v['h_delta'])) for c, v in both
                   if c.get('h_delta') not in (None, '') and v.get('h_delta') not in (None, '')]
    avail_changes = sum(1 for c, v in both if int(c['h_available']) != int(v['h_available']))

    service_totals = {
        'E1_clean': {'service_excluded_rows': sum(r['e1_service_excluded_rows'] for r in e1_rows),
                     'unlabeled_or_other_rows': sum(r['e1_unlabeled_or_other_rows'] for r in e1_rows),
                     'eligible_rows': sum(r['e1_eligible_rows'] for r in e1_rows)},
        'Vsweep_clean': {'service_excluded_rows': sum((r['v_service_excluded_rows'] or 0) for r in v_rows),
                         'unlabeled_selected_rows': sum((r['v_unlabeled_selected_rows'] or 0) for r in v_rows),
                         'eligible_rows': sum((r['v_eligible_rows'] or 0) for r in v_rows)},
    }

    elapsed = round(time.time() - started, 1)
    summary = {
        'schema_version': 1,
        'title': 'Clean M18-schema 14-feature humidity for all four Packs: E1_clean (labeled whole-phase) and V_sweep_clean (PT-005 selected V sweeps)',
        'scope': 'Source-only; all 2863 paired PT-005 IDs x sensors A/B = 5726 rows; no Target; Q40_UNVERIFIED.',
        'outputs': {
            'E1_clean': str((out_dir / 'humidity_E1_clean_14.csv').resolve()),
            'Vsweep_clean': str((out_dir / 'humidity_Vsweep_clean_14.csv').resolve()),
            'summary': str((out_dir / 'humidity_clean_summary.json').resolve()),
            'report': str((out_dir / 'REPORT.md').resolve()),
        },
        'columns': {'E1_clean': E1_FIELDS, 'Vsweep_clean': V_FIELDS},
        'm18_schema': {
            'features': M18_CORE,
            'source': 'src/torch_native/m18_humidity.py::HUMIDITY_FEATURES; scripts/run_m24_packlocal_m22_source_cv.py::extract_source_humidity',
            'contract': 'humidity_available must equal h_available (0/1) for humidity_values_from_row.',
            'validation': schema_ok,
        },
        'definitions': {
            'service_exclusion': 'A raw row/selected group is excluded when its timestamp group mean chip temperature is in the closed band [295, 305] C. Group temperature = mean over rows at that timestamp of the per-row mean of the normalization temperature source (T_mean; else Chip_T0_C/Chip_T1_C; else Chip_T(R1)/Chip_T(R2)); verified equal to normalization._mean_temperature(group).',
            'E1_clean': 'All raw rows whose UserLabel maps to purge/analyte/air (PHASE_ALIASES), excluding unlabeled/other-phase rows and 295-305 C timestamp groups. Per-row H values; medians/population std per phase; h_delta = h_analyte - (h_pre_air + h_post_air)/2; h_pre_post_diff = h_pre_air - h_post_air; phase coverage = phase H rows / eligible phase rows; h_overall_coverage = eligible H rows / eligible rows (M24 raw used all rows incl. unlabeled - reported separately); h_reliability = min(phase coverages) unless constant; h_available requires H present, not all-zero-HTP, not constant, all three phase medians present and phase coverages > 0.',
            'Vsweep_clean': 'Only rows inside PT-005 selected cooling+heating sweep intervals per phase that are LABELED in the matching phase and outside 295-305 C. One group-level H observation per eligible selected timestamp (mean of raw H at that timestamp in that phase). Medians/std/delta/baseline/coverage as for E1_clean over those observations; phase coverage = H observations / eligible selected rows; h_overall_coverage = total H observations / total eligible selected rows; h_available as E1_clean.',
            'V-selection': 'normalize_timestamp_groups_csv -> segment_timestamp_groups -> select_paired_vcycle_bounds with configs/pt005_paired_vcycle_pipeline.json; last segment per phase (PT-005 builder semantics); identical to reports/team2_data/v_sweep_humidity_features.csv.',
            'within_std': 'Population std (denominator n; 0.0 for n<2), matching M24 extract_source_humidity. E1 uses per-row eligible H; V uses group-level observations.',
        },
        'counts': {
            'paired_pt005_ids_by_pack': cohort,
            'total_paired_ids': sum(cohort.values()),
            'rows_expected': len(tasks), 'rows_written': len(rows),
            'distinct_keys': len(set(keys)), 'duplicate_keys': duplicates,
            'ids_expected': len(expected_ids), 'ids_written': len(ids_set),
            'ids_missing': sorted(expected_ids - ids_set)[:10],
            'both_sensors_for_all_ids': sensors_ok,
            'v_selection_errors': len(errors), 'v_selection_error_examples': errors[:10],
        },
        'by_pack': by_pack,
        'service_exclusion_totals': service_totals,
        'parity_E1_clean_vs_M24_E1_raw': parity,
        'parity_Vsweep_clean_vs_v_h_artifact': v_parity,
        'cross_variant': {
            'rows_compared': len(both),
            'availability_changed_rows': avail_changes,
            'h_delta_abs_diff_mean': round(statistics.mean(delta_diffs), 6) if delta_diffs else None,
            'h_delta_abs_diff_median': round(statistics.median(delta_diffs), 6) if delta_diffs else None,
            'h_delta_abs_diff_max': round(max(delta_diffs), 6) if delta_diffs else None,
            'note': 'E1_clean and V_sweep_clean use different row sets by design; descriptive only.',
        },
        'hashes': {
            'script_sha256': _sha256(Path(__file__).resolve()),
            'E1_clean_csv_sha256': _sha256(out_dir / 'humidity_E1_clean_14.csv'),
            'Vsweep_clean_csv_sha256': _sha256(out_dir / 'humidity_Vsweep_clean_14.csv'),
            'config_sha256': _sha256(Path(args.config)),
            'manifest_sha256': _sha256(Path(args.manifest)),
            'pt005_cache_records_sha256': _sha256(Path(args.pt005_cache) / 'records.jsonl'),
            'm24_reference_sha256': {p: _sha256(ROOT / rel) for p, rel in M24_DIRS.items()},
            'e1_p4_reference_sha256': _sha256(ROOT / E1_P4_CSV),
            'v_sweep_reference_sha256': _sha256(ROOT / V_SWEEP_CSV),
        },
        'environment': {'python': sys.version.split()[0], 'workers': args.workers},
        'elapsed_seconds': elapsed,
        'argv': sys.argv,
        'target_data_used': False,
        'target_features_accessed': False,
        'target_labels_accessed': False,
        'target_calibration_or_adaptation': False,
        'q40_status': 'Q40_UNVERIFIED',
        'limitations': [
            'Source-only humidity feature construction; no Target access; not a model/KPI result.',
            'Service band [295, 305] C is a thermal service/transition proxy applied to timestamp groups; no per-row service annotation exists.',
            'E1_clean h_overall_coverage uses eligible labeled non-service rows, so it differs by definition from M24 raw h_overall_coverage (which counts all rows including unlabeled).',
            'V_sweep_clean uses the existing PT-005-like research selector (Q40_UNVERIFIED), not real Q40 annotations.',
            'M18-schema variables can feed M22 14-dim branch; validity of V-sweep humidity vs M18 schema must be judged at Model/Experiment level (this table only conforms to the 14-feature order/definitions).',
        ],
    }
    summary_path = out_dir / 'humidity_clean_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'stage': 'complete', 'rows': len(rows), 'v_errors': len(errors), 'elapsed_s': elapsed,
                      'e1_available': sum(int(r['h_available']) for r in e1_rows),
                      'v_available': sum(int(r['h_available']) for r in v_rows),
                      'out_dir': str(out_dir)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
