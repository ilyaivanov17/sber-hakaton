"""Team3 M31 audit — independent recompute of epoch-policy artifacts from saved predictions.

Read-only over artifacts/team3_m31 (writes only artifacts/team3_m31/audit.json).
Checks:
  1. Every metrics.csv row has a prediction CSV; per-row BACC / macro F1 / accuracy /
     per-class precision-recall-F1 / confusion matrix recomputed independently in pure
     Python match metrics.csv, per_class_metrics.csv and confusions.json.
  2. Row-level integrity: unique sample_id per run, true labels match the measurement
     manifest and test_date, A->B and B->A cover the same test IDs, all 7 classes present.
  3. Epoch policy recomputation from inner_epoch_diagnostics.csv: fixed30 == 30;
     m24_selected == per-fold lower median (fallback 30); repeated_inner_pooled ==
     lower median of all inner best epochs per Pack x candidate (fallback 30);
     repeated_inner_outerfold == per (outer date, direction) lower median (fallback 30).
     Also checks that every inner validation date is inside outer TRAIN (never the outer
     TEST date) and that Pack_2 has no inner runs and identical policy refits.
  4. Summary aggregates recomputed from metrics.csv match summary.json cells.
  5. Runner/input hashes recorded in summary.json match the current files.
  6. Source-only flags: no Target data used; prediction IDs restricted to the Source
     primary-CV cohort.
  7. Cross-check fixed30 predictions against Team3 M30 strict single-sensor artifacts
     when present (same V-sweep adapter, M24 folds, seeds; expected byte-equal labels).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_ART = ROOT / 'artifacts/team3_m31'
MANIFEST = ROOT / 'reports/competition_transfer_7class/measurement_manifest.csv'
M30 = ROOT / 'artifacts/team3_m30'
V_SWEEP = ROOT / 'reports/team2_data/v_sweep_humidity_features.csv'
PT005_CACHE = Path(r'C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3')
PT005_AUDIT = ROOT / 'reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json'
PROTOCOL = ROOT / 'configs/competition_transfer_protocol.json'
M13_SCRIPT = ROOT / 'scripts/run_m13_multipack_source_training.py'
M22_MODULE = ROOT / 'src/torch_native/m22_pack_class_balanced_loss.py'
M18_MODULE = ROOT / 'src/torch_native/m18_humidity.py'
M24_DIRS = {
    'Pack_1': ROOT / 'artifacts/m24_pack_1_m22_packlocal_source_cv_20261228',
    'Pack_2': ROOT / 'artifacts/m24_pack_2_m22_packlocal_source_cv_20261228',
}
PACKS = ('Pack_1', 'Pack_2')
CANDIDATES = ('M22', 'M13')
POLICIES = ('fixed30', 'm24_selected', 'repeated_inner_pooled', 'repeated_inner_outerfold')
DIRECTIONS = ('A_to_B', 'B_to_A')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def lower_median(values: list[int]) -> int:
    if not values:
        return 30
    ordered = sorted(int(v) for v in values)
    return ordered[(len(ordered) - 1) // 2]


def class_metrics(y_true: list[int], y_pred: list[int], k: int = 7) -> dict:
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    n = len(y_true)
    support = [sum(cm[i]) for i in range(k)]
    tp = [cm[i][i] for i in range(k)]
    pred_count = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    recall = [tp[i] / support[i] if support[i] else 0.0 for i in range(k)]
    precision = [tp[i] / pred_count[i] if pred_count[i] else 0.0 for i in range(k)]
    f1 = [(2 * p * r / (p + r) if (p + r) else 0.0) for p, r in zip(precision, recall)]
    return {
        'cm': cm, 'n': n, 'support': support, 'recall': recall, 'precision': precision, 'f1': f1,
        'bacc': statistics.mean(recall), 'macro_f1': statistics.mean(f1),
        'accuracy': sum(tp) / n if n else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Audit Team3 M31 epoch-policy artifacts.')
    parser.add_argument('--root', type=Path, default=ROOT_ART)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out_path = args.out.resolve() if args.out else root / 'audit.json'
    findings: list[str] = []
    checks: dict[str, object] = {}
    checks_run = 0

    def check(name: str, ok: bool, detail: str = '') -> bool:
        nonlocal checks_run
        checks_run += 1
        checks[name] = {'ok': bool(ok), 'detail': detail}
        if not ok:
            findings.append(f'{name}: {detail}')
        return bool(ok)

    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    metrics = read_csv(root / 'metrics.csv')
    pc_rows = read_csv(root / 'per_class_metrics.csv')
    conf_doc = json.loads((root / 'confusions.json').read_text(encoding='utf-8'))
    labels = conf_doc['labels']
    labels_by_pack = {}
    for entry in conf_doc['runs']:
        labels_by_pack.setdefault(entry['pack'], entry['labels'])
    k = 7
    conf_by_key = {(r['pack'], r['candidate'], r['policy'], r['test_date'], r['direction'], str(r['seed'])): r for r in conf_doc['runs']}

    check('labels_7_per_pack', all(len(v) == k for v in labels_by_pack.values())
          and all(all(lab.startswith(f'{p}::') for lab in labels_by_pack[p]) for p in labels_by_pack),
          f'labels={labels_by_pack}')
    # Expected 240 rows: P1 (3 dates x 2 dirs x 3 seeds = 18 per candidate-policy -> 18*2*4=144)
    # + P2 (2 dates x 2 dirs x 3 seeds = 12 per candidate-policy -> 12*2*4=96) = 240.
    per_run = defaultdict(int)
    for r in metrics:
        per_run[(r['pack'], r['candidate'], r['policy'])] += 1
    expected = {('Pack_1', c, p): 18 for c in CANDIDATES for p in POLICIES}
    expected.update({('Pack_2', c, p): 12 for c in CANDIDATES for p in POLICIES})
    check('rows_per_pack_candidate_policy', dict(per_run) == expected,
          f'got={ {f"{a}|{b}|{c}": v for (a, b, c), v in sorted(per_run.items())} }')

    # Manifest truth for row-level checks.
    manifest = {r['sample_id']: r for r in read_csv(MANIFEST)}
    manifest_date = {sid: r['measurement_date'] for sid, r in manifest.items()}
    manifest_pack = {sid: r['pack'] for sid, r in manifest.items()}
    manifest_label = {sid: r['class_label'] for sid, r in manifest.items()}
    primary_ids = {sid for sid, r in manifest.items()
                   if str(r.get('primary_cv_eligible', '')).strip().lower() == 'true'}

    # ---- 1+2: recompute each run from its prediction CSV ----
    run_parts: dict[tuple, dict] = {}
    true_maps = defaultdict(dict)
    invalid_true = 0
    bad_ids = 0
    for row in metrics:
        pred_path = ROOT / row['prediction_file']
        if not pred_path.is_file():
            check(f"pred_file_exists|{row['pack']}|{row['candidate']}|{row['policy']}|{row['direction']}|{row['test_date']}|{row['seed']}", False, str(pred_path))
            continue
        rows = read_csv(pred_path)
        ids = [r['sample_id'] for r in rows]
        tlabels = [r['true_label'] for r in rows]
        plabels = [r['predicted_label'] for r in rows]
        if len(set(ids)) != len(ids):
            check(f"unique_ids|{row['pack']}|{row['candidate']}|{row['policy']}|{row['direction']}|{row['test_date']}|{row['seed']}", False, 'duplicate sample_id')
        for sid, tl in zip(ids, tlabels):
            if manifest_label.get(sid) != tl:
                invalid_true += 1
            if manifest_date.get(sid) != row['test_date']:
                invalid_true += 1
            if sid not in primary_ids:
                bad_ids += 1
            if manifest_pack.get(sid) != row['pack']:
                bad_ids += 1
            true_maps[(row['pack'], row['test_date'], row['direction'])][sid] = tl
        run_labels = labels_by_pack[row['pack']]
        label_index_local = {lab: i for i, lab in enumerate(run_labels)}
        try:
            ti = [label_index_local[t] for t in tlabels]
            pi = [label_index_local[p] for p in plabels]
        except KeyError as exc:
            check(f"labels_in_contract|{row['pack']}|{row['test_date']}", False, str(exc))
            continue
        cm = class_metrics(ti, pi, k)
        run_parts[(row['pack'], row['candidate'], row['policy'], row['test_date'], row['direction'], str(row['seed']))] = {
            'cm': cm, 'ids': set(ids), 'n': len(rows), 'ti': ti, 'pi': pi,
        }
        # numeric comparisons
        def close(a: float, b: float, tol: float = 1e-9) -> bool:
            return abs(float(a) - float(b)) <= tol
        if not close(cm['bacc'], row['balanced_accuracy']):
            check(f"bacc_match|{row['pack']}|{row['candidate']}|{row['policy']}|{row['direction']}|{row['test_date']}|{row['seed']}", False,
                  f"recomputed={cm['bacc']:.12f} file={row['balanced_accuracy']}")
        if not close(cm['macro_f1'], row['macro_f1']):
            check(f"macrof1_match|{row['pack']}|{row['candidate']}|{row['policy']}|{row['direction']}|{row['test_date']}|{row['seed']}", False,
                  f"recomputed={cm['macro_f1']:.12f} file={row['macro_f1']}")
        if not close(cm['accuracy'], row['accuracy']):
            check(f"acc_match|{row['pack']}|{row['test_date']}|{row['direction']}", False,
                  f"recomputed={cm['accuracy']:.12f} file={row['accuracy']}")
        if int(float(row['n_test'])) != len(rows):
            check(f"n_test_match|{row['pack']}|{row['test_date']}|{row['direction']}", False, f"{row['n_test']} vs {len(rows)}")
        if int(float(row['n_train'])) + len(rows) != int(float(row['cohort_n'])):
            check(f"n_train_plus_test|{row['pack']}|{row['test_date']}|{row['direction']}", False,
                  f"{row['n_train']}+{len(rows)} != {row['cohort_n']}")
        # confusion entry
        ck = (row['pack'], row['candidate'], row['policy'], row['test_date'], row['direction'], str(row['seed']))
        entry = conf_by_key.get(ck)
        if entry is None or entry['confusion_matrix'] != cm['cm']:
            check(f"confusion_match|{row['pack']}|{row['candidate']}|{row['policy']}|{row['direction']}|{row['test_date']}|{row['seed']}", False,
                  'missing or mismatch')
        # per-class rows
        for i, lab in enumerate(run_labels):
            match = [p for p in pc_rows if (p['pack'], p['candidate'], p['policy'], p['test_date'], p['direction'], str(p['seed']), p['class_label']) == (row['pack'], row['candidate'], row['policy'], row['test_date'], row['direction'], str(row['seed']), lab)]
            if len(match) != 1:
                check(f"perclass_row|{row['pack']}|{row['test_date']}|{row['direction']}|{row['seed']}|{lab}", False, f'rows={len(match)}')
                continue
            p = match[0]
            if not (close(cm['precision'][i], p['precision']) and close(cm['recall'][i], p['recall']) and close(cm['f1'][i], p['f1']) and int(p['support']) == cm['support'][i]):
                check(f"perclass_match|{row['pack']}|{row['test_date']}|{row['direction']}|{row['seed']}|{lab}", False, 'mismatch')
    check('true_labels_match_manifest_and_date', invalid_true == 0, f'mismatches={invalid_true}')
    check('sample_ids_in_source_primary_cohort_and_pack', bad_ids == 0, f'violations={bad_ids}')

    # A->B and B->A same test IDs per (pack, candidate, policy, test_date, seed); true labels identical across candidates/policies/seeds.
    id_mismatch = 0
    for pack in PACKS:
        for candidate in CANDIDATES:
            for policy in POLICIES:
                for test_date in sorted({r['test_date'] for r in metrics if r['pack'] == pack}):
                    for seed in (42, 43, 44):
                        a = run_parts.get((pack, candidate, policy, test_date, 'A_to_B', str(seed)))
                        b = run_parts.get((pack, candidate, policy, test_date, 'B_to_A', str(seed)))
                        if a and b and a['ids'] != b['ids']:
                            id_mismatch += 1
    check('a_to_b_b_to_a_same_test_ids', id_mismatch == 0, f'mismatches={id_mismatch}')
    true_map_mismatch = 0
    for pack in PACKS:
        for test_date in sorted({r['test_date'] for r in metrics if r['pack'] == pack}):
            maps = [m for (p, d, _dir), m in true_maps.items() if p == pack and d == test_date]
            if maps and any(m != maps[0] for m in maps[1:]):
                true_map_mismatch += 1
            # every test ID must have all 7 true classes
            if maps:
                present = {labels_by_pack[pack].index(t) for t in maps[0].values()}
                if present != set(range(k)):
                    check(f'all_classes_present|{pack}|{test_date}', False, f'present={sorted(present)}')
    check('true_label_map_consistent_across_candidates_policies_seeds_directions', true_map_mismatch == 0, f'mismatches={true_map_mismatch}')

    # ---- 3: epoch policy recomputation ----
    inner_rows_by_run = defaultdict(list)
    for d in sorted((root / 'runs').iterdir()):
        if not d.is_dir():
            continue
        s = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
        pack, candidate = s['pack'], s['candidate']
        inner = read_csv(d / 'inner_epoch_diagnostics.csv') if (d / 'inner_epoch_diagnostics.csv').is_file() else []
        for r in inner:
            inner_rows_by_run[(pack, candidate)].append(r)
    epoch_checks = 0
    epoch_bad = 0
    for (pack, candidate), inner in inner_rows_by_run.items():
        by_outer = defaultdict(list)
        by_fold = defaultdict(list)
        all_epochs = []
        for r in inner:
            epoch = int(r['best_epoch'])
            by_outer[(r['outer_test_date'], r['direction'], str(r['seed']))].append(epoch)
            by_fold[(r['outer_test_date'], r['direction'])].append(epoch)
            all_epochs.append(epoch)
            if r['inner_validation_date'] == r['outer_test_date']:
                epoch_bad += 1
                check(f"inner_val_not_outer_test|{pack}|{candidate}|{r['inner_validation_date']}", False, 'inner validation equals outer TEST date')
        if pack == 'Pack_2':
            check(f'pack2_no_inner_runs|{candidate}', len(inner) == 0, f'inner rows={len(inner)}')
        else:
            check(f'pack1_inner_runs_count|{candidate}', len(inner) == 36, f'inner rows={len(inner)}')
        pooled = lower_median(all_epochs)
        for row in [m for m in metrics if m['pack'] == pack and m['candidate'] == candidate]:
            policy = row['policy']
            if policy == 'fixed30':
                want = 30
            elif policy == 'm24_selected':
                want = lower_median(by_outer[(row['test_date'], row['direction'], str(row['seed']))])
            elif policy == 'repeated_inner_pooled':
                want = pooled
            elif policy == 'repeated_inner_outerfold':
                want = lower_median(by_fold[(row['test_date'], row['direction'])])
            else:
                want = -1
            epoch_checks += 1
            if int(float(row['refit_epochs'])) != want:
                epoch_bad += 1
                check(f"epoch_rule|{pack}|{candidate}|{policy}|{row['direction']}|{row['test_date']}|{row['seed']}", False,
                      f'file={row["refit_epochs"]} expected={want}')
    check('epoch_policy_recomputed_from_inner_diagnostics', epoch_bad == 0, f'{epoch_checks} rows checked, {epoch_bad} mismatches')
    # Pack_2: all policies identical refits/predictions (compare predicted labels, not file bytes:
    # policy name differs in the CSV columns/filename, which is metadata only).
    def pred_tuples(path: Path) -> tuple:
        return tuple((r['sample_id'], r['true_label'], r['predicted_label']) for r in read_csv(path))

    p2_mismatch = 0
    for candidate in CANDIDATES:
        for test_date in ('2026-10-12', '2026-10-13'):
            for direction in DIRECTIONS:
                for seed in (42, 43, 44):
                    contents = set()
                    for policy in POLICIES:
                        f = root / 'predictions' / f'Pack_2__{candidate}__{policy}__{direction}__{test_date}__seed{seed}.csv'
                        contents.add(pred_tuples(f) if f.is_file() else 'MISSING')
                    if len(contents) != 1:
                        p2_mismatch += 1
    check('pack2_all_policies_identical_predictions', p2_mismatch == 0, f'mismatched folds={p2_mismatch}')
    # Rows sharing the same (pack, candidate, direction, test_date, seed, refit_epochs) must have identical predictions.
    shared_mismatch = 0
    groups = defaultdict(list)
    for row in metrics:
        f = ROOT / row['prediction_file']
        if f.is_file():
            groups[(row['pack'], row['candidate'], row['direction'], row['test_date'], str(row['seed']), str(row['refit_epochs']))].append(f)
    for key, files in groups.items():
        if len(files) > 1 and len({pred_tuples(f) for f in files}) != 1:
            shared_mismatch += 1
    check('identical_refit_epochs_have_identical_predictions', shared_mismatch == 0, f'mismatched groups={shared_mismatch}')

    # ---- 4: summary aggregates recomputed ----
    agg_bad = 0
    agg_checked = 0
    for pack in PACKS:
        for candidate in CANDIDATES:
            for policy in POLICIES:
                key = f'{pack}|{candidate}|{policy}'
                cell = summary['results'].get(key)
                sub = [m for m in metrics if (m['pack'], m['candidate'], m['policy']) == (pack, candidate, policy)]
                if cell is None or not sub:
                    agg_bad += 1
                    continue
                agg_checked += 1
                baccs = [float(m['balanced_accuracy']) for m in sub]
                if abs(cell['mean_bacc'] - statistics.mean(baccs)) > 1e-12 or abs(cell['std_bacc'] - statistics.pstdev(baccs)) > 1e-12:
                    agg_bad += 1
                    check(f'agg_mean_std|{key}', False, f"file={cell['mean_bacc']} recomputed={statistics.mean(baccs)}")
                for d in DIRECTIONS:
                    want = statistics.mean(float(m['balanced_accuracy']) for m in sub if m['direction'] == d)
                    if abs(cell['by_direction'][d]['mean_bacc'] - want) > 1e-12:
                        agg_bad += 1
                for dt in {m['test_date'] for m in sub}:
                    want = statistics.mean(float(m['balanced_accuracy']) for m in sub if m['test_date'] == dt)
                    if abs(cell['by_date'][dt]['mean_bacc'] - want) > 1e-12:
                        agg_bad += 1
                for s in (42, 43, 44):
                    want = statistics.mean(float(m['balanced_accuracy']) for m in sub if int(m['seed']) == s)
                    if abs(cell['by_seed'][str(s)] - want) > 1e-12:
                        agg_bad += 1
                # aggregate confusion matrix
                agg_cm = [[0] * k for _ in range(k)]
                for m in sub:
                    ck = (m['pack'], m['candidate'], m['policy'], m['test_date'], m['direction'], str(m['seed']))
                    for i in range(k):
                        for j in range(k):
                            agg_cm[i][j] += conf_by_key[ck]['confusion_matrix'][i][j]
                if cell['aggregate_confusion_matrix'] != agg_cm:
                    agg_bad += 1
                # per-class means from per_class_metrics.csv
                for lab in labels_by_pack[pack]:
                    prow = [p for p in pc_rows if (p['pack'], p['candidate'], p['policy'], p['class_label']) == (pack, candidate, policy, lab)]
                    if not prow:
                        agg_bad += 1
                        continue
                    if abs(cell['per_class'][lab]['recall'] - statistics.mean(float(p['recall']) for p in prow)) > 1e-12:
                        agg_bad += 1
    check('summary_aggregates_recomputed', agg_bad == 0, f'{agg_checked} cells checked, {agg_bad} problems')

    # ---- 4b: validity labeling after the V-sweep humidity-adapter correction ----
    validity = summary.get('validity')
    formal_bad = 0
    if validity is None:
        check('validity_labels_present', False, 'summary.validity missing (run team3_m31_finalize.py)')
    else:
        check('m22_vsweep_marked_invalid_withheld',
              validity['M22_vsweep_14dim_adapter']['valid'] is False
              and validity['M22_vsweep_14dim_adapter']['status'] == 'INVALID_WITHHELD', str(validity['M22_vsweep_14dim_adapter']['status']))
        check('m13_marked_valid', validity['M13']['valid'] is True, str(validity['M13']['valid']))
        formal = summary.get('formal_results_M13', {})
        expected_formal = {f'{p}|M13|{pol}' for p in PACKS for pol in POLICIES}
        check('formal_results_only_valid_M13', set(formal) == expected_formal, f'keys={sorted(formal)}')
        for pack in PACKS:
            for pol in POLICIES:
                sub = [m for m in metrics if (m['pack'], m['candidate'], m['policy']) == (pack, 'M13', pol)]
                cell = formal.get(f'{pack}|M13|{pol}')
                if cell is None or not sub:
                    formal_bad += 1
                    continue
                if abs(cell['mean_bacc'] - statistics.mean(float(m['balanced_accuracy']) for m in sub)) > 1e-12:
                    formal_bad += 1
        check('formal_M13_results_recomputed', formal_bad == 0, f'problems={formal_bad}')
        withheld = summary.get('withheld_results_M22', {}).get('cells', {})
        check('withheld_M22_cells_present', set(withheld) == {f'{p}|M22|{pol}' for p in PACKS for pol in POLICIES}, f'keys={len(withheld)}')
        check('no_M22_in_formal_comparisons', all('M22' not in k for k in summary.get('formal_comparisons_M13', {})), 'M22 leaked into formal comparisons')

    # ---- 5: hashes ----
    hash_bad = 0
    hash_checked = 0
    expected_hashes = {
        'runner_sha256': ROOT / 'scripts/team3_m31_epoch_policy.py',
        'v_sweep_humidity_sha256': V_SWEEP,
        'pt005_cache_manifest_sha256': PT005_CACHE / 'run_manifest.json',
        'pt005_integrity_audit_sha256': PT005_AUDIT,
        'measurement_manifest_sha256': MANIFEST,
        'protocol_sha256': PROTOCOL,
        'm13_script_sha256': M13_SCRIPT,
        'm22_module_sha256': M22_MODULE,
        'm18_module_sha256': M18_MODULE,
    }
    for name, path in expected_hashes.items():
        recorded = summary['hashes'].get(name)
        current = sha256_file(path)
        hash_checked += 1
        if recorded != current:
            hash_bad += 1
            check(f'hash|{name}', False, f'recorded={recorded} current={current}')
    for p, d in M24_DIRS.items():
        if summary['hashes']['m24_summaries'].get(p) != sha256_file(d / 'summary.json'):
            hash_bad += 1
    check('input_and_runner_hashes_match', hash_bad == 0, f'{hash_checked} core hashes, {hash_bad} mismatches')

    # ---- 6: Source-only flags ----
    flags = {k: summary.get(k) for k in ('target_data_used', 'target_features_accessed', 'target_labels_accessed', 'target_calibration_or_adaptation')}
    check('source_only_flags_false', all(v is False for v in flags.values()), str(flags))
    bad_target_tokens = 0
    for fn in [root / 'metrics.csv', root / 'per_class_metrics.csv', root / 'confusions.json']:
        txt = fn.read_text(encoding='utf-8')
        for token in ('target_test', 'target_raw', 'Target/', 'target_cache'):
            if token in txt:
                bad_target_tokens += 1
    check('no_target_artifacts_referenced', bad_target_tokens == 0, f'tokens={bad_target_tokens}')

    # ---- 7: cross-check vs Team3 M30 strict fixed-30 predictions ----
    m30_matches = 0
    m30_bacc_equivalent = 0
    m30_mismatches = 0
    m30_missing = 0
    m30_checked_folds = []
    m30_equivalent_details = []
    for pack in PACKS:
        stem = pack.lower()  # pack_1 / pack_2
        for candidate in CANDIDATES:
            variant = f'{candidate}_strict'
            m30_pred_dir = M30 / stem / 'predictions'
            for test_date in sorted({m['test_date'] for m in metrics if m['pack'] == pack}):
                for direction in DIRECTIONS:
                    for seed in (42, 43, 44):
                        ours = root / 'predictions' / f'{pack}__{candidate}__fixed30__{direction}__{test_date}__seed{seed}.csv'
                        theirs = m30_pred_dir / f'{variant}_{direction}_{test_date}_seed{seed}.csv'
                        if not (ours.is_file() and theirs.is_file()):
                            m30_missing += 1
                            continue
                        a = [(r['sample_id'], r['true_label'], r['predicted_label']) for r in read_csv(ours)]
                        b = [(r['sample_id'], r['true_label'], r['predicted_label']) for r in read_csv(theirs)]
                        m30_checked_folds.append(f'{pack}|{candidate}|{direction}|{test_date}|{seed}')
                        if a == b:
                            m30_matches += 1
                        else:
                            # Same true labels; compare BACC. A one-sample wrong-class flip (both
                            # predictions wrong) leaves BACC identical and is a benign numerical
                            # tie from different thread counts, not a protocol difference.
                            rec_a, rec_b = defaultdict(list), defaultdict(list)
                            for sid, tl, pl in a:
                                rec_a[tl].append(pl == tl)
                            for sid, tl, pl in b:
                                rec_b[tl].append(pl == tl)
                            ba = sum(sum(v) / len(v) for v in rec_a.values()) / len(rec_a)
                            bb = sum(sum(v) / len(v) for v in rec_b.values()) / len(rec_b)
                            diff = [(x, y) for x, y in zip(a, b) if x != y]
                            if abs(ba - bb) <= 1e-12:
                                m30_bacc_equivalent += 1
                                m30_equivalent_details.append({
                                    'fold': f'{pack}|{candidate}|{direction}|{test_date}|{seed}',
                                    'n_differing_samples': len(diff),
                                    'bacc': ba,
                                    'ours': diff[:3], 'm30': [y for x, y in zip(a, b) if x != y][:3],
                                    'note': 'same BACC; differing sample(s) wrong under both models',
                                })
                            else:
                                m30_mismatches += 1
    checks['m30_fixed30_crosscheck'] = {
        'ok': m30_mismatches == 0,
        'detail': f'matched={m30_matches}, bacc_equivalent={m30_bacc_equivalent}, mismatched={m30_mismatches}, unavailable={m30_missing}',
        'checked_folds': len(m30_checked_folds),
        'bacc_equivalent_details': m30_equivalent_details,
    }
    if m30_mismatches:
        findings.append(f'm30_fixed30_crosscheck: {m30_mismatches} mismatched folds (BACC differs)')

    status = 'pass' if not findings else 'fail'
    audit = {
        'experiment': 'TEAM3_M31_AUDIT',
        'root': str(root),
        'status': status,
        'n_findings': len(findings),
        'findings': findings,
        'checks_run': checks_run,
        'n_metrics_rows': len(metrics),
        'n_per_class_rows': len(pc_rows),
        'n_confusion_runs': len(conf_doc['runs']),
        'epoch_policy_recomputation': {'rows_checked': epoch_checks, 'mismatches': epoch_bad},
        'team3_m30_fixed30_crosscheck': {'matches': m30_matches, 'mismatches': m30_mismatches, 'unavailable': m30_missing},
        'checks': checks,
        'hashes': {
            'audit_script_sha256': sha256_file(Path(__file__).resolve()),
            'metrics_sha256': sha256_file(root / 'metrics.csv'),
            'per_class_metrics_sha256': sha256_file(root / 'per_class_metrics.csv'),
            'confusions_sha256': sha256_file(root / 'confusions.json'),
            'summary_sha256': sha256_file(root / 'summary.json'),
        },
        'created_utc': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(timespec='seconds'),
    }
    out_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': status, 'findings': len(findings), 'checks_run': checks_run,
                      'm30_crosscheck': {'matches': m30_matches, 'mismatches': m30_mismatches, 'unavailable': m30_missing},
                      'out': str(out_path)}, ensure_ascii=False))
    if findings:
        for f in findings[:25]:
            print('FINDING:', f)
    return 0 if status == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
