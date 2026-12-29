"""Team5 M38b — compact regime/dynamic feature representation for cross-sensor transfer (Source-only research).

Pack_4 PT-005 paired 634 cohort; M24 leave-one-Source-date-out folds; seeds 42/43/44; fixed 30 epochs;
both directions; M22 fixed architecture (packed 7000-d masked input) and shrinkage-LDA control.
No Target access. PT-005 is Q40_UNVERIFIED. Not competition-eligible. Writes only artifacts/team5_m38b/.

Predeclaration: artifacts/team5_m38b/PREREGISTRATION.md (written before any result).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import team2_m27_torch_lda as m27  # noqa: E402
import team2_m28_epoch_ablation as m28  # noqa: E402
import team3_m34_both_sensor_aug as m34  # noqa: E402
import team4_expA_clean14 as expA  # noqa: E402
from src.torch_native.m18_humidity import HUMIDITY_FEATURES  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    M22Model,
    pack_balanced_cross_entropy,
    pack_class_sample_weights,
)

OUT = ROOT / 'artifacts/team5_m38b'
CLEAN_VS_P4 = ROOT / 'reports/team4_data/humidity_Vsweep_clean_14_pack4.csv'
M28_SUMMARY = ROOT / 'artifacts/team2_m28/summary.json'
EXPA_SUMMARY = ROOT / 'artifacts/team4_expA/summary.json'
M34_SUMMARY = ROOT / 'artifacts/team3_m34/summary.json'
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float32)
LOW = GRID < 200.0
HIGH = ~LOW
DIR_NAMES = ('cooling', 'heating')
REGIMES = (('low_lt200', LOW), ('high_ge200', HIGH))
VARIANTS = ('C2_REGIME_DYNAMIC', 'C1_REGIME_STATS', 'C0_CHANNEL_STATS')
PROTOCOLS = ('STRICT', 'AUG_ALL')
# References (read from audited summaries at run time; these are fallbacks only for logging).
REF_STRICT = 0.311973
REF_AUG_ALL = 0.654078


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def metric_payload(y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]) -> dict:
    yt, yp = y_true.tolist(), y_pred.tolist()
    cm = [[0] * 7 for _ in range(7)]
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    pc, recs, f1s = {}, [], []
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


# ---------------------------------------------------------------- compact features
def _stats(vals: torch.Tensor, valid: torch.Tensor, scale: float):
    """Masked mean/std/valid-fraction over last axis. vals [N,17,T], valid bool [N,17,T]."""
    n = valid.sum(dim=-1).to(torch.float32)
    ns = n.clamp(min=1.0)
    mean = (vals * valid).sum(dim=-1) / ns
    var = (((vals - mean.unsqueeze(-1)) ** 2) * valid).sum(dim=-1) / ns
    std = torch.sqrt(var.clamp(min=0.0))
    std = torch.where(n > 1, std, torch.zeros_like(std))
    frac = n / float(scale)
    return mean, std, frac


def build_compact(x: torch.Tensor, mask: torch.Tensor) -> dict[str, tuple[torch.Tensor, list[str]]]:
    """Build C0/C1/C2 compact features from PT-005 X [N,36,100] and mask [N,2,17,100]."""
    N = x.shape[0]
    shared = torch.stack([x[:, 17, :] > 0.5, x[:, 35, :] > 0.5], dim=1)  # [N,2,100]
    c0_parts, c1_parts, extra_parts = [], [], []
    names0, names1, names_extra = [], [], []
    for d in range(2):
        rows = x[:, d * 18:d * 18 + 17, :]
        md = mask[:, d].bool() & shared[:, d].unsqueeze(1)
        mean0, std0, frac0 = _stats(rows, md, 100.0)
        c0_parts.append(torch.stack([mean0, std0, frac0], dim=-1).reshape(N, -1))
        for c in range(17):
            names0 += [f'{DIR_NAMES[d]}_R{c + 1}_mean', f'{DIR_NAMES[d]}_R{c + 1}_std',
                       f'{DIR_NAMES[d]}_R{c + 1}_validfrac']
        means_by_regime = {}
        diff = rows[:, :, 1:] - rows[:, :, :-1]
        for r, (rname, rmask) in enumerate(REGIMES):
            rm = rmask.to(rows.device).view(1, 1, -1)
            m_r = md & rm
            mean_r, std_r, frac_r = _stats(rows, m_r, float(rmask.sum()))
            means_by_regime[r] = mean_r
            c1_parts.append(torch.stack([mean_r, std_r, frac_r], dim=-1).reshape(N, -1))
            for c in range(17):
                names1 += [f'{DIR_NAMES[d]}_{rname}_R{c + 1}_mean', f'{DIR_NAMES[d]}_{rname}_R{c + 1}_std',
                           f'{DIR_NAMES[d]}_{rname}_R{c + 1}_validfrac']
            # relative response per channel vs supported-channel mean + regime global mean
            support = (m_r.sum(dim=-1) > 0).float()
            gmean = (mean_r * support).sum(dim=1, keepdim=True) / support.sum(dim=1, keepdim=True).clamp(min=1.0)
            safe = torch.where(gmean.abs() > 1e-6, gmean, torch.ones_like(gmean))
            rel = torch.where(support.bool() & (gmean.abs() > 1e-6), mean_r / safe, torch.zeros_like(mean_r))
            extra_parts += [rel, gmean]
            names_extra += [f'{DIR_NAMES[d]}_{rname}_R{c + 1}_rel' for c in range(17)]
            names_extra += [f'{DIR_NAMES[d]}_{rname}_global_mean']
            # derivative summaries along temperature index inside this regime
            pair = m_r[:, :, 1:] & m_r[:, :, :-1]
            npair = pair.sum(dim=-1).to(torch.float32)
            nps = npair.clamp(min=1.0)
            signed = (diff * pair).sum(dim=-1) / nps
            absmean = (diff.abs() * pair).sum(dim=-1) / nps
            signed = torch.where(npair > 0, signed, torch.zeros_like(signed))
            absmean = torch.where(npair > 0, absmean, torch.zeros_like(absmean))
            extra_parts += [signed, absmean]
            names_extra += [f'{DIR_NAMES[d]}_{rname}_R{c + 1}_dsigned' for c in range(17)]
            names_extra += [f'{DIR_NAMES[d]}_{rname}_R{c + 1}_dabsmean' for c in range(17)]
        delta = means_by_regime[1] - means_by_regime[0]
        extra_parts.append(delta)
        names_extra += [f'{DIR_NAMES[d]}_R{c + 1}_high_minus_low' for c in range(17)]
    X0 = torch.cat(c0_parts, dim=1)
    X1 = torch.cat(c1_parts, dim=1)
    X2 = torch.cat([X1] + extra_parts, dim=1)
    out = {}
    for name, X, names in (('C0_CHANNEL_STATS', X0, names0), ('C1_REGIME_STATS', X1, names1),
                           ('C2_REGIME_DYNAMIC', X2, names1 + names_extra)):
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32)
        if X.shape[1] != len(names):
            raise RuntimeError(f'{name}: {X.shape[1]} values vs {len(names)} names')
        out[name] = (X, names)
    return out


# ---------------------------------------------------------------- packing into M22 7000-d input
SIG_ROWS = list(range(17)) + list(range(18, 35))


def pack_compact(compact_norm: torch.Tensor):
    K = compact_norm.shape[1]
    if K > 34 * 100:
        raise RuntimeError('compact dim too large for packing')
    N = compact_norm.shape[0]
    x = torch.zeros(N, 36, 100, dtype=torch.float32)
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    m = torch.zeros(N, 2, 17, 100, dtype=torch.bool)
    for j in range(K):
        row = SIG_ROWS[j % 34]
        col = j // 34
        x[:, row, col] = compact_norm[:, j]
        d = 0 if row < 17 else 1
        c = row if row < 17 else row - 18
        m[:, d, c, col] = True
    return x, m


def fit_scaler(compact: torch.Tensor, indices: list[int]):
    tr = compact.index_select(0, torch.tensor(indices, dtype=torch.long))
    mu = tr.mean(dim=0)
    sd = tr.std(dim=0, unbiased=False)
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    return mu, sd


def apply_scaler(compact: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (compact - mu) / sd


def fit_predict_m22(compact_sensor: dict[str, torch.Tensor], data: dict, protocol: str,
                    train_sensor: str, test_sensor: str, train_indices: list[int],
                    test_indices: list[int], seed: int, args) -> dict:
    y = data['y']
    tr = torch.tensor(train_indices, dtype=torch.long)
    te = torch.tensor(test_indices, dtype=torch.long)
    y_tr = y.index_select(0, tr)
    if protocol == 'STRICT':
        hum = data['humidity_by_sensor']  # whole-phase E1 (same as .3120 control)
        mu, sd = fit_scaler(compact_sensor[train_sensor], train_indices)
        x_tr_c = apply_scaler(compact_sensor[train_sensor], mu, sd).index_select(0, tr)
        x_te_c = apply_scaler(compact_sensor[test_sensor], mu, sd).index_select(0, te)
        x_tr, m_tr = pack_compact(x_tr_c)
        x_te, m_te = pack_compact(x_te_c)
        y_train = y_tr
        weights, _ = pack_class_sample_weights(y_train, ['Pack_4'] * len(train_indices))
        h_tr = [hum[train_sensor][i] for i in train_indices]
        h_te = [hum[test_sensor][i] for i in test_indices]
        n = len(train_indices)
    elif protocol == 'AUG_ALL':
        hum = data['humidity_by_sensor_vsweep_clean']  # clean 14-feature V-sweep (same as .6541 control)
        mu1, sd1 = fit_scaler(compact_sensor[train_sensor], train_indices)
        mu2, sd2 = fit_scaler(compact_sensor[test_sensor], train_indices)
        x1 = apply_scaler(compact_sensor[train_sensor], mu1, sd1).index_select(0, tr)
        x2 = apply_scaler(compact_sensor[test_sensor], mu2, sd2).index_select(0, tr)
        x_te_c = apply_scaler(compact_sensor[test_sensor], mu2, sd2).index_select(0, te)
        x_tr_c = torch.cat([x1, x2], dim=0)
        x_tr, m_tr = pack_compact(x_tr_c)
        x_te, m_te = pack_compact(x_te_c)
        y_train = torch.cat([y_tr, y_tr], dim=0)
        weights, _ = pack_class_sample_weights(y_train, ['Pack_4'] * (2 * len(train_indices)))
        h_tr = [hum[train_sensor][i] for i in train_indices] + [hum[test_sensor][i] for i in train_indices]
        h_te = [hum[test_sensor][i] for i in test_indices]
        n = len(train_indices)
    else:
        raise ValueError(protocol)

    hum_means, hum_scales = m34.fit_humidity_scaler(h_tr)
    htr_n = m34.humidity_tensor(h_tr, hum_means, hum_scales)
    hte_n = m34.humidity_tensor(h_te, hum_means, hum_scales)

    torch.manual_seed(seed)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(seed)
    model = M22Model(dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    half = args.batch_size // 2
    for _epoch in range(1, args.fixed_epochs + 1):
        model.train()
        if protocol == 'AUG_ALL':
            perm_s = torch.randperm(n, generator=generator)
            perm_o = torch.randperm(n, generator=generator)
            for start in range(0, n, half):
                i1 = perm_s[start:start + half]
                i2 = perm_o[start:start + half] + n
                idx = torch.cat([i1, i2], dim=0)
                bx = x_tr.index_select(0, idx)
                by = y_train.index_select(0, idx)
                bm = m_tr.index_select(0, idx)
                bh = htr_n.index_select(0, idx)
                bw = weights.index_select(0, idx)
                optimizer.zero_grad(set_to_none=True)
                logits, _gate = model(bx, bh, feature_mask=bm, return_gate=True)
                weighted = F.cross_entropy(logits, by, reduction='none') * bw
                k = int(i1.numel())
                loss = 0.5 * weighted[:k].mean() + 0.5 * weighted[k:].mean()
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError('non-finite sensor-balanced loss')
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        raise FloatingPointError('non-finite gradient')
                optimizer.step()
        else:
            order = torch.randperm(n, generator=generator)
            for start in range(0, n, args.batch_size):
                idx = order[start:start + args.batch_size]
                bx = x_tr.index_select(0, idx)
                by = y_train.index_select(0, idx)
                bm = m_tr.index_select(0, idx)
                bh = htr_n.index_select(0, idx)
                bw = weights.index_select(0, idx)
                optimizer.zero_grad(set_to_none=True)
                logits = model(bx, bh, feature_mask=bm)
                loss = pack_balanced_cross_entropy(logits, by, bw)
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError('non-finite loss')
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        raise FloatingPointError('non-finite gradient')
                optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits = model(x_te, hte_n, feature_mask=m_te)
        pred = logits.argmax(dim=1).cpu()
    return {'pred': pred, 'n_train': int(x_tr.shape[0]), 'n_test': int(x_te.shape[0])}


def aggregate(rows: list[dict], var: str, protocol: str) -> dict:
    sub = [r for r in rows if r['variant'] == var and r['protocol'] == protocol]
    if not sub:
        return {}
    b = [r['balanced_accuracy'] for r in sub]
    mean = sum(b) / len(b)
    std = math.sqrt(sum((v - mean) ** 2 for v in b) / len(b))
    out = {
        'n_runs': len(sub),
        'mean_bacc': mean,
        'std_bacc': std,
        'mean_macro_f1': sum(r['macro_f1'] for r in sub) / len(sub),
        'mean_accuracy': sum(r['accuracy'] for r in sub) / len(sub),
        'by_direction': {}, 'by_date': {},
    }
    for d in ('A_to_B', 'B_to_A'):
        s = [r['balanced_accuracy'] for r in sub if r['direction'] == d]
        out['by_direction'][d] = {'mean_bacc': sum(s) / len(s)}
    for dt in sorted({r['test_date'] for r in sub}):
        s = [r['balanced_accuracy'] for r in sub if r['test_date'] == dt]
        out['by_date'][dt] = {'mean_bacc': sum(s) / len(s)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS))
    ap.add_argument('--protocols', nargs='+', default=list(PROTOCOLS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--fixed-epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--lda-only', action='store_true')
    ap.add_argument('--skip-lda', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    pred_dir = OUT / 'predictions'
    pred_dir.mkdir(exist_ok=True)

    base = m28.pack_data('Pack_4', args.threads)
    cohort_ids = base['common_ids']
    if len(cohort_ids) != 634:
        raise RuntimeError(f'expected 634 cohort, got {len(cohort_ids)}')
    hum_vs, prov_vs = expA.load_clean_humidity(CLEAN_VS_P4, cohort_ids, kind='vsweep',
                                               source_label='Vsweep_clean')
    data = {**base, 'humidity_by_sensor_vsweep_clean': hum_vs}
    print(json.dumps({'stage': 'data_loaded', 'cohort': len(cohort_ids), 'dates': base['unique_dates'],
                      'vsweep_prov': prov_vs, 'e1_source': str(base['humidity_file'])}), flush=True)

    compact = {'A': {}, 'B': {}}
    for sensor in ('A', 'B'):
        built = build_compact(base['x_by_sensor'][sensor], base['mask_by_sensor'][sensor])
        for v, (X, names) in built.items():
            compact[sensor][v] = X
        print(json.dumps({'stage': 'compact_built', 'sensor': sensor,
                          'dims': {v: int(built[v][0].shape[1]) for v in built}}), flush=True)

    # references
    refs = {}
    try:
        m28s = json.loads(M28_SUMMARY.read_text(encoding='utf-8'))
        ag = m28s['fixed30_results']['Pack_4']['aggregates']
        refs['strict_m22_fixed30_raw'] = ag['M22']['mean_bacc']
        refs['strict_m13_fixed30_raw'] = ag['M13']['mean_bacc']
    except Exception as exc:  # pragma: no cover
        refs['m28_error'] = str(exc)
    try:
        expas = json.loads(EXPA_SUMMARY.read_text(encoding='utf-8'))
        refs['aug_all_vsweep_clean_raw'] = expas['results']['AUG_ALL_Vsweep_clean']['mean_bacc']
        refs['strict_e1_clean_raw'] = expas['results']['STRICT_E1_clean']['mean_bacc']
    except Exception as exc:  # pragma: no cover
        refs['expa_error'] = str(exc)
    try:
        m34s = json.loads(M34_SUMMARY.read_text(encoding='utf-8'))
        refs['aug_all_m22_custom4_raw'] = m34s['aggregates']['AUG_ALL_M22']['mean_bacc']
    except Exception as exc:  # pragma: no cover
        refs['m34_error'] = str(exc)
    print(json.dumps({'stage': 'references', 'refs': refs}), flush=True)

    run_manifest = {
        'experiment': 'TEAM5_M38B_COMPACT_REGIME_DYNAMIC_FEATURES',
        'created_utc': utc_now(),
        'scope': 'Source-only research on Pack_4 PT-005 paired 634 cohort; AUG_ALL is NON-STRICT; no Target; Q40_UNVERIFIED; not competition-eligible.',
        'feature_contract': 'PT-005 [36,100] + mask [2,17,100]; grid 168..395 C (100 pts); low <200 C indices 0..13; high >=200 C indices 14..99',
        'variants': {'C0_CHANNEL_STATS': 102, 'C1_REGIME_STATS': 204, 'C2_REGIME_DYNAMIC': 446},
        'protocols': {
            'STRICT': 'M22 fixed-30 strict single-sensor; whole-phase E1 humidity (same as .311973 control); per-dim train standardization',
            'AUG_ALL': 'M22 fixed-30 NON-STRICT both-sensor Source augmentation + per-sensor per-dim norm + sensor-balanced 50/50 batches/equal sensor loss; clean 14-feature V-sweep humidity (same as .654078 control)',
        },
        'folds': 'M24 leave-one-Source-date-out; seeds 42/43/44; directions A_to_B/B_to_A; fixed 30 epochs',
        'refs': refs,
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
        'argv': sys.argv, 'python': platform.python_version(), 'torch': torch.__version__,
    }
    write_json(OUT / 'run_manifest.json', run_manifest)

    run_rows: list[dict] = []
    pc_rows: list[dict] = []
    conf_rows: list[dict] = []
    lda_rows: list[dict] = []
    lda_pc_rows: list[dict] = []
    lda_conf: list[dict] = []
    state_path = OUT / 'state.json'
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding='utf-8'))
        run_rows = st.get('run_rows', [])
        pc_rows = st.get('pc_rows', [])
        conf_rows = st.get('conf_rows', [])
        lda_rows = st.get('lda_rows', [])
        lda_pc_rows = st.get('lda_pc_rows', [])
        lda_conf = st.get('lda_conf', [])
        print(json.dumps({'stage': 'state_resumed', 'run_rows': len(run_rows), 'lda_rows': len(lda_rows)}), flush=True)

    # ---------------- LDA controls (strict single-sensor, deterministic, 6 folds)
    if not args.skip_lda:
        specs = [('LDA_C0', 'C0_CHANNEL_STATS', False), ('LDA_C1', 'C1_REGIME_STATS', False),
                 ('LDA_C2', 'C2_REGIME_DYNAMIC', False), ('LDA_C2_H', 'C2_REGIME_DYNAMIC', True)]
        existing_lda = {r['variant'] for r in lda_rows}
        for lname, var, with_h in specs:
            lname_full = lname + ('_PLUS_VSWEEP14' if with_h else '')
            if lname_full in existing_lda:
                continue
            for test_date in base['unique_dates']:
                tr_idx = [i for i, d in enumerate(base['dates']) if d != test_date]
                te_idx = [i for i, d in enumerate(base['dates']) if d == test_date]
                test_ids = [cohort_ids[i] for i in te_idx]
                for direction, tr_s, te_s in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
                    Xtr = compact[tr_s][var][torch.tensor(tr_idx, dtype=torch.long)]
                    Xte = compact[te_s][var][torch.tensor(te_idx, dtype=torch.long)]
                    if with_h:
                        htr = torch.tensor([hum_vs[tr_s][i] for i in tr_idx], dtype=torch.float32)
                        hte = torch.tensor([hum_vs[te_s][i] for i in te_idx], dtype=torch.float32)
                        Xtr = torch.cat([Xtr, htr], dim=1)
                        Xte = torch.cat([Xte, hte], dim=1)
                    pred, info = m27.torch_lda_fit_predict(Xtr.numpy(), base['y'][tr_idx].numpy(), Xte.numpy())
                    pred_t = torch.tensor(pred, dtype=torch.long)
                    y_test = base['y'].index_select(0, torch.tensor(te_idx, dtype=torch.long))
                    pl = metric_payload(y_test, pred_t, base['class_order'])
                    lname_full = lname + ('_PLUS_VSWEEP14' if with_h else '')
                    path = pred_dir / f'{lname_full}_{direction}_{test_date}.csv'
                    with path.open('w', encoding='utf-8-sig', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                        for sid, t, p in zip(test_ids, y_test.tolist(), pred_t.tolist()):
                            w.writerow([sid, base['class_order'][t], base['class_order'][p], int(t == p)])
                    lda_rows.append({'variant': lname_full, 'family': 'LDA', 'protocol': 'strict_lda',
                                     'test_date': test_date, 'direction': direction, 'n_train': len(tr_idx),
                                     'n_test': len(te_idx), 'n_features': int(Xtr.shape[1]),
                                     'balanced_accuracy': pl['balanced_accuracy'], 'macro_f1': pl['macro_f1'],
                                     'accuracy': pl['accuracy']})
                    for label in base['class_order']:
                        lda_pc_rows.append({'variant': lname_full, 'test_date': test_date, 'direction': direction,
                                            'class_label': label, **pl['per_class'][label]})
                    lda_conf.append({'variant': lname_full, 'test_date': test_date, 'direction': direction,
                                     'labels': list(base['class_order']), 'confusion_matrix': pl['confusion_matrix']})
            print(json.dumps({'stage': 'lda_done', 'variant': lname}), flush=True)

    # ---------------- M22 packed compact runs
    for var in args.variants:
        for protocol in args.protocols:
            t0 = time.perf_counter()
            for test_date in base['unique_dates']:
                tr_idx = [i for i, d in enumerate(base['dates']) if d != test_date]
                te_idx = [i for i, d in enumerate(base['dates']) if d == test_date]
                test_ids = [cohort_ids[i] for i in te_idx]
                for direction, tr_s, te_s in (('A_to_B', 'A', 'B'), ('B_to_A', 'B', 'A')):
                    for seed in args.seeds:
                        res = fit_predict_m22({s: compact[s][var] for s in ('A', 'B')}, data, protocol,
                                              tr_s, te_s, tr_idx, te_idx, seed, args)
                        y_test = base['y'].index_select(0, torch.tensor(te_idx, dtype=torch.long))
                        pred = res['pred'].to(torch.long)
                        pl = metric_payload(y_test, pred, base['class_order'])
                        vname = f'{protocol}_{var}'
                        path = pred_dir / f'{vname}_{direction}_{test_date}_seed{seed}.csv'
                        with path.open('w', encoding='utf-8-sig', newline='') as f:
                            w = csv.writer(f)
                            w.writerow(['sample_id', 'true_label', 'predicted_label', 'correct'])
                            for sid, t, p in zip(test_ids, y_test.tolist(), pred.tolist()):
                                w.writerow([sid, base['class_order'][t], base['class_order'][p], int(t == p)])
                        run_rows.append({'variant': var, 'family': 'M22', 'protocol': protocol,
                                         'pack': 'Pack_4', 'cohort_n': len(cohort_ids), 'test_date': test_date,
                                         'direction': direction, 'seed': seed, 'refit_epochs': args.fixed_epochs,
                                         'n_train': res['n_train'], 'n_test': res['n_test'],
                                         'balanced_accuracy': pl['balanced_accuracy'], 'macro_f1': pl['macro_f1'],
                                         'accuracy': pl['accuracy']})
                        for label in base['class_order']:
                            pc_rows.append({'variant': var, 'protocol': protocol, 'test_date': test_date,
                                            'direction': direction, 'seed': seed, 'class_label': label,
                                            **pl['per_class'][label]})
                        conf_rows.append({'variant': var, 'protocol': protocol, 'test_date': test_date,
                                          'direction': direction, 'seed': seed, 'labels': list(base['class_order']),
                                          'confusion_matrix': pl['confusion_matrix']})
                print(json.dumps({'stage': 'fold_done', 'variant': var, 'protocol': protocol,
                                  'date': test_date, 'elapsed': round(time.perf_counter() - t0, 1)}), flush=True)

    # ---------------- write outputs (append-safe per run)
    def write_csv_new(path: Path, rows: list[dict], fields: list[str]) -> None:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        path.write_text(buf.getvalue(), encoding='utf-8')

    if run_rows:
        write_csv_new(OUT / 'runs.csv', run_rows,
                      ['variant', 'family', 'protocol', 'pack', 'cohort_n', 'test_date', 'direction', 'seed',
                       'refit_epochs', 'n_train', 'n_test', 'balanced_accuracy', 'macro_f1', 'accuracy'])
        write_csv_new(OUT / 'per_class_runs.csv', pc_rows,
                      ['variant', 'protocol', 'test_date', 'direction', 'seed', 'class_label',
                       'precision', 'recall', 'f1', 'support'])
        write_json(OUT / 'confusions.json', conf_rows)
    if lda_rows:
        write_csv_new(OUT / 'lda_runs.csv', lda_rows,
                      ['variant', 'family', 'protocol', 'test_date', 'direction', 'n_train', 'n_test',
                       'n_features', 'balanced_accuracy', 'macro_f1', 'accuracy'])
        write_csv_new(OUT / 'lda_per_class_runs.csv', lda_pc_rows,
                      ['variant', 'test_date', 'direction', 'class_label', 'precision', 'recall', 'f1', 'support'])
        write_json(OUT / 'lda_confusions.json', lda_conf)

    # aggregates
    agg = {}
    for var in sorted({r['variant'] for r in run_rows}):
        for protocol in sorted({r['protocol'] for r in run_rows if r['variant'] == var}):
            a = aggregate(run_rows, var, protocol)
            if not a:
                continue
            vname = f'{protocol}_{var}'
            sub = [r for r in run_rows if r['variant'] == var and r['protocol'] == protocol]
            # pooled per-class + confusion
            cm = [[0] * 7 for _ in range(7)]
            for r in sub:
                c = next(x for x in conf_rows if x['variant'] == var and x['protocol'] == protocol
                         and x['test_date'] == r['test_date'] and x['direction'] == r['direction']
                         and x['seed'] == r['seed'])
                for i in range(7):
                    for j in range(7):
                        cm[i][j] += c['confusion_matrix'][i][j]
            pc = metric_payload(torch.zeros(1), torch.zeros(1), base['class_order'])  # placeholder unused
            labels = base['class_order']
            per_class = {}
            for c in range(7):
                tp = cm[c][c]
                a_ = sum(cm[c])
                pr = sum(cm[r][c] for r in range(7))
                rec = tp / a_ if a_ else 0.0
                prec = tp / pr if pr else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                per_class[labels[c]] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': a_}
            agg[vname] = {**a, 'pooled_per_class': per_class,
                          'pooled_confusion_matrix': cm,
                          'delta_vs_control': (a['mean_bacc'] - (refs.get('aug_all_vsweep_clean_raw', REF_AUG_ALL)
                                                                  if protocol == 'AUG_ALL' else
                                                                  refs.get('strict_m22_fixed30_raw', REF_STRICT)))}
    if lda_rows:
        for lname in sorted({r['variant'] for r in lda_rows}):
            sub = [r for r in lda_rows if r['variant'] == lname]
            cm = [[0] * 7 for _ in range(7)]
            for r in sub:
                c = next(x for x in lda_conf if x['variant'] == lname and x['test_date'] == r['test_date']
                         and x['direction'] == r['direction'])
                for i in range(7):
                    for j in range(7):
                        cm[i][j] += c['confusion_matrix'][i][j]
            labels = base['class_order']
            per_class = {}
            for c in range(7):
                tp = cm[c][c]
                a_ = sum(cm[c])
                pr = sum(cm[r][c] for r in range(7))
                rec = tp / a_ if a_ else 0.0
                prec = tp / pr if pr else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                per_class[labels[c]] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': a_}
            b = [r['balanced_accuracy'] for r in sub]
            mean = sum(b) / len(b)
            agg[lname] = {'n_runs': len(sub), 'mean_bacc': mean,
                          'std_bacc': math.sqrt(sum((v - mean) ** 2 for v in b) / len(b)),
                          'mean_macro_f1': sum(r['macro_f1'] for r in sub) / len(sub),
                          'mean_accuracy': sum(r['accuracy'] for r in sub) / len(sub),
                          'by_direction': {d: {'mean_bacc': sum(r['balanced_accuracy'] for r in sub
                                                              if r['direction'] == d) / len([r for r in sub if r['direction'] == d])}
                                           for d in ('A_to_B', 'B_to_A')},
                          'by_date': {dt: {'mean_bacc': sum(r['balanced_accuracy'] for r in sub if r['test_date'] == dt)
                                           / len([r for r in sub if r['test_date'] == dt])}
                                      for dt in sorted({r['test_date'] for r in sub})},
                          'pooled_per_class': per_class, 'pooled_confusion_matrix': cm}

    summary = {
        'experiment': 'TEAM5_M38B_COMPACT_REGIME_DYNAMIC_FEATURES',
        'created_utc': utc_now(),
        'scope': 'Source-only research, Pack_4 PT-005 634; AUG_ALL is NON-STRICT; no Target; Q40_UNVERIFIED; not competition-eligible.',
        'references': refs,
        'aggregates': agg,
        'decision_rule': {'beats_both_sensor': 'AUG_ALL mean BACC > 0.654078', 'beats_strict': 'STRICT mean BACC > 0.311973',
                          'material_gain': '>= +0.01 BACC'},
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'target_data_used': False, 'target_features_accessed': False, 'target_labels_accessed': False,
        'target_calibration_or_adaptation': False, 'q40_status': 'Q40_UNVERIFIED', 'competition_eligible': False,
    }
    write_json(OUT / 'summary.json', summary)
    write_json(state_path, {'run_rows': run_rows, 'pc_rows': pc_rows, 'conf_rows': conf_rows,
                            'lda_rows': lda_rows, 'lda_pc_rows': lda_pc_rows, 'lda_conf': lda_conf})
    print(json.dumps({'stage': 'complete', 'agg': {k: round(v['mean_bacc'], 6) for k, v in agg.items()},
                      'elapsed': round(time.perf_counter() - started, 1)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
