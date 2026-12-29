"""M33 (Team 3, ML Researcher A): class/direction failures and cheap improvements on PT-005 fixed-30.

Runs M22 (E1/M24 14-feature Source humidity) and M13 (no humidity) on PT-005
features, fixed 30 epochs, seeds 42/43/44, M24/M26 date folds:
  * single-seed, seed-ensemble (mean logits), M22 last-3-epoch checkpoint/logit averaging;
  * source-TRAIN-only prior/logit adjustment: logits - tau*log(prior_train), tau in {0, 0.5, 1.0}
    (predeclared, no outer-TEST tuning);
  * compare M22 vs M13 and A->B vs B->A; per-class precision/recall/F1/confusion.
PT-005 M22/M13 only (PT-004 is elsewhere). No Target; Q40_UNVERIFIED.
Output: artifacts/team3_m33/.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m18_humidity import (  # noqa: E402
    fit_humidity_scaler, humidity_tensor, humidity_values_from_row,
)
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA, M22Model, pack_balanced_cross_entropy, pack_class_sample_weights,
)
from src.torch_native.normalization import apply_normalizer, fit_normalizer  # noqa: E402
from src.torch_native.training import TrainingConfig, train_source_model  # noqa: E402

import team_m25_pt005_vs_pt004_runner as p5  # noqa: E402

OUT_DEFAULT = ROOT / "artifacts/team3_m33"
PT005_CACHE = p5.PT005_CACHE_DEFAULT
MANIFEST_DIR = ROOT / "data/processed/pt004_7class_pack_manifests"
M24 = {
    "Pack_3": ROOT / "artifacts/m24_pack3_m22_packlocal_source_cv_20261228",
    "Pack_4": ROOT / "artifacts/m24_pack_4_m22_packlocal_source_cv_20261228",
}
SEEDS = (42, 43, 44)
TAUS = (0.0, 0.5, 1.0)
EPOCHS = 30
BATCH = 128
SNAP_EPOCHS = (24, 27, 30)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def m24_ids(pack: str) -> set[str]:
    ids = set()
    for path in (M24[pack] / "predictions").glob("*.csv"):
        ids.update(r["sample_id"] for r in read_csv(path))
    return ids


def load_pack(pack: str, cohort: str) -> dict:
    manifest = {
        r["sample_id"]: r for r in read_csv(MANIFEST_DIR / f"{pack}.csv")
        if r.get("primary_cv_eligible", "").strip().lower() == "true"
    }
    records = p5.load_pt005_records(PT005_CACHE, pack)
    paired = sorted(sid for sid in manifest if (sid, "A") in records and (sid, "B") in records)
    if cohort == "common":
        paired = sorted(set(paired) & m24_ids(pack))
    labels = pack_class_order(pack)
    label_index = {name: i for i, name in enumerate(labels)}
    y = [label_index[manifest[sid]["class_label"]] for sid in paired]
    dates = [manifest[sid]["measurement_date"] for sid in paired]
    # E1/M24 14-feature humidity: M24 CSV + rebuilt PT-005-only rows (if any)
    hum_rows = {}
    for row in read_csv(sorted((M24[pack] / "humidity").glob("*_source_only_humidity_features.csv"))[0]):
        hum_rows[(row["sample_id"], row["sensor"])] = humidity_values_from_row(row)
    extra = sorted((ROOT / "artifacts/team_m25_ml_20261229").glob(
        f"pt005_vs_pt004/*/{pack.lower()}_pt005_extra_humidity_features.csv"))
    if extra:
        for row in read_csv(extra[0]):
            hum_rows[(row["sample_id"], row["sensor"])] = humidity_values_from_row(row)
    x_by_sensor, mask_by_sensor, hum_by_sensor = {"A": [], "B": []}, {"A": [], "B": []}, {"A": [], "B": []}
    missing = 0
    for sensor in ("A", "B"):
        for sid in paired:
            fx, mx = p5.load_pt005_pair(PT005_CACHE, records, sid, sensor)
            x_by_sensor[sensor].append(fx)
            mask_by_sensor[sensor].append(mx)
            row = hum_rows.get((sid, sensor))
            if row is None:
                missing += 1
                hum_by_sensor[sensor].append([0.0] * 14)
            else:
                hum_by_sensor[sensor].append(row)
    x_by_sensor = {s: torch.stack(v) for s, v in x_by_sensor.items()}
    mask_by_sensor = {s: torch.stack(v) for s, v in mask_by_sensor.items()}
    return {"pack": pack, "ids": paired, "y": torch.tensor(y, dtype=torch.long), "dates": dates,
            "labels": labels, "x": x_by_sensor, "mask": mask_by_sensor,
            "hum": hum_by_sensor, "missing_humidity": missing,
            "cohort_by_date": dict(Counter(dates))}


def m22_logits(x_tr, y_tr, mask_tr, hum_tr, x_te, mask_te, hum_te, pack, seed, snap_epochs):
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    weights, _ = pack_class_sample_weights(y_tr, [pack] * int(y_tr.numel()), alpha=M22_ALPHA)
    norm = fit_normalizer(x_tr, feature_mask=mask_tr)
    xn = apply_normalizer(x_tr, norm, feature_mask=mask_tr)
    hum_means, hum_scales = fit_humidity_scaler(hum_tr)
    hn = humidity_tensor(hum_tr, hum_means, hum_scales)
    xte_n = apply_normalizer(x_te, norm, feature_mask=mask_te)
    hte_n = humidity_tensor(hum_te, hum_means, hum_scales)
    model = M22Model(dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    snapshots = {}
    n = xn.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            opt.zero_grad(set_to_none=True)
            logits, _ = model(xn.index_select(0, idx), hn.index_select(0, idx),
                              feature_mask=mask_tr.index_select(0, idx), return_gate=True)
            loss = pack_balanced_cross_entropy(logits, y_tr.index_select(0, idx), weights.index_select(0, idx))
            loss.backward()
            opt.step()
        if epoch in snap_epochs:
            model.eval()
            with torch.inference_mode():
                snapshots[epoch] = model(xte_n, hte_n, feature_mask=mask_te).clone()
    return snapshots


def m13_logits(x_tr, y_tr, mask_tr, x_te, mask_te, pack, labels, sensor, seed):
    result = train_source_model(
        x_tr, y_tr, pack=pack, class_order=labels, sensor=sensor,
        preprocessing_version="m13_pt004_source_cache_q40_unverified",
        config=TrainingConfig(max_epochs=EPOCHS, batch_size=BATCH, learning_rate=1e-3,
                              weight_decay=1e-4, dropout=0.2, patience=6, seed=seed),
        feature_mask=mask_tr, device="cpu",
    )
    with torch.inference_mode():
        xte_n = apply_normalizer(x_te, result.normalizer, feature_mask=mask_te)
        logits = result.model(xte_n, feature_mask=mask_te)
    return {EPOCHS: logits}


# set in main
epochs = EPOCHS


def evaluate(logits: torch.Tensor, y: torch.Tensor, labels: tuple[str, ...]) -> dict:
    pred = logits.argmax(dim=1)
    k = 7
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t][p] += 1
    support = [sum(r) for r in cm]
    predicted = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    rec = [cm[i][i] / support[i] if support[i] else 0.0 for i in range(k)]
    prec = [cm[j][j] / predicted[j] if predicted[j] else 0.0 for j in range(k)]
    f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0 for i in range(k)]
    n = sum(support)
    return {
        "bacc": sum(rec) / k, "macro_f1": sum(f1) / k,
        "accuracy": sum(cm[i][i] for i in range(k)) / n if n else 0.0,
        "per_class_recall": {labels[i]: rec[i] for i in range(k)},
        "per_class_precision": {labels[i]: prec[i] for i in range(k)},
        "per_class_f1": {labels[i]: f1[i] for i in range(k)},
        "support": {labels[i]: support[i] for i in range(k)},
        "predicted_counts": {labels[i]: predicted[i] for i in range(k)},
        "confusion_matrix": cm, "n": n,
    }


def save_preds(out: Path, pack: str, model: str, method: str, tau: float, direction: str,
               test_date: str, seed, ids_te: list[str], yte: torch.Tensor, pred: list[int],
               labels: tuple[str, ...]) -> None:
    tag = "ens" if seed is None else f"seed{seed}"
    path = out / "predictions" / f"{pack}_{model}_{method}_tau{tau}_{direction}_{test_date}_{tag}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["sample_id", "true_label", "predicted_label", "correct"])
        for sid, yt, yp in zip(ids_te, yte.tolist(), pred):
            w.writerow([sid, labels[yt], labels[yp], int(yt == yp)])


def apply_tau(logits: torch.Tensor, y_train: torch.Tensor, tau: float) -> torch.Tensor:
    if tau == 0.0:
        return logits
    counts = torch.tensor([int((y_train == c).sum()) for c in range(7)], dtype=torch.float64)
    prior = counts / int(y_train.numel())
    return logits.double() - tau * torch.log(prior)[None, :]


def main() -> None:
    global epochs
    parser = argparse.ArgumentParser(description="M33 fixed-30 ensemble/prior experiments")
    parser.add_argument("--packs", nargs="+", default=["Pack_4", "Pack_3"], choices=("Pack_3", "Pack_4"))
    parser.add_argument("--cohorts", nargs="+", default=["pt005", "common"],
                        help="cohort per pack in order: Pack_4 pt005(634) / Pack_3 common(1024)")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    epochs = args.epochs
    torch.set_num_threads(max(1, args.threads))
    t0 = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)

    cohorts_config = list(zip(args.packs, args.cohorts))
    runs, per_class_rows = [], []
    confusions = {}
    cohorts = {}
    parity = []
    for pack, cohort in cohorts_config:
        data = load_pack(pack, cohort)
        y, dates, labels = data["y"], data["dates"], data["labels"]
        ids = data["ids"]
        unique_dates = sorted(set(dates))
        cohorts[pack] = {
            "cohort": cohort, "n": len(data["ids"]), "by_date": data["cohort_by_date"],
            "by_class": {lab: int((y == i).sum()) for i, lab in enumerate(labels)},
            "missing_humidity": data["missing_humidity"],
            "humidity": "E1/M24 14-feature Source humidity (M18 schema; M24 rebuilt from Pack raw CSVs + PT-005-only rows); V-sweep-only not used for M22 because M22 requires the 14-feature schema",
            "feature_source": "PT-005 paired V-cycle Source cache 50d14f5d67895cc3",
        }
        for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            X, M, H = data["x"][tr_s], data["mask"][tr_s], data["hum"][tr_s]
            Xt, Mt, Ht = data["x"][te_s], data["mask"][te_s], data["hum"][te_s]
            for test_date in unique_dates:
                tr = [i for i, d in enumerate(dates) if d != test_date]
                te = [i for i, d in enumerate(dates) if d == test_date]
                if len(set(y[tr].tolist())) != 7 or len(set(y[te].tolist())) != 7:
                    raise RuntimeError(f"{pack} {test_date} fold missing classes")
                ytr = y[torch.tensor(tr)]
                yte = y[torch.tensor(te)]
                x_tr = X[torch.tensor(tr)]; m_tr = M[torch.tensor(tr)]; h_tr = [H[i] for i in tr]
                x_te = Xt[torch.tensor(te)]; m_te = Mt[torch.tensor(te)]; h_te = [Ht[i] for i in te]
                # --- M22 ---
                snaps = {}
                for seed in SEEDS:
                    snaps[seed] = m22_logits(x_tr, ytr, m_tr, h_tr, x_te, m_te, h_te, pack, seed, SNAP_EPOCHS)
                # parity: epoch-30 M22 vs earlier M22 fixed-30 predictions (if artifact exists)
                fixed_dir = ROOT / "artifacts/team_m25_ml_20261229/pt005_vs_pt004"
                probe = {
                    "Pack_4": fixed_dir / f"p4_pt005_634_m22_fixed/predictions/M22_{direction}_{test_date}_seed{{seed}}_ep30.csv",
                    "Pack_3": None,
                }
                if probe.get(pack) is not None:
                    for seed in SEEDS:
                        path = Path(str(probe[pack]).format(seed=seed))
                        if path.is_file():
                            ref = [r["predicted_label"] for r in read_csv(path)]
                            mine = [labels[i] for i in snaps[seed][30].argmax(dim=1).tolist()]
                            parity.append({"pack": pack, "direction": direction, "test_date": test_date,
                                           "seed": seed, "identical": int(sum(a == b for a, b in zip(ref, mine))),
                                           "n": len(ref)})
                logit_sets = {}
                for seed in SEEDS:
                    logit_sets[f"single_seed{seed}"] = snaps[seed][30]
                logit_sets["seed_ens"] = torch.stack([snaps[s][30] for s in SEEDS]).mean(dim=0)
                ckpt = {s: torch.stack([snaps[s][e] for e in SNAP_EPOCHS]).mean(dim=0) for s in SEEDS}
                for seed in SEEDS:
                    logit_sets[f"ckpt_seed{seed}"] = ckpt[seed]
                logit_sets["ckpt_seed_ens"] = torch.stack([ckpt[s] for s in SEEDS]).mean(dim=0)
                for key, logits in logit_sets.items():
                    model = "M22"
                    if key.startswith("single"):
                        method, seed = "single", int(key.replace("single_seed", ""))
                    elif key == "seed_ens":
                        method, seed = "seed_ens", None
                    elif key.startswith("ckpt_seed") and key != "ckpt_seed_ens":
                        method, seed = "ckpt_avg", int(key.replace("ckpt_seed", ""))
                    else:
                        method, seed = "ckpt_seed_ens", None
                    for tau in TAUS:
                        adj = apply_tau(logits, ytr, tau).float()
                        payload = evaluate(adj, yte, labels)
                        save_preds(out, pack, model, method, tau, direction, test_date, seed,
                                   [ids[i] for i in te], yte, adj.argmax(dim=1).tolist(), labels)
                        runs.append({"pack": pack, "model": model, "method": method, "tau": tau,
                                     "direction": direction, "test_date": test_date, "seed": seed,
                                     "n_train": len(tr), "n_test": len(te), **payload})
                # --- M13 ---
                m13_snaps = {}
                for seed in SEEDS:
                    m13_snaps[seed] = m13_logits(x_tr, ytr, m_tr, x_te, m_te, pack, labels, tr_s, seed)
                logit_sets = {f"single_seed{s}": m13_snaps[s][EPOCHS] for s in SEEDS}
                logit_sets["seed_ens"] = torch.stack([m13_snaps[s][EPOCHS] for s in SEEDS]).mean(dim=0)
                for key, logits in logit_sets.items():
                    if key.startswith("single"):
                        method, seed = "single", int(key.replace("single_seed", ""))
                    else:
                        method, seed = "seed_ens", None
                    for tau in TAUS:
                        adj = apply_tau(logits, ytr, tau).float()
                        payload = evaluate(adj, yte, labels)
                        save_preds(out, pack, "M13", method, tau, direction, test_date, seed,
                                   [ids[i] for i in te], yte, adj.argmax(dim=1).tolist(), labels)
                        runs.append({"pack": pack, "model": "M13", "method": method, "tau": tau,
                                     "direction": direction, "test_date": test_date, "seed": seed,
                                     "n_train": len(tr), "n_test": len(te), **payload})
                print(json.dumps({"stage": "fold_done", "pack": pack, "direction": direction,
                                  "test_date": test_date, "n_test": len(te),
                                  "M22_seed_ens_raw": round(next(r["bacc"] for r in runs if r["pack"] == pack and r["model"] == "M22" and r["method"] == "seed_ens" and r["tau"] == 0.0 and r["test_date"] == test_date and r["direction"] == direction), 4),
                                  "M22_single_raw_mean": round(statistics.mean(r["bacc"] for r in runs if r["pack"] == pack and r["model"] == "M22" and r["method"] == "single" and r["tau"] == 0.0 and r["test_date"] == test_date and r["direction"] == direction), 4),
                                  "M13_seed_ens_raw": round(next(r["bacc"] for r in runs if r["pack"] == pack and r["model"] == "M13" and r["method"] == "seed_ens" and r["tau"] == 0.0 and r["test_date"] == test_date and r["direction"] == direction), 4)}), flush=True)

    # aggregate: per (pack, model, method, tau, direction) across dates; plus direction ALL
    agg = {}
    for r in runs:
        for dkey in (r["direction"], "ALL"):
            key = (r["pack"], r["model"], r["method"], r["tau"], dkey)
            agg.setdefault(key, []).append(r)
    summary = {}
    for key, rows in agg.items():
        pack, model, method, tau, dkey = key
        cm = [[0] * 7 for _ in range(7)]
        for r in rows:
            for i in range(7):
                for j in range(7):
                    cm[i][j] += r["confusion_matrix"][i][j]
        labels = pack_class_order(pack)
        support = [sum(x) for x in cm]
        predicted = [sum(cm[i][j] for i in range(7)) for j in range(7)]
        rec = [cm[i][i] / support[i] if support[i] else 0.0 for i in range(7)]
        prec = [cm[j][j] / predicted[j] if predicted[j] else 0.0 for j in range(7)]
        f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0 for i in range(7)]
        name = f"{pack}|{model}|{method}|tau{tau}|{dkey}"
        entry = {
            "n_runs": len(rows),
            "mean_bacc": statistics.mean(r["bacc"] for r in rows),
            "std_bacc": statistics.pstdev([r["bacc"] for r in rows]) if len(rows) > 1 else 0.0,
            "mean_macro_f1": statistics.mean(r["macro_f1"] for r in rows),
            "mean_accuracy": statistics.mean(r["accuracy"] for r in rows),
            "pooled_bacc": sum(rec) / 7,
            "pooled_macro_f1": sum(f1) / 7,
            "pooled_per_class_recall": {labels[i]: rec[i] for i in range(7)},
            "pooled_per_class_precision": {labels[i]: prec[i] for i in range(7)},
            "pooled_per_class_f1": {labels[i]: f1[i] for i in range(7)},
            "pooled_support": {labels[i]: support[i] for i in range(7)},
            "pooled_predicted_counts": {labels[i]: predicted[i] for i in range(7)},
            "confusion_matrix": cm,
        }
        seeds = sorted({r["seed"] for r in rows if r["seed"] is not None})
        if seeds:
            entry["by_seed"] = {str(s): statistics.mean(r["bacc"] for r in rows if r["seed"] == s) for s in seeds}
            entry["seed_spread"] = max(entry["by_seed"].values()) - min(entry["by_seed"].values())
        else:
            entry["seed_spread"] = None
        summary[name] = entry

    # references
    references = {
        "M24_PT004_P4_M22_selected": 0.182643053646455, "M24_PT004_P4_M13_selected": 0.19054305409454997,
        "M25_PT005_634_P4_M22_selected": 0.24790729423082364, "M25_PT005_634_P4_M13_selected": 0.2177058239120564,
        "M25_PT005_634_P4_M22_fixed30": 0.312000, "M25_PT005_634_P4_M13_selected_note": "no PT005 fixed-30 M13 reference before M33",
        "M24_PT004_P3_M22_selected": 0.369682, "M24_PT004_P3_M13_selected": 0.300937,
        "M25_PT005_1024_P3_M22_selected": 0.343779, "M25_PT005_1024_P3_M13_selected": 0.277288,
        "M27_PT005_vsweep_P4_torch_lda": 0.384685, "M27_PT005_vsweep_P3_torch_lda": 0.205193,
    }
    payload = {
        "experiment": "TEAM3_M33_PT005_FIXED30_ENSEMBLE_PRIOR",
        "scope": "Source-only research; PT-005; Q40_UNVERIFIED; not competition-eligible; no Target access.",
        "cohorts": cohorts,
        "humidity": "E1/M24 14-feature Source humidity (M18 schema; rebuilt from Pack raw CSVs; PT-005-only rows from M24 extractor). V-sweep-only v_h_* not used for M22/M13 because M22 requires 14 features.",
        "protocol": "fixed 30 epochs (no inner early stop), batch 128, lr 1e-3, wd 1e-4, dropout 0.2; seeds 42/43/44; M24/M26 leave-one-date-out folds; both directions; prior/logit adjustment logits - tau*log(prior_train), tau in {0,0.5,1.0} predeclared, prior from outer TRAIN only; no outer-TEST tuning.",
        "methods": {
            "single": "epoch-30 logits per seed",
            "seed_ens": "mean epoch-30 logits over seeds 42/43/44",
            "ckpt_avg": "M22 only: per-seed mean logits over epochs 24,27,30",
            "ckpt_seed_ens": "M22 only: seed mean of ckpt_avg logits",
        },
        "parity_m22_fixed30_vs_M25": {
            "folds_checked": len(parity),
            "all_identical": all(p["identical"] == p["n"] for p in parity) if parity else None,
            "rows": parity,
        },
        "summary": summary,
        "references": references,
        "target_data_used": False, "target_features_accessed": False,
        "target_labels_accessed": False, "target_calibration_or_adaptation": False,
        "q40_status": "Q40_UNVERIFIED", "competition_eligible": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "confusions.json").write_text(json.dumps(
        {k: {"confusion_matrix": v["confusion_matrix"],
             "per_class_recall": v["pooled_per_class_recall"],
             "per_class_precision": v["pooled_per_class_precision"],
             "predicted_counts": v["pooled_predicted_counts"]} for k, v in summary.items()},
        ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "runs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["pack", "model", "method", "tau", "direction", "test_date", "seed", "n_train", "n_test",
                  "bacc", "macro_f1", "accuracy"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k) for k in fields})
    with (out / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["pack", "model", "method", "tau", "direction", "class", "precision", "recall", "f1", "support", "predicted"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for key, v in summary.items():
            pack, model, method, tau, dkey = key.split("|")
            tau = float(tau.replace("tau", ""))
            for c in pack_class_order(pack):
                w.writerow({"pack": pack, "model": model, "method": method, "tau": tau,
                            "direction": dkey, "class": c,
                            "precision": v["pooled_per_class_precision"][c],
                            "recall": v["pooled_per_class_recall"][c],
                            "f1": v["pooled_per_class_f1"][c],
                            "support": v["pooled_support"][c],
                            "predicted": v["pooled_predicted_counts"][c]})
    # concise stdout
    for key in sorted(summary):
        v = summary[key]
        if key.endswith("|ALL"):
            print(f"{key}: mean_bacc={v['mean_bacc']:.6f} pooled_bacc={v['pooled_bacc']:.6f} "
                  f"macroF1={v['mean_macro_f1']:.4f} seed_spread={v['seed_spread']}")
    print(json.dumps({"parity": payload["parity_m22_fixed30_vs_M25"]["all_identical"],
                      "folds": payload["parity_m22_fixed30_vs_M25"]["folds_checked"],
                      "elapsed": payload["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
