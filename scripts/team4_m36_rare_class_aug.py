"""M36 (Team 4, ML Researcher A): one predeclared rare-class intervention on M34 AUG_ALL (P4 both-sensor).

Intervention (predeclared, source-TRAIN only): multiply M22 class-balanced per-sample
weights by beta=1.5 for rare classes Analyte_1, Analyte_2, Analyte_5, then renormalize
weights to mean 1. No oversampling, no focal loss, no outer-TEST tuning.
Protocol = M34 AUG_ALL: both-sensor Source augmentation (fit on BOTH sensors of
Source-train dates), PT-005, V-sweep-only 4-dim humidity (slots 0-3 of 14-dim encoder),
per-sensor train-fitted normalization, sensor-stratified 50/50 batches + per-batch equal
sensor loss, M22, fixed 30 epochs, seeds 42/43/44, M24 date folds, Pack_4 634.
Controls: AUG_ALL .657111 (M34 artifact; reused read-only), STRICT_E1_M22 .311973.
NON-STRICT both-sensor protocol; no Target; Q40_UNVERIFIED.
Output: artifacts/team4_m36/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import team3_m34_both_sensor_aug as m34  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import M22_ALPHA, M22Model, pack_class_sample_weights  # noqa: E402
from src.torch_native.m18_humidity import fit_humidity_scaler, humidity_tensor  # noqa: E402
from src.torch_native.normalization import apply_normalizer, fit_normalizer  # noqa: E402

OUT = ROOT / "artifacts/team4_m36"
M34_PRED = ROOT / "artifacts/team3_m34/predictions"
RARE = (1, 2, 5)
BETA = 1.5
EPOCHS = 30
BATCH = 128
SEEDS = (42, 43, 44)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(y_true: list[int], y_pred: list[int], labels: tuple[str, ...]) -> dict:
    k = 7
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    support = [sum(r) for r in cm]
    predicted = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    rec = [cm[i][i] / support[i] if support[i] else 0.0 for i in range(k)]
    prec = [cm[j][j] / predicted[j] if predicted[j] else 0.0 for j in range(k)]
    f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0 for i in range(k)]
    n = sum(support)
    return {"bacc": sum(rec) / k, "macro_f1": sum(f1) / k,
            "accuracy": sum(cm[i][i] for i in range(k)) / n if n else 0.0,
            "per_class_recall": {labels[i]: rec[i] for i in range(k)},
            "per_class_precision": {labels[i]: prec[i] for i in range(k)},
            "per_class_f1": {labels[i]: f1[i] for i in range(k)},
            "support": {labels[i]: support[i] for i in range(k)},
            "predicted_counts": {labels[i]: predicted[i] for i in range(k)},
            "confusion_matrix": cm, "n": n}


def fit_predict(data, spec, direction, train_sensor, test_sensor, train_indices, test_indices, seed, beta):
    h_key = "humidity_by_sensor_vsweep" if spec["humidity"] == "vsweep" else "humidity_by_sensor"
    h_all = data[h_key]
    tr = torch.tensor(train_indices, dtype=torch.long)
    te = torch.tensor(test_indices, dtype=torch.long)
    n = len(train_indices)
    x1 = data["x_by_sensor"][train_sensor].index_select(0, tr)
    m1 = data["mask_by_sensor"][train_sensor].index_select(0, tr)
    x2 = data["x_by_sensor"][test_sensor].index_select(0, tr)
    m2 = data["mask_by_sensor"][test_sensor].index_select(0, tr)
    y_tr = data["y"].index_select(0, tr)
    x_test = data["x_by_sensor"][test_sensor].index_select(0, te)
    m_test = data["mask_by_sensor"][test_sensor].index_select(0, te)
    h1 = [h_all[train_sensor][i] for i in train_indices]
    h2 = [h_all[test_sensor][i] for i in train_indices]
    h_test = [h_all[test_sensor][i] for i in test_indices]
    x_train = torch.cat([x1, x2], dim=0)
    m_train = torch.cat([m1, m2], dim=0)
    y_train = torch.cat([y_tr, y_tr], dim=0)
    h_train = h1 + h2
    weights, _ = pack_class_sample_weights(y_train, ["Pack_4"] * (2 * n), alpha=M22_ALPHA)
    weights = weights.to(dtype=torch.float32)
    if beta != 1.0:
        boost = torch.tensor([beta if c in RARE else 1.0 for c in range(7)], dtype=torch.float32)
        weights = weights * boost.index_select(0, y_train)
        weights = weights / weights.mean()
    # per-sensor train-fitted normalization (AUG_ALL)
    norm_source = fit_normalizer(x1, feature_mask=m1)
    norm_opp = fit_normalizer(x2, feature_mask=m2)
    x1n = apply_normalizer(x1, norm_source, feature_mask=m1)
    x2n = apply_normalizer(x2, norm_opp, feature_mask=m2)
    x_test_n = apply_normalizer(x_test, norm_opp, feature_mask=m_test)
    x_train_n = torch.cat([x1n, x2n], dim=0)
    hum_means, hum_scales = fit_humidity_scaler(h_train)
    hum_train_n = humidity_tensor(h_train, hum_means, hum_scales)
    hum_test_n = humidity_tensor(h_test, hum_means, hum_scales)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    model = M22Model(dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    half = BATCH // 2
    for _epoch in range(1, EPOCHS + 1):
        model.train()
        perm_source = torch.randperm(n, generator=gen)
        perm_opp = torch.randperm(n, generator=gen)
        for start in range(0, n, half):
            i1 = perm_source[start:start + half]
            i2 = perm_opp[start:start + half] + n
            idx = torch.cat([i1, i2], dim=0)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(x_train_n.index_select(0, idx), hum_train_n.index_select(0, idx),
                              feature_mask=m_train.index_select(0, idx), return_gate=True)
            weighted = F.cross_entropy(logits, y_train.index_select(0, idx), reduction="none") * weights.index_select(0, idx)
            k = int(i1.numel())
            loss = 0.5 * weighted[:k].mean() + 0.5 * weighted[k:].mean()
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        logits, _ = model(x_test_n, hum_test_n, feature_mask=m_test, return_gate=True)
        pred = logits.argmax(dim=1).tolist()
    return pred, weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    t0 = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)
    data = m34.load_pack4(args.threads)
    labels = data["class_order"]
    labels_short = [c.split("::")[-1] for c in labels]
    spec_all = {"mode": "aug", "humidity": "vsweep", "norm": "per_sensor", "sampling": "sensor_balanced",
                "sensor_weight": "equal", "protocol": "NON_STRICT"}
    dates = data["unique_dates"]
    runs = []
    parity = []
    for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        for test_date in dates:
            tr = [i for i, d in enumerate(data["dates"]) if d != test_date]
            te = [i for i, d in enumerate(data["dates"]) if d == test_date]
            ids_te = [data["common_ids"][i] for i in te]
            y_te = [int(data["y"][i]) for i in te]
            for seed in SEEDS:
                pred, weights = fit_predict(data, spec_all, direction, tr_s, te_s, tr, te, seed, args.beta)
                # parity: beta=1.0 one fold vs M34 AUG_ALL
                if args.beta == 1.0 and (direction, test_date, seed) == ("A_to_B", "2026-10-19", 42):
                    ref = read_csv(M34_PRED / f"AUG_ALL_M22_{direction}_{test_date}_seed{seed}.csv")
                    parity.append({"n": len(ref), "identical": sum(1 for r, p in zip(ref, pred) if r["predicted_label"] == labels[p])})
                p = {"pack": "Pack_4", "variant": f"AUG_ALL_RARE{args.beta}", "beta": args.beta,
                     "direction": direction, "test_date": test_date, "seed": seed,
                     "n_train": 2 * len(tr), "n_test": len(te), **evaluate(y_te, pred, labels)}
                runs.append(p)
                with (out / "predictions" / f"AUG_ALL_RARE{args.beta}_M22_{direction}_{test_date}_seed{seed}.csv").open(
                        "w", encoding="utf-8-sig", newline="") as stream:
                    w = csv.writer(stream)
                    w.writerow(["sample_id", "true_label", "predicted_label", "correct"])
                    for sid, yt, yp in zip(ids_te, y_te, pred):
                        w.writerow([sid, labels[yt], labels[yp], int(yt == yp)])
                print(json.dumps({"stage": "fold_done", "direction": direction, "test_date": test_date,
                                  "seed": seed, "bacc": round(p["bacc"], 6)}), flush=True)
    # baseline AUG_ALL metrics from M34 predictions
    base_runs = []
    for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        for test_date in dates:
            te = [i for i, d in enumerate(data["dates"]) if d == test_date]
            ids_te = [data["common_ids"][i] for i in te]
            y_te = [int(data["y"][i]) for i in te]
            for seed in SEEDS:
                ref = read_csv(M34_PRED / f"AUG_ALL_M22_{direction}_{test_date}_seed{seed}.csv")
                refmap = {r["sample_id"]: r["predicted_label"] for r in ref}
                pred = [labels_short.index(refmap[sid].split("::")[-1]) for sid in ids_te]
                base_runs.append({"direction": direction, "test_date": test_date, "seed": seed,
                                  **evaluate(y_te, pred, labels)})
    deltas = []
    for cand, base in zip(runs, base_runs):
        assert (cand["direction"], cand["test_date"], cand["seed"]) == (base["direction"], base["test_date"], base["seed"])
        deltas.append({"direction": cand["direction"], "test_date": cand["test_date"], "seed": cand["seed"],
                       "candidate": cand["bacc"], "baseline": base["bacc"], "delta": cand["bacc"] - base["bacc"]})

    def agg(rows):
        cm = [[0] * 7 for _ in range(7)]
        for r in rows:
            for i in range(7):
                for j in range(7):
                    cm[i][j] += r["confusion_matrix"][i][j]
        support = [sum(x) for x in cm]
        predicted = [sum(cm[i][j] for i in range(7)) for j in range(7)]
        rec = [cm[i][i] / support[i] if support[i] else 0.0 for i in range(7)]
        prec = [cm[j][j] / predicted[j] if predicted[j] else 0.0 for j in range(7)]
        f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0 for i in range(7)]
        return {"n_runs": len(rows), "mean_bacc": statistics.mean(r["bacc"] for r in rows),
                "std_bacc": statistics.pstdev([r["bacc"] for r in rows]),
                "mean_macro_f1": statistics.mean(r["macro_f1"] for r in rows),
                "mean_accuracy": statistics.mean(r["accuracy"] for r in rows),
                "A_to_B": statistics.mean(r["bacc"] for r in rows if r["direction"] == "A_to_B"),
                "B_to_A": statistics.mean(r["bacc"] for r in rows if r["direction"] == "B_to_A"),
                "by_date": {d: statistics.mean(r["bacc"] for r in rows if r["test_date"] == d) for d in dates},
                "by_seed": {str(s): statistics.mean(r["bacc"] for r in rows if r["seed"] == s) for s in SEEDS},
                "pooled_bacc": sum(rec) / 7, "pooled_macro_f1": sum(f1) / 7,
                "pooled_per_class_recall": {labels[i]: rec[i] for i in range(7)},
                "pooled_per_class_precision": {labels[i]: prec[i] for i in range(7)},
                "pooled_per_class_f1": {labels[i]: f1[i] for i in range(7)},
                "pooled_support": {labels[i]: support[i] for i in range(7)},
                "pooled_predicted_counts": {labels[i]: predicted[i] for i in range(7)},
                "confusion_matrix": cm}

    cand_agg, base_agg = agg(runs), agg(base_runs)
    payload = {
        "experiment": "TEAM4_M36_RARE_CLASS_AUG_ALL",
        "scope": "Source-only NON-STRICT both-sensor protocol (M34 AUG_ALL + rare-class weight boost); no Target; Q40_UNVERIFIED; not competition-eligible.",
        "intervention": f"predeclared source-TRAIN-only class-weight boost beta={args.beta} for classes Analyte_1, Analyte_2, Analyte_5 (M22 weights x beta, renormalized to mean 1); no oversampling/focal; no outer-TEST tuning",
        "protocol": "M34 AUG_ALL: both-sensor Source augmentation (both sensors of train dates), PT-005, V-sweep-only 4-dim humidity (slots 0-3 of 14-dim encoder), per-sensor train-fitted normalization, sensor-stratified 50/50 batches + per-batch equal sensor loss, M22, fixed 30 epochs, seeds 42/43/44, Pack_4 634, 18 runs",
        "humidity": "V-sweep-only 4 values (v_h_delta, v_h_purge_median, v_h_analyte_median, v_h_air_median) in slots 0-3; slots 4-13 zeros; train-only scaler",
        "controls": {"AUG_ALL_M22": 0.657111, "STRICT_E1_M22": 0.311973},
        "parity_beta1_vs_M34": parity,
        "candidate": cand_agg, "baseline_AUG_ALL_recomputed": base_agg,
        "paired_deltas": {"mean": statistics.mean(d["delta"] for d in deltas),
                          "std": statistics.pstdev([d["delta"] for d in deltas]),
                          "positive": sum(1 for d in deltas if d["delta"] > 0), "n": len(deltas),
                          "by_direction": {dd: statistics.mean(d["delta"] for d in deltas if d["direction"] == dd) for dd in ("A_to_B", "B_to_A")},
                          "by_date": {dt: statistics.mean(d["delta"] for d in deltas if d["test_date"] == dt) for dt in dates},
                          "rows": deltas},
        "target_data_used": False, "target_features_accessed": False,
        "target_labels_accessed": False, "target_calibration_or_adaptation": False,
        "q40_status": "Q40_UNVERIFIED", "competition_eligible": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "runs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["variant", "beta", "direction", "test_date", "seed", "n_train", "n_test", "bacc", "macro_f1", "accuracy"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k) for k in fields})
    with (out / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["variant", "protocol", "class", "precision", "recall", "f1", "support", "predicted"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for name, a, proto in ((f"AUG_ALL_RARE{args.beta}", cand_agg, "NON_STRICT"), ("AUG_ALL_M22", base_agg, "NON_STRICT")):
            for c in labels:
                w.writerow({"variant": name, "protocol": proto, "class": c,
                            "precision": a["pooled_per_class_precision"][c], "recall": a["pooled_per_class_recall"][c],
                            "f1": a["pooled_per_class_f1"][c], "support": a["pooled_support"][c],
                            "predicted": a["pooled_predicted_counts"][c]})
    (out / "confusions.json").write_text(json.dumps(
        {f"AUG_ALL_RARE{args.beta}": {"confusion_matrix": cand_agg["confusion_matrix"],
                                      "per_class_recall": cand_agg["pooled_per_class_recall"],
                                      "per_class_precision": cand_agg["pooled_per_class_precision"]},
         "AUG_ALL_M22": {"confusion_matrix": base_agg["confusion_matrix"],
                         "per_class_recall": base_agg["pooled_per_class_recall"],
                         "per_class_precision": base_agg["pooled_per_class_precision"]}}, ensure_ascii=False) + "\n", encoding="utf-8")

    for name, a in ((f"AUG_ALL_RARE{args.beta}", cand_agg), ("AUG_ALL_M22", base_agg)):
        print(f"{name}: mean_bacc={a['mean_bacc']:.6f} pooled_bacc={a['pooled_bacc']:.6f} A->B={a['A_to_B']:.4f} B->A={a['B_to_A']:.4f} "
              f"macroF1={a['mean_macro_f1']:.4f} by_date={ {d: round(x,4) for d,x in a['by_date'].items()} } "
              f"recall={ {c.split('::')[-1]: round(x,3) for c,x in a['pooled_per_class_recall'].items()} }")
    print(json.dumps({"parity": parity, "paired_delta": {k: v for k, v in payload["paired_deltas"].items() if k != "rows"},
                      "elapsed": payload["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
