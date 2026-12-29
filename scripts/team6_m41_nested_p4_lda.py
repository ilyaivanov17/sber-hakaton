"""M41-D nested pilot: P4 strict LDA config selection inside outer-train only.

Outer = M24 leave-one-date-out (3 dates; both directions). For each outer-train
(2 dates), inner = leave-one-date-out over those 2 dates; select feature config
and humidity by mean inner BACC only; refit on full outer-train; evaluate outer
date. Deterministic shrinkage LDA. No Target; Q40_UNVERIFIED.
"""
from __future__ import annotations
import csv, json, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
import team2_m27_torch_lda as m27
import team4_m35_clean_e1_p123 as m35
import team5_m38b_compact_features as m38b
import team2_m28_epoch_ablation as m28

OUT = ROOT / "artifacts/team6_m41_nested_p4"
E1 = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"
VS = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = m28.pack_data("Pack_4", 8)
    ids = base["common_ids"]; dates = np.asarray(base["dates"]); y = base["y"].numpy(); labels = list(base["class_order"])
    hum_e1 = {s: np.asarray(base["humidity_by_sensor"][s], dtype=np.float32) for s in ("A", "B")}
    clean_v = m35.load_clean_humidity(("Pack_4",), VS)
    hum_v = {s: np.asarray([[float(x) for x in clean_v["by_pack"]["Pack_4"][(sid, s)]] for sid in ids], dtype=np.float32) for s in ("A", "B")}
    comp = {}; raw = {}
    for s in ("A", "B"):
        built = m38b.build_compact(base["x_by_sensor"][s], base["mask_by_sensor"][s])
        comp[s] = {k: v[0].numpy() for k, v in built.items()}
        raw[s] = base["x_by_sensor"][s].reshape(base["x_by_sensor"][s].shape[0], -1).numpy()
    # Precompute raw PCA fold transforms are fit per training set below.
    configs = []
    for base_name in ("C0_CHANNEL_STATS", "C1_REGIME_STATS", "C2_REGIME_DYNAMIC"):
        for hum in ("none", "e1", "v"):
            configs.append((f"{base_name}|{hum}", base_name, hum))
    configs += [("RAW_PCA50", "RAW", "pca50"), ("RAW_PCA100", "RAW", "pca100")]
    def features(tr_idx, te_idx, tr_s, te_s, cfg):
        name, base_name, hum = cfg
        if base_name == "RAW":
            ncomp = int(hum[3:])
            Xtr0, Xte0 = raw[tr_s], raw[te_s]
            mu = Xtr0[tr_idx].mean(0); sd = Xtr0[tr_idx].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
            Xtr = (Xtr0[tr_idx] - mu) / sd; Xte = (Xte0[te_idx] - mu) / sd
            pca = PCA(n_components=min(ncomp, len(tr_idx) - 1, Xtr.shape[1]), random_state=42)
            return pca.fit_transform(Xtr), pca.transform(Xte)
        Xtr = comp[tr_s][base_name][tr_idx]; Xte = comp[te_s][base_name][te_idx]
        if hum == "e1":
            Xtr = np.concatenate([Xtr, hum_e1[tr_s][tr_idx]], axis=1); Xte = np.concatenate([Xte, hum_e1[te_s][te_idx]], axis=1)
        elif hum == "v":
            Xtr = np.concatenate([Xtr, hum_v[tr_s][tr_idx]], axis=1); Xte = np.concatenate([Xte, hum_v[te_s][te_idx]], axis=1)
        mu = Xtr.mean(0); sd = Xtr.std(0); sd = np.where(sd > 1e-8, sd, 1.0)
        return (Xtr - mu) / sd, (Xte - mu) / sd
    result_rows = []; choices = []; pred_rows = []
    for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        for outer_date in base["unique_dates"]:
            tr_outer = np.where(dates != outer_date)[0]; te_outer = np.where(dates == outer_date)[0]
            inner_dates = sorted(set(dates[tr_outer].tolist()))
            scores = {}
            for cfg in configs:
                vals = []
                for inner_date in inner_dates:
                    itr = np.where((dates != outer_date) & (dates != inner_date))[0]
                    ite = np.where((dates != outer_date) & (dates == inner_date))[0]
                    Xtr, Xte = features(itr, ite, tr_s, te_s, cfg)
                    pred, _ = m27.torch_lda_fit_predict(Xtr, y[itr], Xte)
                    vals.append(balanced_accuracy_score(y[ite], pred))
                scores[cfg[0]] = float(np.mean(vals))
            chosen = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
            cfg = next(c for c in configs if c[0] == chosen)
            Xtr, Xte = features(tr_outer, te_outer, tr_s, te_s, cfg)
            pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr_outer], Xte)
            bacc = float(balanced_accuracy_score(y[te_outer], pred))
            for k, sid in enumerate([ids[i] for i in te_outer]):
                pred_rows.append({"direction": direction, "outer_date": outer_date, "chosen": chosen, "sample_id": sid, "true_label": labels[int(y[te_outer][k])], "predicted_label": labels[int(pred[k])]})
            result_rows.append({"direction": direction, "outer_date": outer_date, "chosen": chosen, "inner_bacc": scores[chosen], "outer_bacc": bacc, "n_test": int(len(te_outer))})
            choices.append({"direction": direction, "outer_date": outer_date, "chosen": chosen, "inner_scores": scores, "outer_bacc": bacc})
            print(json.dumps(result_rows[-1]), flush=True)
    # Fixed comparator C2+V for reference
    fixed = []
    for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        for outer_date in base["unique_dates"]:
            tr = np.where(dates != outer_date)[0]; te = np.where(dates == outer_date)[0]
            Xtr, Xte = features(tr, te, tr_s, te_s, ("C2_REGIME_DYNAMIC|v", "C2_REGIME_DYNAMIC", "v"))
            pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr], Xte)
            fixed.append(float(balanced_accuracy_score(y[te], pred)))
    summary = {"experiment": "TEAM6_M41_NESTED_P4_LDA", "protocol": "strict single-sensor; outer date folds; inner LOO selection over feature/humidity configs; fixed LDA; no Target; Q40_UNVERIFIED",
               "nested_mean_bacc": float(np.mean([r["outer_bacc"] for r in result_rows])),
               "nested_by_direction": {d: float(np.mean([r["outer_bacc"] for r in result_rows if r["direction"] == d])) for d in ("A_to_B", "B_to_A")},
               "nested_by_date": {d: float(np.mean([r["outer_bacc"] for r in result_rows if r["outer_date"] == d])) for d in base["unique_dates"]},
               "fixed_C2_V_mean_bacc": float(np.mean(fixed)),
               "choices": choices, "rows": result_rows, "target_data_used": False, "q40_status": "Q40_UNVERIFIED"}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["direction", "outer_date", "chosen", "sample_id", "true_label", "predicted_label"]); w.writeheader(); w.writerows(pred_rows)
    print(json.dumps({"nested_mean": summary["nested_mean_bacc"], "fixed_C2_V": summary["fixed_C2_V_mean_bacc"], "by_dir": summary["nested_by_direction"], "choices": [(r["direction"], r["outer_date"], r["chosen"]) for r in result_rows]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
