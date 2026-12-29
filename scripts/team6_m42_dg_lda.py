"""M42-A Source-only domain-generalization pilot (unlabeled opposite source sensor).

C2+V-sweep14 compact features + shrinkage LDA. Strict label source = one sensor
of outer-train; opposite sensor is used ONLY unlabeled for feature
normalization/selection (Source-DG). No Target; no opposite labels; Q40_UNVERIFIED.
"""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
import team2_m27_torch_lda as m27
import team4_m35_clean_e1_p123 as m35
import team5_m38b_compact_features as m38b
import team2_m28_epoch_ablation as m28
import team4_expA_clean14 as expA
OUT = ROOT / "artifacts/team6_m42_dg"
E1 = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"; VS = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"


def load_pack(pack):
    if pack in ("Pack_1", "Pack_2", "Pack_3"):
        ce = m35.load_clean_humidity((pack,), E1); cv = m35.load_clean_humidity((pack,), VS); d = m35.load_pack(pack, ce, 8)
        ids = d["common_ids"]; dates = np.asarray(d["dates"]); y = d["y"].numpy(); labels = list(d["class_order"])
        comp = {}
        for s in ("A", "B"):
            c = m38b.build_compact(d["x_by_sensor"][s], d["mask_by_sensor"][s])["C2_REGIME_DYNAMIC"][0].numpy()
            hv = np.asarray([[float(x) for x in cv["by_pack"][pack][(sid, s)]] for sid in ids], dtype=np.float32)
            comp[s] = np.concatenate([c, hv], axis=1)
    else:
        d = m28.pack_data("Pack_4", 8); ids = d["common_ids"]; dates = np.asarray(d["dates"]); y = d["y"].numpy(); labels = list(d["class_order"])
        cvs = expA.load_clean_humidity(Path("reports/team4_data/humidity_Vsweep_clean_14_pack4.csv").resolve(), ids, kind="vsweep", source_label="Vsweep_clean")[0]
        comp = {}
        for s in ("A", "B"):
            c = m38b.build_compact(d["x_by_sensor"][s], d["mask_by_sensor"][s])["C2_REGIME_DYNAMIC"][0].numpy()
            comp[s] = np.concatenate([c, np.asarray(cvs[s], dtype=np.float32)], axis=1)
    return comp, y, dates, labels, ids


def select_features(Xsrc, ysrc, Xopp, k):
    # F-ratio on labeled source sensor; sensor shift from unlabeled opposite; source-train only.
    classes = sorted(set(ysrc.tolist())); mu_all = Xsrc.mean(0); var_all = Xsrc.var(0) + 1e-8
    between = np.zeros(Xsrc.shape[1]); within = np.zeros(Xsrc.shape[1])
    for c in classes:
        m = ysrc == c; between += m.sum() * (Xsrc[m].mean(0) - mu_all) ** 2; within += (m.sum() - 1) * Xsrc[m].var(0)
    f = between / np.maximum(within / max(len(ysrc) - len(classes), 1), 1e-8)
    shift = np.abs(Xsrc.mean(0) - Xopp.mean(0)) / np.sqrt((Xsrc.var(0) + Xopp.var(0)) / 2 + 1e-8)
    score = f / (1.0 + shift ** 2)
    idx = np.argsort(-score)[:k]
    return np.sort(idx)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configs = [("BASE", False, None), ("SNORM", True, None), ("FSEL50", False, 50), ("FSEL100", False, 100), ("FSEL200", False, 200),
               ("SNORM_FSEL50", True, 50), ("SNORM_FSEL100", True, 100), ("SNORM_FSEL200", True, 200)]
    rows = []; preds = []
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        X, y, dates, labels, ids = load_pack(pack)
        for direction, src_s, opp_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            for od in sorted(set(dates.tolist())):
                tr = np.where(dates != od)[0]; te = np.where(dates == od)[0]
                Xs_tr, Xo_tr, Xs_te, Xo_te = X[src_s][tr], X[opp_s][tr], X[src_s][te], X[opp_s][te]
                for name, snorm, k in configs:
                    cols = select_features(Xs_tr, y[tr], Xo_tr, k) if k else np.arange(X[src_s].shape[1])
                    if snorm:
                        mu_s, sd_s = Xs_tr[:, cols].mean(0), Xs_tr[:, cols].std(0); mu_o, sd_o = Xo_tr[:, cols].mean(0), Xo_tr[:, cols].std(0)
                        sd_s = np.where(sd_s > 1e-8, sd_s, 1.0); sd_o = np.where(sd_o > 1e-8, sd_o, 1.0)
                        Xtr = (Xs_tr[:, cols] - mu_s) / sd_s; Xte = (Xo_te[:, cols] - mu_o) / sd_o
                    else:
                        mu, sd = Xs_tr[:, cols].mean(0), Xs_tr[:, cols].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                        Xtr = (Xs_tr[:, cols] - mu) / sd; Xte = (Xo_te[:, cols] - mu) / sd
                    pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr], Xte)
                    bacc = float(balanced_accuracy_score(y[te], pred)); f1 = float(f1_score(y[te], pred, average="macro"))
                    rows.append({"pack": pack, "variant": name, "protocol": "SourceDG_unlabeled_opposite", "direction": direction, "test_date": str(od), "n_train": int(len(tr)), "n_test": int(len(te)), "n_features": int(len(cols)), "bacc": bacc, "macro_f1": f1})
                    for kk, idx in enumerate(te):
                        preds.append({"pack": pack, "variant": name, "direction": direction, "test_date": str(od), "sample_id": ids[idx], "true_label": labels[int(y[idx])], "predicted_label": labels[int(pred[kk])]})
                print(json.dumps({"stage": "fold_done", "pack": pack, "direction": direction, "date": str(od)}), flush=True)
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack", "variant", "protocol", "direction", "test_date", "n_train", "n_test", "n_features", "bacc", "macro_f1"]); w.writeheader(); w.writerows(rows)
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack", "variant", "direction", "test_date", "sample_id", "true_label", "predicted_label"]); w.writeheader(); w.writerows(preds)
    summary = {"experiment": "TEAM6_M42_DG_LDA", "protocol": "Source-DG: labels from source sensor only; opposite source sensor used unlabeled for feature selection/normalization; NOT strict single-sensor baseline, NOT non-strict both-sensor labels, no Target; Q40_UNVERIFIED", "results": {}, "target_data_used": False}
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        for name, _, _ in configs:
            sub = [r for r in rows if r["pack"] == pack and r["variant"] == name]
            summary["results"][f"{pack}|{name}"] = {"n": len(sub), "bacc": float(np.mean([r["bacc"] for r in sub])), "A_to_B": float(np.mean([r["bacc"] for r in sub if r["direction"] == "A_to_B"])), "B_to_A": float(np.mean([r["bacc"] for r in sub if r["direction"] == "B_to_A"]))}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["results"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
