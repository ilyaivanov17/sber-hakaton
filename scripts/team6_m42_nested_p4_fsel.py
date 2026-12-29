"""M42 nested validation of P4 strict feature selection / Source-DG configs."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
import team2_m27_torch_lda as m27
import team6_m42_dg_lda as m42
OUT = ROOT / "artifacts/team6_m42_nested_p4"
CONFIGS = [("BASE", False, None), ("FSEL50", False, 50), ("FSEL100", False, 100), ("FSEL200", False, 200),
           ("SNORM_FSEL50", True, 50), ("SNORM_FSEL100", True, 100), ("SNORM_FSEL200", True, 200)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, dates, labels, ids = m42.load_pack("Pack_4")
    rows = []; preds = []
    for direction, src_s, opp_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        for od in sorted(set(dates.tolist())):
            tr_out = np.where(dates != od)[0]; te_out = np.where(dates == od)[0]
            inner = sorted(set(dates[tr_out].tolist()))
            if len(inner) < 2:
                chosen = ("BASE", False, None); scores = {"BASE": None}
            else:
                scores = {}
                for name, snorm, k in CONFIGS:
                    vals = []
                    for idt in inner:
                        itr = np.where((dates != od) & (dates != idt))[0]; ite = np.where((dates != od) & (dates == idt))[0]
                        cols = m42.select_features(X[src_s][itr], y[itr], X[opp_s][itr], k) if k else np.arange(X[src_s].shape[1])
                        if snorm:
                            mus, sds = X[src_s][itr][:, cols].mean(0), X[src_s][itr][:, cols].std(0); muo, sdo = X[opp_s][itr][:, cols].mean(0), X[opp_s][itr][:, cols].std(0)
                            sds = np.where(sds > 1e-8, sds, 1.0); sdo = np.where(sdo > 1e-8, sdo, 1.0)
                            Xtr = (X[src_s][itr][:, cols] - mus) / sds; Xte = (X[opp_s][ite][:, cols] - muo) / sdo
                        else:
                            mu, sd = X[src_s][itr][:, cols].mean(0), X[src_s][itr][:, cols].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                            Xtr = (X[src_s][itr][:, cols] - mu) / sd; Xte = (X[opp_s][ite][:, cols] - mu) / sd
                        pred, _ = m27.torch_lda_fit_predict(Xtr, y[itr], Xte); vals.append(balanced_accuracy_score(y[ite], pred))
                    scores[name] = float(np.mean(vals))
                chosen = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
            name, snorm, k = next(c for c in CONFIGS if c[0] == chosen)
            cols = m42.select_features(X[src_s][tr_out], y[tr_out], X[opp_s][tr_out], k) if k else np.arange(X[src_s].shape[1])
            if snorm:
                mus, sds = X[src_s][tr_out][:, cols].mean(0), X[src_s][tr_out][:, cols].std(0); muo, sdo = X[opp_s][tr_out][:, cols].mean(0), X[opp_s][tr_out][:, cols].std(0)
                sds = np.where(sds > 1e-8, sds, 1.0); sdo = np.where(sdo > 1e-8, sdo, 1.0)
                Xtr = (X[src_s][tr_out][:, cols] - mus) / sds; Xte = (X[opp_s][te_out][:, cols] - muo) / sdo
            else:
                mu, sd = X[src_s][tr_out][:, cols].mean(0), X[src_s][tr_out][:, cols].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                Xtr = (X[src_s][tr_out][:, cols] - mu) / sd; Xte = (X[opp_s][te_out][:, cols] - mu) / sd
            pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr_out], Xte)
            bacc = float(balanced_accuracy_score(y[te_out], pred))
            rows.append({"direction": direction, "outer_date": str(od), "chosen": chosen, "inner_bacc": scores[chosen] if scores else None, "outer_bacc": bacc})
            for kk, idx in enumerate(te_out):
                preds.append({"direction": direction, "outer_date": str(od), "chosen": chosen, "sample_id": ids[idx], "true_label": labels[int(y[idx])], "predicted_label": labels[int(pred[kk])]})
            print(json.dumps(rows[-1]), flush=True)
    summary = {"experiment": "TEAM6_M42_NESTED_P4_FSEL", "protocol": "strict single-sensor labels; source opposite sensor unlabeled for selection/normalization; inner LOO selects among 7 configs; fixed LDA; no Target; Q40_UNVERIFIED",
               "nested_mean_bacc": float(np.mean([r["outer_bacc"] for r in rows])), "A_to_B": float(np.mean([r["outer_bacc"] for r in rows if r["direction"] == "A_to_B"])), "B_to_A": float(np.mean([r["outer_bacc"] for r in rows if r["direction"] == "B_to_A"])), "rows": rows, "target_data_used": False}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0].keys())); w.writeheader(); w.writerows(preds)
    print(json.dumps({"nested_mean": summary["nested_mean_bacc"], "A_to_B": summary["A_to_B"], "B_to_A": summary["B_to_A"], "choices": [(r["direction"], r["outer_date"], r["chosen"]) for r in rows]}))


if __name__ == "__main__":
    main()
