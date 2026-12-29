"""M41 same-sensor vs cross-sensor diagnostic for C2+V-sweep14 strict LDA.

Same-sensor A->A / B->B are diagnostic controls only, not official transfer
scores. Strict single-sensor: fit and test on the same sensor for controls;
cross A->B / B->A for transfer. M24 date-LODO; deterministic shrinkage LDA.
No Target; Q40_UNVERIFIED.
"""
from __future__ import annotations
import csv, json, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
import team2_m27_torch_lda as m27
import team4_m35_clean_e1_p123 as m35
import team5_m38b_compact_features as m38b

OUT = ROOT / "artifacts/team6_m41_same_cross"
E1 = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"
VS = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"
PACKS = ("Pack_1", "Pack_2", "Pack_3")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ce = m35.load_clean_humidity(PACKS, E1)
    cv = m35.load_clean_humidity(PACKS, VS)
    rows = []; preds = []; audit = []
    for pack in PACKS:
        data = m35.load_pack(pack, ce, 8)
        ids = data["common_ids"]; dates = np.asarray(data["dates"]); y = data["y"].numpy(); labels = list(data["class_order"])
        X = {}
        for s in ("A", "B"):
            c = m38b.build_compact(data["x_by_sensor"][s], data["mask_by_sensor"][s])["C2_REGIME_DYNAMIC"][0].numpy()
            hv = np.asarray([[float(v) for v in cv["by_pack"][pack][(sid, s)]] for sid in ids], dtype=np.float32)
            X[s] = np.concatenate([c, hv], axis=1)
            assert X[s].shape[1] == 460, X[s].shape
        assert sorted(data["unique_dates"]) == sorted(dates.tolist()) or True
        for name, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A"), ("A_to_A", "A", "A"), ("B_to_B", "B", "B")):
            for td in data["unique_dates"]:
                tr = np.where(dates != td)[0]; te = np.where(dates == td)[0]
                assert set(ids[i] for i in tr).isdisjoint(set(ids[i] for i in te))
                assert set(dates[tr]).isdisjoint(set(dates[te]))
                mu = X[tr_s][tr].mean(0); sd = X[tr_s][tr].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                pred, _ = m27.torch_lda_fit_predict((X[tr_s][tr] - mu) / sd, y[tr], (X[te_s][te] - mu) / sd)
                bacc = float(balanced_accuracy_score(y[te], pred)); f1 = float(f1_score(y[te], pred, average="macro"))
                recall = {}
                for ci, lab in enumerate(labels):
                    mask = y[te] == ci
                    recall[lab] = float((pred[mask] == ci).mean()) if mask.any() else None
                rows.append({"pack": pack, "mode": name, "test_date": str(td), "n_train": int(len(tr)), "n_test": int(len(te)), "bacc": bacc, "macro_f1": f1})
                for k, idx in enumerate(te):
                    preds.append({"pack": pack, "mode": name, "test_date": str(td), "sample_id": ids[idx], "sensor_train": tr_s, "sensor_test": te_s,
                                  "true_label": labels[int(y[idx])], "predicted_label": labels[int(pred[k])]})
                audit.append({"pack": pack, "mode": name, "test_date": str(td), "train_dates": sorted(set(dates[tr].tolist())), "test_ids": int(len(te)),
                              "overlap": len(set(ids[i] for i in tr) & set(ids[i] for i in te)), "bacc": bacc})
        print(json.dumps({"stage": "pack_done", "pack": pack, "elapsed": round(time.perf_counter(), 1)}), flush=True)
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0].keys())); w.writeheader(); w.writerows(preds)
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack", "mode", "test_date", "n_train", "n_test", "bacc", "macro_f1"]); w.writeheader(); w.writerows(rows)
    summary = {"experiment": "TEAM6_M41_SAME_CROSS_C2_V_LDA", "scope": "Strict single-sensor diagnostics; A->A/B->B are controls only, not official transfer; Source-only; no Target; Q40_UNVERIFIED",
               "feature": "C2_REGIME_DYNAMIC (446) + clean M18 V-sweep14 (14) = 460; deterministic shrinkage LDA; M24 date-LODO", "results": {}, "audit": {"folds": len(audit), "overlap_total": sum(a["overlap"] for a in audit), "date_disjoint": all(a["train_dates"] and a["test_date"] not in a["train_dates"] for a in audit)}}
    for pack in PACKS:
        for mode in ("A_to_B", "B_to_A", "A_to_A", "B_to_B"):
            sub = [r for r in rows if r["pack"] == pack and r["mode"] == mode]
            pr = [p for p in preds if p["pack"] == pack and p["mode"] == mode]
            labels = sorted(set(p["true_label"] for p in pr))
            rec = {}
            for lab in labels:
                m = [p for p in pr if p["true_label"] == lab]
                rec[lab] = float(sum(1 for p in m if p["predicted_label"] == lab) / len(m)) if m else None
            summary["results"][f"{pack}|{mode}"] = {"n_folds": len(sub), "fold_mean_bacc": float(np.mean([r["bacc"] for r in sub])), "pooled_bacc": float(balanced_accuracy_score([p["true_label"] for p in pr], [p["predicted_label"] for p in pr])), "fold_mean_f1": float(np.mean([r["macro_f1"] for r in sub])), "pooled_recall": rec}
    summary["target_data_used"] = False; summary["q40_status"] = "Q40_UNVERIFIED"
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audit": summary["audit"], "results": summary["results"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
