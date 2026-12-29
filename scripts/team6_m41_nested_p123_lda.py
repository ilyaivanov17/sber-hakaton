"""M41-D nested LDA pilot P1-P3 (strict single-sensor; C0/C1/C2 +/- E1/V; RAW PCA)."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
import team2_m27_torch_lda as m27
import team4_m35_clean_e1_p123 as m35
import team5_m38b_compact_features as m38b
OUT = ROOT / "artifacts/team6_m41_nested_p123"
E1 = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"; VS = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"
PACKS = ("Pack_1", "Pack_2", "Pack_3")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ce = m35.load_clean_humidity(PACKS, E1); cv = m35.load_clean_humidity(PACKS, VS)
    rows = []; preds = []; audit = []
    for pack in PACKS:
        data = m35.load_pack(pack, ce, 8); ids = data["common_ids"]; dates = np.asarray(data["dates"]); y = data["y"].numpy(); labels = list(data["class_order"])
        hum = {"e1": {s: np.asarray(data["humidity_by_sensor"][s], dtype=np.float32) for s in ("A", "B")},
               "v": {s: np.asarray([[float(x) for x in cv["by_pack"][pack][(sid, s)]] for sid in ids], dtype=np.float32) for s in ("A", "B")}}
        comp = {}; raw = {}
        for s in ("A", "B"):
            b = m38b.build_compact(data["x_by_sensor"][s], data["mask_by_sensor"][s])
            comp[s] = {k: v[0].numpy() for k, v in b.items()}
            raw[s] = data["x_by_sensor"][s].reshape(data["x_by_sensor"][s].shape[0], -1).numpy()
        configs = [(f"{n}|{h}", n, h) for n in ("C0_CHANNEL_STATS", "C1_REGIME_STATS", "C2_REGIME_DYNAMIC") for h in ("none", "e1", "v")]
        configs += [("RAW_PCA50", "RAW", "pca50"), ("RAW_PCA100", "RAW", "pca100")]
        def feats(tr, te, trs, tes, cfg):
            name, base, kind = cfg
            if base == "RAW":
                ncomp = int(kind[3:]); Xtr0, Xte0 = raw[trs], raw[tes]
                mu = Xtr0[tr].mean(0); sd = Xtr0[tr].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                Xtr = (Xtr0[tr] - mu) / sd; Xte = (Xte0[te] - mu) / sd
                p = PCA(n_components=min(ncomp, len(tr) - 1, Xtr.shape[1]), random_state=42)
                return p.fit_transform(Xtr), p.transform(Xte)
            Xtr = comp[trs][base][tr]; Xte = comp[tes][base][te]
            if kind != "none":
                Xtr = np.concatenate([Xtr, hum[kind][trs][tr]], axis=1); Xte = np.concatenate([Xte, hum[kind][tes][te]], axis=1)
            mu = Xtr.mean(0); sd = Xtr.std(0); sd = np.where(sd > 1e-8, sd, 1.0)
            return (Xtr - mu) / sd, (Xte - mu) / sd
        for direction, trs, tes in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            for od in data["unique_dates"]:
                tr_out = np.where(dates != od)[0]; te_out = np.where(dates == od)[0]
                inner_dates = sorted(set(dates[tr_out].tolist()))
                if len(inner_dates) < 2:
                    # Two-date Pack: no valid inner LOO; predeclared fixed C2+V fallback (as M24/M31 fixed-30 fallback).
                    chosen = "C2_REGIME_DYNAMIC|v"; scores = {chosen: None}; cfg = next(c for c in configs if c[0] == chosen)
                else:
                    scores = {}
                    for cfg0 in configs:
                        vals = []
                        for idt in inner_dates:
                            itr = np.where((dates != od) & (dates != idt))[0]; ite = np.where((dates != od) & (dates == idt))[0]
                            Xtr, Xte = feats(itr, ite, trs, tes, cfg0)
                            pred, _ = m27.torch_lda_fit_predict(Xtr, y[itr], Xte); vals.append(balanced_accuracy_score(y[ite], pred))
                        scores[cfg0[0]] = float(np.mean(vals))
                    chosen = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]; cfg = next(c for c in configs if c[0] == chosen)
                Xtr, Xte = feats(tr_out, te_out, trs, tes, cfg); pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr_out], Xte)
                bacc = float(balanced_accuracy_score(y[te_out], pred)); rec = {}
                for ci, lab in enumerate(labels):
                    m = y[te_out] == ci; rec[lab] = float((pred[m] == ci).mean()) if m.any() else None
                rows.append({"pack": pack, "direction": direction, "outer_date": str(od), "chosen": chosen, "inner_bacc": scores[chosen], "outer_bacc": bacc, "per_class_recall": rec})
                for k, idx in enumerate(te_out):
                    preds.append({"pack": pack, "direction": direction, "outer_date": str(od), "chosen": chosen, "sample_id": ids[idx], "true_label": labels[int(y[idx])], "predicted_label": labels[int(pred[k])]})
                audit.append({"pack": pack, "direction": direction, "outer_date": str(od), "test_ids": int(len(te_out)), "overlap": len(set(ids[i] for i in tr_out) & set(ids[i] for i in te_out)), "dates_disjoint": not bool(set(dates[tr_out]) & set(dates[te_out]))})
        # fixed C2+V comparator
        fixed = []
        for direction, trs, tes in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            for od in data["unique_dates"]:
                tr = np.where(dates != od)[0]; te = np.where(dates == od)[0]
                Xtr, Xte = feats(tr, te, trs, tes, ("C2_REGIME_DYNAMIC|v", "C2_REGIME_DYNAMIC", "v")); pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr], Xte)
                fixed.append(float(balanced_accuracy_score(y[te], pred)))
        rows.append({"pack": pack, "direction": "FIXED_C2V", "outer_date": "all", "chosen": "C2+V", "inner_bacc": None, "outer_bacc": float(np.mean(fixed)), "per_class_recall": None})
        print(json.dumps({"pack": pack, "records": len([r for r in rows if r["pack"] == pack and r["direction"] != "FIXED_C2V"]), "nested": float(np.mean([r["outer_bacc"] for r in rows if r["pack"] == pack and r["direction"] != "FIXED_C2V"])), "fixed": float(np.mean(fixed))}), flush=True)
    summary = {"experiment": "TEAM6_M41_NESTED_P123_LDA", "protocol": "strict single-sensor; outer date-LODO; inner LOO over 11 feature/humidity configs; fixed LDA; no Target; Q40_UNVERIFIED", "results": {}, "audit": {"folds": len(audit), "overlap": sum(a["overlap"] for a in audit), "dates_disjoint": all(a["dates_disjoint"] for a in audit)}, "target_data_used": False, "q40_status": "Q40_UNVERIFIED"}
    for pack in PACKS:
        nr = [r for r in rows if r["pack"] == pack and r["direction"] != "FIXED_C2V"]; fr = [r for r in rows if r["pack"] == pack and r["direction"] == "FIXED_C2V"]
        summary["results"][pack] = {"nested_fold_mean": float(np.mean([r["outer_bacc"] for r in nr])), "nested_A_to_B": float(np.mean([r["outer_bacc"] for r in nr if r["direction"] == "A_to_B"])), "nested_B_to_A": float(np.mean([r["outer_bacc"] for r in nr if r["direction"] == "B_to_A"])), "fixed_C2V": float(fr[0]["outer_bacc"]), "choices": [(r["direction"], r["outer_date"], r["chosen"]) for r in nr]}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0].keys())); w.writeheader(); w.writerows(preds)
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack", "direction", "outer_date", "chosen", "inner_bacc", "outer_bacc"]); w.writeheader()
        for r in rows: w.writerow({k: r[k] for k in w.fieldnames})
    print(json.dumps({"results": summary["results"], "audit": summary["audit"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
