"""M41 strict LDA variants: compact C0/C1/C2 +/- clean humidity, raw PCA+LDA,
and C2+E1+V. Strict single-sensor; deterministic; no Target; no outer tuning.
"""
from __future__ import annotations
import csv, glob, json, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
import team2_m27_torch_lda as m27
import team4_m35_clean_e1_p123 as m35
import team5_m38b_compact_features as m38b

OUT = ROOT / "artifacts/team6_m41_lda"
E1 = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"
VS = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"
PACKS = ("Pack_1", "Pack_2", "Pack_3")


def metrics(y, p, labels):
    rec = []
    for lab in labels:
        m = [i for i, v in enumerate(y) if v == lab]
        rec.append(sum(1 for i in m if p[i] == lab) / len(m) if m else 0.0)
    return {"bacc": sum(rec) / len(rec), "f1": f1_score(y, p, average="macro"), "recall": {labels[i]: round(rec[i], 3) for i in range(len(labels))}}


def fit_lda(Xtr, ytr, Xte):
    pred, _ = m27.torch_lda_fit_predict(Xtr, ytr, Xte)
    return pred


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "predictions").mkdir(exist_ok=True)
    ce1 = m35.load_clean_humidity(PACKS, E1); cvs = m35.load_clean_humidity(PACKS, VS)
    rows = []; per = []
    t0 = time.perf_counter()
    for pack in PACKS:
        data = m35.load_pack(pack, ce1, 8)
        h1 = {s: np.asarray(data["humidity_by_sensor"][s], dtype=np.float32) for s in ("A", "B")}
        hv = {s: np.asarray([[float(x) for x in cvs["by_pack"][pack][(sid, s)]] for sid in data["common_ids"]], dtype=np.float32) for s in ("A", "B")}
        comp = {}; raw = {}
        for s in ("A", "B"):
            built = m38b.build_compact(data["x_by_sensor"][s], data["mask_by_sensor"][s])
            comp[s] = {k: v[0].numpy() for k, v in built.items()}
            # raw: flatten 36x100 (includes shared-support rows)
            raw[s] = data["x_by_sensor"][s].reshape(data["x_by_sensor"][s].shape[0], -1).numpy()
        y = data["y"].numpy(); dates = np.asarray(data["dates"]); labels = list(data["class_order"])
        specs = [("C0+E1", "C0_CHANNEL_STATS", "e1"), ("C0+V", "C0_CHANNEL_STATS", "v"),
                 ("C1+E1", "C1_REGIME_STATS", "e1"), ("C1+V", "C1_REGIME_STATS", "v"),
                 ("C2+E1", "C2_REGIME_DYNAMIC", "e1"), ("C2+V", "C2_REGIME_DYNAMIC", "v"),
                 ("C2+E1+V", "C2_REGIME_DYNAMIC", "both"),
                 ("RAW_PCA50", "RAW", "pca50"), ("RAW_PCA100", "RAW", "pca100"), ("RAW_PCA200", "RAW", "pca200")]
        for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            for td in data["unique_dates"]:
                tr = np.where(dates != td)[0]; te = np.where(dates == td)[0]
                for name, base, kind in specs:
                    if base == "RAW":
                        Xtr0, Xte0 = raw[tr_s], raw[te_s]
                        ncomp = int(kind[3:])
                        mu = Xtr0[tr].mean(0); sd = Xtr0[tr].std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                        Xtr = (Xtr0[tr] - mu) / sd; Xte = (Xte0[te] - mu) / sd
                        pca = PCA(n_components=min(ncomp, Xtr.shape[0] - 1, Xtr.shape[1]), random_state=42)
                        Xtr = pca.fit_transform(Xtr); Xte = pca.transform(Xte)
                    else:
                        if kind == "both":
                            Xtr = np.concatenate([comp[tr_s][base][tr], h1[tr_s][tr], hv[tr_s][tr]], axis=1)
                            Xte = np.concatenate([comp[te_s][base][te], h1[te_s][te], hv[te_s][te]], axis=1)
                        else:
                            h = h1 if kind == "e1" else hv
                            Xtr = np.concatenate([comp[tr_s][base][tr], h[tr_s][tr]], axis=1)
                            Xte = np.concatenate([comp[te_s][base][te], h[te_s][te]], axis=1)
                    mu = Xtr.mean(0); sd = Xtr.std(0); sd = np.where(sd > 1e-8, sd, 1.0)
                    pred = fit_lda((Xtr - mu) / sd, y[tr], (Xte - mu) / sd)
                    yt = [labels[int(v)] for v in y[te]]
                    yp = [labels[int(v)] for v in pred]
                    met = metrics(yt, yp, labels)
                    row = {"pack": pack, "variant": name, "direction": direction, "test_date": str(td), "n_train": int(len(tr)), "n_test": int(len(te)), "bacc": float(met["bacc"]), "macro_f1": float(met["f1"]), "recall": met["recall"]}
                    rows.append(row)
                    for i in te:
                        per.append({"pack": pack, "variant": name, "direction": direction, "test_date": str(td), "sample_id": data["common_ids"][i], "true_label": labels[int(y[i])], "predicted_label": labels[int(pred[list(te).index(i)])]})
        print(json.dumps({"stage": "pack_done", "pack": pack, "elapsed": round(time.perf_counter() - t0, 1)}), flush=True)
    # Save prediction rows in long form via per-row aligned arrays (recompute mapping from row order is easier: per currently built with list(te).index inefficient but small)
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0].keys())); w.writeheader(); w.writerows(per)
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack", "variant", "direction", "test_date", "n_train", "n_test", "bacc", "macro_f1"]); w.writeheader()
        for r in rows: w.writerow({k: r[k] for k in w.fieldnames})
    summary = {"experiment": "TEAM6_M41_STRICT_LDA_VARIANTS", "target_data_used": False, "q40_status": "Q40_UNVERIFIED", "results": {}}
    for pack in PACKS:
        for name in sorted(set(r["variant"] for r in rows)):
            sub = [r for r in rows if r["pack"] == pack and r["variant"] == name]
            summary["results"][f"{pack}|{name}"] = {"n": len(sub), "bacc": float(np.mean([r["bacc"] for r in sub])), "A_to_B": float(np.mean([r["bacc"] for r in sub if r["direction"] == "A_to_B"])), "B_to_A": float(np.mean([r["bacc"] for r in sub if r["direction"] == "B_to_A"])), "by_date": {d: float(np.mean([r["bacc"] for r in sub if r["test_date"] == d])) for d in sorted(set(r["test_date"] for r in sub))}}
    summary["elapsed"] = round(time.perf_counter() - t0, 2)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "complete", "results": summary["results"], "elapsed": summary["elapsed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
