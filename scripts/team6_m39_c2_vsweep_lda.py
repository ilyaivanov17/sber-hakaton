"""Team6 M39 — strict C2 compact + clean M18 14-feature V-sweep LDA on P1-P3 and P4.

Deterministic shrinkage LDA (team2 M27 implementation) on C2_REGIME_DYNAMIC
compact features + clean V-sweep 14-feature humidity. Strict single-sensor:
fit on source sensor of train dates, test on opposite sensor of held-out date.
No Target; Q40_UNVERIFIED; no seed/epoch selection (LDA deterministic).
"""
from __future__ import annotations

import csv
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

import team2_m27_torch_lda as m27
import team4_m35_clean_e1_p123 as m35
import team5_m38b_compact_features as m38b

OUT = ROOT / "artifacts/team6_m39"
E1_CSV = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"
VS_CSV = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"
PACKS = ("Pack_1", "Pack_2", "Pack_3")  # Pack_4 already covered by M38b (LDA_C2_H .4137)


def metrics(y_true, y_pred, labels):
    yt = [labels[int(v)] for v in y_true]
    yp = [labels[int(v)] for v in y_pred]
    rec = []
    pc = {}
    for lab in labels:
        tp = sum(1 for a, b in zip(yt, yp) if a == lab and b == lab)
        a = sum(1 for x in yt if x == lab)
        p = sum(1 for x in yp if x == lab)
        r = tp / a if a else 0.0
        pr = tp / p if p else 0.0
        f1 = 2 * pr * r / (pr + r) if pr + r else 0.0
        rec.append(r)
        pc[lab] = {"precision": pr, "recall": r, "f1": f1, "support": a}
    return {
        "balanced_accuracy": sum(rec) / len(labels),
        "macro_f1": f1_score(yt, yp, labels=list(labels), average="macro", zero_division=0),
        "per_class": pc,
        "pooled_per_class_recall": {lab: pc[lab]["recall"] for lab in labels},
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)
    started = time.perf_counter()
    clean_e1 = m35.load_clean_humidity(PACKS, E1_CSV)
    clean_vs = m35.load_clean_humidity(PACKS, VS_CSV)
    rows = []
    pred_rows = []
    for pack in PACKS:
        data = m35.load_pack(pack, clean_e1, 8)
        hum_vs = {s: [clean_vs["by_pack"][pack][(sid, s)] for sid in data["common_ids"]] for s in ("A", "B")}
        data = {**data, "humidity_by_sensor_vsweep_clean": hum_vs}
        compact = {}
        for s in ("A", "B"):
            built = m38b.build_compact(data["x_by_sensor"][s], data["mask_by_sensor"][s])
            compact[s] = built["C2_REGIME_DYNAMIC"][0]
        # attach clean V-sweep 14 features to C2
        X = {}
        for s in ("A", "B"):
            h = torch.tensor(hum_vs[s], dtype=torch.float32)
            X[s] = torch.cat([compact[s], h], dim=1)
        y = data["y"].numpy()
        dates = np.asarray(data["dates"])
        labels = data["class_order"]
        for direction, tr_s, te_s in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            Xtr_all, Xte_all = X[tr_s].numpy(), X[te_s].numpy()
            for td in data["unique_dates"]:
                tr = np.where(dates != td)[0]
                te = np.where(dates == td)[0]
                mu = Xtr_all[tr].mean(axis=0)
                sd = Xtr_all[tr].std(axis=0)
                sd = np.where(sd > 1e-8, sd, 1.0)
                Xtr = (Xtr_all[tr] - mu) / sd
                Xte = (Xte_all[te] - mu) / sd
                pred, _ = m27.torch_lda_fit_predict(Xtr, y[tr], Xte)
                met = metrics(y[te], pred, labels)
                row = {
                    "pack": pack, "variant": "LDA_C2_Vsweep14_clean", "protocol": "STRICT",
                    "humidity": "clean_Vsweep_clean_14", "direction": direction,
                    "test_date": td, "n_train": int(len(tr)), "n_test": int(len(te)),
                    "balanced_accuracy": met["balanced_accuracy"], "macro_f1": met["macro_f1"],
                }
                rows.append(row)
                for sid, t, p in zip([data["common_ids"][i] for i in te], y[te], pred):
                    pred_rows.append({"pack": pack, "variant": "LDA_C2_Vsweep14_clean", "direction": direction,
                                      "test_date": td, "sample_id": sid, "true_label": labels[int(t)],
                                      "predicted_label": labels[int(p)], "correct": int(t == p)})
                print(json.dumps({"stage": "fold", **row}), flush=True)
    (OUT / "metrics.csv").write_text("")
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (OUT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(pred_rows[0].keys())); w.writeheader(); w.writerows(pred_rows)
    summary = {"experiment": "TEAM6_M39_C2_VSWEEP14_LDA", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "protocol": "STRICT single-sensor shrinkage LDA; C2 compact + clean M18 V-sweep14; held-out date; no Target; Q40_UNVERIFIED",
               "cohorts": {p: {"n": int(m35.COHORT_EXPECTED[p]), "dates": list(m35.DATES_EXPECTED[p])} for p in PACKS},
               "results": {}, "elapsed": round(time.perf_counter() - started, 2),
               "target_data_used": False, "q40_status": "Q40_UNVERIFIED", "competition_eligible": False}
    for pack in PACKS:
        sub = [r for r in rows if r["pack"] == pack]
        d = defaultdict(list)
        for r in sub: d[r["direction"]].append(r["balanced_accuracy"])
        summary["results"][pack] = {
            "n_folds": len(sub), "mean_bacc": float(np.mean([r["balanced_accuracy"] for r in sub])),
            "std_bacc": float(np.std([r["balanced_accuracy"] for r in sub])),
            "A_to_B": float(np.mean(d["A_to_B"])), "B_to_A": float(np.mean(d["B_to_A"])),
            "by_date": {td: float(np.mean([r["balanced_accuracy"] for r in sub if r["test_date"] == td])) for td in sorted(set(r["test_date"] for r in sub))},
        }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "complete", "results": summary["results"], "elapsed": summary["elapsed"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
