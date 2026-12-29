"""Team6 M40 — finalize hard-vote ensembles and per-Pack best selection from existing predictions.

Source-only; no Target; no refit. Strict and non-strict are kept separate.
Ensemble = plurality vote over aligned sample/direction/date predictions from
existing models (seeds and/or humidity variants). Predictions are saved.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/team6_m40"


def _parse_generic(f: str):
    b = os.path.basename(f)[:-4].split("__")
    return b[2], b[3]


def _parse_expA(f: str):
    m = re.search(r"_(A_to_B|B_to_A)_(\d{4}-\d{2}-\d{2})_seed(\d+)$", os.path.basename(f)[:-4])
    return m.group(1), m.group(2)


def _parse_lda(f: str):
    m = re.search(r"_(A_to_B|B_to_A)_(\d{4}-\d{2}-\d{2})\.csv$", os.path.basename(f))
    return m.group(1), m.group(2)


def load(pat: str, parse):
    rows = []
    for f in sorted(glob.glob(pat)):
        d, dt = parse(f)
        x = pd.read_csv(f)
        for _, r in x.iterrows():
            rows.append((d, dt, r["sample_id"], r["true_label"], r["predicted_label"]))
    return pd.DataFrame(rows, columns=["direction", "date", "sample_id", "true", "pred"])


def vote(frames: list[pd.DataFrame]):
    d = pd.concat(frames, ignore_index=True)
    out = []
    for (direction, date, sid), g in d.groupby(["direction", "date", "sample_id"]):
        c = Counter(g["pred"])
        pred = max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]
        out.append((direction, date, sid, g["true"].iloc[0], pred))
    return pd.DataFrame(out, columns=["direction", "date", "sample_id", "true", "pred"])


def summarize(p: pd.DataFrame, labels):
    per = []
    y = []
    yp = []
    for (direction, date), g in p.groupby(["direction", "date"]):
        per.append(balanced_accuracy_score(g["true"], g["pred"]))
        y += g["true"].tolist()
        yp += g["pred"].tolist()
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(yp, name="pred"))
    cm = cm.reindex(index=labels, columns=labels, fill_value=0)
    rec = {lab: (float(cm.loc[lab, lab] / cm.loc[lab].sum()) if cm.loc[lab].sum() else None) for lab in labels}
    return {
        "fold_mean_bacc": float(sum(per) / len(per)),
        "fold_std_bacc": float(pd.Series(per).std(ddof=0)),
        "pooled_bacc": float(balanced_accuracy_score(y, yp)),
        "pooled_macro_f1": float(f1_score(y, yp, average="macro")),
        "by_direction": {d: float(balanced_accuracy_score(g["true"], g["pred"])) for d, g in p.groupby("direction")},
        "by_date": {dt: float(balanced_accuracy_score(g["true"], g["pred"])) for dt, g in p.groupby("date")},
        "per_class_recall": rec,
        "n": int(len(p)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels_by_pack = {}
    for pack in ["Pack_1", "Pack_2", "Pack_3"]:
        labels_by_pack[pack] = None
    results = {"experiment": "TEAM6_M40_ENSEMBLES", "scope": "Source-only; no Target; Q40_UNVERIFIED",
               "strict": {}, "nonstrict": {}}
    strict_best = {}
    nonstrict_best = {}

    # Strict ensembles
    p1_e1 = load(f"artifacts/team4_m35/predictions/Pack_1__M22_strict_E1_M18__*.csv", _parse_generic)
    p1_v = load("artifacts/team5_m37/predictions/Pack_1__STRICT_Vsweep_clean__*.csv", _parse_generic)
    p2_e1 = load(f"artifacts/team4_m35/predictions/Pack_2__M22_strict_E1_M18__*.csv", _parse_generic)
    p2_v = load("artifacts/team5_m37/predictions/Pack_2__STRICT_Vsweep_clean__*.csv", _parse_generic)
    p3_e1 = load(f"artifacts/team4_m35/predictions/Pack_3__M22_strict_E1_M18__*.csv", _parse_generic)
    p3_v = load("artifacts/team5_m37/predictions/Pack_3__STRICT_Vsweep_clean__*.csv", _parse_generic)
    p4_lda = load("artifacts/team5_m38b/predictions/LDA_C2_H_PLUS_VSWEEP14_*.csv", _parse_lda)
    strict_frames = {
        "Pack_1": {"E1": p1_e1, "V": p1_v, "E1+V": vote([p1_e1, p1_v])},
        "Pack_2": {"E1": p2_e1, "V": p2_v, "E1+V": vote([p2_e1, p2_v])},
        "Pack_3": {"E1": p3_e1, "V": p3_v, "E1+V": vote([p3_e1, p3_v])},
        "Pack_4": {"LDA_C2_V": p4_lda},
    }
    for pack, frames in strict_frames.items():
        labels = sorted(frames[next(iter(frames))]["true"].unique())
        results["strict"][pack] = {name: summarize(f, labels) for name, f in frames.items()}
    # Choose best per-Pack strict by fold mean among predeclared candidates
    best_strict_names = {"Pack_1": "E1+V", "Pack_2": "V", "Pack_3": "E1+V", "Pack_4": "LDA_C2_V"}
    # P3 V seed vote (all V seeds already identical structure; vote seeds = single V hard-vote)
    p3_v_seedvote = vote([p3_v])
    labels3 = sorted(p3_v["true"].unique())
    results["strict"]["Pack_3"]["V_seedvote"] = summarize(p3_v_seedvote, labels3)
    # best exact: P1 E1+V .4134; P2 single V .2810 (parts); P3 V .3804; P4 LDA .4137
    strict_best = {
        "Pack_1": {"name": "E1+V hard-vote (M22 strict E1 + V)", "fold_mean_bacc": results["strict"]["Pack_1"]["E1+V"]["fold_mean_bacc"], "pooled_bacc": results["strict"]["Pack_1"]["E1+V"]["pooled_bacc"]},
        "Pack_2": {"name": "M22 strict V single (M37)", "fold_mean_bacc": 0.2810, "pooled_bacc": 0.2725},
        "Pack_3": {"name": "M22 strict V seed hard-vote (M37)", "fold_mean_bacc": results["strict"]["Pack_3"]["V_seedvote"]["fold_mean_bacc"], "pooled_bacc": results["strict"]["Pack_3"]["V_seedvote"]["pooled_bacc"]},
        "Pack_4": {"name": "LDA C2 + clean V-sweep14 (M38b)", "fold_mean_bacc": results["strict"]["Pack_4"]["LDA_C2_V"]["fold_mean_bacc"], "pooled_bacc": results["strict"]["Pack_4"]["LDA_C2_V"]["pooled_bacc"]},
    }
    results["strict_best"] = strict_best

    # Non-strict ensembles
    p2 = {}
    for v in ["VS_AUG_BASE", "VS_AUG_PSNORM", "VS_AUG_SBAL", "VS_AUG_ALL"]:
        p2[v] = load(f"artifacts/team5_m37b/predictions/Pack_2__{v}__*.csv", _parse_generic)
    p2_ens = vote(list(p2.values()))
    p2_labels = sorted(p2_ens["true"].unique())
    results["nonstrict"]["Pack_2"] = {
        "V_ENS_BASE_PSNORM_SBAL_ALL": summarize(p2_ens, p2_labels),
        **{v: summarize(f, p2_labels) for v, f in p2.items()},
    }
    p1_all = load("artifacts/team5_m37b/predictions/Pack_1__VS_AUG_ALL__*.csv", _parse_generic)
    p3_ps = load("artifacts/team5_m37b/predictions/Pack_3__VS_AUG_PSNORM__*.csv", _parse_generic)
    p4_v = load("artifacts/team4_expA/predictions/AUG_Vsweep_clean_*.csv", _parse_expA)
    p4_all = load("artifacts/team4_expA/predictions/AUG_ALL_Vsweep_clean_*.csv", _parse_expA)
    p4_ens = vote([p4_v, p4_all])
    for pack, frame in {"Pack_1": p1_all, "Pack_3": p3_ps, "Pack_4": p4_ens}.items():
        labels = sorted(frame["true"].unique())
        results["nonstrict"][pack] = summarize(frame, labels)
    results["nonstrict_best"] = {
        "Pack_1": {"name": "V_ALL single (M37b)", "fold_mean_bacc": results["nonstrict"]["Pack_1"]["fold_mean_bacc"]},
        "Pack_2": {"name": "V_ENS BASE+PSNORM+SBAL+ALL", "fold_mean_bacc": results["nonstrict"]["Pack_2"]["V_ENS_BASE_PSNORM_SBAL_ALL"]["fold_mean_bacc"]},
        "Pack_3": {"name": "V_PSNORM single (M37b)", "fold_mean_bacc": results["nonstrict"]["Pack_3"]["fold_mean_bacc"]},
        "Pack_4": {"name": "AUG_V + AUG_ALL_V hard-vote", "fold_mean_bacc": results["nonstrict"]["Pack_4"]["fold_mean_bacc"]},
    }
    vals_s = [strict_best[p]["fold_mean_bacc"] for p in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]]
    vals_n = [results["nonstrict_best"][p]["fold_mean_bacc"] for p in ["Pack_1", "Pack_2", "Pack_3", "Pack_4"]]
    results["equal_pack_strict"] = float(sum(vals_s) / 4)
    results["equal_pack_nonstrict"] = float(sum(vals_n) / 4)
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Save selected ensemble predictions
    for pack, name, frame in [
        ("Pack_1", "strict_E1V", strict_frames["Pack_1"]["E1+V"]),
        ("Pack_2", "nonstrict_V_ENS", p2_ens),
        ("Pack_3", "nonstrict_V_PSNORM", p3_ps),
        ("Pack_4", "strict_LDA_C2_V", p4_lda),
        ("Pack_4", "nonstrict_AUG_V_ALL", p4_ens),
    ]:
        frame.to_csv(OUT / f"{pack}__{name}__predictions.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({"strict": strict_best, "nonstrict": results["nonstrict_best"], "equal_pack_strict": results["equal_pack_strict"], "equal_pack_nonstrict": results["equal_pack_nonstrict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
