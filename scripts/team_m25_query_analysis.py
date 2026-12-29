"""Ad-hoc table printer for team_m25_ml_20261229/analysis.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
e = json.loads((ROOT / "artifacts/team_m25_ml_20261229/analysis.json").read_text(encoding="utf-8"))
section = sys.argv[1] if len(sys.argv) > 1 else "all"


def print_cohort():
    print("=== COHORT/EXCLUSION ===")
    for p in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        ex = e["exclusion_audit"].get(p)
        if not ex:
            continue
        print(p, "manifest", ex["manifest_primary_cv_eligible"], "cohort", ex["m24_paired"], "excluded", ex["excluded"])
        print("  sensor_status", ex["excluded_by_sensor_status_pair_AB"])
        print("  excluded_by_class", ex["excluded_by_class"])
        print("  cohort_by_class", ex["cohort_by_class"])
        print("  excluded_by_date", ex["excluded_by_date"])
        print("  cohort_by_date", ex["cohort_by_date"])


def print_recall():
    for pack in ("Pack_4", "Pack_3", "Pack_1", "Pack_2"):
        print(f"=== {pack} per-class recall (ALL runs; mean over runs) ===")
        for v in ("M22_pack_local_humidity", "M13_pack_local_control"):
            o = e["m24_pack_summaries"][pack]["variants"][v]["overall"]
            print(" ", v, "bacc=%.4f macroF1=%.4f" % (o["mean_bacc"], o["mean_macro_f1"]))
            for c, r in o["per_class_recall"].items():
                print("   %-24s %.4f support %d" % (c, r, o["support"][c]))
        print("  by-direction M22 vs M13:")
        for d in ("A_to_B", "B_to_A"):
            m22 = e["m24_pack_summaries"][pack]["variants"]["M22_pack_local_humidity"]["by_direction"][d]
            m13 = e["m24_pack_summaries"][pack]["variants"]["M13_pack_local_control"]["by_direction"][d]
            print("   ", d, "M22 %.4f M13 %.4f delta %.4f" % (m22["mean_bacc"], m13["mean_bacc"], m22["mean_bacc"] - m13["mean_bacc"]))


def print_confusions():
    for pack in ("Pack_3", "Pack_4"):
        for v in ("M22_pack_local_humidity", "M13_pack_local_control"):
            o = e["m24_pack_summaries"][pack]["variants"][v]["overall"]
            cm = o["confusion_matrix"]
            labels = list(o["per_class_recall"])
            print(f"=== {pack} {v} confusion (sum over runs), pooled BACC {o['pooled_confusion_bacc']:.4f} ===")
            print("rows=true, cols=pred:", [x.replace(pack + "::", "") for x in labels])
            for i, label in enumerate(labels):
                print("  %-8s" % label.replace(pack + "::", ""), cm[i], "recall=%.3f" % o["per_class_recall"][label])
            # top off-diagonal confusions
            pairs = []
            for i in range(7):
                for j in range(7):
                    if i != j and cm[i][j]:
                        pairs.append((cm[i][j], labels[i].replace(pack + "::", ""), labels[j].replace(pack + "::", "")))
            pairs.sort(reverse=True)
            print("  top confusions:", pairs[:8])


def print_folds():
    print("=== FOLD DIAGNOSTICS (mean over 3 seeds) ===")
    for pack in ("Pack_3", "Pack_4", "Pack_1", "Pack_2"):
        print(f"--- {pack} ---")
        print("date       dir    ntest  m22     m13     delta   eta2   eta2wd  humRidge humNC  shift  centShift hShift")
        for r in e["_fold_rows"] if "_fold_rows" in e else []:
            pass
    # fold rows live in CSV
    import csv
    with (ROOT / "artifacts/team_m25_ml_20261229/fold_diagnostics.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for pack in ("Pack_3", "Pack_4", "Pack_1", "Pack_2"):
        print(f"--- {pack} ---")
        for r in rows:
            if r["pack"] != pack:
                continue
            print("%s %-6s %4s  %.3f  %.3f  %+.3f  %.3f  %.3f  %.3f  %.3f  %.2f  %.2f  %.2f" % (
                r["test_date"], r["direction"], r["n_test"],
                float(r["m22_bacc_mean3seeds"]), float(r["m13_bacc_mean3seeds"]), float(r["delta_mean3seeds"]),
                float(r["eta2_h_delta_outer_train"]), float(r["eta2_h_delta_within_date"]),
                float(r["humidity_only_ridge_bacc"]), float(r["humidity_only_nearest_centroid_bacc"]),
                float(r["test_mean_shift_std14"]), float(r["class_centroid_shift_std14"]),
                float(r["h_delta_shift_in_train_std"])))
    print("correlations:", json.dumps(e["fold_delta_humidity_correlations"], indent=2))


def print_humidity():
    print("=== HUMIDITY eta2 by pack/sensor ===")
    for p in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        d = e["humidity_diagnostics"][p]
        for s in ("A", "B"):
            v = d["per_sensor"][s]
            top = sorted(v["per_feature_eta2"].items(), key=lambda kv: -kv[1])[:4]
            print(p, s, "n=%d" % d["n"], "h_delta eta2 all %.3f within-date %.3f" % (
                v["h_delta_eta2_all"], v["h_delta_eta2_within_date"]),
                "top:", [(k, round(x, 3)) for k, x in top])


def print_deltas():
    print("=== DELTA DETAIL ===")
    for p in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        d = e["m24_pack_summaries"][p]["delta"]
        print(p, "overall %.4f wins %d/%d min %.3f max %.3f" % (
            d["overall_mean"], d["wins"], d["n_runs"], d["min"], d["max"]),
            "by_dir", {k: round(v["mean_delta"], 4) for k, v in d["by_direction"].items()},
            "LODO", {k: round(v, 4) for k, v in d["leave_one_date_out_mean_delta"].items() if v is not None})


if section in ("all", "cohort"):
    print_cohort()
if section in ("all", "recall"):
    print_recall()
if section in ("all", "confusions"):
    print_confusions()
if section in ("all", "folds"):
    print_folds()
if section in ("all", "humidity"):
    print_humidity()
if section in ("all", "deltas"):
    print_deltas()
