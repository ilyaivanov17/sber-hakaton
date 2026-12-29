#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cheap Source-only Pack_4 cohort / support-representation probe (team_data).

Compares fixed date-fold cross-sensor probes on Pack_4 Source:
  * PT-004 legacy cache, 485 paired cohort (current M24 cohort);
  * PT-005 paired-V-cycle cache, same 485 pairs (representation effect);
  * PT-005 cache, full 634 paired cohort (cohort + representation);
  * PT-005 634 + BME688_H features rebuilt from Source raw files;
  * PT-005 634 restricted to below-200 C or >=200 C grid cells.
Deterministic shrinkage LDA and class-balanced logistic regression on masked
summary features. Diagnostic only; not an M13/M24-equivalent model estimate,
not production, no target access. Output under reports/team_data_20261229/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float64)
BANDS = ((0.0, 200.0), (200.0, 250.0), (250.0, 300.0), (300.0, 350.0), (350.0, 1e9))
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")


def summary_features(X: np.ndarray, M: np.ndarray, band=None) -> list[float]:
    """Masked means/stds/counts per channel row + band support fractions (124 dims)."""
    feats: list[float] = []
    grid = GRID.numpy()
    shared = [X[17] > 0.5, X[35] > 0.5]
    band_mask = None
    if band is not None:
        band_mask = (grid >= band[0]) & (grid < band[1])
    for d in range(2):
        for c in range(17):
            row = X[d * 18 + c]
            valid = M[d, c] & shared[d]
            if band_mask is not None:
                valid = valid & band_mask
            n = int(valid.sum())
            if n:
                vals = row[valid]
                feats.append(float(vals.mean()))
                feats.append(float(vals.std()) if n > 1 else 0.0)
                feats.append(n / 100.0)
            else:
                feats.extend((0.0, 0.0, 0.0))
    for d in range(2):
        for low, high in BANDS:
            bm = (grid >= low) & (grid < high)
            s_frac = float((shared[d] & bm).sum()) / max(1, int(bm.sum()))
            f_frac = float((M[d] & bm.reshape(1, -1)).sum()) / max(1, 17 * int(bm.sum()))
            feats.extend((s_frac, f_frac))
        feats.append(float(shared[d].sum()) / 100.0)
    return feats


def load_pt004() -> dict:
    base = ROOT / "data/processed/pt004_7class_Pack_4_20261220"
    out = {}
    with (base / "sensor_feature_manifest.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "ok":
                continue
            X = torch.load(base / row["feature_file"], map_location="cpu")["features"].numpy()
            M = torch.load(base / row["feature_mask_file"], map_location="cpu")["feature_mask"].numpy()
            out[(row["sample_id"], row["sensor"])] = (X, M)
    return out


def load_pt005(cache: Path) -> dict:
    out = {}
    with (cache / "records.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["pack"] != "Pack_4" or rec.get("status") != "feature_ready":
                continue
            entry = torch.load(cache / rec["entry_path"], map_location="cpu")
            X = entry["features"].numpy()
            M = entry["feature_mask"].numpy()
            out[(rec["sample_id"], rec["sensor"])] = (X, M)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "reports/team_data_20261229"))
    parser.add_argument("--pt005-cache", default=str(Path(os.environ.get("LOCALAPPDATA", "")) / "mox_pt005_source_cache_v2" / "50d14f5d67895cc3"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    with (ROOT / "data/processed/pt004_7class_pack_manifests/Pack_4.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("primary_cv_eligible") or "").strip().lower() == "true":
                manifest[row["sample_id"]] = row
    labels = {sid: CLASSES.index(row["class_label"].split("::")[-1]) for sid, row in manifest.items()}
    dates = {sid: row["measurement_date"] for sid, row in manifest.items()}

    # raw-scan humidity summaries
    humidity = {}
    scan_csv = out_dir / "source_signal_file_metrics.csv"
    if scan_csv.is_file():
        with scan_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["pack"] != "Pack_4":
                    continue
                key = (row["sample_id"], row["sensor"])
                humidity[key] = [float(row[f]) if row.get(f) not in (None, "") else 0.0 for f in
                                 ("h_delta", "h_purge_median", "h_analyte_median", "h_air_median")]

    pt004 = load_pt004()
    pt005 = load_pt005(Path(args.pt005_cache))
    all_ids = sorted(manifest)
    paired_pt004 = {sid for sid in all_ids if (sid, "A") in pt004 and (sid, "B") in pt004}
    paired_pt005 = {sid for sid in all_ids if (sid, "A") in pt005 and (sid, "B") in pt005}
    common = paired_pt004 & paired_pt005
    new_ids = paired_pt005 - paired_pt004
    print(f"paired pt004={len(paired_pt004)} pt005={len(paired_pt005)} common={len(common)} new={len(new_ids)}", flush=True)

    configs = {
        "PT004_485": ("pt004", paired_pt004, None),
        "PT005_485": ("pt005", common, None),
        "PT005_634": ("pt005", paired_pt005, None),
        "PT005_634_lt200": ("pt005", paired_pt005, (0.0, 200.0)),
        "PT005_634_ge200": ("pt005", paired_pt005, (200.0, 350.0)),
    }
    feat_cache: dict[tuple, np.ndarray] = {}
    for name, (source, ids, band) in configs.items():
        store = pt004 if source == "pt004" else pt005
        for sid in ids:
            for sensor in ("A", "B"):
                key = (name, sid, sensor)
                if key in feat_cache:
                    continue
                X, M = store[(sid, sensor)]
                feat_cache[key] = np.asarray(summary_features(X, M, band), dtype=np.float64)
    # humidity variants use full PT005 features + H
    hum_cache = {}
    for sid in paired_pt005:
        for sensor in ("A", "B"):
            base = feat_cache[("PT005_634", sid, sensor)]
            hvec = np.asarray(humidity.get((sid, sensor), [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
            hum_cache[(sid, sensor)] = np.concatenate([base, hvec])

    dates_unique = sorted(set(dates.values()))
    results = []
    for config_name, (source, ids, band) in configs.items():
        for direction, train_sensor, test_sensor in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            for test_date in dates_unique:
                train_ids = [sid for sid in ids if dates[sid] != test_date]
                test_ids = [sid for sid in ids if dates[sid] == test_date]
                if not train_ids or not test_ids:
                    continue
                if config_name.endswith("+H"):
                    Xtr = np.stack([hum_cache[(sid, train_sensor)] for sid in train_ids])
                    Xte = np.stack([hum_cache[(sid, test_sensor)] for sid in test_ids])
                else:
                    Xtr = np.stack([feat_cache[(config_name, sid, train_sensor)] for sid in train_ids])
                    Xte = np.stack([feat_cache[(config_name, sid, test_sensor)] for sid in test_ids])
                ytr = np.asarray([labels[sid] for sid in train_ids])
                yte = np.asarray([labels[sid] for sid in test_ids])
                scaler = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
                for model_name, model in (
                    ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                    ("logreg", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
                ):
                    model.fit(Xtr_s, ytr)
                    pred = model.predict(Xte_s)
                    bacc = balanced_accuracy_score(yte, pred)
                    row = {
                        "config": config_name, "model": model_name, "direction": direction,
                        "test_date": test_date, "n_train": len(train_ids), "n_test": len(test_ids),
                        "bacc": round(float(bacc), 6),
                        "macro_f1": round(float(f1_score(yte, pred, average="macro")), 6),
                        "n_classes_test": len(set(yte.tolist())),
                    }
                    # subset diagnostics for old/new cohort (PT005_634 only)
                    if config_name == "PT005_634":
                        old_mask = np.asarray([sid in paired_pt004 for sid in test_ids])
                        new_mask = ~old_mask
                        for group, mask in (("old485", old_mask), ("new149", new_mask)):
                            if mask.any() and len(set(yte[mask].tolist())) > 1:
                                row[f"bacc_{group}"] = round(float(balanced_accuracy_score(yte[mask], pred[mask])), 6)
                            else:
                                row[f"bacc_{group}"] = None
                    results.append(row)
    # humidity variant (features built from PT005_634 + 4 H dims)
    for direction, train_sensor, test_sensor in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        for test_date in dates_unique:
            train_ids = [sid for sid in paired_pt005 if dates[sid] != test_date]
            test_ids = [sid for sid in paired_pt005 if dates[sid] == test_date]
            if not train_ids or not test_ids:
                continue
            Xtr = np.stack([hum_cache[(sid, train_sensor)] for sid in train_ids])
            Xte = np.stack([hum_cache[(sid, test_sensor)] for sid in test_ids])
            ytr = np.asarray([labels[sid] for sid in train_ids])
            yte = np.asarray([labels[sid] for sid in test_ids])
            scaler = StandardScaler().fit(Xtr)
            Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
            for model_name, model in (
                ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                ("logreg", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
            ):
                model.fit(Xtr_s, ytr)
                pred = model.predict(Xte_s)
                results.append({
                    "config": "PT005_634_plus_H", "model": model_name, "direction": direction,
                    "test_date": test_date, "n_train": len(train_ids), "n_test": len(test_ids),
                    "bacc": round(float(balanced_accuracy_score(yte, pred)), 6),
                    "macro_f1": round(float(f1_score(yte, pred, average="macro")), 6),
                    "n_classes_test": len(set(yte.tolist())),
                    "bacc_old485": None, "bacc_new149": None,
                })

    with (out_dir / "pack4_probe_runs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields: list[str] = []
        for row in results:
            for key in row:
                if key not in fields:
                    fields.append(key)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    agg = {}
    for r in results:
        key = f"{r['config']}|{r['model']}"
        agg.setdefault(key, []).append(r)
    summary = {}
    for key, rows in agg.items():
        summary[key] = {
            "n_runs": len(rows),
            "bacc_mean": round(statistics.mean(r["bacc"] for r in rows), 6),
            "bacc_p50": round(statistics.median(r["bacc"] for r in rows), 6),
            "bacc_min": min(r["bacc"] for r in rows),
            "bacc_max": max(r["bacc"] for r in rows),
            "macro_f1_mean": round(statistics.mean(r["macro_f1"] for r in rows), 6),
            "A_to_B": round(statistics.mean(r["bacc"] for r in rows if r["direction"] == "A_to_B"), 6),
            "B_to_A": round(statistics.mean(r["bacc"] for r in rows if r["direction"] == "B_to_A"), 6),
            "by_date": {d: round(statistics.mean(r["bacc"] for r in rows if r["test_date"] == d), 6)
                        for d in sorted(set(r["test_date"] for r in rows))},
        }
        if any(r.get("bacc_old485") is not None for r in rows):
            summary[key]["bacc_old485"] = round(statistics.mean(
                r["bacc_old485"] for r in rows if r.get("bacc_old485") is not None), 6)
            summary[key]["bacc_new149"] = round(statistics.mean(
                r["bacc_new149"] for r in rows if r.get("bacc_new149") is not None), 6)
    payload = {
        "title": "Pack_4 Source-only cohort/support linear-summary probe",
        "scope": "Source Pack_4 only; PT-004/PT-005 Q40_UNVERIFIED; deterministic date folds; cheap summary probe, NOT an MLP estimate.",
        "cohort": {"paired_pt004": len(paired_pt004), "paired_pt005": len(paired_pt005),
                   "common": len(common), "new_pairs_pt005_only": len(new_ids)},
        "summary": summary,
        "results": results,
        "target_data_used": False,
    }
    (out_dir / "pack4_probe_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, val in summary.items():
        print(f"{key}: bacc={val['bacc_mean']} (A->B {val['A_to_B']}, B->A {val['B_to_A']}) "
              f"f1={val['macro_f1_mean']} old485={val.get('bacc_old485')} new149={val.get('bacc_new149')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
