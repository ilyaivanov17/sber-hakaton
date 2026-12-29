"""Team M26: masked-summary / low-dimensional MLP on Pack_4 PT-005 634 + humidity.

Reproduces the Team Data summary-feature probe (124 masked channel/band summaries
+ optional raw BME688_H 4 features or M18 14-feature humidity) and tests whether
the LDA probe signal (.411 on PT-005 634+rawH) survives a nonlinear small MLP
under the exact M24 date folds, 3 seeds, fixed 30 epochs.

Source-only; PT-004/PT-005 are Q40_UNVERIFIED research paths. No Target access.
Output: artifacts/team_m25_ml_20261229/m26_summary_mlp_pack4/
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m18_humidity import humidity_values_from_row  # noqa: E402

import team_m25_pt005_vs_pt004_runner as p5  # noqa: E402

OUT = ROOT / "artifacts/team_m25_ml_20261229/m26_summary_mlp_pack4"
M24 = ROOT / "artifacts/m24_pack_4_m22_packlocal_source_cv_20261228"
PT005_CACHE = p5.PT005_CACHE_DEFAULT
MANIFEST = ROOT / "data/processed/pt004_7class_pack_manifests/Pack_4.csv"
PT004_CACHE = ROOT / "data/processed/pt004_7class_Pack_4_20261220"
RAW_SIGNAL_CSV = ROOT / "reports/team_data_20261229/source_signal_file_metrics.csv"
PROBE_SUMMARY = ROOT / "reports/team_data_20261229/pack4_probe_summary.json"
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float64)
BANDS = ((0.0, 200.0), (200.0, 250.0), (250.0, 300.0), (300.0, 350.0), (350.0, 1e9))
SEEDS = (42, 43, 44)
EPOCHS = 30
LABELS = pack_class_order("Pack_4")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summary_features(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Exact copy of the Team Data Pack_4 probe's 124-dim masked summary."""
    feats: list[float] = []
    grid = GRID.numpy()
    shared = [X[17] > 0.5, X[35] > 0.5]
    for d in range(2):
        for c in range(17):
            row = X[d * 18 + c]
            valid = M[d, c] & shared[d]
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
            f_frac = float((M[d] & bm.reshape(1, -1)).sum()) / (17 * int(bm.sum()))
            feats.extend((s_frac, f_frac))
        feats.append(float(shared[d].sum()) / 100.0)
    return np.asarray(feats, dtype=np.float64)


def load_pt004() -> dict:
    manifest = {r["sample_id"]: r for r in read_csv(MANIFEST) if r.get("primary_cv_eligible", "").strip().lower() == "true"}
    rows = read_csv(PT004_CACHE / "sensor_feature_manifest.csv")
    store = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        entry = torch.load(PT004_CACHE / row["feature_file"], map_location="cpu")
        mask_entry = torch.load(PT004_CACHE / row["feature_mask_file"], map_location="cpu")
        store[(row["sample_id"], row["sensor"])] = (
            entry["features"].numpy(),
            mask_entry["feature_mask"].numpy(),
        )
    paired = sorted(sid for sid in manifest if (sid, "A") in store and (sid, "B") in store)
    m24_ids = set()
    for path in (M24 / "predictions").glob("*.csv"):
        m24_ids.update(r["sample_id"] for r in read_csv(path))
    if set(paired) != m24_ids:
        raise RuntimeError("PT-004 paired cohort differs from M24 cohort")
    return {"manifest": manifest, "store": store, "ids": paired}


def load_pt005() -> dict:
    manifest = {r["sample_id"]: r for r in read_csv(MANIFEST) if r.get("primary_cv_eligible", "").strip().lower() == "true"}
    records = p5.load_pt005_records(PT005_CACHE, "Pack_4")
    paired = sorted(sid for sid in manifest if (sid, "A") in records and (sid, "B") in records)
    store = {}
    for sid in paired:
        for sensor in ("A", "B"):
            fx, mx = p5.load_pt005_pair(PT005_CACHE, records, sid, sensor)
            store[(sid, sensor)] = (fx.numpy(), mx.numpy())
    # M18-schema humidity: M24 CSV (485 pairs) + rebuilt PT-005-only rows (149 pairs)
    hum_rows = {}
    for row in read_csv(sorted((M24 / "humidity").glob("*_source_only_humidity_features.csv"))[0]):
        hum_rows[(row["sample_id"], row["sensor"])] = row
    extra_files = sorted((ROOT / "artifacts/team_m25_ml_20261229").glob("pt005_vs_pt004/*/pack_4_pt005_extra_humidity_features.csv"))
    if extra_files:
        for row in read_csv(extra_files[0]):
            hum_rows[(row["sample_id"], row["sensor"])] = row
    m18_h = {}
    for sid in paired:
        for sensor in ("A", "B"):
            row = hum_rows.get((sid, sensor))
            m18_h[(sid, sensor)] = humidity_values_from_row(row) if row is not None else [None] * 14
    # raw-scan 4 H features used by the probe
    raw_h = {}
    for row in read_csv(RAW_SIGNAL_CSV):
        if row["pack"] != "Pack_4":
            continue
        raw_h[(row["sample_id"], row["sensor"])] = [
            float(row[f]) if row.get(f) not in (None, "") else 0.0
            for f in ("h_delta", "h_purge_median", "h_analyte_median", "h_air_median")
        ]
    for sid in paired:
        for sensor in ("A", "B"):
            raw_h.setdefault((sid, sensor), [0.0, 0.0, 0.0, 0.0])
            m18_h[(sid, sensor)] = [0.0 if v is None else float(v) for v in m18_h[(sid, sensor)]]
    return {"manifest": manifest, "store": store, "ids": paired, "raw_h": raw_h, "m18_h": m18_h}


def build_configs(pt004: dict, pt005: dict) -> dict:
    """Return config -> {ids, X_by_sensor(H), y, dates, humidity_dims}."""
    def make(ids, store, hum):
        ids = sorted(ids)
        y = [LABELS.index(pt005["manifest"][sid]["class_label"]) for sid in ids]
        dates = [pt005["manifest"][sid]["measurement_date"] for sid in ids]
        x_by_sensor = {"A": [], "B": []}
        for sensor in ("A", "B"):
            for sid in ids:
                X, M = store[(sid, sensor)]
                s = summary_features(X, M)
                if hum == "none":
                    x_by_sensor[sensor].append(s)
                elif hum == "rawH4":
                    x_by_sensor[sensor].append(np.concatenate([s, np.asarray(pt005["raw_h"][(sid, sensor)], dtype=np.float64)]))
                elif hum == "M18H14":
                    x_by_sensor[sensor].append(np.concatenate([s, np.asarray(pt005["m18_h"][(sid, sensor)], dtype=np.float64)]))
                else:
                    raise ValueError(hum)
            x_by_sensor[sensor] = np.stack(x_by_sensor[sensor])
        return {"ids": ids, "y": np.asarray(y), "dates": dates, "x": x_by_sensor, "hum": hum}

    common = sorted(set(pt004["ids"]) & set(pt005["ids"]))
    configs = {}
    for cohort, ids, store in (
        ("PT005_634", pt005["ids"], pt005["store"]),
        ("PT005_485", common, pt005["store"]),
        ("PT004_485", pt004["ids"], pt004["store"]),
    ):
        for hum in ("none", "rawH4", "M18H14"):
            name = f"{cohort}_{hum}"
            configs[name] = make(ids, store, hum)
    return configs


class SmallMLP(nn.Module):
    def __init__(self, dim: int, hidden: tuple[int, int], dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden[0]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden[1], 7),
        )

    def forward(self, x):
        return self.net(x)


def fit_mlp(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, *, seed: int, hidden: tuple[int, int],
            weighted: bool, epochs: int = EPOCHS, batch_size: int = 64, lr: float = 1e-3, wd: float = 1e-4,
            dropout: float = 0.2) -> np.ndarray:
    scaler = StandardScaler().fit(Xtr)
    xtr = torch.tensor(scaler.transform(Xtr), dtype=torch.float32)
    xte = torch.tensor(scaler.transform(Xte), dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    counts = np.asarray([int((ytr == c).sum()) for c in range(7)], dtype=np.float64)
    if (counts == 0).any():
        raise RuntimeError("train fold missing class")
    weights = torch.tensor(len(ytr) / (7.0 * counts), dtype=torch.float32) if weighted else None
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    model = SmallMLP(Xtr.shape[1], hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = xtr.shape[0]
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr.index_select(0, idx))
            if weights is not None:
                loss = (F.cross_entropy(logits, yt.index_select(0, idx), reduction="none")
                        * weights.index_select(0, yt.index_select(0, idx))).mean()
            else:
                loss = F.cross_entropy(logits, yt.index_select(0, idx))
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return model(xte).argmax(dim=1).numpy()


def metric_row(yte: np.ndarray, pred: np.ndarray, labels: tuple[str, ...]) -> dict:
    rec = {}
    for c in range(7):
        idx = yte == c
        rec[labels[c]] = float((pred[idx] == c).mean()) if idx.any() else 0.0
    return {
        "bacc": float(balanced_accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro")),
        "accuracy": float((pred == yte).mean()),
        "per_class_recall": rec,
        "predicted_counts": {labels[c]: int((pred == c).sum()) for c in range(7)},
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)
    pt004 = load_pt004()
    pt005 = load_pt005()
    configs = build_configs(pt004, pt005)
    print(json.dumps({"stage": "loaded", "pt004_ids": len(pt004["ids"]), "pt005_ids": len(pt005["ids"]),
                      "configs": list(configs)}), flush=True)

    runs = []
    for name, cfg in configs.items():
        ids, y, dates, x = cfg["ids"], cfg["y"], cfg["dates"], cfg["x"]
        unique_dates = sorted(set(dates))
        if len(unique_dates) < 2:
            raise RuntimeError("need >=2 dates")
        for direction, train_sensor, test_sensor in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            X = x[train_sensor]  # source sensor rows for this ID order
            Xt = x[test_sensor]
            for test_date in unique_dates:
                tr = [i for i, d in enumerate(dates) if d != test_date]
                te = [i for i, d in enumerate(dates) if d == test_date]
                if len(set(y[tr])) != 7 or len(set(y[te])) != 7:
                    raise RuntimeError(f"{name} fold {test_date} missing classes")
                Xtr, Xte, ytr, yte = X[tr], Xt[te], y[tr], y[te]
                scaler = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

                # deterministic linear probes (probe parity)
                for model_name, model in (
                    ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                    ("logreg", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
                ):
                    model.fit(Xtr_s, ytr)
                    pred = model.predict(Xte_s)
                    row = {"config": name, "model": model_name, "direction": direction, "test_date": test_date,
                           "seed": None, "n_train": len(tr), "n_test": len(te), **metric_row(yte, pred, LABELS)}
                    runs.append(row)
                    if model_name == "lda":
                        with (OUT / "predictions" / f"{name}_lda_{direction}_{test_date}.csv").open(
                            "w", encoding="utf-8-sig", newline=""
                        ) as stream:
                            w = csv.writer(stream)
                            w.writerow(["sample_id", "true_label", "predicted_label"])
                            for sid, yt_i, yp_i in zip([ids[i] for i in te], yte.tolist(), pred.tolist()):
                                w.writerow([sid, LABELS[yt_i], LABELS[yp_i]])

                # MLP variants (3 seeds, fixed 30 epochs)
                mlp_specs = (
                    ("mlp_small_bal", (64, 32), True),
                    ("mlp_small_unw", (64, 32), False),
                    ("mlp_wide_bal", (128, 64), True),
                )
                for model_name, hidden, weighted in mlp_specs:
                    for seed in SEEDS:
                        pred = fit_mlp(Xtr, ytr, Xte, seed=seed, hidden=hidden, weighted=weighted)
                        row = {"config": name, "model": model_name, "direction": direction, "test_date": test_date,
                               "seed": seed, "n_train": len(tr), "n_test": len(te), **metric_row(yte, pred, LABELS)}
                        runs.append(row)
                last = runs[-1]
                print(json.dumps({"stage": "fold_done", "config": name, "direction": direction,
                                  "test_date": test_date, "n_test": len(te),
                                  "lda_bacc": round(next(r["bacc"] for r in runs if r["config"] == name and r["model"] == "lda" and r["direction"] == direction and r["test_date"] == test_date), 6),
                                  "mlp_small_bal_bacc": round(statistics.mean(r["bacc"] for r in runs if r["config"] == name and r["model"] == "mlp_small_bal" and r["direction"] == direction and r["test_date"] == test_date), 6)}), flush=True)

    # aggregate
    agg = {}
    for row in runs:
        key = f"{row['config']}|{row['model']}"
        agg.setdefault(key, []).append(row)
    summary = {}
    for key, rows in agg.items():
        summary[key] = {
            "n_runs": len(rows),
            "mean_bacc": statistics.mean(r["bacc"] for r in rows),
            "std_bacc": statistics.pstdev([r["bacc"] for r in rows]) if len(rows) > 1 else 0.0,
            "mean_macro_f1": statistics.mean(r["macro_f1"] for r in rows),
            "mean_accuracy": statistics.mean(r["accuracy"] for r in rows),
            "A_to_B": statistics.mean(r["bacc"] for r in rows if r["direction"] == "A_to_B"),
            "B_to_A": statistics.mean(r["bacc"] for r in rows if r["direction"] == "B_to_A"),
            "by_date": {d: statistics.mean(r["bacc"] for r in rows if r["test_date"] == d) for d in sorted({r["test_date"] for r in rows})},
            "per_class_recall_mean": {c: statistics.mean(r["per_class_recall"][c] for r in rows) for c in LABELS},
        }
        seeds = sorted({r["seed"] for r in rows if r["seed"] is not None})
        if seeds:
            summary[key]["by_seed"] = {str(s): statistics.mean(r["bacc"] for r in rows if r["seed"] == s) for s in seeds}

    # probe parity
    probe = json.loads(PROBE_SUMMARY.read_text(encoding="utf-8"))
    probe_map = {
        "PT005_634_none": "PT005_634",
        "PT005_634_rawH4": "PT005_634_plus_H",
        "PT004_485_none": "PT004_485",
    }
    parity = {}
    for my_cfg, probe_cfg in probe_map.items():
        for model_name in ("lda", "logreg"):
            mine = {(r["direction"], r["test_date"]): r for r in runs if r["config"] == my_cfg and r["model"] == model_name}
            theirs = [r for r in probe["results"] if r["config"] == probe_cfg and r["model"] == model_name]
            diffs_bacc, diffs_f1, matches = [], [], 0
            for row in theirs:
                key = (row["direction"], row["test_date"])
                if key in mine:
                    diffs_bacc.append(abs(mine[key]["bacc"] - row["bacc"]))
                    diffs_f1.append(abs(mine[key]["macro_f1"] - row["macro_f1"]))
                    matches += 1
            parity[f"{my_cfg}|{model_name} vs probe {probe_cfg}|{model_name}"] = {
                "matched_folds": matches, "max_abs_bacc_diff": max(diffs_bacc) if diffs_bacc else None,
                "max_abs_macro_f1_diff": max(diffs_f1) if diffs_f1 else None,
                "my_mean_bacc": summary[f"{my_cfg}|{model_name}"]["mean_bacc"],
                "probe_mean_bacc": probe["summary"][f"{probe_cfg}|{model_name}"]["bacc_mean"],
            }

    # cohort parity
    m24_ids = set()
    for path in (M24 / "predictions").glob("*.csv"):
        m24_ids.update(r["sample_id"] for r in read_csv(path))
    cohort = {
        "PT005_634": {
            "n": len(pt005["ids"]),
            "by_date": dict(Counter(pt005["manifest"][s]["measurement_date"] for s in pt005["ids"])),
            "by_class": dict(Counter(pt005["manifest"][s]["class_label"].split("::")[-1] for s in pt005["ids"])),
            "m24_common": len(set(pt005["ids"]) & m24_ids),
            "pt005_only": len(set(pt005["ids"]) - m24_ids),
        },
        "PT004_485": {
            "n": len(pt004["ids"]),
            "by_date": dict(Counter(pt004["manifest"][s]["measurement_date"] for s in pt004["ids"])),
            "by_class": dict(Counter(pt004["manifest"][s]["class_label"].split("::")[-1] for s in pt004["ids"])),
            "equals_m24_cohort": set(pt004["ids"]) == m24_ids,
        },
        "PT005_485_subset": {
            "n": len(sorted(set(pt004["ids"]) & set(pt005["ids"]))),
            "same_ids_as_PT004_485": sorted(set(pt004["ids"]) & set(pt005["ids"])) == sorted(pt004["ids"]),
        },
    }

    # external references (M25 PT-005 M22 experiments and LDA probe)
    references = {
        "M24_PT004_485_M22_selected": 0.182643053646455,
        "M24_PT004_485_M13_selected": 0.19054305409454997,
        "PT005_634_M22_selected": 0.24790729423082364,
        "PT005_634_M13_selected": 0.2177058239120564,
        "PT005_485_M22_selected": 0.231230,
        "PT005_634_M22_fixed30": 0.312000,
        "PT005_485_M22_fixed30": 0.299600,
        "PT004_485_M22_fixed30": 0.185000,
        "PT005_634_M22_fixed10": 0.238900,
        "probe_PT005_634_plus_H_lda": 0.410992,
        "probe_PT005_634_lda": 0.328035,
        "probe_PT004_485_lda": 0.144375,
    }

    payload = {
        "experiment": "TEAM_M26_PACK4_SUMMARY_MLP",
        "created_local": "2026-12-29",
        "scope": "Source-only Pack_4 research; PT-004/PT-005 are Q40_UNVERIFIED; not competition-eligible; no Target access.",
        "cohort": cohort,
        "protocol": "M24 date-held-out folds (leave-one-Source-date-out), 3 seeds for MLP, fixed 30 epochs; LDA/logreg are deterministic probes fit on the same folds.",
        "features": {
            "summary124": "Team Data probe's masked per-direction/channel mean/std/coverage + 5 band support fractions + shared mask coverage (124 dims)",
            "rawH4": "raw-scan BME688_H features h_delta,h_purge_median,h_analyte_median,h_air_median (as in probe)",
            "M18H14": "M18 14-feature humidity schema (M24 Source-only rebuild; PT-005-only IDs rebuilt from raw Source with M24 extractor)",
        },
        "models": {
            "lda": "sklearn LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto') on train-standardized features",
            "logreg": "sklearn LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000)",
            "mlp_small_bal": "torch MLP D-64-32-7, GELU, dropout 0.2, AdamW lr 1e-3 wd 1e-4, batch 64, 30 fixed epochs, class-weighted CE",
            "mlp_small_unw": "same MLP without class weights",
            "mlp_wide_bal": "torch MLP D-128-64-7, class-weighted CE, otherwise same",
        },
        "summary": summary,
        "probe_parity": parity,
        "references": references,
        "seeds": list(SEEDS),
        "target_data_used": False,
        "target_features_accessed": False,
        "target_labels_accessed": False,
        "target_calibration_or_adaptation": False,
        "q40_status": "Q40_UNVERIFIED",
        "competition_eligible": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    scalar_fields = ["config", "model", "direction", "test_date", "seed", "n_train", "n_test", "bacc", "macro_f1", "accuracy"]
    with (OUT / "runs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=scalar_fields)
        w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k) for k in scalar_fields})

    # concise stdout
    for key in sorted(summary):
        v = summary[key]
        print(f"{key}: mean={v['mean_bacc']:.6f} A->B={v['A_to_B']:.4f} B->A={v['B_to_A']:.4f} "
              f"by_date={ {d: round(x, 4) for d, x in v['by_date'].items()} }")
    print(json.dumps({"parity": parity, "elapsed": payload["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
