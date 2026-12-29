"""M27 (Team 2): PyTorch regularized linear classifier equivalent to shrinkage LDA.

Features: compact 124-dim masked summary (Team Data probe) + rawH4 V-sweep/BME688_H
summary (h_delta, h_purge_median, h_analyte_median, h_air_median; existing rawH4,
V-sweep-only replacement CSV can be swapped in via --humidity-csv later).
PT-005 cohorts / leave-one-Source-date-out folds, three direction folds, as M24/M26.

Candidates:
  * torch_lda: closed-form Ledoit-Wolf shrinkage LDA implemented in pure PyTorch
    (per-class standardized Ledoit-Wolf covariance, prior-weighted, least-squares
    discriminant) -- equivalent to sklearn LinearDiscriminantAnalysis(lsqr, auto).
  * torch_logreg: PyTorch multinomial logistic regression (class-balanced, L2,
    3 seeds) as a learned linear baseline.
References: sklearn LDA, sklearn LogReg (probe parity), and existing M13/M22 runs.

Source-only; PT-004/PT-005 are Q40_UNVERIFIED; no Target access.
Output: artifacts/team2_m27/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.torch_native.contracts import pack_class_order  # noqa: E402
import team_m25_pt005_vs_pt004_runner as p5  # noqa: E402

OUT_DEFAULT = ROOT / "artifacts/team2_m27"
PT005_CACHE = p5.PT005_CACHE_DEFAULT
MANIFEST_DIR = ROOT / "data/processed/pt004_7class_pack_manifests"
RAW_SIGNAL_CSV = ROOT / "reports/team_data_20261229/source_signal_file_metrics.csv"
GRID = torch.linspace(168.0, 395.0, 100, dtype=torch.float64)
BANDS = ((0.0, 200.0), (200.0, 250.0), (250.0, 300.0), (300.0, 350.0), (350.0, 1e9))
SEEDS = (42, 43, 44)
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
M24_DIRS = {
    "Pack_1": ROOT / "artifacts/m24_pack_1_m22_packlocal_source_cv_20261228",
    "Pack_2": ROOT / "artifacts/m24_pack_2_m22_packlocal_source_cv_20261228",
    "Pack_3": ROOT / "artifacts/m24_pack3_m22_packlocal_source_cv_20261228",
    "Pack_4": ROOT / "artifacts/m24_pack_4_m22_packlocal_source_cv_20261228",
}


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


ACTIVE_HUM_COLS: list[str] = []


def load_raw_humidity(path: Path) -> dict[tuple[str, str], list[float]]:
    """Load 4 humidity summary dims. Prefer V-sweep-only v_h_* columns when present."""
    table = {}
    if not path.is_file():
        return table
    rows = read_csv(path)
    header = set(rows[0].keys()) if rows else set()
    if {"v_h_delta", "v_h_purge_median", "v_h_analyte_median", "v_h_air_median"} <= header:
        cols = ("v_h_delta", "v_h_purge_median", "v_h_analyte_median", "v_h_air_median")
    else:
        cols = ("h_delta", "h_purge_median", "h_analyte_median", "h_air_median")
    ACTIVE_HUM_COLS[:] = list(cols)
    for row in rows:
        table[(row["sample_id"], row["sensor"])] = [
            float(row[c]) if row.get(c) not in (None, "") else 0.0 for c in cols
        ]
    return table


def load_pack(pack: str, raw_h: dict, humidity_csv: Path | None) -> dict:
    manifest = {
        r["sample_id"]: r for r in read_csv(MANIFEST_DIR / f"{pack}.csv")
        if r.get("primary_cv_eligible", "").strip().lower() == "true"
    }
    records = p5.load_pt005_records(PT005_CACHE, pack)
    paired = sorted(sid for sid in manifest if (sid, "A") in records and (sid, "B") in records)
    labels = pack_class_order(pack)
    label_index = {name: i for i, name in enumerate(labels)}
    y = np.asarray([label_index[manifest[sid]["class_label"]] for sid in paired])
    dates = [manifest[sid]["measurement_date"] for sid in paired]
    if humidity_csv is not None:
        hum = load_raw_humidity(humidity_csv)
    else:
        hum = raw_h
    x_by_sensor = {"A": [], "B": []}
    missing_humidity = 0
    for sensor in ("A", "B"):
        for sid in paired:
            fx, mx = p5.load_pt005_pair(PT005_CACHE, records, sid, sensor)
            s = summary_features(fx.numpy(), mx.numpy())
            if (sid, sensor) not in hum:
                missing_humidity += 1
            hv = np.asarray(hum.get((sid, sensor), [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
            x_by_sensor[sensor].append(np.concatenate([s, hv]))
        x_by_sensor[sensor] = np.stack(x_by_sensor[sensor])
    return {"pack": pack, "ids": paired, "y": y, "dates": dates, "x": x_by_sensor,
            "labels": labels, "manifest": manifest, "missing_humidity": missing_humidity}


def lw_shrinkage(Xc: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    """Ledoit-Wolf shrinkage for centered-class data, matching sklearn's formula."""
    n, d = Xc.shape
    X2 = Xc ** 2
    emp_cov_trace = X2.sum(dim=0) / n
    mu = float(emp_cov_trace.sum().item()) / d
    beta_ = float((X2.T @ X2).sum().item())
    delta_ = float(((Xc.T @ Xc) ** 2).sum().item()) / (n * n)
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - 2.0 * mu * float(emp_cov_trace.sum().item()) + d * mu * mu) / d
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else beta / delta
    emp_cov = (Xc.T @ Xc) / n
    return shrinkage, mu, emp_cov


def torch_lda_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, dict]:
    """Closed-form prior-weighted shrinkage LDA in pure PyTorch (float64)."""
    X = torch.tensor(Xtr, dtype=torch.float64)
    y = torch.tensor(ytr, dtype=torch.long)
    Xt = torch.tensor(Xte, dtype=torch.float64)
    mean = X.mean(dim=0)
    scale = X.std(dim=0, unbiased=False)
    scale = torch.where(scale < 10.0 * torch.finfo(torch.float64).eps, torch.ones_like(scale), scale)
    Z = (X - mean) / scale
    Zt = (Xt - mean) / scale
    d = Z.shape[1]
    n = Z.shape[0]
    k = 7
    counts = torch.tensor([int((y == c).sum()) for c in range(k)], dtype=torch.float64)
    priors = counts / n
    means = torch.stack([Z[y == c].mean(dim=0) for c in range(k)])
    cov = torch.zeros((d, d), dtype=torch.float64)
    shrinkages = []
    for c in range(k):
        Xc = Z[y == c]
        zmean = Xc.mean(dim=0)
        cscale = Xc.std(dim=0, unbiased=False)
        cscale = torch.where(cscale < 10.0 * torch.finfo(torch.float64).eps, torch.ones_like(cscale), cscale)
        Zc = (Xc - zmean) / cscale
        Zc = Zc - Zc.mean(dim=0)  # replicate ledoit_wolf recentering
        s, mu, emp_cov = lw_shrinkage(Zc)
        shrinkages.append(s)
        shrunk = (1.0 - s) * emp_cov + s * mu * torch.eye(d, dtype=torch.float64)
        cov = cov + float(priors[c]) * (cscale[:, None] * shrunk * cscale[None, :])
    coef = torch.linalg.solve(cov, means.T).T  # [k, d]
    intercept = -0.5 * (means * coef).sum(dim=1) + torch.log(priors)
    logits = Zt @ coef.T + intercept
    pred = logits.argmax(dim=1).numpy()
    info = {
        "n": int(n), "d": int(d), "priors": [round(float(v), 6) for v in priors.tolist()],
        "class_lw_shrinkage_mean": float(statistics.mean(shrinkages)),
        "class_lw_shrinkage_max": float(max(shrinkages)),
    }
    return pred, info


def torch_logreg_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, *, seed: int,
                             epochs: int = 150, lr: float = 0.05, wd: float = 1e-2,
                             batch_size: int = 256) -> np.ndarray:
    """Learned PyTorch multinomial logistic regression, class-balanced L2."""
    mean = Xtr.mean(axis=0)
    scale = Xtr.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    xtr = torch.tensor((Xtr - mean) / scale, dtype=torch.float32)
    xte = torch.tensor((Xte - mean) / scale, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    counts = np.asarray([int((ytr == c).sum()) for c in range(7)], dtype=np.float64)
    weights = torch.tensor(len(ytr) / (7.0 * counts), dtype=torch.float32)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    model = nn.Linear(Xtr.shape[1], 7)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = xtr.shape[0]
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr.index_select(0, idx))
            yb = yt.index_select(0, idx)
            loss = (F.cross_entropy(logits, yb, reduction="none") * weights.index_select(0, yb)).mean()
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return model(xte).argmax(dim=1).numpy()


def metric_payload(yte: np.ndarray, pred: np.ndarray, labels: tuple[str, ...]) -> dict:
    cm = confusion_matrix(yte, pred, labels=list(range(7)))
    recall = {}
    for c in range(7):
        idx = yte == c
        recall[labels[c]] = float((pred[idx] == c).mean()) if idx.any() else 0.0
    return {
        "bacc": float(balanced_accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro", labels=list(range(7)), zero_division=0)),
        "accuracy": float((pred == yte).mean()),
        "per_class_recall": recall,
        "confusion_matrix": cm.tolist(),
        "predicted_counts": {labels[c]: int((pred == c).sum()) for c in range(7)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="M27 PyTorch shrinkage-LDA / linear classifiers on PT-005 summary+H")
    parser.add_argument("--packs", nargs="+", default=list(PACKS), choices=PACKS)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--humidity-csv", type=Path, default=None,
                        help="Optional V-sweep-only humidity CSV with sample_id,sensor,h_delta,h_purge_median,h_analyte_median,h_air_median")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    t0 = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    raw_h = load_raw_humidity(RAW_SIGNAL_CSV)
    if args.humidity_csv is not None and not args.humidity_csv.is_file():
        raise FileNotFoundError(args.humidity_csv)

    runs, recall_rows = [], []
    confusions = {}
    cohorts = {}
    parity_rows = []

    for pack in args.packs:
        data = load_pack(pack, raw_h, args.humidity_csv)
        ids, y, dates, x, labels = data["ids"], data["y"], data["dates"], data["x"], data["labels"]
        unique_dates = sorted(set(dates))
        cohorts[pack] = {
            "n": len(ids),
            "by_date": dict(Counter(dates)),
            "by_class": {lab: int((y == i).sum()) for i, lab in enumerate(labels)},
            "feature_source": "PT-005 paired V-cycle Source cache 50d14f5d67895cc3",
            "humidity_source": str(args.humidity_csv) if args.humidity_csv else "rawH4 from reports/team_data_20261229/source_signal_file_metrics.csv",
            "humidity_columns": list(ACTIVE_HUM_COLS),
            "humidity_mode": "V-sweep-only (v_h_*)" if any(c.startswith("v_h_") for c in ACTIVE_HUM_COLS) else "all-row rawH4 (h_*)",
            "missing_humidity_rows": data["missing_humidity"],
            "n_features": int(x["A"].shape[1]),
            "summary_dim": 124,
            "humidity_dim": 4,
        }
        for direction, train_sensor, test_sensor in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            X, Xt = x[train_sensor], x[test_sensor]
            for test_date in unique_dates:
                tr = [i for i, d in enumerate(dates) if d != test_date]
                te = [i for i, d in enumerate(dates) if d == test_date]
                if len(set(y[tr])) != 7 or len(set(y[te])) != 7:
                    raise RuntimeError(f"{pack} {test_date} fold missing classes")
                Xtr, Xte, ytr, yte = X[tr], Xt[te], y[tr], y[te]
                scaler = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
                predictions = {}
                for model_name, model in (
                    ("sklearn_lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                    ("sklearn_logreg", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
                ):
                    model.fit(Xtr_s, ytr)
                    predictions[model_name] = model.predict(Xte_s)
                predictions["torch_lda"], lda_info = torch_lda_fit_predict(Xtr, ytr, Xte)
                for seed in SEEDS:
                    predictions[f"torch_logreg_seed{seed}"] = torch_logreg_fit_predict(
                        Xtr, ytr, Xte, seed=seed, epochs=args.epochs
                    )
                # Save row-level predictions so an independent validator can recompute every metric.
                test_ids = [ids[i] for i in te]
                for model_name, pred in predictions.items():
                    seed = int(model_name.split("seed")[1]) if "seed" in model_name else None
                    base_model = "torch_logreg" if model_name.startswith("torch_logreg") else model_name
                    filename = f"{pack}_{base_model}_{direction}_{test_date}" + (f"_seed{seed}" if seed is not None else "") + ".csv"
                    with (pred_dir / filename).open("w", encoding="utf-8-sig", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["pack", "model", "direction", "test_date", "seed", "sample_id", "true_label", "predicted_label"])
                        for sid, true_i, pred_i in zip(test_ids, yte, pred):
                            writer.writerow([pack, base_model, direction, test_date, "" if seed is None else seed, sid, labels[int(true_i)], labels[int(pred_i)]])
                # parity: torch_lda vs sklearn_lda
                lda_pred = predictions["sklearn_lda"]
                tlda_pred = predictions["torch_lda"]
                parity_rows.append({
                    "pack": pack, "direction": direction, "test_date": test_date,
                    "n_test": int(len(te)), "identical_predictions": int((lda_pred == tlda_pred).sum()),
                    "n": int(len(te)),
                    "sklearn_lda_bacc": float(balanced_accuracy_score(yte, lda_pred)),
                    "torch_lda_bacc": float(balanced_accuracy_score(yte, tlda_pred)),
                    "lda_shrinkage_mean": lda_info["class_lw_shrinkage_mean"],
                })
                for model_name, pred in predictions.items():
                    seed = int(model_name.split("seed")[1]) if "seed" in model_name else None
                    base_model = "torch_logreg" if model_name.startswith("torch_logreg") else model_name
                    row = {"pack": pack, "model": base_model, "direction": direction, "test_date": test_date,
                           "seed": seed, "n_train": int(len(tr)), "n_test": int(len(te)),
                           **metric_payload(yte, pred, labels)}
                    runs.append(row)
                    key = f"{pack}|{base_model}|{direction}|{test_date}|{seed if seed is not None else 'det'}"
                    confusions[key] = {"confusion_matrix": row["confusion_matrix"],
                                       "per_class_recall": row["per_class_recall"],
                                       "predicted_counts": row["predicted_counts"]}
                    for i, lab in enumerate(labels):
                        recall_rows.append({
                            "pack": pack, "model": base_model, "direction": direction, "test_date": test_date,
                            "seed": seed, "class": lab, "recall": row["per_class_recall"][lab],
                            "support": int((yte == i).sum()),
                        })
                print(json.dumps({"stage": "fold_done", "pack": pack, "direction": direction,
                                  "test_date": test_date, "n_test": int(len(te)),
                                  "sklearn_lda": round(float(balanced_accuracy_score(yte, predictions["sklearn_lda"])), 4),
                                  "torch_lda": round(float(balanced_accuracy_score(yte, predictions["torch_lda"])), 4),
                                  "torch_logreg_mean": round(statistics.mean(
                                      float(balanced_accuracy_score(yte, predictions[f"torch_logreg_seed{s}"])) for s in SEEDS), 4),
                                  "identical_torch_vs_sklearn_lda": int((predictions["sklearn_lda"] == predictions["torch_lda"]).sum()),
                                  "n": int(len(te))}), flush=True)

    # aggregate
    agg = {}
    for row in runs:
        key = f"{row['pack']}|{row['model']}"
        agg.setdefault(key, []).append(row)
    summary = {}
    for key, rows in agg.items():
        pack = rows[0]["pack"]
        dates = sorted({r["test_date"] for r in rows})
        entry = {
            "n_runs": len(rows),
            "mean_bacc": statistics.mean(r["bacc"] for r in rows),
            "std_bacc": statistics.pstdev([r["bacc"] for r in rows]) if len(rows) > 1 else 0.0,
            "mean_macro_f1": statistics.mean(r["macro_f1"] for r in rows),
            "mean_accuracy": statistics.mean(r["accuracy"] for r in rows),
            "A_to_B": statistics.mean(r["bacc"] for r in rows if r["direction"] == "A_to_B"),
            "B_to_A": statistics.mean(r["bacc"] for r in rows if r["direction"] == "B_to_A"),
            "by_date": {d: statistics.mean(r["bacc"] for r in rows if r["test_date"] == d) for d in dates},
            "per_class_recall_mean": {c: statistics.mean(r["per_class_recall"][c] for r in rows) for c in pack_class_order(pack)},
            "by_seed": {},
        }
        seed_vals = sorted({r["seed"] for r in rows if r["seed"] is not None})
        if seed_vals:
            seed_means = {}
            for s in seed_vals:
                sub = [r for r in rows if r["seed"] == s]
                seed_means[str(s)] = statistics.mean(r["bacc"] for r in sub)
            entry["by_seed"] = seed_means
            entry["seed_spread"] = max(seed_means.values()) - min(seed_means.values())
        else:
            entry["seed_spread"] = None
        summary[key] = entry

    # M13/M22 references (existing verified artifacts)
    references = {}
    for pack in args.packs:
        m24 = json.loads((M24_DIRS[pack] / "summary.json").read_text(encoding="utf-8-sig"))
        references[f"{pack}|M24_PT004_M13"] = m24["results"]["M13_pack_local_control"]["mean_bacc"]
        references[f"{pack}|M24_PT004_M22"] = m24["results"]["M22_pack_local_humidity"]["mean_bacc"]
    for path, label in (
        (ROOT / "artifacts/team_m25_ml_20261229/pt005_vs_pt004/pack_4_pt005_pt005/summary.json", "Pack_4|M25_PT005_634_M22"),
        (ROOT / "artifacts/team_m25_ml_20261229/pt005_vs_pt004/p4_pt005_634_m13/summary.json", "Pack_4|M25_PT005_634_M13"),
        (ROOT / "artifacts/team_m25_ml_20261229/pt005_vs_pt004/p3_pt005_common_m22/summary.json", "Pack_3|M25_PT005_1024_M22"),
        (ROOT / "artifacts/team_m25_ml_20261229/pt005_vs_pt004/p3_pt005_common_m13/summary.json", "Pack_3|M25_PT005_1024_M13"),
        (ROOT / "artifacts/team2_m27/m22m13_pt005_pack1/summary.json", "Pack_1|M27_PT005_793_M22/M13"),
        (ROOT / "artifacts/team2_m27/m22m13_pt005_pack2/summary.json", "Pack_2|M27_PT005_411_M22/M13"),
    ):
        if path.is_file():
            s = json.loads(path.read_text(encoding="utf-8"))
            for cand, a in s["results"].items():
                references[f"{label}_{cand}"] = a["mean_bacc"]

    parity = {
        "torch_lda_vs_sklearn_lda": {
            "folds": len(parity_rows),
            "all_predictions_identical": all(p["identical_predictions"] == p["n"] for p in parity_rows),
            "min_identical_fraction": min(p["identical_predictions"] / p["n"] for p in parity_rows),
            "max_abs_bacc_diff": max(abs(p["sklearn_lda_bacc"] - p["torch_lda_bacc"]) for p in parity_rows),
            "mean_class_lw_shrinkage": statistics.mean(p["lda_shrinkage_mean"] for p in parity_rows),
        },
        "rows": parity_rows,
    }

    payload = {
        "experiment": "TEAM2_M27_TORCH_SHRINKAGE_LDA",
        "scope": "Source-only research; PT-005 + rawH4 V-sweep/BME summary; Q40_UNVERIFIED; not competition-eligible; no Target access.",
        "packs": args.packs,
        "cohorts": cohorts,
        "features": {
            "summary": "124-dim masked summary (probe definition)",
            "humidity": (
                f"V-sweep-only v_h_* 4 dims {list(ACTIVE_HUM_COLS)} from {args.humidity_csv}"
                if any(c.startswith("v_h_") for c in ACTIVE_HUM_COLS)
                else f"all-row rawH4 {list(ACTIVE_HUM_COLS)} from {RAW_SIGNAL_CSV}"
            ),
            "humidity_csv_sha256": p5.attr.sha256_file(args.humidity_csv) if args.humidity_csv else p5.attr.sha256_file(RAW_SIGNAL_CSV),
            "n_features": 128,
        },
        "protocol": "PT-005 paired cohort; leave-one-Source-date-out folds; both directions; M24/M26 fold definition; deterministic LDA/logreg/torch_lda; torch_logreg=3 seeds (42,43,44), 150 epochs, batch 256, AdamW lr .05 wd .01, class-balanced CE.",
        "models": {
            "sklearn_lda": "sklearn LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto') on train-standardized features",
            "sklearn_logreg": "sklearn LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000)",
            "torch_lda": "closed-form per-class-standardized Ledoit-Wolf shrinkage LDA in PyTorch float64 (prior-weighted covariance, least-squares discriminant)",
            "torch_logreg": "PyTorch linear softmax, class-balanced CE, AdamW, 3 seeds",
        },
        "parity": parity,
        "results": summary,
        "references": references,
        "target_data_used": False,
        "target_features_accessed": False,
        "target_labels_accessed": False,
        "target_calibration_or_adaptation": False,
        "q40_status": "Q40_UNVERIFIED",
        "competition_eligible": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "confusions.json").write_text(json.dumps(confusions, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "runs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["pack", "model", "direction", "test_date", "seed", "n_train", "n_test", "bacc", "macro_f1", "accuracy"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k) for k in fields})
    with (out / "per_class_recall.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["pack", "model", "direction", "test_date", "seed", "class", "recall", "support"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for r in recall_rows:
            w.writerow({k: r.get(k) for k in fields})
    with (out / "parity_folds.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["pack", "direction", "test_date", "n_test", "identical_predictions", "n",
                  "sklearn_lda_bacc", "torch_lda_bacc", "lda_shrinkage_mean"]
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        for r in parity_rows:
            w.writerow({k: r.get(k) for k in fields})

    for key in sorted(summary):
        v = summary[key]
        print(f"{key}: mean={v['mean_bacc']:.6f} A->B={v['A_to_B']:.4f} B->A={v['B_to_A']:.4f} "
              f"f1={v['mean_macro_f1']:.4f} by_date={ {d: round(x, 4) for d, x in v['by_date'].items()} } "
              f"seed_spread={v['seed_spread']}")
    print(json.dumps({"parity": {k: v for k, v in parity["torch_lda_vs_sklearn_lda"].items() if k != "rows"},
                      "elapsed": payload["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
