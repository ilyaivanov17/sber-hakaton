"""Team M25 ML researcher: independent verification + error structure of M22/M23/M24.

Reads existing Source-only artifacts and Source manifests/caches only.
Writes everything under artifacts/team_m25_ml_20261229/.
No Target raw/labels/caches/inference/adaptation; no shared-src edits.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m18_humidity import HUMIDITY_FEATURES, humidity_values_from_row  # noqa: E402
from src.torch_native.m22_pack_class_balanced_loss import pack_class_sample_weights  # noqa: E402

OUT = ROOT / "artifacts/team_m25_ml_20261229"
M24 = {
    "Pack_1": ROOT / "artifacts/m24_pack_1_m22_packlocal_source_cv_20261228",
    "Pack_2": ROOT / "artifacts/m24_pack_2_m22_packlocal_source_cv_20261228",
    "Pack_3": ROOT / "artifacts/m24_pack3_m22_packlocal_source_cv_20261228",
    "Pack_4": ROOT / "artifacts/m24_pack_4_m22_packlocal_source_cv_20261228",
}
MANIFEST = ROOT / "data/processed/pt004_7class_pack_manifests"
M23 = ROOT / "artifacts/m23_pack3_phase_residual_source_pilot_20261228"
SENSOR_ROOT = ROOT / "data/processed"
MEASUREMENT_MANIFEST = ROOT / "reports/competition_transfer_7class/measurement_manifest.csv"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path):
    # Some M24 summaries carry a UTF-8 BOM; tolerate both encodings.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def compute_metrics(y_true: list[str], y_pred: list[str], labels: tuple[str, ...]) -> dict:
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    cm = [[0] * k for _ in range(k)]
    for truth, pred in zip(y_true, y_pred):
        cm[index[truth]][index[pred]] += 1
    support = [sum(row) for row in cm]
    recall = [cm[i][i] / support[i] if support[i] else 0.0 for i in range(k)]
    predicted = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    precision = [cm[j][j] / predicted[j] if predicted[j] else 0.0 for j in range(k)]
    f1 = [
        2 * precision[i] * recall[i] / (precision[i] + recall[i]) if precision[i] + recall[i] else 0.0
        for i in range(k)
    ]
    n = sum(support)
    acc = sum(cm[i][i] for i in range(k)) / n if n else 0.0
    bacc = sum(recall) / k
    return {
        "n": n,
        "balanced_accuracy": bacc,
        "macro_f1": sum(f1) / k,
        "accuracy": acc,
        "per_class_recall": {labels[i]: recall[i] for i in range(k)},
        "per_class_precision": {labels[i]: precision[i] for i in range(k)},
        "per_class_f1": {labels[i]: f1[i] for i in range(k)},
        "support": {labels[i]: support[i] for i in range(k)},
        "predicted_counts": {labels[i]: predicted[i] for i in range(k)},
        "confusion_matrix": cm,
    }


def load_manifest(pack: str) -> list[dict]:
    rows = read_csv(MANIFEST / f"{pack}.csv")
    return [r for r in rows if r.get("primary_cv_eligible", "").strip().lower() == "true"]


def prediction_cohort(pack: str, pred_dir: Path) -> tuple[dict[str, dict], list[str]]:
    """Read all prediction files; verify key parity; return sample meta + metric rows."""
    labels = pack_class_order(pack)
    files = sorted(pred_dir.glob("*.csv"))
    # key from metrics.csv
    metric_rows = read_csv(M24[pack] / "metrics.csv")
    meta: dict[str, dict] = {}
    runs = []
    prefix = {"M22_pack_local_humidity": "M22", "M13_pack_local_control": "M13_control"}
    for row in metric_rows:
        fname = pred_dir / f"{prefix[row['variant']]}_{row['direction']}_{row['test_date']}_seed{row['seed']}.csv"
        if not fname.is_file():
            raise FileNotFoundError(fname)
        pred_rows = read_csv(fname)
        y_true = [r["true_label"] for r in pred_rows]
        y_pred = [r["predicted_label"] for r in pred_rows]
        recomputed = compute_metrics(y_true, y_pred, labels)
        for r in pred_rows:
            prev = meta.setdefault(r["sample_id"], {"true_label": r["true_label"]})
            if prev["true_label"] != r["true_label"]:
                raise RuntimeError(f"label conflict for {r['sample_id']}")
        runs.append({
            "pack": pack,
            "variant": row["variant"],
            "direction": row["direction"],
            "test_date": row["test_date"],
            "seed": int(row["seed"]),
            "refit_epochs": int(row["refit_epochs"]),
            "reported_bacc": float(row["balanced_accuracy"]),
            "recomputed_bacc": recomputed["balanced_accuracy"],
            "abs_err_bacc": abs(recomputed["balanced_accuracy"] - float(row["balanced_accuracy"])),
            "reported_macro_f1": float(row["macro_f1"]),
            "recomputed_macro_f1": recomputed["macro_f1"],
            "abs_err_macro_f1": abs(recomputed["macro_f1"] - float(row["macro_f1"])),
            "reported_accuracy": float(row["accuracy"]),
            "recomputed_accuracy": recomputed["accuracy"],
            "abs_err_accuracy": abs(recomputed["accuracy"] - float(row["accuracy"])),
            "n": recomputed["n"],
            "metrics": recomputed,
        })
    if len(files) != len(metric_rows):
        raise RuntimeError(f"{pack}: {len(files)} prediction files vs {len(metric_rows)} metric rows")
    ids = sorted(meta)
    return meta, ids, runs


def eta_squared(values: list[float], labels: list[int], k: int = 7) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    grand = sum(values) / n
    total = sum((v - grand) ** 2 for v in values)
    if total <= 0:
        return 0.0
    between = 0.0
    for c in range(k):
        group = [v for v, lab in zip(values, labels) if lab == c]
        if group:
            mean_c = sum(group) / len(group)
            between += len(group) * (mean_c - grand) ** 2
    return between / total


def load_humidity(pack: str) -> dict[tuple[str, str], dict]:
    # NOTE: every M24 pack directory stores the file under the hard-coded legacy
    # name pack3_source_only_humidity_features.csv; the content pack column is
    # verified separately in main().
    matches = sorted((M24[pack] / "humidity").glob("*_source_only_humidity_features.csv"))
    if len(matches) != 1:
        raise RuntimeError(f"{pack}: expected one humidity CSV, found {[m.name for m in matches]}")
    rows = read_csv(matches[0])
    if {r["pack"] for r in rows} != {pack}:
        raise RuntimeError(f"{pack}: humidity CSV contains foreign Pack rows")
    table = {}
    for row in rows:
        key = (row["sample_id"], row["sensor"])
        table[key] = {
            "raw": row,
            "model_values": humidity_values_from_row(row),
        }
    return table


def standardize_fit(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
    d = len(matrix[0])
    means, scales = [], []
    for j in range(d):
        vals = [row[j] for row in matrix]
        m = sum(vals) / len(vals)
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        means.append(m)
        scales.append(s if s > 1e-8 else 1.0)
    return means, scales


def standardize_apply(matrix: list[list[float]], means: list[float], scales: list[float]) -> list[list[float]]:
    return [[(row[j] - means[j]) / scales[j] for j in range(len(means))] for row in matrix]


def ridge_fit_predict(x_train, y_train, x_test, *, lam=1.0, balanced=False) -> list[int]:
    """Tiny pure-Python linear multi-class ridge (one-hot), returns argmax class."""
    n, d = len(x_train), len(x_train[0])
    k = 7
    counts = [sum(1 for y in y_train if y == c) for c in range(k)]
    weights = [1.0 / counts[y] if balanced else 1.0 for y in y_train]
    # normal equations with intercept column
    dm = d + 1
    a = [[0.0] * dm for _ in range(dm)]
    b = [[0.0] * k for _ in range(dm)]
    for i in range(n):
        row = x_train[i] + [1.0]
        w = weights[i]
        for p in range(dm):
            wp = w * row[p]
            for q in range(dm):
                a[p][q] += wp * row[q]
            target = b[p]
            yc = y_train[i]
            target[yc] += wp
    for p in range(dm):
        a[p][p] += lam
    # gaussian elimination
    aug = [a[p][:] + b[p][:] for p in range(dm)]
    for col in range(dm):
        pivot = max(range(col, dm), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        if abs(pv) < 1e-12:
            continue
        inv = 1.0 / pv
        aug[col] = [v * inv for v in aug[col]]
        for r in range(dm):
            if r != col and abs(aug[r][col]) > 1e-15:
                factor = aug[r][col]
                aug[r] = [vr - factor * vc for vr, vc in zip(aug[r], aug[col])]
    coef = [[aug[p][dm + c] for p in range(dm)] for c in range(k)]
    predictions = []
    for row in x_test:
        xr = row + [1.0]
        scores = [sum(coef[c][p] * xr[p] for p in range(dm)) for c in range(k)]
        predictions.append(max(range(k), key=lambda c: scores[c]))
    return predictions


def nearest_centroid_predict(x_train, y_train, x_test) -> list[int]:
    d = len(x_train[0])
    centroids = {}
    for c in range(7):
        rows = [x for x, y in zip(x_train, y_train) if y == c]
        if not rows:
            continue
        centroids[c] = [sum(r[j] for r in rows) / len(rows) for j in range(d)]
    out = []
    for row in x_test:
        out.append(min(centroids, key=lambda c: sum((row[j] - centroids[c][j]) ** 2 for j in range(d))))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"scope": "Source-only verification and error analysis of M22/M23/M24 artifacts"}

    # ---------------- M24 verification + error structure ----------------
    per_run_rows: list[dict] = []
    per_class_rows: list[dict] = []
    pack_summaries: dict = {}
    fold_rows: list[dict] = []
    cohort: dict = {}

    for pack in PACKS:
        manifest = load_manifest(pack)
        manifest_by_id = {r["sample_id"]: r for r in manifest}
        labels = pack_class_order(pack)
        label_index = {name: i for i, name in enumerate(labels)}
        summary = read_json(M24[pack] / "summary.json")
        meta, ids, runs = prediction_cohort(pack, M24[pack] / "predictions")

        # integrity: pred cohort vs manifest
        missing = sorted(set(manifest_by_id) - set(ids))
        extra = sorted(set(ids) - set(manifest_by_id))
        cohort[pack] = {
            "manifest_primary_cv_eligible": len(manifest),
            "m24_paired_cohort": len(ids),
            "missing_from_m24": len(missing),
            "missing_ids_by_class": dict(Counter(manifest_by_id[s]["class_label"] for s in missing)),
            "missing_ids_by_date": dict(Counter(manifest_by_id[s]["measurement_date"] for s in missing)),
            "extra_ids": extra,
        }
        # date/class composition of the M24 cohort
        date_class = Counter((manifest_by_id[s]["measurement_date"], manifest_by_id[s]["class_label"]) for s in ids)
        cohort[pack]["cohort_counts_by_date_class"] = {
            f"{d}|{c}": n for (d, c), n in sorted(date_class.items())
        }

        # label + date integrity
        for sid, info in meta.items():
            if manifest_by_id[sid]["class_label"] != info["true_label"]:
                raise RuntimeError(f"{pack} label mismatch {sid}")
        dates = sorted({manifest_by_id[sid]["measurement_date"] for sid in ids})
        for row in runs:
            test_ids = [s for s in ids if manifest_by_id[s]["measurement_date"] == row["test_date"]]
            if row["n"] != len(test_ids):
                raise RuntimeError(f"{pack} n mismatch {row['test_date']}")

        # aggregate reported vs recomputed
        for row in runs:
            per_run_rows.append({
                "pack": pack, "variant": row["variant"], "direction": row["direction"],
                "test_date": row["test_date"], "seed": row["seed"], "refit_epochs": row["refit_epochs"],
                "reported_bacc": row["reported_bacc"], "recomputed_bacc": row["recomputed_bacc"],
                "abs_err_bacc": row["abs_err_bacc"], "abs_err_macro_f1": row["abs_err_macro_f1"],
                "abs_err_accuracy": row["abs_err_accuracy"], "n": row["n"],
            })

        def agg(variant: str, subset=None) -> dict:
            rows = [r for r in runs if r["variant"] == variant and (subset is None or subset(r))]
            baccs = [r["metrics"]["balanced_accuracy"] for r in rows]
            # sum confusion matrices (sample-weighted run aggregate)
            cm = [[0] * 7 for _ in range(7)]
            for r in rows:
                for i in range(7):
                    for j in range(7):
                        cm[i][j] += r["metrics"]["confusion_matrix"][i][j]
            support = [sum(row) for row in cm]
            recall = [cm[i][i] / support[i] if support[i] else 0.0 for i in range(7)]
            pooled_bacc = sum(recall) / 7
            return {
                "n_runs": len(rows),
                "mean_bacc": statistics.mean(baccs),
                "std_bacc": statistics.pstdev(baccs) if len(baccs) > 1 else 0.0,
                "min_bacc": min(baccs),
                "max_bacc": max(baccs),
                "pooled_confusion_bacc": pooled_bacc,
                "pooled_n": sum(support),
                "mean_macro_f1": statistics.mean(r["metrics"]["macro_f1"] for r in rows),
                "mean_accuracy": statistics.mean(r["metrics"]["accuracy"] for r in rows),
                "per_class_recall": {labels[i]: recall[i] for i in range(7)},
                "support": {labels[i]: support[i] for i in range(7)},
                "confusion_matrix": cm,
            }

        summary_pack = {"dates": dates, "n_cohort": len(ids), "variants": {}}
        for variant in ("M22_pack_local_humidity", "M13_pack_local_control"):
            overall = agg(variant)
            by_dir = {d: agg(variant, lambda r, d=d: r["direction"] == d) for d in ("A_to_B", "B_to_A")}
            by_date = {dt: agg(variant, lambda r, dt=dt: r["test_date"] == dt) for dt in dates}
            by_seed = {str(s): agg(variant, lambda r, s=s: r["seed"] == s) for s in sorted({r["seed"] for r in runs})}
            summary_pack["variants"][variant] = {
                "overall": overall, "by_direction": by_dir, "by_date": by_date, "by_seed": by_seed,
            }
            for c in labels:
                per_class_rows.append({
                    "pack": pack, "variant": variant, "direction": "ALL", "test_date": "ALL",
                    "class": c, "recall": overall["per_class_recall"][c], "support": overall["support"][c],
                })
            for d in ("A_to_B", "B_to_A"):
                for c in labels:
                    per_class_rows.append({
                        "pack": pack, "variant": variant, "direction": d, "test_date": "ALL",
                        "class": c, "recall": by_dir[d]["per_class_recall"][c], "support": by_dir[d]["support"][c],
                    })
            for dt in dates:
                for c in labels:
                    per_class_rows.append({
                        "pack": pack, "variant": variant, "direction": "ALL", "test_date": dt,
                        "class": c, "recall": by_date[dt]["per_class_recall"][c],
                        "support": by_date[dt]["support"][c],
                    })

        # deltas: M22 vs M13
        def delta_rows():
            out = []
            for date in dates:
                for direction in ("A_to_B", "B_to_A"):
                    for seed in (42, 43, 44):
                        m22 = next(r for r in runs if r["variant"] == "M22_pack_local_humidity"
                                   and r["test_date"] == date and r["direction"] == direction and r["seed"] == seed)
                        m13 = next(r for r in runs if r["variant"] == "M13_pack_local_control"
                                   and r["test_date"] == date and r["direction"] == direction and r["seed"] == seed)
                        out.append({
                            "pack": pack, "test_date": date, "direction": direction, "seed": seed,
                            "delta": m22["metrics"]["balanced_accuracy"] - m13["metrics"]["balanced_accuracy"],
                            "m22": m22["metrics"]["balanced_accuracy"], "m13": m13["metrics"]["balanced_accuracy"],
                        })
            return out

        deltas = delta_rows()
        delta_overall = summary_pack["variants"]["M22_pack_local_humidity"]["overall"]["mean_bacc"] - \
            summary_pack["variants"]["M13_pack_local_control"]["overall"]["mean_bacc"]
        wins = sum(1 for d in deltas if d["delta"] > 0)
        ties = sum(1 for d in deltas if d["delta"] == 0)
        delta_by_date = {}
        for date in dates:
            sub = [d["delta"] for d in deltas if d["test_date"] == date]
            delta_by_date[date] = {"mean_delta": statistics.mean(sub), "n_runs": len(sub),
                                   "wins": sum(1 for v in sub if v > 0)}
        delta_by_direction = {}
        for direction in ("A_to_B", "B_to_A"):
            sub = [d["delta"] for d in deltas if d["direction"] == direction]
            delta_by_direction[direction] = {"mean_delta": statistics.mean(sub), "n_runs": len(sub),
                                              "wins": sum(1 for v in sub if v > 0)}
        # leave-one-date-out sensitivity of the equal-date mean delta
        lodo = {}
        for held in dates:
            sub = [d["delta"] for d in deltas if d["test_date"] != held]
            lodo[f"excluding_{held}"] = statistics.mean(sub) if sub else None
        summary_pack["delta"] = {
            "overall_mean": delta_overall,
            "wins": wins, "ties": ties, "losses": len(deltas) - wins - ties, "n_runs": len(deltas),
            "mean_over_run_deltas": statistics.mean(d["delta"] for d in deltas),
            "min": min(d["delta"] for d in deltas), "max": max(d["delta"] for d in deltas),
            "by_date": delta_by_date, "by_direction": delta_by_direction,
            "leave_one_date_out_mean_delta": lodo,
        }
        summary_pack["reported_vs_recomputed"] = {
            "max_abs_err_bacc": max(r["abs_err_bacc"] for r in runs),
            "max_abs_err_macro_f1": max(r["abs_err_macro_f1"] for r in runs),
            "max_abs_err_accuracy": max(r["abs_err_accuracy"] for r in runs),
            "summary_reported_m22": summary["results"]["M22_pack_local_humidity"]["mean_bacc"],
            "summary_reported_m13": summary["results"]["M13_pack_local_control"]["mean_bacc"],
            "summary_delta": summary["delta_m22_minus_m13_bacc"],
            "recomputed_m22": summary_pack["variants"]["M22_pack_local_humidity"]["overall"]["mean_bacc"],
            "recomputed_m13": summary_pack["variants"]["M13_pack_local_control"]["overall"]["mean_bacc"],
        }
        pack_summaries[pack] = summary_pack

    evidence["m24_pack_summaries"] = pack_summaries
    evidence["m24_cohort_audit"] = cohort

    # ---------------- Fold-level humidity diagnostics ----------------
    labels_by_pack = {p: pack_class_order(p) for p in PACKS}
    for pack in PACKS:
        labels = labels_by_pack[pack]
        manifest_by_id = {r["sample_id"]: r for r in load_manifest(pack)}
        hum = load_humidity(pack)
        meta, ids, runs = prediction_cohort(pack, M24[pack] / "predictions")
        dates = sorted({manifest_by_id[s]["measurement_date"] for s in ids})
        for date in dates:
            train_ids = [s for s in ids if manifest_by_id[s]["measurement_date"] != date]
            test_ids = [s for s in ids if manifest_by_id[s]["measurement_date"] == date]
            for direction, src_sensor, tgt_sensor in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
                y_train = [0] * len(train_ids)
                y_test = [0] * len(test_ids)
                for idx, sid in enumerate(train_ids):
                    y_train[idx] = labels.index(manifest_by_id[sid]["class_label"])
                for idx, sid in enumerate(test_ids):
                    y_test[idx] = labels.index(manifest_by_id[sid]["class_label"])

                def humidity_matrix(id_list, sensor):
                    rows = []
                    for sid in id_list:
                        vals = hum[(sid, sensor)]["model_values"]
                        rows.append(vals)
                    return rows

                # train features from source sensor, test features from target sensor
                h_train = humidity_matrix(train_ids, src_sensor)
                h_test = humidity_matrix(test_ids, tgt_sensor)
                # h_delta eta2 on outer TRAIN (source sensor)
                hd_train = [row[0] for row in h_train]
                eta2_train = eta_squared(hd_train, y_train)
                # residualise by date then eta2
                date_by_id = {sid: manifest_by_id[sid]["measurement_date"] for sid in train_ids}
                date_res = defaultdict(list)
                for sid, val in zip(train_ids, hd_train):
                    date_res[date_by_id[sid]].append(val)
                date_mean = {d: sum(v) / len(v) for d, v in date_res.items()}
                hd_resid = [val - date_mean[date_by_id[sid]] for sid, val in zip(train_ids, hd_train)]
                eta2_train_within = eta_squared(hd_resid, y_train)

                means, scales = standardize_fit(h_train)
                x_train = standardize_apply(h_train, means, scales)
                x_test = standardize_apply(h_test, means, scales)
                # guard non-finite
                for row in x_train + x_test:
                    for j in range(len(row)):
                        if not math.isfinite(row[j]):
                            row[j] = 0.0
                pred_ridge = ridge_fit_predict(x_train, y_train, x_test, lam=1.0, balanced=False)
                pred_ridge_bal = ridge_fit_predict(x_train, y_train, x_test, lam=1.0, balanced=True)
                pred_nc = nearest_centroid_predict(x_train, y_train, x_test)

                def bacc(y_true_int, y_pred_int):
                    total = 0.0
                    for c in range(7):
                        idx = [i for i, y in enumerate(y_true_int) if y == c]
                        if idx:
                            total += sum(1 for i in idx if y_pred_int[i] == c) / len(idx)
                    return total / 7

                # shift diagnostics
                def mean_vec(rows):
                    return [sum(r[j] for r in rows) / len(rows) for j in range(len(rows[0]))]

                mu_train = mean_vec(x_train)
                mu_test = mean_vec(x_test)
                test_shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(mu_train, mu_test)) / len(mu_train))
                train_centroids = {c: mean_vec([x for x, y in zip(x_train, y_train) if y == c]) for c in range(7)}
                test_centroids = {c: mean_vec([x for x, y in zip(x_test, y_test) if y == c]) for c in range(7)}
                centroid_shift = statistics.mean(
                    math.sqrt(sum((train_centroids[c][j] - test_centroids[c][j]) ** 2 for j in range(len(mu_train))) / len(mu_train))
                    for c in range(7)
                )
                hd_mean_train = statistics.mean(hd_train)
                hd_std_train = statistics.pstdev(hd_train) if len(hd_train) > 1 else 0.0
                hd_test = [row[0] for row in h_test]
                hd_shift = abs(statistics.mean(hd_test) - hd_mean_train) / (hd_std_train if hd_std_train > 1e-8 else 1.0)

                # per-fold M22/M13 delta averaged over seeds
                def fold_bacc(variant):
                    return statistics.mean(
                        r["metrics"]["balanced_accuracy"] for r in runs
                        if r["variant"] == variant and r["test_date"] == date and r["direction"] == direction
                    )

                m22_bacc = fold_bacc("M22_pack_local_humidity")
                m13_bacc = fold_bacc("M13_pack_local_control")
                fold_rows.append({
                    "pack": pack, "test_date": date, "direction": direction,
                    "n_train": len(train_ids), "n_test": len(test_ids),
                    "m22_bacc_mean3seeds": m22_bacc, "m13_bacc_mean3seeds": m13_bacc,
                    "delta_mean3seeds": m22_bacc - m13_bacc,
                    "eta2_h_delta_outer_train": eta2_train,
                    "eta2_h_delta_within_date": eta2_train_within,
                    "humidity_only_ridge_bacc": bacc(y_test, pred_ridge),
                    "humidity_only_ridge_balanced_bacc": bacc(y_test, pred_ridge_bal),
                    "humidity_only_nearest_centroid_bacc": bacc(y_test, pred_nc),
                    "test_mean_shift_std14": test_shift,
                    "class_centroid_shift_std14": centroid_shift,
                    "h_delta_shift_in_train_std": hd_shift,
                    "train_h_delta_mean": hd_mean_train,
                    "test_h_delta_mean": statistics.mean(hd_test),
                })

    # pack-level humidity diagnostics (descriptive eta2 on full M24 cohort)
    hum_diag = {}
    for pack in PACKS:
        labels = labels_by_pack[pack]
        manifest_by_id = {r["sample_id"]: r for r in load_manifest(pack)}
        hum = load_humidity(pack)
        meta, ids, runs = prediction_cohort(pack, M24[pack] / "predictions")
        y = [labels.index(manifest_by_id[s]["class_label"]) for s in ids]
        dates = [manifest_by_id[s]["measurement_date"] for s in ids]
        diag = {"n": len(ids), "per_sensor": {}}
        for sensor in ("A", "B"):
            rows = [hum[(s, sensor)]["model_values"] for s in ids]
            per_feature_eta = {}
            for j, name in enumerate(HUMIDITY_FEATURES):
                vals = [r[j] for r in rows]
                if any(v is None for v in vals):
                    continue
                numeric = [float(v) for v in vals]
                per_feature_eta[name] = eta_squared(numeric, y)
            hd = [float(r[0]) for r in rows]
            # within-date class eta2 for h_delta
            date_mean = {}
            for d in set(dates):
                sub = [v for v, dd in zip(hd, dates) if dd == d]
                date_mean[d] = sum(sub) / len(sub)
            hd_resid = [v - date_mean[d] for v, d in zip(hd, dates)]
            diag["per_sensor"][sensor] = {
                "h_delta_eta2_all": eta_squared(hd, y),
                "h_delta_eta2_within_date": eta_squared(hd_resid, y),
                "per_feature_eta2": per_feature_eta,
                "h_delta_by_date": {
                    d: {"mean": statistics.mean(v), "std": statistics.pstdev(v) if len(v) > 1 else 0.0, "n": len(v)}
                    for d in sorted(set(dates))
                    for v in [[float(hum[(s, sensor)]["model_values"][0]) for s in ids if manifest_by_id[s]["measurement_date"] == d]]
                },
            }
        hum_diag[pack] = diag
    evidence["humidity_diagnostics"] = hum_diag

    # correlation of fold delta with humidity diagnostics
    correlations = {}
    for pack in ("Pack_3", "Pack_4"):
        rows = [r for r in fold_rows if r["pack"] == pack]
        if len(rows) < 3:
            continue

        def pearson(key):
            xs = [r[key] for r in rows]
            ys = [r["delta_mean3seeds"] for r in rows]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
            return num / den if den > 0 else 0.0

        correlations[pack] = {
            "n_folds": len(rows),
            "r_delta_vs_eta2_outer_train": pearson("eta2_h_delta_outer_train"),
            "r_delta_vs_humidity_only_ridge_bacc": pearson("humidity_only_ridge_bacc"),
            "r_delta_vs_humidity_only_nc_bacc": pearson("humidity_only_nearest_centroid_bacc"),
            "r_delta_vs_test_shift": pearson("test_mean_shift_std14"),
            "r_delta_vs_centroid_shift": pearson("class_centroid_shift_std14"),
        }
    evidence["fold_delta_humidity_correlations"] = correlations

    # ---------------- M23 verification ----------------
    m23_summary = read_json(M23 / "summary.json")
    m23_runs = []
    for row in m23_summary["results"]:
        short = "phase_residual" if row["variant"] == "Phase-Residual" else "pt005_control"
        fname = M23 / "predictions" / f"{short}_{row['direction']}_seed{row['seed']}.csv"
        pred_rows = read_csv(fname)
        labels = pack_class_order("Pack_3")
        recomputed = compute_metrics([r["true_label"] for r in pred_rows],
                                     [r["predicted_label"] for r in pred_rows], labels)
        m23_runs.append({
            "variant": row["variant"], "direction": row["direction"], "seed": row["seed"],
            "reported_bacc": row["balanced_accuracy"], "recomputed_bacc": recomputed["balanced_accuracy"],
            "abs_err_bacc": abs(recomputed["balanced_accuracy"] - row["balanced_accuracy"]),
            "reported_macro_f1": row["macro_f1"], "recomputed_macro_f1": recomputed["macro_f1"],
            "n": recomputed["n"], "predicted_counts": recomputed["predicted_counts"],
            "per_class_recall": recomputed["per_class_recall"],
        })
    evidence["m23"] = {
        "n_train": m23_summary["train_count"], "n_test": m23_summary["test_count"],
        "test_date": m23_summary["test_date"], "epochs": m23_summary["training"]["epochs"],
        "seeds": m23_summary["seeds"], "elapsed_seconds": m23_summary["elapsed_seconds"],
        "runs": m23_runs,
        "max_abs_err_bacc": max(r["abs_err_bacc"] for r in m23_runs),
    }

    # ---------------- M22 weight equivalence within one Pack ----------------
    weight_check = {}
    for pack in PACKS:
        manifest_by_id = {r["sample_id"]: r for r in load_manifest(pack)}
        meta, ids, runs = prediction_cohort(pack, M24[pack] / "predictions")
        labels = pack_class_order(pack)
        dates = sorted({manifest_by_id[s]["measurement_date"] for s in ids})
        per_fold = []
        for held in dates:
            train_ids = [s for s in ids if manifest_by_id[s]["measurement_date"] != held]
            y = torch.tensor([labels.index(manifest_by_id[s]["class_label"]) for s in train_ids], dtype=torch.long)
            n = len(train_ids)
            counts = Counter(int(v) for v in y.tolist())
            m22_weights, diag = pack_class_sample_weights(y, [pack] * n, alpha=0.5)
            m13_weights = torch.tensor([n / (7.0 * counts[int(v)]) for v in y.tolist()], dtype=torch.float32)
            per_fold.append({
                "held_out_date": held, "n_train": n,
                "class_counts": {labels[k]: counts.get(k, 0) for k in range(7)},
                "m22_weight_min": float(m22_weights.min()), "m22_weight_max": float(m22_weights.max()),
                "m13_weight_min": float(m13_weights.min()), "m13_weight_max": float(m13_weights.max()),
                "max_abs_weight_diff_m22_vs_m13": float((m22_weights - m13_weights).abs().max()),
                "active_pack_count_by_class": diag["active_pack_count_by_class"],
            })
        weight_check[pack] = {
            "fact": "with a single Pack, M22 pack-class weights collapse to inverse class frequency = M13 class weights",
            "per_fold": per_fold,
            "max_abs_diff_over_folds": max(f["max_abs_weight_diff_m22_vs_m13"] for f in per_fold),
        }
    evidence["m22_weight_equivalence"] = weight_check

    # ---------------- Pack_4 / Pack_3 exclusion composition ----------------
    exclusion_audit = {}
    for pack in ("Pack_3", "Pack_4"):
        manifest = load_manifest(pack)
        manifest_by_id = {r["sample_id"]: r for r in manifest}
        sensor_rows = read_csv(SENSOR_ROOT / f"pt004_7class_{pack}_20261220/sensor_feature_manifest.csv")
        status = {(r["sample_id"], r["sensor"]): r["status"] for r in sensor_rows}
        meta, ids, runs = prediction_cohort(pack, M24[pack] / "predictions")
        paired = set(ids)
        excluded = [r for r in manifest if r["sample_id"] not in paired]
        # which sensor excluded each
        reasons = Counter()
        for r in excluded:
            sid = r["sample_id"]
            a = status.get((sid, "A"), "absent")
            b = status.get((sid, "B"), "absent")
            reasons[(a, b)] += 1
        exclusion_audit[pack] = {
            "manifest_primary_cv_eligible": len(manifest),
            "m24_paired": len(ids),
            "excluded": len(excluded),
            "excluded_by_sensor_status_pair_AB": {f"{a}|{b}": n for (a, b), n in sorted(reasons.items())},
            "excluded_by_class": dict(Counter(r["class_label"] for r in excluded)),
            "excluded_by_date": dict(Counter(r["measurement_date"] for r in excluded)),
            "cohort_by_class": dict(Counter(manifest_by_id[s]["class_label"] for s in ids)),
            "cohort_by_date": dict(Counter(manifest_by_id[s]["measurement_date"] for s in ids)),
            "manifest_by_class": dict(Counter(r["class_label"] for r in manifest)),
            "manifest_by_date": dict(Counter(r["measurement_date"] for r in manifest)),
        }
    evidence["exclusion_audit"] = exclusion_audit

    # ---------------- write artifacts ----------------
    write_json(OUT / "analysis.json", evidence)
    write_csv(OUT / "per_run_recomputed.csv", per_run_rows,
              ["pack", "variant", "direction", "test_date", "seed", "refit_epochs",
               "reported_bacc", "recomputed_bacc", "abs_err_bacc", "abs_err_macro_f1",
               "abs_err_accuracy", "n"])
    write_csv(OUT / "per_class_recall.csv", per_class_rows,
              ["pack", "variant", "direction", "test_date", "class", "recall", "support"])
    write_csv(OUT / "fold_diagnostics.csv", fold_rows, list(fold_rows[0].keys()))

    # compact stdout summary
    print(json.dumps({
        "recomputed_vs_reported_max_err": {
            p: pack_summaries[p]["reported_vs_recomputed"]["max_abs_err_bacc"] for p in PACKS
        },
        "deltas": {
            p: {
                "m22": round(pack_summaries[p]["reported_vs_recomputed"]["recomputed_m22"], 6),
                "m13": round(pack_summaries[p]["reported_vs_recomputed"]["recomputed_m13"], 6),
                "delta": round(pack_summaries[p]["delta"]["overall_mean"], 6),
                "wins": pack_summaries[p]["delta"]["wins"],
                "n": pack_summaries[p]["delta"]["n_runs"],
                "by_date": {k: round(v["mean_delta"], 4) for k, v in pack_summaries[p]["delta"]["by_date"].items()},
            } for p in PACKS
        },
        "weight_equivalence_max_diff": {p: weight_check[p]["max_abs_diff_over_folds"] for p in PACKS},
        "m23": {r["variant"] + "|" + r["direction"]: round(r["recomputed_bacc"], 6) for r in m23_runs},
        "exclusion": {p: exclusion_audit[p]["excluded_by_sensor_status_pair_AB"] for p in ("Pack_3", "Pack_4")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
