"""Team M25: PT-005 vs PT-004 feature-builder comparison under the M24 protocol.

Same M22 (residual humidity gate) / M13 MLP classifiers, same date-held-out
Source folds and inner leave-one-date-out epoch selection as M24, but MOX
tensors can come from the local PT-005 paired-V-cycle Source cache.

Source-only: local PT-005 Source cache (feature_ready entries), Source manifest,
M24 Pack-local Source humidity features (missing PT-005-only IDs rebuilt from
Pack raw Source CSVs only). No Target access. PT-004 and PT-005 are both
Q40_UNVERIFIED legacy/research feature paths.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import team_m25_source_attribution_runner as attr  # noqa: E402
from src.torch_native.nested_source_cv import select_refit_epoch  # noqa: E402

PT005_CACHE_DEFAULT = Path(r"C:\Users\User\AppData\Local\mox_pt005_source_cache_v2\50d14f5d67895cc3")
M24_SCRIPT = ROOT / "scripts/run_m24_packlocal_m22_source_cv.py"
OUT_ROOT = ROOT / "artifacts/team_m25_ml_20261229"


def load_m24_module():
    spec = importlib.util.spec_from_file_location("m24_humidity_extractor_team_m25", M24_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import the M24 runner for its Source humidity extractor.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pt005_records(cache: Path, pack: str) -> dict[tuple[str, str], dict]:
    table = {}
    with (cache / "records.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["pack"] != pack:
                continue
            if rec.get("status") != "feature_ready" or not rec.get("feature_ready") or not rec.get("classification_eligible"):
                continue
            table[(rec["sample_id"], rec["sensor"])] = rec
    return table


def load_pt005_pair(cache: Path, records: dict, sample_id: str, sensor: str) -> tuple[torch.Tensor, torch.Tensor]:
    rec = records[(sample_id, sensor)]
    entry_path = cache / rec["entry_path"]
    if attr.sha256_file(entry_path) != rec["entry_file_sha256"]:
        raise RuntimeError(f"PT-005 entry sha256 mismatch: {entry_path}")
    entry = torch.load(entry_path, map_location="cpu")
    if entry.get("pack") != rec["pack"] or entry.get("sample_id") != sample_id or entry.get("sensor") != sensor:
        raise RuntimeError(f"PT-005 entry identity mismatch: {entry_path}")
    if entry.get("class_label") != rec.get("class_label"):
        raise RuntimeError(f"PT-005 entry class label mismatch: {entry_path}")
    features = entry["features"].float()
    mask = entry["feature_mask"].bool()
    if tuple(features.shape) != (36, 100) or tuple(mask.shape) != (2, 17, 100):
        raise RuntimeError(f"PT-005 entry shape mismatch: {entry_path}")
    return features.contiguous(), mask.contiguous()


def build_humidity(pack: str, ids: list[str], manifest_by_id: dict, workdir: Path) -> dict[tuple[str, str], list]:
    """Use the existing M24 Source-only humidity CSV; rebuild any missing PT-005-only IDs."""
    m24_hum_files = sorted((attr.M24[pack] / "humidity").glob("*_source_only_humidity_features.csv"))
    if len(m24_hum_files) != 1:
        raise RuntimeError(f"{pack}: M24 humidity CSV lookup failed")
    existing = {}
    for row in attr.read_csv(m24_hum_files[0]):
        existing[(row["sample_id"], row["sensor"])] = row
    missing = [(sid, sensor) for sid in ids for sensor in ("A", "B") if (sid, sensor) not in existing]
    result = {}
    for sid in ids:
        for sensor in ("A", "B"):
            key = (sid, sensor)
            if key in existing:
                from src.torch_native.m18_humidity import humidity_values_from_row
                result[key] = humidity_values_from_row(existing[key])
    if missing:
        m24 = load_m24_module()
        m24.PACK = pack
        raw_root = attr.ROOT / "dataset"
        rebuilt_rows = []
        common_checks = []
        for n, (sid, sensor) in enumerate(missing, start=1):
            key = (sid, sensor)
            row = manifest_by_id[sid]
            field = "file_A" if sensor == "A" else "file_B"
            relative = Path(row[field])
            raw_path = (raw_root / relative).resolve()
            raw_path.relative_to((raw_root / pack).resolve())
            rec = m24.extract_source_humidity(raw_path, sid, sensor)
            rec["pack"] = pack
            result[key] = rec["model_values"]
            rebuilt_rows.append({k: v for k, v in rec.items() if k != "model_values"})
            # consistency probe: rebuild one common ID per sensor and compare with M24 CSV
            if sensor not in {c[0] for c in common_checks}:
                common_id = next((s for s in ids if (s, sensor) in existing), None)
                if common_id is not None:
                    common_rel = Path(manifest_by_id[common_id][field])
                    common_rec = m24.extract_source_humidity((raw_root / common_rel).resolve(), common_id, sensor)
                    old = existing[(common_id, sensor)]
                    diffs = []
                    for feature in ("h_delta", "h_air_baseline", "h_analyte", "h_pre_air", "h_post_air", "h_available"):
                        old_v = old.get(feature)
                        new_v = common_rec.get(feature)
                        if old_v not in (None, "") and new_v is not None:
                            diffs.append(abs(float(old_v) - float(new_v)))
                    common_checks.append((sensor, common_id, max(diffs) if diffs else None))
            if n % 100 == 0 or n == len(missing):
                print(json.dumps({"stage": "humidity_rebuild_missing_pt005_ids", "done": n,
                                  "total": len(missing)}), flush=True)
        workdir.mkdir(parents=True, exist_ok=True)
        out_csv = workdir / f"{pack.lower()}_pt005_extra_humidity_features.csv"
        with out_csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rebuilt_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rebuilt_rows)
        result["_rebuild_consistency"] = common_checks
        print(json.dumps({"stage": "humidity_rebuild_done", "missing": len(missing),
                          "common_checks": common_checks}), flush=True)
    return result


def load_data(pack: str, feature_source: str, cohort: str, cache: Path, workdir: Path) -> dict:
    manifest_rows = [
        r for r in attr.read_csv(attr.MANIFEST / f"{pack}.csv")
        if r.get("pack") == pack and r.get("primary_cv_eligible", "").strip().lower() == "true"
    ]
    manifest_by_id = {r["sample_id"]: r for r in manifest_rows}
    labels_order = attr.pack_class_order(pack)
    label_index = {name: i for i, name in enumerate(labels_order)}

    # M24 PT-004 paired cohort (from the verified M24 prediction artifacts)
    m24_ids = set()
    for path in (attr.M24[pack] / "predictions").glob("*.csv"):
        m24_ids.update(r["sample_id"] for r in attr.read_csv(path))

    if feature_source == "pt004":
        m13 = attr.load_m13_module()
        batches, _, _ = m13.load_pooled_source()
        data_by_sensor = {s: m13.stack_batches([batches[(pack, s)]]) for s in ("A", "B")}
        index_by_sensor = {s: {sid: i for i, sid in enumerate(data_by_sensor[s]["sample_ids"])} for s in ("A", "B")}
        paired = set(index_by_sensor["A"]) & set(index_by_sensor["B"]) & set(manifest_by_id)
        if cohort == "common":
            paired &= m24_ids
        ids = sorted(paired)
        x_by_sensor, mask_by_sensor = {}, {}
        for s in ("A", "B"):
            idx = torch.tensor([index_by_sensor[s][sid] for sid in ids], dtype=torch.long)
            x_by_sensor[s] = data_by_sensor[s]["features"].index_select(0, idx).contiguous()
            mask_by_sensor[s] = data_by_sensor[s]["masks"].index_select(0, idx).contiguous()
        cache_fingerprint = "pt004_source_cache_20261220"
        pt005_stats = None
    else:
        records = load_pt005_records(cache, pack)
        pt005_paired = {sid for sid in manifest_by_id if (sid, "A") in records and (sid, "B") in records}
        if cohort == "common":
            ids = sorted(pt005_paired & m24_ids)
        elif cohort == "pt005":
            ids = sorted(pt005_paired)
        else:
            raise ValueError(f"unsupported cohort {cohort}")
        x_by_sensor, mask_by_sensor = {"A": [], "B": []}, {"A": [], "B": []}
        for n, sid in enumerate(ids, start=1):
            for s in ("A", "B"):
                fx, mx = load_pt005_pair(cache, records, sid, s)
                x_by_sensor[s].append(fx)
                mask_by_sensor[s].append(mx)
            if n % 100 == 0 or n == len(ids):
                print(json.dumps({"stage": "load_pt005_tensors", "done": n, "total": len(ids)}), flush=True)
        x_by_sensor = {s: torch.stack(v, dim=0) for s, v in x_by_sensor.items()}
        mask_by_sensor = {s: torch.stack(v, dim=0) for s, v in mask_by_sensor.items()}
        cache_fingerprint = cache.name
        pt005_stats = {
            "pt005_cache": str(cache),
            "pt005_ready_pairs": len(pt005_paired),
            "m24_pt004_pairs": len(m24_ids),
            "common_pairs": len(pt005_paired & m24_ids),
            "pt005_only_pairs": len(pt005_paired - m24_ids),
            "cohort": cohort,
        }

    if feature_source == "pt004" and cohort == "common":
        if set(ids) != m24_ids:
            raise RuntimeError(f"{pack}: PT-004 common cohort differs from M24 cohort")
    y = torch.tensor([label_index[manifest_by_id[sid]["class_label"]] for sid in ids], dtype=torch.long)
    dates = [manifest_by_id[sid]["measurement_date"] for sid in ids]
    unique_dates = sorted(set(dates))
    attr.assert_all_classes(y, f"{pack} {feature_source} {cohort} cohort")

    if cohort == "common":
        # reuse the exact M24 humidity feature rows
        hum = build_humidity(pack, ids, manifest_by_id, workdir)
    else:
        hum = build_humidity(pack, ids, manifest_by_id, workdir)
    rebuild_checks = hum.pop("_rebuild_consistency", None)
    humidity_by_sensor = {
        s: [hum[(sid, s)] for sid in ids] for s in ("A", "B")
    }
    # humidity consistency: for IDs shared with the M24 CSV, values must equal M24's
    m24_hum_files = sorted((attr.M24[pack] / "humidity").glob("*_source_only_humidity_features.csv"))
    from src.torch_native.m18_humidity import humidity_values_from_row
    m24_existing = {(r["sample_id"], r["sensor"]): humidity_values_from_row(r) for r in attr.read_csv(m24_hum_files[0])}
    n_common_h = sum(1 for sid in ids for s in ("A", "B") if (sid, s) in m24_existing)
    hum_mismatch = 0
    for sid in ids:
        for s in ("A", "B"):
            if (sid, s) in m24_existing:
                a = m24_existing[(sid, s)]
                b = hum[(sid, s)]
                for j in range(len(a)):
                    if a[j] is None or b[j] is None:
                        if a[j] != b[j]:
                            hum_mismatch += 1
                    elif abs(float(a[j]) - float(b[j])) > 1e-9:
                        hum_mismatch += 1
    return {
        "pack": pack,
        "feature_source": feature_source,
        "cohort": cohort,
        "class_order": labels_order,
        "common_ids": ids,
        "y": y,
        "dates": dates,
        "unique_dates": unique_dates,
        "x_by_sensor": x_by_sensor,
        "mask_by_sensor": mask_by_sensor,
        "humidity_by_sensor": humidity_by_sensor,
        "manifest_path": attr.MANIFEST / f"{pack}.csv",
        "humidity_m24_rows": len(m24_existing),
        "humidity_m24_mismatch_values": hum_mismatch,
        "humidity_rebuild_common_checks": rebuild_checks,
        "cache_fingerprint": cache_fingerprint,
        "pt005_stats": pt005_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PT-005 vs PT-004 under M24 Source protocol, Team M25.")
    parser.add_argument("--pack", choices=("Pack_1", "Pack_2", "Pack_3", "Pack_4"), required=True)
    parser.add_argument("--feature-source", choices=("pt004", "pt005"), required=True)
    parser.add_argument("--cohort", choices=("common", "pt005"), default="common")
    parser.add_argument("--candidates", nargs="+", default=["M22"], choices=("M22", "M13", "M22_permuted"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fixed-epochs", type=int, nargs="+", default=None,
                        help="Diagnostic: skip inner epoch selection and refit outer folds at these fixed epochs.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--pt005-cache", type=Path, default=PT005_CACHE_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    started = time.perf_counter()
    tag = f"{args.pack.lower()}_{args.feature_source}_{args.cohort}"
    out = args.out.resolve() if args.out else (OUT_ROOT / "pt005_vs_pt004" / tag)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)
    data = load_data(args.pack, args.feature_source, args.cohort, args.pt005_cache, out)
    pack = args.pack
    y, dates, unique_dates, common_ids = data["y"], data["dates"], data["unique_dates"], data["common_ids"]
    class_order = data["class_order"]
    directions = (("A_to_B", "A", "B"), ("B_to_A", "B", "A"))
    metric_rows, inner_rows = [], []
    for test_date in unique_dates:
        train_indices = [i for i, d in enumerate(dates) if d != test_date]
        test_indices = [i for i, d in enumerate(dates) if d == test_date]
        attr.assert_all_classes(y.index_select(0, torch.tensor(train_indices, dtype=torch.long)), f"{pack} outer TRAIN excluding {test_date}")
        attr.assert_all_classes(y.index_select(0, torch.tensor(test_indices, dtype=torch.long)), f"{pack} outer TEST {test_date}")
        inner_dates = sorted({dates[i] for i in train_indices})
        if len(inner_dates) < 2:
            inner_dates = []
        for direction, train_sensor, test_sensor in directions:
            for seed in args.seeds:
                for candidate in args.candidates:
                    model_candidate = "M22" if candidate == "M22_permuted" else candidate
                    perm_train = perm_test = None
                    if candidate == "M22_permuted":
                        ptag = f"{pack}|{test_date}|{direction}|{seed}"
                        perm_train = attr.permute_humidity(
                            data["humidity_by_sensor"][train_sensor], train_indices, f"{ptag}|train"
                        )
                        perm_test = attr.permute_humidity(
                            data["humidity_by_sensor"][test_sensor], test_indices, f"{ptag}|test"
                        )
                    if args.fixed_epochs:
                        schedules = [(e, "fixed_epoch_diagnostic") for e in args.fixed_epochs]
                    else:
                        inner_epochs = []
                        for inner_date in inner_dates:
                            inner_train = [i for i in train_indices if dates[i] != inner_date]
                            inner_val = [i for i in train_indices if dates[i] == inner_date]
                            res = attr.fit_predict(
                                model_candidate, data, pack, train_sensor, test_sensor,
                                inner_train, inner_val, seed, max_epochs=args.epochs,
                                batch_size=args.batch_size, patience=args.patience,
                                lr=1e-3, wd=1e-4, dropout=0.2,
                                inner_validation={"indices": inner_val},
                                perm_train=perm_train, perm_test=perm_test,
                            )
                            inner_epochs.append(res["best_epoch"])
                            inner_rows.append({
                                "candidate": candidate, "outer_test_date": test_date,
                                "direction": direction, "seed": seed,
                                "inner_validation_date": inner_date,
                                "best_epoch": res["best_epoch"],
                                "best_validation_bacc": res["best_validation_balanced_accuracy"],
                            })
                        refit_epochs, rule = select_refit_epoch(inner_epochs, fallback_epochs=args.epochs)
                        schedules = [(refit_epochs, rule)]
                    for used_epochs, rule in schedules:
                        res = attr.fit_predict(
                            model_candidate, data, pack, train_sensor, test_sensor,
                            train_indices, test_indices, seed, max_epochs=used_epochs,
                            batch_size=args.batch_size, patience=args.patience,
                            lr=1e-3, wd=1e-4, dropout=0.2,
                            inner_validation=None, perm_train=perm_train, perm_test=perm_test,
                        )
                        ids = [common_ids[i] for i in test_indices]
                        suffix = f"_ep{used_epochs}" if args.fixed_epochs else ""
                        attr.save_predictions(
                            out / "predictions" / f"{candidate}_{direction}_{test_date}_seed{seed}{suffix}.csv",
                            ids, y.index_select(0, torch.tensor(test_indices, dtype=torch.long)),
                            res["pred"], class_order,
                        )
                        metric_rows.append({
                            "candidate": candidate, "feature_source": args.feature_source,
                            "cohort": args.cohort, "pack": pack, "test_date": test_date,
                            "direction": direction, "seed": seed,
                            "refit_epochs": used_epochs, "epoch_selection": rule,
                            "n_train": res["n_train"], "n_test": res["n_test"],
                            **res["metrics"],
                        })
                        print(json.dumps({
                            "stage": "fold_done", "feature_source": args.feature_source, "cohort": args.cohort,
                            "test_date": test_date, "direction": direction, "seed": seed,
                            "candidate": candidate, "refit_epochs": used_epochs,
                            "bacc": round(res["metrics"]["balanced_accuracy"], 6),
                        }), flush=True)

    fields = ["candidate", "feature_source", "cohort", "pack", "test_date", "direction", "seed",
              "refit_epochs", "epoch_selection", "n_train", "n_test", "balanced_accuracy", "macro_f1", "accuracy"]
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({k: row.get(k) for k in fields})
    if inner_rows:
        with (out / "inner_epoch_diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(inner_rows[0].keys()))
            writer.writeheader()
            writer.writerows(inner_rows)

    aggregates = {}
    for candidate in args.candidates:
        subset = [r for r in metric_rows if r["candidate"] == candidate]
        aggregates[candidate] = {
            "n_runs": len(subset),
            "mean_bacc": statistics.mean(r["balanced_accuracy"] for r in subset),
            "std_bacc": statistics.pstdev(r["balanced_accuracy"] for r in subset),
            "mean_macro_f1": statistics.mean(r["macro_f1"] for r in subset),
            "mean_accuracy": statistics.mean(r["accuracy"] for r in subset),
            "by_direction": {
                d: {
                    "mean_bacc": statistics.mean(r["balanced_accuracy"] for r in subset if r["direction"] == d),
                    "mean_macro_f1": statistics.mean(r["macro_f1"] for r in subset if r["direction"] == d),
                } for d in ("A_to_B", "B_to_A")
            },
            "by_date": {dt: statistics.mean(r["balanced_accuracy"] for r in subset if r["test_date"] == dt) for dt in unique_dates},
            "by_seed": {str(s): statistics.mean(r["balanced_accuracy"] for r in subset if r["seed"] == s) for s in args.seeds},
            "per_class_recall": {c: statistics.mean(r["per_class_recall"][c] for r in subset) for c in class_order},
            "mean_refit_epochs": statistics.mean(r["refit_epochs"] for r in subset),
            "by_date_direction": {
                f"{dt}|{d}": statistics.mean(
                    r["balanced_accuracy"] for r in subset if r["test_date"] == dt and r["direction"] == d
                ) for dt in unique_dates for d in ("A_to_B", "B_to_A")
            },
        }
    m24_summary = json.loads((attr.M24[pack] / "summary.json").read_text(encoding="utf-8-sig"))
    reference = {
        "M24_PT004_485_or_1024_M22": m24_summary["results"]["M22_pack_local_humidity"]["mean_bacc"],
        "M24_PT004_M13": m24_summary["results"]["M13_pack_local_control"]["mean_bacc"],
        "M24_cohort": m24_summary["paired_source_measurement_count"],
        "M24_M22_by_direction": m24_summary["results"]["M22_pack_local_humidity"]["by_direction"],
    }
    summary = {
        "experiment": "team_m25_PT005_vs_PT004",
        "pack": pack,
        "feature_source": args.feature_source,
        "cohort": args.cohort,
        "cohort_size": len(common_ids),
        "dates": unique_dates,
        "seeds": args.seeds,
        "candidates": args.candidates,
        "candidate_definitions": {
            "M22": "M20 ResidualHumidityGateMLP (MOX 7000-128-64 + humidity 14-32-16 residual gate) + M22 sqrt pack-class loss",
            "M22_permuted": "M22 architecture/loss with humidity rows randomly permuted within each partition (humidity association destroyed)",
            "M13": "mask-aware MLP 7000-128-64-7, class-weighted CE, no humidity (M24 control)",
        },
        "fixed_epochs": args.fixed_epochs,
        "protocol": (
            "M24 Pack-local date-held-out Source CV; inner leave-one-date-out; lower-median refit epoch; 30-epoch cap; batch 128"
            if not args.fixed_epochs else
            "Diagnostic fixed-epoch outer refits (no inner epoch selection), same date folds/seeds; not model selection"
        ),
        "training_budget": {"max_epochs": args.epochs, "batch_size": args.batch_size, "lr": 1e-3,
                            "weight_decay": 1e-4, "dropout": 0.2, "patience": args.patience},
        "cohort_definition": (
            "common = M24 PT-004 paired cohort ∩ PT-005 paired cohort" if args.cohort == "common"
            else "pt005 = all PT-005 feature_ready paired Source IDs"
        ),
        "feature_builder": ("PT-005 paired V-cycle v2 (local Source cache 50d14f5d67895cc3)" if args.feature_source == "pt005"
                            else "PT-004 legacy provisional cache (M13) — same as M24"),
        "humidity": "M24 Pack-local Source-only humidity features; PT-005-only IDs rebuilt from Pack raw Source CSVs with the M24 extractor",
        "q40_status": "Q40_UNVERIFIED",
        "competition_eligible": False,
        "target_data_used": False,
        "target_features_accessed": False,
        "target_labels_accessed": False,
        "target_calibration_or_adaptation": False,
        "source_manifest_sha256": attr.sha256_file(data["manifest_path"]),
        "humidity_m24_mismatch_values": data["humidity_m24_mismatch_values"],
        "humidity_rebuild_common_checks": data["humidity_rebuild_common_checks"],
        "pt005_stats": data["pt005_stats"],
        "cache_fingerprint": data["cache_fingerprint"],
        "reference_m24_pt004": reference,
        "results": aggregates,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "limitations": [
            "Source-only date-held-out OOF diagnostics; not official Target BA/WASS.",
            "PT-004 and PT-005 are legacy research feature paths; Q40 compliance is unverified.",
            "Cohort 634 (PT-005 full) vs 485 (common) differs; compare like-for-like on common first.",
            "M22 feature-mask support differs between PT-004 and PT-005; both use the same mask-aware model.",
            "Fixed-epoch rows are diagnostic ablations of the M24 inner epoch-selection rule, not model selection.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "stage": "complete", "out": str(out), "pack": pack, "feature_source": args.feature_source,
        "cohort": args.cohort, "cohort_size": len(common_ids),
        "results": {k: {"mean_bacc": round(v["mean_bacc"], 6), "n": v["n_runs"],
                        "A_to_B": round(v["by_direction"]["A_to_B"]["mean_bacc"], 6),
                        "B_to_A": round(v["by_direction"]["B_to_A"]["mean_bacc"], 6),
                        "by_date": {d: round(x, 4) for d, x in v["by_date"].items()}}
                    for k, v in aggregates.items()},
        "reference_m24": reference,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
