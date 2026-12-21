#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M11 cross-Pack PDS calibration transfer (research only; no production change).

Protocol summary:
* primary all-pack channel set: R1/R2 only (Pack_4 support); R1/R2-only M10
  features are recomputed from raw phase curves with R11/R12 masks cleared.
* outer held-out Pack P: PDS mapping is fit on paired curves from the other
  three Packs only (no labels, no target-Pack pairs, no target-Pack curves);
  classifier is trained on P's source-sensor curves/labels; target-sensor
  evaluation curves are PDS-transformed; target labels are only scoring.
* budgets 2/5/10/20 pairs per training Pack (6/15/30/60 total), 3 deterministic
  label-free nested draws; PDS full-pool reference; negative-control shuffle
  at budget 20; contrast-mapping ablation on full pool.
* PDS hyperparameters (window/ridge) are selected only by inner leave-one-
  training-Pack-out reconstruction on the other three Packs; no target labels.
* M10 feature ablation uses fixed shrinkage LDA on existing M10 features and
  identical splits/IDs; it is diagnostic, not a target-label tuning step.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_m10_physics_benchmark import fit_predict_lda, metrics  # noqa: E402
from src.torch_native.contracts import CLASS_NAMES  # noqa: E402
from src.torch_native.m10_physics_features import extract_m10_features  # noqa: E402
from src.torch_native.m11_pds import (  # noqa: E402
    PDSConfig,
    fit_pds,
    reconstruction_metrics,
    select_pair_blocks,
    shuffled_correspondences,
    transform_pds,
    validate_outer_exclusion,
)

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
DIRECTIONS = ("A_to_B", "B_to_A")
BUDGETS = (2, 5, 10, 20)
DRAWS = 3
MAX_PAIRS_PER_PACK = 20
WINDOW_GRID = (3, 5, 7)
RIDGE_GRID = (0.1, 1.0)
NEGATIVE_BUDGET = 20
PDS_SEED = 20261222


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_phase(path: Path, manifest: dict) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, list[str]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sample_ids = list(payload["sample_ids"])
    masks = payload["phase_masks"].bool()
    curves = payload["phase_curves"].float()
    labels = payload["labels"].long()
    dates = list(payload["dates"])
    keys = [f"{manifest[s]['measurement_date']}|{manifest[s]['measurement_time']}" for s in sample_ids]
    return curves, masks, sample_ids, labels, keys, dates


def phase_logr(curves: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    positive = (curves > 0) & masks
    log_r = torch.where(positive, -torch.log(torch.clamp(curves, min=1e-12)), torch.full_like(curves, float("nan")))
    return log_r, positive


def make_groups(log_r: torch.Tensor, masks: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Groups: phase-wise 3*2*2=12; contrast 2*2*2=8 (analyte/post x dir x channel)."""
    n = log_r.shape[0]
    if mode == "phase":
        curves, group_masks = [], []
        for phase in range(3):
            for direction in range(2):
                for channel in (0, 1):
                    curves.append(log_r[:, phase, direction, channel, :])
                    group_masks.append(masks[:, phase, direction, channel, :])
    elif mode == "contrast":
        curves, group_masks = [], []
        for phase in (1, 2):
            for direction in range(2):
                for channel in (0, 1):
                    common = masks[:, 0, direction, channel, :] & masks[:, phase, direction, channel, :]
                    delta = torch.where(common, log_r[:, phase, direction, channel, :] - log_r[:, 0, direction, channel, :], torch.full_like(log_r[:, 0, direction, channel, :], float("nan")))
                    curves.append(delta)
                    group_masks.append(common)
    else:
        raise ValueError(mode)
    return torch.stack(curves, dim=1), torch.stack(group_masks, dim=1)


def phase_curves_from_logr(log_r: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [N,3,2,4,100] conductance + masks with R11/R12 unmapped/disabled."""
    n = log_r.shape[0]
    conductance = torch.ones((n, 3, 2, 4, 100), dtype=torch.float32)
    new_masks = torch.zeros((n, 3, 2, 4, 100), dtype=torch.bool)
    for phase in range(3):
        for direction in range(2):
            for channel in (0, 1):
                valid = masks[:, phase, direction, channel, :] & log_r[:, phase, direction, channel, :].isfinite()
                values = torch.exp(-torch.clamp(log_r[:, phase, direction, channel, :], min=-50.0, max=50.0))
                conductance[:, phase, direction, channel, :] = torch.where(valid, values, torch.ones_like(values))
                new_masks[:, phase, direction, channel, :] = valid
    return conductance, new_masks


def features_from_logr(log_r: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    conductance, new_masks = phase_curves_from_logr(log_r, masks)
    features, _, _ = extract_m10_features(conductance, new_masks)
    return features


def reconstruction_on_pack(
    target_logr: torch.Tensor, target_masks: torch.Tensor,
    source_logr: torch.Tensor, source_masks: torch.Tensor,
    target_ids: list[str], source_ids: list[str],
) -> dict:
    target_g, target_gm = make_groups(target_logr, target_masks, "phase")
    source_g, source_gm = make_groups(source_logr, source_masks, "phase")
    return target_g, target_gm, source_g, source_gm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--m10-feature-dir", default=str(PROJECT_ROOT / "data/processed/m10_physics_20261222"))
    parser.add_argument("--r12-feature-dir", default=str(PROJECT_ROOT / "data/processed/m11_physics_r12_20261222"))
    parser.add_argument("--phase-dir", default=str(PROJECT_ROOT / "data/processed/m10_phase_20261222"))
    parser.add_argument("--pack4-phase-dir", default=str(PROJECT_ROOT / "data/processed/m8_phase_20261221"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-contrast", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--inner-csv", default="")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing M11 output: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(max(1, args.threads))
    manifest_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    manifest = {row["sample_id"]: row for row in manifest_rows}
    phase_paths = {}
    for pack in PACKS:
        for sensor in SENSORS:
            base = Path(args.pack4_phase_dir) if pack == "Pack_4" else Path(args.phase_dir)
            phase_paths[(pack, sensor)] = base / f"{pack}_{sensor}.pt"
    # Load raw phase logR/masks and build R1/R2-only M10 features.
    raw = {}
    features_r12 = {}
    r12_dir = Path(args.r12_feature_dir)
    r12_dir.mkdir(parents=True, exist_ok=True)
    for pack in PACKS:
        for sensor in SENSORS:
            curves, masks, sample_ids, labels, keys, dates = load_phase(phase_paths[(pack, sensor)], manifest)
            log_r, valid = phase_logr(curves, masks)
            raw[(pack, sensor)] = {"logr": log_r, "valid": valid, "sample_ids": sample_ids, "labels": labels, "keys": keys, "dates": dates}
            cache_path = r12_dir / f"{pack}_{sensor}.pt"
            if cache_path.is_file():
                payload = torch.load(cache_path, map_location="cpu", weights_only=False)
                if list(payload["sample_ids"]) != sample_ids:
                    raise AssertionError("Cached R1/R2 feature sample order mismatch.")
                features_r12[(pack, sensor)] = payload["features"].float()
            else:
                conductance, r12_masks = phase_curves_from_logr(log_r, raw[(pack, sensor)]["valid"])
                feats, names, groups = extract_m10_features(conductance, r12_masks)
                features_r12[(pack, sensor)] = feats
                torch.save({
                    "pack": pack, "sensor": sensor, "sample_ids": sample_ids, "labels": labels,
                    "dates": dates, "features": feats, "feature_names": list(names), "group_slices": groups,
                    "mode": "R1/R2-only M10 physics features (R11/R12 masks cleared)",
                }, cache_path)
            print(f"[M11] raw/R1R2 features {pack}/{sensor} {features_r12[(pack, sensor)].shape}", flush=True)

    fold_rows = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class/fold_assignments.csv")
    test_dates_by_pack = defaultdict(list)
    for row in fold_rows:
        test_dates_by_pack[row["pack"]].append(row["test_date"])
    for pack in PACKS:
        test_dates_by_pack[pack] = sorted(set(test_dates_by_pack[pack]))

    # --- Feature ablation on existing full M10 features; fixed shrinkage LDA. ---
    m10_payloads = {
        (pack, sensor): torch.load(Path(args.m10_feature_dir) / f"{pack}_{sensor}.pt", map_location="cpu", weights_only=False)
        for pack in PACKS for sensor in SENSORS
    }
    def variant_indices(payload: dict) -> dict[str, list[int]]:
        names = list(payload["feature_names"])
        groups = payload["group_slices"]
        all_idx = list(range(len(names)))
        absolute = set(groups["A_absolute_phase"])
        residual = set(groups["B_residual_response"])
        hysteresis = set(groups["D_hysteresis"])
        temperature = set(groups["C_temperature_response"])
        response = set(groups["A_response_contrast"])
        delta_analyte = {i for i, name in enumerate(names) if "delta_analyte" in name}
        return {
            "all": all_idx,
            "no_absolute": [i for i in all_idx if i not in absolute],
            "delta_analyte_only": sorted(delta_analyte),
            "delta_analyte_temp_hysteresis": sorted(delta_analyte | hysteresis | temperature),
            "delta_analyte_plus_post": sorted(response | residual),
            "without_delta_post": [i for i in all_idx if i not in residual],
        }
    ablation_variants = [] if args.skip_ablation else list(variant_indices(m10_payloads[("Pack_1", "A")]).keys())
    ablation_same, ablation_cross = [], []
    for variant in ablation_variants:
        for pack in PACKS:
            for sensor in SENSORS:
                payload = m10_payloads[(pack, sensor)]
                idx = variant_indices(payload)[variant]
                x = payload["features"][:, idx].numpy().astype(np.float32)
                y = payload["labels"].numpy().astype(int)
                dates = np.asarray(payload["dates"])
                oof = np.full(len(y), -1, dtype=int)
                for test_date in test_dates_by_pack[pack]:
                    train = dates != test_date
                    ev = dates == test_date
                    oof[ev] = fit_predict_lda(x[train], y[train], x[ev], 42)
                m = metrics(y, oof)
                ablation_same.append({"variant": variant, "pack": pack, "sensor": sensor, "n": len(y), "balanced_accuracy": m["balanced_accuracy"], "per_class_recall": json.dumps(m["per_class_recall"]), "confusion_matrix": json.dumps(m["confusion_matrix"])})
        for pack in PACKS:
            for direction in DIRECTIONS:
                source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
                source = m10_payloads[(pack, source_sensor)]
                target = m10_payloads[(pack, target_sensor)]
                idx = variant_indices(source)[variant]
                x_train = source["features"][:, idx].numpy().astype(np.float32)
                y_train = source["labels"].numpy().astype(int)
                x_eval = target["features"][:, idx].numpy().astype(np.float32)
                y_eval = target["labels"].numpy().astype(int)
                pred = fit_predict_lda(x_train, y_train, x_eval, 42)
                m = metrics(y_eval, pred)
                ablation_cross.append({"variant": variant, "pack": pack, "direction": direction, "n": len(y_eval), "balanced_accuracy": m["balanced_accuracy"], "per_class_recall": json.dumps(m["per_class_recall"]), "confusion_matrix": json.dumps(m["confusion_matrix"])})
        print(f"[M11] ablation {variant} done", flush=True)
    write_csv(out / "m11_feature_ablation_same_sensor.csv", ablation_same)
    write_csv(out / "m11_feature_ablation_cross_sensor.csv", ablation_cross)
    ablation_summary = []
    for variant in ablation_variants:
        same = [r for r in ablation_same if r["variant"] == variant]
        cross = [r for r in ablation_cross if r["variant"] == variant]
        for label, rows in (("same_sensor", same), ("cross_sensor", cross)):
            recalls = np.array([json.loads(r["per_class_recall"]) for r in rows])
            ablation_summary.append({
                "variant": variant, "protocol": label, "n_contexts": len(rows),
                "mean_bacc": round(float(np.mean([r["balanced_accuracy"] for r in rows])), 6),
                "air_mean_recall": round(float(recalls[:, 0].mean()), 6),
                "A5_mean_recall": round(float(recalls[:, 5].mean()), 6),
                "A3_mean_recall": round(float(recalls[:, 3].mean()), 6),
            })
    write_csv(out / "m11_feature_ablation_summary.csv", ablation_summary)

    # --- M0 reference (existing full-cohort strict M0) and M10 LDA no mapping. ---
    m0_rows = []
    m0_metrics = read_csv(PROJECT_ROOT / "reports/competition_transfer_7class_eval_20261220/transfer_metrics.csv")
    for row in m0_metrics:
        if row["model"] == "mask_aware_mlp_7000_128_64_7_gelu" and row["variant"] == "primary_paired":
            m0_rows.append({
                "pack": row["pack"], "direction": row["direction"],
                "balanced_accuracy": float(row["balanced_accuracy"]),
                "per_class_recall": row["per_class_recall"],
            })
    write_csv(out / "m11_reference_m0.csv", m0_rows)
    m10_baseline = {}
    m10_baseline_rows = []
    for pack in PACKS:
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            source = raw[(pack, source_sensor)]
            target = raw[(pack, target_sensor)]
            pred = fit_predict_lda(
                features_r12[(pack, source_sensor)].numpy().astype(np.float32), source["labels"].numpy().astype(int),
                features_r12[(pack, target_sensor)].numpy().astype(np.float32), 42,
            )
            m = metrics(target["labels"].numpy().astype(int), pred)
            m10_baseline[(pack, direction)] = features_r12[(pack, source_sensor)], features_r12[(pack, target_sensor)]
            m10_baseline_rows.append({"pack": pack, "direction": direction, "method": "M10_LDA_no_mapping_R1R2", "n": len(target["labels"]), **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in m.items()}})
    write_csv(out / "m11_baseline_m10_lda_r1r2.csv", m10_baseline_rows)

    # --- Pair blocks (label-free, nested, disjoint draws) and inner PDS validation. ---
    blocks = {}
    pair_rows = []
    for pack in PACKS:
        pack_id = int(pack.split("_")[1])
        pair_ids = raw[(pack, "A")]["sample_ids"]
        pair_keys = raw[(pack, "A")]["keys"]
        pack_blocks = select_pair_blocks(pair_ids, pair_keys, per_pack=MAX_PAIRS_PER_PACK, draws=DRAWS, seed=PDS_SEED + pack_id * 100)
        blocks[pack] = pack_blocks
        for draw, block in enumerate(pack_blocks):
            for budget in BUDGETS:
                pair_rows.append({"pack": pack, "draw": draw, "budget": budget, "pair_ids": ";".join(block[:budget]), "n_pairs": len(block[:budget])})
    write_csv(out / "m11_pair_selection.csv", pair_rows)

    def index_by_id(pack: str, sensor: str) -> dict[str, int]:
        return {sid: i for i, sid in enumerate(raw[(pack, sensor)]["sample_ids"])}

    inner_rows, inner_selected = [], {}
    if args.inner_csv:
        inner_rows = read_csv(Path(args.inner_csv))
        inner_grouped = defaultdict(list)
        for row in inner_rows:
            inner_grouped[(row["outer_pack"], row["direction"], int(row["window"]), float(row["ridge"]))].append(row)
        for outer in PACKS:
            for direction in DIRECTIONS:
                candidates = []
                for (o, d, window, ridge), rows in inner_grouped.items():
                    if o == outer and d == direction:
                        candidates.append((float(np.mean([float(r["mae"]) for r in rows])), window, ridge, float(np.mean([float(r["rmse"]) for r in rows]))))
                best = min(candidates, key=lambda item: item[0])
                inner_selected[(outer, direction)] = {"window": best[1], "ridge": best[2], "mean_mae": best[0], "mean_rmse": best[3]}
    for outer in PACKS:
        if args.inner_csv:
            break
        training_packs = [p for p in PACKS if p != outer]
        validate_outer_exclusion(outer, training_packs)
        for direction in DIRECTIONS:
            source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
            # direction A_to_B: map B -> A; target_sensor=B, source_sensor=A
            best = None
            for window in WINDOW_GRID:
                for ridge in RIDGE_GRID:
                    fold_maes, fold_rmses = [], []
                    for heldout_train in training_packs:
                        fit_packs = [p for p in training_packs if p != heldout_train]
                        target_curves, target_masks, source_curves, source_masks = [], [], [], []
                        for p in fit_packs:
                            ids = blocks[p][0][:MAX_PAIRS_PER_PACK]
                            ti = index_by_id(p, target_sensor)
                            si = index_by_id(p, source_sensor)
                            target_curves.append(raw[(p, target_sensor)]["logr"][ [ti[s] for s in ids] ])
                            target_masks.append(raw[(p, target_sensor)]["valid"][ [ti[s] for s in ids] ])
                            source_curves.append(raw[(p, source_sensor)]["logr"][ [si[s] for s in ids] ])
                            source_masks.append(raw[(p, source_sensor)]["valid"][ [si[s] for s in ids] ])
                        target_g, target_gm = make_groups(torch.cat(target_curves), torch.cat(target_masks), "phase")
                        source_g, source_gm = make_groups(torch.cat(source_curves), torch.cat(source_masks), "phase")
                        config = PDSConfig(window=window, ridge=ridge)
                        state = fit_pds(target_g, target_gm, source_g, source_gm, config=config)
                        val_ids = blocks[heldout_train][0][:MAX_PAIRS_PER_PACK]
                        ti = index_by_id(heldout_train, target_sensor)
                        si = index_by_id(heldout_train, source_sensor)
                        val_target = raw[(heldout_train, target_sensor)]["logr"][ [ti[s] for s in val_ids] ]
                        val_target_m = raw[(heldout_train, target_sensor)]["valid"][ [ti[s] for s in val_ids] ]
                        val_source = raw[(heldout_train, source_sensor)]["logr"][ [si[s] for s in val_ids] ]
                        val_source_m = raw[(heldout_train, source_sensor)]["valid"][ [si[s] for s in val_ids] ]
                        val_target_g, val_target_gm = make_groups(val_target, val_target_m, "phase")
                        val_source_g, val_source_gm = make_groups(val_source, val_source_m, "phase")
                        pred, pred_mask, diag = transform_pds(val_target_g, val_target_gm, state)
                        rec = reconstruction_metrics(pred, pred_mask, val_source_g, val_source_gm)
                        fold_maes.append(rec["mae"])
                        fold_rmses.append(rec["rmse"])
                        inner_rows.append({
                            "outer_pack": outer, "direction": direction, "heldout_train_pack": heldout_train,
                            "window": window, "ridge": ridge, "mae": round(rec["mae"], 6),
                            "rmse": round(rec["rmse"], 6), "n_valid": rec["n"],
                            "fallback_fraction": round(diag["fallback_fraction"], 6),
                        })
                    score = float(np.mean(fold_maes))
                    if best is None or score < best["mean_mae"]:
                        best = {"window": window, "ridge": ridge, "mean_mae": score, "mean_rmse": float(np.mean(fold_rmses))}
            inner_selected[(outer, direction)] = best
            print(f"[M11] inner {outer} {direction} selected {best}", flush=True)
    write_csv(out / "m11_inner_validation.csv", inner_rows)

    # --- PDS outer transfer evaluation (phase-wise, R1/R2, L1..). ---
    pair_cache = {}
    def fit_mapping(outer: str, direction: str, training_ids: dict[str, tuple[str, ...]], window: int, ridge: float, shuffle: bool = False):
        validate_outer_exclusion(outer, list(training_ids))
        source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
        target_curves, target_masks, source_curves, source_masks = [], [], [], []
        for p in PACKS:
            if p == outer or p not in training_ids:
                continue
            ids = training_ids[p]
            ti = index_by_id(p, target_sensor)
            si = index_by_id(p, source_sensor)
            tc = raw[(p, target_sensor)]["logr"][[ti[s] for s in ids]]
            tm = raw[(p, target_sensor)]["valid"][[ti[s] for s in ids]]
            sc = raw[(p, source_sensor)]["logr"][[si[s] for s in ids]]
            sm = raw[(p, source_sensor)]["valid"][[si[s] for s in ids]]
            if shuffle:
                tc, tm, sc, sm = shuffled_correspondences(tc, tm, sc, sm, seed=PDS_SEED + int(p.split("_")[1]) * 100 + 77)
            target_curves.append(tc); target_masks.append(tm); source_curves.append(sc); source_masks.append(sm)
        target_g, target_gm = make_groups(torch.cat(target_curves), torch.cat(target_masks), "phase")
        source_g, source_gm = make_groups(torch.cat(source_curves), torch.cat(source_masks), "phase")
        state = fit_pds(target_g, target_gm, source_g, source_gm, config=PDSConfig(window=window, ridge=ridge))
        return state

    def evaluate_mapping(outer: str, direction: str, state, method: str, budget: str | int, draw: int, window: int, ridge: float, training_ids: dict[str, tuple[str, ...]]):
        source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
        target = raw[(outer, target_sensor)]
        target_g, target_gm = make_groups(target["logr"], target["valid"], "phase")
        pred_g, pred_gm, diag = transform_pds(target_g, target_gm, state)
        # Reconstruct full R1/R2-only phase logR/masks from transformed groups.
        n = pred_g.shape[0]
        logr = torch.zeros((n, 3, 2, 4, 100), dtype=torch.float32)
        masks = torch.zeros((n, 3, 2, 4, 100), dtype=torch.bool)
        group = 0
        for phase in range(3):
            for direction_index in range(2):
                for channel in (0, 1):
                    logr[:, phase, direction_index, channel, :] = pred_g[:, group, :]
                    masks[:, phase, direction_index, channel, :] = pred_gm[:, group, :]
                    group += 1
        feats = features_from_logr(logr, masks)
        source_features = features_r12[(outer, source_sensor)].numpy().astype(np.float32)
        source_labels = raw[(outer, source_sensor)]["labels"].numpy().astype(int)
        target_labels = raw[(outer, target_sensor)]["labels"].numpy().astype(int)
        y_pred = fit_predict_lda(source_features, source_labels, feats.numpy().astype(np.float32), 42)
        m = metrics(target_labels, y_pred)
        row = {
            "pack": outer, "direction": direction, "method": method, "budget": budget,
            "draw": draw, "window": window, "ridge": ridge,
            "n_train_pairs": sum(len(v) for v in training_ids.values()),
            "n_eval": len(target_labels),
            "fallback_fraction": round(diag["fallback_fraction"], 6),
            "outer_pack_in_fit": False,
            "target_labels_in_fit": False,
            **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in m.items()},
        }
        return row

    pds_rows = []
    # Phase-wise budget experiment.
    for outer in PACKS:
        training_packs = [p for p in PACKS if p != outer]
        for direction in DIRECTIONS:
            selected = inner_selected[(outer, direction)]
            window, ridge = selected["window"], selected["ridge"]
            for draw in range(DRAWS):
                for budget in BUDGETS:
                    ids = {p: blocks[p][draw][:budget] for p in training_packs}
                    state = fit_mapping(outer, direction, ids, window, ridge, shuffle=False)
                    pds_rows.append(evaluate_mapping(outer, direction, state, "PDS_phase_R1R2", budget, draw, window, ridge, ids))
            if not args.skip_full:
                ids_all = {p: tuple(raw[(p, "A")]["sample_ids"]) for p in training_packs}
                state = fit_mapping(outer, direction, ids_all, window, ridge, shuffle=False)
                pds_rows.append(evaluate_mapping(outer, direction, state, "PDS_full_pool_R1R2", "all", -1, window, ridge, ids_all))
            # Negative control at budget 20.
            for draw in range(DRAWS):
                ids = {p: blocks[p][draw][:NEGATIVE_BUDGET] for p in training_packs}
                state = fit_mapping(outer, direction, ids, window, ridge, shuffle=True)
                pds_rows.append(evaluate_mapping(outer, direction, state, "PDS_negative_b20", NEGATIVE_BUDGET, draw, window, ridge, ids))
            print(f"[M11] outer {outer} {direction} budgets/negative done", flush=True)

    # --- Contrast-mapping ablation (full pool): map delta_analyte (and optionally delta_post). ---
    if not args.skip_contrast:
        for outer in PACKS:
            training_packs = [p for p in PACKS if p != outer]
            for direction in DIRECTIONS:
                selected = inner_selected[(outer, direction)]
                window, ridge = selected["window"], selected["ridge"]
                source_sensor, target_sensor = direction.split("_")[0], direction.split("_")[2]
                ids_all = {p: tuple(raw[(p, "A")]["sample_ids"]) for p in training_packs}
                # Build contrast training groups for analyte and post separately.
                target_delta, target_delta_m, source_delta, source_delta_m = [], [], [], []
                for p in training_packs:
                    ids = ids_all[p]
                    ti = index_by_id(p, target_sensor); si = index_by_id(p, source_sensor)
                    tc = raw[(p, target_sensor)]["logr"][[ti[s] for s in ids]]
                    tm = raw[(p, target_sensor)]["valid"][[ti[s] for s in ids]]
                    sc = raw[(p, source_sensor)]["logr"][[si[s] for s in ids]]
                    sm = raw[(p, source_sensor)]["valid"][[si[s] for s in ids]]
                    tg, tgm = make_groups(tc, tm, "contrast")
                    sg, sgm = make_groups(sc, sm, "contrast")
                    target_delta.append(tg); target_delta_m.append(tgm); source_delta.append(sg); source_delta_m.append(sgm)
                tg = torch.cat(target_delta); tgm = torch.cat(target_delta_m)
                sg = torch.cat(source_delta); sgm = torch.cat(source_delta_m)
                state = fit_pds(tg, tgm, sg, sgm, config=PDSConfig(window=window, ridge=ridge))
                outer_t = raw[(outer, target_sensor)]
                outer_tg, outer_tgm = make_groups(outer_t["logr"], outer_t["valid"], "contrast")
                pred_delta, pred_delta_m, diag = transform_pds(outer_tg, outer_tgm, state)
                # variant 1: map analyte delta only; keep post target raw.
                # variant 2: map both analyte and post deltas.
                for variant in ("analyte_only", "analyte_and_post"):
                    n = outer_t["logr"].shape[0]
                    logr = torch.zeros((n, 3, 2, 4, 100), dtype=torch.float32)
                    masks = torch.zeros((n, 3, 2, 4, 100), dtype=torch.bool)
                    for direction_index in range(2):
                        for channel in (0, 1):
                            # pre stays target
                            pre = outer_t["logr"][:, 0, direction_index, channel, :]
                            pre_m = outer_t["valid"][:, 0, direction_index, channel, :]
                            logr[:, 0, direction_index, channel, :] = torch.where(pre_m, pre, torch.zeros_like(pre))
                            masks[:, 0, direction_index, channel, :] = pre_m
                            a_group = direction_index * 2 + channel
                            analyte_m = pre_m & pred_delta_m[:, a_group, :]
                            analyte = pre + torch.where(analyte_m, pred_delta[:, a_group, :], torch.zeros_like(pre))
                            logr[:, 1, direction_index, channel, :] = torch.where(analyte_m, analyte, torch.zeros_like(pre))
                            masks[:, 1, direction_index, channel, :] = analyte_m
                            if variant == "analyte_only":
                                post = outer_t["logr"][:, 2, direction_index, channel, :]
                                post_m = outer_t["valid"][:, 2, direction_index, channel, :]
                            else:
                                p_group = 4 + direction_index * 2 + channel
                                post_m = pre_m & pred_delta_m[:, p_group, :]
                                post = pre + torch.where(post_m, pred_delta[:, p_group, :], torch.zeros_like(pre))
                            logr[:, 2, direction_index, channel, :] = torch.where(post_m, post, torch.zeros_like(pre))
                            masks[:, 2, direction_index, channel, :] = post_m
                    feats = features_from_logr(logr, masks)
                    source_features = features_r12[(outer, source_sensor)].numpy().astype(np.float32)
                    source_labels = raw[(outer, source_sensor)]["labels"].numpy().astype(int)
                    target_labels = outer_t["labels"].numpy().astype(int)
                    y_pred = fit_predict_lda(source_features, source_labels, feats.numpy().astype(np.float32), 42)
                    m = metrics(target_labels, y_pred)
                    pds_rows.append({
                        "pack": outer, "direction": direction, "method": f"PDS_contrast_{variant}",
                        "budget": "all", "draw": -1, "window": window, "ridge": ridge,
                        "n_train_pairs": sum(len(v) for v in ids_all.values()),
                        "n_eval": len(target_labels), "fallback_fraction": round(diag["fallback_fraction"], 6),
                        "outer_pack_in_fit": False, "target_labels_in_fit": False,
                        **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in m.items()},
                    })
                print(f"[M11] contrast {outer} {direction} done", flush=True)

    write_csv(out / "m11_pds_results.csv", pds_rows)
    # Add M10 baseline rows and M0 reference rows to the same result table for summaries.
    all_rows = list(pds_rows)
    for row in m10_baseline_rows:
        all_rows.append({
            "pack": row["pack"], "direction": row["direction"], "method": "M10_LDA_no_mapping_R1R2",
            "budget": "none", "draw": -1, "window": "", "ridge": "", "n_train_pairs": 0,
            "n_eval": row.get("n_eval", row.get("n", "")), "fallback_fraction": 0.0,
            "outer_pack_in_fit": False, "target_labels_in_fit": False,
            "balanced_accuracy": row["balanced_accuracy"], "per_class_recall": row["per_class_recall"],
            "confusion_matrix": row["confusion_matrix"], "support": row["support"],
        })
    m0_by_ctx = {(r["pack"], r["direction"]): r for r in m0_rows}
    for (pack, direction), row in sorted(m0_by_ctx.items()):
        all_rows.append({
            "pack": pack, "direction": direction, "method": "M0_full_cohort_reference",
            "budget": "none", "draw": -1, "window": "", "ridge": "", "n_train_pairs": 0,
            "n_eval": "", "fallback_fraction": 0.0, "outer_pack_in_fit": False,
            "target_labels_in_fit": False, "balanced_accuracy": row["balanced_accuracy"],
            "per_class_recall": row["per_class_recall"], "confusion_matrix": "",
            "support": "",
        })
    write_csv(out / "m11_all_methods_results.csv", all_rows)

    # Summary across draws/budgets; class-wise means; deltas vs M10 baseline.
    summary_rows = []
    grouped = defaultdict(list)
    for row in all_rows:
        method = row["method"]; budget = row["budget"]
        # collapse phase budget rows per method/budget; full/negative/contrast have budget labels
        grouped[(method, str(budget))].append(row)
    for (method, budget), rows in sorted(grouped.items()):
        bacc = [float(r["balanced_accuracy"]) for r in rows]
        recalls = [json.loads(r["per_class_recall"]) for r in rows]
        summary_rows.append({
            "method": method, "budget": budget, "n_runs": len(rows),
            "mean_bacc": round(float(np.mean(bacc)), 6),
            "sd_bacc": round(float(np.std(bacc, ddof=1)) if len(bacc) > 1 else 0.0, 6),
            "air_mean_recall": round(float(np.mean([r[0] for r in recalls])), 6),
            "A5_mean_recall": round(float(np.mean([r[5] for r in recalls])), 6),
            "A3_mean_recall": round(float(np.mean([r[3] for r in recalls])), 6),
            "mean_per_class_recall": json.dumps([round(float(np.mean([r[i] for r in recalls])), 6) for i in range(7)]),
        })
    write_csv(out / "m11_pds_summary.csv", summary_rows)

    inner_selected_rows = [{"outer_pack": k[0], "direction": k[1], **v} for k, v in sorted(inner_selected.items())]
    write_csv(out / "m11_inner_selected.csv", inner_selected_rows)
    checks = {
        "schema": "m11_pds_v1",
        "outer_pack_excluded_from_mapping": True,
        "mapping_training_uses_only_other_packs": True,
        "target_labels_used_for_mapping": False,
        "target_pack_pairs_used_for_mapping": False,
        "target_labels_used_for_classifier": False,
        "evaluation_features_used_for_mapping": False,
        "hyperparameters_selected_only_inner_three_packs": True,
        "pair_selection_label_free": True,
        "draws": DRAWS, "budgets": list(BUDGETS), "max_pairs_per_pack": MAX_PAIRS_PER_PACK,
        "windows_grid": list(WINDOW_GRID), "ridge_grid": list(RIDGE_GRID),
        "reconstruction_metric": "MAE/RMSE on inner held-out training Pack; no outer Pack",
        "negative_control": "budget 20, correspondence shuffled within each training Pack, 3 draws",
        "primary_channels": ["R1", "R2"],
        "primary_features": "M10 compact features recomputed with R11/R12 masks cleared",
        "production_changed": False,
    }
    (out / "m11_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "schema": "m11_pds_v1",
        "protocol": "cross-Pack PDS calibration transfer; NOT strict zero-shot",
        "raw_phase_sources": {f"{p}_{s}": str(phase_paths[(p, s)]) for p in PACKS for s in SENSORS},
        "feature_ablation": "existing M10 all-channel features; fixed shrinkage LDA; same splits/IDs",
        "pds_input": "phase-wise logR curves (pre/analyte/post) x cooling/heating x R1/R2; local ridge window maps target->source; post residual not clean baseline",
        "contrast_ablation": "full pool; delta_analyte only and delta_analyte+delta_post; pre target retained; R1/R2",
        "budget_draws": {"budgets": list(BUDGETS), "draws": DRAWS, "max_pairs_per_pack": MAX_PAIRS_PER_PACK},
        "inner_selected": {f"{k[0]}|{k[1]}": v for k, v in inner_selected.items()},
        "m10_baseline": "M10 LDA no mapping on R1/R2-only features, same eval IDs",
        "m0_reference": "existing full-cohort strict M0 MLP, same eval IDs (mean 0.2581)",
        "references": {"M0_full_mean": 0.2581, "M10_LDA_R1R2_mean": round(float(np.mean([float(r["balanced_accuracy"]) for r in m10_baseline_rows])), 6)},
        "production_changed": False,
    }
    (out / "m11_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "pds_rows": len(pds_rows), "ablation_rows": len(ablation_same) + len(ablation_cross)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

