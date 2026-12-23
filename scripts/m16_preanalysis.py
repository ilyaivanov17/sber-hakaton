#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M16 pre-analysis: batch pair feasibility and M13 source embedding geometry."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.torch_native.contracts import CLASS_NAMES, CLASS_COUNT, COOLING_SIGNAL_ROWS, HEATING_SIGNAL_ROWS  # noqa: E402
from src.torch_native.model import MLPClassifier  # noqa: E402

OUT = ROOT / "artifacts/m16_hard_pair_margin_transfer_20261223"
M13 = ROOT / "artifacts/m13_multipack_source_training_20261222"
PAIRS = [("Analyte_2", "Analyte_4"), ("Analyte_2", "Analyte_5"), ("Analyte_4", "Analyte_5"), ("Analyte_5", "Analyte_6"), ("Analyte_4", "Analyte_6")]
SEEDS = (42, 43, 44)
DIRECTIONS = ("A_to_B", "B_to_A")
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
BATCH = 128
EPOCHS = 30


def now():
    return datetime.now(timezone.utc).isoformat()


def m13_module():
    spec = importlib.util.spec_from_file_location("m13_pre", ROOT / "scripts/run_m13_multipack_source_training.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def write_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(p, rows):
    if not rows:
        p.write_text("", encoding="utf-8"); return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def masked_input(features, mask):
    mf = mask.to(dtype=features.dtype); masked = features.clone()
    for d, rows in ((0, COOLING_SIGNAL_ROWS), (1, HEATING_SIGNAL_ROWS)):
        rr = list(rows); masked[:, rr, :] = features[:, rr, :] * mf[:, d]
    return torch.cat((masked.flatten(start_dim=1), mf.flatten(start_dim=1)), dim=1)


def load_m13_embedding(ckpt_path, x, mask):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = MLPClassifier(dropout=0.2, use_feature_mask=True)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    ns = ckpt["normalizer_state"]
    from src.torch_native.normalization import NormalizerState, apply_normalizer
    norm = NormalizerState(means=ns["means"], scales=ns["scales"], valid_counts=ns["valid_counts"])
    with torch.inference_mode():
        xn = apply_normalizer(x, norm, feature_mask=mask)
        inp = masked_input(xn, mask)
        h = model.network[0](inp)
        for layer in model.network[1:7]:
            h = layer(h)
    return h


def centroid_stats(z, labels, classes=CLASS_NAMES):
    z = torch.nn.functional.normalize(z, dim=1, eps=1e-8)
    centroids = {}
    for c in classes:
        idx = [i for i, l in enumerate(labels) if l == c]
        if idx:
            cen = z[idx].mean(dim=0); centroids[c] = torch.nn.functional.normalize(cen, dim=0, eps=1e-8)
    return z, centroids


def main():
    started = time.perf_counter()
    (OUT / "preanalysis").mkdir(parents=True, exist_ok=True)
    m13 = m13_module()
    batches, exclusions, protocol = m13.load_pooled_source()
    pooled = {}
    for direction in DIRECTIONS:
        sensor = direction.split("_")[0]
        items = [batches[(p, sensor)] for p in PACKS if (p, sensor) in batches]
        pooled[direction] = m13.stack_batches(items)
    # ---------- Batch feasibility (actual M13 target-training setup: 30 epochs, seeds, no balanced sampler) ----------
    feasibility = {"created_at_utc": now(), "batch_size": BATCH, "epochs": EPOCHS, "seeds": list(SEEDS), "pairs": [f"{a}-{b}" for a, b in PAIRS], "directions": {}}
    pair_rows = []
    for direction in DIRECTIONS:
        data = pooled[direction]; labels = [int(v) for v in data["labels"].tolist()]
        counts_by_epoch = {}
        pair_counts = {f"{a}-{b}": {"both_present": 0, "two_each": 0} for a, b in PAIRS}
        batch_presence = Counter(); pair_usable_hist = Counter(); class_count_min = {}; active_batches = 0; total_batches = 0; pair_slots = 0; usable_slots = 0
        for seed in SEEDS:
            gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
            for epoch in range(EPOCHS):
                order = torch.randperm(len(labels), generator=gen)
                for start in range(0, len(labels), BATCH):
                    idx = order[start:start + BATCH].tolist(); cnt = Counter(labels[i] for i in idx)
                    total_batches += 1
                    presence = tuple(1 if cnt[CLASS_NAMES.index(c)] > 0 else 0 for c in sum(([a, b] for a, b in PAIRS), []))
                    # active pair count and per-pair presence
                    active = 0; present_pair = []
                    for a, b in PAIRS:
                        ca = CLASS_NAMES.index(a); cb = CLASS_NAMES.index(b)
                        if cnt[ca] > 0 and cnt[cb] > 0:
                            active += 1; present_pair.append(f"{a}-{b}")
                            pair_counts[f"{a}-{b}"]["both_present"] += 1
                            if cnt[ca] >= 2 and cnt[cb] >= 2:
                                pair_counts[f"{a}-{b}"]["two_each"] += 1
                    if active:
                        active_batches += 1
                    pair_usable_hist[active] += 1
                    for c in CLASS_NAMES:
                        class_count_min.setdefault(c, []).append(cnt[CLASS_NAMES.index(c)])
        n_batches = total_batches
        dir_rows = {"n_batches": n_batches, "active_batches": active_batches, "active_batch_fraction": round(active_batches / n_batches, 6), "mean_active_pairs_per_batch": round(sum(k * v for k, v in pair_usable_hist.items()) / n_batches, 6), "active_pair_count_distribution": {str(k): v for k, v in sorted(pair_usable_hist.items())}, "pair_coverage": {p: {"both_present_batches": pair_counts[p]["both_present"], "both_present_fraction": round(pair_counts[p]["both_present"] / n_batches, 6), "two_each_batches": pair_counts[p]["two_each"], "two_each_fraction": round(pair_counts[p]["two_each"] / n_batches, 6)} for p in pair_counts}, "class_count_per_batch": {c: {"min": min(v), "p10": sorted(v)[int(0.1 * (len(v) - 1))], "median": sorted(v)[len(v) // 2], "p90": sorted(v)[int(0.9 * (len(v) - 1))], "max": max(v), "mean": round(sum(v) / len(v), 3)} for c, v in class_count_min.items()}}
        feasibility["directions"][direction] = dir_rows
        for p in pair_counts:
            pair_rows.append({"direction": direction, "pair": p, **dir_rows["pair_coverage"][p], "n_batches": n_batches})
        for c, v in dir_rows["class_count_per_batch"].items():
            pass
    write_json(OUT / "preanalysis/batch_feasibility.json", feasibility)
    write_csv(OUT / "preanalysis/minibatch_pair_coverage.csv", pair_rows)
    # ---------- M13 source embedding geometry ----------
    geometry_rows = []; pair_geom_rows = []; context_rows = []
    for direction in DIRECTIONS:
        data = pooled[direction]; z = data["features"]; mask = data["masks"]
        labels = [label.split("::")[-1] for label in data["canonical_labels"]]
        sample_ids = data["sample_ids"]
        packs = [sid.split("__")[0] for sid in sample_ids]
        for seed in SEEDS:
            ckpt = M13 / f"checkpoints/M13_{direction}_seed{seed}.pt"
            emb = load_m13_embedding(ckpt, z, mask)
            zz, centroids = centroid_stats(emb, labels)
            # within-class distance: mean distance of normalized samples to own normalized centroid
            within = {}
            for c in CLASS_NAMES:
                idx = [i for i, l in enumerate(labels) if l == c]
                if idx and c in centroids:
                    within[c] = float((zz[idx] - centroids[c].unsqueeze(0)).norm(dim=1).mean().item())
            pair_geom = {}
            for a, b in PAIRS:
                if a in centroids and b in centroids:
                    d = float((centroids[a] - centroids[b]).norm().item())
                    pair_geom[f"{a}-{b}"] = d
                    pair_geom_rows.append({"direction": direction, "seed": seed, "scope": "overall", "pair": f"{a}-{b}", "normalized_centroid_distance": round(d, 6)})
            # per-Pack geometry
            for pack in PACKS:
                sel = [i for i, p in enumerate(packs) if p == pack]
                if not sel:
                    continue
                lab = [labels[i] for i in sel]; zz_p, cen_p = centroid_stats(emb[sel], lab)
                for a, b in PAIRS:
                    if a in cen_p and b in cen_p:
                        pair_geom_rows.append({"direction": direction, "seed": seed, "scope": pack, "pair": f"{a}-{b}", "normalized_centroid_distance": round(float((cen_p[a] - cen_p[b]).norm().item()), 6)})
                # per-Pack nearest confusing class for each problem class
                for c in ("Analyte_2", "Analyte_4", "Analyte_5", "Analyte_6"):
                    if c in cen_p:
                        ds = sorted((float((cen_p[c] - cen_p[o]).norm().item()), o) for o in cen_p if o != c)
                        if ds:
                            geometry_rows.append({"direction": direction, "seed": seed, "scope": pack, "class": c, "within_class_distance": round(within.get(c, float("nan")), 6) if pack == "Pack_1" else None, "nearest_other_class": ds[0][1], "nearest_other_distance": round(ds[0][0], 6)})
            # overall nearest confusing class + distance distribution
            for c in ("Analyte_2", "Analyte_4", "Analyte_5", "Analyte_6"):
                if c in centroids:
                    ds = sorted((float((centroids[c] - centroids[o]).norm().item()), o) for o in centroids if o != c)
                    geometry_rows.append({"direction": direction, "seed": seed, "scope": "overall", "class": c, "within_class_distance": round(within.get(c, float("nan")), 6), "nearest_other_class": ds[0][1], "nearest_other_distance": round(ds[0][0], 6)})
            # sample-level for problem classes: distance to own centroid vs nearest other centroid, per Pack
            for pack in PACKS:
                sel = [i for i, p in enumerate(packs) if p == pack]
                if not sel:
                    continue
                lab = [labels[i] for i in sel]
                ds_own = []; ds_other = []
                for j, i in enumerate(sel):
                    if labels[i] not in ("Analyte_2", "Analyte_4", "Analyte_5", "Analyte_6"):
                        continue
                    own = float((zz[i] - centroids[labels[i]]).norm().item())
                    other = min(float((zz[i] - centroids[o]).norm().item()) for o in centroids if o != labels[i])
                    ds_own.append(own); ds_other.append(other)
                context_rows.append({"direction": direction, "seed": seed, "pack": pack, "n_problem_samples": len(ds_own), "mean_own_distance": round(sum(ds_own) / len(ds_own), 6) if ds_own else None, "mean_nearest_other_distance": round(sum(ds_other) / len(ds_other), 6) if ds_other else None, "own_closer_fraction": round(sum(1 for a, b in zip(ds_own, ds_other) if a < b) / len(ds_own), 6) if ds_own else None})
    write_csv(OUT / "preanalysis/source_embedding_pair_distances.csv", pair_geom_rows)
    write_csv(OUT / "preanalysis/source_embedding_geometry.csv", geometry_rows)
    write_csv(OUT / "preanalysis/source_embedding_context_summary.csv", context_rows)
    # Summary: pair distance quantiles and rank difficulty.
    by_pair = defaultdict(list)
    for r in pair_geom_rows:
        if r["scope"] == "overall":
            by_pair[r["pair"]].append(r["normalized_centroid_distance"])
    def qs(v):
        v = sorted(v); n = len(v)
        return {"n": n, "min": round(v[0], 6), "p10": round(v[int(0.1 * (n - 1))], 6), "p50": round(v[n // 2], 6), "p90": round(v[int(0.9 * (n - 1))], 6), "max": round(v[-1], 6), "mean": round(sum(v) / n, 6)}
    pair_summary = {p: qs(v) for p, v in by_pair.items()}
    # Rank each pair among 21 class pairs per context; hard pair quantiles.
    ranks = defaultdict(list)
    for direction in DIRECTIONS:
        for seed in SEEDS:
            rows = [r for r in pair_geom_rows if r["direction"] == direction and r["seed"] == seed and r["scope"] == "overall"]
            # Need all 21 pairs; current only five. Recompute all pair distances from centroids? Use geometry rows only had five; derive ranks impossible without all. Mark based on five pairs mutual ordering.
            vals = sorted((r["normalized_centroid_distance"], r["pair"]) for r in rows)
            for rank, (d, p) in enumerate(vals, 1):
                ranks[p].append(rank)
    summary = {"created_at_utc": now(), "runtime_seconds": round(time.perf_counter() - started, 3), "pair_distance_quantiles_overall": pair_summary, "pair_rank_within_five": {p: {"mean_rank": round(sum(v) / len(v), 3), "min": min(v), "max": max(v)} for p, v in ranks.items()}, "margin_decision": {"default_margin": 0.5, "note": "margin=0.5 fixed a priori; source centroid distances are inspected before training; any change requires source-only justification recorded before target evaluation"}, "feasibility": feasibility}
    write_json(OUT / "preanalysis/preanalysis_summary.json", summary)
    write_json(OUT / "m16_progress.jsonl", {"stage": "preanalysis", "timestamp": now(), "status": "completed", "artifacts": ["preanalysis/batch_feasibility.json", "preanalysis/minibatch_pair_coverage.csv", "preanalysis/source_embedding_pair_distances.csv", "preanalysis/source_embedding_geometry.csv", "preanalysis/source_embedding_context_summary.csv", "preanalysis/preanalysis_summary.json"], "runtime_seconds": summary["runtime_seconds"]})
    print(json.dumps({"runtime": summary["runtime_seconds"], "pair_distance_quantiles": pair_summary, "feasibility": {d: {k: feasibility["directions"][d][k] for k in ("n_batches", "active_batch_fraction", "mean_active_pairs_per_batch")} for d in DIRECTIONS}, "pair_coverage": {d: feasibility["directions"][d]["pair_coverage"] for d in DIRECTIONS}}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
