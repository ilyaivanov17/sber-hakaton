"""M11 Piecewise Direct Standardization (PDS) helpers (research only; torch-only).

PDS maps target-sensor temperature curves into the source-sensor curve space
using local ridge regressions over neighbouring temperature coordinates. Fits
receive paired curves from *other* Packs only; the caller enforces leave-one-
Pack-out and budget/draw selection. No labels are accepted by any PDS fit or
transform function.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class PDSConfig:
    window: int = 5
    ridge: float = 1.0
    min_samples: int = 5

    def __post_init__(self) -> None:
        if self.window < 1 or self.window % 2 == 0:
            raise ValueError("window must be a positive odd integer.")
        if self.ridge <= 0:
            raise ValueError("ridge must be positive.")
        if self.min_samples < 2:
            raise ValueError("min_samples must be >= 2.")


def select_pair_blocks(
    pair_ids: Sequence[str],
    pair_keys: Sequence[str],
    *,
    per_pack: int = 20,
    draws: int = 3,
    seed: int = 20261222,
) -> list[tuple[str, ...]]:
    """Select deterministic, label-free, disjoint pair blocks for one Pack.

    Pair keys are measurement timestamps only (no labels/features). Draws are
    disjoint blocks of ``per_pack`` pairs; budgets 2/5/10/20 are prefixes.
    """
    if len(pair_ids) != len(pair_keys):
        raise ValueError("pair_ids and pair_keys must have equal length.")
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("pair_ids must be unique.")
    if per_pack <= 0 or draws <= 0:
        raise ValueError("per_pack and draws must be positive.")
    if len(pair_ids) < per_pack * draws:
        raise ValueError(
            f"Need at least {per_pack * draws} pairs for {draws} disjoint draws; have {len(pair_ids)}."
        )
    keyed = [
        (hashlib.sha256(f"m11|{key}".encode("utf-8")).hexdigest(), pair_id)
        for pair_id, key in zip(pair_ids, pair_keys)
    ]
    keyed.sort(key=lambda item: (item[0], item[1]))
    rng = random.Random(int(seed))
    rng.shuffle(keyed)
    ordered = [pair_id for _, pair_id in keyed]
    return [
        tuple(ordered[draw * per_pack : (draw + 1) * per_pack])
        for draw in range(draws)
    ]


def shuffled_correspondences(
    target_curves: torch.Tensor,
    target_masks: torch.Tensor,
    source_curves: torch.Tensor,
    source_masks: torch.Tensor,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Negative control: permute source/target pair correspondence within a Pack."""
    n = int(target_curves.shape[0])
    if source_curves.shape[0] != n:
        raise ValueError("source/target pair counts must match.")
    generator = torch.Generator().manual_seed(int(seed))
    permutation = torch.randperm(n, generator=generator)
    return target_curves, target_masks, source_curves.index_select(0, permutation), source_masks.index_select(0, permutation)


def validate_outer_exclusion(outer_pack: str, training_packs: Sequence[str]) -> None:
    """Fail closed if the held-out Pack is present in mapping-training Packs."""
    if outer_pack in set(training_packs):
        raise ValueError(f"Held-out Pack {outer_pack!r} must not be used for mapping fit.")
    if not training_packs:
        raise ValueError("At least one other Pack is required for mapping fit.")


def _window_indices(j: int, window: int, length: int = 100) -> list[int]:
    half = window // 2
    return list(range(max(0, j - half), min(length - 1, j + half) + 1))


def fit_pds(
    target_curves: torch.Tensor,
    target_masks: torch.Tensor,
    source_curves: torch.Tensor,
    source_masks: torch.Tensor,
    *,
    config: PDSConfig,
) -> dict:
    """Fit local ridge maps target curve windows -> source curve at each j.

    target_curves/source_curves: [N, G, T] logR; masks same shape bool.
    For each output coordinate j, fit on paired rows where source at j is valid;
    missing target window cells are mean-imputed from the training column means.
    Boundaries use truncated windows. Groups are mapped independently.
    """
    if target_curves.ndim != 3 or target_curves.shape != target_masks.shape:
        raise ValueError("target_curves/masks must be [N,G,T].")
    if source_curves.shape != target_curves.shape or source_masks.shape != source_curves.shape:
        raise ValueError("source/target shapes must match.")
    n, groups, length = target_curves.shape
    state: dict = {"config": config, "groups": [], "window": config.window, "length": length}
    for g in range(groups):
        group_state = []
        for j in range(length):
            indices = _window_indices(j, config.window, length)
            target_j = target_curves[:, g, j]
            target_j_valid = target_masks[:, g, j] & target_j.isfinite()
            source_j = source_curves[:, g, j]
            source_j_valid = source_masks[:, g, j] & source_j.isfinite()
            usable = target_j_valid & source_j_valid
            if int(usable.sum().item()) < config.min_samples:
                source_valid_values = source_j[source_j_valid]
                fallback_mean = (
                    source_valid_values.mean() if source_valid_values.numel() else target_j[target_j_valid].mean()
                )
                group_state.append({
                    "window_indices": indices,
                    "fallback": True,
                    "source_mean": float(fallback_mean) if fallback_mean.isfinite() else 0.0,
                    "coef": None, "mean": None, "std": None,
                })
                continue
            rows = torch.where(usable)[0]
            raw_x = target_curves[rows][:, g, :][:, indices]
            raw_masks = target_masks[rows][:, g, :][:, indices] & raw_x.isfinite()
            col_mean = torch.zeros(len(indices), dtype=target_curves.dtype)
            for c in range(len(indices)):
                valid_c = raw_x[:, c][raw_masks[:, c]]
                col_mean[c] = valid_c.mean() if valid_c.numel() else 0.0
            x = torch.where(raw_masks, raw_x, col_mean.unsqueeze(0))
            y = source_j[rows]
            x_mean = x.mean(dim=0)
            x_std = x.std(dim=0, unbiased=False)
            x_std = torch.where(x_std < 1e-6, torch.ones_like(x_std), x_std)
            x_norm = (x - x_mean) / x_std
            design = torch.cat((torch.ones((x_norm.shape[0], 1), dtype=x.dtype), x_norm), dim=1)
            penalty = torch.eye(design.shape[1], dtype=x.dtype) * float(config.ridge)
            penalty[0, 0] = 0.0
            lhs = design.T @ design + penalty
            rhs = design.T @ y
            try:
                coef = torch.linalg.solve(lhs, rhs)
            except RuntimeError:
                coef = torch.linalg.lstsq(lhs, rhs.unsqueeze(1)).solution.squeeze(1)
            group_state.append({
                "window_indices": indices,
                "fallback": False,
                "source_mean": float(y.mean()),
                "coef": coef.detach().cpu(),
                "mean": x_mean.detach().cpu(),
                "std": x_std.detach().cpu(),
            })
        state["groups"].append(group_state)
    return state


@torch.no_grad()
def transform_pds(
    target_curves: torch.Tensor,
    target_masks: torch.Tensor,
    state: dict,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Transform target curves into source space; returns curves, masks, diagnostics."""
    n, groups, length = target_curves.shape
    if groups != len(state["groups"]) or length != state["length"]:
        raise ValueError("state does not match target curve shape.")
    transformed = torch.zeros_like(target_curves)
    transformed_masks = torch.zeros_like(target_masks, dtype=torch.bool)
    fallback_cells = 0
    evaluated_cells = 0
    for g in range(groups):
        for j in range(length):
            item = state["groups"][g][j]
            valid = target_masks[:, g, j] & target_curves[:, g, j].isfinite()
            count = int(valid.sum().item())
            evaluated_cells += count
            if count == 0:
                continue
            if item["fallback"]:
                transformed[valid, g, j] = float(item["source_mean"])
                transformed_masks[valid, g, j] = True
                fallback_cells += count
                continue
            rows = torch.where(valid)[0]
            indices = item["window_indices"]
            raw_x = target_curves[rows][:, g, :][:, indices]
            raw_masks = target_masks[rows][:, g, :][:, indices] & raw_x.isfinite()
            mean = item["mean"].to(raw_x.dtype)
            x = torch.where(raw_masks, raw_x, mean.unsqueeze(0))
            x_norm = (x - mean) / item["std"].to(raw_x.dtype)
            design = torch.cat((torch.ones((x_norm.shape[0], 1), dtype=x.dtype), x_norm), dim=1)
            values = design @ item["coef"].to(x.dtype)
            transformed[rows, g, j] = values
            transformed_masks[rows, g, j] = True
    diagnostics = {
        "fallback_cells": fallback_cells,
        "evaluated_cells": evaluated_cells,
        "fallback_fraction": fallback_cells / evaluated_cells if evaluated_cells else 0.0,
    }
    return transformed, transformed_masks, diagnostics


@torch.no_grad()
def reconstruction_metrics(
    predicted_curves: torch.Tensor,
    predicted_masks: torch.Tensor,
    true_source_curves: torch.Tensor,
    true_source_masks: torch.Tensor,
) -> dict:
    """MAE/RMSE on common valid cells of predicted vs true source curves."""
    valid = predicted_masks & true_source_masks & predicted_curves.isfinite() & true_source_curves.isfinite()
    count = int(valid.sum().item())
    if count == 0:
        return {"n": 0, "mae": 0.0, "rmse": 0.0}
    error = predicted_curves[valid] - true_source_curves[valid]
    return {
        "n": count,
        "mae": float(error.abs().mean()),
        "rmse": float(torch.sqrt((error ** 2).mean())),
    }


__all__ = [
    "PDSConfig",
    "fit_pds",
    "reconstruction_metrics",
    "select_pair_blocks",
    "shuffled_correspondences",
    "transform_pds",
    "validate_outer_exclusion",
]
