"""Fold-local Source-DG feature selection for the M22-family input.

This module is the torch-native, mask-aware implementation of the W0099 FSEL
score. It selects individual MOX signal cells (34 signal rows x 100 grid
positions); the 14 humidity features and support-mask rows are never selected.

The score is deliberately train-only: callers must pass source-sensor rows with
labels and opposite-sensor rows WITHOUT labels. No Target data path exists here.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from src.torch_native.contracts import (
    CLASS_COUNT,
    COOLING_SIGNAL_ROWS,
    HEATING_SIGNAL_ROWS,
    validate_feature_batch,
    validate_feature_mask_batch,
)

GRID_POSITIONS = 100
SIGNAL_ROW_SPECS: tuple[tuple[int, int, int], ...] = (
    tuple((row, 0, row) for row in COOLING_SIGNAL_ROWS)
    + tuple((row, 1, row - 18) for row in HEATING_SIGNAL_ROWS)
)
SIGNAL_CELL_COUNT = len(SIGNAL_ROW_SPECS) * GRID_POSITIONS
_SCORE_EPS = 1e-8


def _validate_fsel_inputs(
    x_source: torch.Tensor,
    mask_source: torch.Tensor,
    y_source: torch.Tensor,
    x_opposite: torch.Tensor,
    mask_opposite: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    validate_feature_batch(x_source)
    validate_feature_batch(x_opposite)
    if mask_source.dtype != torch.bool:
        mask_source = mask_source.to(torch.bool)
    if mask_opposite.dtype != torch.bool:
        mask_opposite = mask_opposite.to(torch.bool)
    validate_feature_mask_batch(mask_source, features=x_source)
    validate_feature_mask_batch(mask_opposite, features=x_opposite)
    if y_source.ndim != 1 or y_source.shape[0] != x_source.shape[0]:
        raise ValueError("y_source must be one-dimensional and match source rows")
    if y_source.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("y_source must use an integer dtype")
    y = y_source.to(device="cpu", dtype=torch.long)
    if bool(((y < 0) | (y >= CLASS_COUNT)).any().item()):
        raise ValueError("y_source must contain canonical indices 0..6")
    if set(y.unique().tolist()) != set(range(CLASS_COUNT)):
        raise ValueError("FSEL requires all seven classes in labeled source-train rows")
    if x_source.device != x_opposite.device or x_source.device != mask_source.device:
        raise ValueError("source/opposite tensors and masks must share a device")
    if mask_opposite.shape[0] != x_opposite.shape[0]:
        raise ValueError("opposite mask row count must match opposite features")
    return x_source, mask_source, mask_opposite, x_opposite, y


def _safe_mean_var(
    values: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-grid-position mean/variance over valid rows; counts remain explicit."""
    count = valid.sum(dim=0).to(torch.float64)
    safe_count = count.clamp(min=1.0)
    mean = (values * valid).sum(dim=0) / safe_count
    variance = (((values - mean) ** 2) * valid).sum(dim=0) / safe_count
    return count, mean, variance


@torch.no_grad()
def compute_fsel_scores(
    x_source: torch.Tensor,
    mask_source: torch.Tensor,
    y_source: torch.Tensor,
    x_opposite: torch.Tensor,
    mask_opposite: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute W0099 FSEL scores for the 3,400 MOX signal cells.

    Args:
        x_source/mask_source: labeled source-sensor train rows, x [N,36,100] and
            mask [N,2,17,100].
        y_source: canonical seven-class indices for x_source.
        x_opposite/mask_opposite: unlabeled opposite-sensor train rows. No labels
            are accepted here by design.

    Returns:
        scores: float64 tensor [3400] with -inf for ineligible cells.
        eligible: bool tensor [3400].
    """
    x_s, m_s, m_o, x_o, y = _validate_fsel_inputs(
        x_source, mask_source, y_source, x_opposite, mask_opposite
    )
    scores = torch.full((SIGNAL_CELL_COUNT,), float("-inf"), dtype=torch.float64)
    eligible = torch.zeros(SIGNAL_CELL_COUNT, dtype=torch.bool)
    class_rows = [(y == class_id) for class_id in range(CLASS_COUNT)]

    for row_position, (row, direction, channel) in enumerate(SIGNAL_ROW_SPECS):
        values_s = x_s[:, row, :].to(torch.float64)
        values_o = x_o[:, row, :].to(torch.float64)
        valid_s = m_s[:, direction, channel, :].to(torch.bool)
        valid_o = m_o[:, direction, channel, :].to(torch.bool)

        counts = []
        means = []
        variances = []
        for class_mask in class_rows:
            class_valid = valid_s & class_mask.unsqueeze(1)
            n_c, mean_c, var_c = _safe_mean_var(values_s, class_valid)
            counts.append(n_c)
            means.append(mean_c)
            variances.append(var_c)
        counts_t = torch.stack(counts, dim=0)  # [7,100]
        means_t = torch.stack(means, dim=0)
        variances_t = torch.stack(variances, dim=0)

        n_total = counts_t.sum(dim=0)
        mean_all = (counts_t * means_t).sum(dim=0) / n_total.clamp(min=1.0)
        between = (counts_t * (means_t - mean_all.unsqueeze(0)) ** 2).sum(dim=0)
        within = ((counts_t - 1.0).clamp(min=0.0) * variances_t).sum(dim=0)
        denom_df = (n_total - float(CLASS_COUNT)).clamp(min=1.0)
        pooled_within = within / denom_df
        f_ratio = between / pooled_within.clamp(min=_SCORE_EPS)

        n_s, mean_s, var_s = _safe_mean_var(values_s, valid_s)
        n_o, mean_o, var_o = _safe_mean_var(values_o, valid_o)
        shift = (mean_s - mean_o).abs() / torch.sqrt(
            (var_s + var_o) / 2.0 + _SCORE_EPS
        )
        cell_scores = f_ratio / (1.0 + shift**2)
        cell_eligible = (
            (counts_t >= 2.0).all(dim=0)
            & (n_total >= 10.0)
            & (n_s >= 10.0)
            & (n_o >= 10.0)
            & (pooled_within > _SCORE_EPS)
            & torch.isfinite(cell_scores)
        )
        start = row_position * GRID_POSITIONS
        stop = start + GRID_POSITIONS
        scores[start:stop] = torch.where(
            cell_eligible, cell_scores, torch.full_like(cell_scores, float("-inf"))
        )
        eligible[start:stop] = cell_eligible

    return scores, eligible


def select_fsel_indices(
    scores: torch.Tensor, eligible: torch.Tensor, k: int
) -> torch.Tensor:
    """Select the top-k eligible cells; ties break by lower flat index."""
    if scores.ndim != 1 or scores.shape[0] != SIGNAL_CELL_COUNT:
        raise ValueError("scores must have shape [3400]")
    if eligible.shape != scores.shape or eligible.dtype != torch.bool:
        raise ValueError("eligible must be bool with the same shape as scores")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    eligible_count = int(eligible.sum().item())
    if k > eligible_count:
        raise ValueError(
            f"not enough eligible FSEL cells: requested {k}, available {eligible_count}"
        )
    if not bool(torch.isfinite(scores[eligible]).all().item()):
        raise FloatingPointError("eligible FSEL scores must be finite")
    masked = torch.where(
        eligible, scores, torch.full_like(scores, float("-inf"))
    )
    # Stable descending sort keeps the lower flat index first on equal scores.
    order = torch.argsort(masked, descending=True, stable=True)
    return order[:k].to(torch.long).sort().values


def selection_support_grid(selected_indices: torch.Tensor) -> torch.Tensor:
    """Map flat selected cell indices to a [2,17,100] support mask."""
    if selected_indices.ndim != 1:
        raise ValueError("selected_indices must be one-dimensional")
    grid = torch.zeros((2, 17, GRID_POSITIONS), dtype=torch.bool)
    seen = set()
    for raw_index in selected_indices.tolist():
        index = int(raw_index)
        if index < 0 or index >= SIGNAL_CELL_COUNT:
            raise ValueError(f"selected cell index out of range: {index}")
        if index in seen:
            raise ValueError(f"duplicate selected cell index: {index}")
        seen.add(index)
        row_position, grid_position = divmod(index, GRID_POSITIONS)
        _, direction, channel = SIGNAL_ROW_SPECS[row_position]
        grid[direction, channel, grid_position] = True
    if len(seen) != int(selected_indices.numel()):
        raise ValueError("selected_indices contains a duplicate")
    return grid


def apply_selection_support(
    mask: torch.Tensor, selected_indices: torch.Tensor
) -> torch.Tensor:
    """Return a mask restricted to selected signal cells; humidity is outside."""
    if mask.ndim != 4 or mask.shape[1:] != (2, 17, GRID_POSITIONS):
        raise ValueError("mask must have shape [N,2,17,100]")
    grid = selection_support_grid(selected_indices).to(device=mask.device)
    return mask.to(torch.bool) & grid.unsqueeze(0)


def apply_selection(
    features: torch.Tensor, mask: torch.Tensor, selected_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return features and support mask restricted to selected signal cells.

    M22's mask contract requires masked-out signal values to be zero sentinels,
    so this helper zeroes unselected signal rows in addition to masking them.
    It never modifies the two shared-mask rows or the humidity branch.
    """
    validate_feature_batch(features)
    restricted_mask = apply_selection_support(mask, selected_indices)
    grid = selection_support_grid(selected_indices).to(device=features.device)
    restricted = features.clone()
    for row, direction, channel in SIGNAL_ROW_SPECS:
        restricted[:, row, :] = torch.where(
            grid[direction, channel, :].unsqueeze(0),
            restricted[:, row, :],
            torch.zeros_like(restricted[:, row, :]),
        )
    return restricted, restricted_mask


def cell_positions(selected_indices: torch.Tensor) -> list[dict[str, int]]:
    """Human-readable selected cells for provenance output."""
    out: list[dict[str, int]] = []
    for raw_index in selected_indices.tolist():
        index = int(raw_index)
        row_position, grid_position = divmod(index, GRID_POSITIONS)
        row, direction, channel = SIGNAL_ROW_SPECS[row_position]
        out.append(
            {
                "flat_index": index,
                "feature_row": row,
                "direction": direction,
                "channel": channel + 1,
                "grid_position": grid_position,
            }
        )
    return out


def k_grid_for_universe(universe_size: int = SIGNAL_CELL_COUNT) -> tuple[int, int, int]:
    """Protocol grid: 10%, 20%, 40% of the 3,400 signal-cell universe."""
    if universe_size <= 0:
        raise ValueError("universe_size must be positive")
    values = tuple(int(round(universe_size * fraction)) for fraction in (0.10, 0.20, 0.40))
    if len(set(values)) != 3 or any(value <= 0 for value in values):
        raise ValueError("universe is too small for the W0099 k grid")
    return values  # type: ignore[return-value]
