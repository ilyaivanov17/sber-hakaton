"""M10 compact physics-aware differential features (research only; torch-only).

Uses raw phase curves retained by the M8 phase extraction:
phases = (pre-purge, analyte, post-purge) x (cooling, heating) x
active channels (R1, R2, R11, R12) x temperature grid.

Core physical coordinates:
  delta_analyte(T) = logR_analyte(T) - logR_pre(T)
  delta_post(T)    = logR_post(T)    - logR_pre(T)
Pre-purge is the reference; post-purge is treated as a residual/memory signal,
NOT as an equivalent clean baseline. Raw conductance is converted to logR
(=-log(G)); signs are learned from data, never assumed to be positive.

No per-temperature-point raw features are emitted: only compact, interpretable
amplitudes, integrals, shapes, temperature extrema/slopes, hysteresis and
channel interactions, plus validity/coverage masks.
"""
from __future__ import annotations

from collections import OrderedDict

import torch

PHASES = ("purge", "analyte", "air")
DIRECTIONS = ("cooling", "heating")
CHANNELS = ("R1", "R2", "R11", "R12")
T_MIN_C = 168.0
T_MAX_C = 395.0
GRID_POINTS = 100
ACTIVE_CHANNEL_COUNT = 4
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _value_stats(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = int(values.numel())
    if count == 0:
        zero = values.new_zeros(())
        return zero, zero, zero
    mean = values.mean()
    std = values.std(unbiased=False) if count > 1 else values.new_zeros(())
    return mean, std, values.abs().max()


def _delta_features(delta: torch.Tensor, temperature: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compact features of a signed delta(T) vector over its valid support."""
    valid = delta.isfinite()
    out = OrderedDict()
    count = int(valid.sum().item())
    zero = delta.new_zeros(())
    if count == 0:
        for name in (
            "mean", "std", "absmax", "area", "pos_area", "neg_area", "temp_absmax",
            "centroid", "width", "slope", "norm_mean", "norm_std", "halfmax_span",
        ):
            out[name] = zero
        return out
    d = delta[valid]
    t = temperature[valid]
    mean, std, absmax = _value_stats(d)
    dt = (T_MAX_C - T_MIN_C) / (GRID_POINTS - 1)
    area = d.sum() * dt
    pos_area = torch.clamp(d, min=0.0).sum() * dt
    neg_area = torch.clamp(d, max=0.0).sum() * dt
    weights = d.abs()
    weight_sum = weights.sum()
    if float(weight_sum) > 1e-12:
        centroid = (t * weights).sum() / weight_sum
        width = torch.sqrt(torch.clamp(((t - centroid) ** 2 * weights).sum() / weight_sum, min=0.0))
    else:
        centroid = zero
        width = zero
    if count > 1:
        t_mean = t.mean()
        denom = ((t - t_mean) ** 2).sum()
        slope = ((t - t_mean) * (d - mean)).sum() / denom if float(denom) > 1e-12 else zero
    else:
        slope = zero
    norm = d / (absmax + 1e-8)
    norm_mean = norm.mean()
    norm_std = norm.std(unbiased=False) if count > 1 else zero
    if float(absmax) > 1e-8:
        high = t[weights >= 0.5 * absmax]
        halfmax_span = high.max() - high.min() if high.numel() > 1 else zero
    else:
        halfmax_span = zero
    out.update({
        "mean": mean, "std": std, "absmax": absmax, "area": area,
        "pos_area": pos_area, "neg_area": neg_area,
        "temp_absmax": t[torch.argmax(weights)], "centroid": centroid, "width": width,
        "slope": slope, "norm_mean": norm_mean, "norm_std": norm_std,
        "halfmax_span": halfmax_span,
    })
    return out


def _log_resistance(curves: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Convert conductance [N,3,2,4,T] to logR; invalid cells become NaN."""
    positive = (curves > 0) & masks
    safe = torch.clamp(curves, min=1e-12)
    log_r = -torch.log(safe)
    return torch.where(positive, log_r, torch.full_like(log_r, float("nan")))


def extract_m10_features(
    phase_curves: torch.Tensor,
    phase_masks: torch.Tensor,
    *,
    temperature_grid: torch.Tensor | None = None,
    channels: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[torch.Tensor, tuple[str, ...], dict[str, tuple[int, ...]]]:
    """Extract compact physics features [N,D].

    phase_curves [N,3,2,4,100] conductance, phase_masks same shape bool.
    ``channels`` selects the channel subset to emit; default is all four
    (R1,R2,R11,R12). The R1/R2-only subset is used by M11 all-pack PDS.
    Returns features, feature_names, group_indices.
    """
    if phase_curves.ndim != 5 or phase_curves.shape[1:] != (3, 2, 4, GRID_POINTS):
        raise ValueError("phase_curves must have shape [N,3,2,4,100].")
    if phase_masks.shape != phase_curves.shape:
        raise ValueError("phase_masks must have the same shape as phase_curves.")
    if not channels or any(c not in (0, 1, 2, 3) for c in channels):
        raise ValueError("channels must be a non-empty subset of (0,1,2,3).")
    selected_channels = tuple(sorted(set(channels)))
    selected_names = tuple(CHANNELS[c] for c in selected_channels)
    selected_pairs = tuple((a, b) for a in selected_channels for b in selected_channels if a < b)
    if temperature_grid is None:
        temperature = torch.linspace(T_MIN_C, T_MAX_C, GRID_POINTS, dtype=phase_curves.dtype)
    else:
        temperature = temperature_grid.to(dtype=phase_curves.dtype)
        if temperature.shape != (GRID_POINTS,):
            raise ValueError("temperature_grid must have 100 points.")
    n = int(phase_curves.shape[0])
    log_r = _log_resistance(phase_curves.float(), phase_masks.bool())
    names: list[str] = []
    groups: list[str] = []
    for direction in DIRECTIONS:
        for channel_index, channel in zip(selected_channels, selected_names):
            prefix = f"{direction}_{channel}"
            for base in ("pre_mean", "analyte_mean", "post_mean"):
                names.append(f"{prefix}_{base}")
                groups.append("A_absolute_phase")
            for suffix in (
                "phase_delta_analyte", "common_cov_analyte", "delta_analyte_mean",
                "delta_analyte_std", "delta_analyte_absmax", "delta_analyte_area",
                "delta_analyte_pos_area", "delta_analyte_neg_area",
                "delta_analyte_temp_absmax", "delta_analyte_centroid",
                "delta_analyte_width", "delta_analyte_slope",
                "delta_analyte_norm_mean", "delta_analyte_norm_std",
                "delta_analyte_halfmax_span",
            ):
                names.append(f"{prefix}_{suffix}")
                groups.append("A_response_contrast" if not suffix.startswith("common") else "E_masks")
            for suffix in (
                "phase_delta_post", "common_cov_post", "delta_post_mean",
                "delta_post_std", "delta_post_absmax", "delta_post_area",
                "delta_post_pos_area", "delta_post_neg_area", "recovery_ratio",
                "delta_post_slope",
            ):
                names.append(f"{prefix}_{suffix}")
                groups.append("B_residual_response" if not suffix.startswith("common") else "E_masks")
    for channel in selected_names:
        for suffix in ("hysteresis_mean_abs", "hysteresis_mean_signed", "hysteresis_area_abs"):
            names.append(f"{channel}_{suffix}")
            groups.append("D_hysteresis")
    for left, right in selected_pairs:
        names.append(f"{CHANNELS[left]}_{CHANNELS[right]}_delta_analyte_diff")
        groups.append("E_channel_interactions")
    for left, right in selected_pairs:
        names.append(f"{CHANNELS[left]}_{CHANNELS[right]}_delta_post_diff")
        groups.append("E_channel_interactions")
    for name in (
        "support_pre_mean", "support_analyte_mean", "support_post_mean",
        "common_cov_analyte_mean", "common_cov_post_mean",
        "active_channels_analyte", "active_channels_post",
    ):
        names.append(name)
        groups.append("E_masks")
    group_indices: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_indices.setdefault(group, []).append(index)
    # Temperature features are embedded in A/B; expose explicit C_temperature_response
    # indices as the union of temperature-related columns for reporting/ablation.
    temp_indices = [i for i, name in enumerate(names) if any(
        token in name for token in ("_temp_absmax", "_centroid", "_width", "_slope", "_halfmax_span")
    )]
    group_indices["C_temperature_response"] = temp_indices
    group_slices = {key: tuple(value) for key, value in group_indices.items()}
    feature_rows: list[list[torch.Tensor]] = []
    for sample in range(n):
        row: list[torch.Tensor] = []
        phase_means: dict[tuple[str, str], torch.Tensor] = {}
        phase_deltas: dict[tuple[str, str], torch.Tensor] = {}
        delta_by_dir_channel: dict[tuple[str, str], torch.Tensor] = {}
        for direction_index, direction in enumerate(DIRECTIONS):
            for channel_index in selected_channels:
                channel = CHANNELS[channel_index]
                pre = log_r[sample, 0, direction_index, channel_index, :]
                analyte = log_r[sample, 1, direction_index, channel_index, :]
                post = log_r[sample, 2, direction_index, channel_index, :]
                pre_valid = pre.isfinite()
                analyte_valid = analyte.isfinite()
                post_valid = post.isfinite()
                pre_mean = pre[pre_valid].mean() if bool(pre_valid.any()) else pre.new_zeros(())
                analyte_mean = analyte[analyte_valid].mean() if bool(analyte_valid.any()) else analyte.new_zeros(())
                post_mean = post[post_valid].mean() if bool(post_valid.any()) else post.new_zeros(())
                phase_means[(direction, channel)] = pre_mean, analyte_mean, post_mean
                row.extend([pre_mean, analyte_mean, post_mean])
                common_am = pre_valid & analyte_valid
                common_ap = pre_valid & post_valid
                delta_am = torch.where(common_am, analyte - pre, torch.full_like(pre, float("nan")))
                delta_ap = torch.where(common_ap, post - pre, torch.full_like(pre, float("nan")))
                delta_by_dir_channel[(direction, channel)] = delta_am
                delta_am_stats = _delta_features(delta_am, temperature)
                delta_ap_stats = _delta_features(delta_ap, temperature)
                phase_delta_analyte = analyte_mean - pre_mean
                phase_delta_post = post_mean - pre_mean
                phase_deltas[(direction, channel)] = phase_delta_analyte
                row.extend([
                    phase_delta_analyte, common_am.float().mean(),
                    delta_am_stats["mean"], delta_am_stats["std"], delta_am_stats["absmax"],
                    delta_am_stats["area"], delta_am_stats["pos_area"], delta_am_stats["neg_area"],
                    delta_am_stats["temp_absmax"], delta_am_stats["centroid"],
                    delta_am_stats["width"], delta_am_stats["slope"],
                    delta_am_stats["norm_mean"], delta_am_stats["norm_std"],
                    delta_am_stats["halfmax_span"],
                ])
                recovery = phase_delta_post / phase_delta_analyte if float(phase_delta_analyte.abs()) > 1e-4 else post.new_zeros(())
                recovery = torch.clamp(recovery, -5.0, 5.0)
                row.extend([
                    phase_delta_post, common_ap.float().mean(),
                    delta_ap_stats["mean"], delta_ap_stats["std"], delta_ap_stats["absmax"],
                    delta_ap_stats["area"], delta_ap_stats["pos_area"], delta_ap_stats["neg_area"],
                    recovery, delta_ap_stats["slope"],
                ])
        for channel in selected_names:
            cool = delta_by_dir_channel[("cooling", channel)]
            heat = delta_by_dir_channel[("heating", channel)]
            common = cool.isfinite() & heat.isfinite()
            if bool(common.any()):
                diff = cool[common] - heat[common]
                row.extend([
                    diff.abs().mean(), diff.mean(), diff.abs().sum() * ((T_MAX_C - T_MIN_C) / (GRID_POINTS - 1)),
                ])
            else:
                row.extend([torch.zeros(()), torch.zeros(()), torch.zeros(())])
        for left, right in selected_pairs:
            for target in (phase_deltas,):
                left_values = [target[(direction, CHANNELS[left])] for direction in DIRECTIONS]
                right_values = [target[(direction, CHANNELS[right])] for direction in DIRECTIONS]
                left_mean = torch.stack(left_values).mean()
                right_mean = torch.stack(right_values).mean()
                row.append(left_mean - right_mean)
        for left, right in selected_pairs:
            left_post = torch.stack([phase_means[(direction, CHANNELS[left])][2] - phase_means[(direction, CHANNELS[left])][0] for direction in DIRECTIONS]).mean()
            right_post = torch.stack([phase_means[(direction, CHANNELS[right])][2] - phase_means[(direction, CHANNELS[right])][0] for direction in DIRECTIONS]).mean()
            row.append(left_post - right_post)
        channel_count = len(selected_channels)
        support_pre = sum(float(phase_masks[sample, 0, di, ci].float().mean()) for di in range(2) for ci in selected_channels) / (2.0 * channel_count)
        support_analyte = sum(float(phase_masks[sample, 1, di, ci].float().mean()) for di in range(2) for ci in selected_channels) / (2.0 * channel_count)
        support_post = sum(float(phase_masks[sample, 2, di, ci].float().mean()) for di in range(2) for ci in selected_channels) / (2.0 * channel_count)
        common_am_cov = sum(float((phase_masks[sample, 0, di, ci] & phase_masks[sample, 1, di, ci]).float().mean()) for di in range(2) for ci in selected_channels) / (2.0 * channel_count)
        common_ap_cov = sum(float((phase_masks[sample, 0, di, ci] & phase_masks[sample, 2, di, ci]).float().mean()) for di in range(2) for ci in selected_channels) / (2.0 * channel_count)
        analyte_active = sum(1.0 for ci in selected_channels if bool((phase_masks[sample, 1, :, ci, :] & (phase_curves[sample, 1, :, ci, :] > 0)).any())) / channel_count
        post_active = sum(1.0 for ci in selected_channels if bool((phase_masks[sample, 2, :, ci, :] & (phase_curves[sample, 2, :, ci, :] > 0)).any())) / channel_count
        row.extend([
            torch.tensor(support_pre), torch.tensor(support_analyte), torch.tensor(support_post),
            torch.tensor(common_am_cov), torch.tensor(common_ap_cov),
            torch.tensor(analyte_active), torch.tensor(post_active),
        ])
        feature_rows.append(row)
    features = torch.stack([torch.stack([v.reshape(()) for v in row]) for row in feature_rows], dim=0)
    if len(names) != features.shape[1]:
        raise AssertionError(f"Feature name/column mismatch: {len(names)} vs {features.shape[1]}.")
    if not bool(torch.isfinite(features).all().item()):
        raise FloatingPointError("M10 physics features contain non-finite values.")
    return features, tuple(names), group_slices


def feature_group_counts(group_indices: dict[str, tuple[int, ...]]) -> dict[str, int]:
    return {key: len(indices) for key, indices in group_indices.items()}


__all__ = [
    "CHANNELS",
    "DIRECTIONS",
    "PHASES",
    "T_MAX_C",
    "T_MIN_C",
    "extract_m10_features",
    "feature_group_counts",
]
