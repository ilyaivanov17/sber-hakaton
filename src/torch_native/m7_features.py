"""M7 compact engineered representation from existing cache features/masks.

Common rules for all Packs; no Pack-specific preprocessing. Inputs are the
existing production cache tensors X[36,100] and M_feature[2,17,100]; features
are computed only over valid support cells, with explicit support/mask
descriptors so missing channels/temperature support are handled consistently.

Groups:
  shape     response area/extrema/peak temperature/slope/temperature span
  relative  compensated difference, log-ratio/Fisher, normalized response
  mask      support count/coverage/segments/gaps/temperature intervals
  all       concatenation of the three groups
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

CHANNELS = (("R1", 0), ("R2", 1), ("R11", 10), ("R12", 11))
GROUPS = ("shape", "relative", "mask")
EPS = 1e-6


@dataclass(frozen=True)
class CompactConfig:
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.20
    seed: int = 42


class CompactMLP(nn.Module):
    """Small PyTorch MLP for the engineered representation (research only)."""

    def __init__(self, input_dim: int, *, dropout: float = 0.20) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.dropout_probability = float(dropout)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.GELU(),
            nn.Dropout(self.dropout_probability),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(self.dropout_probability),
        )
        self.classifier = nn.Linear(64, 7)

    @property
    def architecture(self) -> str:
        return f"m7_compact_mlp_{self.input_dim}_128_64_7_gelu"

    def forward(
        self, features: torch.Tensor, feature_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"CompactMLP expects [N,{self.input_dim}] features.")
        if feature_mask is not None:
            # The engineered representation already contains explicit mask descriptors.
            pass
        return self.classifier(self.network(features))


def _safe_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    valid_f = valid.to(dtype=values.dtype)
    count = valid_f.sum(dim=1)
    total = (values * valid_f).sum(dim=1)
    return torch.where(count > 0, total / count.clamp(min=1.0), torch.zeros_like(total))


def _feature_masks(valid: torch.Tensor):
    """Return first/last valid index, peak index, longest run/gap, segment counts."""
    n = valid.shape[0]
    first = torch.zeros(n, dtype=torch.long)
    last = torch.zeros(n, dtype=torch.long)
    segments = torch.zeros(n, dtype=torch.float32)
    longest_run = torch.zeros(n, dtype=torch.float32)
    gaps = torch.zeros(n, dtype=torch.float32)
    longest_gap = torch.zeros(n, dtype=torch.float32)
    for index in range(n):
        row = valid[index].tolist()
        positions = [i for i, flag in enumerate(row) if flag]
        if not positions:
            continue
        first[index] = positions[0]
        last[index] = positions[-1]
        runs: list[int] = []
        current = 0
        for flag in row:
            if flag:
                current += 1
            elif current:
                runs.append(current)
                current = 0
        if current:
            runs.append(current)
        segments[index] = float(len(runs))
        longest_run[index] = float(max(runs)) if runs else 0.0
        gap_lengths: list[int] = []
        gap = 0
        for i in range(positions[0], positions[-1] + 1):
            if not row[i]:
                gap += 1
            elif gap:
                gap_lengths.append(gap)
                gap = 0
        if gap:
            gap_lengths.append(gap)
        gaps[index] = float(len(gap_lengths))
        longest_gap[index] = float(max(gap_lengths)) if gap_lengths else 0.0
    return first, last, segments, longest_run, gaps, longest_gap


def extract_m7_features(
    features: torch.Tensor,
    feature_mask: torch.Tensor,
    grid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build shape/relative/mask groups from cached [N,36,100]/[N,2,17,100]."""
    if features.ndim != 3 or tuple(features.shape[1:]) != (36, 100):
        raise ValueError("features must have shape [N,36,100].")
    if feature_mask.ndim != 4 or tuple(feature_mask.shape[1:]) != (2, 17, 100):
        raise ValueError("feature_mask must have shape [N,2,17,100].")
    if int(features.shape[0]) != int(feature_mask.shape[0]):
        raise ValueError("features and feature_mask batch sizes differ.")
    if grid.ndim != 1 or int(grid.numel()) != 100:
        raise ValueError("grid must contain 100 temperatures.")
    values = features.detach().float()
    masks = feature_mask.detach().bool()
    grid = grid.detach().float()
    span = float(grid[-1] - grid[0])
    if span <= 0:
        raise ValueError("grid span must be positive.")
    t_norm = (grid - grid[0]) / span
    n_batch = int(values.shape[0])
    shape_parts: list[torch.Tensor] = []
    relative_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    support_parts: list[torch.Tensor] = []
    mean_parts: list[torch.Tensor] = []
    abs_mean_parts: list[torch.Tensor] = []

    for direction in (0, 1):
        for _name, channel in CHANNELS:
            row_index = direction * 18 + channel
            x = values[:, row_index, :]
            valid = masks[:, direction, channel, :] & torch.isfinite(x)
            valid_f = valid.to(dtype=x.dtype)
            count = valid_f.sum(dim=1)
            count_safe = count.clamp(min=1.0)
            mean = torch.where(count > 0, (x * valid_f).sum(dim=1) / count_safe, torch.zeros(n_batch))
            abs_mean = torch.where(
                count > 0, (x.abs() * valid_f).sum(dim=1) / count_safe, torch.zeros(n_batch)
            )
            variance = torch.where(
                count > 0,
                (valid_f * (x - mean[:, None]) ** 2).sum(dim=1) / count_safe,
                torch.zeros(n_batch),
            )
            std = torch.sqrt(variance.clamp(min=0.0))
            x_for_max = torch.where(valid, x, torch.full_like(x, -math.inf))
            x_for_min = torch.where(valid, x, torch.full_like(x, math.inf))
            maximum = torch.where(count > 0, x_for_max.max(dim=1).values, torch.zeros(n_batch))
            minimum = torch.where(count > 0, x_for_min.min(dim=1).values, torch.zeros(n_batch))
            x_abs = torch.where(valid, x.abs(), torch.full_like(x, -math.inf))
            abs_max = torch.where(count > 0, x_abs.max(dim=1).values, torch.zeros(n_batch))
            peak_index = torch.where(count > 0, x_abs.argmax(dim=1), torch.zeros(n_batch, dtype=torch.long))
            peak_temperature = torch.where(
                count > 0, t_norm.index_select(0, peak_index), torch.zeros(n_batch)
            )
            first, last, segments, longest_run, gaps, longest_gap = _feature_masks(valid)
            first_t = t_norm.index_select(0, first)
            last_t = t_norm.index_select(0, last)
            temp_span = torch.where(count > 0, (last_t - first_t).clamp(min=0.0), torch.zeros(n_batch))
            first_x = x.gather(1, first[:, None]).squeeze(1)
            last_x = x.gather(1, last[:, None]).squeeze(1)
            endpoint_delta = torch.where(count > 1, last_x - first_x, torch.zeros(n_batch))
            # Slope of the masked response against normalized temperature.
            t_mean = _safe_mean(t_norm[None, :].expand(n_batch, -1), valid)
            t_var = torch.where(
                count > 0,
                (valid_f * (t_norm[None, :] - t_mean[:, None]) ** 2).sum(dim=1) / count_safe,
                torch.zeros(n_batch),
            )
            cov = torch.where(
                count > 0,
                (valid_f * (t_norm[None, :] - t_mean[:, None]) * (x - mean[:, None])).sum(dim=1)
                / count_safe,
                torch.zeros(n_batch),
            )
            slope = torch.where(t_var > 0, cov / t_var.clamp(min=EPS), torch.zeros(n_batch))
            # Weighted centroid and half-maximum width.
            abs_weights = x.abs() * valid_f
            abs_weight_sum = abs_weights.sum(dim=1)
            centroid = torch.where(
                abs_weight_sum > 0,
                (abs_weights * t_norm[None, :]).sum(dim=1) / abs_weight_sum.clamp(min=EPS),
                torch.zeros(n_batch),
            )
            half_mask = valid & (x.abs() >= 0.5 * abs_max[:, None]) & (abs_max[:, None] > 0)
            half_width = torch.where(
                count > 0, half_mask.to(dtype=x.dtype).sum(dim=1) / count_safe, torch.zeros(n_batch)
            )
            support_frac = count / float(x.shape[1])
            low_third = torch.where(
                count > 0,
                (valid & (t_norm[None, :] < (1.0 / 3.0))).to(dtype=x.dtype).sum(dim=1) / count_safe,
                torch.zeros(n_batch),
            )
            high_third = torch.where(
                count > 0,
                (valid & (t_norm[None, :] > (2.0 / 3.0))).to(dtype=x.dtype).sum(dim=1) / count_safe,
                torch.zeros(n_batch),
            )
            shape_parts.append(
                torch.stack(
                    (
                        mean,
                        std,
                        abs_mean,
                        maximum,
                        minimum,
                        abs_max,
                        peak_temperature,
                        temp_span,
                        slope,
                        endpoint_delta,
                        centroid,
                        half_width,
                    ),
                    dim=1,
                )
            )
            positive = torch.relu(x) * valid_f
            negative = torch.relu(-x) * valid_f
            positive_sum = positive.sum(dim=1)
            negative_sum = negative.sum(dim=1)
            fisher_input = torch.clamp(x, min=-0.99, max=0.99)
            fisher = torch.atanh(fisher_input)
            fisher_mean = torch.where(
                count > 0, (fisher * valid_f).sum(dim=1) / count_safe, torch.zeros(n_batch)
            )
            log_ratio = torch.log((positive_sum + EPS) / (negative_sum + EPS)).clamp(min=-10.0, max=10.0)
            relative_parts.append(
                torch.stack(
                    (
                        mean,
                        mean / (abs_mean + EPS),
                        maximum / (abs_max + EPS),
                        fisher_mean,
                        log_ratio,
                        torch.log1p(abs_mean),
                        torch.log1p(abs_max),
                        std / (abs_mean + EPS),
                        (positive_sum - negative_sum) / (positive_sum + negative_sum + EPS),
                    ),
                    dim=1,
                )
            )
            mask_parts.append(
                torch.stack(
                    (
                        support_frac,
                        temp_span,
                        segments / 10.0,
                        longest_run / float(x.shape[1]),
                        gaps / 10.0,
                        longest_gap / float(x.shape[1]),
                        low_third,
                        high_third,
                    ),
                    dim=1,
                )
            )
            support_parts.append(support_frac)
            mean_parts.append(mean)
            abs_mean_parts.append(abs_mean)

    shape = torch.cat(shape_parts, dim=1)  # 8 x 12 = 96
    relative = torch.cat(relative_parts, dim=1)  # 8 x 9 = 72
    mask = torch.cat(mask_parts, dim=1)  # 8 x 8 = 64
    support = torch.stack(support_parts, dim=1)  # [N,8]
    means = torch.stack(mean_parts, dim=1).reshape(n_batch, 8)
    abs_means = torch.stack(abs_mean_parts, dim=1).reshape(n_batch, 8)

    # Global mask descriptors.
    mean_support = support.mean(dim=1)
    supported_fraction = (support > 0).to(dtype=shape.dtype).mean(dim=1)
    gap_total = mask[:, [i * 8 + 4 for i in range(8)]].sum(dim=1) / 80.0
    segment_total = mask[:, [i * 8 + 2 for i in range(8)]].sum(dim=1) / 80.0
    mask_global = torch.stack(
        (mean_support, supported_fraction, gap_total, segment_total), dim=1
    )

    # Global relative descriptors: heating/cooling contrast and channel ratios.
    # Layout in means/abs_means: [cooling R1,R2,R11,R12, heating R1,R2,R11,R12].
    cooling_mean = means[:, 0:4]
    heating_mean = means[:, 4:8]
    cooling_abs = abs_means[:, 0:4]
    heating_abs = abs_means[:, 4:8]
    direction_contrast = (heating_mean - cooling_mean) / (heating_abs + cooling_abs + EPS)
    log_direction_ratio = torch.log((heating_abs + EPS) / (cooling_abs + EPS)).clamp(min=-10.0, max=10.0)
    channel_ratios = []
    for direction_slice in (slice(0, 4), slice(4, 8)):
        direction_abs = abs_means[:, direction_slice]
        base = direction_abs[:, 0:1]
        for channel_index in (1, 2, 3):
            channel_ratios.append(
                torch.log((direction_abs[:, channel_index : channel_index + 1] + EPS) / (base + EPS)).clamp(
                    min=-10.0, max=10.0
                )
            )
    relative_global = torch.cat(
        (direction_contrast, log_direction_ratio, *channel_ratios), dim=1
    )  # 14

    relative = torch.cat((relative, relative_global), dim=1)  # 86
    mask = torch.cat((mask, mask_global), dim=1)  # 68
    return {"shape": shape, "relative": relative, "mask": mask, "all": torch.cat((shape, relative, mask), dim=1)}


def fit_feature_stats(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must be [N,d] with N>=2.")
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False).clamp(min=1e-5)
    return mean, std


def apply_feature_stats(
    features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    return (features - mean) / std


def train_compact_model(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    config: CompactConfig,
    seed: int | None = None,
) -> CompactMLP:
    """Fixed-epoch source-only compact classifier training (no target labels)."""
    if features.ndim != 2:
        raise ValueError("features must be [N,d].")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("labels must be [N] matching features.")
    if labels.min().item() < 0 or labels.max().item() >= 7:
        raise ValueError("labels must be in 0..6.")
    torch.manual_seed(int(config.seed if seed is None else seed))
    model = CompactMLP(int(features.shape[1]), dropout=config.dropout)
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(int(config.seed if seed is None else seed))
    n = int(features.shape[0])
    for _epoch in range(config.epochs):
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, config.batch_size):
            indices = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(features.index_select(0, indices))
            loss = torch.nn.functional.cross_entropy(logits, labels.index_select(0, indices))
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def predict_compact_model(model: CompactMLP, features: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(features).argmax(dim=1).detach().cpu()


__all__ = [
    "CHANNELS",
    "CompactConfig",
    "CompactMLP",
    "GROUPS",
    "apply_feature_stats",
    "extract_m7_features",
    "fit_feature_stats",
    "predict_compact_model",
    "train_compact_model",
]
