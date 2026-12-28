"""Read-only diagnostics for synthetic or prebuilt feature tensors and masks.

This module reports contract and support-quality issues. It never repairs,
normalizes, imputes, or mutates feature tensors or masks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch

FEATURE_SHAPE = (36, 100)
FEATURE_MASK_SHAPE = (2, 17, 100)


@dataclass(frozen=True)
class FeatureDiagnosticIssue:
    code: str
    severity: str
    message: str
    direction: str | None = None
    channel: str | None = None


@dataclass(frozen=True)
class FeatureChannelDiagnostic:
    direction: str
    channel: str
    support_count: int
    support_fraction: float
    finite_count: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    standard_deviation: float | None
    is_constant: bool | None


@dataclass(frozen=True)
class FeatureDiagnosticReport:
    status: str
    sample_id: str | None
    min_support_points: int
    issues: tuple[FeatureDiagnosticIssue, ...]
    channels: tuple[FeatureChannelDiagnostic, ...]

    @property
    def issue_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for issue in self.issues:
            counts[issue.code] = counts.get(issue.code, 0) + 1
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "feature_diagnostics_v1",
            "status": self.status,
            "sample_id": self.sample_id,
            "min_support_points": self.min_support_points,
            "issue_counts": self.issue_counts,
            "issues": [asdict(item) for item in self.issues],
            "channels": [asdict(item) for item in self.channels],
            "scope": "read-only diagnostics; no feature repair or transformation",
        }


def diagnose_feature_sample(
    features: torch.Tensor,
    feature_mask: torch.Tensor,
    *,
    sample_id: str | None = None,
    min_support_points: int = 10,
    constant_atol: float = 1e-8,
    mask_atol: float = 1e-6,
) -> FeatureDiagnosticReport:
    """Inspect one [36,100] X and [2,17,100] per-channel mask without mutation.

    Channel signal rows are 0..16 for cooling and 18..34 for heating;
    shared temperature-support rows are 17 and 35. A channel's statistics
    are computed only over positions marked valid in its channel mask.
    """
    if isinstance(min_support_points, bool) or not isinstance(min_support_points, int):
        raise TypeError("min_support_points must be an integer.")
    if not 1 <= min_support_points <= FEATURE_SHAPE[1]:
        raise ValueError("min_support_points must be between 1 and 100.")
    for name, value in (("constant_atol", constant_atol), ("mask_atol", mask_atol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric.")
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    issues: list[FeatureDiagnosticIssue] = []
    channels: list[FeatureChannelDiagnostic] = []

    def add(code: str, severity: str, message: str,
            direction: str | None = None, channel: str | None = None) -> None:
        issues.append(FeatureDiagnosticIssue(code, severity, message, direction, channel))

    if not isinstance(features, torch.Tensor):
        add("FEATURE_TYPE_INVALID", "error", "features must be a torch.Tensor.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())
    if tuple(features.shape) != FEATURE_SHAPE:
        add("FEATURE_SHAPE_INVALID", "error",
            f"Expected feature shape {FEATURE_SHAPE}; received {tuple(features.shape)}.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())
    if features.dtype != torch.float32:
        add("FEATURE_DTYPE_INVALID", "error",
            f"Expected torch.float32 features; received {features.dtype}.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())
    finite_features = torch.isfinite(features)
    nonfinite_count = int((~finite_features).sum().item())
    if nonfinite_count:
        add("FEATURE_NONFINITE", "error",
            f"Feature tensor contains {nonfinite_count} NaN or infinite values.")

    if not isinstance(feature_mask, torch.Tensor):
        add("MASK_TYPE_INVALID", "error", "feature_mask must be a torch.Tensor.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())
    if tuple(feature_mask.shape) != FEATURE_MASK_SHAPE:
        add("MASK_SHAPE_INVALID", "error",
            f"Expected feature mask shape {FEATURE_MASK_SHAPE}; received {tuple(feature_mask.shape)}.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())
    if feature_mask.dtype != torch.bool:
        add("MASK_DTYPE_INVALID", "error",
            f"Expected torch.bool feature mask; received {feature_mask.dtype}.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())
    if feature_mask.device != features.device:
        add("DEVICE_MISMATCH", "error", "features and feature_mask must share a device.")
        return FeatureDiagnosticReport("INVALID", sample_id, min_support_points, tuple(issues), ())

    for direction_index, (direction, mask_row, signal_start) in enumerate(
        (("cooling", 17, 0), ("heating", 35, 18))
    ):
        shared = features[mask_row]
        binary = (shared.abs() <= mask_atol) | ((shared - 1.0).abs() <= mask_atol)
        if not bool(binary.all().item()):
            add("SHARED_MASK_NONBINARY", "error",
                f"Shared {direction} temperature-support row must contain only 0/1.",
                direction=direction)
        shared_support = shared > 0.5
        direction_mask = feature_mask[direction_index]
        outside = direction_mask.any(dim=0) & ~shared_support
        outside_count = int(outside.sum().item())
        if outside_count:
            add("CHANNEL_MASK_OUTSIDE_SHARED_SUPPORT", "error",
                f"{outside_count} temperature positions are channel-valid outside shared support.",
                direction=direction)

        shared_count = int(shared_support.sum().item())
        if shared_count == 0:
            add("NO_SHARED_TEMPERATURE_SUPPORT", "warning",
                f"No shared temperature positions are available for {direction}.",
                direction=direction)

        for channel_index in range(17):
            channel_name = f"R{channel_index + 1}"
            valid = direction_mask[channel_index]
            support_count = int(valid.sum().item())
            support_fraction = support_count / FEATURE_SHAPE[1]
            row = features[signal_start + channel_index]
            masked_nonzero = (~valid) & (row.abs() > mask_atol)
            masked_nonzero_count = int(masked_nonzero.sum().item())
            if masked_nonzero_count:
                add("NONZERO_AT_MASKED_POSITION", "error",
                    f"{masked_nonzero_count} signal values are nonzero where the channel mask is false.",
                    direction=direction, channel=channel_name)

            if support_count == 0:
                add("CHANNEL_NO_SUPPORT", "warning",
                    "Channel has no valid feature positions.",
                    direction=direction, channel=channel_name)
                channels.append(FeatureChannelDiagnostic(
                    direction, channel_name, 0, 0.0, 0, None, None, None, None, None
                ))
                continue

            if support_count < min_support_points:
                add("CHANNEL_LOW_SUPPORT", "warning",
                    f"Channel has {support_count} valid points; minimum diagnostic threshold is "
                    f"{min_support_points}.",
                    direction=direction, channel=channel_name)

            selected = row[valid]
            finite_selected = selected[torch.isfinite(selected)]
            finite_count = int(finite_selected.numel())
            if finite_count == 0:
                minimum = maximum = mean = std = None
                is_constant = None
            else:
                minimum = float(finite_selected.min().item())
                maximum = float(finite_selected.max().item())
                mean = float(finite_selected.mean().item())
                std = float(finite_selected.std(unbiased=False).item())
                is_constant = std <= float(constant_atol)
                if is_constant and finite_count > 1:
                    add("CHANNEL_CONSTANT", "warning",
                        f"Channel standard deviation is at or below {constant_atol:g}.",
                        direction=direction, channel=channel_name)
            channels.append(FeatureChannelDiagnostic(
                direction, channel_name, support_count, support_fraction, finite_count,
                minimum, maximum, mean, std, is_constant
            ))

    if any(issue.severity == "error" for issue in issues):
        status = "INVALID"
    elif issues:
        status = "WARNING"
    else:
        status = "PASS"
    return FeatureDiagnosticReport(
        status, sample_id, min_support_points, tuple(issues), tuple(channels)
    )
