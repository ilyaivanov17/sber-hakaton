"""PyTorch-native cubic temperature-grid alignment.

The written pipeline says "cubic interpolation" but does not publish the
organizer transform implementation or spline boundary conditions. This
module uses an explicit not-a-knot cubic spline and records that choice in
PreprocessingSpec. It is a reproducible reconstruction, not a parity claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from src.torch_native.preprocessing.spec import (
    PreprocessingSpec,
    PreprocessingSpecError,
)


SweepDirection = Literal["cooling", "heating"]


@dataclass(frozen=True)
class InterpolatedSegment:
    """One sensor segment aligned to the canonical temperature grid.

    values contains conductance [17, grid_points], with invalid grid
    positions zeroed. mask identifies the positions inside the observed
    temperature interval. source_indices maps retained values back to the
    input sample indices after direction orientation and monotonicity policy.
    """

    values: torch.Tensor
    mask: torch.Tensor
    temperature_grid: torch.Tensor
    source_indices: torch.Tensor


def _require_signal_inputs(
    temperature_c: torch.Tensor,
    signal: torch.Tensor,
) -> None:
    if not isinstance(temperature_c, torch.Tensor) or not isinstance(signal, torch.Tensor):
        raise TypeError("temperature_c and signal must be torch.Tensor instances.")
    if temperature_c.ndim != 1 or temperature_c.numel() < 2:
        raise ValueError("temperature_c must be a 1D tensor with at least two samples.")
    if signal.ndim != 2 or signal.shape[0] != 17:
        raise ValueError("signal must have shape [17, sample_count].")
    if signal.shape[1] != temperature_c.numel():
        raise ValueError("signal sample_count must match temperature_c.")
    if temperature_c.dtype not in (torch.float32, torch.float64):
        raise TypeError("temperature_c must use torch.float32 or torch.float64.")
    if signal.dtype != temperature_c.dtype:
        raise TypeError("temperature_c and signal must use the same dtype.")
    if temperature_c.device != signal.device:
        raise ValueError("temperature_c and signal must share the same device.")
    if not bool(torch.isfinite(temperature_c).all().item()):
        raise ValueError("temperature_c contains NaN or infinity.")
    if not bool(torch.isfinite(signal).all().item()):
        raise ValueError("signal contains NaN or infinity.")


def cubic_spline_interpolate(
    x: torch.Tensor,
    values: torch.Tensor,
    query: torch.Tensor,
    *,
    boundary_condition: str = "not_a_knot",
) -> torch.Tensor:
    """Evaluate a not-a-knot cubic spline for values shaped [channels, knots].

    x must be strictly increasing; query must lie inside [x[0], x[-1]].
    The spline's second derivatives are solved as one batched linear system
    across channels. No SciPy/NumPy bridge is used.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(values, torch.Tensor) or not isinstance(query, torch.Tensor):
        raise TypeError("x, values, and query must be torch.Tensor instances.")
    if x.ndim != 1 or x.numel() < 4:
        raise ValueError("x must be a 1D tensor with at least four knots.")
    if values.ndim != 2 or values.shape[1] != x.numel():
        raise ValueError("values must have shape [channels, knot_count].")
    if query.ndim != 1:
        raise ValueError("query must be a 1D tensor.")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError("x must use torch.float32 or torch.float64.")
    if values.dtype != x.dtype or query.dtype != x.dtype:
        raise TypeError("x, values, and query must use the same dtype.")
    if x.device != values.device or x.device != query.device:
        raise ValueError("x, values, and query must share the same device.")
    if boundary_condition != "not_a_knot":
        raise ValueError("Only the not_a_knot cubic boundary condition is implemented.")
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("x contains NaN or infinity.")
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("values contains NaN or infinity.")
    if not bool(torch.isfinite(query).all().item()):
        raise ValueError("query contains NaN or infinity.")

    intervals = x[1:] - x[:-1]
    if not bool((intervals > 0).all().item()):
        raise ValueError("x must be strictly increasing.")
    if query.numel() and not bool(((query >= x[0]) & (query <= x[-1])).all().item()):
        raise ValueError("query values must lie inside the interpolation interval.")

    knot_count = int(x.numel())
    channel_count = int(values.shape[0])
    h = intervals
    matrix = x.new_zeros((knot_count, knot_count))
    rhs = x.new_zeros((knot_count, channel_count))

    # Not-a-knot at x[1]: third derivatives on intervals 0 and 1 match.
    matrix[0, 0] = -h[1]
    matrix[0, 1] = h[0] + h[1]
    matrix[0, 2] = -h[0]

    slopes = (values[:, 1:] - values[:, :-1]) / h.unsqueeze(0)
    for index in range(1, knot_count - 1):
        matrix[index, index - 1] = h[index - 1]
        matrix[index, index] = 2.0 * (h[index - 1] + h[index])
        matrix[index, index + 1] = h[index]
        rhs[index] = 6.0 * (slopes[:, index] - slopes[:, index - 1])

    # Not-a-knot at x[-2]: third derivatives on the final two intervals match.
    matrix[-1, -3] = -h[-1]
    matrix[-1, -2] = h[-1] + h[-2]
    matrix[-1, -1] = -h[-2]

    second_derivatives = torch.linalg.solve(matrix, rhs).transpose(0, 1)

    if query.numel() == 0:
        return values.new_empty((channel_count, 0))

    interval_index = torch.searchsorted(x.contiguous(), query.contiguous(), right=True) - 1
    interval_index = interval_index.clamp(min=0, max=knot_count - 2)

    x_left = x.index_select(0, interval_index)
    x_right = x.index_select(0, interval_index + 1)
    width = x_right - x_left
    distance_left = x_right - query
    distance_right = query - x_left

    y_left = values.index_select(1, interval_index)
    y_right = values.index_select(1, interval_index + 1)
    m_left = second_derivatives.index_select(1, interval_index)
    m_right = second_derivatives.index_select(1, interval_index + 1)

    left_weight = distance_left / width
    right_weight = distance_right / width
    cubic_left = m_left * distance_left.pow(3) / (6.0 * width)
    cubic_right = m_right * distance_right.pow(3) / (6.0 * width)
    linear_left = (y_left - m_left * width.square() / 6.0) * left_weight
    linear_right = (y_right - m_right * width.square() / 6.0) * right_weight
    return cubic_left + cubic_right + linear_left + linear_right


def interpolate_resistance_segment(
    temperature_c: torch.Tensor,
    resistance_ohm: torch.Tensor,
    *,
    direction: SweepDirection,
    spec: PreprocessingSpec,
) -> InterpolatedSegment:
    """Align a filtered sweep's 17 resistance channels to the canonical grid.

    Inputs are expected to have already been restricted to the documented
    temperature range and to have had the temperature coordinate filtered.
    Cooling inputs are reversed to an increasing-temperature order. The
    configured monotonicity policy then either rejects non-increasing samples
    or greedily drops samples that do not exceed the greatest retained
    temperature. Resistance is clipped before interpolation/conversion.
    """
    _require_signal_inputs(temperature_c, resistance_ohm)
    if direction not in ("cooling", "heating"):
        raise ValueError("direction must be 'cooling' or 'heating'.")
    if not isinstance(spec, PreprocessingSpec):
        raise TypeError("spec must be a PreprocessingSpec instance.")
    spec.require_interpolation_configured()

    sample_count = int(temperature_c.numel())
    source_indices = torch.arange(sample_count, dtype=torch.int64, device=temperature_c.device)
    if direction == "cooling":
        source_indices = torch.flip(source_indices, dims=(0,))

    x = temperature_c.index_select(0, source_indices)
    resistance = resistance_ohm.index_select(1, source_indices)

    if spec.monotonicity_policy == "reject":
        keep = torch.ones_like(x, dtype=torch.bool)
        if not bool(((x[1:] - x[:-1]) > 0).all().item()):
            raise ValueError("Temperature sweep is not strictly increasing after direction alignment.")
    elif spec.monotonicity_policy == "drop_non_increasing":
        previous_max = torch.cummax(x[:-1], dim=0).values
        keep = torch.cat(
            (
                torch.ones((1,), dtype=torch.bool, device=x.device),
                x[1:] > previous_max,
            ),
            dim=0,
        )
    else:
        raise PreprocessingSpecError("Unsupported monotonicity_policy.")

    source_indices = source_indices[keep]
    x = x[keep]
    resistance = resistance[:, keep]

    minimum_points = int(spec.interpolation_min_points)
    if x.numel() < minimum_points:
        raise ValueError(
            f"Cubic interpolation requires at least {minimum_points} strictly increasing samples; "
            f"got {int(x.numel())}."
        )

    resistance = torch.clamp(
        resistance,
        min=spec.adc_min_ohm,
        max=spec.adc_max_ohm,
    )
    temperature_grid = torch.linspace(
        spec.grid_min_c,
        spec.grid_max_c,
        spec.grid_points,
        dtype=temperature_c.dtype,
        device=temperature_c.device,
    )
    mask = (temperature_grid >= x[0]) & (temperature_grid <= x[-1])
    output = resistance.new_zeros((17, spec.grid_points))

    if bool(mask.any().item()):
        query = temperature_grid[mask]
        if spec.interpolation_domain == "resistance":
            interpolated_resistance = cubic_spline_interpolate(
                x,
                resistance,
                query,
                boundary_condition=spec.interpolation_boundary_condition,
            )
            clipped = torch.clamp(
                interpolated_resistance,
                min=spec.adc_min_ohm,
                max=spec.adc_max_ohm,
            )
            aligned = torch.reciprocal(clipped).clamp(max=1.0)
        elif spec.interpolation_domain == "conductance":
            conductance = torch.reciprocal(resistance)
            aligned = cubic_spline_interpolate(
                x,
                conductance,
                query,
                boundary_condition=spec.interpolation_boundary_condition,
            ).clamp(max=1.0)
        else:
            raise PreprocessingSpecError("Unsupported interpolation_domain.")

        output[:, mask] = aligned

    return InterpolatedSegment(
        values=output,
        mask=mask,
        temperature_grid=temperature_grid,
        source_indices=source_indices,
    )


__all__ = [
    "InterpolatedSegment",
    "cubic_spline_interpolate",
    "interpolate_resistance_segment",
]
