"""PyTorch-native extraction of the longest monotonic temperature sweep."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch


SweepDirection = Literal["cooling", "heating"]


@dataclass(frozen=True)
class SweepBounds:
    """Half-open sample bounds for a selected temperature sweep."""

    direction: SweepDirection
    start: int
    stop: int

    @property
    def sample_count(self) -> int:
        return self.stop - self.start


def find_longest_directional_sweep(
    temperature_c: torch.Tensor,
    direction: SweepDirection,
    threshold_c: float = 0.2,
    *,
    tie_break_policy: Literal["earliest", "latest"],
) -> SweepBounds:
    """Find the longest contiguous run of qualifying adjacent temperature steps.

    A step qualifies only when its signed delta is strictly greater than
    threshold_c for heating or strictly less than -threshold_c for cooling.
    Returned half-open bounds include both endpoint samples of every
    qualifying delta. Equal-length runs use the explicitly selected tie policy.
    """
    if not isinstance(temperature_c, torch.Tensor):
        raise TypeError("temperature_c must be a torch.Tensor.")
    if temperature_c.ndim != 1 or temperature_c.numel() < 2:
        raise ValueError("temperature_c must be a 1D tensor with at least two samples.")
    if not temperature_c.dtype.is_floating_point:
        raise TypeError("temperature_c must use a floating-point dtype.")
    if not math.isfinite(float(threshold_c)) or threshold_c <= 0:
        raise ValueError("threshold_c must be a finite positive number.")
    if direction not in ("cooling", "heating"):
        raise ValueError("direction must be 'cooling' or 'heating'.")
    if not bool(torch.isfinite(temperature_c).all().item()):
        raise ValueError("temperature_c contains NaN or infinity.")

    delta = temperature_c[1:] - temperature_c[:-1]
    if direction == "heating":
        qualifies = delta > threshold_c
    else:
        qualifies = delta < -threshold_c

    if tie_break_policy not in ("earliest", "latest"):
        raise ValueError("tie_break_policy must be 'earliest' or 'latest'.")

    qualifying_steps = torch.nonzero(qualifies, as_tuple=False).flatten()
    if qualifying_steps.numel() == 0:
        raise ValueError(
            f"No continuous {direction} sweep exceeds the {threshold_c} C threshold."
        )

    breaks = torch.nonzero(
        qualifying_steps[1:] != qualifying_steps[:-1] + 1,
        as_tuple=False,
    ).flatten() + 1

    run_starts = torch.cat((qualifying_steps[:1], qualifying_steps[breaks]))
    run_ends = torch.cat((qualifying_steps[breaks - 1], qualifying_steps[-1:]))
    run_lengths = run_ends - run_starts + 1

    best_candidates = torch.nonzero(run_lengths == run_lengths.max(), as_tuple=False).flatten()
    if tie_break_policy == "earliest":
        best = int(best_candidates[0].item())
    else:
        best = int(best_candidates[-1].item())
    start = int(run_starts[best].item())
    last_delta_index = int(run_ends[best].item())

    # A delta at index i spans samples i and i+1, hence stop=i+2.
    return SweepBounds(direction=direction, start=start, stop=last_delta_index + 2)


def select_sweep(values: torch.Tensor, bounds: SweepBounds) -> torch.Tensor:
    """Select samples using previously validated half-open sweep bounds."""
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a torch.Tensor.")
    if values.ndim == 0:
        raise ValueError("values must have a sample dimension.")
    if not isinstance(bounds, SweepBounds):
        raise TypeError("bounds must be a SweepBounds instance.")
    if bounds.start < 0 or bounds.stop > values.shape[0] or bounds.stop <= bounds.start:
        raise ValueError("Sweep bounds are outside the values sample dimension.")
    return values[bounds.start : bounds.stop]
