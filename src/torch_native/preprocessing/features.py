"""PyTorch-native conductance, compensation, and feature-layout primitives."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from src.torch_native.contracts import validate_feature_sample
from src.torch_native.preprocessing.spec import DEFAULT_PREPROCESSING_SPEC, PreprocessingSpec


CompensationDirection = Literal["air_minus_cycle2", "cycle2_minus_air"]


@dataclass(frozen=True)
class CompensatedBlock:
    """One phase block: 17 compensated signal rows and one common validity mask."""

    values: torch.Tensor
    mask: torch.Tensor


def _require_float_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if not value.dtype.is_floating_point:
        raise TypeError(f"{name} must use a floating-point dtype.")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} contains NaN or infinity.")


def _as_boolean_mask(mask: torch.Tensor, name: str, device: torch.device) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if mask.device != device:
        raise ValueError(f"{name} must share the signal device.")
    if mask.dtype == torch.bool:
        return mask
    if not mask.dtype.is_floating_point:
        raise TypeError(f"{name} must use bool or a floating-point 0/1 dtype.")
    if not bool(torch.isfinite(mask).all().item()):
        raise ValueError(f"{name} contains NaN or infinity.")
    is_binary = (mask.abs() <= 1e-6) | ((mask - 1.0).abs() <= 1e-6)
    if not bool(is_binary.all().item()):
        raise ValueError(f"{name} must contain only 0/1 values.")
    return mask > 0.5


def resistance_to_conductance(
    resistance: torch.Tensor,
    spec: PreprocessingSpec = DEFAULT_PREPROCESSING_SPEC,
) -> torch.Tensor:
    """Clip resistance to the documented ADC interval and compute G=1/R.

    This primitive deliberately does not interpolate. The unresolved
    interpolation_domain setting decides whether it receives interpolated
    resistance values or is used before interpolation.
    """
    _require_float_tensor(resistance, "resistance")
    if not isinstance(spec, PreprocessingSpec):
        raise TypeError("spec must be a PreprocessingSpec instance.")
    clipped = torch.clamp(
        resistance,
        min=spec.adc_min_ohm,
        max=spec.adc_max_ohm,
    )
    return torch.reciprocal(clipped).clamp(max=1.0)


def compensate_three_segments(
    first_values: torch.Tensor,
    cycle2_values: torch.Tensor,
    third_values: torch.Tensor,
    first_mask: torch.Tensor,
    cycle2_mask: torch.Tensor,
    third_mask: torch.Tensor,
    *,
    direction: CompensationDirection,
) -> CompensatedBlock:
    """Compensate cycle 2 using the mean of cycles 1 and 3.

    direction is mandatory: the written description and technical slide
    disagree about its sign. Invalid grid points are zeroed using the
    intersection of all three segment masks.
    """
    values = (first_values, cycle2_values, third_values)
    for index, value in enumerate(values, start=1):
        _require_float_tensor(value, f"segment_{index}_values")
        if tuple(value.shape) != (17, 100):
            raise ValueError(f"segment_{index}_values must have shape [17, 100].")
    if first_values.dtype != cycle2_values.dtype or first_values.dtype != third_values.dtype:
        raise TypeError("All segment values must use the same dtype.")
    if first_values.device != cycle2_values.device or first_values.device != third_values.device:
        raise ValueError("All segment values must share the same device.")

    if direction not in ("air_minus_cycle2", "cycle2_minus_air"):
        raise ValueError("direction must be 'air_minus_cycle2' or 'cycle2_minus_air'.")

    masks = (
        _as_boolean_mask(first_mask, "first_mask", first_values.device),
        _as_boolean_mask(cycle2_mask, "cycle2_mask", first_values.device),
        _as_boolean_mask(third_mask, "third_mask", first_values.device),
    )
    for name, mask in zip(("first_mask", "cycle2_mask", "third_mask"), masks):
        if tuple(mask.shape) != (100,):
            raise ValueError(f"{name} must have shape [100].")

    common_mask = masks[0] & masks[1] & masks[2]
    air_estimate = (first_values + third_values) * 0.5
    if direction == "air_minus_cycle2":
        compensated = air_estimate - cycle2_values
    else:
        compensated = cycle2_values - air_estimate

    compensated = torch.where(
        common_mask.unsqueeze(0),
        compensated,
        torch.zeros_like(compensated),
    )
    return CompensatedBlock(values=compensated, mask=common_mask)


def assemble_feature_sample(
    cooling: CompensatedBlock,
    heating: CompensatedBlock,
) -> torch.Tensor:
    """Assemble cooling and heating blocks into the established [36,100] tensor."""
    if not isinstance(cooling, CompensatedBlock) or not isinstance(heating, CompensatedBlock):
        raise TypeError("cooling and heating must be CompensatedBlock instances.")
    for name, block in (("cooling", cooling), ("heating", heating)):
        _require_float_tensor(block.values, f"{name}.values")
        if tuple(block.values.shape) != (17, 100):
            raise ValueError(f"{name}.values must have shape [17, 100].")
        if not isinstance(block.mask, torch.Tensor) or block.mask.dtype != torch.bool:
            raise TypeError(f"{name}.mask must be a bool torch.Tensor.")
        if tuple(block.mask.shape) != (100,):
            raise ValueError(f"{name}.mask must have shape [100].")
        if block.mask.device != block.values.device:
            raise ValueError(f"{name}.mask and values must share the same device.")
        if bool((block.values[:, ~block.mask] != 0).any().item()):
            raise ValueError(f"{name}.values must be zero at invalid mask positions.")

    if cooling.values.dtype != heating.values.dtype:
        raise TypeError("Cooling and heating values must use the same dtype.")
    if cooling.values.device != heating.values.device:
        raise ValueError("Cooling and heating blocks must share the same device.")

    dtype = cooling.values.dtype
    features = torch.cat(
        (
            cooling.values,
            cooling.mask.to(dtype=dtype).unsqueeze(0),
            heating.values,
            heating.mask.to(dtype=dtype).unsqueeze(0),
        ),
        dim=0,
    ).to(dtype=torch.float32)
    return validate_feature_sample(features)
