"""Torch-native first-order Butterworth filtering for temperature sweeps.

The written pipeline specifies order/fs/fc but omits initialization, padding,
and short-series behavior. Every such behavior is therefore explicit in
PreprocessingSpec. This implementation is a documented reconstruction, not a
claim of parity with SciPy filtfilt or the organizers' private transform.
"""
from __future__ import annotations

import math

import torch

from src.torch_native.preprocessing.spec import (
    PreprocessingSpec,
    PreprocessingSpecError,
)


def butterworth_first_order_coefficients(
    sample_rate_hz: float = 40.0,
    cutoff_hz: float = 1.0,
) -> tuple[float, float, float]:
    """Return normalized (b0, b1, a1) using the bilinear transform.

    The transfer function is:
        H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1)

    The returned coefficients are Python floats; all signal filtering itself
    is performed with PyTorch tensors.
    """
    if not math.isfinite(float(sample_rate_hz)) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive.")
    if not math.isfinite(float(cutoff_hz)) or not 0 < cutoff_hz < sample_rate_hz / 2:
        raise ValueError("cutoff_hz must lie strictly below the Nyquist frequency.")

    warped = math.tan(math.pi * cutoff_hz / sample_rate_hz)
    denominator = 1.0 + warped
    b0 = warped / denominator
    b1 = b0
    a1 = (warped - 1.0) / denominator
    return b0, b1, a1


def _filter_once(
    signal: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    a1: torch.Tensor,
    initialization: str,
) -> torch.Tensor:
    """Apply the first-order IIR recurrence along the final (time) dimension."""
    if initialization == "steady_state":
        x_previous = signal[0]
        y_previous = signal[0]
    elif initialization == "zero_state":
        x_previous = torch.zeros_like(signal[0])
        y_previous = torch.zeros_like(signal[0])
    else:
        raise ValueError("initialization must be 'steady_state' or 'zero_state'.")

    output: list[torch.Tensor] = []
    for index in range(signal.shape[0]):
        current = signal[index]
        filtered = b0 * current + b1 * x_previous - a1 * y_previous
        output.append(filtered)
        x_previous = current
        y_previous = filtered
    return torch.stack(output, dim=0)


def _reflect_pad_1d(signal: torch.Tensor, pad_length: int) -> torch.Tensor:
    """Reflect about both endpoints; supports padding longer than the input."""
    sample_count = signal.shape[0]
    if sample_count < 2:
        raise ValueError("Reflect padding requires at least two samples.")
    positions = torch.arange(
        -pad_length,
        sample_count + pad_length,
        dtype=torch.int64,
        device=signal.device,
    )
    period = 2 * (sample_count - 1)
    folded = torch.remainder(positions, period)
    indices = torch.where(folded < sample_count, folded, period - folded)
    return signal.index_select(0, indices)


def butterworth_filter_temperature(
    temperature_c: torch.Tensor,
    spec: PreprocessingSpec,
) -> torch.Tensor:
    """Filter one temperature coordinate using explicit, versioned policies.

    Supported modes:
    - causal + steady_state/zero_state initialization;
    - zero_phase_filtfilt + steady_state/zero_state endpoint initialization;
    - zero_phase_filtfilt + explicit reflect_pad length.

    If the input is shorter than spec.filter_min_samples, the selected
    short_filter_policy either raises or returns an unchanged clone.
    """
    if not isinstance(temperature_c, torch.Tensor):
        raise TypeError("temperature_c must be a torch.Tensor.")
    if temperature_c.ndim != 1:
        raise ValueError("temperature_c must be a 1D tensor.")
    if temperature_c.dtype not in (torch.float32, torch.float64):
        raise TypeError("temperature_c must use torch.float32 or torch.float64.")
    if temperature_c.numel() == 0:
        raise ValueError("temperature_c must not be empty.")
    if not bool(torch.isfinite(temperature_c).all().item()):
        raise ValueError("temperature_c contains NaN or infinity.")
    if not isinstance(spec, PreprocessingSpec):
        raise TypeError("spec must be a PreprocessingSpec instance.")

    spec.require_filter_configured()
    if spec.butterworth_order != 1:
        raise PreprocessingSpecError("Only first-order Butterworth filtering is implemented.")

    sample_count = int(temperature_c.numel())
    if sample_count < int(spec.filter_min_samples):
        if spec.short_filter_policy == "skip":
            return temperature_c.clone()
        raise ValueError(
            f"Temperature sweep has {sample_count} samples; "
            f"filter_min_samples={spec.filter_min_samples}."
        )

    if spec.filter_application == "causal" and spec.filter_edge_policy == "reflect_pad":
        raise PreprocessingSpecError("reflect_pad is not supported with causal filtering.")

    b0_value, b1_value, a1_value = butterworth_first_order_coefficients(
        sample_rate_hz=spec.filter_sample_rate_hz,
        cutoff_hz=spec.filter_cutoff_hz,
    )
    b0 = temperature_c.new_tensor(b0_value)
    b1 = temperature_c.new_tensor(b1_value)
    a1 = temperature_c.new_tensor(a1_value)

    if spec.filter_application == "causal":
        initialization = spec.filter_edge_policy
        return _filter_once(temperature_c, b0, b1, a1, initialization)

    if spec.filter_application != "zero_phase_filtfilt":
        raise PreprocessingSpecError("Unsupported filter_application.")

    if spec.filter_edge_policy == "reflect_pad":
        pad_length = int(spec.filter_pad_length)
        working = _reflect_pad_1d(temperature_c, pad_length)
        forward = _filter_once(working, b0, b1, a1, "steady_state")
        backward = _filter_once(torch.flip(forward, dims=(0,)), b0, b1, a1, "steady_state")
        filtered = torch.flip(backward, dims=(0,))
        return filtered[pad_length : pad_length + sample_count].clone()

    initialization = spec.filter_edge_policy
    forward = _filter_once(temperature_c, b0, b1, a1, initialization)
    backward = _filter_once(torch.flip(forward, dims=(0,)), b0, b1, a1, initialization)
    return torch.flip(backward, dims=(0,))


__all__ = [
    "butterworth_filter_temperature",
    "butterworth_first_order_coefficients",
]
