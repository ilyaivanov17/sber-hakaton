"""Q40 organizer-approved V-sweep eligibility masks.

This module deliberately separates temperature-domain eligibility from
per-channel measurement validity. It does not infer extrema from noisy raw
temperature traces; callers must provide validated, segment-local extrema.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TypeAlias

SegmentName: TypeAlias = str
ALLOWED_SEGMENTS = ("purge", "analyte", "air")


def build_v_sweep_mask(
    temperatures_c: Sequence[float],
    *,
    peak_before_minimum_index: int,
    minimum_index: int,
    next_peak_index: int,
    service_zone_mask: Sequence[bool],
) -> tuple[bool, ...]:
    """Return inclusive peak→minimum→next-peak eligibility for one segment.

    Service-zone exclusion is applied after constructing the temperature
    interval and therefore applies identically to MOX, BME and every other
    channel. Temperatures below 200 °C remain eligible.
    """
    n = len(temperatures_c)
    if n == 0:
        raise ValueError("temperature trace must not be empty")
    if len(service_zone_mask) != n:
        raise ValueError("service_zone_mask length must match temperatures")
    p, m, q = (
        peak_before_minimum_index,
        minimum_index,
        next_peak_index,
    )
    if any(not isinstance(i, int) or isinstance(i, bool) for i in (p, m, q)):
        raise TypeError("extrema indices must be integers")
    if not (0 <= p < m < q < n):
        raise ValueError("extrema indices must satisfy 0 <= peak < minimum < next_peak < n")

    peak_value = float(temperatures_c[p])
    minimum_value = float(temperatures_c[m])
    next_peak_value = float(temperatures_c[q])
    if not all(math.isfinite(v) for v in (peak_value, minimum_value, next_peak_value)):
        raise ValueError("temperature extrema must be finite")
    if peak_value <= minimum_value or next_peak_value <= minimum_value:
        raise ValueError("provided extrema do not describe a peak→minimum→peak V-sweep")

    return tuple(
        p <= index <= q and not bool(service_zone_mask[index])
        for index in range(n)
    )


def build_file_v_sweep_masks(
    segment_temperatures_c: Mapping[SegmentName, Sequence[float]],
    *,
    extrema_indices: Mapping[SegmentName, tuple[int, int, int]],
    service_zone_masks: Mapping[SegmentName, Sequence[bool]],
) -> dict[SegmentName, tuple[bool, ...]]:
    """Build masks for purge, analyte and air segments independently."""
    expected = set(ALLOWED_SEGMENTS)
    if set(segment_temperatures_c) != expected:
        raise ValueError("segment temperatures must contain exactly purge, analyte and air")
    if set(extrema_indices) != expected or set(service_zone_masks) != expected:
        raise ValueError("extrema and service masks must cover all three segments")

    result: dict[SegmentName, tuple[bool, ...]] = {}
    for segment in ALLOWED_SEGMENTS:
        try:
            peak, minimum, next_peak = extrema_indices[segment]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{segment}: extrema must be a three-index tuple") from exc
        result[segment] = build_v_sweep_mask(
            segment_temperatures_c[segment],
            peak_before_minimum_index=peak,
            minimum_index=minimum,
            next_peak_index=next_peak,
            service_zone_mask=service_zone_masks[segment],
        )
    return result


def combine_channel_validity(
    temperature_eligibility_mask: Sequence[bool],
    channel_validity_mask: Sequence[bool],
) -> tuple[bool, ...]:
    """Apply channel-level validity without shrinking the temperature sweep.

    ADC-censored MOX readings should be False in channel_validity_mask. The
    same temperature positions remain eligible for other channels, e.g. BME.
    """
    if len(temperature_eligibility_mask) != len(channel_validity_mask):
        raise ValueError("temperature and channel masks must have equal length")
    return tuple(
        bool(eligible) and bool(valid)
        for eligible, valid in zip(
            temperature_eligibility_mask, channel_validity_mask
        )
    )


def analyte_minus_two_air(
    purge_values: Sequence[float],
    analyte_values: Sequence[float],
    air_values: Sequence[float],
    purge_mask: Sequence[bool],
    analyte_mask: Sequence[bool],
    air_mask: Sequence[bool],
) -> tuple[float, ...]:
    """Compute pointwise analyte - mean(purge, air) on aligned V-sweep grids.

    Only positions eligible in all three segments and finite in every input
    are emitted. Callers must align/interpolate grids beforehand under a
    separately versioned preprocessing contract.
    """
    lengths = {
        len(purge_values), len(analyte_values), len(air_values),
        len(purge_mask), len(analyte_mask), len(air_mask),
    }
    if len(lengths) != 1:
        raise ValueError("all segment values and masks must have equal length")
    result: list[float] = []
    for values in zip(
        purge_values, analyte_values, air_values,
        purge_mask, analyte_mask, air_mask,
    ):
        purge, analyte, air, p_ok, a_ok, air_ok = values
        if not (p_ok and a_ok and air_ok):
            continue
        p_value, a_value, air_value = float(purge), float(analyte), float(air)
        if not all(math.isfinite(v) for v in (p_value, a_value, air_value)):
            continue
        result.append(a_value - (p_value + air_value) / 2.0)
    return tuple(result)
