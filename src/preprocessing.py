#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent reconstruction of the documented MOX feature pipeline.

IMPORTANT:
This module follows the tracked description in
'2026.07.14 - data_preprocessing_pipeline.md'. The organizers' original
notebook/transform classes are not present in this repository, so this is a
reconstruction that must be sanity-checked against their example_run.ipynb
before any result is represented as an official baseline.

Input: one raw measurement CSV.
Output: float32 feature matrix with shape (36, 100):
  cooling: 17 compensated conductance channels + one validity mask
  heating: 17 compensated conductance channels + one validity mask
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

ADC_MAX = 10_400_000.0
CHANNELS = [f"R{i}" for i in range(1, 18)]
PHASE_ORDER = ("air", "analyte", "purge")
GRID_MIN_C = 168.0
GRID_MAX_C = 395.0
GRID_POINTS = 100
FILTER_ORDER = 1
FILTER_FS = 40.0
FILTER_FC = 1.0
DIRECTION_THRESHOLD_C = 0.2


class PreprocessingError(RuntimeError):
    """Raised when one measurement cannot be converted to the expected feature tensor."""


@dataclass(frozen=True)
class AlignedSegment:
    values: np.ndarray  # (17, 100), conductance
    mask: np.ndarray    # (100,), valid interpolation positions


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def normalize_phase(value: Any) -> str:
    if _is_missing(value):
        return "unknown"
    raw = str(value).strip()
    text = raw.lower()
    # Repair the common case of UTF-8 bytes decoded as CP1251.
    try:
        repaired = raw.encode("cp1251").decode("utf-8").lower()
        if any(token in repaired for token in ("воздух", "аналит", "продув")):
            text = repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    if "воздух" in text or "air" in text:
        return "air"
    if "аналит" in text or "analyte" in text or "газ" in text:
        return "analyte"
    if "продув" in text or "purge" in text:
        return "purge"
    return "unknown"


def normalize_cycle(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value).strip().lower()
    if text in ("", "nan", "none", "null"):
        return None
    # Values such as 'цикл 1' and '1.0' should resolve to the same cycle id.
    match = re.search(r"(-?\d+(?:\.\d+)?)", text)
    if match:
        try:
            number = float(match.group(1))
            if np.isfinite(number):
                return str(int(number)) if number.is_integer() else str(number)
        except ValueError:
            pass
    return text


def _mean_temperature(frame: pd.DataFrame) -> pd.Series:
    if "T_mean" in frame.columns:
        result = pd.to_numeric(frame["T_mean"], errors="coerce")
    elif {"Chip_T0_C", "Chip_T1_C"}.issubset(frame.columns):
        result = (
            pd.to_numeric(frame["Chip_T0_C"], errors="coerce")
            + pd.to_numeric(frame["Chip_T1_C"], errors="coerce")
        ) / 2.0
    elif {"Chip_T(R1)", "Chip_T(R2)"}.issubset(frame.columns):
        result = (
            pd.to_numeric(frame["Chip_T(R1)"], errors="coerce")
            + pd.to_numeric(frame["Chip_T(R2)"], errors="coerce")
        ) / 2.0
    else:
        raise PreprocessingError(
            "Cannot construct T_mean: need T_mean, Chip_T0_C/Chip_T1_C, "
            "or Chip_T(R1)/Chip_T(R2)."
        )
    return result.astype("float64")


def prepare_frame(raw: pd.DataFrame, source_name: str = "<dataframe>") -> pd.DataFrame:
    """Apply CSV cleanup and preserve the original UserLabel/Cycle segment keys."""
    frame = raw.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    if "Timestamp" not in frame.columns:
        raise PreprocessingError(f"{source_name}: missing Timestamp column.")
    if "UserLabel" not in frame.columns:
        raise PreprocessingError(f"{source_name}: missing UserLabel column.")

    frame["Timestamp"] = pd.to_numeric(frame["Timestamp"], errors="coerce")
    frame = frame.dropna(subset=["Timestamp"]).copy()
    frame = frame.sort_values("Timestamp", kind="mergesort")
    frame = frame.drop_duplicates(subset=["Timestamp"], keep="first").copy()

    def split_user_label(value: Any) -> tuple[str | None, str | None]:
        if _is_missing(value):
            return None, None
        parts = str(value).split(",", 1)
        label = parts[0].strip()
        embedded_cycle = parts[1].strip() if len(parts) > 1 else None
        return (label or None), embedded_cycle

    label_parts = frame["UserLabel"].map(split_user_label)
    frame["_segment_label"] = label_parts.map(lambda parts: parts[0])
    embedded_cycle = label_parts.map(lambda parts: parts[1])

    if "Cycle" in frame.columns:
        separate_cycle = frame["Cycle"].astype("object")
        cycle_raw = pd.Series(
            [
                separate if not _is_missing(separate) else embedded
                for separate, embedded in zip(separate_cycle.tolist(), embedded_cycle.tolist())
            ],
            index=frame.index,
            dtype="object",
        )
    else:
        cycle_raw = embedded_cycle
    frame["_cycle"] = cycle_raw.map(normalize_cycle)

    frame["T_mean"] = _mean_temperature(frame)

    # The documented default replaces unparseable/missing resistance readings
    # with the ADC upper limit and clips values before converting to conductance.
    for channel in CHANNELS:
        if channel not in frame.columns:
            frame[channel] = ADC_MAX
        numeric = pd.to_numeric(frame[channel], errors="coerce")
        frame[channel] = numeric.fillna(ADC_MAX).clip(lower=1.0, upper=ADC_MAX)

    frame = frame.dropna(subset=["T_mean"]).copy()
    frame = frame[
        frame["_segment_label"].notna()
        & frame["_cycle"].notna()
        & frame["_segment_label"].astype(str).str.len().gt(0)
    ].copy()
    if frame.empty:
        raise PreprocessingError(
            f"{source_name}: no rows left after UserLabel/Cycle/temperature cleanup."
        )

    return frame.reset_index(drop=True)

def read_measurement_csv(path: str | Path) -> pd.DataFrame:
    """Read the minimal set of columns required by the documented pipeline."""
    path = Path(path)
    last_error: Exception | None = None
    needed = {
        "Timestamp", "UserLabel", "Cycle", "T_mean",
        "Chip_T0_C", "Chip_T1_C", "Chip_T(R1)", "Chip_T(R2)",
        *CHANNELS,
    }
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            header = pd.read_csv(path, nrows=0, encoding=encoding, on_bad_lines="error")
            columns = [str(column).strip() for column in header.columns]
            usecols = [column for column in columns if column in needed]
            if "Timestamp" not in usecols or "UserLabel" not in usecols:
                raise PreprocessingError(f"{path.name}: required columns Timestamp/UserLabel are absent.")
            raw = pd.read_csv(
                path,
                usecols=usecols,
                encoding=encoding,
                low_memory=False,
                on_bad_lines="error",
            )
            return prepare_frame(raw, str(path))
        except Exception as exc:
            last_error = exc
    raise PreprocessingError(f"Cannot read {path}: {type(last_error).__name__}: {last_error}")


def _longest_run(mask: np.ndarray) -> tuple[int, int] | None:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    runs = np.split(indices, breaks)
    best = max(runs, key=len)
    # A true diff at i describes the interval between samples i and i+1.
    return int(best[0]), int(best[-1] + 1)


def _extract_direction(frame: pd.DataFrame, direction: str) -> pd.DataFrame:
    temperature = frame["T_mean"].to_numpy(dtype=np.float64)
    delta = np.diff(temperature)
    if direction == "heating":
        run = _longest_run(delta > DIRECTION_THRESHOLD_C)
    elif direction == "cooling":
        run = _longest_run(delta < -DIRECTION_THRESHOLD_C)
    else:
        raise ValueError(f"Unknown direction: {direction}")
    if run is None:
        raise PreprocessingError(f"No continuous {direction} segment found.")
    start, last_diff_index = run
    # Include both endpoint samples of the selected run of temperature changes.
    return frame.iloc[start:last_diff_index + 1].copy()

def _extract_direction_experimental(
    frame: pd.DataFrame,
    direction: str,
    selector: str,
) -> pd.DataFrame:
    """Select a per-sensor sweep using an explicitly experimental rule."""
    if selector == "baseline":
        return _extract_direction(frame, direction)
    if selector != "med11_t005_longest":
        raise ValueError(f"Unknown direction selector: {selector}")

    temperature = frame["T_mean"].to_numpy(dtype=np.float64)
    smoothed = (
        pd.Series(temperature)
        .rolling(window=11, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64)
    )
    delta = np.diff(smoothed)
    if direction == "heating":
        run = _longest_run(delta > 0.05)
    elif direction == "cooling":
        run = _longest_run(delta < -0.05)
    else:
        raise ValueError(f"Unknown direction: {direction}")
    if run is None:
        raise PreprocessingError(
            f"No continuous {direction} segment found with selector {selector}."
        )
    start, last_diff_index = run
    return frame.iloc[start:last_diff_index + 1].copy()


def _align_segment(frame: pd.DataFrame, direction: str) -> AlignedSegment:
    frame = frame[
        (frame["T_mean"] >= GRID_MIN_C) & (frame["T_mean"] <= GRID_MAX_C)
    ].copy()
    if len(frame) < 4:
        raise PreprocessingError(f"{direction}: fewer than four points in canonical temperature range.")

    temperature = frame["T_mean"].to_numpy(dtype=np.float64)
    resistance = frame[CHANNELS].to_numpy(dtype=np.float64).T
    conductance = 1.0 / np.clip(resistance, 1.0, ADC_MAX)
    conductance = np.clip(conductance, 0.0, 1.0)

    # The documented filter is applied to the temperature coordinate only.
    wn = FILTER_FC / (FILTER_FS / 2.0)
    b, a = butter(FILTER_ORDER, wn, btype="lowpass")
    if len(temperature) > 3 * max(len(a), len(b)):
        temperature = filtfilt(b, a, temperature)

    if direction == "cooling" and temperature[0] > temperature[-1]:
        temperature = temperature[::-1]
        conductance = conductance[:, ::-1]
    elif direction == "heating" and temperature[0] > temperature[-1]:
        temperature = temperature[::-1]
        conductance = conductance[:, ::-1]

    # Remove any residual non-increasing temperature points after filtering.
    # This is only a numerical monotonicity guard; channel values keep their
    # original corresponding samples.
    keep = [0]
    for index in range(1, len(temperature)):
        if temperature[index] > temperature[keep[-1]] + 1e-8:
            keep.append(index)
    temperature = temperature[keep]
    conductance = conductance[:, keep]
    if len(temperature) < 4:
        raise PreprocessingError(f"{direction}: fewer than four strictly increasing temperature points.")

    grid = np.linspace(GRID_MIN_C, GRID_MAX_C, GRID_POINTS, dtype=np.float64)
    mask = (grid >= temperature[0]) & (grid <= temperature[-1])
    output = np.zeros((len(CHANNELS), GRID_POINTS), dtype=np.float64)
    if int(mask.sum()) < 2:
        raise PreprocessingError(f"{direction}: temperature range does not overlap canonical grid.")
    for channel_index in range(len(CHANNELS)):
        interpolator = interp1d(
            temperature,
            conductance[channel_index],
            kind="cubic",
            bounds_error=True,
            assume_sorted=True,
        )
        output[channel_index, mask] = interpolator(grid[mask])

    return AlignedSegment(values=output.astype(np.float32), mask=mask.astype(bool))


def preprocess_frame(
    raw: pd.DataFrame,
    source_name: str = "<dataframe>",
    temperature_mapper: Any | None = None,
    direction_selector: str = "baseline",
    temperature_coordinate: str = "absolute",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert the first three ordered segments to (36, 100).

    Defaults preserve the reconstructed baseline exactly. Experimental options
    are per-sensor only: med11_t005_longest selects a sweep after a centered
    11-row median filter with a 0.05 C/sample directional threshold;
    temperature_coordinate='relative' maps that sweep's own range linearly
    onto the canonical interpolation grid.
    """
    if direction_selector not in {"baseline", "med11_t005_longest"}:
        raise ValueError(f"Unknown direction selector: {direction_selector}")
    if temperature_coordinate not in {"absolute", "relative"}:
        raise ValueError(f"Unknown temperature coordinate: {temperature_coordinate}")
    if temperature_mapper is not None and temperature_coordinate != "absolute":
        raise ValueError(
            "temperature_mapper cannot be combined with relative temperature coordinates."
        )

    frame = prepare_frame(raw, source_name)

    grouped: list[tuple[str, str, pd.DataFrame]] = []
    for (segment_label, cycle), group in frame.groupby(
        ["_segment_label", "_cycle"], sort=False, dropna=False
    ):
        grouped.append((str(segment_label), str(cycle), group))

    # The organizers' pipeline groups by (UserLabel, Cycle), then uses
    # segment indices 0, 1 and 2 as measurement cycles 1, 2 and 3.
    if len(grouped) < 3:
        observed = [(label, cycle) for label, cycle, _ in grouped]
        raise PreprocessingError(
            f"{source_name}: expected at least three ordered UserLabel/Cycle segments, "
            f"found {len(grouped)}: {observed}"
        )

    selected = grouped[:3]
    aligned: list[dict[str, AlignedSegment]] = []
    for segment_label, cycle, group in selected:
        segment: dict[str, AlignedSegment] = {}
        for direction in ("cooling", "heating"):
            # The baseline selector remains the default; experimental selectors
            # operate on this sensor's own full cleaned segment only.
            selected_direction = _extract_direction_experimental(
                group, direction, direction_selector
            )
            if temperature_coordinate == "relative":
                original_temperature = selected_direction["T_mean"].to_numpy(
                    dtype=np.float64
                )
                temp_min = float(np.min(original_temperature))
                temp_max = float(np.max(original_temperature))
                if not np.isfinite(temp_min + temp_max) or temp_max - temp_min <= 1e-8:
                    raise PreprocessingError(
                        f"{source_name}: cannot normalize {direction} sweep with zero temperature span."
                    )
                mapped_temperature = GRID_MIN_C + (
                    (original_temperature - temp_min)
                    / (temp_max - temp_min)
                ) * (GRID_MAX_C - GRID_MIN_C)
                selected_direction = selected_direction.copy()
                selected_direction["T_mean"] = mapped_temperature
            if temperature_mapper is not None:
                original_temperature = selected_direction["T_mean"].to_numpy(
                    dtype=np.float64
                )
                mapped_temperature = np.asarray(
                    temperature_mapper(original_temperature, direction),
                    dtype=np.float64,
                )
                if mapped_temperature.shape != original_temperature.shape:
                    raise PreprocessingError(
                        f"{source_name}: temperature mapper returned shape "
                        f"{mapped_temperature.shape}, expected {original_temperature.shape}."
                    )
                if not np.isfinite(mapped_temperature).all():
                    raise PreprocessingError(
                        f"{source_name}: temperature mapper returned non-finite values."
                    )
                selected_direction = selected_direction.copy()
                selected_direction["T_mean"] = mapped_temperature
            segment[direction] = _align_segment(selected_direction, direction)
        aligned.append(segment)

    blocks = []
    for direction in ("cooling", "heating"):
        first = aligned[0][direction]
        second = aligned[1][direction]
        third = aligned[2][direction]
        common_mask = first.mask & second.mask & third.mask
        compensated = (first.values + third.values) / 2.0 - second.values
        compensated[:, ~common_mask] = 0.0
        block = np.vstack([compensated, common_mask.astype(np.float32)[None, :]])
        blocks.append(block)

    features = np.vstack(blocks).astype(np.float32)
    if features.shape != (36, 100):
        raise PreprocessingError(f"{source_name}: expected (36, 100), got {features.shape}.")
    if not np.isfinite(features).all():
        raise PreprocessingError(f"{source_name}: feature tensor contains NaN or infinity.")

    segment_order = [
        f"{label} [Cycle {cycle}]" for label, cycle, _ in selected
    ]
    metadata = {
        "segment_order": segment_order,
        "cycle_values": [cycle for _, cycle, _ in selected],
        "segment_labels": [label for label, _, _ in selected],
        "extra_segment_groups_ignored": max(0, len(grouped) - 3),
        "direction_selector": direction_selector,
        "temperature_coordinate": temperature_coordinate,
        "rows_after_cleanup": int(len(frame)),
        "segment_rows": {
            f"{label} [Cycle {cycle}]": int(len(group))
            for label, cycle, group in selected
        },
        "cooling_valid_grid_points": int(blocks[0][-1].sum()),
        "heating_valid_grid_points": int(blocks[1][-1].sum()),
    }
    return features, metadata

def preprocess_csv(
    path: str | Path,
    temperature_mapper: Any | None = None,
    direction_selector: str = "baseline",
    temperature_coordinate: str = "absolute",
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = read_measurement_csv(path)
    return preprocess_frame(
        raw,
        str(path),
        temperature_mapper=temperature_mapper,
        direction_selector=direction_selector,
        temperature_coordinate=temperature_coordinate,
    )
