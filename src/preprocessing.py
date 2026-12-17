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
    """Apply the documented CSV cleanup and extract phase/cycle columns."""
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

    label_parts = frame["UserLabel"].astype("object").map(
        lambda value: str(value).split(",", 1) if not _is_missing(value) else []
    )
    phase_raw = label_parts.map(lambda parts: parts[0].strip() if parts else None)
    embedded_cycle = label_parts.map(
        lambda parts: parts[1].strip() if len(parts) > 1 else None
    )

    separate_cycle = (
        frame["Cycle"].astype("object")
        if "Cycle" in frame.columns
        else pd.Series([None] * len(frame), index=frame.index, dtype="object")
    )
    if any(not _is_missing(value) for value in separate_cycle.tolist()):
        cycle_raw = separate_cycle
    else:
        cycle_raw = embedded_cycle

    frame["_phase"] = phase_raw.map(normalize_phase)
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
        (frame["_phase"] != "unknown")
        & frame["_cycle"].notna()
        & (frame["_cycle"].astype(str).str.len() > 0)
    ].copy()
    if frame.empty:
        raise PreprocessingError(f"{source_name}: no rows left after label/temperature cleanup.")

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


def preprocess_frame(raw: pd.DataFrame, source_name: str = "<dataframe>") -> tuple[np.ndarray, dict[str, Any]]:
    """Convert one measurement DataFrame to the documented (36, 100) tensor."""
    frame = prepare_frame(raw, source_name)

    grouped: list[tuple[str, str, pd.DataFrame]] = []
    for (phase, cycle), group in frame.groupby(["_phase", "_cycle"], sort=False, dropna=False):
        if phase != "unknown" and cycle is not None:
            grouped.append((str(phase), str(cycle), group))

    observed_phases = [phase for phase, _, _ in grouped]
    if tuple(observed_phases) != PHASE_ORDER:
        raise PreprocessingError(
            f"{source_name}: expected phase groups in order {PHASE_ORDER}, got {tuple(observed_phases)}. "
            "Check UserLabel parsing/order before using this measurement."
        )

    aligned: dict[str, dict[str, AlignedSegment]] = {}
    cycles = []
    for phase, cycle, group in grouped:
        cycles.append(cycle)
        aligned[phase] = {}
        for direction in ("cooling", "heating"):
            segment = _extract_direction(group, direction)
            aligned[phase][direction] = _align_segment(segment, direction)

    blocks = []
    for direction in ("cooling", "heating"):
        air = aligned["air"][direction]
        analyte = aligned["analyte"][direction]
        purge = aligned["purge"][direction]
        common_mask = air.mask & analyte.mask & purge.mask
        compensated = (air.values + purge.values) / 2.0 - analyte.values
        compensated[:, ~common_mask] = 0.0
        block = np.vstack([compensated, common_mask.astype(np.float32)[None, :]])
        blocks.append(block)

    features = np.vstack(blocks).astype(np.float32)
    if features.shape != (36, 100):
        raise PreprocessingError(f"{source_name}: expected (36, 100), got {features.shape}.")
    if not np.isfinite(features).all():
        raise PreprocessingError(f"{source_name}: feature tensor contains NaN or infinity.")

    metadata = {
        "phase_order": list(observed_phases),
        "cycle_values": cycles,
        "rows_after_cleanup": int(len(frame)),
        "segment_rows": {
            phase: int(len(group))
            for phase, _, group in grouped
        },
        "cooling_valid_grid_points": int(blocks[0][-1].sum()),
        "heating_valid_grid_points": int(blocks[1][-1].sum()),
    }
    return features, metadata


def preprocess_csv(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    raw = read_measurement_csv(path)
    return preprocess_frame(raw, str(path))
