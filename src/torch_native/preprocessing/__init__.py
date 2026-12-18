"""Torch-native MOX preprocessing primitives."""
from src.torch_native.preprocessing.normalization import (
    CHANNEL_NAMES,
    RawMeasurementRecord,
    RawRowIssue,
    RawRowNormalizationError,
    RawRowNormalizationResult,
    RawRowNormalizationSummary,
    normalize_raw_measurement_csv,
    normalize_raw_measurement_rows,
)
from src.torch_native.preprocessing.csv_reader import (
    RawCSVReadError,
    RawCSVReadResult,
    RawCSVInspectionResult,
    inspect_raw_measurement_csv,
    read_raw_measurement_csv,
    validate_raw_measurement_columns,
)
from src.torch_native.preprocessing.filtering import (
    butterworth_filter_temperature,
    butterworth_first_order_coefficients,
)
from src.torch_native.preprocessing.interpolation import (
    InterpolatedSegment,
    cubic_spline_interpolate,
    interpolate_resistance_segment,
)
from src.torch_native.preprocessing.features import (
    CompensatedBlock,
    assemble_feature_sample,
    compensate_three_segments,
    resistance_to_conductance,
)
from src.torch_native.preprocessing.segmentation import (
    SweepBounds,
    find_longest_directional_sweep,
    select_sweep,
)
from src.torch_native.preprocessing.spec import (
    DEFAULT_PREPROCESSING_SPEC,
    PreprocessingSpec,
    PreprocessingSpecError,
)

__all__ = [
    "CompensatedBlock",
    "InterpolatedSegment",
    "DEFAULT_PREPROCESSING_SPEC",
    "PreprocessingSpec",
    "PreprocessingSpecError",
    "CHANNEL_NAMES",
    "RawMeasurementRecord",
    "RawRowIssue",
    "RawRowNormalizationError",
    "RawRowNormalizationResult",
    "RawRowNormalizationSummary",
    "normalize_raw_measurement_csv",
    "normalize_raw_measurement_rows",
    "RawCSVReadError",
    "RawCSVReadResult",
    "RawCSVInspectionResult",
    "inspect_raw_measurement_csv",
    "SweepBounds",
    "assemble_feature_sample",
    "butterworth_filter_temperature",
    "butterworth_first_order_coefficients",
    "compensate_three_segments",
    "cubic_spline_interpolate",
    "interpolate_resistance_segment",
    "find_longest_directional_sweep",
    "resistance_to_conductance",
    "read_raw_measurement_csv",
    "validate_raw_measurement_columns",
    "select_sweep",
]
