"""Torch-native MOX preprocessing primitives."""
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
    "DEFAULT_PREPROCESSING_SPEC",
    "PreprocessingSpec",
    "PreprocessingSpecError",
    "SweepBounds",
    "assemble_feature_sample",
    "compensate_three_segments",
    "find_longest_directional_sweep",
    "resistance_to_conductance",
    "select_sweep",
]
