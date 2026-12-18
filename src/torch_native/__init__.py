"""Native PyTorch components for the final MOX train/inference pipeline."""

from src.torch_native.contracts import (
    CLASS_COUNT,
    INPUT_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
    encode_labels,
    validate_feature_batch,
    validate_feature_sample,
    validate_label_tensor,
)
from src.torch_native.metrics import (
    ClassificationMetrics,
    build_confusion_matrix,
    compute_classification_metrics,
)
from src.torch_native.normalization import (
    NormalizerState,
    apply_normalizer,
    fit_normalizer,
)

__all__ = [
    "CLASS_COUNT",
    "INPUT_SHAPE",
    "MASK_ROWS",
    "SIGNAL_ROWS",
    "ClassificationMetrics",
    "NormalizerState",
    "apply_normalizer",
    "build_confusion_matrix",
    "compute_classification_metrics",
    "encode_labels",
    "fit_normalizer",
    "validate_feature_batch",
    "validate_feature_sample",
    "validate_label_tensor",
]
