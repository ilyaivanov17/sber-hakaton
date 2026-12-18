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
from src.torch_native.io import (
    CACHE_SCHEMA_VERSION,
    MANIFEST_FIELDS,
    load_sensor_from_manifest,
    load_sensor_tensor,
    read_feature_manifest,
    save_sensor_tensor,
    sensor_feature_relative_path,
    validate_feature_manifest_rows,
    write_feature_manifest,
)
from src.torch_native.folds import (
    FOLD_ASSIGNMENT_FIELDS,
    FoldPlan,
    read_fold_assignments,
)
from src.torch_native.model import (
    DEFAULT_DROPOUT,
    HIDDEN_FEATURES,
    INPUT_FEATURE_COUNT,
    MLPClassifier,
    predict_classes,
)

from src.torch_native.normalization import (
    NormalizerState,
    apply_normalizer,
    fit_normalizer,
)

from src.torch_native.training import (
    EpochRecord,
    TrainingConfig,
    TrainingResult,
    train_source_model,
)

from src.torch_native.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_training_checkpoint,
    save_training_checkpoint,
)


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "CHECKPOINT_SCHEMA_VERSION",
    "CLASS_COUNT",
    "FOLD_ASSIGNMENT_FIELDS",
    "DEFAULT_DROPOUT",
    "EpochRecord",
    "TrainingConfig",
    "TrainingResult",
    "HIDDEN_FEATURES",
    "INPUT_FEATURE_COUNT",
    "MLPClassifier",
    "INPUT_SHAPE",
    "MANIFEST_FIELDS",
    "MASK_ROWS",
    "SIGNAL_ROWS",
    "ClassificationMetrics",
    "FoldPlan",
    "NormalizerState",
    "apply_normalizer",
    "build_confusion_matrix",
    "compute_classification_metrics",
    "encode_labels",
    "fit_normalizer",
    "load_sensor_from_manifest",
    "load_sensor_tensor",
    "read_feature_manifest",
    "read_fold_assignments",
    "predict_classes",
    "train_source_model",
    "load_training_checkpoint",
    "save_training_checkpoint",
    "save_sensor_tensor",
    "sensor_feature_relative_path",
    "validate_feature_manifest_rows",
    "write_feature_manifest",
    "validate_feature_batch",
    "validate_feature_sample",
    "validate_label_tensor",
]
