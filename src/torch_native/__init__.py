"""Native PyTorch components for the final MOX train/inference pipeline."""

from src.torch_native.contracts import (
    CLASS_COUNT,
    CLASS_NAMES,
    INPUT_SHAPE,
    MASK_ROWS,
    SIGNAL_ROWS,
    encode_labels,
    pack_class_order,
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
    load_sensor_by_reference,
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
from src.torch_native.dataset import (
    SourceTrainBatch,
    TargetTestBatch,
    load_source_train_batch,
    load_target_test_batch,
)
from src.torch_native.inference import (
    TransferInferenceResult,
    run_transfer_inference,
)
from src.torch_native.paired_transfer import (
    PairedTransferInferenceResult,
    PairedTransferPlan,
    build_paired_transfer_plan,
    evaluate_paired_transfer_result,
    load_paired_source_train_batch,
    load_paired_target_test_batch,
    run_paired_transfer_inference,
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

from src.torch_native.preprocessing import (
    DEFAULT_PREPROCESSING_SPEC,
    CompensatedBlock,
    InterpolatedSegment,
    PreprocessingSpec,
    PreprocessingSpecError,
    SweepBounds,
    assemble_feature_sample,
    butterworth_filter_temperature,
    butterworth_first_order_coefficients,
    compensate_three_segments,
    cubic_spline_interpolate,
    interpolate_resistance_segment,
    find_longest_directional_sweep,
    resistance_to_conductance,
    select_sweep,
)


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "CHECKPOINT_SCHEMA_VERSION",
    "CLASS_COUNT",
    "CLASS_NAMES",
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
    "SourceTrainBatch",
    "TargetTestBatch",
    "TransferInferenceResult",
    "PairedTransferPlan",
    "PairedTransferInferenceResult",
    "NormalizerState",
    "apply_normalizer",
    "build_confusion_matrix",
    "compute_classification_metrics",
    "encode_labels",
    "pack_class_order",
    "fit_normalizer",
    "load_sensor_by_reference",
    "load_sensor_from_manifest",
    "load_sensor_tensor",
    "read_feature_manifest",
    "read_fold_assignments",
    "load_source_train_batch",
    "load_target_test_batch",
    "run_transfer_inference",
    "build_paired_transfer_plan",
    "load_paired_source_train_batch",
    "load_paired_target_test_batch",
    "run_paired_transfer_inference",
    "evaluate_paired_transfer_result",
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
    "DEFAULT_PREPROCESSING_SPEC",
    "CompensatedBlock",
    "InterpolatedSegment",
    "PreprocessingSpec",
    "PreprocessingSpecError",
    "SweepBounds",
    "assemble_feature_sample",
    "butterworth_filter_temperature",
    "butterworth_first_order_coefficients",
    "compensate_three_segments",
    "cubic_spline_interpolate",
    "interpolate_resistance_segment",
    "find_longest_directional_sweep",
    "resistance_to_conductance",
    "select_sweep",
]
