from __future__ import annotations

import unittest

from scripts.audit_calibration_provenance import AUDIT_FILES, audit_source_bundle


def _bundle() -> dict[str, str]:
    return {
        "src/torch_native/dataset.py": """
from dataclasses import dataclass
@dataclass(frozen=True)
class TargetTestBatch:
    sample_ids: tuple[str, ...]
    features: object
    feature_masks: object
""",
        "src/torch_native/adaptation_protocol.py": """
from dataclasses import dataclass
@dataclass(frozen=True)
class CalibrationSplit:
    calibration_pool_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
def validate_split(a, b):
    if set(a).intersection(set(b)):
        raise ValueError('overlap')
def select_other_packs(a):
    return ()
""",
        "src/torch_native/m6_fewshot.py": """
def fit_sparse_fewshot_head(source_embeddings, target_calibration_embeddings,
                            target_calibration_labels, calibration_ids):
    return None
""",
        "src/torch_native/checkpoint_inference.py": """
from dataclasses import dataclass
@dataclass(frozen=True)
class ProbabilityPrediction:
    probabilities: object
    probability_status: str = "softmax_uncalibrated"
""",
        "src/torch_native/inference_pipeline.py": """
def fuse_probability_predictions(predictions, weights):
    if predictions[0].probability_status != predictions[1].probability_status:
        raise ValueError()
    aligned = align_probability_roster(predictions)
    return aligned
""",
        "src/torch_native/deployment.py": """
def save_fewshot_head_artifact(): pass
def load_fewshot_head_artifact(): pass
fit_provenance = None
calibration_roster_sha256 = None
checkpoint_sha256 = None
""",
        "src/torch_native/q40_protocol.py": """
Q40_UNVERIFIED = "Q40_UNVERIFIED"
# policy validated object intentionally not implemented
""",
    }


class TestCalibrationProvenanceAudit(unittest.TestCase):
    def test_complete_static_contract_reports_open_gates_as_warning(self):
        report = audit_source_bundle(_bundle())
        self.assertEqual(report["status"], "WARNING")
        self.assertEqual(report["summary"]["blocked"], 0)
        codes = {item["code"]: item["status"] for item in report["checks"]}
        self.assertEqual(codes["TARGET_BATCH_LABEL_FREE"], "PASS")
        self.assertEqual(codes["FEWSHOT_EVALUATION_INPUT_SEPARATION"], "PASS")
        self.assertEqual(codes["PROBABILITY_CALIBRATION_STATUS"], "PASS")
        self.assertEqual(codes["ENSEMBLE_PROVENANCE_ALIGNMENT"], "PASS")
        self.assertEqual(codes["Q40_ELIGIBILITY_PROVENANCE"], "WARNING")

    def test_target_batch_labels_are_blocked(self):
        bundle = _bundle()
        bundle["src/torch_native/dataset.py"] = bundle["src/torch_native/dataset.py"].replace(
            "feature_masks: object", "feature_masks: object" + chr(10) + "    labels: object"
        )
        report = audit_source_bundle(bundle)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("TARGET_BATCH_LABEL_LEAKAGE", {item["code"] for item in report["checks"]})

    def test_fewshot_fit_must_not_accept_evaluation_inputs(self):
        bundle = _bundle()
        bundle["src/torch_native/m6_fewshot.py"] = """
def fit_sparse_fewshot_head(source_embeddings, target_calibration_labels,
                            evaluation_features):
    return None
"""
        report = audit_source_bundle(bundle)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("FEWSHOT_EVALUATION_INPUT_LEAKAGE", {item["code"] for item in report["checks"]})

    def test_uncalibrated_probability_status_is_required(self):
        bundle = _bundle()
        bundle["src/torch_native/checkpoint_inference.py"] = """
class ProbabilityPrediction:
    probabilities: object
"""
        report = audit_source_bundle(bundle)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("PROBABILITY_CALIBRATION_STATUS", {item["code"] for item in report["checks"]})

    def test_ensemble_must_check_status_and_sample_roster(self):
        bundle = _bundle()
        bundle["src/torch_native/inference_pipeline.py"] = """
def fuse_probability_predictions(predictions, weights):
    return weighted_soft_vote(predictions, weights)
"""
        report = audit_source_bundle(bundle)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("ENSEMBLE_PROVENANCE_ALIGNMENT", {item["code"] for item in report["checks"]})

    def test_fewshot_artifact_must_bind_provenance(self):
        bundle = _bundle()
        bundle["src/torch_native/deployment.py"] = """
def save_fewshot_head_artifact(): pass
def load_fewshot_head_artifact(): pass
"""
        report = audit_source_bundle(bundle)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("FEWSHOT_RELEASE_PROVENANCE", {item["code"] for item in report["checks"]})

    def test_missing_source_files_fail_closed(self):
        report = audit_source_bundle({})
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("SOURCE_FILES_MISSING", {item["code"] for item in report["checks"]})

    def test_audit_file_inventory_is_stable(self):
        self.assertEqual(len(AUDIT_FILES), 7)
        self.assertEqual(len(set(AUDIT_FILES)), 7)


if __name__ == "__main__":
    unittest.main()
