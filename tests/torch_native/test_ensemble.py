from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import torch

from src.torch_native.ensemble import (
    align_probability_roster,
    build_ensemble_weight_manifest,
    load_ensemble_weight_manifest,
    save_ensemble_weight_manifest,
    select_source_oof_weights,
    validate_ensemble_weight_manifest,
    deterministic_hard_vote,
    validate_probability_matrix,
    weighted_soft_vote,
)


class TestReusableEnsembleFusion(unittest.TestCase):
    def test_alignment_reorders_each_member_by_sample_id(self) -> None:
        canonical = ["s1", "s2", "s3"]
        first = torch.eye(7)[:3]
        order = [2, 0, 1]
        second_ids = [canonical[index] for index in order]
        second = first[order]
        aligned = align_probability_roster(
            {
                "A": (canonical, first),
                "B": (second_ids, second),
            },
            canonical,
        )
        self.assertTrue(torch.equal(aligned["A"], aligned["B"]))
        self.assertTrue(torch.equal(aligned["B"], first))

    def test_alignment_rejects_duplicate_or_mismatched_ids(self) -> None:
        probs = torch.eye(7)[:2]
        with self.assertRaises(ValueError):
            align_probability_roster({"A": (["s1", "s1"], probs)}, ["s1", "s2"])
        with self.assertRaises(ValueError):
            align_probability_roster({"A": (["s1", "s3"], probs)}, ["s1", "s2"])
        with self.assertRaises(ValueError):
            align_probability_roster({"A": (["s1", "s2"], probs)}, ["s1", "s1"])

    def test_weighted_soft_vote_respects_frozen_weights(self) -> None:
        a = torch.tensor([[0.7, 0.2, 0.1] + [0.0] * 4])
        b = torch.tensor([[0.1, 0.2, 0.7] + [0.0] * 4])
        fused, predicted = weighted_soft_vote({"A": a, "B": b}, {"A": 0.75, "B": 0.25})
        self.assertTrue(torch.allclose(fused[0, :3], torch.tensor([0.55, 0.2, 0.25]), atol=1e-7))
        self.assertEqual(predicted.tolist(), [0])
        self.assertAlmostEqual(float(fused.sum().item()), 1.0, places=6)

    def test_weighted_soft_vote_rejects_invalid_weights(self) -> None:
        probs = {"A": torch.eye(7)[:2], "B": torch.eye(7)[:2]}
        for weights in (
            {"A": 0.5},
            {"A": 0.5, "B": 0.4},
            {"A": -0.1, "B": 1.1},
            {"A": float("nan"), "B": 1.0},
            {"A": 0.0, "B": 0.0},
        ):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                weighted_soft_vote(probs, weights)

    def test_weighted_soft_vote_rejects_shape_or_probability_errors(self) -> None:
        with self.assertRaises(ValueError):
            weighted_soft_vote(
                {"A": torch.eye(7)[:2], "B": torch.eye(7)[:3]},
                {"A": 0.5, "B": 0.5},
            )
        with self.assertRaises(ValueError):
            validate_probability_matrix(torch.tensor([[0.2, 0.2]]), expected_classes=2)
        with self.assertRaises(ValueError):
            validate_probability_matrix(torch.tensor([[0.5, -0.5, 1.0]]), expected_classes=3)

    def test_hard_vote_uses_declared_priority_for_ties(self) -> None:
        predictions = {
            "M0": torch.tensor([1, 2, 3]),
            "M7": torch.tensor([2, 2, 4]),
            "M10": torch.tensor([2, 3, 3]),
        }
        result = deterministic_hard_vote(predictions, ("M0", "M10", "M7"))
        self.assertEqual(result.tolist(), [2, 2, 3])

    def test_hard_vote_rejects_invalid_class_indices_and_priority(self) -> None:
        with self.assertRaises(ValueError):
            deterministic_hard_vote({"A": torch.tensor([7])}, ("A",))
        with self.assertRaises(ValueError):
            deterministic_hard_vote({"A": torch.tensor([0]), "B": torch.tensor([1])}, ("A",))
        with self.assertRaises(ValueError):
            deterministic_hard_vote({"A": torch.tensor([0.0])}, ("A",))


    def _weight_manifest(self):
        digest = "a" * 64
        return build_ensemble_weight_manifest(
            weights={"M0": 0.6, "M10": 0.4},
            model_artifact_sha256={"M0": "b" * 64, "M10": "c" * 64},
            task_identity={
                "pack": "Pack_1",
                "class_order": [f"Pack_1::{name}" for name in (
                    "air", "Analyte_1", "Analyte_2", "Analyte_3",
                    "Analyte_4", "Analyte_5", "Analyte_6"
                )],
                "source_sensor": "A",
                "preprocessing_version": "synthetic-v1",
            },
            source_validation_roster_sha256=digest,
            source_fold_manifest_sha256="d" * 64,
            oof_prediction_sha256="e" * 64,
            selection_method="predeclared_grid_search",
            selection_objective="mean_source_inner_fold_balanced_accuracy",
            selection_seed=42,
            code_revision="synthetic-test-revision",
        )

    def test_weight_manifest_roundtrip_and_hash_binding(self) -> None:
        manifest = self._weight_manifest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.json"
            save_ensemble_weight_manifest(path, manifest)
            loaded = load_ensemble_weight_manifest(
                path,
                expected_task_identity=manifest["task_identity"],
                expected_model_artifact_sha256=manifest["model_artifact_sha256"],
            )
            self.assertEqual(loaded["weights"], {"M0": 0.6, "M10": 0.4})
            with self.assertRaises(FileExistsError):
                save_ensemble_weight_manifest(path, manifest)
            with self.assertRaises(ValueError):
                load_ensemble_weight_manifest(
                    path,
                    expected_task_identity=manifest["task_identity"],
                    expected_model_artifact_sha256={"M0": "f" * 64, "M10": "c" * 64},
                )

    def test_weight_manifest_rejects_target_or_eval_leakage_claims(self) -> None:
        manifest = self._weight_manifest()
        invalid = dict(manifest)
        invalid_selection = dict(manifest["selection"])
        invalid_selection["target_data_used"] = True
        invalid["selection"] = invalid_selection
        with self.assertRaises(ValueError):
            validate_ensemble_weight_manifest(
                invalid,
                expected_task_identity=manifest["task_identity"],
                expected_model_artifact_sha256=manifest["model_artifact_sha256"],
            )
        invalid = dict(manifest)
        invalid["oof_prediction_sha256"] = "not-a-hash"
        with self.assertRaises(ValueError):
            validate_ensemble_weight_manifest(
                invalid,
                expected_task_identity=manifest["task_identity"],
                expected_model_artifact_sha256=manifest["model_artifact_sha256"],
            )


    def test_weight_manifest_rejects_invalid_member_and_class_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "member names"):
            build_ensemble_weight_manifest(
                weights={"": 1.0},
                model_artifact_sha256={"": "b" * 64},
                task_identity={
                    "pack": "Pack_1",
                    "class_order": [f"Pack_1::{index}" for index in range(7)],
                    "source_sensor": "A",
                    "preprocessing_version": "synthetic-v1",
                },
                source_validation_roster_sha256="a" * 64,
                source_fold_manifest_sha256="c" * 64,
                oof_prediction_sha256="d" * 64,
                selection_method="synthetic",
                selection_objective="synthetic",
                selection_seed=1,
                code_revision="synthetic",
            )

        invalid = self._weight_manifest()
        invalid["task_identity"] = dict(invalid["task_identity"])
        invalid["task_identity"]["class_order"] = [0, 1, 2, 3, 4, 5, 6]
        with self.assertRaisesRegex(ValueError, "task identity mismatch"):
            validate_ensemble_weight_manifest(
                invalid,
                expected_task_identity=self._weight_manifest()["task_identity"],
                expected_model_artifact_sha256=self._weight_manifest()["model_artifact_sha256"],
            )

    def test_weight_manifest_rejects_extra_member_hash_and_non_json_numbers(self) -> None:
        manifest = self._weight_manifest()
        invalid = dict(manifest)
        invalid["model_artifact_sha256"] = dict(manifest["model_artifact_sha256"])
        invalid["model_artifact_sha256"]["unexpected"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "rosters must exactly match"):
            validate_ensemble_weight_manifest(
                invalid,
                expected_task_identity=manifest["task_identity"],
                expected_model_artifact_sha256=manifest["model_artifact_sha256"],
            )

        invalid = dict(manifest)
        invalid["weights"] = dict(manifest["weights"])
        invalid["weights"]["M0"] = float("nan")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_ensemble_weight_manifest(Path(directory) / "nan.json", invalid)

    def test_source_oof_selector_prefers_perfect_member_and_is_deterministic(self) -> None:
        labels = torch.arange(7, dtype=torch.long).repeat(2)
        ids = [f"source-{index}" for index in range(14)]
        folds = ["fold-1"] * 7 + ["fold-2"] * 7
        perfect = torch.nn.functional.one_hot(labels, num_classes=7).float()
        wrong_labels = (labels + 1) % 7
        wrong = torch.nn.functional.one_hot(wrong_labels, num_classes=7).float()
        roster = {
            "M0": (ids, perfect),
            "M1": (ids, wrong),
        }
        first = select_source_oof_weights(roster, ids, labels, folds, grid_step=0.1)
        second = select_source_oof_weights(roster, ids, labels, folds, grid_step=0.1)
        self.assertEqual(first, second)
        self.assertEqual(first["weights"], {"M0": 1.0, "M1": 0.0})
        self.assertAlmostEqual(float(first["selection_score"]), 1.0)
        self.assertFalse(first["score_is_unbiased_estimate"])
        self.assertTrue(first["requires_outer_evaluation"])

    def test_source_oof_selector_rejects_single_fold_or_incomplete_roster(self) -> None:
        labels = torch.arange(7, dtype=torch.long)
        ids = [f"source-{index}" for index in range(7)]
        probs = torch.nn.functional.one_hot(labels, num_classes=7).float()
        with self.assertRaises(ValueError):
            select_source_oof_weights({"M0": (ids, probs)}, ids, labels, ["fold"] * 7)
        with self.assertRaises(ValueError):
            select_source_oof_weights(
                {"M0": (ids[:-1], probs[:-1])}, ids, labels, ["f1"] * 3 + ["f2"] * 4
            )


if __name__ == "__main__":
    unittest.main()
