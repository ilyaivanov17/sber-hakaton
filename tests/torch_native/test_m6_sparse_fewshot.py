from __future__ import annotations

import inspect
import unittest

import torch
from torch import nn

from src.torch_native.m6_fewshot import (
    M6Config,
    fit_sparse_fewshot_head,
    sparse_prototype_predict,
    validate_sparse_fewshot_split,
)


class TinyHeadModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(7, 7)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class TestSparseFewShot(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(61)
        self.source_labels = torch.arange(7, dtype=torch.long).repeat_interleave(3)
        self.source_embeddings = torch.randn(21, 7) * 0.02
        self.source_embeddings[torch.arange(21), self.source_labels] += 2.0
        self.source_ids = [f"source-{i}" for i in range(21)]
        self.all_target_ids = [f"target-{i}" for i in range(9)]

    def test_sparse_split_accepts_one_analyte_and_exact_complement(self) -> None:
        validate_sparse_fewshot_split(
            self.all_target_ids,
            ["target-0", "target-1"],
            self.all_target_ids[2:],
            torch.tensor([3, 3], dtype=torch.long),
            self.source_labels,
        )

    def test_sparse_split_rejects_overlap_missing_eval_and_missing_source_class(self) -> None:
        with self.assertRaises(ValueError):
            validate_sparse_fewshot_split(
                self.all_target_ids,
                ["target-0"],
                ["target-0", *self.all_target_ids[1:]],
                torch.tensor([2]),
                self.source_labels,
            )
        with self.assertRaises(ValueError):
            validate_sparse_fewshot_split(
                self.all_target_ids,
                ["target-0"],
                self.all_target_ids[2:],
                torch.tensor([2]),
                self.source_labels,
            )
        with self.assertRaises(ValueError):
            validate_sparse_fewshot_split(
                self.all_target_ids,
                ["target-0"],
                self.all_target_ids[1:],
                torch.tensor([2]),
                self.source_labels[self.source_labels != 6],
            )

    def test_sparse_prototypes_fall_back_to_source_for_unseen_classes(self) -> None:
        target_cal = self.source_embeddings[[6]]
        target_labels = torch.tensor([2], dtype=torch.long)
        eval_embeddings = torch.stack(
            [self.source_embeddings[0], self.source_embeddings[6], self.source_embeddings[12]]
        )
        predictions = sparse_prototype_predict(
            self.source_embeddings,
            self.source_labels,
            target_cal,
            target_labels,
            eval_embeddings,
            source_weight=0.5,
        )
        self.assertEqual(predictions.tolist(), [0, 2, 4])

    def test_sparse_head_fits_with_one_target_class_only(self) -> None:
        calibration_embeddings = torch.randn(2, 7)
        calibration_labels = torch.tensor([4, 4], dtype=torch.long)
        calibration_ids = ["target-0", "target-1"]
        evaluation_ids = self.all_target_ids[2:]
        head = fit_sparse_fewshot_head(
            self.source_embeddings,
            self.source_labels,
            self.source_ids,
            calibration_embeddings,
            calibration_labels,
            calibration_ids,
            evaluation_ids,
            self.all_target_ids,
            base_model=TinyHeadModel(),
            config=M6Config(head_epochs=2, head_lr=1e-2),
            seed=61,
        )
        self.assertIsInstance(head, nn.Linear)
        self.assertEqual(tuple(head.weight.shape), (7, 7))
        self.assertTrue(bool(torch.isfinite(head.weight).all().item()))

    def test_sparse_head_api_does_not_accept_eval_features_or_labels(self) -> None:
        parameters = set(inspect.signature(fit_sparse_fewshot_head).parameters)
        self.assertNotIn("target_eval_features", parameters)
        self.assertNotIn("target_eval_labels", parameters)
        self.assertIn("target_evaluation_ids", parameters)


if __name__ == "__main__":
    unittest.main()
