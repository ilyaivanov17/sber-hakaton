from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_m12_ensemble import class_metrics, hard_vote, simple_class, soft_vote  # noqa: E402


class TestM12Ensemble(unittest.TestCase):
    def test_simple_class_and_class_metrics(self) -> None:
        self.assertEqual(simple_class("Pack_2::Analyte_5"), "Analyte_5")
        y_true = [0, 1, 2, 3, 4, 5, 6]
        y_pred = [0, 1, 2, 3, 4, 5, 0]
        result = class_metrics(y_true, y_pred)
        self.assertEqual(len(result["per_class_recall"]), 7)
        self.assertAlmostEqual(result["per_class_recall"][6], 0.0)
        self.assertEqual(sum(result["support"]), 7)

    def test_hard_vote_majority_and_tie_priority(self) -> None:
        preds = {
            "M0": [1, 1, 2, 3],
            "M7": [1, 2, 2, 4],
            "M10": [2, 2, 3, 5],
        }
        all_three = hard_vote(preds, ("M0", "M7", "M10"))
        # row0 tie 1,1,2 -> M0 priority; row1 2,2,1 -> 2; row2 2,2,3 -> 2;
        # row3 3,4,5 -> no majority -> M0 priority.
        self.assertEqual(list(all_three), [1, 2, 2, 3])
        pair = hard_vote(preds, ("M7", "M10"))
        # row0 tie 1 vs 2 -> M10 priority; row1 both 2; row2 tie 2 vs 3 -> M10;
        # row3 tie 4 vs 5 -> M10.
        self.assertEqual(list(pair), [2, 2, 3, 5])
        m0_m10 = hard_vote(preds, ("M0", "M10"))
        # Two-model hard vote ties follow priority M0 > M10.
        self.assertEqual(list(m0_m10), [1, 1, 2, 3])

    def test_soft_vote_equal_weight_and_one_hot_m7(self) -> None:
        probs = {
            "M0": [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
            "M7": [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "M10": [[0.6, 0.3, 0.1], [0.2, 0.1, 0.7]],
        }
        self.assertEqual(list(soft_vote(probs, ("M0", "M10"))), [0, 2])
        self.assertEqual(list(soft_vote(probs, ("M0", "M7", "M10"))), [1, 2])
        self.assertEqual(list(soft_vote(probs, ("M7",))), [1, 2])

    def test_soft_vote_is_normalization_invariant(self) -> None:
        probs = {
            "M0": [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
            "M10": [[0.6, 0.3, 0.1], [0.2, 0.1, 0.7]],
        }
        scaled = {name: [[10.0 * v for v in row] for row in rows] for name, rows in probs.items()}
        self.assertEqual(list(soft_vote(probs, ("M0", "M10"))), list(soft_vote(scaled, ("M0", "M10"))))


if __name__ == "__main__":
    unittest.main()
