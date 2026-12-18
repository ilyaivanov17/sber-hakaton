import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from scripts.mox_exp010_prediction_error_audit import (
    ATOL, COMPARE, STATES, analyze, validate,
)


CLASSES = [f"Analyte_{i}" for i in range(1, 7)]
LABELS = [f"Pack_1::{name}" for name in CLASSES]


def make_tables():
    true = LABELS[:]
    predictions_by_variant = {
        "baseline_full": [LABELS[1], LABELS[1], LABELS[3], LABELS[3], LABELS[5], LABELS[5]],
        "train_top2": [LABELS[0], LABELS[2], LABELS[3], LABELS[4], LABELS[0], LABELS[5]],
        "train_all_scored": [LABELS[1], LABELS[1], LABELS[2], LABELS[3], LABELS[5], LABELS[0]],
    }
    pred_rows, metric_rows, cm_rows, selection_rows = [], [], [], []
    for variant, predicted in predictions_by_variant.items():
        for i, (truth, guess) in enumerate(zip(true, predicted), start=1):
            pred_rows.append({
                "fold_id": "fold_1", "pack": "Pack_1", "direction": "A_to_B",
                "variant": variant, "model": "SVC_RBF", "sample_id": f"s{i}",
                "true_label": truth, "predicted_label": guess,
            })
        cm = {(t, p): 0 for t in LABELS for p in LABELS}
        for truth, guess in zip(true, predicted):
            cm[(truth, guess)] += 1
        for (truth, guess), count in cm.items():
            cm_rows.append({
                "fold_id": "fold_1", "pack": "Pack_1", "direction": "A_to_B",
                "variant": variant, "model": "SVC_RBF", "true_label": truth,
                "predicted_label": guess, "count": str(count),
            })
        metric_rows.append({
            "fold_id": "fold_1", "pack": "Pack_1", "test_date": "2026-10-10",
            "direction": "A_to_B", "variant": variant, "model": "SVC_RBF",
            "n_test": "6", "balanced_accuracy": str(balanced_accuracy_score(true, predicted)),
        })
        if variant in COMPARE:
            for phase in ("cooling", "heating"):
                for rank, (channel, index) in enumerate((("R1", 0), ("R2", 1)), start=1):
                    selection_rows.append({
                        "pack": "Pack_1", "fold_id": "fold_1", "direction": "A_to_B",
                        "variant": variant, "phase": phase, "source_sensor": "A",
                        "channel": channel, "channel_index_zero_based": str(index),
                        "train_selection_rank": str(rank), "train_between_within_score": str(2.0-rank/10),
                        "selection_scope": "source_sensor_labeled_TRAIN_only",
                    })
    return (
        pd.DataFrame(pred_rows), pd.DataFrame(metric_rows),
        pd.DataFrame(cm_rows), pd.DataFrame(selection_rows),
    )


def error_count(checks):
    return int(checks["status"].eq("ERROR").sum())


class Exp010PredictionErrorAuditTests(unittest.TestCase):
    def setUp(self):
        self.pred, self.metrics, self.cm, self.sel = make_tables()

    def validate_fixture(self):
        return validate(self.pred, self.metrics, self.cm, self.sel, CLASSES)

    def test_valid_fixture_passes_all_integrity_checks_and_ba_reconciliation(self):
        checks, enriched, reconciliation, metrics = self.validate_fixture()
        self.assertEqual(error_count(checks), 0, checks[checks.status.eq("ERROR")].to_dict("records"))
        self.assertEqual(len(enriched), 18)
        self.assertEqual(len(reconciliation), 3)
        self.assertLessEqual(float(reconciliation.absolute_delta.max()), ATOL)
        self.assertTrue(reconciliation.status.eq("PASS").all())
        self.assertTrue(enriched.test_date.eq("2026-10-10").all())

    def test_per_fold_recall_and_distribution_have_six_pack_scoped_rows_per_variant(self):
        checks, enriched, _, _ = self.validate_fixture()
        recall, distribution, transitions, pairs = analyze(enriched, CLASSES)
        self.assertEqual(len(recall), 18)
        self.assertEqual(len(distribution), 18)
        baseline = recall[recall.variant.eq("baseline_full")]
        self.assertEqual(baseline.support.sum(), 6)
        self.assertEqual(baseline.correct.sum(), 3)
        self.assertTrue(np.allclose(distribution.groupby("variant").true_share.sum().values, [1.0, 1.0, 1.0]))

    def test_sample_level_transition_states_are_exhaustive_for_top2(self):
        _, enriched, _, _ = self.validate_fixture()
        _, _, transitions, _ = analyze(enriched, CLASSES)
        top2 = transitions[(transitions.scope.eq("fold")) & transitions.comparison_variant.eq("train_top2")]
        counts = top2.set_index("transition")["count"].to_dict()
        self.assertEqual(set(counts), set(STATES))
        self.assertEqual(counts["wrong_to_correct"], 1)
        self.assertEqual(counts["correct_to_wrong"], 2)
        self.assertEqual(counts["wrong_to_same_wrong"], 1)
        self.assertEqual(counts["wrong_to_different_wrong"], 1)
        self.assertEqual(counts["correct_to_correct"], 1)
        self.assertEqual(sum(counts.values()), 6)

    def test_different_wrong_is_not_counted_as_an_improvement(self):
        _, enriched, _, _ = self.validate_fixture()
        _, _, transitions, _ = analyze(enriched, CLASSES)
        row = transitions[
            transitions.scope.eq("fold")
            & transitions.comparison_variant.eq("train_top2")
            & transitions.transition.eq("wrong_to_different_wrong")
        ].iloc[0]
        self.assertEqual(int(row["count"]), 1)
        self.assertEqual(int(row["net_correct_samples"]), -1)

    def test_confusion_pair_changes_identifies_new_off_diagonal_error(self):
        _, enriched, _, _ = self.validate_fixture()
        _, _, _, pairs = analyze(enriched, CLASSES)
        row = pairs[
            pairs.scope.eq("fold")
            & pairs.comparison_variant.eq("train_top2")
            & pairs.true_label.eq("Pack_1::Analyte_5")
            & pairs.predicted_label.eq("Pack_1::Analyte_1")
        ].iloc[0]
        self.assertEqual(int(row["baseline_count"]), 0)
        self.assertEqual(int(row["variant_count"]), 1)
        self.assertEqual(row["change_type"], "new_error")

    def test_duplicate_prediction_key_is_integrity_error(self):
        self.pred = pd.concat([self.pred, self.pred.iloc[[0]]], ignore_index=True)
        checks, _, _, _ = self.validate_fixture()
        self.assertGreater(error_count(checks), 0)
        self.assertIn("prediction_unique_key", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_missing_sample_id_in_one_variant_is_integrity_error(self):
        self.pred = self.pred[~(
            self.pred.variant.eq("train_top2") & self.pred.sample_id.eq("s1")
        )]
        checks, _, _, _ = self.validate_fixture()
        failed = checks[checks.status.eq("ERROR")]
        self.assertIn("variant_sample_alignment", set(failed.check_id))

    def test_true_label_mismatch_is_integrity_error(self):
        mask = self.pred.variant.eq("train_top2") & self.pred.sample_id.eq("s2")
        self.pred.loc[mask, "true_label"] = "Pack_1::Analyte_6"
        checks, _, _, _ = self.validate_fixture()
        self.assertIn("variant_sample_alignment", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_pack_scope_prevents_cross_pack_label_mixing(self):
        mask = self.pred.variant.eq("train_all_scored") & self.pred.sample_id.eq("s1")
        self.pred.loc[mask, "predicted_label"] = "Pack_2::Analyte_1"
        checks, _, _, _ = self.validate_fixture()
        self.assertIn("pack_scoped_classes", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_balanced_accuracy_mismatch_is_integrity_error(self):
        self.metrics.loc[self.metrics.variant.eq("train_top2"), "balanced_accuracy"] = "0.999"
        checks, _, reconciliation, _ = self.validate_fixture()
        self.assertIn("balanced_accuracy_reconciliation",
                      set(checks.loc[checks.status.eq("ERROR"), "check_id"]))
        self.assertTrue(reconciliation.status.eq("ERROR").any())

    def test_duplicate_confusion_cell_is_integrity_error(self):
        self.cm = pd.concat([self.cm, self.cm.iloc[[0]]], ignore_index=True)
        checks, _, _, _ = self.validate_fixture()
        self.assertIn("confusion_cell_uniqueness", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_missing_confusion_zero_cell_is_integrity_error(self):
        self.cm = self.cm.iloc[1:].copy()
        checks, _, _, _ = self.validate_fixture()
        self.assertIn("confusion_prediction_parity", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_confusion_count_mismatch_is_integrity_error(self):
        self.cm.loc[0, "count"] = "7"
        checks, _, _, _ = self.validate_fixture()
        self.assertIn("confusion_prediction_parity", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_missing_selection_phase_is_integrity_error(self):
        self.sel = self.sel[~(
            self.sel.variant.eq("train_top2") & self.sel.phase.eq("heating")
        )]
        checks, _, _, _ = self.validate_fixture()
        self.assertIn("selection_group_alignment", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))

    def test_nan_selection_rank_is_integrity_error_not_crash(self):
        self.sel.loc[0, "train_selection_rank"] = "NaN"
        checks, _, _, _ = self.validate_fixture()
        self.assertGreater(error_count(checks), 0)
        self.assertIn("selection_group_alignment", set(checks.loc[checks.status.eq("ERROR"), "check_id"]))


if __name__ == "__main__":
    unittest.main()
