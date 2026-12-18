import unittest

import numpy as np
import pandas as pd

from scripts.mox_exp007_domain_shift import (
    add_robust_shift_scores,
    compute_measurement_metrics,
    summarize_class_separability,
    summarize_oof_errors,
)


class Exp007DomainShiftTests(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "sample_id": "Pack_1__Analyte_1__sample",
            "pack": "Pack_1",
            "class_label": "Pack_1::Analyte_1",
            "fold_id": "fold_1",
            "test_date": "2026-10-06",
        }

    def make_tensor(self, valid_a, valid_b, a_value=1.0, b_value=2.0):
        xa = np.zeros((36, 100), dtype=np.float32)
        xb = np.zeros((36, 100), dtype=np.float32)
        xa[17, valid_a] = 1.0
        xb[17, valid_b] = 1.0
        xa[35, valid_a] = 1.0
        xb[35, valid_b] = 1.0
        xa[0, valid_a] = np.linspace(a_value, a_value + 1.0, int(valid_a.sum()))
        xb[0, valid_b] = np.linspace(b_value, b_value + 1.0, int(valid_b.sum()))
        xa[18, valid_a] = np.linspace(a_value, a_value + 1.0, int(valid_a.sum()))
        xb[18, valid_b] = np.linspace(b_value, b_value + 1.0, int(valid_b.sum()))
        return xa, xb

    def test_common_mask_metrics_are_computed_only_on_overlap(self):
        mask_a = np.zeros(100, dtype=bool)
        mask_b = np.zeros(100, dtype=bool)
        mask_a[:60] = True
        mask_b[20:80] = True
        xa, xb = self.make_tensor(mask_a, mask_b)
        pair, masks = compute_measurement_metrics(self.meta, xa, xb)
        row = next(r for r in pair if r["phase"] == "cooling" and r["channel"] == "R1")
        self.assertEqual(row["common_points"], 40)
        self.assertTrue(np.isfinite(row["common_mae"]))
        self.assertEqual(masks[0]["common_points"], 40)
        self.assertAlmostEqual(masks[0]["mask_disagreement_pct"], 40.0)

    def test_no_common_points_does_not_become_zero_error(self):
        mask_a = np.zeros(100, dtype=bool)
        mask_b = np.zeros(100, dtype=bool)
        mask_a[:40] = True
        mask_b[60:100] = True
        xa, xb = self.make_tensor(mask_a, mask_b)
        pair, masks = compute_measurement_metrics(self.meta, xa, xb)
        row = next(r for r in pair if r["phase"] == "cooling" and r["channel"] == "R1")
        self.assertEqual(row["common_points"], 0)
        self.assertTrue(np.isnan(row["common_mae"]))
        self.assertTrue(np.isnan(row["common_curve_pearson_r"]))
        self.assertEqual(masks[0]["common_coverage_pct"], 0.0)

    def test_robust_shift_uses_pack_phase_channel_scale(self):
        rows = []
        for i, delta in enumerate((0.5, 1.0, 1.5, 2.0)):
            rows.append({
                "sample_id": f"s{i}", "pack": "Pack_1", "class_label": "Pack_1::Analyte_1",
                "fold_id": "fold_1", "test_date": "2026-10-06",
                "phase": "cooling", "channel": "R1",
                "median_A_own_mask": float(i), "median_B_own_mask": float(i) + delta,
                "abs_median_delta": delta, "common_coverage_pct": 50.0,
                "mask_disagreement_pct": 10.0, "common_mae": 0.1,
            })
        enriched, samples = add_robust_shift_scores(pd.DataFrame(rows))
        self.assertTrue((enriched["robust_abs_median_shift"] > 0).all())
        self.assertEqual(len(samples), 4)
        self.assertTrue(samples["sample_shift_score"].notna().all())

    def test_class_separability_keeps_sensors_and_packs_separate(self):
        rows = []
        for pack in ("Pack_1", "Pack_2"):
            for sensor in ("A", "B"):
                for class_index in range(2):
                    for replicate in range(4):
                        value = class_index * 3.0 + replicate * 0.1
                        rows.append({
                            "pack": pack, "phase": "cooling", "channel": "R1",
                            "class_label": f"{pack}::Analyte_{class_index + 1}",
                            f"median_{sensor}_own_mask": value,
                        })
        summary = summarize_class_separability(pd.DataFrame(rows))
        self.assertEqual(summary["pack"].nunique(), 2)
        self.assertEqual(summary["sensor"].nunique(), 2)
        self.assertEqual(len(summary), 4)
        self.assertTrue((summary["between_within_ratio"] > 0).all())

    def test_oof_join_reports_error_rate_by_shift_quartile(self):
        sample_rows = []
        prediction_rows = []
        for i in range(8):
            sample_rows.append({
                "sample_id": f"s{i}", "sample_shift_score": float(i + 1),
                "median_common_coverage_pct": 60.0, "median_mask_disagreement_pct": 10.0,
            })
            prediction_rows.append({
                "sample_id": f"s{i}", "pack": "Pack_1", "direction": "A_to_B",
                "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
                "predicted_label": "Pack_1::Analyte_2" if i >= 4 else "Pack_1::Analyte_1",
            })
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            pd.DataFrame(prediction_rows).to_csv(path, index=False)
            association, bins = summarize_oof_errors(pd.DataFrame(sample_rows), path)
        self.assertEqual(len(association), 1)
        self.assertEqual(len(bins), 4)
        self.assertEqual(int(bins["errors"].sum()), 4)
        self.assertAlmostEqual(association.iloc[0]["error_rate_all_predictions"], 0.5)
        self.assertAlmostEqual(association.iloc[0]["error_rate_with_shift_score"], 0.5)


    def test_oof_only_csv_string_columns_are_coerced_to_numeric(self):
        sample_rows = [
            {"sample_id": "s1", "sample_shift_score": "0.1",
             "median_common_coverage_pct": "65.0", "median_mask_disagreement_pct": "10.0"},
            {"sample_id": "s2", "sample_shift_score": "0.2",
             "median_common_coverage_pct": "55.0", "median_mask_disagreement_pct": "20.0"},
            {"sample_id": "s3", "sample_shift_score": "",
             "median_common_coverage_pct": "0.0", "median_mask_disagreement_pct": "25.0"},
            {"sample_id": "s4", "sample_shift_score": "",
             "median_common_coverage_pct": "0.0", "median_mask_disagreement_pct": "25.0"},
        ]
        prediction_rows = [
            {"sample_id": f"s{i}", "pack": "Pack_4", "direction": "A_to_B",
             "model": "SVC_RBF", "true_label": "Pack_4::Analyte_1",
             "predicted_label": "Pack_4::Analyte_2" if i >= 2 else "Pack_4::Analyte_1"}
            for i in range(1, 5)
        ]
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            pd.DataFrame(prediction_rows).to_csv(path, index=False)
            association, bins = summarize_oof_errors(pd.DataFrame(sample_rows), path)
        row = association.iloc[0]
        self.assertEqual(int(row["n_predictions"]), 4)
        self.assertEqual(int(row["n_with_shift_score"]), 2)
        self.assertAlmostEqual(row["error_rate_all_predictions"], 0.75)
        self.assertAlmostEqual(row["error_rate_with_shift_score"], 0.5)
        self.assertAlmostEqual(row["median_common_coverage_pct"], 60.0)
        self.assertAlmostEqual(row["median_mask_disagreement_pct"], 15.0)
        # The two finite scores are ranked into separate quartile bins.
        # Rows without a finite score remain in the all-predictions
        # denominator but are excluded from shift-quartile diagnostics.
        self.assertEqual(len(bins), 2)
        self.assertEqual(sorted(bins["n_predictions"].tolist()), [1, 1])
        self.assertEqual(sorted(bins["errors"].tolist()), [0, 1])
        self.assertEqual(sorted(bins["error_rate"].tolist()), [0.0, 1.0])

    def test_oof_join_keeps_predictions_without_sample_metrics_in_all_denominator(self):
        import tempfile
        from pathlib import Path
        sample_rows = [{
            "sample_id": "s1", "sample_shift_score": 0.1,
            "median_common_coverage_pct": 60.0, "median_mask_disagreement_pct": 10.0,
        }]
        prediction_rows = [
            {"sample_id": "s1", "pack": "Pack_1", "direction": "A_to_B",
             "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
             "predicted_label": "Pack_1::Analyte_1"},
            {"sample_id": "not_matched", "pack": "Pack_1", "direction": "A_to_B",
             "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
             "predicted_label": "Pack_1::Analyte_2"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            pd.DataFrame(prediction_rows).to_csv(path, index=False)
            association, _ = summarize_oof_errors(pd.DataFrame(sample_rows), path)
        row = association.iloc[0]
        self.assertEqual(row["n_predictions"], 2)
        self.assertEqual(row["n_matched_sample_metrics"], 1)
        self.assertEqual(row["n_missing_sample_metrics"], 1)
        self.assertAlmostEqual(row["error_rate_all_predictions"], 0.5)
        self.assertAlmostEqual(row["error_rate_with_shift_score"], 0.0)

    def test_oof_join_rejects_zero_matching_sample_ids(self):
        import tempfile
        from pathlib import Path
        sample_rows = [{
            "sample_id": "other", "sample_shift_score": 0.1,
            "median_common_coverage_pct": 60.0, "median_mask_disagreement_pct": 10.0,
        }]
        prediction_rows = [{
            "sample_id": "s1", "pack": "Pack_1", "direction": "A_to_B",
            "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
            "predicted_label": "Pack_1::Analyte_2",
        }]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            pd.DataFrame(prediction_rows).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "No SVC_RBF prediction rows matched"):
                summarize_oof_errors(pd.DataFrame(sample_rows), path)

    def test_oof_join_rejects_duplicate_prediction_keys(self):
        import tempfile
        from pathlib import Path
        sample_rows = [{
            "sample_id": "s1", "sample_shift_score": 0.1,
            "median_common_coverage_pct": 60.0, "median_mask_disagreement_pct": 10.0,
        }]
        prediction = {
            "sample_id": "s1", "pack": "Pack_1", "direction": "A_to_B",
            "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
            "predicted_label": "Pack_1::Analyte_2",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            pd.DataFrame([prediction, prediction]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate SVC_RBF OOF prediction keys"):
                summarize_oof_errors(pd.DataFrame(sample_rows), path)

    def test_oof_join_rejects_duplicate_sample_shift_ids(self):
        import tempfile
        from pathlib import Path
        sample = {
            "sample_id": "s1", "sample_shift_score": 0.1,
            "median_common_coverage_pct": 60.0, "median_mask_disagreement_pct": 10.0,
        }
        prediction = {
            "sample_id": "s1", "pack": "Pack_1", "direction": "A_to_B",
            "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
            "predicted_label": "Pack_1::Analyte_2",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            pd.DataFrame([prediction]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
                summarize_oof_errors(pd.DataFrame([sample, sample]), path)


if __name__ == "__main__":
    unittest.main()
