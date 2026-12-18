import unittest

import numpy as np
import pandas as pd

from scripts.mox_exp008_channel_informativeness import (
    build_fold_stability,
    build_oof_tables,
    empirical_overlap,
    extract_measurement_features,
    separability_metrics,
    summarize_channel_summary,
    summarize_class_separability,
    summarize_pack4_support,
)


def make_meta(sample_id="s1", pack="Pack_1", label="Analyte_1"):
    return {
        "sample_id": sample_id, "pack": pack,
        "class_label": f"{pack}::{label}", "fold_id": "fold_1", "test_date": "2026-10-06",
    }


def make_tensor(mask_a=None, mask_b=None):
    xa = np.zeros((36, 100), dtype=np.float32)
    xb = np.zeros((36, 100), dtype=np.float32)
    mask_a = np.zeros(100, dtype=bool) if mask_a is None else mask_a
    mask_b = np.zeros(100, dtype=bool) if mask_b is None else mask_b
    for tensor, mask, offset in ((xa, mask_a, 0.0), (xb, mask_b, 1.0)):
        tensor[17, mask] = 1.0
        tensor[35, mask] = 1.0
        tensor[0, mask] = np.arange(mask.sum(), dtype=np.float32) + offset
        tensor[18, mask] = np.arange(mask.sum(), dtype=np.float32) + offset
    return xa, xb


class Exp008ChannelInformativenessTests(unittest.TestCase):
    def test_masked_measurement_summary_uses_only_valid_bins(self):
        mask_a = np.zeros(100, dtype=bool)
        mask_b = np.zeros(100, dtype=bool)
        mask_a[:5] = True
        mask_b[10:15] = True
        xa, xb = make_tensor(mask_a, mask_b)
        xa[0, 5:] = 9999.0
        rows, support = extract_measurement_features(make_meta(), xa, xb)
        row = next(item for item in rows if item["sensor"] == "A" and item["phase"] == "cooling" and item["channel"] == "R1")
        self.assertEqual(row["n_valid_points"], 5)
        self.assertAlmostEqual(row["coverage_pct"], 5.0)
        self.assertAlmostEqual(row["measurement_median"], 2.0)
        pair_support = next(item for item in support if item["sensor"] == "A_vs_B" and item["phase"] == "cooling")
        self.assertEqual(pair_support["n_valid_points"], 0)
        self.assertEqual(pair_support["coverage_pct"], 0.0)

    def test_empty_mask_is_missing_not_zero(self):
        xa, xb = make_tensor()
        rows, support = extract_measurement_features(make_meta(), xa, xb)
        row = next(item for item in rows if item["sensor"] == "A" and item["phase"] == "cooling" and item["channel"] == "R1")
        self.assertEqual(row["n_valid_points"], 0)
        self.assertFalse(row["valid_for_stats"])
        self.assertTrue(np.isnan(row["measurement_median"]))
        self.assertEqual(row["coverage_pct"], 0.0)

    def test_channel_summary_reports_missing_and_near_zero_variability(self):
        frame = pd.DataFrame([
            {"sample_id": "a", "pack": "Pack_1", "class_label": "Pack_1::Analyte_1",
             "phase": "cooling", "sensor": "A", "channel": "R1",
             "n_valid_points": 10, "coverage_pct": 10.0, "measurement_median": 0.2,
             "measurement_iqr": 0.0, "valid_for_stats": True},
            {"sample_id": "b", "pack": "Pack_1", "class_label": "Pack_1::Analyte_2",
             "phase": "cooling", "sensor": "A", "channel": "R1",
             "n_valid_points": 0, "coverage_pct": 0.0, "measurement_median": np.nan,
             "measurement_iqr": np.nan, "valid_for_stats": False},
        ])
        result = summarize_channel_summary(frame, min_class_samples=1).iloc[0]
        self.assertEqual(result["n_measurements"], 2)
        self.assertEqual(result["n_valid_measurements"], 1)
        self.assertAlmostEqual(result["missing_measurements_pct"], 50.0)
        self.assertTrue(bool(result["near_zero_variability"]))

    def test_histogram_overlap_distinguishes_identical_and_disjoint_distributions(self):
        a = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(empirical_overlap(a, a.copy()), 1.0)
        self.assertAlmostEqual(empirical_overlap(a, a + 10.0), 0.0)

    def test_separability_is_pack_scoped_and_uses_minimum_class_counts(self):
        rows = []
        for pack in ("Pack_1", "Pack_2"):
            for sensor in ("A", "B"):
                for class_index in range(2):
                    for replicate in range(4):
                        rows.append({
                            "sample_id": f"{pack}_{sensor}_{class_index}_{replicate}",
                            "pack": pack, "phase": "cooling", "sensor": sensor, "channel": "R1",
                            "class_label": f"{pack}::Analyte_{class_index + 1}",
                            "measurement_median": class_index * 10.0 + replicate * 0.1,
                            "valid_for_stats": True,
                        })
        result = summarize_class_separability(pd.DataFrame(rows), min_class_samples=3)
        self.assertEqual(result["pack"].nunique(), 2)
        self.assertEqual(result["sensor"].nunique(), 2)
        self.assertEqual(len(result), 4)
        self.assertTrue((result["n_classes_sufficient"] == 2).all())
        self.assertTrue((result["between_within_ratio"] > 1.0).all())

    def test_separability_returns_nan_when_class_counts_are_insufficient(self):
        frame = pd.DataFrame([
            {"sample_id": "a", "class_label": "Pack_1::Analyte_1", "measurement_median": 1.0, "valid_for_stats": True},
            {"sample_id": "b", "class_label": "Pack_1::Analyte_2", "measurement_median": 2.0, "valid_for_stats": True},
        ])
        result = separability_metrics(frame, min_class_samples=2)
        self.assertEqual(result["n_classes_sufficient"], 0)
        self.assertTrue(np.isnan(result["between_within_ratio"]))

    def test_fold_ranks_are_based_on_train_not_test(self):
        feature_rows = []
        def add_sample(sample_id, split_class, values):
            for channel, value in values.items():
                feature_rows.append({
                    "sample_id": sample_id, "pack": "Pack_1",
                    "class_label": f"Pack_1::Analyte_{split_class}",
                    "phase": "cooling", "sensor": "A", "channel": channel,
                    "measurement_median": value, "valid_for_stats": True,
                })
        # TRAIN: R1 is strongly class-separated; R2 is weakly separated.
        add_sample("t1", 1, {"R1": 0.0, "R2": 0.0})
        add_sample("t2", 1, {"R1": 0.1, "R2": 1.0})
        add_sample("t3", 2, {"R1": 10.0, "R2": 2.0})
        add_sample("t4", 2, {"R1": 10.1, "R2": 3.0})
        # TEST deliberately reverses the descriptive ranking; it must not affect TRAIN rank.
        add_sample("v1", 1, {"R1": 0.0, "R2": 0.0})
        add_sample("v2", 1, {"R1": 10.0, "R2": 0.1})
        add_sample("v3", 2, {"R1": 0.1, "R2": 10.0})
        add_sample("v4", 2, {"R1": 10.1, "R2": 10.1})
        folds = pd.DataFrame([
            {"fold_id": "fold_1", "pack": "Pack_1", "sample_id": sid,
             "split": split, "test_date": "2026-10-06"}
            for sid, split in (("t1", "TRAIN"), ("t2", "TRAIN"), ("t3", "TRAIN"),
                               ("t4", "TRAIN"), ("v1", "TEST"), ("v2", "TEST"),
                               ("v3", "TEST"), ("v4", "TEST"))
        ])
        result = build_fold_stability(pd.DataFrame(feature_rows), folds, min_class_samples=2)
        r1 = result[result["channel"].eq("R1")].iloc[0]
        r2 = result[result["channel"].eq("R2")].iloc[0]
        self.assertLess(r1["train_rank"], r2["train_rank"])
        self.assertFalse(bool(r1["test_used_for_channel_selection"]))
        self.assertTrue(bool(r1["test_statistics_are_diagnostic_only"]))

    def test_pack4_zero_common_support_is_not_replaced_by_zero_shift(self):
        frame = pd.DataFrame([
            {"sample_id": "p4", "pack": "Pack_4", "sensor": sensor, "phase": "heating",
             "n_valid_points": n, "coverage_pct": coverage,
             "support_min_c": low, "support_max_c": high, "support_span_c": high-low}
            for sensor, n, coverage, low, high in (
                ("A", 40, 40.0, 168.0, 258.0),
                ("B", 35, 35.0, 305.0, 395.0),
                ("A_vs_B", 0, 0.0, np.nan, np.nan),
            )
        ])
        result = summarize_pack4_support(frame)
        common = result[result["sensor"].eq("A_vs_B")].iloc[0]
        self.assertEqual(common["median_coverage_pct"], 0.0)
        self.assertEqual(common["n_zero_support"], 1)
        self.assertTrue(np.isnan(common["median_support_min_c"]))

    def test_oof_confusions_keep_pack_scope_and_target_sensor_support(self):
        mask_rows = []
        for sample_id, pack, cov_a, cov_b in (
            ("s1", "Pack_1", 70.0, 20.0),
            ("s2", "Pack_2", 80.0, 80.0),
        ):
            for sensor, coverage in (("A", cov_a), ("B", cov_b)):
                for phase in ("cooling", "heating"):
                    mask_rows.append({
                        "sample_id": sample_id, "pack": pack, "sensor": sensor,
                        "phase": phase, "coverage_pct": coverage,
                        "n_valid_points": int(coverage),
                    })
        predictions = pd.DataFrame([
            {"sample_id": "s1", "pack": "Pack_1", "direction": "A_to_B",
             "model": "SVC_RBF", "true_label": "Pack_1::Analyte_1",
             "predicted_label": "Pack_1::Analyte_2"},
            {"sample_id": "s2", "pack": "Pack_2", "direction": "A_to_B",
             "model": "SVC_RBF", "true_label": "Pack_2::Analyte_1",
             "predicted_label": "Pack_2::Analyte_1"},
        ])
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            predictions.to_csv(path, index=False)
            confusion, pairs, coverage = build_oof_tables(path, pd.DataFrame(mask_rows))
        self.assertEqual(confusion["pack"].nunique(), 2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0]["pack"], "Pack_1")
        p1 = coverage[coverage["pack"].eq("Pack_1")].iloc[0]
        p2 = coverage[coverage["pack"].eq("Pack_2")].iloc[0]
        self.assertEqual(p1["target_min_phase_coverage_bin"], "0-<25")
        self.assertEqual(p2["target_min_phase_coverage_bin"], "75-100")



    def test_oof_channel_margin_uses_source_train_centers_only(self):
        from scripts.mox_exp008_channel_informativeness import build_oof_channel_error_diagnostics
        rows = []
        def add(sample_id, label, sensor, value):
            rows.append({
                "sample_id": sample_id, "pack": "Pack_1",
                "class_label": f"Pack_1::{label}", "sensor": sensor,
                "phase": "cooling", "channel": "R1",
                "measurement_median": value, "valid_for_stats": True,
            })
        for sensor in ("A", "B"):
            add("t1", "Analyte_1", sensor, 0.0)
            add("t2", "Analyte_1", sensor, 0.1)
            add("t3", "Analyte_2", sensor, 10.0)
            add("t4", "Analyte_2", sensor, 10.1)
        add("q1", "Analyte_1", "B", 0.05)
        add("q2", "Analyte_1", "B", 9.9)
        folds = pd.DataFrame([
            {"fold_id": "fold_1", "pack": "Pack_1", "sample_id": sid, "split": split}
            for sid, split in (("t1", "TRAIN"), ("t2", "TRAIN"),
                               ("t3", "TRAIN"), ("t4", "TRAIN"),
                               ("q1", "TEST"), ("q2", "TEST"))
        ])
        predictions = pd.DataFrame([
            {"fold_id": "fold_1", "sample_id": "q1", "pack": "Pack_1",
             "direction": "A_to_B", "model": "SVC_RBF",
             "true_label": "Pack_1::Analyte_1", "predicted_label": "Pack_1::Analyte_1"},
            {"fold_id": "fold_1", "sample_id": "q2", "pack": "Pack_1",
             "direction": "A_to_B", "model": "SVC_RBF",
             "true_label": "Pack_1::Analyte_1", "predicted_label": "Pack_1::Analyte_2"},
        ])
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            predictions.to_csv(path, index=False)
            result = build_oof_channel_error_diagnostics(
                pd.DataFrame(rows), folds, path, min_class_samples=2
            )
        row = result.iloc[0]
        self.assertEqual(row["n_scored_measurements"], 2)
        self.assertEqual(row["n_errors"], 1)
        self.assertGreater(row["median_margin_correct"], 0.0)
        self.assertLess(row["median_margin_errors"], 0.0)
        self.assertTrue(bool(row["test_diagnostic_only"]))


    def test_oof_channel_margin_rejects_prediction_not_in_test_split(self):
        from scripts.mox_exp008_channel_informativeness import build_oof_channel_error_diagnostics
        feature_rows = []
        for sensor in ("A", "B"):
            for label, value in (("Analyte_1", 0.0), ("Analyte_2", 10.0)):
                feature_rows.append({
                    "sample_id": f"tr_{label}", "pack": "Pack_1",
                    "class_label": f"Pack_1::{label}", "sensor": sensor,
                    "phase": "cooling", "channel": "R1",
                    "measurement_median": value, "valid_for_stats": True,
                })
        feature_rows.append({
            "sample_id": "q1", "pack": "Pack_1", "class_label": "Pack_1::Analyte_1",
            "sensor": "B", "phase": "cooling", "channel": "R1",
            "measurement_median": 0.2, "valid_for_stats": True,
        })
        folds = pd.DataFrame([
            {"fold_id": "fold_1", "pack": "Pack_1", "sample_id": sid, "split": split}
            for sid, split in (("tr_Analyte_1", "TRAIN"), ("tr_Analyte_2", "TRAIN"), ("q1", "TRAIN"))
        ])
        predictions = pd.DataFrame([{
            "fold_id": "fold_1", "sample_id": "q1", "pack": "Pack_1",
            "direction": "A_to_B", "model": "SVC_RBF",
            "true_label": "Pack_1::Analyte_1", "predicted_label": "Pack_1::Analyte_2",
        }])
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            predictions.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "not assigned to TEST"):
                build_oof_channel_error_diagnostics(
                    pd.DataFrame(feature_rows), folds, path, min_class_samples=1
                )

if __name__ == "__main__":
    unittest.main()
