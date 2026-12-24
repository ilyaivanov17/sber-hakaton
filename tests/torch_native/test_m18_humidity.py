# -*- coding: utf-8 -*-
"""Targeted tests for M18 optional humidity branch and fallback helper."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from src.torch_native.m18_humidity import (
    HUMIDITY_FEATURES,
    HUMIDITY_FEATURE_SCHEMA_VERSION,
    M18_ARCHITECTURE,
    M18_CHECKPOINT_SCHEMA,
    HumidityAwareMLP,
    fit_humidity_scaler,
    humidity_tensor,
    humidity_usable,
    humidity_values_from_row,
    predict_m18,
    train_m18,
    validate_humidity_feature_schema,
    validate_m18_checkpoint_metadata,
)
from scripts import build_m18_humidity_features as humidity_builder
from scripts import run_m18_final, run_m18_source_cv
from src.torch_native.model import MLPClassifier


def make_x(n):
    x = torch.randn(n, 36, 100) * 0.01
    x[:, 17, :] = 1.0
    x[:, 35, :] = 1.0
    m = torch.ones(n, 2, 17, 100, dtype=torch.bool)
    return x, m


def make_hum(n, available=True):
    rows = []
    for i in range(n):
        vals = [float(i) + 0.1 * j for j in range(len(HUMIDITY_FEATURES))]
        vals[-2] = 0.8  # reliability
        vals[-1] = 1.0 if available else 0.0
        rows.append(vals)
    return rows


class M18CsvContractTests(unittest.TestCase):
    def test_feature_schema_version_and_checkpoint_compatibility_fail_closed(self):
        feature_schema = {
            "schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
            "features": list(HUMIDITY_FEATURES),
            "definitions": {"h_available": "1 iff the current availability contract passes"},
        }
        validate_humidity_feature_schema(feature_schema)

        stale_feature_schema = {
            **feature_schema,
            "schema_version": "m18_humidity_feature_schema_v1_legacy",
        }
        with self.assertRaisesRegex(ValueError, "schema version mismatch"):
            validate_humidity_feature_schema(stale_feature_schema)

        reordered_feature_schema = {
            **feature_schema,
            "features": list(reversed(HUMIDITY_FEATURES)),
        }
        with self.assertRaisesRegex(ValueError, "feature order/names differ"):
            validate_humidity_feature_schema(reordered_feature_schema)

        current_checkpoint = {
            "schema": M18_CHECKPOINT_SCHEMA,
            "humidity_feature_schema_version": HUMIDITY_FEATURE_SCHEMA_VERSION,
            "humidity_features": list(HUMIDITY_FEATURES),
            "architecture": M18_ARCHITECTURE,
        }
        validate_m18_checkpoint_metadata(current_checkpoint)

        legacy_checkpoint = {
            **current_checkpoint,
            "schema": "m18_optional_humidity_checkpoint_v2_nested_source_cv",
        }
        with self.assertRaisesRegex(ValueError, "historical/unversioned checkpoints"):
            validate_m18_checkpoint_metadata(legacy_checkpoint)

    def test_builder_csv_contract_reaches_both_runners_and_tensor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            data_root = temp / "data"
            data_root.mkdir()
            manifest_path = temp / "manifest.csv"
            output_root = temp / "output"

            raw_fields = [
                "Timestamp", "UserLabel", "BME688_H", "BME688_T",
                "BME688_P", "BME688_GasRes",
            ]

            def write_raw(filename, fields, rows):
                path = data_root / filename
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            phase_rows = [
                ("purge", "40.0"), ("purge", "41.0"),
                ("analyte", "45.0"), ("analyte", "46.0"),
                ("air", "39.0"), ("air", "40.0"),
            ]
            valid_rows = [
                {
                    "Timestamp": str(index),
                    "UserLabel": f"{phase}, 1",
                    "BME688_H": humidity,
                    "BME688_T": "25.0",
                    "BME688_P": "1000.0",
                    "BME688_GasRes": "1200.0",
                }
                for index, (phase, humidity) in enumerate(phase_rows)
            ]
            write_raw("valid.csv", raw_fields, valid_rows)

            no_bme_fields = ["Timestamp", "UserLabel"]
            no_bme_rows = [
                {"Timestamp": str(index), "UserLabel": f"{phase}, 1"}
                for index, (phase, _humidity) in enumerate(phase_rows)
            ]
            write_raw("no_bme_columns.csv", no_bme_fields, no_bme_rows)

            zero_rows = [
                {
                    "Timestamp": str(index),
                    "UserLabel": f"{phase}, 1",
                    "BME688_H": "0",
                    "BME688_T": "0",
                    "BME688_P": "0",
                    "BME688_GasRes": "0",
                }
                for index, (phase, _humidity) in enumerate(phase_rows)
            ]
            write_raw("all_zero.csv", raw_fields, zero_rows)

            manifest_rows = [
                {
                    "sample_id": "sample_valid",
                    "pack": "Pack_1",
                    "class_label": "Analyte_1",
                    "measurement_date": "2026-12-24",
                    "file_A": "valid.csv",
                    "file_B": "missing_valid_B.csv",
                },
                {
                    "sample_id": "sample_no_columns",
                    "pack": "Pack_1",
                    "class_label": "Analyte_2",
                    "measurement_date": "2026-12-24",
                    "file_A": "no_bme_columns.csv",
                    "file_B": "missing_no_columns_B.csv",
                },
                {
                    "sample_id": "sample_all_zero",
                    "pack": "Pack_1",
                    "class_label": "Analyte_3",
                    "measurement_date": "2026-12-24",
                    "file_A": "all_zero.csv",
                    "file_B": "missing_all_zero_B.csv",
                },
            ]
            manifest_fields = list(manifest_rows[0])
            with manifest_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=manifest_fields)
                writer.writeheader()
                writer.writerows(manifest_rows)

            with (
                mock.patch.object(humidity_builder, "DATA", data_root),
                mock.patch.object(humidity_builder, "MANIFEST", manifest_path),
                mock.patch.object(humidity_builder, "OUT", output_root),
            ):
                self.assertEqual(humidity_builder.main([]), 0)

            definitions_path = output_root / "humidity" / "humidity_feature_definitions.json"
            definitions = json.loads(definitions_path.read_text(encoding="utf-8"))
            self.assertEqual(definitions["schema_version"], HUMIDITY_FEATURE_SCHEMA_VERSION)
            self.assertEqual(definitions["features"], HUMIDITY_FEATURES)
            validate_humidity_feature_schema(definitions)

            feature_path = output_root / "humidity" / "humidity_features.csv"
            with feature_path.open("r", encoding="utf-8-sig", newline="") as stream:
                feature_rows = list(csv.DictReader(stream))

            self.assertEqual(
                humidity_builder.HUMIDITY_FEATURES,
                HUMIDITY_FEATURES,
            )
            self.assertEqual(HUMIDITY_FEATURES.index("h_available"), 13)
            by_key = {
                (row["sample_id"], row["sensor"]): row
                for row in feature_rows
            }
            expected = {
                ("sample_valid", "A"): 1,
                ("sample_valid", "B"): 0,
                ("sample_no_columns", "A"): 0,
                ("sample_no_columns", "B"): 0,
                ("sample_all_zero", "A"): 0,
                ("sample_all_zero", "B"): 0,
            }
            self.assertEqual(set(by_key), set(expected))

            parsed_rows = []
            for key, expected_flag in expected.items():
                csv_row = by_key[key]
                self.assertEqual(int(csv_row["h_available"]), expected_flag)
                self.assertEqual(int(csv_row["humidity_available"]), expected_flag)

                source_values = run_m18_source_cv.humv(csv_row)
                final_values = run_m18_final.humv(csv_row)
                self.assertEqual(source_values, final_values)
                self.assertEqual(len(source_values), 14)
                self.assertEqual(source_values[13], float(expected_flag))
                parsed_rows.append(source_values)

            means, scales = fit_humidity_scaler(parsed_rows)
            humidity = humidity_tensor(parsed_rows, means, scales)
            self.assertEqual(tuple(humidity.shape), (len(expected), 14))
            self.assertTrue(torch.isfinite(humidity).all())
            self.assertGreater(float(humidity[0, 13].item()), float(humidity[1, 13].item()))

    def test_parser_rejects_stale_or_inconsistent_availability_schema(self):
        with self.assertRaisesRegex(ValueError, "missing required 'h_available'"):
            humidity_values_from_row({"humidity_available": "1"})

        inconsistent = {
            **{feature: "" for feature in HUMIDITY_FEATURES},
            "h_available": "1",
            "humidity_available": "0",
        }
        with self.assertRaisesRegex(ValueError, "disagree"):
            humidity_values_from_row(inconsistent)


class M18HumidityTests(unittest.TestCase):
    def test_model_forward_and_branch_finite(self):
        torch.manual_seed(0)
        x, m = make_x(12)
        h = make_hum(12)
        model = HumidityAwareMLP(dropout=0.2)
        logits, mox, hum, fused = model(x, torch.tensor(h, dtype=torch.float32), feature_mask=m, return_embedding=True)
        self.assertEqual(tuple(logits.shape), (12, 7))
        self.assertEqual(tuple(mox.shape), (12, 64))
        self.assertEqual(tuple(hum.shape), (12, 16))
        self.assertEqual(tuple(fused.shape), (12, 80))
        self.assertTrue(torch.isfinite(logits).all())

    def test_missing_humidity_imputation_no_nan(self):
        torch.manual_seed(1)
        rows = [[None] * len(HUMIDITY_FEATURES) for _ in range(4)]
        means, scales = fit_humidity_scaler(rows)
        t = humidity_tensor(rows, means, scales)
        self.assertEqual(tuple(t.shape), (4, len(HUMIDITY_FEATURES)))
        self.assertTrue(torch.isfinite(t).all())
        self.assertEqual(float(t.abs().sum().item()), 0.0)
        # mixed available/missing
        mixed = make_hum(2) + [[None] * len(HUMIDITY_FEATURES)]
        means, scales = fit_humidity_scaler(mixed)
        t = humidity_tensor(mixed, means, scales)
        self.assertTrue(torch.isfinite(t).all())
        self.assertEqual(float(t[-1].abs().sum().item()), 0.0)

    def test_humidity_usable_fallback(self):
        self.assertTrue(humidity_usable(True, 0.8))
        self.assertFalse(humidity_usable(False, 0.8))
        self.assertFalse(humidity_usable(True, 0.25))
        self.assertFalse(humidity_usable(True, None))

    def test_training_missing_humidity_finite(self):
        torch.manual_seed(2)
        n = 14
        x, m = make_x(n)
        y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        h = make_hum(n, available=True); h[0] = [None] * len(HUMIDITY_FEATURES); h[0][-1] = 0.0
        y0 = y.clone()
        res = train_m18(x, y, m, h, seed=42, max_epochs=2, batch_size=7, patience=6)
        self.assertTrue(torch.equal(y, y0))
        self.assertEqual(len(res.history), 2)
        for row in res.history:
            self.assertTrue(torch.isfinite(torch.tensor(row["train_loss"])))
            self.assertAlmostEqual(row["train_humidity_available_fraction"], 13 / 14, places=6)
        # Inference with all-missing humidity.
        hm = [[None] * len(HUMIDITY_FEATURES) for _ in range(n)]
        preds = predict_m18(res.model, x, m, hm, res.normalizer, res.hum_means, res.hum_scales)
        self.assertEqual(len(preds), n)
        self.assertTrue(all(0 <= p < 7 for p in preds))

    def test_reproducible(self):
        torch.manual_seed(3)
        x, m = make_x(14); h = make_hum(14); y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long)
        a = train_m18(x, y, m, h, seed=42, max_epochs=1, batch_size=14, patience=6)
        b = train_m18(x, y, m, h, seed=42, max_epochs=1, batch_size=14, patience=6)
        pa = predict_m18(a.model, x, m, h, a.normalizer, a.hum_means, a.hum_scales)
        pb = predict_m18(b.model, x, m, h, b.normalizer, b.hum_means, b.hum_scales)
        self.assertEqual(pa, pb)

    def test_model_uses_humidity_branch(self):
        torch.manual_seed(4)
        x, m = make_x(8); model = HumidityAwareMLP(dropout=0.2)
        h1 = torch.tensor(make_hum(8), dtype=torch.float32); h2 = h1.clone(); h2[:, 0] += 5.0
        with torch.inference_mode():
            model.eval(); l1 = model(x, h1, feature_mask=m); l2 = model(x, h2, feature_mask=m)
        self.assertGreater(float((l1 - l2).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
