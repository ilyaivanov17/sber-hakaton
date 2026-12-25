from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.torch_native.contracts import validate_feature_mask
from src.torch_native.preprocessing.paired_vcycle import (
    PairedVCycleSelectionSpec,
    build_feature_sample_pt005,
    load_paired_vcycle_config,
    select_paired_vcycle_bounds,
)
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv
from src.torch_native.preprocessing.filtering import butterworth_filter_temperature
from src.torch_native.preprocessing.pipeline import (
    FeatureBuildStatus,
    build_feature_sample,
    load_feature_pipeline_config,
)


ROOT = Path(__file__).resolve().parents[2]
PT004_CONFIG = ROOT / "configs" / "pt004_provisional_pipeline.json"
PT005_CONFIG = ROOT / "configs" / "pt005_paired_vcycle_pipeline.json"


def _main_cycle(*, endpoint_peak: float = 390.0) -> list[float]:
    return (
        [390.0] * 30
        + torch.linspace(390.0, 174.0, 130, dtype=torch.float64).tolist()[1:]
        + torch.linspace(174.0, endpoint_peak, 130, dtype=torch.float64).tolist()[1:]
        + [endpoint_peak] * 30
    )


def _with_service_prelude() -> list[float]:
    # A distinct service loop with a long dwell around 300 C, followed by
    # the main high -> low -> high thermocycle.
    return (
        [390.0] * 30
        + torch.linspace(390.0, 300.0, 25, dtype=torch.float64).tolist()[1:]
        + [300.0] * 80
        + torch.linspace(300.0, 390.0, 25, dtype=torch.float64).tolist()[1:]
        + [390.0] * 30
        + torch.linspace(390.0, 174.0, 130, dtype=torch.float64).tolist()[1:]
        + torch.linspace(174.0, 390.0, 130, dtype=torch.float64).tolist()[1:]
        + [390.0] * 30
    )


def _with_service_hold_inside_main_cycle() -> list[float]:
    return (
        [390.0] * 30
        + torch.linspace(390.0, 300.0, 25, dtype=torch.float64).tolist()[1:]
        + [300.0] * 80
        + torch.linspace(300.0, 174.0, 40, dtype=torch.float64).tolist()[1:]
        + torch.linspace(174.0, 390.0, 130, dtype=torch.float64).tolist()[1:]
        + [390.0] * 30
    )


def _timestamps(count: int, cadence_ms: int = 100) -> torch.Tensor:
    return torch.arange(count, dtype=torch.float64) * cadence_ms


def _csv_text(*, cadence_ms: int = 100) -> str:
    if cadence_ms not in (50, 100):
        raise ValueError("Synthetic cadence must be 50 or 100 ms.")
    fields = ["Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C"] + [f"R{i}" for i in range(1, 18)]
    lines = [",".join(fields) + "\n"]
    timestamp = 1_000
    repeat = 100 // cadence_ms
    for phase in ("purge", "analyte", "air"):
        base_temperatures = _with_service_prelude()
        temperatures = [
            value
            for temperature in base_temperatures
            for value in [temperature] * repeat
        ]
        for temperature in temperatures:
            resistances = []
            for channel in range(1, 18):
                scale = 0.75 if phase == "analyte" else 1.0
                resistance = (1_000.0 + channel * 17.0 + temperature * (2.0 + channel * 0.03)) * scale
                resistances.append(f"{resistance:.6f}")
            label = f"{phase}, cycle 1"
            lines.append(
                f'{timestamp},"{label}",{temperature:.6f},{temperature:.6f},'
                + ",".join(resistances)
                + "\n"
            )
            timestamp += cadence_ms
        timestamp += 5_000
    return "".join(lines)

class TestPairedVCycleSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = PairedVCycleSelectionSpec()

    def test_selects_main_cycle_after_long_service_prelude(self) -> None:
        temperatures = torch.tensor(_with_service_prelude(), dtype=torch.float64)
        timestamps = _timestamps(len(temperatures))
        result = select_paired_vcycle_bounds(temperatures, timestamps, self.spec)

        self.assertTrue(result.accepted, result.reason)
        self.assertIsNotNone(result.cooling)
        self.assertIsNotNone(result.heating)
        assert result.cooling is not None and result.heating is not None

        # The long 300 C plateau belongs to the pre-cycle and must be excluded.
        self.assertGreater(result.cooling.start, 150)
        self.assertEqual(result.cooling.stop - 1, result.heating.start)
        self.assertLess(result.cooling.start, result.cooling.stop - 1)
        self.assertLess(result.heating.start, result.heating.stop - 1)
        diagnostics = result.diagnostic_dict()
        self.assertGreaterEqual(diagnostics["start_peak_c"], 380.0)
        self.assertAlmostEqual(diagnostics["trough_c"], 174.0, delta=1.5)
        self.assertGreaterEqual(diagnostics["end_peak_c"], 380.0)
        self.assertLessEqual(
            diagnostics["max_service_band_dwell_s"],
            self.spec.maximum_contiguous_service_band_duration_s,
        )

    def test_rejects_long_service_hold_inside_selected_cycle(self) -> None:
        temperatures = torch.tensor(
            _with_service_hold_inside_main_cycle(), dtype=torch.float64
        )
        result = select_paired_vcycle_bounds(
            temperatures, _timestamps(len(temperatures)), self.spec
        )
        self.assertFalse(result.accepted)
        self.assertIn("service_band_dwell_inside_cycle", result.reason)

    def test_rejects_mismatched_peak_temperatures(self) -> None:
        temperatures = torch.tensor(_main_cycle(endpoint_peak=360.0), dtype=torch.float64)
        result = select_paired_vcycle_bounds(
            temperatures, _timestamps(len(temperatures)), self.spec
        )
        self.assertFalse(result.accepted)
        self.assertIn("endpoint_peak_mismatch", result.reason)

    def test_rejects_non_increasing_timestamps(self) -> None:
        temperatures = torch.tensor(_main_cycle(), dtype=torch.float64)
        timestamps = _timestamps(len(temperatures))
        timestamps[20] = timestamps[19]
        result = select_paired_vcycle_bounds(temperatures, timestamps, self.spec)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "non_increasing_timestamps")

    def test_rejects_short_temperature_fragments(self) -> None:
        temperatures = torch.tensor([390.0, 380.0, 370.0, 360.0, 350.0, 360.0, 370.0, 380.0, 390.0])
        result = select_paired_vcycle_bounds(
            temperatures,
            _timestamps(len(temperatures), cadence_ms=100),
            self.spec,
        )
        self.assertFalse(result.accepted)


class TestPairedVCyclePipeline(unittest.TestCase):
    def test_pt005_config_has_distinct_identity_and_pack_cadence(self) -> None:
        config = load_paired_vcycle_config(PT005_CONFIG)
        self.assertEqual(config.identifier, "pt005_paired_vcycle_pipeline_v2")
        self.assertEqual(config.filter_sample_rate_policy, "phase_median_timestamp_delta")
        self.assertEqual(len(config.fingerprint), 64)
        pt004 = load_feature_pipeline_config(PT004_CONFIG)
        self.assertNotEqual(config.fingerprint, pt004.fingerprint)
        self.assertEqual(config.resolve_for_pack("Pack_1").spec.filter_sample_rate_hz, 10.0)
        self.assertEqual(config.resolve_for_pack("Pack_2").spec.filter_sample_rate_hz, 10.0)
        self.assertEqual(config.resolve_for_pack("Pack_3").spec.filter_sample_rate_hz, 10.0)
        self.assertEqual(config.resolve_for_pack("Pack_4").spec.filter_sample_rate_hz, 20.0)

    def test_pt005_filter_uses_measured_native_cadence_per_phase(self) -> None:
        for cadence_ms, expected_rate_hz in ((100, 10.0), (50, 20.0)):
            with self.subTest(cadence_ms=cadence_ms):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / f"paired_vcycle_{cadence_ms}ms.csv"
                    path.write_text(_csv_text(cadence_ms=cadence_ms), encoding="utf-8")
                    grouped = normalize_timestamp_groups_csv(path, repair_policy="reject_malformed")
                    pt005 = load_paired_vcycle_config(PT005_CONFIG)
                    with patch(
                        "src.torch_native.preprocessing.pipeline.butterworth_filter_temperature",
                        wraps=butterworth_filter_temperature,
                    ) as filtered:
                        result = build_feature_sample_pt005(grouped, pt005, pack="Pack_1")
                    self.assertEqual(
                        result.status,
                        FeatureBuildStatus.FEATURE_READY,
                        result.diagnostic_detail,
                    )
                    self.assertEqual(filtered.call_count, 6)
                    observed_rates = {
                        round(float(call.args[1].filter_sample_rate_hz), 6)
                        for call in filtered.call_args_list
                    }
                    self.assertEqual(observed_rates, {expected_rate_hz})

    def test_pt005_builds_existing_feature_contract_and_pt004_stays_usable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired_vcycle.csv"
            path.write_text(_csv_text(), encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(path, repair_policy="reject_malformed")

            pt005 = load_paired_vcycle_config(PT005_CONFIG)
            result = build_feature_sample_pt005(grouped, pt005, pack="Pack_1")
            self.assertEqual(result.status, FeatureBuildStatus.FEATURE_READY, result.diagnostic_detail)
            self.assertIsNotNone(result.features)
            self.assertIsNotNone(result.feature_mask)
            assert result.features is not None and result.feature_mask is not None
            self.assertEqual(tuple(result.features.shape), (36, 100))
            self.assertEqual(tuple(result.feature_mask.shape), (2, 17, 100))
            self.assertTrue(bool(torch.isfinite(result.features).all().item()))
            validate_feature_mask(result.feature_mask, features=result.features)
            self.assertEqual(result.phase_sequence, ("purge", "analyte", "air"))

            # The legacy PT-004 entry point remains independently callable.
            pt004 = load_feature_pipeline_config(PT004_CONFIG).resolve_for_pack("Pack_1")
            legacy = build_feature_sample(grouped, pt004)
            self.assertEqual(legacy.status, FeatureBuildStatus.FEATURE_READY, legacy.diagnostic_detail)
            self.assertEqual(tuple(legacy.features.shape), (36, 100))
            self.assertEqual(tuple(legacy.feature_mask.shape), (2, 17, 100))


if __name__ == "__main__":
    unittest.main()
