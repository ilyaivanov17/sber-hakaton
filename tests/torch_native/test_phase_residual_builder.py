from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv
from src.torch_native.preprocessing.paired_vcycle import (
    build_feature_sample_pt005,
    load_paired_vcycle_config,
)
from src.torch_native.preprocessing.pipeline import FeatureBuildStatus
from src.torch_native.phase_residual_builder import (
    Q40_EVENT_MASK_STATUS,
    Q40_SEMANTIC_STATUS,
    build_phase_residual_sample_from_csv_pt005,
    build_phase_residual_sample_pt005,
)


ROOT = Path(__file__).resolve().parents[2]
PT005_CONFIG = ROOT / "configs" / "pt005_paired_vcycle_pipeline.json"


def _main_cycle() -> list[float]:
    return (
        [390.0] * 30
        + torch.linspace(390.0, 174.0, 130, dtype=torch.float64).tolist()[1:]
        + torch.linspace(174.0, 390.0, 130, dtype=torch.float64).tolist()[1:]
        + [390.0] * 30
    )


def _with_service_prelude() -> list[float]:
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


def _csv_text(*, service_prelude: bool = True, cadence_ms: int = 100) -> str:
    fields = ["Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C"] + [
        f"R{i}" for i in range(1, 18)
    ]
    lines = [",".join(fields) + "\n"]
    timestamp = 1_000
    base = _with_service_prelude() if service_prelude else _main_cycle()
    repeat = 100 // cadence_ms
    for phase in ("purge", "analyte", "air"):
        temperatures = [
            value
            for temperature in base
            for value in [temperature] * repeat
        ]
        for temperature in temperatures:
            resistances = []
            for channel in range(1, 18):
                scale = 0.75 if phase == "analyte" else 1.0
                resistance = (
                    1_000.0
                    + channel * 17.0
                    + temperature * (2.0 + channel * 0.03)
                ) * scale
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


class TestPhaseResidualRawBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_paired_vcycle_config(PT005_CONFIG)

    def test_builds_three_phases_and_matched_pt005_control(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired_vcycle.csv"
            path.write_text(_csv_text(), encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(
                path,
                repair_policy="reject_malformed",
            )

            result = build_phase_residual_sample_pt005(
                grouped,
                self.config,
                pack="Pack_1",
            )
            baseline = build_feature_sample_pt005(
                grouped,
                self.config,
                pack="Pack_1",
            )

        self.assertTrue(result.feature_ready, result.diagnostic_detail)
        self.assertEqual(result.status, FeatureBuildStatus.FEATURE_READY)
        self.assertEqual(result.phase_sequence, ("purge", "analyte", "air"))
        self.assertEqual(result.cycle_sequence, ("1", "1", "1"))
        self.assertEqual(tuple(result.phase_curves.shape), (3, 2, 17, 100))
        self.assertEqual(tuple(result.phase_masks.shape), (3, 2, 17, 100))
        self.assertEqual(tuple(result.phase_temperature_masks.shape), (3, 2, 100))
        self.assertEqual(tuple(result.residual_features.shape), (3, 2, 17, 100))
        self.assertEqual(tuple(result.residual_masks.shape), (3, 2, 17, 100))
        self.assertEqual(tuple(result.control_features.shape), (36, 100))
        self.assertEqual(tuple(result.control_feature_mask.shape), (2, 17, 100))
        self.assertEqual(tuple(result.control_temperature_mask.shape), (2, 100))

        self.assertEqual(result.q40_semantic_status, Q40_SEMANTIC_STATUS)
        self.assertEqual(result.q40_event_mask_status, Q40_EVENT_MASK_STATUS)
        self.assertFalse(result.q40_validated)
        self.assertFalse(result.target_feature_eligible)

        # Every channel-level support point must also lie inside that phase's
        # shared temperature support. Unsupported values stay zero sentinels.
        for phase_index in range(3):
            for direction_index in range(2):
                allowed = result.phase_temperature_masks[phase_index, direction_index]
                current_mask = result.phase_masks[phase_index, direction_index]
                self.assertFalse(bool((current_mask & ~allowed.unsqueeze(0)).any()))
                self.assertTrue(
                    bool(
                        (
                            result.phase_curves[phase_index, direction_index][~current_mask]
                            == 0
                        ).all()
                    )
                )

        # The matched PT-005 compensation control must equal the unchanged
        # baseline builder on the exact same raw measurement and selector.
        self.assertEqual(baseline.status, FeatureBuildStatus.FEATURE_READY)
        self.assertTrue(torch.equal(result.control_features, baseline.features))
        self.assertTrue(torch.equal(result.control_feature_mask, baseline.feature_mask))
        self.assertTrue(torch.equal(result.control_temperature_mask, baseline.temperature_support_mask))

        # Official compensation identity on common phase/channel support:
        # (purge + air)/2 - analyte = 0.5 * recovery - response.
        common_mask = (
            result.residual_masks[0]
            & result.residual_masks[1]
            & result.residual_masks[2]
        )
        reconstructed = (
            0.5 * result.residual_features[2]
            - result.residual_features[1]
        )
        control_per_channel_mask = (
            result.control_feature_mask
            & common_mask
        )
        control_signal = torch.stack(
            (result.control_features[0:17], result.control_features[18:35]),
            dim=0,
        )
        self.assertTrue(
            torch.allclose(
                control_signal[control_per_channel_mask],
                reconstructed[control_per_channel_mask],
                atol=2e-6,
                rtol=0.0,
            )
        )

    def test_csv_entry_point_matches_grouped_builder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired_vcycle.csv"
            path.write_text(_csv_text(), encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(path, repair_policy="reject_malformed")
            from_grouped = build_phase_residual_sample_pt005(
                grouped,
                self.config,
                pack="Pack_1",
            )
            from_csv = build_phase_residual_sample_from_csv_pt005(
                path,
                self.config,
                pack="Pack_1",
            )

        self.assertTrue(from_csv.feature_ready, from_csv.diagnostic_detail)
        self.assertTrue(torch.equal(from_csv.phase_curves, from_grouped.phase_curves))
        self.assertTrue(torch.equal(from_csv.phase_masks, from_grouped.phase_masks))
        self.assertTrue(torch.equal(from_csv.residual_features, from_grouped.residual_features))
        self.assertTrue(torch.equal(from_csv.control_features, from_grouped.control_features))
        self.assertEqual(from_csv.config_fingerprint, from_grouped.config_fingerprint)

    def test_rejects_long_service_hold_inside_selected_vcycle(self) -> None:
        # This synthetic fixture places a long 300 C dwell in the selected
        # high-to-low-to-high cycle. PT-005 must fail closed instead of
        # manufacturing a phase-residual input.
        temperatures = (
            [390.0] * 30
            + torch.linspace(390.0, 300.0, 25, dtype=torch.float64).tolist()[1:]
            + [300.0] * 80
            + torch.linspace(300.0, 174.0, 40, dtype=torch.float64).tolist()[1:]
            + torch.linspace(174.0, 390.0, 130, dtype=torch.float64).tolist()[1:]
            + [390.0] * 30
        )
        fields = ["Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C"] + [
            f"R{i}" for i in range(1, 18)
        ]
        lines = [",".join(fields) + "\n"]
        timestamp = 1_000
        for phase in ("purge", "analyte", "air"):
            for temperature in temperatures:
                values = [str(1_000.0 + channel * 20.0) for channel in range(1, 18)]
                lines.append(
                    f'{timestamp},"{phase}, cycle 1",{temperature},{temperature},'
                    + ",".join(values)
                    + "\n"
                )
                timestamp += 100
            timestamp += 5_000

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "service_hold.csv"
            path.write_text("".join(lines), encoding="utf-8")
            grouped = normalize_timestamp_groups_csv(path, repair_policy="reject_malformed")
            result = build_phase_residual_sample_pt005(
                grouped,
                self.config,
                pack="Pack_1",
            )

        self.assertFalse(result.feature_ready)
        self.assertEqual(result.status, FeatureBuildStatus.SEGMENTATION_NOT_READY)
        self.assertFalse(result.target_feature_eligible)
        self.assertIn("service_band_dwell_inside_cycle", result.diagnostic_detail)

    def test_rejects_malformed_csv_as_input_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("Timestamp,UserLabel\n1,broken\n", encoding="utf-8")
            result = build_phase_residual_sample_from_csv_pt005(
                path,
                self.config,
                pack="Pack_1",
            )
        self.assertFalse(result.feature_ready)
        self.assertEqual(result.status, FeatureBuildStatus.INPUT_ERROR)
        self.assertFalse(result.target_feature_eligible)


if __name__ == "__main__":
    unittest.main()
