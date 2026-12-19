from __future__ import annotations

import unittest

import torch

from src.torch_native.preprocessing import (
    DEFAULT_PREPROCESSING_SPEC,
    CompensatedBlock,
    PreprocessingSpec,
    PreprocessingSpecError,
    SweepBounds,
    assemble_feature_sample,
    compensate_three_segments,
    find_longest_directional_sweep,
    resistance_to_conductance,
    select_sweep,
)


class TestPreprocessingSpec(unittest.TestCase):
    def test_documented_constants_are_explicit(self) -> None:
        spec = DEFAULT_PREPROCESSING_SPEC
        self.assertEqual(spec.schema_version, 2)
        self.assertEqual(spec.channel_count, 17)
        self.assertEqual(spec.adc_min_ohm, 1.0)
        self.assertEqual(spec.adc_max_ohm, 10_400_000.0)
        self.assertEqual(spec.direction_threshold_c, 0.2)
        self.assertEqual(spec.grid_min_c, 168.0)
        self.assertEqual(spec.grid_max_c, 395.0)
        self.assertEqual(spec.grid_points, 100)
        self.assertEqual(spec.butterworth_order, 1)
        self.assertEqual(spec.filter_sample_rate_hz, 40.0)
        self.assertEqual(spec.filter_cutoff_hz, 1.0)
        self.assertEqual(spec.sweep_tie_break_policy, "earliest")
        self.assertEqual(spec.interpolation_min_points, 4)

    def test_unresolved_spec_fails_closed(self) -> None:
        spec = DEFAULT_PREPROCESSING_SPEC
        self.assertFalse(spec.is_executable)
        self.assertEqual(
            spec.unresolved_fields,
            (
                "filter_application",
                "short_filter_policy",
                "filter_min_samples",
                "filter_edge_policy",
                "interpolation_domain",
                "monotonicity_policy",
                "compensation_direction",
                "csv_repair_policy",
                "channel_validity_policy",
            ),
        )
        with self.assertRaisesRegex(PreprocessingSpecError, "compensation_direction"):
            spec.require_executable()

    def test_explicit_spec_is_executable(self) -> None:
        spec = PreprocessingSpec(
            sweep_tie_break_policy="earliest",
            filter_application="zero_phase_filtfilt",
            short_filter_policy="reject",
            filter_min_samples=3,
            filter_edge_policy="steady_state",
            interpolation_domain="resistance",
            monotonicity_policy="reject",
            compensation_direction="air_minus_cycle2",
            csv_repair_policy="strict_known_repairs",
            channel_validity_policy="shared_temperature_mask",
        )
        self.assertTrue(spec.is_executable)
        self.assertIs(spec.require_executable(), spec)

    def test_fingerprint_is_stable_and_sensitive_to_configuration(self) -> None:
        first = DEFAULT_PREPROCESSING_SPEC
        same = PreprocessingSpec()
        changed = PreprocessingSpec(grid_points=101)
        self.assertEqual(first.fingerprint, same.fingerprint)
        self.assertEqual(len(first.fingerprint), 64)
        self.assertNotEqual(first.fingerprint, changed.fingerprint)
        self.assertTrue(first.cache_identity.endswith(first.fingerprint[:16]))

    def test_invalid_frequency_is_rejected(self) -> None:
        with self.assertRaises(PreprocessingSpecError):
            PreprocessingSpec(filter_sample_rate_hz=2.0, filter_cutoff_hz=1.0)

    def test_invalid_interpolation_kind_is_rejected(self) -> None:
        with self.assertRaises(PreprocessingSpecError):
            PreprocessingSpec(interpolation_kind="linear")


class TestTemperatureSegmentation(unittest.TestCase):
    def test_heating_selects_longest_contiguous_run_and_includes_endpoints(self) -> None:
        temperature = torch.tensor(
            [0.0, 1.0, 2.0, 2.1, 3.0, 4.0, 5.0, 4.0],
            dtype=torch.float32,
        )
        bounds = find_longest_directional_sweep(temperature, "heating", tie_break_policy="earliest")
        self.assertEqual(bounds, SweepBounds("heating", 3, 7))
        self.assertEqual(bounds.sample_count, 4)
        self.assertTrue(torch.allclose(select_sweep(temperature, bounds), torch.tensor([2.1, 3.0, 4.0, 5.0])))

    def test_cooling_selects_longest_contiguous_run(self) -> None:
        temperature = torch.tensor([5.0, 4.0, 3.0, 3.1, 2.0, 1.0, 0.0])
        bounds = find_longest_directional_sweep(temperature, "cooling", tie_break_policy="earliest")
        self.assertEqual(bounds, SweepBounds("cooling", 3, 7))

    def test_threshold_comparison_is_strict(self) -> None:
        temperature = torch.tensor([0.0, 0.2, 0.4], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "No continuous heating"):
            find_longest_directional_sweep(temperature, "heating", threshold_c=0.2, tie_break_policy="earliest")

    def test_equal_length_runs_choose_the_earliest(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 2.0, 2.1, 2.2, 3.2, 4.2])
        bounds = find_longest_directional_sweep(temperature, "heating", tie_break_policy="earliest")
        self.assertEqual(bounds, SweepBounds("heating", 0, 3))

    def test_equal_length_runs_can_choose_the_latest_explicitly(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 2.0, 2.1, 2.2, 3.2, 4.2])
        bounds = find_longest_directional_sweep(
            temperature, "heating", tie_break_policy="latest"
        )
        self.assertEqual(bounds, SweepBounds("heating", 4, 7))

    def test_tie_break_policy_must_be_explicit(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 2.0])
        with self.assertRaises(TypeError):
            find_longest_directional_sweep(temperature, "heating")  # type: ignore[call-arg]

    def test_no_directional_run_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_longest_directional_sweep(torch.tensor([1.0, 1.1]), "cooling", tie_break_policy="earliest")

    def test_non_finite_temperature_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_longest_directional_sweep(
                torch.tensor([1.0, float("nan"), 2.0]),
                "heating",
                tie_break_policy="earliest",
            )

    def test_invalid_direction_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_longest_directional_sweep(torch.tensor([1.0, 2.0]), "upward", tie_break_policy="earliest")  # type: ignore[arg-type]

    def test_select_sweep_rejects_out_of_range_bounds(self) -> None:
        values = torch.arange(5)
        with self.assertRaises(ValueError):
            select_sweep(values, SweepBounds("heating", 2, 8))


class TestTorchFeaturePrimitives(unittest.TestCase):
    def test_resistance_to_conductance_clips_adc_range(self) -> None:
        resistance = torch.tensor(
            [[-1.0, 1.0, 2.0, 10_400_000.0, 20_000_000.0]],
            dtype=torch.float32,
        )
        result = resistance_to_conductance(resistance)
        expected = torch.tensor(
            [[1.0, 1.0, 0.5, 1.0 / 10_400_000.0, 1.0 / 10_400_000.0]],
            dtype=torch.float32,
        )
        self.assertTrue(torch.allclose(result, expected, rtol=1e-6, atol=1e-8))

    def test_resistance_to_conductance_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            resistance_to_conductance(torch.tensor([1.0, float("inf")]))

    def test_compensation_requires_an_explicit_direction(self) -> None:
        values = torch.ones((17, 100), dtype=torch.float32)
        mask = torch.ones(100, dtype=torch.bool)
        with self.assertRaises(TypeError):
            compensate_three_segments(values, values, values, mask, mask, mask)  # type: ignore[call-arg]

    def test_air_minus_cycle2_compensation_uses_mask_intersection(self) -> None:
        first = torch.full((17, 100), 4.0)
        cycle2 = torch.full((17, 100), 1.0)
        third = torch.full((17, 100), 2.0)
        m1 = torch.ones(100, dtype=torch.bool)
        m2 = torch.ones(100, dtype=torch.bool)
        m3 = torch.ones(100, dtype=torch.bool)
        m1[3] = False
        m2[7] = False
        m3[11] = False

        result = compensate_three_segments(
            first, cycle2, third, m1, m2, m3,
            direction="air_minus_cycle2",
        )
        self.assertEqual(result.values.shape, (17, 100))
        self.assertEqual(result.mask.dtype, torch.bool)
        self.assertAlmostEqual(float(result.values[0, 0]), 2.0)
        self.assertFalse(bool(result.mask[3]))
        self.assertFalse(bool(result.mask[7]))
        self.assertFalse(bool(result.mask[11]))
        self.assertTrue(bool((result.values[:, ~result.mask] == 0).all()))

    def test_reverse_compensation_direction_reverses_sign(self) -> None:
        first = torch.full((17, 100), 4.0)
        cycle2 = torch.full((17, 100), 1.0)
        third = torch.full((17, 100), 2.0)
        mask = torch.ones(100, dtype=torch.bool)
        forward = compensate_three_segments(
            first, cycle2, third, mask, mask, mask,
            direction="air_minus_cycle2",
        )
        reverse = compensate_three_segments(
            first, cycle2, third, mask, mask, mask,
            direction="cycle2_minus_air",
        )
        self.assertTrue(torch.equal(forward.values, -reverse.values))

    def test_compensation_rejects_non_binary_mask(self) -> None:
        values = torch.ones((17, 100))
        mask = torch.ones(100)
        mask[0] = 0.5
        with self.assertRaisesRegex(ValueError, "only 0/1"):
            compensate_three_segments(
                values, values, values, mask, mask, torch.ones(100),
                direction="air_minus_cycle2",
            )

    def test_feature_assembly_matches_shared_layout(self) -> None:
        cooling_values = torch.ones((17, 100), dtype=torch.float32)
        heating_values = torch.full((17, 100), 2.0, dtype=torch.float32)
        cooling_mask = torch.ones(100, dtype=torch.bool)
        heating_mask = torch.ones(100, dtype=torch.bool)
        cooling_mask[0] = False
        heating_mask[1] = False
        cooling_values[:, 0] = 0.0
        heating_values[:, 1] = 0.0

        cooling = CompensatedBlock(cooling_values, cooling_mask)
        heating = CompensatedBlock(heating_values, heating_mask)
        features = assemble_feature_sample(cooling, heating)

        self.assertEqual(features.shape, (36, 100))
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(features[17, 0].item(), 0.0)
        self.assertEqual(features[35, 1].item(), 0.0)

    def test_feature_assembly_rejects_nonzero_invalid_positions(self) -> None:
        values = torch.ones((17, 100), dtype=torch.float32)
        mask = torch.ones(100, dtype=torch.bool)
        mask[0] = False
        bad = CompensatedBlock(values, mask)
        good = CompensatedBlock(torch.zeros_like(values), torch.zeros_like(mask))
        with self.assertRaisesRegex(ValueError, "zero at invalid"):
            assemble_feature_sample(bad, good)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_segmentation_conductance_and_compensation(self) -> None:
        temperature = torch.tensor(
            [0.0, 1.0, 2.0, 2.1, 3.0, 4.0, 5.0],
            dtype=torch.float32,
            device="cuda",
        )
        bounds = find_longest_directional_sweep(temperature, "heating", tie_break_policy="earliest")
        self.assertEqual(bounds, SweepBounds("heating", 3, 7))

        resistance = torch.full((17, 100), 2.0, device="cuda")
        conductance = resistance_to_conductance(resistance)
        self.assertTrue(torch.allclose(conductance, torch.full_like(conductance, 0.5)))

        signal = torch.ones((17, 100), device="cuda")
        mask = torch.ones(100, dtype=torch.bool, device="cuda")
        block = compensate_three_segments(
            signal * 4.0, signal, signal * 2.0, mask, mask, mask,
            direction="air_minus_cycle2",
        )
        self.assertEqual(block.values.device.type, "cuda")
        self.assertTrue(torch.allclose(block.values, torch.full_like(block.values, 2.0)))


if __name__ == "__main__":
    unittest.main()
