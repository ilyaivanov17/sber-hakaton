from __future__ import annotations

import unittest

import torch

from src.torch_native.preprocessing.interpolation import (
    cubic_spline_interpolate,
    interpolate_resistance_segment,
)
from src.torch_native.preprocessing.spec import (
    PreprocessingSpec,
    PreprocessingSpecError,
)


def interpolation_spec(
    *,
    domain: str = "resistance",
    monotonicity: str = "reject",
    grid_min: float = 0.0,
    grid_max: float = 5.0,
    grid_points: int = 11,
) -> PreprocessingSpec:
    return PreprocessingSpec(
        interpolation_domain=domain,
        monotonicity_policy=monotonicity,
        grid_min_c=grid_min,
        grid_max_c=grid_max,
        grid_points=grid_points,
    )


class TestNotAKnotCubicSpline(unittest.TestCase):
    def test_reproduces_cubic_polynomial_on_nonuniform_knots(self) -> None:
        x = torch.tensor([0.0, 0.4, 1.3, 2.7, 4.0, 6.5], dtype=torch.float64)
        query = torch.tensor([0.0, 0.2, 0.9, 1.8, 3.2, 5.4, 6.5], dtype=torch.float64)
        channels = []
        expected = []
        for channel in range(17):
            a = 0.03 * (channel + 1)
            b = -0.07 * (channel + 2)
            c = 0.2 * (channel + 1)
            d = 2.0 + channel
            channels.append(a * x.pow(3) + b * x.square() + c * x + d)
            expected.append(a * query.pow(3) + b * query.square() + c * query + d)
        values = torch.stack(channels)
        expected_values = torch.stack(expected)

        actual = cubic_spline_interpolate(x, values, query)

        self.assertTrue(torch.allclose(actual, expected_values, atol=1e-10, rtol=1e-10))

    def test_interpolates_all_knots_exactly(self) -> None:
        x = torch.tensor([0.0, 1.0, 2.0, 4.0], dtype=torch.float64)
        values = torch.stack((x.pow(2), 3.0 * x + 1.0))
        result = cubic_spline_interpolate(x, values, x)
        self.assertTrue(torch.allclose(result, values, atol=1e-12, rtol=1e-12))

    def test_rejects_non_increasing_knots(self) -> None:
        x = torch.tensor([0.0, 1.0, 1.0, 3.0], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            cubic_spline_interpolate(x, torch.ones((2, 4), dtype=torch.float64), torch.tensor([1.5], dtype=torch.float64))

    def test_rejects_query_outside_interpolation_interval(self) -> None:
        x = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "inside the interpolation interval"):
            cubic_spline_interpolate(x, torch.ones((1, 4), dtype=torch.float64), torch.tensor([-0.1], dtype=torch.float64))

    def test_requires_at_least_four_knots(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least four knots"):
            cubic_spline_interpolate(
                torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64),
                torch.ones((1, 3), dtype=torch.float64),
                torch.tensor([1.0], dtype=torch.float64),
            )

    def test_rejects_non_finite_inputs(self) -> None:
        x = torch.tensor([0.0, 1.0, 2.0, float("nan")], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            cubic_spline_interpolate(x, torch.ones((1, 4), dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))

    def test_rejects_invalid_shapes_and_devices(self) -> None:
        x = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "values must have shape"):
            cubic_spline_interpolate(x, torch.ones((4, 1), dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))
        with self.assertRaisesRegex(TypeError, "same dtype"):
            cubic_spline_interpolate(x, torch.ones((1, 4), dtype=torch.float32), torch.tensor([1.0], dtype=torch.float64))

    def test_rejects_unsupported_boundary_condition(self) -> None:
        x = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "not_a_knot"):
            cubic_spline_interpolate(
                x, torch.ones((1, 4), dtype=torch.float64),
                torch.tensor([1.0], dtype=torch.float64),
                boundary_condition="natural",
            )


class TestTemperatureGridInterpolation(unittest.TestCase):
    def test_minimum_interpolation_points_cannot_be_lowered_below_cubic_requirement(self) -> None:
        with self.assertRaisesRegex(PreprocessingSpecError, "integer >= 4"):
            PreprocessingSpec(interpolation_min_points=3)

    def test_resistance_domain_interpolates_then_converts_to_conductance(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
        resistance = torch.stack([100.0 + 10.0 * temperature.pow(2) for _ in range(17)])
        spec = interpolation_spec()

        result = interpolate_resistance_segment(
            temperature, resistance, direction="heating", spec=spec,
        )

        expected_resistance = 100.0 + 10.0 * result.temperature_grid.pow(2)
        expected = torch.reciprocal(expected_resistance)
        self.assertTrue(bool(result.mask.all()))
        self.assertTrue(torch.allclose(result.values, expected.unsqueeze(0).expand(17, -1), atol=1e-10, rtol=1e-10))
        self.assertEqual(tuple(result.values.shape), (17, 11))

    def test_conductance_and_resistance_domains_are_explicit_and_non_equivalent(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
        resistance = torch.stack([torch.tensor([2.0, 3.0, 8.0, 9.0, 13.0, 17.0], dtype=torch.float64) for _ in range(17)])
        resistance_result = interpolate_resistance_segment(
            temperature, resistance, direction="heating",
            spec=interpolation_spec(domain="resistance"),
        )
        conductance_result = interpolate_resistance_segment(
            temperature, resistance, direction="heating",
            spec=interpolation_spec(domain="conductance"),
        )
        self.assertTrue(torch.equal(resistance_result.mask, conductance_result.mask))
        self.assertFalse(torch.allclose(resistance_result.values, conductance_result.values, atol=1e-12, rtol=1e-12))

    def test_outside_observed_range_is_zero_and_masked(self) -> None:
        temperature = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        resistance = torch.full((17, 4), 4.0, dtype=torch.float64)
        result = interpolate_resistance_segment(
            temperature, resistance, direction="heating",
            spec=interpolation_spec(grid_min=0.0, grid_max=5.0, grid_points=6),
        )
        self.assertEqual(result.mask.tolist(), [False, True, True, True, True, False])
        self.assertTrue(bool((result.values[:, ~result.mask] == 0).all()))
        self.assertTrue(bool(result.mask.device == result.values.device))

    def test_cooling_is_reversed_to_increasing_temperature(self) -> None:
        ascending_temperature = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
        ascending_resistance = torch.stack([50.0 + 2.0 * ascending_temperature.pow(2) for _ in range(17)])
        heating = interpolate_resistance_segment(
            ascending_temperature, ascending_resistance, direction="heating",
            spec=interpolation_spec(),
        )
        cooling = interpolate_resistance_segment(
            torch.flip(ascending_temperature, dims=(0,)),
            torch.flip(ascending_resistance, dims=(1,)),
            direction="cooling", spec=interpolation_spec(),
        )
        self.assertTrue(torch.equal(heating.mask, cooling.mask))
        self.assertTrue(torch.allclose(heating.values, cooling.values, atol=1e-12, rtol=1e-12))
        self.assertEqual(cooling.source_indices.tolist(), [5, 4, 3, 2, 1, 0])

    def test_reject_monotonicity_policy_fails_on_duplicate_or_reversal(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 1.0, 3.0, 4.0], dtype=torch.float64)
        resistance = torch.full((17, 5), 10.0, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "not strictly increasing"):
            interpolate_resistance_segment(
                temperature, resistance, direction="heating",
                spec=interpolation_spec(monotonicity="reject"),
            )

    def test_drop_non_increasing_policy_keeps_strictly_increasing_subsequence(self) -> None:
        temperature = torch.tensor([0.0, 2.0, 1.0, 1.5, 3.0, 4.0], dtype=torch.float64)
        resistance = torch.stack([10.0 + temperature for _ in range(17)])
        result = interpolate_resistance_segment(
            temperature, resistance, direction="heating",
            spec=interpolation_spec(monotonicity="drop_non_increasing"),
        )
        self.assertEqual(result.source_indices.tolist(), [0, 1, 4, 5])
        self.assertEqual(result.mask.tolist(), [True] * 9 + [False] * 2)

    def test_cubic_interpolation_requires_four_retained_samples(self) -> None:
        temperature = torch.tensor([0.0, 2.0, 1.0, 3.0], dtype=torch.float64)
        resistance = torch.full((17, 4), 10.0, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "at least 4 strictly increasing samples"):
            interpolate_resistance_segment(
                temperature, resistance, direction="heating",
                spec=interpolation_spec(monotonicity="drop_non_increasing"),
            )

    def test_interpolation_configuration_fails_closed(self) -> None:
        temperature = torch.arange(5, dtype=torch.float64)
        resistance = torch.full((17, 5), 10.0, dtype=torch.float64)
        with self.assertRaisesRegex(PreprocessingSpecError, "interpolation_domain, monotonicity_policy"):
            interpolate_resistance_segment(
                temperature, resistance, direction="heating", spec=PreprocessingSpec(),
            )

    def test_interpolation_output_respects_adc_clipping(self) -> None:
        temperature = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        resistance = torch.stack([torch.tensor([-1.0, 2.0, 4.0, 8.0, 20_000_000.0], dtype=torch.float64) for _ in range(17)])
        result = interpolate_resistance_segment(
            temperature, resistance, direction="heating",
            spec=interpolation_spec(),
        )
        self.assertTrue(bool(torch.isfinite(result.values).all()))
        self.assertTrue(bool((result.values <= 1.0).all()))
        self.assertTrue(bool((result.values >= 0.0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_cubic_interpolation_stays_on_device(self) -> None:
        temperature = torch.linspace(0.0, 5.0, 8, device="cuda", dtype=torch.float32)
        resistance = torch.stack([100.0 + temperature.square() for _ in range(17)])
        result = interpolate_resistance_segment(
            temperature, resistance, direction="heating",
            spec=interpolation_spec(),
        )
        self.assertEqual(result.values.device.type, "cuda")
        self.assertEqual(result.mask.device.type, "cuda")
        self.assertTrue(bool(torch.isfinite(result.values).all()))


if __name__ == "__main__":
    unittest.main()
