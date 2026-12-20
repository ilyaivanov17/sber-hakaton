from __future__ import annotations

import unittest

import torch

from src.torch_native.preprocessing.filtering import (
    butterworth_filter_temperature,
    butterworth_first_order_coefficients,
)
from src.torch_native.preprocessing.spec import (
    PreprocessingSpec,
    PreprocessingSpecError,
)


def filter_spec(
    *,
    application: str = "causal",
    edge_policy: str = "steady_state",
    short_policy: str = "reject",
    min_samples: int = 3,
    pad_length: int | None = None,
) -> PreprocessingSpec:
    return PreprocessingSpec(
        filter_application=application,
        filter_edge_policy=edge_policy,
        filter_pad_length=pad_length,
        short_filter_policy=short_policy,
        filter_min_samples=min_samples,
    )


class TestButterworthTemperatureFilter(unittest.TestCase):
    def test_first_order_coefficients_match_bilinear_design(self) -> None:
        b0, b1, a1 = butterworth_first_order_coefficients(40.0, 1.0)
        self.assertAlmostEqual(b0, 0.07295966, places=7)
        self.assertAlmostEqual(b1, 0.07295966, places=7)
        self.assertAlmostEqual(a1, -0.85408069, places=7)

    def test_invalid_cutoff_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            butterworth_first_order_coefficients(40.0, 20.0)

    def test_causal_steady_state_preserves_constant_temperature(self) -> None:
        temperature = torch.full((64,), 330.0, dtype=torch.float64)
        filtered = butterworth_filter_temperature(
            temperature,
            filter_spec(application="causal", edge_policy="steady_state"),
        )
        self.assertTrue(torch.allclose(filtered, temperature, atol=1e-10, rtol=0.0))

    def test_causal_zero_state_has_explicit_initial_transient(self) -> None:
        temperature = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        filtered = butterworth_filter_temperature(
            temperature,
            filter_spec(application="causal", edge_policy="zero_state"),
        )
        b0, _, _ = butterworth_first_order_coefficients()
        self.assertAlmostEqual(float(filtered[0]), b0, places=12)
        self.assertGreater(float(filtered[1]), float(filtered[0]))
        self.assertGreater(float(filtered[1]), float(filtered[2]))

    def test_zero_phase_steady_state_preserves_constant_temperature(self) -> None:
        temperature = torch.full((64,), 225.0, dtype=torch.float32)
        filtered = butterworth_filter_temperature(
            temperature,
            filter_spec(application="zero_phase_filtfilt", edge_policy="steady_state"),
        )
        self.assertTrue(torch.allclose(filtered, temperature, atol=1e-5, rtol=0.0))

    def test_zero_phase_reflect_padding_preserves_shape_and_finiteness(self) -> None:
        temperature = torch.tensor([170.0, 171.0, 175.0, 180.0, 190.0], dtype=torch.float32)
        filtered = butterworth_filter_temperature(
            temperature,
            filter_spec(
                application="zero_phase_filtfilt",
                edge_policy="reflect_pad",
                pad_length=9,
                min_samples=3,
            ),
        )
        self.assertEqual(filtered.shape, temperature.shape)
        self.assertEqual(filtered.dtype, temperature.dtype)
        self.assertEqual(filtered.device, temperature.device)
        self.assertTrue(bool(torch.isfinite(filtered).all()))

    def test_short_series_reject_policy_raises(self) -> None:
        temperature = torch.tensor([1.0, 2.0], dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "filter_min_samples=3"):
            butterworth_filter_temperature(
                temperature,
                filter_spec(min_samples=3, short_policy="reject"),
            )

    def test_short_series_skip_policy_returns_unchanged_clone(self) -> None:
        temperature = torch.tensor([1.0, 2.0], dtype=torch.float32)
        filtered = butterworth_filter_temperature(
            temperature,
            filter_spec(min_samples=3, short_policy="skip"),
        )
        self.assertTrue(torch.equal(filtered, temperature))
        self.assertIsNot(filtered, temperature)

    def test_unconfigured_filter_policy_fails_closed(self) -> None:
        with self.assertRaisesRegex(PreprocessingSpecError, "Temperature filter is not configured"):
            butterworth_filter_temperature(torch.tensor([1.0, 2.0, 3.0]), PreprocessingSpec())

    def test_reflect_padding_requires_explicit_length(self) -> None:
        with self.assertRaisesRegex(PreprocessingSpecError, "filter_pad_length is required"):
            PreprocessingSpec(
                filter_application="zero_phase_filtfilt",
                filter_edge_policy="reflect_pad",
                short_filter_policy="reject",
                filter_min_samples=3,
            )

    def test_causal_mode_rejects_reflect_padding(self) -> None:
        with self.assertRaisesRegex(PreprocessingSpecError, "only supported for zero_phase"):
            PreprocessingSpec(
                filter_application="causal",
                filter_edge_policy="reflect_pad",
                filter_pad_length=5,
                short_filter_policy="reject",
                filter_min_samples=3,
            )

    def test_temperature_filter_rejects_invalid_input_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "1D tensor"):
            butterworth_filter_temperature(
                torch.ones((3, 4), dtype=torch.float32),
                filter_spec(),
            )

    def test_temperature_filter_rejects_non_float32_float64(self) -> None:
        with self.assertRaisesRegex(TypeError, "float32 or torch.float64"):
            butterworth_filter_temperature(
                torch.ones(4, dtype=torch.float16),
                filter_spec(),
            )

    def test_temperature_filter_rejects_non_finite_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            butterworth_filter_temperature(
                torch.tensor([1.0, float("nan"), 3.0]),
                filter_spec(),
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_zero_phase_filter_stays_on_cuda(self) -> None:
        temperature = torch.linspace(168.0, 395.0, 100, device="cuda")
        filtered = butterworth_filter_temperature(
            temperature,
            filter_spec(
                application="zero_phase_filtfilt",
                edge_policy="reflect_pad",
                pad_length=12,
                min_samples=8,
            ),
        )
        self.assertEqual(filtered.device.type, "cuda")
        self.assertEqual(filtered.shape, temperature.shape)
        self.assertTrue(bool(torch.isfinite(filtered).all()))
