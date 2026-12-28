from __future__ import annotations

import unittest

from src.torch_native.q40_protocol import (
    analyte_minus_two_air,
    build_file_v_sweep_masks,
    build_v_sweep_mask,
    combine_channel_validity,
)


class TestQ40Protocol(unittest.TestCase):
    def test_full_v_sweep_includes_values_below_200_and_excludes_service(self) -> None:
        temperatures = [390, 300, 390, 380, 250, 173, 210, 300, 390]
        service = [True, True, True, False, False, False, False, False, True]
        mask = build_v_sweep_mask(
            temperatures,
            peak_before_minimum_index=3,
            minimum_index=5,
            next_peak_index=8,
            service_zone_mask=service,
        )
        self.assertEqual(mask, (False, False, False, True, True, True, True, True, False))
        self.assertTrue(mask[5])  # 173 °C is inside the approved sweep.
        self.assertFalse(mask[8])  # Service mask wins even at the next peak.

    def test_channel_censoring_does_not_change_temperature_eligibility(self) -> None:
        sweep = (False, True, True, True, False)
        mox_valid = (True, True, False, True, True)
        bme_valid = (True, True, True, True, True)
        self.assertEqual(
            combine_channel_validity(sweep, mox_valid),
            (False, True, False, True, False),
        )
        self.assertEqual(
            combine_channel_validity(sweep, bme_valid),
            sweep,
        )

    def test_three_segments_are_masked_independently(self) -> None:
        temperatures = {
            "purge": [390, 300, 173, 390],
            "analyte": [380, 250, 173, 385],
            "air": [392, 260, 174, 388],
        }
        extrema = {name: (0, 2, 3) for name in temperatures}
        service = {
            "purge": [True, False, False, False],
            "analyte": [False, False, False, False],
            "air": [False, False, False, True],
        }
        masks = build_file_v_sweep_masks(
            temperatures,
            extrema_indices=extrema,
            service_zone_masks=service,
        )
        self.assertEqual(masks["purge"], (False, True, True, True))
        self.assertEqual(masks["analyte"], (True, True, True, True))
        self.assertEqual(masks["air"], (True, True, True, False))

    def test_invalid_or_ambiguous_extrema_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "peak < minimum < next_peak"):
            build_v_sweep_mask(
                [390, 300, 173, 390],
                peak_before_minimum_index=2,
                minimum_index=1,
                next_peak_index=3,
                service_zone_mask=[False] * 4,
            )
        with self.assertRaisesRegex(ValueError, "peak→minimum→peak"):
            build_v_sweep_mask(
                [200, 300, 390, 250],
                peak_before_minimum_index=1,
                minimum_index=2,
                next_peak_index=3,
                service_zone_mask=[False] * 4,
            )

    def test_analyte_minus_two_air_uses_only_common_eligible_positions(self) -> None:
        values = analyte_minus_two_air(
            [10, 20, 30, 40],
            [20, 40, 60, 80],
            [12, 22, 32, 42],
            [True] * 4,
            [True, True, False, True],
            [True] * 4,
        )
        self.assertEqual(values, (9.0, 19.0, 39.0))

    def test_segment_roster_must_be_complete(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly purge, analyte and air"):
            build_file_v_sweep_masks(
                {"purge": [390, 173, 390]},
                extrema_indices={"purge": (0, 1, 2)},
                service_zone_masks={"purge": [False] * 3},
            )


if __name__ == "__main__":
    unittest.main()
