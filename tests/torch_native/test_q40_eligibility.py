from __future__ import annotations

import unittest

import torch

from src.torch_native.q40_eligibility import (
    Q40AnnotationSet,
    Q40EventInterval,
    Q40EventKind,
    Q40LegStatus,
    Q40TimestampEventInterval,
    map_q40_annotation_set_to_indices,
    validate_q40_leg,
    validate_q40_v_sweep,
)


SOURCE = "synthetic-fixture-only"


def tensor(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def informative(count: int, direction: str) -> tuple[Q40EventInterval, ...]:
    return (
        Q40EventInterval(
            start=0,
            stop=count,
            kind=Q40EventKind.INFORMATIVE_V_SWEEP,
            direction=direction,
        ),
    )


RAW_SHA256 = "a" * 64


def make_annotation_set(
    *,
    intervals: tuple[Q40TimestampEventInterval, ...] | None = None,
    reviewed: bool = True,
    complete: bool = True,
) -> Q40AnnotationSet:
    return Q40AnnotationSet(
        schema_version=1,
        pack="Pack_1",
        sensor="A",
        measurement_id="Pack_1__Analyte_1__synthetic-001",
        phase="analyte",
        raw_file_sha256=RAW_SHA256,
        annotation_source="synthetic-review-fixture",
        reviewed_by="synthetic-reviewer",
        reviewed=reviewed,
        complete=complete,
        intervals=(
            (
                Q40TimestampEventInterval(
                    10.0,
                    30.0,
                    Q40EventKind.INFORMATIVE_V_SWEEP,
                    "cooling",
                ),
            )
            if intervals is None
            else intervals
        ),
    )


class TestQ40TimestampAnnotationMapping(unittest.TestCase):
    def map_set(self, annotation_set: Q40AnnotationSet, timestamps: list[float]):
        return map_q40_annotation_set_to_indices(
            tensor(timestamps),
            annotation_set,
            expected_pack="Pack_1",
            expected_sensor="A",
            expected_measurement_id="Pack_1__Analyte_1__synthetic-001",
            expected_phase="analyte",
            expected_raw_file_sha256=RAW_SHA256,
        )

    def test_exact_timestamp_boundaries_map_to_half_open_indices(self) -> None:
        annotation_set = make_annotation_set()
        mapped = self.map_set(annotation_set, [10.0, 20.0, 30.0])

        self.assertTrue(mapped.annotations_complete)
        self.assertTrue(mapped.boundary_resolved)
        self.assertEqual(mapped.reason_code, "annotation_set_reviewed_complete")
        self.assertEqual(len(mapped.event_intervals), 1)
        self.assertEqual(mapped.event_intervals[0], Q40EventInterval(
            0, 3, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"
        ))

        leg = validate_q40_leg(
            tensor([10.0, 20.0, 30.0]),
            tensor([350.0, 300.0, 250.0]),
            phase="analyte",
            direction="cooling",
            event_intervals=mapped.event_intervals,
            annotations_complete=mapped.annotations_complete,
            annotation_source=mapped.annotation_source,
        )
        self.assertIs(leg.status, Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS)

    def test_missing_exact_boundary_is_not_rounded_or_nearest_matched(self) -> None:
        annotation_set = make_annotation_set(
            intervals=(
                Q40TimestampEventInterval(
                    10.0,
                    25.0,
                    Q40EventKind.INFORMATIVE_V_SWEEP,
                    "cooling",
                ),
            )
        )
        mapped = self.map_set(annotation_set, [10.0, 20.0, 30.0])
        self.assertFalse(mapped.annotations_complete)
        self.assertFalse(mapped.boundary_resolved)
        self.assertEqual(mapped.reason_code, "ambiguous_timestamp_boundary_missing")
        self.assertEqual(mapped.event_intervals, ())

    def test_unreviewed_or_incomplete_annotation_never_sets_complete(self) -> None:
        unreviewed = self.map_set(
            make_annotation_set(reviewed=False),
            [10.0, 20.0, 30.0],
        )
        incomplete = self.map_set(
            make_annotation_set(complete=False),
            [10.0, 20.0, 30.0],
        )
        self.assertFalse(unreviewed.annotations_complete)
        self.assertEqual(unreviewed.reason_code, "ambiguous_annotation_not_reviewed")
        self.assertFalse(incomplete.annotations_complete)
        self.assertEqual(incomplete.reason_code, "ambiguous_annotation_set_incomplete")

    def test_manifest_identity_must_match_expected_sensor_pack_measurement_phase_and_hash(self) -> None:
        annotation_set = make_annotation_set()
        with self.assertRaisesRegex(ValueError, "sensor mismatch"):
            map_q40_annotation_set_to_indices(
                tensor([10.0, 20.0, 30.0]),
                annotation_set,
                expected_pack="Pack_1",
                expected_sensor="B",
                expected_measurement_id="Pack_1__Analyte_1__synthetic-001",
                expected_phase="analyte",
                expected_raw_file_sha256=RAW_SHA256,
            )
        with self.assertRaisesRegex(ValueError, "pack mismatch"):
            map_q40_annotation_set_to_indices(
                tensor([10.0, 20.0, 30.0]),
                annotation_set,
                expected_pack="Pack_2",
                expected_sensor="A",
                expected_measurement_id="Pack_1__Analyte_1__synthetic-001",
                expected_phase="analyte",
                expected_raw_file_sha256=RAW_SHA256,
            )
        with self.assertRaisesRegex(ValueError, "measurement_id mismatch"):
            map_q40_annotation_set_to_indices(
                tensor([10.0, 20.0, 30.0]),
                annotation_set,
                expected_pack="Pack_1",
                expected_sensor="A",
                expected_measurement_id="different-id",
                expected_phase="analyte",
                expected_raw_file_sha256=RAW_SHA256,
            )
        with self.assertRaisesRegex(ValueError, "phase mismatch"):
            map_q40_annotation_set_to_indices(
                tensor([10.0, 20.0, 30.0]),
                annotation_set,
                expected_pack="Pack_1",
                expected_sensor="A",
                expected_measurement_id="Pack_1__Analyte_1__synthetic-001",
                expected_phase="purge",
                expected_raw_file_sha256=RAW_SHA256,
            )
        with self.assertRaisesRegex(ValueError, "raw-file SHA-256 mismatch"):
            map_q40_annotation_set_to_indices(
                tensor([10.0, 20.0, 30.0]),
                annotation_set,
                expected_pack="Pack_1",
                expected_sensor="A",
                expected_measurement_id="Pack_1__Analyte_1__synthetic-001",
                expected_phase="analyte",
                expected_raw_file_sha256="b" * 64,
            )

    def test_invalid_timestamp_axis_fails_closed(self) -> None:
        duplicate = self.map_set(make_annotation_set(), [10.0, 20.0, 20.0])
        self.assertFalse(duplicate.annotations_complete)
        self.assertFalse(duplicate.boundary_resolved)
        self.assertEqual(duplicate.reason_code, "ambiguous_timestamp_order")


class TestQ40LegEligibility(unittest.TestCase):
    def validate(
        self,
        temperatures: list[float],
        *,
        direction: str = "cooling",
        intervals: tuple[Q40EventInterval, ...] | None = None,
        complete: bool = True,
        timestamps: list[float] | None = None,
    ):
        count = len(temperatures)
        return validate_q40_leg(
            tensor(timestamps or [float(index) for index in range(count)]),
            tensor(temperatures),
            phase="analyte",
            direction=direction,
            event_intervals=informative(count, direction) if intervals is None else intervals,
            annotations_complete=complete,
            annotation_source=SOURCE,
        )

    def test_normal_monotonic_cooling_and_heating_keep_300_degree_crossing(self) -> None:
        cooling = self.validate(
            [397.0, 360.0, 330.0, 310.0, 300.0, 290.0, 250.0, 175.0],
            direction="cooling",
        )
        heating = self.validate(
            [175.0, 250.0, 290.0, 300.0, 310.0, 330.0, 360.0, 397.0],
            direction="heating",
        )

        self.assertIs(cooling.status, Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS)
        self.assertIs(heating.status, Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS)
        self.assertTrue(bool(cooling.sample_mask.all()))
        self.assertTrue(bool(heating.sample_mask.all()))
        self.assertEqual(cooling.reason_codes[4], "eligible_v_cooling")
        self.assertEqual(heating.reason_codes[3], "eligible_v_heating")

    def test_no_unapproved_low_or_high_temperature_cutoff_is_applied(self) -> None:
        result = self.validate(
            [410.0, 350.0, 240.0, 165.0, 130.0],
            direction="cooling",
        )
        self.assertIs(result.status, Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS)
        self.assertTrue(bool(result.sample_mask.all()))

    def test_incomplete_event_annotations_fail_closed(self) -> None:
        result = self.validate(
            [390.0, 350.0, 300.0, 250.0],
            complete=False,
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertFalse(bool(result.sample_mask.any()))
        self.assertEqual(set(result.reason_codes), {"ambiguous_annotation_set_incomplete"})

    def test_unannotated_gap_fails_closed(self) -> None:
        intervals = (
            Q40EventInterval(0, 2, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
            Q40EventInterval(3, 5, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
        )
        result = self.validate(
            [390.0, 350.0, 330.0, 300.0, 250.0],
            intervals=intervals,
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(result.reason_codes[2], "ambiguous_annotation_gap")
        self.assertFalse(bool(result.sample_mask.any()))

    def test_overlapping_event_annotations_fail_closed(self) -> None:
        intervals = (
            Q40EventInterval(0, 4, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
            Q40EventInterval(3, 5, Q40EventKind.SERVICE_HOLD),
        )
        result = self.validate(
            [390.0, 350.0, 330.0, 300.0, 250.0],
            intervals=intervals,
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(result.reason_codes[3], "ambiguous_overlapping_event_annotations")
        self.assertEqual(result.reason_codes[4], "excluded_service_hold")
        self.assertFalse(bool(result.sample_mask.any()))

    def test_service_hold_is_excluded_without_a_temperature_band_threshold(self) -> None:
        intervals = (
            Q40EventInterval(0, 3, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
            Q40EventInterval(3, 6, Q40EventKind.SERVICE_HOLD),
            Q40EventInterval(6, 8, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
        )
        result = self.validate(
            [335.0, 320.0, 305.0, 300.0, 300.0, 300.0, 290.0, 275.0],
            intervals=intervals,
        )
        self.assertIs(result.status, Q40LegStatus.EXCLUDED_BY_ANNOTATION)
        self.assertFalse(bool(result.sample_mask.any()))
        self.assertTrue(all(result.reason_codes[index] == "excluded_service_hold" for index in range(3, 6)))

    def test_gas_replacement_is_excluded(self) -> None:
        intervals = (
            Q40EventInterval(0, 2, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
            Q40EventInterval(2, 4, Q40EventKind.GAS_REPLACEMENT),
            Q40EventInterval(4, 6, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
        )
        result = self.validate(
            [390.0, 350.0, 330.0, 310.0, 290.0, 250.0],
            intervals=intervals,
        )
        self.assertIs(result.status, Q40LegStatus.EXCLUDED_BY_ANNOTATION)
        self.assertEqual(result.reason_codes[2], "excluded_gas_change")
        self.assertEqual(result.reason_codes[3], "excluded_gas_change")
        self.assertFalse(bool(result.sample_mask.any()))

    def test_short_transition_loop_is_excluded_by_annotation(self) -> None:
        temperatures = [390.0, 295.0, 300.0, 390.0]
        intervals = (
            Q40EventInterval(0, 4, Q40EventKind.SHORT_TRANSITION),
        )
        result = self.validate(temperatures, intervals=intervals)
        self.assertIs(result.status, Q40LegStatus.EXCLUDED_BY_ANNOTATION)
        self.assertEqual(set(result.reason_codes), {"excluded_short_transition"})
        self.assertFalse(bool(result.sample_mask.any()))

    def test_non_monotonic_short_loop_fails_closed_even_if_labelled_informative(self) -> None:
        result = self.validate([390.0, 295.0, 300.0, 390.0])
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(set(result.reason_codes), {"ambiguous_non_monotonic_thermal_leg"})
        self.assertFalse(bool(result.sample_mask.any()))

    def test_unstable_transition_is_excluded(self) -> None:
        intervals = (Q40EventInterval(0, 5, Q40EventKind.UNSTABLE),)
        result = self.validate(
            [390.0, 350.0, 355.0, 320.0, 300.0],
            intervals=intervals,
        )
        self.assertIs(result.status, Q40LegStatus.EXCLUDED_BY_ANNOTATION)
        self.assertEqual(set(result.reason_codes), {"excluded_unstable"})

    def test_ambiguous_boundary_is_not_admitted(self) -> None:
        intervals = (
            Q40EventInterval(0, 2, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
            Q40EventInterval(2, 3, Q40EventKind.AMBIGUOUS_BOUNDARY),
            Q40EventInterval(3, 5, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
        )
        result = self.validate(
            [390.0, 350.0, 330.0, 300.0, 250.0],
            intervals=intervals,
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(result.reason_codes[2], "ambiguous_boundary")
        self.assertFalse(bool(result.sample_mask.any()))

    def test_direction_mismatch_fails_closed(self) -> None:
        result = self.validate(
            [390.0, 350.0, 300.0, 250.0],
            direction="cooling",
            intervals=informative(4, "heating"),
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(set(result.reason_codes), {"ambiguous_event_direction_mismatch"})

    def test_flat_step_fails_closed_without_a_dwell_threshold(self) -> None:
        result = self.validate([390.0, 350.0, 300.0, 300.0, 250.0])
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(set(result.reason_codes), {"ambiguous_non_monotonic_thermal_leg"})

    def test_timestamp_duplicate_or_reversal_fails_closed(self) -> None:
        result = self.validate(
            [390.0, 350.0, 300.0, 250.0],
            timestamps=[0.0, 1.0, 1.0, 3.0],
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(set(result.reason_codes), {"ambiguous_timestamp_order"})

    def test_non_finite_measurement_fails_closed(self) -> None:
        result = self.validate([390.0, 350.0, float("nan"), 250.0])
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertEqual(set(result.reason_codes), {"ambiguous_non_finite_temperature"})

    def test_event_interval_outside_leg_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.validate(
                [390.0, 350.0, 300.0],
                intervals=(
                    Q40EventInterval(0, 4, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
                ),
            )

    def test_invalid_phase_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "semantic UserLabel phases"):
            validate_q40_leg(
                tensor([0.0, 1.0, 2.0]),
                tensor([390.0, 350.0, 300.0]),
                phase="Analyte_1",
                direction="cooling",
                event_intervals=informative(3, "cooling"),
                annotations_complete=True,
                annotation_source=SOURCE,
            )


class TestQ40PairedVSweep(unittest.TestCase):
    def validate_pair(
        self,
        *,
        cooling_temperatures: list[float] | None = None,
        heating_temperatures: list[float] | None = None,
        cooling_intervals: tuple[Q40EventInterval, ...] | None = None,
        heating_intervals: tuple[Q40EventInterval, ...] | None = None,
        cooling_timestamps: list[float] | None = None,
        heating_timestamps: list[float] | None = None,
    ):
        cooling_temperatures = cooling_temperatures or [400.0, 350.0, 300.0, 240.0, 165.0]
        heating_temperatures = heating_temperatures or [165.0, 240.0, 300.0, 350.0, 400.0]
        cooling_timestamps = cooling_timestamps or [0.0, 1.0, 2.0, 3.0, 4.0]
        heating_timestamps = heating_timestamps or [4.0, 5.0, 6.0, 7.0, 8.0]
        return validate_q40_v_sweep(
            tensor(cooling_timestamps),
            tensor(cooling_temperatures),
            tensor(heating_timestamps),
            tensor(heating_temperatures),
            phase="purge",
            cooling_event_intervals=(
                informative(len(cooling_temperatures), "cooling")
                if cooling_intervals is None
                else cooling_intervals
            ),
            heating_event_intervals=(
                informative(len(heating_temperatures), "heating")
                if heating_intervals is None
                else heating_intervals
            ),
            cooling_annotations_complete=True,
            heating_annotations_complete=True,
            annotation_source=SOURCE,
        )

    def test_paired_v_sweep_accepts_shared_trough_and_300_crossings(self) -> None:
        result = self.validate_pair()
        self.assertIs(result.status, Q40LegStatus.ELIGIBLE_UNDER_ANNOTATIONS)
        self.assertTrue(bool(result.cooling_mask.all()))
        self.assertTrue(bool(result.heating_mask.all()))

    def test_pair_ambiguity_takes_precedence_over_other_leg_exclusion(self) -> None:
        ambiguous_cooling = (
            Q40EventInterval(0, 4, Q40EventKind.INFORMATIVE_V_SWEEP, "cooling"),
            Q40EventInterval(3, 5, Q40EventKind.AMBIGUOUS_BOUNDARY),
        )
        service_heating = (Q40EventInterval(1, 3, Q40EventKind.SERVICE_HOLD),)
        result = self.validate_pair(
            cooling_intervals=ambiguous_cooling,
            heating_intervals=service_heating,
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertFalse(bool(result.cooling_mask.any()))
        self.assertFalse(bool(result.heating_mask.any()))

    def test_paired_v_sweep_rejects_mismatched_trough_temperature(self) -> None:
        result = self.validate_pair(
            heating_temperatures=[166.0, 240.0, 300.0, 350.0, 400.0]
        )
        self.assertIs(result.status, Q40LegStatus.AMBIGUOUS_FAIL_CLOSED)
        self.assertFalse(bool(result.cooling_mask.any()))
        self.assertFalse(bool(result.heating_mask.any()))
        self.assertEqual(set(result.cooling_reason_codes), {"ambiguous_shared_trough_mismatch"})

    def test_paired_v_sweep_rejects_half_cycle_if_other_leg_has_service_hold(self) -> None:
        service = (
            Q40EventInterval(0, 1, Q40EventKind.INFORMATIVE_V_SWEEP, "heating"),
            Q40EventInterval(1, 3, Q40EventKind.SERVICE_HOLD),
            Q40EventInterval(3, 5, Q40EventKind.INFORMATIVE_V_SWEEP, "heating"),
        )
        result = self.validate_pair(heating_intervals=service)
        self.assertIs(result.status, Q40LegStatus.EXCLUDED_BY_ANNOTATION)
        self.assertFalse(bool(result.cooling_mask.any()))
        self.assertFalse(bool(result.heating_mask.any()))
        self.assertEqual(
            set(result.cooling_reason_codes),
            {"excluded_paired_v_sweep_other_leg_excluded"},
        )
        self.assertEqual(
            result.heating_reason_codes[1:3],
            ("excluded_service_hold", "excluded_service_hold"),
        )


if __name__ == "__main__":
    unittest.main()
