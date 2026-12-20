"""Versioned configuration for reconstructed MOX preprocessing."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math


class PreprocessingSpecError(ValueError):
    """Raised when a preprocessing specification is invalid or incomplete."""


_FILTER_APPLICATIONS = {"zero_phase_filtfilt", "causal"}
_SWEEP_TIE_BREAK_POLICIES = {"earliest", "latest"}
_SHORT_FILTER_POLICIES = {"reject", "skip"}
_FILTER_EDGE_POLICIES = {"steady_state", "zero_state", "reflect_pad"}
_INTERPOLATION_DOMAINS = {"resistance", "conductance"}
_INTERPOLATION_BOUNDARY_CONDITIONS = {"not_a_knot"}
_MONOTONICITY_POLICIES = {"reject", "drop_non_increasing"}
_COMPENSATION_DIRECTIONS = {"air_minus_cycle2", "cycle2_minus_air"}
_CSV_REPAIR_POLICIES = {"strict_known_repairs", "reject_malformed"}
_CHANNEL_VALIDITY_POLICIES = {
    "shared_temperature_mask",
    "per_channel_feature_mask",
}


@dataclass(frozen=True)
class PreprocessingSpec:
    """Immutable versioned parameters for one raw-measurement feature pipeline."""

    schema_version: int = 2
    identifier: str = "mox_written_pipeline_v2"
    channel_count: int = 17
    adc_min_ohm: float = 1.0
    adc_max_ohm: float = 10_400_000.0
    direction_threshold_c: float = 0.2
    sweep_tie_break_policy: str | None = "earliest"
    grid_min_c: float = 168.0
    grid_max_c: float = 395.0
    grid_points: int = 100
    butterworth_order: int = 1
    filter_sample_rate_hz: float = 40.0
    filter_cutoff_hz: float = 1.0
    filter_application: str | None = None
    short_filter_policy: str | None = None
    filter_min_samples: int | None = None
    filter_edge_policy: str | None = None
    filter_pad_length: int | None = None
    interpolation_kind: str = "cubic"
    interpolation_boundary_condition: str = "not_a_knot"
    interpolation_min_points: int = 4
    interpolation_domain: str | None = None
    monotonicity_policy: str | None = None
    compensation_direction: str | None = None
    csv_repair_policy: str | None = None
    channel_validity_policy: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.schema_version, int) or self.schema_version < 1:
            raise PreprocessingSpecError("schema_version must be a positive integer.")
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise PreprocessingSpecError("identifier must be a non-empty string.")
        if self.channel_count != 17:
            raise PreprocessingSpecError("The documented feature contract requires exactly 17 sensor channels.")
        if not isinstance(self.grid_points, int) or self.grid_points < 2:
            raise PreprocessingSpecError("grid_points must be an integer >= 2.")
        if not isinstance(self.butterworth_order, int) or self.butterworth_order < 1:
            raise PreprocessingSpecError("butterworth_order must be a positive integer.")
        if self.filter_min_samples is not None and (not isinstance(self.filter_min_samples, int) or self.filter_min_samples < 2):
            raise PreprocessingSpecError("filter_min_samples must be an integer >= 2 when specified.")
        if self.filter_pad_length is not None and (not isinstance(self.filter_pad_length, int) or self.filter_pad_length < 1):
            raise PreprocessingSpecError("filter_pad_length must be a positive integer when specified.")

        numeric = {
            "adc_min_ohm": self.adc_min_ohm,
            "adc_max_ohm": self.adc_max_ohm,
            "direction_threshold_c": self.direction_threshold_c,
            "grid_min_c": self.grid_min_c,
            "grid_max_c": self.grid_max_c,
            "filter_sample_rate_hz": self.filter_sample_rate_hz,
            "filter_cutoff_hz": self.filter_cutoff_hz,
        }
        for name, value in numeric.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise PreprocessingSpecError(f"{name} must be a finite number.")
        if self.adc_min_ohm <= 0 or self.adc_max_ohm <= self.adc_min_ohm:
            raise PreprocessingSpecError("ADC resistance limits must satisfy 0 < min < max.")
        if self.direction_threshold_c <= 0:
            raise PreprocessingSpecError("direction_threshold_c must be positive.")
        if self.grid_max_c <= self.grid_min_c:
            raise PreprocessingSpecError("grid_max_c must be greater than grid_min_c.")
        if self.filter_sample_rate_hz <= 0:
            raise PreprocessingSpecError("filter_sample_rate_hz must be positive.")
        if not 0 < self.filter_cutoff_hz < self.filter_sample_rate_hz / 2:
            raise PreprocessingSpecError("filter_cutoff_hz must lie strictly below the Nyquist frequency.")
        if self.interpolation_kind != "cubic":
            raise PreprocessingSpecError("Only the documented cubic interpolation kind is currently represented.")
        if not isinstance(self.interpolation_min_points, int) or self.interpolation_min_points < 4:
            raise PreprocessingSpecError("interpolation_min_points must be an integer >= 4.")

        self._validate_choice("sweep_tie_break_policy", self.sweep_tie_break_policy, _SWEEP_TIE_BREAK_POLICIES)
        self._validate_choice("filter_application", self.filter_application, _FILTER_APPLICATIONS)
        self._validate_choice("short_filter_policy", self.short_filter_policy, _SHORT_FILTER_POLICIES)
        self._validate_choice("filter_edge_policy", self.filter_edge_policy, _FILTER_EDGE_POLICIES)
        if self.filter_edge_policy == "reflect_pad" and self.filter_pad_length is None:
            raise PreprocessingSpecError("filter_pad_length is required when filter_edge_policy is reflect_pad.")
        if self.filter_edge_policy != "reflect_pad" and self.filter_pad_length is not None:
            raise PreprocessingSpecError("filter_pad_length is only valid when filter_edge_policy is reflect_pad.")
        if self.filter_application == "causal" and self.filter_edge_policy == "reflect_pad":
            raise PreprocessingSpecError("reflect_pad is only supported for zero_phase_filtfilt filtering.")
        self._validate_choice("interpolation_boundary_condition", self.interpolation_boundary_condition, _INTERPOLATION_BOUNDARY_CONDITIONS)
        self._validate_choice("interpolation_domain", self.interpolation_domain, _INTERPOLATION_DOMAINS)
        self._validate_choice("monotonicity_policy", self.monotonicity_policy, _MONOTONICITY_POLICIES)
        self._validate_choice("compensation_direction", self.compensation_direction, _COMPENSATION_DIRECTIONS)
        self._validate_choice("csv_repair_policy", self.csv_repair_policy, _CSV_REPAIR_POLICIES)
        self._validate_choice("channel_validity_policy", self.channel_validity_policy, _CHANNEL_VALIDITY_POLICIES)

    @staticmethod
    def _validate_choice(name: str, value: str | None, allowed: set[str]) -> None:
        if value is not None and value not in allowed:
            choices = ", ".join(sorted(allowed))
            raise PreprocessingSpecError(f"{name} must be one of: {choices}.")

    @property
    def unresolved_fields(self) -> tuple[str, ...]:
        names = (
            "sweep_tie_break_policy",
            "filter_application",
            "short_filter_policy",
            "filter_min_samples",
            "filter_edge_policy",
            "interpolation_domain",
            "monotonicity_policy",
            "compensation_direction",
            "csv_repair_policy",
            "channel_validity_policy",
        )
        unresolved = [name for name in names if getattr(self, name) is None]
        if self.filter_edge_policy == "reflect_pad" and self.filter_pad_length is None:
            unresolved.append("filter_pad_length")
        return tuple(unresolved)

    @property
    def interpolation_unresolved_fields(self) -> tuple[str, ...]:
        names = ("interpolation_domain", "monotonicity_policy")
        return tuple(name for name in names if getattr(self, name) is None)

    def require_interpolation_configured(self) -> "PreprocessingSpec":
        if self.interpolation_unresolved_fields:
            missing = ", ".join(self.interpolation_unresolved_fields)
            raise PreprocessingSpecError(
                "Cubic interpolation is not configured; explicitly set: " + missing
            )
        return self

    @property
    def is_executable(self) -> bool:
        return not self.unresolved_fields

    @property
    def filter_unresolved_fields(self) -> tuple[str, ...]:
        names = ("filter_application", "short_filter_policy", "filter_min_samples", "filter_edge_policy")
        unresolved = [name for name in names if getattr(self, name) is None]
        if self.filter_edge_policy == "reflect_pad" and self.filter_pad_length is None:
            unresolved.append("filter_pad_length")
        return tuple(unresolved)

    def require_filter_configured(self) -> "PreprocessingSpec":
        if self.filter_unresolved_fields:
            missing = ", ".join(self.filter_unresolved_fields)
            raise PreprocessingSpecError("Temperature filter is not configured; explicitly set: " + missing)
        return self

    def require_executable(self) -> "PreprocessingSpec":
        if self.unresolved_fields:
            missing = ", ".join(self.unresolved_fields)
            raise PreprocessingSpecError(
                "PreprocessingSpec is not executable; explicitly set: " + missing
            )
        return self

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    @property
    def cache_identity(self) -> str:
        return f"{self.identifier}:{self.fingerprint[:16]}"


DEFAULT_PREPROCESSING_SPEC = PreprocessingSpec()
