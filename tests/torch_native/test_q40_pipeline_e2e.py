from __future__ import annotations

from dataclasses import replace
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from src.torch_native.phase_residual import PhaseResidualMLP
from src.torch_native.phase_residual_normalization import fit_phase_residual_normalizer
from src.torch_native.phase_residual_provenance import compute_phase_residual_provenance_digest
from src.torch_native.phase_residual_provenance_pipeline import (
    ProvenanceBoundaryError,
    build_verified_phase_residual_dataset,
    load_provenanced_checkpoint,
    predict_provenanced_phase_residual_sample,
    save_provenanced_checkpoint,
)
from src.torch_native.phase_residual_training import PhaseResidualTrainingResult
from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv
from src.torch_native.preprocessing.paired_vcycle import load_paired_vcycle_config
from src.torch_native.q40_annotation_review import Q40AnnotationSet, Q40TimestampEventInterval
from src.torch_native.q40_attestation import (
    PHASE_ORDER,
    Q40FileIdentity,
    Q40GovernanceEvidence,
    Q40PhaseInput,
    Q40ReviewEvidence,
    build_q40_aggregate_attestation,
    q40_combined_timestamp_axis_sha256,
)
from src.torch_native.q40_eligibility import Q40EventKind
from src.torch_native.q40_grid_mapping import compute_q40_grid_mapping_digest, verify_q40_grid_mapping
from src.torch_native.q40_phase_residual_builder import build_q40_aware_phase_residual_sample
from src.torch_native.training import EpochRecord, TrainingConfig

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "pt005_paired_vcycle_pipeline.json"
P, M, Q = 0, 128, 256


def csv_text() -> str:
    fields = ["Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C"] + [f"R{i}" for i in range(1, 18)]
    lines = [",".join(fields) + "\n"]
    timestamp = 1000
    for phase in ("purge", "analyte", "air"):
        temps = [390.0 - 216.0 * i / 128.0 for i in range(129)] + [174.0 + 216.0 * i / 128.0 for i in range(1, 129)]
        for temp in temps:
            res = []
            for ch in range(1, 18):
                scale = 0.75 if phase == "analyte" else 1.0
                res.append(f"{(1000.0 + ch * 17.0 + temp * (2.0 + ch * 0.03)) * scale:.6f}")
            label = phase + ", cycle 1"
            lines.append(str(timestamp) + ',"' + label + '",' + f"{temp:.6f},{temp:.6f}," + ",".join(res) + "\n")
            timestamp += 100
        timestamp += 5000
    return "".join(lines)


def make_annotation(phase: str, ts: torch.Tensor, reviewer: str, raw_hash: str, measurement: str) -> Q40AnnotationSet:
    return Q40AnnotationSet(
        schema_version=1, pack="Pack_1", sensor="A", measurement_id=measurement, phase=phase,
        raw_file_sha256=raw_hash, annotation_source="synthetic-review", reviewed_by=reviewer,
        reviewed=True, complete=True,
        intervals=(
            Q40TimestampEventInterval(start_timestamp_ms=float(ts[0]), end_timestamp_ms=float(ts[M]), kind=Q40EventKind.INFORMATIVE_V_SWEEP, direction="cooling"),
            Q40TimestampEventInterval(start_timestamp_ms=float(ts[M + 1]), end_timestamp_ms=float(ts[Q]), kind=Q40EventKind.INFORMATIVE_V_SWEEP, direction="heating"),
        ),
    )


def make_governance() -> Q40GovernanceEvidence:
    return Q40GovernanceEvidence(
        schema_version=1, policy_version="q40_policy_v1", registry_id="synthetic-registry",
        registry_relative_path="governance/registry.json", registry_sha256="c" * 64,
        authorized_reviewers=("rev-a", "rev-b"), authorized_adjudicators=(),
    )


def make_sample(tmp: Path, index: int, config):
    measurement = f"Pack_1__Analyte_{index + 1}__synthetic"
    raw_rel = f"Pack_1/raw/s{index}.csv"
    raw_path = tmp / raw_rel
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_text = csv_text()
    # Make each synthetic file distinct while remaining a valid CSV.
    raw_text = raw_text.replace("1000,", f"{1000 + index},", 1)
    raw_bytes = raw_text.encode("utf-8")
    raw_path.write_bytes(raw_bytes)
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    grouped = normalize_timestamp_groups_csv(raw_path, repair_policy="reject_malformed")
    axes = {phase: torch.tensor([float(g.numeric.timestamp_ms) for g in grouped.groups if g.annotation.phase == phase], dtype=torch.float64) for phase in PHASE_ORDER}
    temps = {phase: torch.tensor([sum(float(v) for v in g.numeric.temperature_values) / len(g.numeric.temperature_values) for g in grouped.groups if g.annotation.phase == phase], dtype=torch.float64) for phase in PHASE_ORDER}
    spec = config.resolve_for_pack("Pack_1").spec
    grid = tuple(float(v) for v in torch.linspace(spec.grid_min_c, spec.grid_max_c, spec.grid_points, dtype=torch.float64).tolist())
    identity = Q40FileIdentity(
        schema_version=1, pack="Pack_1", measurement_id=measurement, sensor="A",
        raw_file_relative_path=raw_rel, raw_file_sha256=raw_hash,
        timestamp_axis_sha256=q40_combined_timestamp_axis_sha256(axes),
    )
    phases = []
    for phase in PHASE_ORDER:
        first = make_annotation(phase, axes[phase], "rev-a", raw_hash, measurement)
        second = make_annotation(phase, axes[phase], "rev-b", raw_hash, measurement)
        channels = {f"mox:R{i}": torch.ones(axes[phase].numel(), dtype=torch.bool) for i in range(1, 18)}
        phases.append(Q40PhaseInput(
            phase=phase, timestamps_ms=axes[phase], temperatures_c=temps[phase],
            service_zone_mask=torch.zeros(axes[phase].numel(), dtype=torch.bool),
            extrema_indices=(P, M, Q), channel_validity=channels,
            temperature_grid_c=grid, grid_policy_version="config_grid_v1",
            review=Q40ReviewEvidence(first=first, second=second),
        ))
    attestation_result = build_q40_aggregate_attestation(identity, tuple(phases), make_governance(), allowed_root=tmp)
    assert attestation_result.annotation_consistent, attestation_result.reason_codes
    result = build_q40_aware_phase_residual_sample(raw_path, config, pack="Pack_1", sensor="A", attestation=attestation_result.attestation, allowed_root=tmp)
    assert result.provenance_bound and result.sample is not None, result.reason_codes
    return result.sample, result.mappings


def make_training_result(pack: str, sensor: str, class_order: tuple[str, ...]) -> PhaseResidualTrainingResult:
    model = PhaseResidualMLP(dropout=0.2)
    x = torch.zeros((1, 3, 2, 17, 100), dtype=torch.float32)
    mask = torch.ones_like(x, dtype=torch.bool)
    normalizer = fit_phase_residual_normalizer(x, mask)
    return PhaseResidualTrainingResult(
        model=model, normalizer=normalizer, pack=pack, class_order=class_order, sensor=sensor,
        preprocessing_version="phase-residual-synthetic-v1", config=TrainingConfig(max_epochs=1, batch_size=7),
        history=(EpochRecord(epoch=1, train_loss=0.0, validation_balanced_accuracy=None),),
        best_epoch=1, best_validation_balanced_accuracy=None,
    )


class TestQ40PipelineE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.config = load_paired_vcycle_config(CONFIG_PATH)
        cls.samples = []
        for index in range(7):
            sample, mappings = make_sample(cls.tmp, index, cls.config)
            cls.samples.append(sample)
            if index == 0:
                cls.sample, cls.mappings = sample, mappings

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_exact_grid_mapping_and_provenance(self) -> None:
        for mapping in self.mappings:
            verify_q40_grid_mapping(mapping, expected_config_fingerprint=self.config.fingerprint)
            self.assertEqual(len(mapping.channels), 17)
            self.assertTrue(mapping.temperature_mask_tensor.any())
            for channel in mapping.channels:
                for cell in channel.cells:
                    self.assertEqual(len(cell.raw_group_indices), len(cell.weights))
                    self.assertEqual(len(cell.timestamp_ms), len(cell.weights))
                    self.assertAlmostEqual(sum(cell.weights), 1.0, places=9)
                    self.assertTrue(all(0 <= i < 771 for i in cell.raw_group_indices))
                    self.assertEqual(bool(mapping.temperature_mask[cell.grid_index]), True)
        self.assertFalse(self.sample.target_feature_eligible)
        self.assertEqual(self.sample.q40_status, "Q40_ANNOTATION_CONSISTENT")
        self.assertNotEqual(self.sample.provenance.provenance_digest, "0" * 64)
        # Digest changes if exact mapping changes.
        self.assertNotEqual(compute_q40_grid_mapping_digest(self.mappings[0]), compute_q40_grid_mapping_digest(self.mappings[1]))

    def test_q40_aware_curves_match_legacy_on_equivalent_q40_eligible_sweep(self) -> None:
        from src.torch_native.phase_residual_builder import build_phase_residual_sample_from_csv_pt005
        raw_path = self.tmp / "Pack_1" / "raw" / "s0.csv"
        legacy = build_phase_residual_sample_from_csv_pt005(raw_path, self.config, pack="Pack_1")
        self.assertTrue(legacy.feature_ready, legacy.diagnostic_detail)
        self.assertTrue(torch.allclose(self.sample.build_result.phase_curves, legacy.phase_curves, atol=1e-6, rtol=0), "Q40-aware curves must use the same conductance transform as PT-005")
        self.assertEqual(tuple(self.sample.build_result.residual_features.shape), tuple(legacy.residual_features.shape))
        self.assertTrue(torch.allclose(self.sample.build_result.residual_features, legacy.residual_features, atol=1e-6, rtol=0))
        self.assertTrue(all(mapping.interpolation_domain == "resistance" for mapping in self.mappings))

    def test_grid_mapping_tamper_is_detected(self) -> None:
        mapping = self.mappings[0]
        tampered = replace(mapping, mapping_digest="0" * 64)
        with self.assertRaises(Exception):
            verify_q40_grid_mapping(tampered)
        cell = mapping.channels[0].cells[0]
        changed_cell = replace(cell, weights=tuple(w + 0.01 for w in cell.weights))
        changed_channel = replace(mapping.channels[0], cells=(changed_cell,) + mapping.channels[0].cells[1:])
        changed = replace(mapping, channels=(changed_channel,) + mapping.channels[1:])
        with self.assertRaises(Exception):
            verify_q40_grid_mapping(changed)
        # Raw-index tamper and config-reuse rejection.
        changed_cell = replace(cell, raw_group_indices=(cell.raw_group_indices[0] + 1,) + cell.raw_group_indices[1:])
        changed_channel = replace(mapping.channels[0], cells=(changed_cell,) + mapping.channels[0].cells[1:])
        changed = replace(mapping, channels=(changed_channel,) + mapping.channels[1:])
        with self.assertRaises(Exception):
            verify_q40_grid_mapping(changed)
        with self.assertRaises(Exception):
            verify_q40_grid_mapping(mapping, expected_config_fingerprint="different-config")

    def test_mapping_fail_closed_service_duplicate_and_grid(self) -> None:
        from src.torch_native.preprocessing.normalization import normalize_timestamp_groups_csv
        from src.torch_native.q40_grid_mapping import build_q40_grid_mapping
        raw_path = self.tmp / "Pack_1" / "raw" / "s0.csv"
        grouped = normalize_timestamp_groups_csv(raw_path, repair_policy="reject_malformed")
        mapping = self.mappings[0]
        selected = mapping.selected_group_indices
        service = torch.zeros(len(grouped.groups), dtype=torch.bool)
        service[selected[0]] = True
        with self.assertRaises(Exception):
            build_q40_grid_mapping(grouped, self.config, pack="Pack_1", phase=mapping.phase, direction=mapping.direction, selected_group_indices=selected, service_zone_mask=service)
        duplicate = (selected[0],) + selected
        with self.assertRaises(Exception):
            build_q40_grid_mapping(grouped, self.config, pack="Pack_1", phase=mapping.phase, direction=mapping.direction, selected_group_indices=duplicate, service_zone_mask=torch.zeros(len(grouped.groups), dtype=torch.bool))
        with self.assertRaises(Exception):
            build_q40_grid_mapping(grouped, self.config, pack="Pack_1", phase=mapping.phase, direction=mapping.direction, selected_group_indices=selected, service_zone_mask=torch.zeros(len(grouped.groups), dtype=torch.bool), expected_temperature_grid=(0.0, 1.0))
        # Invalid ADC/Q40 channel at one selected raw sample must remove that raw index from weights.
        validity = {f"mox:R{i}": torch.ones(len(grouped.groups), dtype=torch.bool) for i in range(1, 18)}
        validity["mox:R1"][selected[10]] = False
        temp = torch.ones(len(grouped.groups), dtype=torch.bool)
        adc_mapping = build_q40_grid_mapping(
            grouped, self.config, pack="Pack_1", phase=mapping.phase, direction=mapping.direction,
            selected_group_indices=selected, service_zone_mask=torch.zeros(len(grouped.groups), dtype=torch.bool),
            q40_channel_validity=validity, q40_temperature_eligibility=temp,
        )
        adc_raw = {index for c in adc_mapping.channels[0].cells for index in c.raw_group_indices}
        self.assertNotIn(selected[10], adc_raw)
        # Ambiguous/empty channel support: all channels invalid.
        all_invalid = {f"mox:R{i}": torch.zeros(len(grouped.groups), dtype=torch.bool) for i in range(1, 18)}
        with self.assertRaises(Exception):
            build_q40_grid_mapping(grouped, self.config, pack="Pack_1", phase=mapping.phase, direction=mapping.direction, selected_group_indices=selected, service_zone_mask=torch.zeros(len(grouped.groups), dtype=torch.bool), q40_channel_validity=all_invalid, q40_temperature_eligibility=temp)

    def test_verified_dataset_and_naked_tensor_rejection(self) -> None:
        samples = list(self.samples); labels = list(range(7))
        class_order = ("Pack_1::air", "Pack_1::Analyte_1", "Pack_1::Analyte_2", "Pack_1::Analyte_3", "Pack_1::Analyte_4", "Pack_1::Analyte_5", "Pack_1::Analyte_6")
        dataset = build_verified_phase_residual_dataset(
            samples, labels, pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1"
        )
        self.assertEqual(tuple(dataset.train_features.shape), (7, 3, 2, 17, 100))
        self.assertEqual(len(dataset.dataset_provenance_digest), 64)
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset(torch.zeros((1, 3, 2, 17, 100)), labels, pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1")
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset(samples, torch.zeros(7, dtype=torch.long), pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1")

    def test_provenance_and_identity_adversarial(self) -> None:
        sample = self.sample
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset([replace(sample, target_feature_eligible=True)], [0], pack="Pack_1", class_order=("Pack_1::air",), sensor="A", preprocessing_version="phase-residual-synthetic-v1")
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset([replace(sample, provenance=replace(sample.provenance, q40_aggregate_digest="0" * 64))], [0], pack="Pack_1", class_order=("Pack_1::air",), sensor="A", preprocessing_version="phase-residual-synthetic-v1")
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset([replace(sample, identity=replace(sample.identity, pack="Pack_2"))], [0], pack="Pack_1", class_order=("Pack_1::air",), sensor="A", preprocessing_version="phase-residual-synthetic-v1")
        tampered_build = replace(sample.build_result, phase_curves=sample.build_result.phase_curves + 1.0)
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset([replace(sample, build_result=tampered_build)], [0], pack="Pack_1", class_order=("Pack_1::air",), sensor="A", preprocessing_version="phase-residual-synthetic-v1")

    def test_source_plan_label_binding(self) -> None:
        from src.torch_native.source_plan import SourceTrainPlan
        class_order = tuple(["Pack_1::air"] + [f"Pack_1::Analyte_{i}" for i in range(1, 7)])
        ids = tuple(sample.identity.measurement_id for sample in self.samples)
        plan = SourceTrainPlan(pack="Pack_1", plan_id="synthetic-plan-w0086", train_sample_ids=ids, train_class_labels=class_order, source="measurements")
        dataset = build_verified_phase_residual_dataset(
            self.samples, list(range(7)), pack="Pack_1", class_order=class_order, sensor="A",
            preprocessing_version="phase-residual-synthetic-v1", source_train_plan=plan,
        )
        self.assertEqual(dataset.source_plan_id, "synthetic-plan-w0086")
        wrong = list(class_order); wrong[0], wrong[1] = wrong[1], wrong[0]
        bad_plan = SourceTrainPlan(pack="Pack_1", plan_id="synthetic-plan-bad", train_sample_ids=ids, train_class_labels=tuple(wrong), source="measurements")
        with self.assertRaises(ProvenanceBoundaryError):
            build_verified_phase_residual_dataset(self.samples, list(range(7)), pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1", source_train_plan=bad_plan)

    def test_protected_boundary_full_adversarial_matrix(self) -> None:
        class_order = tuple(["Pack_1::air"] + [f"Pack_1::Analyte_{i}" for i in range(1, 7)])
        labels = list(range(7))
        sample = self.sample
        base = replace(sample, provenance=replace(sample.provenance, builder_contract_version="legacy_pt005"))
        variants = {
            "legacy": base,
            "wrong_sensor_identity": replace(sample, identity=replace(sample.identity, sensor="B")),
            "wrong_pack_identity": replace(sample, identity=replace(sample.identity, pack="Pack_2")),
            "tampered_attestation": replace(sample, attestation=replace(sample.attestation, aggregate_digest="0" * 64)),
            "tampered_mask": replace(sample, build_result=replace(sample.build_result, phase_masks=~sample.build_result.phase_masks)),
            "tampered_config": replace(sample, provenance=replace(sample.provenance, builder_config_fingerprint="0" * 64)),
            "wrong_grid_mapping_policy": replace(sample, provenance=replace(sample.provenance, mask_mapping_policy_version="q40_selected_sweep_temperature_envelope_v1")),
            "wrong_feature_contract": replace(sample, provenance=replace(sample.provenance, builder_contract_version="legacy_pt005_builder")),
            "missing_provenance": replace(sample, provenance=None),
            "missing_grid_mappings": replace(sample, grid_mappings=()),
            "tampered_grid_mapping_digest": replace(sample, grid_mappings=(replace(sample.grid_mappings[0], mapping_digest="0" * 64),) + sample.grid_mappings[1:]),
        }
        for name, variant in variants.items():
            with self.subTest(name=name):
                with self.assertRaises(ProvenanceBoundaryError):
                    build_verified_phase_residual_dataset([variant] * 7, labels, pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1")

    def test_manually_forged_dataset_rejected_before_train_or_save(self) -> None:
        from src.torch_native.phase_residual_provenance_pipeline import train_provenanced_phase_residual_model
        class_order = tuple(["Pack_1::air"] + [f"Pack_1::Analyte_{i}" for i in range(1, 7)])
        dataset = build_verified_phase_residual_dataset(self.samples, list(range(7)), pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1")
        tampered_sample = replace(self.samples[0], build_result=replace(self.samples[0].build_result, phase_curves=self.samples[0].build_result.phase_curves + 1.0))
        forged = replace(dataset, samples=(tampered_sample,) + dataset.samples[1:])
        result = make_training_result("Pack_1", "A", class_order)
        with self.assertRaises(ProvenanceBoundaryError):
            save_provenanced_checkpoint(self.tmp / "forged.pt", result, forged)
        with self.assertRaises(ProvenanceBoundaryError):
            train_provenanced_phase_residual_model(forged)

    def test_protected_checkpoint_and_inference_boundary(self) -> None:
        labels = [0, 1, 2, 3, 4, 5, 6]
        samples = list(self.samples)
        class_order = tuple(["Pack_1::air"] + [f"Pack_1::Analyte_{i}" for i in range(1, 7)])
        dataset = build_verified_phase_residual_dataset(samples, labels, pack="Pack_1", class_order=class_order, sensor="A", preprocessing_version="phase-residual-synthetic-v1")
        result = make_training_result("Pack_1", "A", class_order)
        model = save_provenanced_checkpoint(self.tmp / "protected.pt", result, dataset)
        loaded = load_provenanced_checkpoint(
            model.checkpoint_path, expected_dataset_provenance_digest=dataset.dataset_provenance_digest,
            expected_pack="Pack_1", expected_class_order=class_order, expected_sensor="A",
            expected_preprocessing_version="phase-residual-synthetic-v1",
        )
        prediction = predict_provenanced_phase_residual_sample(loaded, samples[0], target_sensor="B", preprocessing_version="phase-residual-synthetic-v1")
        self.assertIn(prediction.predicted_class, class_order)
        # Tamper sidecar hash: must fail.
        sidecar = loaded.checkpoint_path.with_name(loaded.checkpoint_path.name + ".provenance.json")
        payload = sidecar.read_text(encoding="utf-8")
        sidecar.write_text(payload.replace(model.checkpoint_sha256, "0" * 64), encoding="utf-8")
        with self.assertRaises(ProvenanceBoundaryError):
            load_provenanced_checkpoint(model.checkpoint_path, expected_dataset_provenance_digest=dataset.dataset_provenance_digest, expected_pack="Pack_1", expected_class_order=class_order, expected_sensor="A", expected_preprocessing_version="phase-residual-synthetic-v1")
        # Inference with a legacy/unprovenanced marker must fail.
        legacy = replace(samples[0], provenance=replace(samples[0].provenance, builder_contract_version="legacy_pt005"))
        with self.assertRaises(ProvenanceBoundaryError):
            predict_provenanced_phase_residual_sample(loaded, legacy, target_sensor="B", preprocessing_version="phase-residual-synthetic-v1")


if __name__ == "__main__":
    unittest.main()
