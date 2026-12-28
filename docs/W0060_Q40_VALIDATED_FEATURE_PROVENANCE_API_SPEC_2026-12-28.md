# W0060 — Q40 validated-feature provenance and API boundary specification

**Date:** 2026-12-28  
**Status:** DESIGN ONLY — no implementation, tests, preprocessing or data access.  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`  
**Purpose:** close the interface-design gap identified by W0055 without claiming Q40 compliance or bypassing W0036.

## 1. Design decision

The current architecture has two incompatible states:
- the raw Phase-Residual builder returns tensors with `Q40_UNVERIFIED` and `target_feature_eligible=False`;
- the trainer and inference functions accept naked tensors and cannot verify where those tensors came from.

The future interface must make eligibility provenance part of the data type, not a caller-supplied boolean. A builder result can be technically feature-ready while remaining ineligible for training/inference.

Use three distinct statuses:
- `Q40_UNVERIFIED`: no complete reviewed event annotation evidence is attached;
- `Q40_ANNOTATION_CONSISTENT`: exact annotations passed structural checks for this measurement, but this is not organizer approval and does not close project-wide Q40 validation;
- `Q40_POLICY_VALIDATED`: reserved for a future project-level gate decision after independent cross-Pack/both-sensor validation and documented authorization. No current code or artifact may emit this state.

Do not use a generic `q40_validated=True` flag.

## 2. Immutable provenance records

### 2.1 Raw measurement identity

Each measurement record must bind:
- schema version;
- Pack;
- sensor side A/B as currently defined by project metadata (not an inferred physical chip identity);
- stable measurement/sample ID;
- raw CSV SHA-256;
- exact timestamp-axis digest and timestamp unit;
- preprocessing/selector policy version and code revision;
- semantic phase order `purge → analyte → air`.

All identity fields must be revalidated at builder entry. A phase annotation whose Pack, sensor, measurement ID, phase or raw-file digest differs from the current input must be rejected.

### 2.2 Per-phase annotation evidence

Require one reviewed annotation manifest for each semantic phase. Each manifest binds:
- exact raw-file SHA-256 and measurement identity;
- phase name;
- inclusive observed Timestamp boundaries and event kind;
- annotation source and schema version;
- two independent reviewer identities/decisions or an explicit adjudication record where reviews disagree;
- immutable annotation-manifest SHA-256;
- optional detached signature/trusted review-registry reference.

A free-form `reviewed_by` string and caller-set `complete=True` are provenance metadata, not authentication. A future governance layer must verify reviewer authorization and adjudication integrity before it can create an accepted annotation-evidence object.

### 2.3 Per-leg eligibility record

For each phase, record:
- selected cooling and heating sample-index maps;
- exact shared trough timestamp/index;
- cooling/heating eligibility masks mapped back to the original phase timestamp axis;
- per-sample reason codes;
- annotation digest and review/adjudication references;
- structural validation result and failure reason.

Both legs must pass. If either leg fails, the whole phase V-sweep fails closed. A gap, overlap, ambiguous boundary, timestamp mismatch, incomplete annotation or direction mismatch must not be repaired by nearest-neighbour mapping.

## 3. Typed feature object

The future builder should return a discriminated result rather than an unqualified tensor bundle:

- `PhaseResidualBuildFailure`: no model-eligible tensors; contains status and reason codes.
- `PhaseResidualResearchFeatures`: tensors built under PT-005 engineering selection but still `Q40_UNVERIFIED`; diagnostics only.
- `Q40AnnotationConsistentPhaseResidualFeatures`: tensors plus immutable identity, annotation digests, per-phase/leg masks, reason codes and validator provenance. This type means only that supplied annotations were structurally consistent for this record; it is not official Q40 approval.
- A separate project-level authorization/policy decision is required before any downstream consumer can accept the annotation-consistent type for a competition run.

The validated feature object must include:
- `phase_curves [3,2,17,100]`;
- `phase_masks [3,2,17,100]`;
- `phase_temperature_masks [3,2,100]`;
- residual features/masks;
- matched PT-005 control and masks;
- raw, annotation, timestamp-axis, preprocessing and code digests;
- Pack, sensor, measurement ID and Pack-local class label for Source records;
- Q40 status, reviewer/adjudication provenance and per-leg reason-code summary.

No sample-level data or private raw records are to be committed to GitHub; this is a runtime object contract.

## 4. API boundary requirements

### Builder

Future builder signature should accept the exact raw measurement plus an annotation bundle, and internally:
1. verify raw SHA-256 and identity;
2. validate semantic phase order;
3. map exact timestamps to sample indices;
4. validate cooling/heating legs and common trough for all three phases;
5. combine masks with existing measured-support, ADC, structural-channel and interpolation masks;
6. create Phase-Residual blocks only where operand masks intersect;
7. compute PT-005 control from the same raw observations and common eligibility support;
8. return an annotation-consistent typed object only if every required phase/leg passes.

The builder must not accept `q40_validated=True`, a free-form eligibility override or a user-supplied target-eligibility boolean.

### Trainer

The future Phase-Residual trainer must accept only a typed dataset composed of eligible Source measurements and a frozen Source split manifest. It must verify:
- all samples share the expected schema/preprocessing fingerprint;
- Pack-local ontology and class order are exact;
- no Source validation/outer-evaluation ID is included in TRAIN;
- normalization and class weights are fit on Source TRAIN only;
- every record retains its raw/annotation provenance digests.

No target calibration labels or target evaluation data belong in the Source trainer API.

### Inference

The future Phase-Residual inference function must accept one typed eligible measurement object, not naked `phase_curves`/`phase_masks` tensors. It must reject:
- `Q40_UNVERIFIED` research features;
- missing/invalid annotation provenance;
- schema or preprocessing mismatch;
- Pack/class/sensor mismatch;
- unsupported or empty feature support.

There must be no alternate public overload that accepts arbitrary tensors and silently skips eligibility checks. A low-level tensor forward method may remain private to the model module for synthetic unit tests, not as the deployment API.

### Checkpoint

Checkpoint metadata must bind the exact feature schema, eligibility policy version, class order, Pack/sensor, preprocessing fingerprint, training manifest digest and source normalizer. Checkpoint loading must reject incompatible schema/policy versions.

## 5. Q40 evidence and governance gate

Even a structurally valid annotation bundle does not establish that the annotations are correct. Before any record can be called `Q40_ANNOTATION_CONSISTENT`, require:
- independently reviewed positive examples of valid monotonic cooling/heating sweeps;
- negative examples for gas replacement, service holds, short loops/transitions and unstable intervals;
- explicit boundary cases and ordinary monotonic crossings near 300 °C that must remain eligible;
- review across all four Packs and both sensor sides;
- adjudication of disagreements;
- annotation coverage and provenance report;
- evidence that no Target evaluation labels or reused holdout were used to tune the annotation rules.

Project-level Q40 policy validation remains a separate decision and must not be inferred from passing synthetic tests or a single measurement annotation.

## 6. Failure semantics

All failure states are fail-closed:
- missing annotation phase → no eligible feature object;
- raw digest mismatch → reject;
- annotation digest/signature mismatch → reject;
- incomplete or unauthenticated review → research-only / unverified;
- missing timestamp boundary → reject; no nearest-neighbour repair;
- overlap/gap/ambiguous interval → reject affected leg and whole phase;
- one failed phase/leg → reject complete three-phase measurement;
- no shared measured trough → reject;
- no common operand support → masked/unsupported, never imputed as a physical zero;
- any unvalidated service interval → no competition eligibility.

## 7. Relationship to W0036

This document closes no W0036 gate and authorizes no implementation or test. W0045's candidate-specific prohibition on Phase-Residual implementation/tests remains in force. W0036 real-data hold remains in force. The next implementation decision requires an explicit gate review after the required independent annotation evidence and full preregistration/resource/validation requirements exist.

## 8. Conclusion

**W0055 API GAP: SPECIFIED AT DESIGN LEVEL. IMPLEMENTATION: NOT AUTHORIZED. Q40: STILL UNVERIFIED / OPEN.**

The future safe path is a typed, provenance-bound eligibility object from builder through trainer, checkpoint and inference. Caller-supplied booleans and plain tensor inputs must not be allowed to bypass the Q40 gate.
