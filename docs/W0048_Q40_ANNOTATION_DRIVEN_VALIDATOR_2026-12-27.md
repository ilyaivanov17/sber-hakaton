# W0048 — conservative Q40 annotation-driven validator (2026-12-27)

**Branch:** research/w0048-q40-validator-synthetic-20261227  
**Base:** f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb  
**Status:** isolated validator and synthetic regression complete. Q40 official event eligibility remains OPEN / NOT PROVEN.

## 1. Purpose

W0048 advances the Q40 implementation prerequisite without inventing organizer thresholds or accessing real Packs. It provides a conservative validator for one candidate cooling/heating leg and one paired V-sweep.

The validator checks two separate forms of evidence:
1. a complete, non-overlapping event-annotation map supplied for the candidate leg;
2. thermal/time structure: strictly increasing timestamps and strictly monotonic temperature in the declared direction.

It does not discover gas replacement from temperature alone. It does not create annotations, authenticate their author, prove their completeness, or certify official Q40 compliance.

## 2. Implemented API

File: src/torch_native/q40_eligibility.py

### Event vocabulary

Q40EventKind contains:
- INFORMATIVE_V_SWEEP;
- GAS_REPLACEMENT;
- SERVICE_HOLD;
- SHORT_TRANSITION;
- UNSTABLE;
- AMBIGUOUS_BOUNDARY.

Q40EventInterval uses half-open sample-index boundaries [start, stop). An informative interval must name its direction (cooling or heating); exclusion/ambiguity intervals cannot declare a direction.

### Timestamp-bound annotation manifest

Q40AnnotationSet binds event intervals to:
- Pack, sensor A/B, measurement ID and semantic UserLabel phase;
- SHA-256 of the exact raw CSV;
- annotation source and reviewer labels;
- reviewed/complete flags;
- timestamp intervals with inclusive observed start/end Timestamp values in milliseconds.

map_q40_annotation_set_to_indices(...) maps those absolute timestamp bounds to local half-open sample indices only when both boundary timestamps exactly exist in the supplied phase-local Timestamp tensor. It also checks Pack, sensor, measurement ID, phase and raw-file SHA-256 identity. No rounding, tolerance or nearest-neighbour boundary repair is allowed. A missing timestamp boundary, duplicate/out-of-order Timestamp axis, unreviewed document or incomplete document returns an incomplete mapping; the leg validator then rejects it.

The file digest is supplied by the caller and compared against the manifest; this module does not open or hash real raw data. Reviewer/source strings and reviewed/complete flags are provenance fields, not authentication.

### Single-leg validator

validate_q40_leg(...) returns:
- aggregate status: eligible_under_annotations, excluded_by_annotation, or ambiguous_fail_closed;
- per-sample boolean mask;
- per-sample reason codes;
- semantic UserLabel phase, direction and annotation-source label.

Every candidate sample must be covered by exactly one informative annotation with the requested direction. A missing annotation, overlap, ambiguous boundary or direction mismatch fails closed. Explicit gas replacement, service hold, short transition and unstable intervals exclude the entire candidate leg.

A candidate leg must have finite measurements, strictly increasing timestamps, and strict temperature monotonicity in its declared direction. No derivative epsilon, smoothing threshold, dwell duration, 300 °C band or lower/upper temperature cutoff is introduced. Exact flat steps and any reversal are treated as ambiguous. This is intentionally conservative and may reject noisy but otherwise valid sweeps.

### Paired V-sweep validator

validate_q40_v_sweep(...) validates cooling and heating separately, requires both legs to pass, and requires their boundary trough sample to have identical timestamp and temperature. If either leg fails, both returned masks are false; half a cycle cannot pass.

It does not impose a numerical high-temperature, low-temperature or cycle-amplitude threshold because the organizer did not give universal numeric limits. The supplied event annotations are responsible for identifying the reviewed informative V-sweep window.

## 3. Fail-closed semantics

- No annotation set / annotations_complete=False: ambiguous, all samples false.
- Gaps in annotation coverage: ambiguous, all samples false.
- Overlapping annotations: ambiguous, even if one of the conflicting labels is an explicit service exclusion.
- Explicit GAS_REPLACEMENT / SERVICE_HOLD / SHORT_TRANSITION / UNSTABLE: excluded, all candidate samples false.
- AMBIGUOUS_BOUNDARY: ambiguous, all samples false.
- Non-finite data, duplicate/out-of-order timestamps, a flat thermal step or a direction reversal: ambiguous, all samples false.
- If one leg of a paired V-sweep is excluded or ambiguous, both legs are rejected.

The normal monotonic cooling/heating examples explicitly cross 300 °C and remain eligible under the supplied synthetic annotation. Tests also use values below the approximate 175 °C setpoint and above the approximate 395–400 °C high region to verify that no unsupported numerical clipping is applied.

## 4. Important limitation: annotation validation is not event detection

The annotations_complete boolean and annotation_source string are caller-supplied metadata. They are not cryptographic or organizational proof. A caller could incorrectly mark an incomplete annotation as complete; this module cannot detect that.

In particular:
- GAS_REPLACEMENT must be supplied by a reviewed event annotation. A temperature-only sequence may remain monotonic during gas replacement.
- A monotonic curve cannot, by itself, prove absence of gas-flow/service activity.
- Short loops and unstable profiles can be rejected structurally when they contain a direction reversal; explicit event annotation remains necessary for events whose thermal trace does not expose a reversal.
- Boundary spans still need timestamp-level review and a documented provenance source.

This module therefore validates the internal consistency of a supplied event map and thermal leg. It is not a service-event classifier and does not close Q40.

## 5. Synthetic tests

File: tests/torch_native/test_q40_eligibility.py

**Q40-specific result:** 26 tests passed, including five exact timestamp/identity mapping tests.

Coverage:
- normal monotonic cooling/heating through 300 °C;
- no invented upper/lower temperature cutoff;
- paired V-sweep with a shared trough;
- explicit gas replacement, service hold, short transition and unstable event exclusions;
- non-monotonic short-loop rejection;
- missing, overlapping, direction-mismatched and ambiguous event annotations;
- timestamp order, non-finite data and shared-trough consistency;
- no half-cycle acceptance when the opposite leg fails;
- boundary ambiguity takes precedence over a neighbouring exclusion.

No real Source/Target records, labels, caches, checkpoints or predictions were opened. No new preprocessing path was connected. No real-data training, inference, calibration, Source OOF or Target BACC was run.

## 6. Combined regression and environment

Combined command: py_compile on all W0047/W0048 modules and tests, then W0047 phase-residual tests, W0048 Q40 tests, existing model/contracts tests, and PT-004/PT-005 feature/preprocessing regressions.

**Final result: 92 tests run, 90 passed, 2 CUDA-only skipped.** Runtime: 129.125 seconds (test runner; PowerShell process 138.65 seconds). Environment: P5 clean CPU environment, PyTorch 2.16.0+cpu; CUDA unavailable.

The two skips are CUDA-only tests in the existing phase-residual normalizer and baseline model suites. py_compile passed for all listed modules/tests.

## 7. Relationship to W0047 and W0036

- W0047 phase_residual_builder.py still emits Q40_UNVERIFIED and target_feature_eligible=False.
- The new validator is not wired into the W0047 raw builder or target inference. No real annotation corpus exists to validate its input contract.
- M0/PT-004, PT-005, existing caches, trainers, checkpoints, inference and P8 defaults are unchanged.
- W0036 remains active for real-data processing, cache builds, Source/Target training/inference, calibration, Target access and any new BACC/competition claim.
- W0036 Q40 gate remains OPEN / PARTIAL because organizer-backed or independently reviewed timestamp labels, coverage across Packs and both sensors, and validation of rejected/boundary intervals are still absent. The timestamp manifest is only a way to bind such annotations to a raw file; it does not create or authenticate them.
- No experiment number is assigned. Synthetic test success is software contract evidence, not contest performance.

## 8. Git state and next step

- Separate worktree: C:\Users\User\Desktop\гит хакатон\sber-hakaton-w0047.
- Branch: research/w0048-q40-validator-synthetic-20261227.
- HEAD remains base f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb; all W0047 and W0048 work is uncommitted in this worktree.
- No push, PR, commit or merge. PR #8, PR #9 and main unchanged. The original clone and W0044 worktree remain untouched.

**Next required evidence:** timestamp-labelled positive V-sweep and negative gas-replacement/service/short-transition/unstable intervals with provenance and clear boundaries, then cross-Pack and both-sensor validation under an authorized protocol. Until that exists, preserve Q40_UNVERIFIED and do not process real Packs or use the builder for competition Target inference.
