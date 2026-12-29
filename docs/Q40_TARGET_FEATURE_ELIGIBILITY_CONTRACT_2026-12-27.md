# Q40 target-feature eligibility contract — W0046 / 2026-12-27

## W0073 addendum — уточнение 28.12.2026

Организатор дополнительно подтвердил следующие детали:

- Служебные зоны запрещены для **всех** модальностей, включая BME688_H. Это не только MOX-specific mask.
- Каждый сегмент длится около 61 с; первые ~20 с содержат служебный цикл 390→295 °C, выдержку 300 °C и возврат 300→390 °C. Информативный V-sweep обычно занимает ~20–60 с. Эти секунды — описание типового профиля, а не универсальная фиксированная временная маска.
- Температурная граница V-sweep: пик непосредственно перед минимумом (примерно 363–392 °C, Pack-dependent), охлаждение до минимума (примерно 173 °C), затем нагрев до следующего пика.
- Весь диапазон V-sweep допустим, включая точки ниже 200 °C. Не вводить 200 °C cutoff и не использовать ~175 °C как обязательный порог.
- ADC saturation/censoring относится к валидности конкретного канального значения, а не к eligibility температурного участка: сохранить позицию в sweep, но замаскировать не измеренное MOX-значение.
- Все три семантических сегмента файла могут участвовать своими V-sweeps. Служебные интервалы в каждом из них остаются исключёнными.

**Обновлённое решение:** organizer semantics for Q40 are now more specific and cover BME plus all three segments. The executable sample-level event mask, boundary validation across Packs and both sensor sides, and proof that service intervals are excluded remain open. W0036 gate 4 is better specified but is **not marked passed** by this documentation update.


**Status:** organizer semantics clarified; executable mask and validation NOT YET PROVEN. Documentation/specification only. This file does not authorize implementation, tests, raw-data processing, training, inference, Target use or an experiment.

## 1. Scope and source precedence

This contract translates the organizer's Q40 verbal clarification captured in `docs/W0046_ORGANIZER_TRANSCRIPT_SUPPLEMENT_2026-12-27.md` into an explicit target-feature eligibility specification.

The semantic phase order remains `purge -> analyte -> air` (`UserLabel`, Q13). Temperature profile/peak corroborates the sweep and event segmentation; `UserLabel` alone is not sufficient to establish sample-level eligibility.

**Primary rule:** only informative V-shaped cooling/heating sweeps are eligible for target-model features and target demonstrations. Service/gas-replacement/unstable transition segments are not eligible, even if they contain predictive-looking signal.

## 2. Positive eligibility class

A sample may be eligible only when it belongs to a coherent V-shaped thermal sweep within the current semantic phase:

1. A high-temperature part of the informative sweep is observed (the organizer described approximately 395–400 °C).
2. The chip cools along the informative leg toward a lower-temperature region.
3. The profile reaches a trough/low region and then heats along the corresponding informative leg.
4. The sample lies inside the retained, coherent cooling or heating leg, not inside a gas-replacement, service hold or unstable transition interval.
5. The feature is based only on measured support. No extrapolation across missing temperature/channel support is permitted.

Ordinary monotonic cooling/heating legs remain eligible as they pass through the vicinity of 300 °C. A fixed temperature band around 300 °C must not be deleted indiscriminately.

The organizer described a lower setpoint of approximately 175 °C but explicitly noted that it was not always reached. That value is descriptive, not a universal numeric eligibility threshold. Do not impose a hard 175 °C minimum or infer a universal 200 °C cut.

## 3. Explicit exclusion class

The following regions must not enter target-model features or target demonstrations:

- Gas replacement/displacement/purge intervals between air and analyte or between measurement phases.
- Service holds around 300 °C.
- Short service/transition loops, including the example `390 -> 295 -> 300 -> 390`.
- Transitions from a 300 °C service segment toward a new high-temperature sweep.
- Unstable/non-stabilized segments whose response depends on gas-flow/replacement behaviour, purge speed or other non-repeatable apparatus operation.
- Any ambiguous boundary interval that cannot be confidently assigned to an informative V-sweep.

These regions may be inspected separately for apparatus understanding, but must be excluded from the target feature set. They are not valid competition features even if a model could exploit correlations in them.

## 4. Boundary and representation rules

The organizer did not provide exact timestamps, derivative cutoffs, dwell thresholds, a sample-level event mask, or a numeric lower-temperature boundary. Therefore:

- Do not invent universal numerical boundaries.
- Do not describe PT-005's `295–305 °C / 2.5 s` selector setting as an organizer requirement or proof of complete Q40 compliance.
- Do not infer the physical `p1/p2/p3` aliases from semantic phase order.
- Do not use temperature-only cropping to remove every sample near 300 °C.
- Do not map the ~175 °C setpoint description to a hard threshold.
- Keep the semantic phase identity (`purge`, `analyte`, `air`) separate from the event/eligibility mask.
- Where event boundaries are unresolved, fail closed: do not include uncertain rows in target features until the boundary is supported by a documented, validated rule.

A future implementation should emit, per sample/timestamp, an eligibility mask and a reason code (for example: `eligible_v_cooling`, `eligible_v_heating`, `excluded_gas_change`, `excluded_service_hold`, `excluded_short_transition`, `excluded_unstable`, `ambiguous_boundary`). These names are a proposed audit interface, not an organizer-prescribed schema.

## 5. Evidence currently available and its limits

W0044 audited the frozen PT-005 selector on 2,863 accepted Source A-side files / 8,589 phase windows. Each accepted window had two monotonic 295–305 °C crossings after the existing 500 ms smoothing, with no within-band reversal and maximum selected-window dwell 0.703 s.

This supports selector behaviour on its already-accepted Source A windows. It does **not** establish that the selector detects every service event, validates both sensor sides and all rejected/ambiguous boundaries, or fully implements the organizer's Q40 restriction. No event-level labelled timestamp intervals were included in the additional transcript.

## 6. Required evidence before W0036 gate 4 can pass

A future gate review must require, at minimum:

1. An explicit segmentation algorithm with sample-level boundary semantics, reason codes and handling of incomplete/ambiguous V-sweeps.
2. Organizer-backed or independently reviewed labelled examples of both valid V-sweep legs and excluded gas-replacement/hold/short-loop/unstable segments, with timestamp boundaries.
3. Validation across Packs and both experiment sides, including ordinary 295–305 °C crossings that must remain eligible.
4. Boundary-focused tests for transitions into/out of each `UserLabel` phase, 300 °C service holds, short loops, missing temperature rows, reversals, incomplete sweeps and sensor-specific upper-temperature truncation.
5. A report separating accepted valid V-sweep samples, explicitly excluded service samples and ambiguous/unresolved samples. No blanket threshold claim.
6. Evidence that no Target-side data, labels or reused Target holdout were used to design/tune the eligibility mask.

These are future acceptance criteria; no such tests or data validation were executed for W0046.

## 7. Relationship to the phase-residual candidate

The W0045 phase-residual candidate requires phase-specific purge reference, analyte-minus-purge response and post-air-minus-purge recovery residual blocks. Each operand difference must preserve its own support intersection. Q40 eligibility must be applied consistently to control and candidate using the same measurements and sample-level mask.

No phase-aware builder, normalizer, model adapter, cache or training implementation is authorized until W0036's eight gates pass. W0046 clarifies organizer semantics but does not close the event-mask validation gate.

## 8. Decision

- Organizer semantic rule: **CLARIFIED**.
- Exact numeric boundary policy: **NOT SPECIFIED**.
- PT-005 295–305 °C / 2.5 s as official rule: **NOT APPROVED**.
- Executable complete Q40 mask: **NOT PROVEN**.
- W0036 gate 4: **OPEN / PARTIAL**.
- Experiment/implementation authorization: **NO**.

## W0074 — executable synthetic Q40 mask contract (28.12.2026)

Added `src/torch_native/q40_protocol.py` and `tests/torch_native/test_q40_protocol.py`.

### API contract
- `build_v_sweep_mask(...)`: accepts one segment's temperature trace, validated indices for preceding peak / minimum / next peak, and a segment-local service-zone mask. The returned temperature eligibility is inclusive between the extrema, then ANDed with NOT(service-zone).
- `build_file_v_sweep_masks(...)`: requires exactly the three semantic segments `purge`, `analyte`, `air`; each segment has independent extrema and service mask.
- `combine_channel_validity(...)`: intersects the common temperature eligibility with a modality-specific validity mask. ADC-censored MOX values are invalid for MOX only; BME can remain valid at the same eligible temperature positions.
- `analyte_minus_two_air(...)`: computes pointwise analyte minus mean(purge, air) only on positions eligible in all three segments and finite in all three channels.

### Deliberate safety boundaries
- The helper does not infer extrema or interpolate between segment temperature grids. Extrema must be validated upstream; aligned grids are a caller responsibility.
- No fixed-time crop or 200 °C threshold is applied.
- This is a pure synthetic protocol helper, not yet wired into the raw-data builder, feature cache, training or inference.
- It does not prove that the provided service masks or extrema came from organizer-approved annotations. Q40 end-to-end validation and W0036/W0045 remain OPEN.



## W0077 addendum — static audit of the existing executable protocol (28.12.2026)

See `docs/W0077_Q40_EXECUTABLE_PROTOCOL_STATIC_AUDIT_2026-12-28.md`.

W0074's `q40_protocol.py` already implements segment-local inclusive peak→minimum→next-peak masks for purge/analyte/air, applies caller-supplied service masks across modalities, separates channel validity from temperature eligibility, and provides a three-segment residual helper. This is a useful executable primitive, but it does not detect/authenticate extrema or service intervals, bind masks to raw-file/Timestamp/review provenance, or emit a three-phase aggregate attestation/digest. It has not been validated against real annotated Packs.

**Phase-reference reconciliation:** W0043/W0047 map `purge` to the pre-air reference and `air` to the post-air reference. Therefore W0074's `analyte - mean(purge, air)` is consistent with W0073's mean of the two air-segment V-sweeps. Keep this averaged-air feature distinct from the W0047 three-block Phase-Residual representation `[purge, analyte−purge, air−purge]`. The remaining implementation requirement is exact timestamp/grid alignment and provenance binding for both reference sweeps; do not infer physical p1/p2/p3 aliases from semantic phase names.

W0048/W0049 provide per-phase timestamp mapping, dual-review comparison and adjudication. A future aggregate gate must require all three semantic phases for the same file identity, reviewed+complete source annotations, full coverage/no overlaps, resolved adjudication when needed, final complete annotation, external reviewer authority, and canonical per-channel/per-phase mask digests. Preserve `Q40_UNVERIFIED` until this end-to-end gate is validated.

W0077 is documentation-only. No tests, real data, annotations, caches, training, inference, Source OOF, Target access, calibration, BACC or compute pilot were performed. W0036 remains active; Q40/H1 remains OPEN / NOT PROVEN.

## W0078 addendum — aggregate attestation implementation (28.12.2026)

See `docs/W0078_Q40_AGGREGATE_ATTESTATION_IMPLEMENTATION_2026-12-28.md`.

- Added `src/torch_native/q40_attestation.py`: single fail-closed three-phase aggregate built from W0048/W0049 review/adjudication and W0074 V-sweep/service/channel masks.
- `Q40FileIdentity` binds Pack/measurement/sensor/raw relative path/raw SHA-256/combined Timestamp-axis digest/versions. Exactly `purge`, `analyte`, `air` are required; review/adjudication and identity are bound to the same file.
- Per phase: two independent reviewers (`reviewed=true`, `complete=true`, full coverage, no overlaps, distinct IDs) or resolved third-party adjudication with exact source hashes; external `Q40GovernanceEvidence` reference is required for reviewer/adjudicator authorization (structural only; not authentication).
- V-sweep uses existing `build_v_sweep_mask`; peak→minimum→next-peak, below-200 °C inclusion, strict service/annotation binding, same service exclusion for all modalities, independent channel validity/ADC censoring, common declared temperature grid (no silent interpolation), and W0048 leg validation for cooling/heating.
- Deterministic canonical aggregate digest covers identity, per-phase annotation/review/adjudication/mask/channel/grid proofs, policy/validator/schema/feature-contract versions and governance digest. `target_feature_eligible` is always False; `Q40_POLICY_VALIDATED` is never emitted.
- Opt-in Phase-Residual boundary: `build_q40_eligible_phase_residual_sample(...)` accepts only a verified aggregate + matching builder output; legacy `phase_residual_builder` remains `Q40_UNVERIFIED` and was not modified.
- Tests: `tests/torch_native/test_q40_attestation.py` — 28 synthetic tests passed; Q40 focused suite 96 passed. No real data, annotations, Target, training/inference or BACC.
- **H1/Q40 remains OPEN / NOT PROVEN.** Real timestamp-bounded annotations, real independent review/adjudication, real governance evidence and cross-Pack/both-sensor validation are still absent. Synthetic PASS is not real-data Q40 validity. W0036 remains active; no owner override is implied.

## W0079 addendum — provenance binding Q40 ↔ Phase-Residual (28.12.2026)

See `docs/W0079_Q40_PHASE_RESIDUAL_PROVENANCE_BINDING_2026-12-28.md`.

- Added `src/torch_native/phase_residual_provenance.py`: binds raw-file SHA-256, combined Timestamp-axis SHA-256, Q40 aggregate digest, feature-build config digest, selected sweep bounds, source Q40 mask digests, grid-mapped mask digests and all builder tensor digests into a canonical provenance digest.
- `PhaseResidualBuildResult.selected_sweep_bounds` records the six selected raw sweep bounds; legacy results without them are rejected as `LEGACY_PHASE_RESIDUAL_RESULT_UNPROVENANCED`.
- The binder deterministically rebuilds from raw/config and compares submitted tensors/masks/config/bounds; substitution with the same `source_path` fails. Selected raw sweeps must be Q40 temperature-eligible; builder temperature/channel masks must be subsets of Q40-selected temperature/channel envelopes; Q40 MOX R1–R17 coverage required.
- Grid mapping is a conservative envelope policy (`q40_selected_sweep_temperature_envelope_v1`); exact interpolation-weight-to-grid Q40 exclusion is **not** proven by the legacy PT-005 builder and remains a documented limitation for a future Q40-aware builder.
- `target_feature_eligible` remains False; tests: `tests/torch_native/test_phase_residual_provenance.py` — 14 adversarial synthetic tests passed. No real data/Target/training/inference/BACC; W0036 active.
- **H1/Q40 remains OPEN.** Real Q40 annotations/governance, Q40-aware builder/grid mapping, trainer/inference provenance enforcement, independent Target path and owner authorization remain required.

## W0082–W0090 addendum — Q40-aware pipeline (28.12.2026)

See `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md` and `docs/W0082_W0090_TECHNICAL_COMPLETION_2026-12-28.md`.

- `q40_grid_mapping.py`: exact grid mapping with raw global Timestamp indices, timestamps, exact not-a-knot spline weights, channel masks, service/ADC/Q40 validity applied before filtering/interpolation; digest; fail-closed on service/duplicate/grid/empty support. `q40_exact_grid_mapping_v1` is a **PROJECT PROPOSAL**, not an organizer rule; legacy W0079 envelope policy remains only for legacy PT-005 binding.
- `q40_phase_residual_builder.py`: unified Q40-aware builder producing `[purge, analyte−purge, air−purge]` + matched averaged-air control and `Q40ProvenanceBoundPhaseResidualSample`; no legacy PT-005 bypass; `target_feature_eligible=False`.
- `phase_residual_provenance_pipeline.py`: protected dataset/trainer/checkpoint sidecar/inference boundary; rejects naked tensors and legacy/W0079 provenance; checkpoint sidecar binds checkpoint SHA-256 + dataset provenance digest + identity; legacy research APIs remain separate.
- Tests: `tests/torch_native/test_q40_pipeline_e2e.py`; results in W0090. No real data/Target/training/OOF/BACC; H1/Q40 real evidence remains OPEN; W0036 active.
