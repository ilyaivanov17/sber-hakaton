# W0077 — static audit of the Q40 executable protocol and remaining evidence gaps (28.12.2026)

**Type:** documentation-only static audit of existing W0073/W0074/W0048/W0049/W0056 artifacts.
**Worktree:** `sber-hakaton-git`; branch `research/exp026-aggregate-review-20261226`; HEAD was not changed during this task.
**Decision:** Q40 has useful executable building blocks, but the end-to-end eligibility contract is NOT CLOSED. No new code, tests, raw data, annotations, caches, labels, predictions, training, inference, Source OOF, Target access, calibration or BACC were used.

## 1. Executive result

The repository already contains two complementary Q40 implementation layers:

1. `src/torch_native/q40_protocol.py` (W0074 worklog entry) builds segment-local peak→minimum→next-peak temperature masks, applies caller-supplied service-zone exclusion across modalities, keeps channel-value validity separate, and exposes a three-segment helper.
2. `src/torch_native/q40_eligibility.py` and `q40_annotation_review.py` (W0048/W0049) bind per-phase event annotations to exact timestamps and raw-file hashes, validate cooling/heating legs and a paired trough, compare two reviews, and bind an adjudication record to both review hashes.

These layers are not integrated into a single provenance-bound file eligibility result. Synthetic code paths do not prove that real extrema, service masks, or annotations are correct. Q40 remains OPEN / NOT PROVEN.

## 2. Static audit of W0074 implementation

Reviewed `src/torch_native/q40_protocol.py` and `tests/torch_native/test_q40_protocol.py` without executing them.

| Contract item | Existing implementation | Remaining limitation |
|---|---|---|
| Segment-local V-sweep | `build_v_sweep_mask` selects inclusive indices peak-before-minimum through next peak | Caller supplies indices; implementation does not discover or independently prove extrema |
| Temperature extrema | Checks index order and that both peak endpoint temperatures exceed the selected minimum | Does not verify that the supplied indices are actual local extrema or validate the complete interior trace shape |
| Service-zone exclusion | Applies supplied service mask after forming the V interval; same function is modality-agnostic | No service-event detector or provenance check creates/authenticates that mask |
| Three semantic segments | `build_file_v_sweep_masks` requires exactly purge/analyte/air and processes each independently | No binding to raw-file identity, Timestamp axis, reviewer/adjudication records or a canonical aggregate digest |
| ADC / channel censoring | `combine_channel_validity` intersects temperature eligibility with a separate channel mask | Caller must supply the channel mask; no raw ADC sentinel policy is verified in this function |
| Averaged-air feature | `analyte_minus_two_air` computes analyte minus mean(pre-air/purge, post-air/air) on common eligible positions | It requires equal-length aligned arrays; it does not align grids or bind the two reference arrays to timestamp/provenance evidence |
| Provenance | None in this module | No Pack/sample/sensor/file hash, annotation hash, policy version, reviewer, adjudicator or code/config fingerprint is emitted |

The six existing synthetic tests cover below-200 °C inclusion, service-mask precedence, channel-specific censoring, three-segment masks, invalid supplied extrema, common-position subtraction and incomplete segment rosters. This audit did not rerun them; no new test result is claimed.

## 3. Phase-reference reconciliation: W0073 vs the existing three-phase representation

W0073 states that a primary feature may use the analyte V-sweep minus the mean of **two air-segment V-sweeps** from the same file. The existing W0043/W0047 phase contract maps the three semantic phases as:
- `purge` = pre-air / first air reference;
- `analyte` = analyte response;
- `air` = post-air / second air reference.

Under that documented mapping, `analyte_minus_two_air` computes `analyte - mean(purge, air)`, which is consistent with W0073's two-air-reference description. **The apparent formula mismatch is resolved at the semantic naming level; no formula change is indicated.**

Keep two distinct representations separate:
- W0074's optional averaged-air feature: analyte minus mean(pre-air/purge, post-air/air) on common eligible support.
- W0047's Phase-Residual model input: [purge reference, analyte−purge response, post-air−purge recovery], preserving the three blocks separately.

The remaining requirements are to bind the exact raw segment arrays and their timestamp alignment/provenance, and to ensure both air-reference sweeps are eligible under the same reviewed Q40 policy. W0074's helper currently assumes equal-length aligned arrays and does not perform alignment/interpolation or provenance validation. Do not infer physical p1/p2/p3 aliases from the semantic names.

## 4. Composition gaps across W0048/W0049/W0074

A future aggregate eligibility boundary must compose the existing primitives, not create a second annotation format:

1. Bind one exact Pack / measurement / sensor / raw-file SHA-256 identity.
2. Bind all three semantic phases (purge, analyte, air) to that same file identity, each with its own exact Timestamp axis and annotation document.
3. For each phase, bind the W0074 segment-local V-sweep extrema and service-zone mask to the same observed Timestamp samples; do not infer them from fixed elapsed seconds or a 200 °C cutoff.
4. Require the service exclusion to apply to every modality, including BME688_H.
5. Keep temperature-domain eligibility separate from per-channel measurement validity; ADC-censored MOX values are masked at channel level without deleting the temperature position or BME value.
6. Require two distinct reviewer records, both `reviewed=true` and `complete=true`, full unique coverage and no overlaps. If disagreement exists, require a valid third-party adjudication with `decision="resolved"`, complete final annotation, exact source-manifest hashes and no unresolved boundary.
7. Require real-world reviewer/adjudicator authority through external governance evidence; string IDs alone are not authentication.
8. Emit an immutable aggregate attestation containing policy/validator version, raw-file identity, three phase annotation/adjudication hashes, exact per-channel/per-phase mask digests, and an overall canonical digest.
9. Only a successfully validated aggregate attestation may be accepted by a future Phase-Residual builder/inference boundary. Until then preserve `Q40_UNVERIFIED` and `target_feature_eligible=false`.

### Correction to one W0056 observation

W0056 states that `compare_q40_annotation_sets(...).unanimous` does not explicitly require each source manifest's `reviewed` flag. Static code inspection shows the mapper sets `annotations_complete = annotation_set.reviewed and annotation_set.complete`; the comparison carries both mapped flags into `both_reviewed_complete`, which is part of the `unanimous` property. Therefore, the unanimous path already requires both reviewed and complete flags. The separate adjudication validator still does not require both source manifests to be reviewed/complete, does not itself require `decision="resolved"`, and does not prove full final-annotation coverage. A future aggregate gate must enforce those conditions explicitly. This is a documentation correction, not a code defect fix.

## 5. Real evidence still required to close Q40

The following cannot be manufactured by synthetic tests or by the current validators:

- timestamp-bounded positive informative V-sweeps and negative service/gas-replacement/short-transition/unstable intervals;
- credible provenance tying those labels to the exact raw measurement and Timestamp axis;
- independent human review and adjudication of disagreements;
- documented reviewer/adjudicator authority;
- coverage of all three semantic phases, all relevant Packs and both sensor sides;
- evidence that service zones are excluded for MOX, BME688_H and every other feature channel;
- evidence that channel censoring does not remove otherwise eligible temperature positions;
- validation of the precise reference-array meaning for the analyte residual.

W0073 resolves organizer semantics about service zones, extrema-defined sweep range, below-200 °C support and channel-level ADC censoring. It does not supply the actual per-file timestamp masks or validate the software against real annotations. W0075's one-Pack official evaluation boundary remains separate and is not waived by Q40 work.

## 6. W0036 boundary and disposition

This iteration is documentation-only. The W0036 hold is an internal project decision, not an organizer ban, but no explicit bounded override was given in this task. Therefore:
- no real measurement file, data manifest, cache, raw label or prediction was opened;
- no annotation corpus was created or loaded;
- no code or test was changed or executed;
- no Source OOF, training, inference, calibration, Target access, BACC or compute pilot was performed;
- production M0/PT-004/P8, preprocessing and checkpoints remain unchanged.

**Gate status:** H1 Q40 remains BLOCKED / NOT PROVEN. W0074 closes part of the software-specification gap, not the real-evidence gate. H2 independent Target evaluation remains blocked; H3 preregistration remains partial; H4 measured compute remains blocked pending authorization. R1 scoring and R2 ontology/hardware mapping remain unresolved.

## 7. Exact next step

Do not write another temperature heuristic. The phase-reference wording has been reconciled against W0043/W0047; do not change the formula. The next technical gap is the provenance-bound integration of W0074 masks with W0048/W0049 timestamp annotations and review/adjudication records. Only after an explicit bounded W0036 owner authorization and approved annotation process may the timestamp-bound evidence package be assembled and the aggregate three-phase attestation implemented/validated on authorized Pack/sensor evidence. No Target evaluation follows automatically.

## 8. Files reviewed

- `docs/W0073_ORGANIZER_QA_SUPPLEMENT_2026-12-28.md`
- `docs/W0075_ORGANIZER_EVALUATION_PROTOCOL_SUPPLEMENT_2026-12-28.md`
- `docs/W0048_Q40_ANNOTATION_DRIVEN_VALIDATOR_2026-12-27.md`
- `docs/W0049_Q40_ANNOTATION_GOVERNANCE_2026-12-27.md`
- `docs/W0056_EXISTING_Q40_SOURCEPLAN_CONTRACT_RECONCILIATION_2026-12-28.md`
- `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`
- `src/torch_native/q40_protocol.py`
- `src/torch_native/q40_eligibility.py`
- `src/torch_native/q40_annotation_review.py`
- `tests/torch_native/test_q40_protocol.py`
- `configs/q40_annotation_manifest.schema.json`
- `configs/q40_adjudication_record.schema.json`

