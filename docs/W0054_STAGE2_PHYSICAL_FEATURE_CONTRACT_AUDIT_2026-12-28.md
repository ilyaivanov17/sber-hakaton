# W0054 — Stage 2 physical-feature contract audit (2026-12-28)

**Status:** STATIC DESIGN AUDIT — PARTIAL. No code change, test, preprocessing, cache build, model fit, inference, Target access or experiment was performed.
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`
**Parent:** W0052/W0053 on draft PR #10; base is draft PR #9.
**Purpose:** advance Stage 2 without duplicating the earlier Phase-Residual design or silently relaxing W0036.

## 1. Decision

Stage 2 is **not ready for implementation sign-off**. The design contract is sufficiently specific to review, but two distinct matters remain:

1. W0043/W0045/W0046 already define the intended phase-residual semantics, tensor/mask rules and Q40 exclusions. The Stage 2 work must reuse this contract rather than invent a second representation.
2. The W0047/W0048 implementation is reported in the local project handoff as existing in a dirty, uncommitted Windows worktree, but that worktree is not part of the current GitHub PR #10 branch. Its source files and tests were therefore **not independently inspected in this audit**. No code-level PASS is claimed.

## 2. Canonical Phase-Residual representation

The existing design contract remains:

- Semantic phase order: `purge → analyte → air`, identified from valid `UserLabel` semantics; do not infer physical phase identity from positional `p1/p2/p3` aliases.
- Reference: `X_ref = X_purge`.
- Analyte response: `X_response = X_analyte - X_purge`.
- Recovery residual: `X_recovery = X_postair - X_purge`.
- Independent masks:
  - `M_ref = M_purge`
  - `M_response = M_purge AND M_analyte`
  - `M_recovery = M_purge AND M_postair`
- The three blocks remain separate. Do not average purge and post-air into a candidate reference; post-air is not assumed to be clean air.
- Unsupported values remain masked; a difference is valid only where both operands are valid.

The W0043 storage contract is `phase_curves [3,2,17,100]`, `phase_masks [3,2,17,100]`, and `phase_temperature_masks [3,2,100]`. The draft model input is 20,400 values per sample (10,200 phase values + 10,200 mask values); temperature-support masks are metadata, not extra model inputs in W0045. Any change to that schema requires a new version and a new static compute review.

## 3. Q40 eligibility is a prerequisite, not a feature-engineering detail

Only coherent informative V-shaped cooling/heating legs inside the semantic phase are eligible for target-model features. Exclude gas replacement/displacement, service holds around 300 °C, short service loops/transitions, unstable segments and ambiguous boundary intervals. Preserve ordinary monotonic V-sweep crossings near 300 °C. Do not impose a universal 175 °C/200 °C lower cutoff or treat PT-005's 295–305 °C / 2.5 s selector as a complete Q40 detector.

A future implementation must preserve a timestamp-level eligibility mask and auditable reason codes, fail closed on ambiguous boundaries, and apply the same eligibility policy to the PT-005 control and Phase-Residual candidate. W0044's accepted-window audit is supporting evidence only; it is not full event-level validation. W0036 gate 4 remains OPEN/PARTIAL.

## 4. Stage 2 feature-family audit matrix

| Feature family | Contract / implementation requirement | Current audit status |
|---|---|---|
| Heating vs cooling | Keep directions separate; no interpolation across a direction boundary | Design specified in W0043/W0045; code not inspected here |
| Phase aggregates | Aggregate only within a validated semantic phase and eligible V-sweep support | Design specified; code not inspected here |
| Phase residuals | Use three blocks and operand-intersection masks above | Design specified; W0047 implementation not independently inspected |
| Temperature derivatives | Compute only on contiguous, finite, measured support; preserve direction and temperature ordering; never bridge gaps or extrapolate | Candidate requirement only; exact derivative operator/window remains unspecified |
| Hysteresis | Compare heating/cooling only on common measured temperature support; preserve paired support masks; do not fabricate bins outside overlap | Candidate requirement only; exact descriptors remain unspecified |
| Inter-channel relations | Use pairwise channel masks; structural absence/ADC censoring remain missing; no zero-as-measurement substitution | Candidate requirement only; channel-pair schema remains unspecified |
| BME688 | Optional auxiliary features; absent/all-zero fallback must be equivalent to a valid no-BME path | Organizer constraint established; no BME dependency may be introduced |

The last four feature families are not yet sufficiently specified for implementation. Do not add them to the Phase-Residual tensor by assumption. Each requires a separate versioned feature definition, mask semantics and matched-control plan.

## 5. Control parity and comparison requirements

The control must be PT-005 compensation recomputed from the exact same raw observations, sample IDs and Q40 eligibility/support policy as the candidate. Do not invert the historical PT-005 cache because independent phase information was discarded.

The existing PT-005 formula/sign convention must be preserved exactly for the control. Candidate and control must share:
- Pack-local cohort and labels;
- sample IDs, date folds and both transfer directions;
- eligible timestamps and sample-level admission policy;
- Source-TRAIN-only normalization boundary;
- model family and declared training protocol;
- per-class/support reporting.

The 20,400-wide candidate input is analytically 2.896× the baseline 7,000-wide input at the dense first layer. This is a shape-based MAC ratio, not measured training compute. W0036 resource-budget gate remains OPEN.

## 6. Authorization conflict resolved conservatively

W0052 describes synthetic-only implementation and unit tests as generally permissible work under the roadmap. However, the candidate-specific W0045 and Q40 contract explicitly say **no Phase-Residual implementation or candidate tests** until W0036 gates pass. The more specific candidate prohibition governs this Stage 2 work. This audit therefore remains documentation-only; it does not reinterpret W0052 as an override of W0045/W0036.

No W0036 gate is closed by this document:
- Q40 executable event mask and validation: OPEN/PARTIAL.
- Independent authorized final evaluation: OPEN.
- Full preregistration/uncertainty/failure rules: OPEN.
- Measured per-fit compute budget: OPEN.

## 7. Required next audit inputs

Before claiming the existing W0047/W0048 code conforms, inspect the actual local worktree without changing it:
1. Read-only `git status --short`, branch, HEAD and upstream.
2. Read the W0047 raw phase builder, schemas/contracts and W0048 Q40 validator.
3. Trace phase ordering, mask intersections, invalid/ADC handling, no-extrapolation behavior and fail-closed eligibility.
4. Read the synthetic fixtures and existing test reports; distinguish prior test evidence from any new run.
5. Confirm that the builder's `Q40_UNVERIFIED` / `target_feature_eligible=false` state cannot be bypassed by downstream consumers.
6. Reconcile the inspected local changes into a dedicated branch/PR only after path-level review; do not switch, reset, clean, stage or overwrite the dirty worktree.

## 8. Provenance and conclusion

This audit is based on the committed W0043 data contract, W0045 Phase-Residual strategy review, W0046 Q40 eligibility contract and W0052 six-stage roadmap. The local W0047/W0048 implementation details are recorded in the project handoff but were not available in the current GitHub branch for direct source inspection.

**Stage 2 status: DESIGN CONTRACT REVIEWED; IMPLEMENTATION AUDIT PENDING; NO IMPLEMENTATION OR TEST AUTHORIZED.**

**One next action:** perform a read-only inspection of the local W0047/W0048 worktree and reconcile its exact source paths with this contract.
