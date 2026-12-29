## W0082–W0090 technical integration update (28.12.2026)

Read `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md` and `docs/W0082_W0090_TECHNICAL_COMPLETION_2026-12-28.md` first.

- Implemented exact Q40 grid mapping (`q40_grid_mapping.py`), unified Q40-aware builder (`q40_phase_residual_builder.py`) and protected provenance boundary (`phase_residual_provenance_pipeline.py`); legacy PT-005/naked tensors cannot enter the protected path. Synthetic E2E tests added in `test_q40_pipeline_e2e.py`.
- No real training/OOF/Target/calibration/inference/cache/BACC; protected trainer accepted only provenance-bound datasets, and no optimizer step was run on a valid dataset. W0036 active.
- W0085 clean-install/full-suite result and W0087 test result are in W0090 footer — consult actual observed values; CI pinned 3.12.1 was not rerun; NumPy 2.5.4/2.5.5 divergence remains.
- Prereg template/schema in `configs/source_pipeline_preregistration_w0086.*`; submission templates in `docs/SUBMISSION_PACKAGE/` (no fake weights/metrics).
- **Final status: READY FOR OWNER REVIEW; NOT READY for real Source-only training authorization.** H1/Q40 real evidence, real Q40-aware validation, frozen prereg, independent Target path, physical mapping and clean CI remain blockers.

## W0079–W0081 implementation update (28.12.2026, later same day)

- **W0079 implemented:** `src/torch_native/phase_residual_provenance.py`; builder records six selected raw sweep bounds; binder binds raw SHA-256, Timestamp axes, Q40 aggregate digest, feature config digest, selected sweeps, source/mapped mask digests and all eight tensor digests; legacy/unprovenanced and substituted tensors fail. `test_phase_residual_provenance.py`: **14/14 PASS**. Grid mapping is a conservative envelope policy (not exact interpolation-level mapping); trainer/inference still need mandatory provenance integration. Report: `docs/W0079_Q40_PHASE_RESIDUAL_PROVENANCE_BINDING_2026-12-28.md`.
- **W0080 verified locally:** base `py -3.12` is 3.12.1 x64 without torch; clean P5 venv is 3.12.1 x64 / torch 2.16.0+cpu / NumPy 2.5.5; `pip check` clean; **128 focused tests PASS** under Python 3.12.1. CI pinned to 3.12.1 but not rerun; clean-install and NumPy 2.5.4 vs 2.5.5 divergence open. Report: `docs/W0080_PYTHON312_ENVIRONMENT_REPRODUCIBILITY_2026-12-28.md`.
- **W0081 audit:** `docs/W0081_SOURCE_DATA_READINESS_STATIC_AUDIT_2026-12-28.md`; H1/Q40 real evidence, Q40-aware builder/exact grid mapping, trainer/inference provenance, frozen preregistration/independent Target path remain blockers. No real data/Target/training; W0036 unchanged. Parallel static-audit docs preserved.

## W0081 — latest status: preparation only, no Source-only training authorization

Read `docs/W0079_Q40_PHASE_RESIDUAL_PROVENANCE_GAP_AUDIT_2026-12-28.md`, `docs/W0080_PYTHON312_ENVIRONMENT_READINESS_AUDIT_2026-12-28.md` and `docs/W0081_SOURCE_PREREGISTRATION_READINESS_AUDIT_2026-12-28.md` first.

- W0079 static audit found a real provenance gap: current Q40 wrapper does not bind raw SHA-256, exact Timestamp axis, aggregate digest, config fingerprint or projected source-mask support to the actual Phase-Residual tensors. Do not treat matching path + valid shapes as sufficient. Builder integration remains incomplete; Q40_UNVERIFIED status stays.
- W0080: use Python 3.12.1 explicitly. It has NumPy 2.3.4 but no PyTorch/pytest; no suitable project venv or cached torch wheel was found. py_compile passes, runtime tests are blocked. No package was installed.
- W0081: preregistration is not frozen; F00/F01/F02/F03/F04/F05/F06/F07/F08/F09/F10/F11 contain unresolved or partial fields. H1 OPEN, H3 partial, H4 blocked. H2 is for independent Target evaluation, not Source TRAIN itself.
- Owner decision: **no real Source-only training yet**. No real Source preprocessing/cache/OOF/training/inference, no compute pilot, no Target access, no calibration/adaptation, no new EXP ID.
- Current branch `research/exp026-aggregate-review-20261226`, HEAD `c3b1653`; worktree is mixed and dirty. Preserve all user files/artifacts and pre-existing deletion `1234.webm`; do not reset/clean/switch branches/stage broadly/commit/push.
- Next technical step: restore an isolated Python 3.12.1 environment from confirmed project pins, then implement/test W0079 binding on synthetic fixtures only.

## W0078 — Q40 aggregate attestation (28.12.2026)

Read `docs/W0078_Q40_AGGREGATE_ATTESTATION_IMPLEMENTATION_2026-12-28.md`.

- Added `src/torch_native/q40_attestation.py` (+ helpers in `q40_annotation_review.py`): provenance-bound, fail-closed three-phase aggregate over W0048/W0049 review/adjudication and W0074 V-sweep/service/channel masks. Identity binds Pack/measurement/sensor/raw relative path/raw SHA-256/combined Timestamp digest/versions; deterministic aggregate digest; detailed reason codes.
- Governance evidence reference is structurally checked only; reviewer/adjudicator IDs are not authenticated. Service zones must be excluded; ADC censoring stays channel-local; BME is optional; common temperature grid required; no silent interpolation.
- Opt-in Phase-Residual boundary `build_q40_eligible_phase_residual_sample(...)`; legacy builder remains `Q40_UNVERIFIED`; `target_feature_eligible=False`; `Q40_POLICY_VALIDATED` never emitted.
- Tests: `tests/torch_native/test_q40_attestation.py` 28/28 PASS; Q40 focused 96/96 PASS; `py_compile` PASS. Synthetic only: no real CSV, annotations, Target, training, inference or BACC. W0036 unchanged.
- H1/Q40 remains OPEN: real timestamp-bound annotations, independent review/adjudication, real governance authority and cross-Pack/both-sensor validation are still required.

## W0076 — BACC audit and Phase-Residual Stage-3 adapters (28.12.2026)

Read `docs/W0076_BACC_AUDIT_AND_PHASE_RESIDUAL_ADAPTATION_2026-12-28.md`.

- Best historical local Target reference remains M18 BACC 0.406282 / Macro-F1 0.365621; M20 0.404075 and M22 0.403021 did not improve it; M21 failed Source gate. M18 is historical, not compliant: Q58 pooled labels, Q40 unproven, reused holdout.
- Compliant PT-005 Source: EXP-025 cross .281841; EXP-026 same .487901 vs cross .283834. No evidence supports 0.80/0.90; W0076 is NO-GO for KPI claims.
- Added Stage-3 Phase-Residual adapters: `src/torch_native/phase_residual_adaptation.py` (CORAL/MMD/DANN/paired InfoNCE); tests `test_phase_residual_adaptation.py` 6/6 PASS. No real data/Target/Source OOF/new experiment; W0036 hold unchanged.
- Next requires explicit owner authorization for a bounded Pack-local Phase-Residual Source-only pilot (recommended Pack_3 1,025 IDs, Q40-valid masks, M0 vs CORAL/MMD/DANN).

## W0075 — latest organizer evaluation protocol (28.12.2026)

Read `docs/W0075_ORGANIZER_EVALUATION_PROTOCOL_SUPPLEMENT_2026-12-28.md`.

- Submit all supported options (1)/(2)/(3); state which the team expects to score highest. Keep one codebase with explicit input-driven modes.
- Official evaluation input is one Pack: a small calibration portion (several measurements, preferably one analyte; air is mentioned) plus remaining measurements without labels and timestamps.
- Do not use synchronized pairs from the other three Packs or a cross-Pack chip-difference table in the official evaluation path without separate written permission. This W0075 answer narrows the earlier general Q25 statement.
- Still unknown: exact calibration count/content, whether each option gets a separate numeric score, and score aggregation/comparison.
- W0036/W0045 remain active; no real-data execution is authorized by this clarification.

## W0074 — Q40 protocol implementation

Read `src/torch_native/q40_protocol.py`, `tests/torch_native/test_q40_protocol.py` and the W0074 section in the Q40 contract.

The helper takes explicit validated extrema indices per segment, constructs inclusive peak→minimum→next-peak masks, removes service zones for every modality, and intersects modality-specific validity separately. It supports the three segments and common-support analyte-minus-two-air subtraction.

Do not mistake this for end-to-end Q40 closure: extrema detection/annotation trust, service-mask provenance, alignment/interpolation, builder/cache integration and validation across Packs/sensor sides are still open. No raw-data processing or real experiments. W0036/W0045 remain in force.



Read `docs/W0073_ORGANIZER_QA_SUPPLEMENT_2026-12-28.md`, the updated `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`, and `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`.

## New authoritative facts
- Exclude service zones from all channels, including BME688_H.
- Use temperature extrema to delimit the informative V-sweep: peak before trough → trough → next peak. Typical segment timing (~20 s service, ~20–60 s V-sweep) is descriptive only.
- Full V-sweep temperature support is allowed below 200 °C. Mask ADC-censored channel values rather than deleting the temperature interval.
- V-sweeps from all three file segments may be used, including analyte minus average of two air sweeps.
- Option (1) requires a reserved calibration subset followed by independent one-file-at-a-time inference on the remainder.
- Option (2) permits team-selected synchronized labeled target examples, excluded from BA.
- Option (3) confirms synchronized pairs; five is a good amount, preferably focused on 1–2 analytes.

## Holds
W0036/W0045 remain in force. Q40 implementation/validation is still open; this update does not authorize raw-data processing, feature building, training, calibration, inference, Source OOF or Target evaluation. Official score aggregation and exact calibration caps remain unresolved.



Read `docs/W0046_ORGANIZER_TRANSCRIPT_SUPPLEMENT_2026-12-27.md`, `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`, and `docs/ORGANIZER_OPEN_QUESTIONS_MOX_W0046_2026-12-27.md`, then `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md` and the W0045 strategy review.

## Current decision

The newly supplied organizer transcript clarifies Q40: target features and target demos may use only informative V-shaped cooling/heating sweeps. Gas replacement, ~300 °C holds, short transition loops such as 390→295→300→390 and unstable service segments are excluded. Ordinary monotonic legs of the valid V-sweep, including crossings near 300 °C, remain eligible. The ~175 °C value was a setpoint description, not a universal cutoff. Exact event/timestamp boundaries were not provided.

This means the organizer-semantic Q40 question is answered; the executable service-event mask and validation are still open. Do not ask the organizers the same broad Q40 question again. W0044's audit is supportive evidence about accepted PT-005 windows, not proof of a complete event detector. The documentation contract is `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`; the narrow outstanding organizer questions are listed in `docs/ORGANIZER_OPEN_QUESTIONS_MOX_W0046_2026-12-27.md`.

## Additional protocol facts

- BME688 is permitted but optional/weakly informative; absent and all-zero data must be handled without failure. Phase deltas may be explored but are not a validated physical correction.
- Competition test is expected on the same four Packs, with internally withheld data. Test batches are supplied per Pack, expected to contain all seven classes and roughly 100+ files. The batch is visible as a whole, but independent per-file inference is the desired operational capability.
- Organizer-described target input regimes, from most to least preferred: (1) unlabelled target Pack only; (2) target Pack plus a few labelled target examples; (3) target Pack plus labelled synchronized examples/timestamps. Exact limits and official scoring treatment remain unresolved.
- Synchronized calibration examples are provided separately from the Pack being scored; cross-Pack label-free discrepancy tables were verbally allowed with minimal sample usage. The exact sample cap and official score mode are not specified.
- Downsampling to a common lower sampling frequency is allowed; exact anti-alias/resampling implementation is unspecified.
- The extra two-chip dataset is only a promise that organizers would try to prepare it for self-validation; it has not been confirmed delivered and is not an official test source.

## Open organizer protocol items

Q43/Q55/Q57: official scoring mode, exact `BA1`/`BA2` aggregation and Pack weights, exact target calibration quantity/selection/exclusion from BA. Q50: final Windows/Ubuntu environment. Q58: verified physical exp-to-A/B and p1/p2/p3 mapping. Do not assume answers from the ASR where it only records a promise.

## Model/research status

W0045 phase-residual candidate remains DESIGN ONLY. Local Pack_3 Source cohort remains owner-confirmed at 1,025 paired IDs. Static candidate input compatibility and compute are documented in W0045; no model improvement has been measured.

W0036 hold remains: **no candidate implementation, tests, preprocessing/cache changes, training, inference, Target access, calibration, transform fitting or experiment** until all eight gates pass. Current open gates include Q40 event-mask validation, independent authorized evaluation, measured per-fit compute budget and complete preregistration. Production M0/PT-004/P8 and PT-005 remain unchanged.

## Git publication

- PR #8 remains open/unmerged against `main`.
- W0045 is on `research/w0045-phase-residual-static-review-20261227`; draft PR #9 is stacked on PR #8: https://github.com/ilyaivanov17/sber-hakaton/pull/9.
- W0046 documentation is published in commit `0c95068b2472013d487ed98895020663e5bc0ee6` on `research/w0045-phase-residual-static-review-20261227`; draft PR #9 is updated and remains open/unmerged: https://github.com/ilyaivanov17/sber-hakaton/pull/9. The PR contains three commits / 14 files and is stacked on PR #8. PR #8 remains open/unmerged and its head is unchanged. Do not merge automatically or touch `main`.

**Next single task:** resolve the outstanding official scoring/calibration clarifications (Q43/Q55/Q57) and request labelled boundary examples only if organizers can provide them. Q40's semantic contract is written; no implementation or run until W0036 gates pass.

---

# Previous handoff — W0043 data contract and phase-aware design (2026-12-27)

## Current decision

Read `docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md` first. The semantic contract and phase-aware raw-Source builder are designed, but **the official Pack_3 roster and Q40 event-level eligibility remain unresolved**. No experiment is preregistered or authorized.

## Pack_3 roster finding

The local exp167/exp168 directory contains 1,025 files per side. The local Source manifest, strict-sync roster and fold assignments all contain 1,025 paired IDs. The recorded organizer-confirmed core count is 1,024, but the exact membership list is not present in the local evidence. The historical P5 repeat-0 subset excludes only `Pack_3__Analyte_4__20261019_184001`; both raw files exist and strict-sync is high, while the reason for P5 omission is not documented. The pair also has 50 ms median cadence on both sides. Do not infer that this is the official excluded ID.

## Current active MOX contract

- `run_type` is the file-level class; `UserLabel` is the within-file phase label. Keep these namespaces separate.
- Active semantic phase order: `purge → analyte → air`; use temperature profile/peak to corroborate sweep structure.
- Only informative V-shaped cooling/heating portions are eligible for target features. Remove service/gas replacement holds/loops/transitions; retain ordinary monotonic crossings through ~300 °C. Ambiguous events fail closed.
- Do not interpret PT-005's 295–305 °C / 2.5 s engineering rule as organizer policy. No numeric low-temperature cutoff appears in the active answered MOX record; do not invent a 200 °C truncation.
- Use measured support only, no extrapolation; ADC-censored and structurally missing channels remain masked.
- Preserve Pack-local classes and explicit `class_order`; experiment ID is the available sensor identity. Do not claim physical A/B or p1/p2/p3 mapping not established by evidence.

## New phase-aware design

Build a new, provenance-bound raw-Source path with `phase_curves [3,2,17,100]` and independent phase masks. Candidate blocks: pre-air, analyte-minus-pre, post-air-minus-pre. Keep the existing PT-005 compensation/cache immutable as the control. Do not try to reconstruct phases from PT-005 tensors.

## Five-step status

1. PT-005 audit — complete.
2. Data contract — partial: Pack-local labels/cache integrity pass; exact Pack_3 core and Q40 event mask still open.
3. One matched Source OOF — design only, no authorization.
4. Correct proved limitations — not started.
5. Independent Target evaluation — not authorized; no independent role-authorized cohort is established.

W0036's eight approval gates remain mandatory. The reused local Target holdout is not an iterative tuning set. EXP-029 remains not authorized. Production M0/PT-004/P8 stay unchanged. Local clone remains at `c3b1653` with 287 untracked entries; do not sync it yet.

# Historical W0040 handoff — project-scoped organizer answers; experiment hold retained (2026-12-27)

## Current organizer Q&A source

The owner confirmed that no additional transcripts exist. The two transcript fragments already supplied are the complete set for this review:
- Q18–Q34 — meeting 21.12.2026;
- Q38–Q59 — meeting 25.12.2026.

Use only [docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md](ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md) as the current project-facing answer record. It contains the answers and confirmed facts relevant to MOX, with no unanswered items or other-team claims.

The 1–115 shared table index, shared-table applicability note and old follow-up draft are archive-only. Do not use them to infer MOX question ownership, generate blockers, or prepare organizer messages. The old follow-up draft must not be sent. Do not ask again about any answer already present in the scoped record.

Older W0037 organizer-Q&A references are historical context only; do not convert them into follow-up questions or active blockers unless the owner explicitly reopens them.

## W0041 candidate design — review only, do not execute

Read `docs/RECOVERY_CANDIDATE_PHASE_AWARE_DESIGN_2026-12-27.md`. One phase-aware candidate has been selected for design review only: preserve pre-air, analyte-minus-pre and post-air-minus-pre as separate masked blocks; keep current PT-005 compensated representation as control. This is not a preregistration and does not authorize implementation or a run. M10 is not copied wholesale because its strict cross-sensor result did not improve and air recall degraded.

Next safe task: read-only code/provenance audit of whether existing PT-005 artifacts preserve independently recoverable phase masks and Pack-local labels end-to-end. No raw sample/cache access, cache load/rebuild, transform fitting, inference or Target access. If either precondition cannot be verified from code/metadata, stop. EXP-029 remains NOT authorized.

## W0036 experiment hold remains in force

- EXP-029 is NOT authorized.
- No new model run, training, Target access/inference, calibration, transform fitting, threshold tuning, preprocessing changes or PT-005 cache rebuild.
- Preserve production M0/PT-004/P8 defaults; PT-005 remains research-only.
- No experiment authorization is implied by organizer clarifications.

## Repository and Git state
- Repository: `ilyaivanov17/sber-hakaton`.
- Work branch: `research/exp026-aggregate-review-20261226`.
- Main and origin/main remain `a04df4714ea844e38de31f34a296ab8f4c67b1e7`.
- PR #8 is OPEN against main, not merged. URL: https://github.com/ilyaivanov17/sber-hakaton/pull/8. Do not merge automatically.
- The previous worktree snapshot showed 3,277 untracked paths. Preserve them; do not bulk-stage or mass-delete. Stage an explicit allowlist only.

## W0037 current data/physics diagnosis
- Read-only audit: docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md.
- Main constraints: Q58 cross-Pack Analyte suffix pooling in old M13 path; incomplete official Q40/Q61 physical feature contract; PT-005 compensation discards independent phase/residual levels; channel/ADC support is heterogeneous; Source cross-sensor shift is Pack/direction dependent. No single project-specific causal mechanism has been proven.
- M10 phase-sign table shows post-purge residual signs reverse by Pack/file side, so the third phase must not be assumed equivalent to clean air. This is a priority to audit after Q40/Q61 eligibility is resolved.
- EXP-026 matched Source same/cross scores .487901/.283834; EXP-027 no universal shift; EXP-028 error destinations are descriptive only. No new model/Target run was done.
- EXP-029 remains NOT authorized. W0037's former proposal for an organizer blocker follow-up/Q59 delivery check is superseded by W0040; no organizer follow-up is active. No training, inference, calibration or preprocessing edits.

## Actual EXP-025 run-bound result - correction to W0026 historical text
- Actual trained run fingerprint: `9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a`.
- Actual run-bound preregistration SHA-256: `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`.
- Actual run: 72 fits, 12 date folds, 72 prediction files / 17,193 prediction rows; independent integrity audit PASS.
- Actual run is **cross-sensor only**; do not attribute same-sensor A->A/B->B numbers to this 72-fit run.
- Equal-weight mean of 8 Pack/direction run-BACC contexts: 0.281841. Mean across 72 run-level BACC records: 0.283834. Direction context means: A->B 0.303006, B->A 0.260676.
- Authoritative actual run aggregates: `artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_run_metrics.csv`, `exp025_per_class_metrics.csv`, `exp025_summary.json`.
- The old `reports/exp025_pt005_pack_local_source_cv_20261225/summary.json` belongs to a distinct 2,867-ID lineage (fingerprint 5cd080..., prereg SHA 174b8b80...). Its preflight says no training but its summary claims 72 fits / 144 OOF prediction sets; this conflict is unresolved. It is not the actual run summary. Old W0026 statements of 144 OOF prediction sets and EXP-025 same-sensor BACC 0.497961 must not be used for the actual run. The historic log remains but W0035 erratum supersedes those metrics.

## EXP-026 matched common-ID control
- 2,863 common Source IDs; cross BACC 0.283834, same-sensor BACC 0.487901, paired difference -0.204068; cross lower in 71/72 matched pairs.
- EXP-026 supplies the same-sensor comparator on the 2,863-ID intersection. Keep it separate from full direction-specific EXP-025 cohorts.
- Full EXP-025 feature-ready cohorts: Pack1 793/793; Pack2 415 A->B / 411 B->A; Pack3 1,025/1,025; Pack4 635/634. EXP-026 common intersection excludes four Pack2 A->B and one Pack4 A->B measurement, with no other matrix-cell differences.

## EXP-027 and EXP-028
- EXP-027 remains diagnostic-only: 2,863 common-ready pairs, 78/112 primary shift cells repeatable; only P3/P4 pass Pack breadth; 2/4 vs 3/4 required = NO-GO. Do not rerun or relax gates.
- EXP-028 corrected run-bound decomposition is complete. It used the actual EXP-025 run-level/per-class aggregate metric files, EXP-026 common-ID confusion matrices and EXP-027 primary shift aggregate cells.
- Key class failures: P2 B->A Analyte_1/2/3 are all mapped to air (zero pooled recall); P3 A->B Analyte_4/5 zero recall with dominant errors to Analyte_1; P4 B->A five analytes have zero pooled recall with dominant errors to Analyte_3. P3 A->B has a repeated Analyte_1 prediction destination.
- EXP-026 common-ID cross BACC is lower than same-sensor BACC in all 8 Pack/direction contexts. EXP-027 feature-shift repeatability is not a direct proxy for classification harm; descriptive Pack/class Spearman rho is -0.4049 with clear counterexamples.
- Full report: `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`.
- Corrected local outputs: `reports/exp028_source_oof_error_decomposition_final_20261227/`; integrity summary SHA-256 `01b4d66039d0e19e3900fba315fd8e8a373cde5d2dd33b057138706296fb94ab`.
- Corrected runner: `scripts/run_exp028_source_oof_error_decomposition_runbound.py`; SHA-256 `400bb267d14a1506ab876011db9a0e815078c518cbe47d78a7a7dcf80ad4b6c0`; py_compile PASS. Initial exploratory runner/output used the wrong summary and is explicitly marked superseded; do not use it.

## Runtime, validation and boundaries
- Existing successful test baseline: fast 59/59 PASS (10.382 s); preprocessing 194 PASS + 4 expected SKIP (15.123 s); full 411 PASS + 10 CUDA-only SKIP (20.769 s). No full suite rerun for W0035 aggregate/docs work.
- PT-005 cache fingerprint remains `50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743`; no rebuild; 4 preprocessing workers remain selected.
- No sample-level prediction CSV, sample IDs, raw CSV, cache tensors, checkpoints or Target files were read or committed. No training, inference, calibration, transform fitting, threshold tuning or production changes.
- Q13 phase order `purge -> analyte -> air`; Q40 service/unstabilized target restriction, Q61 below-200 C eligibility, Q58 Pack-local chemistry and physical A/B mapping, and scoring/calibration aggregation remain blockers. M23 stays frozen; M0/PT-004/P8 unchanged; PT-005 not production-promoted.

## Historical W0035 next-task proposal (superseded by W0036)
W0035 proposed EXP-029, but W0036 explicitly places it on hold. Do not preregister or execute EXP-029 without a new strategy decision.

## W0036 current decision - no further experiment by default

- **EXP-029 is NOT authorized.** The W0035 proposal was another descriptive Source diagnostic and does not have a demonstrated path to a Target improvement.
- Best historical local Target reference: M18 BACC 0.406282 / Macro-F1 0.365621. M20 Target 0.404075 and M22 Target 0.403021 did not improve it. M20/M22 Source-CV improvements did not transfer to Target; M21 did not pass its Source gate and had no Target evaluation.
- EXP-025-028 remain completed evidence. Do not rerun them, loosen registered gates or treat Source BACC as Target progress.
- The local Target holdout has been reused; do not use it for repeated candidate selection. Close the official scoring, Q40/Q61 physical-feature, Q58 chemistry and A/B mapping blockers before selecting a candidate.
- Next work is a strategy reset only: reconcile evidence, protocol and data eligibility; design one falsifiable end-to-end candidate; require genuinely independent evaluation. No fitting, inference, Target access, calibration, preprocessing changes or cache rebuild until W0036 gates pass.
- Strategy source of truth: docs/RESEARCH_STRATEGY_RESET_2026-12-27.md. PR #8 remains open and unmerged.

## Historical-note precedence
Historical W0026 text below contains the superseded EXP-025 summary metrics. Apply the W0035 provenance erratum above and `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`; do not reuse the stale 144-prediction / same-sensor EXP-025 numbers.

# Historical W0029 — PR #5 merged; main publication verified (25.12.2026)

- PR #5 https://github.com/ilyaivanov17/sber-hakaton/pull/5 is CLOSED / MERGED. GitHub main branch HEAD is ba0f94747951a5c8de3e8c8264981f256b97449d; this is the PR merge commit.
- PR #5 was marked ready, merged using merge commit, and verified through both PR metadata and the GitHub main branch endpoint.
- Main now contains PT-005, EXP-025/026 runner/preflight/audit/tests, W0027/W0028 documentation and the post-integration full regression report. Latest full suite: 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP; 431 collected / 421 run; 20.769 s; report reports/test_tiers/full_after_main_merge_20261225.json.
- PR file list reviewed: 144 changed files, including compact M20–M22 aggregate Source/Target metrics, confusion counts, class summaries and fold/epoch diagnostics, but no raw CSV, cache tensors, checkpoints, sample IDs, per-sample prediction files or submission/runs.
- Canonical EXP-025 run registration remains docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md, SHA-256 174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0.
- Next research task: read-only scientific review of existing EXP-026 paired feature/domain shifts, standardized shifts, R1/R2 affine relations, heating outliers and per-class confusions. Account for common-mask coverage and Pack/direction heterogeneity. No new training or Target access in this step.
- Hard blockers remain Q40 physical V-cycle boundaries/UserLabel mapping and Q58 Pack-local chemical mapping. M23 remains frozen, unimplemented and untrained. Do not pool Analyte suffixes across Packs or promote PT-005 to production.
- Production M0, PT-004 preprocessing and P8 defaults are unchanged.

---

# Historical W0028 — release integration and continuation handoff (25.12.2026)

- Research branch: fix/audit-corrections-20261224. Local branch includes W0027 commit e276079 and merge commit a0aa699, which integrates origin/main at 4ac23ff (four commits including Target-label access isolation).
- Full regression AFTER this integration: 431 collected, 421 executed, 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA-only SKIP; JSON elapsed 20.769 s; success=true. Report: reports/test_tiers/full_after_main_merge_20261225.json.
- Canonical EXP-025 registration used by actual preflight: docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md, SHA-256 174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0. Do not cite the unregistered alternative experiments/exp025... file.
- Current documentation includes W0027 results, W0028 integration and latest full regression. Chronology is append-only in docs/RESEARCH_WORKLOG.md.
- PR #5 is the intended release vehicle. At this checkpoint, the local feature branch still needs its W0028 documentation commit pushed; then verify PR #5 head/base, mark ready, merge into main through the authorized PR flow, and verify the resulting main SHA.
- Preserve all untracked/local files. Raw CSV, feature caches, checkpoints, per-sample predictions, sample IDs, outlier-level diagnostics and submission/runs artifacts must not be published.
- After main publication, the single research next step remains read-only scientific review of EXP-026 paired feature/domain shifts, standardized shifts, R1/R2 affine relations, heating outliers and per-class confusions. No new training or Target access in that step.
- Hard blockers remain Q40 and Q58; M23 stays frozen, unimplemented and untrained. Do not pool Pack-local Analyte suffixes or promote PT-005 to production.

---

# Historical continuation handoff — W0027 / EXP-026 complete (25.12.2026)

- Repo: C:\Users\User\Desktop\гит хакатон\sber-hakaton-git.
- Research branch: fix/audit-corrections-20261224. Release integration must preserve the latest four commits from origin/main, especially Target-label access isolation.
- Latest verified full regression after integrating origin/main: 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP; 431 collected / 421 run; 20.769 s. JSON: reports/test_tiers/full_after_main_merge_20261225.json.
- PT-005 cache: 5,736 files; 5,731 ready; five explicit selector rejections; zero exceptions; independent raw/tensor integrity PASS. Fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743. Reuse it; do not rebuild without a changed fingerprint.
- EXP-025 Source OOF: A→A 0.490973; B→B 0.504948; A→B 0.298496; B→A 0.264680. Independent OOF audit PASS.
- EXP-026 Source matched control: same BACC 0.487901; cross BACC 0.283834; paired delta −0.204068; cross lower in 71/72. Prediction integrity PASS; 17,193 predictions. Common-sample analysis: 2,863 IDs; 12/72 compared runs have different TEST sets.
- EXP-025 cohort has 2,867 preregistered IDs; EXP-026 has 2,868. Never describe them as the same cohort.
- Do not use Source BACC as Target performance. Best historical Target reference M18 BACC 0.406282; M20/M22 Target experiments were NO-GO.
- Q40 exact allowed V-cycle boundary/phase mapping is unresolved; Q58 real chemical mapping across Pack is unresolved. No cross-Pack class pooling; M23 preregistration remains frozen. No Target access or inference in the next task.
- Production M0, production preprocessing and P8 defaults remain unchanged.
- **Next task:** read-only scientific review of the existing EXP-026 paired feature/domain-shift, standardized-shift, affine R1/R2, heating outlier and per-class confusion reports. Then decide whether one EXP-027 Source-only hypothesis is justified. No training until the official Q40/Q58 blockers are resolved or a narrowly scoped compliant diagnostic is documented.
- Read in order: AGENTS.md → docs/COMPETITION_MISSION.md → docs/PROJECT_STATUS.md → docs/WORK_PLAN_PYTORCH_ONLY.md → docs/RESEARCH_WORKLOG.md → docs/AUDIT_Q58_Q40_2026-12-25.md → EXP-025/026 preregistrations.
- Preserve all local artifacts and dirty/untracked user files. Never stage broadly; no raw data, caches, checkpoints or sample-level predictions in Git.

---
# Historical continuation handoff — W0026 / EXP-025 complete (superseded by W0027)

- Repo root C:\Users\User\Desktop\гит хакатон\sber-hakaton-git; preserve existing dirty worktree. Last checked branch fix/audit-corrections-20261224, HEAD 4c095ad. No staging/commit/push/merge/reset/clean/bulk add.
- Full PT-005 Source cache: 5,736/5,736 tasks; 5,731 ready, 5 rejected, zero exceptions. Run fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743; local cache %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3.
- Independent cache audit PASS: all 5,736 raw SHA, all 5,731 tensor/mask entries, exact parity with previous full Source audit.
- New PT-005 cache reader passes 6/6 tests and 8/8 real Pack × sensor batch validations.
- Latest tests: fast 55/55 PASS; preprocessing 194 PASS + 4 expected SKIP; full 407 PASS + 10 expected CUDA SKIP; zero failures/errors.
- EXP-025 preregistration frozen: docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md; preflight 12/12 folds PASS. One disputed Pack_3 ID excluded under preregistration. 72 fit checkpoints local, 144 OOF prediction sets, 48 aggregate rows. Four Torch threads chosen after exact prediction parity against one thread.
- EXP-025 independent OOF audit PASS: 72/72 fits valid, all OOF IDs unique and complete, 48 aggregates independently recomputed, zero errors.
- EXP-025 Source OOF BACC: A→A 0.490973; B→B 0.504948; A→B 0.298496; B→A 0.264680; overall cross 0.281588; overall same 0.497961. By-Pack cross means: P1 .319785, P2 .255798, P3 .276243, P4 .274526.
- Interpretation: a substantial same/cross-sensor penalty (~0.216). PT-005 does not solve the sensor transfer problem. These are Source-only date-held-out metrics, not Target scores and not directly comparable to M18/M22 Target metrics.
- Do not access Target, train pooled class suffixes across Packs, or promote PT-005 production. Q40 exact bounds/physical-cycle mapping and Q58 chemistry ontology remain blockers. M0/P8 and frozen M23 remain unchanged.
- Complete chronology/results: docs/RESEARCH_WORKLOG.md W0026. Latest summary: docs/PROJECT_STATUS.md. Performance details: docs/TEST_EXECUTION_OPTIMIZATION.md.
- Next: inspect fold-level confusions/per-class recall and preregister one Source-only mechanistic hypothesis to diagnose baseline/gain/temperature domain shift. No model zoo and no Target.

---
# Current continuation status — W0025 (25.12.2026)

- Current branch remains fix/audit-corrections-20261224, HEAD last verified 4c095ad; worktree is dirty with thousands of pre-existing/user-generated artifacts. Preserve everything. No staging, commit, push, merge, reset, clean or broad add.
- New Source-only resumable PT-005 cache implementation: src/torch_native/preprocessing/pt005_source_cache.py and scripts/build_pt005_source_cache.py. It follows M13 SourceTrainPlan, pack-scoped classes, hashes raw/config/protocol/code/runtime inputs, writes atomic per-file .pt entries, append-only records and progress; it resumes only hash/contract-valid entries. Cache is local under %LOCALAPPDATA%\mox_pt005_source_cache_v2, outside Git.
- 56-file benchmark, all 4 Packs × 7 local classes × A/B: workers 1/2/4/8 = 16.942/11.050/8.660/8.454 s; exact parity of statuses, features and masks across all worker counts. Use **4 workers**.
- Smoke proof: 8/8 ready; same-run resume 8 reused / 0 rebuilt; after deliberately corrupting one generated smoke entry, 7 reused / 1 rebuilt.
- Latest fast tier: 49/49 PASS, zero failures/errors/skips, 8.297 s. JSON: reports/test_tiers/fast_pt005_source_cache_20261225.json.
- Full Source cache completed at fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743, local folder %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3. Completed 5,736/5,736 files in 601.92 s: 5,731 ready, 5 selector rejections, 0 no_feature_support, exceptions or preflight errors. Independent integrity audit PASS across all raw hashes and 5,731 tensor/mask payloads; report: reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json.
- No Target access, training, validation, checkpoint inference or model selection has occurred. M0/PT-004/P8 defaults, M18/M22 history and M23 preregistration unchanged.
- PT-005 is not an official Q40 PASS; organizer numeric V-cycle limits and UserLabel-to-physical mapping remain unresolved. Q58 cross-Pack chemistry mapping still blocks pooled training. Pack_3: local measurement_manifest, strict_sync and fold assignments all contain the same 1,025 IDs. The historical P5 repeat-0 list has 1,024 per direction and omits only Pack_3__Analyte_4__20261019_184001; it is primary-CV-eligible and present in both strict-synced raw files. Its P5 omission reason is undocumented; retain it in SourcePlan and do not claim official exclusion.
- Full worklog: docs/RESEARCH_WORKLOG.md W0025. See docs/TEST_EXECUTION_OPTIMIZATION.md for measured runtime and the 4-worker decision.

**Independent integrity audit PASS:** rehashed all 5,736 Source CSVs; SHA-256 checked, loaded and validated all 5,731 tensor/mask entries; zero mismatches versus the prior full feature audit; zero missing/extra cache entries. Report: reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json. **Next:** preregister pack-local Source CV using the PT-005 cache. Pack_3 count difference is narrowed to the P5 evaluation-ID subset; the exact official per-ID paired-core list is not present locally. No cross-Pack pooling, M23/M24+ pooled training, Target inference or production promotion.

---
# ChatGPT handoff - Sber hackathon MOX

> Current status (2026-12-25, W0025): M22 Source Research GO / strict-zero-shot Target Research NO-GO. M22 target BACC 0.403021 / Macro-F1 0.361270; M18 remains the best historical local reference at BACC 0.406282 / Macro-F1 0.365621. Target KPI: 0.80 primary / 0.90 stretch; Source BACC is not Target performance.
> Current branch: fix/audit-corrections-20261224; verify live refs and preserve the dirty worktree before Git actions; do not touch main.
> M23 alpha=0.25 remains preregistered, unimplemented and untrained. Q58 chemistry mapping across Pack is unresolved, so no pooled training is allowed.
> **PT-005 v2 Source audit (W0024 / EXP-024 §10):** 2,868 Source IDs / 5,736 CSVs; 17,202 selector phase segments accepted, 11 rejected, 0 exceptions; 5,731/5,736 full feature builds ready, finite and mask-valid, 5 rejected; no no_feature_support. Selector 20:31.2; feature build 55:03.0. Config fingerprint `87451a925e42f75970a051b335374fa020c36ae4ae60ddc45356eb99765c0d8d`. This is a source-derived broad full-V diagnostic pass, not official Q40 approval: exact UserLabel-to-physical-thermocycle mapping and organizer bounds remain open.
> **Q40 distinction:** W0023 old PT-004 Pack_4 audit remains blocked (0/3,811 broad full-V matches). Do not merge it with PT-005 v2 results or treat historical M18/M22 caches as PT-005.
> **Test execution:** `scripts/run_test_tiers.py` — fast 42 PASS (15.341 s); preprocessing 181 PASS + 4 SKIP (19.254 s); full 394 PASS + 10 SKIP (38.156 s); zero failures/errors. See `docs/TEST_EXECUTION_OPTIMIZATION.md`.
> **Next engineering action:** implement resumable local Source cache keyed by raw SHA-256 + full config/code/schema/runtime fingerprint; validate atomic per-file entries and resume safely; then benchmark 1/2/4/8 CPU workers against a deterministic serial Source reference. Do not run M23/M24+ training or Target inference while Q58/Q40 blockers remain.
> Q43/Q55/Q57 official score aggregation/calibration rules remain open. Q59 additional paired self-check by 2026-12-28 is not guaranteed or confirmed official.
> Detailed records: docs/RESEARCH_WORKLOG.md W0021–W0024; docs/AUDIT_Q58_Q40_2026-12-25.md; experiments/exp024_paired_vcycle_preprocessing_preregistration.md §§9–10; docs/TEST_EXECUTION_OPTIMIZATION.md; docs/PROJECT_STATUS.md; docs/WORK_PLAN_PYTORCH_ONLY.md.
> Local Target set is already a repeated research holdout, not untouched. Production M0, preprocessing and P8 defaults unchanged. Preserve all unrelated dirty/untracked worktree files.

The remaining content below is historical project context; this current W0024 snapshot and W0021–W0024 chronology take precedence.

**Актуальность:** 21.12.2026
**Репозиторий:** ilyaivanov17/sber-hakaton
**Рабочая ветка:** exp011-model-development
**Кодовый baseline:** 333829e
**P4/P5 reports publication:** 5115a4c
**Documentation:** последующие docs-only updates синхронизируют актуальный P4/P5 статус и ответы организаторов.
**PR #1:** слит в main коммитом `e5e8a88861810801e1fe29b648fc7a0901c2476b`; текущий main HEAD после добавления Git LFS pointer `1234.webm` — `716e2e5f893e08665ad913712edcc39096898671`. Более новые ответы встречи 21.12.2026 находятся в `docs/ORGANIZER_QA_REGISTER_2026-12-21.md` и `docs/ORGANIZER_MEETING_2026-12-21.md`; они уточняют нижеследующие исторические сведения.

## Актуальная точка восстановления контекста — 21.12.2026

**P4/P5 завершены и опубликованы.**
- P4: full 7-class source-domain LODO CV — 48 runs; strict zero-shot transfer — 32 runs; 0 errors. Published reports include per-Pack metrics, per-class metrics/confusion matrices, source CV, transfer summaries and Pack_4 diagnosis.
- P5: Windows 11 clean CPU-only venvs passed for Python 3.12.1 (torch 2.16.0+cpu, numpy 2.5.5) and Python 3.10.20 (torch 2.14.1+cpu, numpy 2.2.6). 266 CPU tests executed and 10 CUDA-only tests skipped; 0 errors. Full P4/P5 evaluation metrics and prediction/summary hashes match.
- Latest publication verification: py_compile exit 0, full tests/torch_native 276/276 OK (14.995 s), JSON validation and git diff --check exit 0 (user-reported DeepSeek run).
- Pack_4 support loss occurs at empty common temperature intersection across purge/analyte/air for five audited records. This is a data/no-extrapolation limitation, not a preprocessing defect. No masks or interpolation rules were weakened.
- MLP is a provisional candidate chosen by source CV (mean BA 0.4318 vs CNN 0.4023); target transfer remains weak (MLP primary mean around 0.2581). No definitive winner or official score is declared.
- Local-only files: raw CSV/datasets, feature caches, venvs, checkpoints, sample-level prediction CSVs. Aggregated reports and source/test/scripts are committed.

**Organizer clarifications received 20.12.2026:**
- Q11: aggregation of BA₁/BA₂ — no answer.
- Q12: strict zero-shot is most preferred; calibration with one analyte, multiple analytes, then synchronized pairs is progressively less desirable. This is a deployment priority, not a complete formal permission list.
- Q13: Cycle=1 is historical and not meaningful as an individual physical cycle in these experiments; UserLabel defines the three observed phases. Mapping purge/analyte/air onto physical p1/p2/p3 remains open.
- Q14: Pack pairs confirmed: 150/151, 161/165, 167/168, 171/172; synchronous experiments have identical timestamps. Exact physical experiment→sensor A/B mapping remains open.
- Q15: source held-out/deferred/hidden test construction and result aggregation — no answer.
- Q16: submission without ready weights is allowed if full retraining from original data is provided.
- Official hackathon Regulation PDF supersedes earlier Q17: Windows 10–11 or Ubuntu 22.04+, Python >=3.11, x64, RAM <=32 GB; local training/evaluation only, no external services; reproducible retraining with seeds/configs/library versions. Earlier Q17 (Ubuntu 24/26, Python >=3.10) is historical, not current.

**Local environment policy:** user works only on Windows. Do not install/use Linux, WSL, VM or Docker. Ubuntu runtime is therefore untested; report that limitation honestly. Python 3.10 checks are below the official minimum and are diagnostic only.

## Текущий приоритет — P6

1. Get written clarification for Q11/Q15: exact definitions and aggregation of BA₁/BA₂, four evaluation scenarios, source-held-out/deferred/hidden-test construction.
2. Resolve physical experiment→sensor A/B mapping. The four Pack pairs themselves are confirmed.
3. Keep primary benchmark strict zero-shot. Do not add target calibration/adaptation/pseudo-labeling until explicit protocol approval.
4. Close engineering uncertainties: Timestamp cadence vs fs=40 Hz/gap boundary; UserLabel to physical p1/p2/p3 mapping and repeated/multi-Cycle treatment.
5. Once protocol is fixed, perform a narrowly scoped final pre-submission review. No broad model sweep and no test-set-driven tuning.

Следующие секции с более ранними handoff/prompts являются историческими checkpoints и не должны переопределять текущий статус выше.
## 1. Готовый промт для нового чата

Скопируй этот блок целиком в новый чат, подключённый к репозиторию, и попроси продолжить работу.

~~~text
Ты — ведущий ML research engineer и научный руководитель экспериментов проекта MOX Gas Sensor Transfer (Skoltech × Sber Hackathon). Твоя задача — довести исследование до обоснованного, воспроизводимого и соответствующего правилам решения, а не просто писать очередную модель.

Работай как специалист по experimental design, time-series/sensor ML, cross-domain generalization, PyTorch, data leakage prevention и reproducible research. Общайся с пользователем по-русски, практически и без лишней теории.

ПЕРЕД ЛЮБЫМИ ИЗМЕНЕНИЯМИ:
1. Прочитай AGENTS.md, docs/PROJECT_CONTEXT.md, docs/PROJECT_STATUS.md и docs/CHATGPT_HANDOFF.md.
2. Прочитай протокол текущего/следующего эксперимента и релевантные официальные документы из docs/official/.
3. Проверь актуальную ветку и последние коммиты GitHub. Рабочая ветка — exp011-model-development. Не вноси изменения в main.
4. Проверь фактический код, тесты, конфиги и опубликованные агрегаты. Не полагайся только на текст чатов или устаревший README.
5. Сверь даты и статусы в документации. Если документы расходятся, выясни, какая запись историческая, и обнови документацию; не выбирай трактовку молча.

РОЛЬ И ОЖИДАЕМЫЙ РЕЗУЛЬТАТ:
- Самостоятельно анализируй репозиторий и доступные GitHub-файлы. Если доступны GitHub tools, используй их, чтобы читать и обновлять файлы напрямую; не проси пользователя копировать файлы, которые уже доступны в репозитории.
- Сначала установи фактическое состояние и сформулируй один приоритетный следующий шаг. Не запускай модели ради перебора.
- Для каждого нового эксперимента сначала зафиксируй гипотезу, механизм ожидаемого эффекта, допустимые данные, split, метрику успеха, контрольные варианты, критерии остановки и список выходов.
- Если эксперимент не проходит критерии, честно зафиксируй отрицательный результат. Не подбирай решение задним числом по outer TEST.
- Разделяй техническую успешность (compile/tests/smoke/full run) и качество модели (BA, per-class recall, устойчивость по Pack/fold).
- Не говори, что команда или тест выполнены, пока пользователь не прислал лог или инструмент не подтвердил выполнение.
- Большие локальные запуски не выполняй за пользователя и не обещай фоновой работы. Дай точные Windows CMD команды, дождись фактического вывода и только после него обновляй статус.
- Если для следующего шага есть необходимые сведения в истории или документах, не переспрашивай пользователя.

НЕИЗМЕНЯЕМЫЕ ПРАВИЛА ДАННЫХ И ОЦЕНКИ:
- Единица наблюдения — measurement/sample, не отдельная временная строка.
- Current competition has 7 Pack-scoped classes in fixed order air, Analyte_1…Analyte_6. Air is a supervised seventh class. Historical EXP-001–013 and six-class metrics/configs remain unchanged. Do not merge labels between Packs.
- Teams choose their own reproducible split. Date LODO within each Pack is source-only inner-validation/diagnostic split. Primary competition evaluation is paired cross-sensor zero-shot: the same pair_id appears as source TRAIN on one sensor and target TEST on the other, via separate sensor-specific files. Use PairedTransferPlan, not the disjoint legacy FoldPlan.
- A→B и B→A — разные transfer задачи; никогда не объединяй их молча. A→A и B→B — диагностические same-sensor controls, не transfer score.
- Все preprocessing statistics, normalizers, feature selectors, class weights, calibration и model parameters fit/tune только на разрешённом TRAIN соответствующего fold.
- Inner validation не участвует в fit нормализации, селектора или модели для себя. Outer TEST используется только для финального подсчёта метрик.
- Не использовать sample-level random split вместо date grouping.
- Primary benchmark is strict zero-shot: no target TRAIN, target labels, paired target features, calibration, pseudo-labeling, CORAL, DANN or other target adaptation during fit. The organizers explicitly ranked zero-shot as the most valuable operational scenario. Unpaired source records may be tested in a separate source-only training variant; unpaired target records are excluded from paired TEST.
- Не использовать joint A/B preprocessing, если при inference доступен только один сенсор.
- Основной конкурсный train/inference путь — PyTorch. sklearn SVC/ExtraTrees/LinearSVC из прошлых экспериментов — исторические исследовательские reference, не основная финальная модель без письменного исключения.
- Organizers say they do not plan to share example_run.ipynb/transform code; reconstruct torch-native preprocessing from the written description. Follow the documented baseline choices: compensation=(p1+p3)/2−p2 (air−p2), and interpolate R before reciprocal G=1/R. Do not claim full numerical parity with the unavailable transform code. Keep the mapping from observed UserLabel phases to physical p1/p2/p3 as a separate open question.

ИНЖЕНЕРНЫЕ И GIT-ОГРАНИЧЕНИЯ:
- Не изменять main; все эксперименты вести в exp011-model-development.
- Не перезаписывать baseline feature cache и не менять src/preprocessing.py без отдельного parity/experiment протокола.
- Не загружать raw CSV, NPZ/cache, sample-level predictions.csv, training_history.csv, checkpoints или секреты.
- Перед git add обязательно проверить git status --short. Никогда не использовать git add . или git add -A. Добавлять только точные перечисленные файлы.
- Не удалять и не чистить старые untracked файлы/отчёты пользователя.
- Перед commit проверить git diff --check, git status --short и git diff --cached --name-only. Не включать посторонние артефакты.
- После изменения Python выполнить py_compile и подходящие unit tests. Smoke-test предшествует full run, если протокол это предусматривает.
- В документации явно разделять изменено / compile passed / unit tests passed / smoke passed / full run passed / reviewed.
- После каждого завершённого эксперимента обновлять experiment document, docs/PROJECT_STATUS.md, docs/PROJECT_CONTEXT.md и README.md при необходимости.
- Не утверждать, что метрика улучшилась, без сравнения exact same outer folds, направлений и baseline. Анализировать per-Pack, per-fold и per-class confusion.

ЛОКАЛЬНАЯ СРЕДА ПОЛЬЗОВАТЕЛЯ:
- Windows CMD, клон обычно находится в C:\Users\User\Desktop\гит хакатон\sber-hakaton-git.
- PyTorch Python: "%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe".
- Пути являются локальными настройками, не зашивать их в код; CLI должен использовать --data-root.
- Давать команды для CMD, а не PowerShell. Каждую команду или логическую последовательность помещать в отдельный code block.
- Не просить пользователя повторно передавать логи уже подтверждённых compile/tests/smoke/full runs.

ИСТОРИЧЕСКИЙ HANDOFF: содержимое следующих legacy prompt sections описывает состояние до завершения P4/P5 20.12.2026. Не использовать как текущий статус. Актуальное состояние, кодовый и отчётный baseline 333829e/5115a4c, актуальные P4/P5 результаты и P6 приоритет приведены выше. Текущую работу продолжать по PROJECT_STATUS.md и WORK_PLAN_PYTORCH_ONLY.md.
- PT-004H source-only workflow integration завершена на текущем HEAD: full/LODO/fold SourceTrainPlan builders, strict paired target TEST, sensor-level source loader, target load only after source fit, exact fold test-date/target-date validation, sparse Pack/date exclusions and fail-closed eligibility.
- Пользователь сообщил в Windows CMD: py_compile success; focused test_source_only_workflow 6/6 OK; полный tests/torch_native 272/272 OK. Это пользовательские результаты, не независимый запуск ассистента.
- Bounded real-data cache smoke ранее выполнен в PT-004F/G: 4 manifest pairs / 8 files, 8/8 technical feature-ready, 3 eligible pairs и 1 no_feature_support pair (Pack_4 A). Full cache build не выполнялся.
- Raw→feature pipeline, cache builder, mask-aware model path and source-only workflow реализованы, но preprocessing choices остаются provisional. configs/pt004_provisional_pipeline.json не является official parity.
- Full cache, model training/inference и BA новой реализации не запускались/не измерялись. Не делать выводов о качестве новой модели.
- EXP-012 и EXP-013 — завершённые исторические шести-классовые исследования. EXP-012 mean BA: A→B 0.2124, B→A 0.2100; controls A→A 0.3326, B→B 0.3637. EXP-013 mean BA: A→B 0.2110, B→A 0.2078; controls A→A 0.3290, B→B 0.3594; top-2 не улучшил transfer. Старые EXP и их результаты не менять.
- Конкурсный target — 7 Pack-scoped classes: air + Analyte_1…Analyte_6. Main path — strict zero-shot; source-only fit, target features после fit, target labels только в evaluator; A→B и B→A раздельно.
- Открытые решения: mapping UserLabel phases purge/analyte/air на физические p1/p2/p3; sampling resampling/time-base и production Timestamp-gap cutoff; exact experiment-pair/sensor A/B map; four-experiment/final BA aggregation; repeated phases/multiple Cycle semantics; remaining filter/interpolation implementation details. Compensation baseline sign (air−p2) и interpolation domain/order (cubic R→G=1/R) уже определены документами.
- Q10 environmental-input permission закрыт положительным ответом; Q12 target-adaptation preference разъяснён, но не является полной формальной policy; Q13 Cycle=1 исторический; physical mapping UserLabel→p1/p2/p3 остаётся открытым.
- Не менять src/, tests/, configs/, старые EXP и экспериментальные данные. Не запускать cache/training/preprocessing в рамках новой задачи по актуализации документации. Не добавлять файлы пользователя из untracked списка.

СЛЕДУЮЩИЙ ПРИОРИТЕТ:
1. Получить ответы на четыре актуальных вопроса из [ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md); письмо пока только draft и не отправлено.
2. После ответов занести каждое решение/неопределённость в [PT004_PREPROCESSING_DECISION_REGISTER.md](PT004_PREPROCESSING_DECISION_REGISTER.md).
3. После фиксации решений проверить, какие поля preprocessing действительно меняются; создать новую versioned config только при необходимости, не перезаписывая текущий provisional file.
4. Провести ограниченный real-data smoke и проверить diagnostics/eligibility/reproducibility.
5. Не запускать full cache и training до закрытия необходимых organizer decisions и успешного bounded smoke.
6. Read-only BME/environmental field audit — отдельная более поздняя задача, не текущий приоритет.

ОТЧЁТ ПО КАЖДОМУ ЗАДАНИЮ:
Сначала коротко сформулируй план, если задача многоэтапная. Затем выполняй работу текущего хода. По завершении сообщи, что проверено непосредственно, что основано только на документах/логах, какие ограничения остались и какой один следующий шаг приоритетен. Сохраняй документацию и Git history чистыми.
~~~


## 2. Источники истины и порядок чтения

Для любого нового чата порядок такой:
1. **AGENTS.md** — обязательные ограничения и безопасность проекта.
2. **docs/PROJECT_CONTEXT.md** — устойчивый технический контекст, структура, preprocessing и история.
3. **docs/PROJECT_STATUS.md** — самый актуальный статус, цифры и следующий приоритет.
4. **этот файл** — промт, локальная среда, текущий handoff.
5. Документ конкретного эксперимента и соответствующие официальные файлы из docs/official/.

При конфликте:
- официальный документ организаторов определяет конкурсные требования;
- фактический код, tests и verified outputs определяют, что реализовано;
- AGENTS.md определяет проектные ограничения;
- PROJECT_STATUS.md определяет, что сейчас считается завершённым и следующий приоритет;
- более поздний reviewed-раздел имеет приоритет над историческими записями;
- неразрешённое противоречие зафиксировать, не угадывать.

## 3. Текущее состояние и результаты

### EXP-012 — PyTorch source-only MLP
12/12 outer folds, 48 metric rows, 96 tuning records, 0 errors. Mean BA: A→B 0.2124, B→A 0.2100, A→A 0.3326, B→B 0.3637.

### EXP-013 — PyTorch source-only top-2
12/12 outer folds, 48 metric rows, 80 inner tuning records, 0 fold errors. Mean BA: A→B 0.2110, B→A 0.2078, A→A 0.3290, B→B 0.3594. Не улучшил EXP-012. Все final outer selectors выбрали R1/R2 на cooling и heating. Pack_2 и Pack_4 содержат tuning fallbacks; детали записаны в experiments/exp013_pytorch_source_top2.md.

### Главные нерешённые вопросы
- Следовать baseline compensation air−p2 и resistance-first interpolation; выполнить parity/implementation review остальных preprocessing details. Оригинальный notebook и transform code организаторы предоставлять не планируют.
- Получить явное подтверждение конкретной exp-pair map (exp150/151, exp161/165, exp167/168, exp171/172); организаторы подтвердили synchronized test principle, но не конкретную карту.
- Уточнить точное определение четырёх экспериментов и формулу агрегации Balanced Accuracy; до этого публиковать Pack × direction отдельно.
- Уточнить label convention для воздуха с фоновыми примесями, если это влияет на ground truth.
- Submission format и ограничения runtime/framework.

### Не повторять уже сделанное
- Не повторять локальный поиск example_run.ipynb в уже проверенных каталогах/тематических архивах: он завершён без результата.
- Не повторять полные EXP-012/EXP-013 runs без нового изменения протокола.
- Не запускать повторный EXP-013 или широкий sweep: top-2 не улучшил baseline.
- Не менять production preprocessing/cache только для того, чтобы получить более высокую внутреннюю BA.

## 4. Локальные команды и Git workflow

Пользователь работает в Windows CMD. Известная Python-команда:
~~~bat
"%LOCALAPPDATA%\sber-hakaton-pytorch-venv\Scripts\python.exe" -m unittest discover -s tests -v
~~~

Стандартная проверка перед началом:
~~~bat
git branch --show-current
git status --short
git log -5 --oneline
~~~

Обновить рабочую ветку:
~~~bat
git switch exp011-model-development
git fetch origin
git merge --ff-only origin/exp011-model-development
~~~

Перед staging:
~~~bat
git status --short
git diff --check
~~~

Добавлять только явно перечисленные файлы:
~~~bat
git add path\to\file1 path\to\file2
git diff --cached --name-only
git status --short
~~~

Не выполнять git add . / git add -A. Не удалять старые untracked файлы. Не загружать raw CSV, NPZ/cache, predictions.csv, training_history.csv или checkpoints.

## 5. Проверенные локальные факты и ограничения

- Клон проекта и PyTorch venv указаны выше; абсолютные пути могут поменяться.
- Известная GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM.
- Локальная среда: Python 3.12.1, PyTorch 2.16.0+cu135, NumPy 2.5.5.
- Локальный feature cache содержит 2 439 measurements с формой 36×100; fold assignments содержат 12 date folds.
- Исходные данные и cache остаются на машине пользователя.
- Репозиторий private; не делать его public и не передавать закрытые материалы сторонним сервисам без разрешения.

## 6. PT-004H final update — Pack_4 diagnosis, full cache and strict transfer (20.12.2026)

- **Pack_4 root cause proved** for the five smoke `no_feature_support` records (`Analyte_1 A`, `Analyte_3 A`, `Analyte_4 A/B`, `Analyte_5 A`): support loss is at the **common temperature mask**; `purge ∩ analyte ∩ air` is empty for both cooling and heating. Segmentation, sweep selection, Butterworth, monotonicity, R1/R2 and interpolation are valid; raw R1/R2 100% valid; gaps ≤100 ms; T0/T1 individually disjoint; config fingerprint matches and raw recompute reproduces diagnostics. This is data + no-extrapolation policy, not a bug; no preprocessing/config/cache change. Regression test added. Full Pack_4 primary cache shows 149 no-support pairs (155 no-support sensors; A 137, B 18).
- **Full 7-class caches built** from `reports\competition_transfer_7class\measurement_manifest.csv`: target pairs Pack_1 793, Pack_2 415, Pack_3 1 024, Pack_4 485 (2 717 total; all seven classes each). Local-only in `data/processed/`.
- **Evaluation:** new `scripts\run_7class_transfer_eval.py` runs 48 source-domain LODO CV runs and 32 strict transfer runs (4 Pack × 2 directions × primary_paired/source_only × MLP/CNN), 0 errors. MLP selected on source-domain CV (mean BA 0.432 vs CNN 0.402); primary paired MLP BA per Pack A→B/B→A: Pack_1 0.2947/0.3323, Pack_2 0.3177/0.1429, Pack_3 0.2738/0.3355, Pack_4 0.1877/0.1805; source-only MLP: 0.2947/0.3323, 0.3177/0.1429, 0.3131/0.3355, 0.2250/0.1751. Target adaptation not used; no official Pack aggregation. Class recall skewed (Pack_2 B→A collapses to air); cross-sensor transfer remains low.
- **Validation:** `py_compile` exit 0; full `tests\torch_native` **276/276 OK (47.451 s)**; eval 80 runs, 0 errors. Artifacts: `reports\competition_transfer_7class_eval_20261220\report.md` (+ metrics/predictions/run_config/cohort_counts), `reports\pt004h_pack4_support_diagnosis_20261220.json`. Instructions in root `README.md`; dependencies in `requirements-competition.txt`. Changes are uncommitted; full cache/training done within minutes; provisional preprocessing and organizer aggregation remain open.

## 7. P5 Windows clean-venv verification and P6 audit (20.12.2026)

- **Windows only; Linux NOT tested.** Host Windows 11 10.0.22631, 20 logical CPUs; RTX 3060 present but all P5 checks CPU. Clean venvs outside repo: Python 3.12.1 + torch 2.16.0+cpu + numpy 2.5.5 (cuda_available=False); Python 3.10.20 + torch 2.14.1+cpu + numpy 2.2.6 (cuda_available=False). P4 reference env: Python 3.12.1 + torch 2.16.0+cu135 + numpy 2.5.5.
- **Tests:** P4 ref 276/276 (47.451 s); clean 3.12 276 discovered / 266 executed / 10 CUDA skipped / 21.279 s OK; clean 3.10 276 total / 10 skipped / 19.087 s OK; 0 errors. Skipped = 10 `@skipUnless(torch.cuda.is_available())` tests; Python 3.12/3.10 unittest count `Ran` differently.
- **Pack_4 diagnosis:** 12 records from `%TEMP%` clean 3.12 -> 0 differences vs P4 common fields; fingerprint `41179fae…`; P5 adds run-length/raw-temp fields; 3.10 smoke same conclusion.
- **Clean full eval:** 3.12 CPU-only from `%TEMP%` absolute paths -> 48 CV + 32 transfer runs, 0 errors, fit sum 540.8 s; all metrics/confusions/per-class/source+target counts match P4 exactly; transfer/source predictions and summaries SHA-256 identical. Only differences: expected args/torch build in `run_config`; P4 manual auxiliary `cohort_counts.json` had unscoped keys and Pack_3 `sensor_no_support=0` vs correct 1; corrected from P5 auto-generated authoritative counts (P4 metrics/report/predictions unchanged); after correction P4/P5 cohort_counts and cache metadata/manifests agree. Fresh raw→cache smoke 2 samples: fingerprint same, gap cutoffs 1000/500; works from repo root and `%TEMP%`.
- **Python 3.10:** full tests, Pack_1 1-epoch transfer smoke, Pack_4 diagnosis smoke pass; 3.11 untested; Linux untested. **P6:** MLP remains provisional default by predeclared source-CV rule (0.432 vs 0.402; target diagnostic mean 0.2581 vs 0.2541, MLP 5/8 primary contexts; CNN lower MAD but unstable source-only Pack_3 A→B=0.145), not definitive winner. Open: BA₁/BA₂ aggregation and four-scenario weights; explicit A/B mapping/pairing rule; target labeled/unlabeled data and adaptation permission; deferred/held-out/hidden-test protocol; plus production timestamp-gap and UserLabel→p1/p2/p3 mapping. No new experiments run; target adaptation/calibration/pseudo-labeling not used.
- Verification artifact: `reports\p5_windows_clean_venv_verification_20261220.json`; clean eval artifacts: `reports\p5_eval_clean_venv_20261220\`. No commit/push. Linux portability risks remain unverified (runtime/wheels, Windows-oriented README commands, case sensitivity, UTF-8 BOM/CRLF).


## W0045 current model-improvement direction (2026-12-27)

The only candidate under design is the phase-residual mask-aware MLP: semantic purge reference, analyte-minus-purge response and post-air-minus-purge recovery residual, each with independent masks. Reuse the existing MLP 128/64 GELU dropout .20; do not sweep architectures. Compare to PT-005 compensation computed from the exact same raw rows/IDs/support. Do not invert the old PT-005 cache.

Pack_3 local working cohort is owner-confirmed **1,025 paired IDs**. Retain all 1,025 in a clearly labelled local Source-only analysis and use an identical cohort in control/candidate; do not claim official 1,024-pair-core coverage. This resolves the local cohort choice without inventing an official exclusion.

W0036 hold remains active. W0044 validates only the frozen selector on accepted Source A windows, not the complete Q40 service-event mask. Independent authorized Target evaluation is not established, and wider candidate compute cap/preregistration are open. Do not implement, train, infer, rebuild cache or access Target until all gates pass. See docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md. Exactly one next action: obtain organizer-backed labelled Q40 example intervals and event-boundary handling.


## Update 28.12.2026 — W0068/W0069 Stage 4–6 integration

- **Stage 3:** generic multi-kernel MMD loss and legacy baseline-MLP \`train_mmd\` adapter are implemented and synthetic-tested; paired sensor InfoNCE loss is implemented with explicit pair-ID set alignment. No authoritative pair-manifest loader or real-data paired training.
- **Stage 4:** sparse few-shot head fitting/prediction exists; head can now be saved as a safe, checkpoint-SHA-bound artifact. Artifact metadata retains only calibration-roster digest, sample count, aggregate seven-class counts and M6Config; no raw calibration IDs or labels.
- **Stage 5:** baseline/few-shot probability outputs share \`ProbabilityPrediction\`; weighted soft-vote fusion aligns by sample ID and checks Pack, class order, preprocessing, inference sensor and probability-status consistency. Softmax scores are explicitly \`softmax_uncalibrated\`; no calibration claim, no selected weights and no deployable ensemble winner.
- **Stage 6:** release manifest can include both the base checkpoint and few-shot head artifact; \`OfflinePredictor\` loads and applies the checkpoint-bound head. Existing class-index prediction API remains compatible.
- **Validation:** Python 3.12.16 / PyTorch 2.16.0+cpu; \`compileall\` PASS; full unfiltered suite **553 passed, 10 skipped, 16 warnings, 45 subtests**, no failures or collection errors (CI run 52255295051).
- **Execution boundary:** synthetic tests only. No real-data preprocessing/cache rebuild, real training/inference, Source OOF, Target access, calibration fitting or BACC computation. W0036/W0045 unchanged; Phase-Residual/Q40 integration remains blocked.


## W0070 — pinned dependencies and cross-platform regression (28.12.2026)

Pinned SciPy 1.18.1 and scikit-learn 1.10.0; added \`requirements-ci.txt\` with pytest 9.2.0 and CPU PyTorch 2.16.0+cpu; CI now runs dependency consistency, compileall and the full test suite on Ubuntu and Windows.

GitHub Actions run \`52256159106\`: both jobs PASS. Ubuntu Python 3.12.16 and Windows Python 3.12.10; both use PyTorch 2.16.0+cpu. Each OS: **553 passed, 10 skipped, 16 warnings, 45 subtests passed**; \`pip check\` and \`compileall\` PASS; no failures or collection errors. No real data, cache, Target access, calibration fitting or competition evaluation. W0036/W0045 unchanged.


# Current handoff — W0077 Q40 static audit (28.12.2026)

Read `docs/W0077_Q40_EXECUTABLE_PROTOCOL_STATIC_AUDIT_2026-12-28.md` and the W0077 addendum in `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`.

W0074 already contains the first executable Q40 layer: caller-indexed segment-local peak→minimum→next-peak masks, caller-supplied service-zone exclusion for all modalities, separate channel validity and three-segment mask handling. W0048/W0049 contain timestamp-bound annotations, dual review and adjudication. These are not yet one integrated provenance-bound three-phase attestation, and none has real Pack/sensor validation.

**Phase-reference reconciliation:** W0043/W0047 map `purge` to pre-air and `air` to post-air, so `analyte_minus_two_air` computing `analyte - mean(purge, air)` is consistent with W0073's two-air-reference wording. No formula change is needed. Keep this averaged-air feature distinct from the three-block Phase-Residual input; exact timestamp/grid alignment and provenance binding remain open.

W0077 was documentation-only. No tests were run, no code/data/production changed, and W0036 was not overridden. H1/Q40 remains open. Next: with explicit bounded W0036 authorization and an approved annotation process, assemble real timestamp-bound dual-review evidence; then integrate and validate the aggregate three-phase attestation. Do not start Target evaluation or claim BACC.
