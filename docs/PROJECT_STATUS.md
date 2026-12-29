## W0092 — Team iteration 1: Source-only diagnostics and first improvement attempts (29.12.2026)

Read `docs/W0092_TEAM_ITERATION_1_2026-12-29.md`. Four-agent audit + Source-only experiments; no Target access; all legacy features Q40_UNVERIFIED.

- Official metric from PDFs: BA1/BA2, `T=100*(BA1+BA2)`; WASS undefined. M24/M25/M26 are cross-sensor Source BA2 proxies only; no BA1 same-sensor run; no official score.
- M24 verified exactly; M22 not promoted. M22 gain = humidity+gate, not class balancing; P3 gain concentrated on 10-16; equal-Pack CI includes 0; P4 PT-004 incomplete (485/635).
- P4 root cause: PT-004 `|dT|>0.2` at 50 ms; threshold 0.05 recovers 137/137; PT-005 recovers 634 pairs, support .110/.109 vs .017/.016.
- M25/E1 P4 PT-005 634+humidity: M22+H **.2479** (A→B .2913/B→A .2045), M13 .2177, M24 PT004 M22 .1826; fixed-30 PT005 M22 **.3120**; PT005 485 fixed-30 .2996 vs PT004 .1850.
- M26 masked-summary: LDA PT005 634+rawH4 **.4110** (A→B .3194/B→A .5026); best MLP **.2932**; LDA .4240 on 485 vs PT004 .2406. Linear-on-summary signal does not survive small MLP.
- Tests: 720 passed, 11 CUDA-only skipped, 63 subtests, 569.51 s; no full rerun after new M25/M26 scripts. M24 metadata/rewrite defects recorded; runner patched for future; old artifacts preserved.
- Next: M27 PyTorch LDA-equivalent + V-sweep-only humidity, all Packs; M28 attribution/fixed-epoch; M29 both-sensor/normalization; Q40 evidence + protected runner; independent Target later. **0.90 not reached/claimed.**

## W0082–W0090 technical integration update (28.12.2026)

- **W0082 exact mapping:** `q40_grid_mapping.py` records raw Timestamp indices, timestamps, exact spline weights and channel masks per grid cell; Q40 service/ADC/channel/temperature masks applied before filtering; fail-closed; policy `q40_exact_grid_mapping_v1` (PROJECT PROPOSAL).
- **W0083 protected boundary:** `phase_residual_provenance_pipeline.py` requires verified `Q40ProvenanceBoundPhaseResidualSample`; rejects naked tensors/legacy PT-005/W0079 provenance; protected checkpoint sidecar checks SHA-256 + dataset provenance digest; protected inference. Legacy research APIs remain separate.
- **W0084 Q40-aware builder:** `q40_phase_residual_builder.py`; aggregate attestation → Q40 masks before filter/interp → exact mapping → Phase-Residual (`[purge, analyte−purge, air−purge]`) + averaged-air control → provenance-bound sample; `target_feature_eligible=False`.
- **W0085:** fresh clean `.venv_w0085` install/full-suite result recorded in W0090 footer; CI pinned 3.12.1 but not rerun; NumPy 2.5.4 CI lock vs 2.5.5 P5 venv remains.
- **W0086:** prereg template/schema `configs/source_pipeline_preregistration_w0086.*`; unknown/BLOCKED fields explicit; cohort/folds/seeds only PROJECT PROPOSAL; no fits.
- **W0087:** `tests/torch_native/test_q40_pipeline_e2e.py` end-to-end synthetic + negative cases; result in W0090 footer; no real training/Target/OOF/BACC.
- **W0088–W0090:** checklist/submission package `docs/SUBMISSION_PACKAGE/`; final audit `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md`.
- **Status: READY FOR OWNER REVIEW; NOT READY for real Source-only training authorization.** W0036 hold active; no owner override; H1/Q40 real evidence open.

## W0079–W0081 implementation update (28.12.2026, later same day)

- **W0079:** `src/torch_native/phase_residual_provenance.py` implemented; builder exposes six selected raw sweep bounds; binder binds raw SHA-256, Timestamp axes, Q40 aggregate digest, config digest, selected sweeps, source/mapped mask digests and all 8 tensor digests; legacy/unprovenanced and substituted-tensor results fail. `tests/torch_native/test_phase_residual_provenance.py`: **14/14 PASS**. Grid mapping is a documented envelope policy; exact interpolation-level mapping and trainer/inference provenance enforcement remain open. Report: `docs/W0079_Q40_PHASE_RESIDUAL_PROVENANCE_BINDING_2026-12-28.md`.
- **W0080:** base `py -3.12` = 3.12.1 x64 without torch; clean P5 venv = Python 3.12.1 x64, torch 2.16.0+cpu, NumPy 2.5.5, `pip check` clean; **128 focused tests PASS** under Python 3.12.1. CI pinned to 3.12.1 but not rerun; clean-install and NumPy 2.5.4 (CI lock) vs 2.5.5 (P5 venv) divergence remain open. Report: `docs/W0080_PYTHON312_ENVIRONMENT_REPRODUCIBILITY_2026-12-28.md`.
- **W0081:** full static Source-readiness audit: `docs/W0081_SOURCE_DATA_READINESS_STATIC_AUDIT_2026-12-28.md` (future pipeline, ready/unverified contracts, defects, leakage matrix, Pack×direction matrix, Stage A–D statuses, missing preregistration parameters, blockers).
- No real CSV/Target/training/inference/OOF/BACC; W0036 unchanged; production/M0/PT-004/P8 untouched. Parallel static-audit docs are preserved below.

## W0081 — Source preregistration readiness audit (28.12.2026)

- W0079 static audit: текущая opt-in Q40 boundary проверяет attestation/path/shape/dtype/finite/mask basics, но не связывает Phase-Residual tensors с фактическим raw SHA-256, Timestamp axis, aggregate digest и config fingerprint; не доказывает применение source Q40 masks до interpolation. Кодовая интеграция не завершена; старый builder остаётся Q40_UNVERIFIED.
- W0080 environment audit: Python 3.12.1 x64 присутствует; NumPy 2.3.4; PyTorch и pytest отсутствуют; отдельный project venv и локальный torch wheel не найдены. py_compile выбранных модулей PASS; runtime tests невозможны. Зависимости не устанавливались.
- W0081 static preregistration audit: design определён, но freeze не готов. Открыты F00/F01/F02/F03/F04/F05/F06/F07/F08/F09/F10/F11; в частности, физический A/B map, cohort hashes, real Q40 evidence, fold/seed manifest, builder parity, uncertainty/air-recall threshold и measured compute cap.
- Владелец явно не разрешил Source-only обучение. Никакого real Source preprocessing/cache/OOF/training/inference/compute pilot не выполнять; Target не открывать; новый EXP ID не создавать.
- H1/Q40 OPEN; H3 PARTIAL/NOT FROZEN; H4 BLOCKED. H2 остаётся обязательным для независимой Target-оценки, но не является условием самого Source TRAIN.
- Полные отчёты: `docs/W0079_Q40_PHASE_RESIDUAL_PROVENANCE_GAP_AUDIT_2026-12-28.md`, `docs/W0080_PYTHON312_ENVIRONMENT_READINESS_AUDIT_2026-12-28.md`, `docs/W0081_SOURCE_PREREGISTRATION_READINESS_AUDIT_2026-12-28.md`.

## W0078 — Q40 aggregate attestation (28.12.2026)

- Implemented `src/torch_native/q40_attestation.py`: one fail-closed three-phase (`purge`/`analyte`/`air`) aggregate composing W0048/W0049 annotation/review/adjudication with W0074 V-sweep/service/channel masks. File identity binds Pack/measurement/sensor/raw path/raw SHA-256/Timestamp-axis digest/versions; deterministic canonical digest covers annotation/review/adjudication/mask/channel/grid/policy versions.
- Review/adjudication rules: two distinct reviewers reviewed+complete+full coverage+no overlaps, or resolved third-party adjudication with exact source hashes and reviewed/complete final; external `Q40GovernanceEvidence` reference required (structural only); path/root, service/annotation, ADC/BME, common-grid and extrema binding fail closed.
- Opt-in Phase-Residual boundary `build_q40_eligible_phase_residual_sample(...)`; legacy builder unchanged and still `Q40_UNVERIFIED`; `target_feature_eligible=False`; `Q40_POLICY_VALIDATED` never emitted.
- Synthetic tests: `tests/torch_native/test_q40_attestation.py` **28/28 passed**; Q40 focused suite **96/96 passed**; `py_compile` PASS. No real CSV/annotations/Target/training/inference/BACC; W0036 unchanged.
- **H1/Q40 remains OPEN / NOT PROVEN:** real timestamp-bound annotations, independent review/adjudication, real governance authority and cross-Pack/both-sensor validation are still absent. Full report: `docs/W0078_Q40_AGGREGATE_ATTESTATION_IMPLEMENTATION_2026-12-28.md`.

## W0076 — BACC audit and Phase-Residual Stage-3 adapters (28.12.2026)

- Best historical local Target reference remains **M18 BACC 0.406282 / Macro-F1 0.365621**; M20 0.404075 and M22 0.403021 did not improve it; M21 failed Source gate. M18 is historical, not compliant: Q58 pooled-label mismatch, Q40 unproven, reused Target holdout.
- Compliant PT-005 Source evidence: EXP-025 cross-sensor 0.281841; EXP-026 same-sensor 0.487901 vs cross 0.283834 (delta −0.204068). Same-sensor ceiling <0.50; representation/class-information limit in addition to transfer.
- No new BACC claim; **NO-GO for 0.80/0.90 under current evidence**. Full audit: `docs/W0076_BACC_AUDIT_AND_PHASE_RESIDUAL_ADAPTATION_2026-12-28.md`.
- Implemented Stage-3 Phase-Residual adapters (CORAL/MMD/DANN/paired InfoNCE) in `src/torch_native/phase_residual_adaptation.py`; synthetic tests `tests/torch_native/test_phase_residual_adaptation.py`: 6/6 PASS. No real data, Target access, Source OOF or new experiment; M23 frozen; production/preprocessing/models unchanged.
- W0036 remains an internal hold. Explicit owner authorization is required for a bounded real Source-only Phase-Residual pilot; recommended first pilot: Pack-local Pack_3 (1,025 IDs), Q40-valid masks, M0 vs CORAL/MMD/DANN.

## W0075 — official evaluation input narrowed to one Pack (28.12.2026)

- Organizers recommend submitting all supported evaluation options and stating which the team expects to score highest; the team need not preselect only one mode.
- Official evaluation input is described as one Pack: a small calibration portion (several measurements, preferably one analyte; air is mentioned) plus remaining measurements without labels or timestamps.
- The proposed use of data from all four Packs and a cross-Pack chip-difference table built from synchronized pairs in the other Packs was rejected for this evaluation setup. Official evaluation path is therefore Pack-local unless written clarification says otherwise.
- W0075 narrows the earlier general Q25 cross-Pack-pair permission for the official evaluation path. Exact calibration size/composition and per-option score reporting/aggregation remain open.
- Documentation only; W0036/W0045 unchanged. No real-data operation or experiment authorized.

## W0074 — Q40 synthetic mask protocol added (28.12.2026)

New module: `src/torch_native/q40_protocol.py`; tests: `tests/torch_native/test_q40_protocol.py`.

The helper now implements segment-local peak→minimum→next-peak masks, service-zone exclusion across all modalities, separate per-channel validity (including MOX ADC censoring), and common-support analyte minus mean(two air sweeps). All three segments are required. No fixed-time crop or 200 °C cutoff.

Boundaries remain explicit: extrema indices and service masks are caller-supplied/validated; no automatic noisy-extrema detector, raw-data builder integration, cache rebuild, training or inference. Synthetic tests only. W0036/W0045 remain OPEN; CI pending.



## W0073 — new organizer answers

Source: `docs/W0073_ORGANIZER_QA_SUPPLEMENT_2026-12-28.md`; canonical answer record and Q40 contract updated.

- Service-zone exclusion applies to every modality, including BME688_H.
- Segment is ~61 s; first ~20 s are a service subcycle. The informative V-sweep is approximately 20–60 s, but must be bounded by temperature extrema, not fixed timestamps: preceding peak (~363–392 °C) → minimum (~173 °C) → next peak.
- The full available V-sweep is eligible, including below 200 °C. ADC-censored MOX values remain masked; do not delete the whole temperature interval.
- V-sweeps from purge/air, analyte and post-air segments may all be used. Analyte minus mean(two air sweeps) is organizer-permitted.
- Option (1): reserve part of the unlabelled target Pack for calibration, then process every remaining file independently/sequentially.
- Option (2): choose several synchronized labeled target examples; exclude them from BA.
- Option (3): synchronized Source/Target pairs are confirmed; five is a good amount, preferably concentrated on 1–2 analytes.
- Q40 semantics are now better specified, but executable mask validation across Packs/sensor sides remains OPEN. W0036/W0045 are unchanged; no real-data work or experiment is authorized.



## W0046 organizer clarification
- Q40 semantic rule is now explicit: only informative V-shaped cooling/heating sweeps enter target features/demo; gas replacement, ~300 °C service holds, short 390→295→300→390 loops and unstable transitions are excluded. Normal V-sweep crossings near 300 °C remain valid. ~175 °C is a described setpoint, not a universal cutoff.
- Q40 event-level implementation/validation remains OPEN: no exact numeric event boundaries or labelled timestamp intervals were provided. W0044 does not certify a complete service-event detector.
- BME is allowed but optional; all-zero/absent fallback is required. Target Pack is provided as a whole per-Pack batch, all seven classes expected, approximately 100+ files; the implementation should still support per-file prediction.
- Target information regimes were described in priority order: unlabelled target Pack; target Pack plus a few labelled target examples; target Pack plus labelled synchronized examples. Exact counts and official regime remain unresolved.
- Downsampling to a common lower sampling frequency is allowed; exact resampling/anti-aliasing rule not specified.
- Still open: Q43/Q55/Q57 official mode, BA1/BA2 aggregation and Pack weights, exact calibration restrictions; Q50 OS confirmation; physical experiment-to-A/B and p1/p2/p3 map. Additional two-chip dataset is a promise to try, not received.
- No experiment or implementation is authorized; W0036 gates remain mandatory.
- Q40 documentation contract: `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`; remaining organizer clarifications and paste-ready wording: `docs/ORGANIZER_OPEN_QUESTIONS_MOX_W0046_2026-12-27.md`.
- Git publication: W0046 commit `0c95068b2472013d487ed98895020663e5bc0ee6` on `research/w0045-phase-residual-static-review-20261227`; draft PR #9 open/unmerged (3 commits / 14 files), stacked on PR #8: https://github.com/ilyaivanov17/sber-hakaton/pull/9. PR #8 remains open and unchanged.
- Next single action: resolve the official-score/calibration clarification (Q55/Q43/Q57) or keep it explicitly open; no implementation/run while W0036 gates remain unpassed.

## Historical W0045 decision — superseded by W0046
- One candidate only: preserve purge reference, analyte-minus-purge response and post-air-minus-purge recovery residual as separate masked blocks; keep the existing mask-aware MLP family. This is a hypothesis, not a measured improvement.
- Local Pack_3 working cohort is owner-confirmed at 1,025 paired IDs. Use all 1,025 consistently for a local Source-only comparison; do not claim official 1,024-core membership.
- NO RUN AUTHORIZED: Q40 executable event-mask validation, independent authorized Target evaluation, measured compute cap and final preregistration remain open.
- Historical W0045 next action superseded: request broad Q40 semantics no longer needed; W0046 has clarified them. Exact timestamp-level boundary examples remain a narrow open item.
- Git publication: commit `f6c63985ae262137e5888623c7441975c494b945` on `research/w0045-phase-residual-static-review-20261227`; draft PR #9 is open/unmerged and stacked on PR #8 (https://github.com/ilyaivanov17/sber-hakaton/pull/9). Nine documentation files only; working tree was clean after commit/push.


## W0045 static implementation-compatibility review (read-only)
- Baseline MLP input: 7,000 values (`X[36,100]` + `M_feature[2,17,100]`); candidate draft input: 20,400 values (three `[2,17,100]` blocks plus three matching masks).
- Dense-layer forward work: 904,640 vs 2,619,840 MAC/sample, ratio 2.896x; parameter counts 904,839 vs 2,620,039. This is analytical, not a measured per-fit runtime/FLOPs cap.
- Current model, validators, normalizer and `train_source_model` are hard-coded to baseline shapes/types. Candidate needs a versioned phase-input contract, Source-TRAIN-only normalizer and trainer/model adapter. No code or tests were changed/run.
- W0036 gate 7 remains OPEN. This finding does not authorize implementation or execution.


## W0044 — complete-cohort Source A trace audit; protocol gates retained

Report: `docs/W0044_SOURCE_A_Q40_SELECTOR_TRACE_AUDIT_2026-12-27.md`.

- Local dataset extraction is complete relative to the prior copy: 6,021 CSV files across four Packs; the new and previous Pack folder filename sets match exactly. The extracted tree contains no non-CSV sidecar or official roster.
- Pack_3 has 1,025 files/IDs on each local side. The recorded official paired-core cardinality is 1,024; its exact member list is still absent. Do not infer the excluded ID from the historical P5 subset.
- Read-only Source A-side trace audit reused the exact frozen PT-005 selector on all 2,863 Source files marked feature-ready in the existing per-file metadata JSONL (P1 793, P2 411, P3 1,025, P4 634); 8,589 phase windows were accepted. Every accepted phase window had exactly two monotonic 295–305 °C crossings after the existing 500 ms rolling median; no within-band reversal was observed. Maximum selected-window dwell was 0.703 s.
- Five existing A-side selector failures remain excluded from the accepted-window audit (P2 four, P4 one); eight Pack_4 measurement-manifest rows have no corresponding `sensor=A` entry in the feature-readiness JSONL and are outside the registered SourcePlan.
- Duplicate accounting under existing `keep_first`: 2,629,698 later rows with already-seen timestamps skipped; 2,169 of those later rows differed from the first on the audited `UserLabel` + mean-temperature signature. This is a caveat, not evidence that all duplicates are exact copies; no deduplication policy was changed.
- **Q40 status remains NOT PROVEN as official eligibility.** The trace evidence supports the frozen selector on accepted Source A windows but does not constitute organizer sign-off, an event classifier, or full deployment validation. The 295–305 °C / 2.5 s rule remains engineering-only.
- No `file_B`/Target raw rows, Target labels, resistance or BME channels were opened. No feature build, cache-tensor read/rebuild, code/model/config change, training, inference, calibration, transform fitting or experiment was performed.

**W0036 decision:** EXP-029 and the W0043 phase-aware comparison remain NOT AUTHORIZED. Production M0/PT-004/P8 and the PT-005 cache are unchanged. Pack_3 official roster remains BLOCKED; phase-aware builder remains DESIGN ONLY.

## Five-step plan status

1. PT-005 audit — complete (W0042).
2. Data correctness — partial: the extracted raw dataset and accepted Source A selector windows are accounted; Pack_3 exact official roster, discordant duplicate-row semantics and official Q40 eligibility remain unresolved.
3. PT-005 vs phase-aware Source OOF — design only / not authorized.
4. Remove confirmed limitations — not started.
5. Independent Target evaluation — not authorized; no independent role-authorized cohort exists.

**Historical W0044 next task (superseded by W0045):** the 1,025-ID local Pack_3 cohort is owner-confirmed for local Source-only work. The exact official 1,024-ID membership remains unresolved only for official-coverage claims; do not infer an omitted ID from P5.

---

# Previous status — W0043 data contract and phase-aware builder design (2026-12-27)

## W0043 — contract drafted; critical roster/eligibility gates remain open

Full design: `docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md`.

- Pack_3 local exp167/exp168 directory contains 2,050 files (1,025 per side). The local Source manifest, strict-sync roster and fold assignments all contain the same 1,025 IDs. The organizer-confirmed paired-core size is 1,024; the exact official membership list is not present in the inspected local reconciliation.
- The only ID absent from the historical P5 repeat-0 1,024-ID subset is `Pack_3__Analyte_4__20261019_184001`. Both files exist, strict-sync coverage is 99.9726%/100%, phase agreement 99.9176%, Cycle agreement 99.6443%, and both files have 50 ms median cadence. The P5 omission reason is undocumented; cadence alone does not prove invalidity. No ID is added/dropped from the official core by inference.
- Active MOX class/phase contract is separated: file-level `run_type` defines Pack-local class `Pack::run_type`; `UserLabel` defines semantic phases `purge → analyte → air`. Temperature profile/peak corroborates the phase/sweep structure; it does not infer chemical class. Do not infer physical p1/p2/p3 aliases without evidence.
- Q40 requires excluding service/gas-replacement/unstable transition events from target features, while retaining ordinary monotonic V-sweep crossings through approximately 300 °C. Do not blank out every sample in a fixed temperature band. Current PT-005 dwell criterion is engineering-only and does not prove full service-event masking.
- The active W0040 MOX answer record contains no universal numeric lower-temperature cutoff. Do not revive unanswered shared-table rows as blockers and do not invent a 200 °C truncation. Use measured support only, no extrapolation; preserve ADC/structural missing values as masks.
- W0043 specifies a separate raw-Source builder that retains three phase curves and independent masks, plus pre-air, analyte-minus-pre and post-air-minus-pre blocks. Existing PT-005 remains unchanged as control.

**Decision:** data contract drafted; Pack_3 exact official roster = BLOCKED; full Q40 event-level eligibility = NOT PROVEN. Phase-aware experiment = DESIGN ONLY / NOT AUTHORIZED. W0036 gates remain mandatory; resource cap still needs a measured builder/fit pilot. No code, preprocessing, cache, model, production or Target path changed.

## Five-step plan

1. PT-005 audit — complete (W0042).
2. Data correctness — partial: code/aggregate label and cache checks pass; Pack_3 official roster and Q40 event-level eligibility remain open.
3. One matched Source OOF comparison — design only; not preregistered or authorized.
4. Fix confirmed limitations — not started.
5. One independent Target check — not authorized until an independent role-authorized cohort exists.

## W0041 — one recovery candidate designed; no execution authorized (2026-12-27)

Design artifact: `docs/RECOVERY_CANDIDATE_PHASE_AWARE_DESIGN_2026-12-27.md`.

One candidate was selected for design review: retain pre-air reference, analyte-minus-pre response, and post-air-minus-pre recovery residual as separate masked blocks rather than averaging pre/post phases into one baseline. This is motivated by W0037's documented phase-information loss and pack/file-side variation in post-air residual signs. The old M10 representation is not copied wholesale because it did not improve strict cross-sensor performance and degraded air recall.

**Decision: DESIGN ONLY / NO-GO for implementation or execution at this checkpoint.** The current PT-005 compensated representation remains the control; current PT-005 selector is frozen. The next safe task is read-only code/provenance review of phase recoverability and Pack-local label integrity. No raw samples, cache loading, fitting, inference or experiment is permitted. EXP-029 remains NOT authorized.


## W0040 — project-scoped organizer answers recorded (2026-12-27)

The owner confirmed that the two supplied meeting fragments are the complete transcript set. The current MOX record has therefore been narrowed to answers relevant to this project from Q18–Q34 (21.12.2026) and Q38–Q59 (25.12.2026).

**Active source of truth:** `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`. It records the received answers and their direct MOX consequences. It does not import other participants' claims, unanswered rows, or future promises.

The former 1–115 inventory and applicability analysis were produced from a shared multi-participant table; they are now archive-only and must not drive MOX planning. The old organizer follow-up draft is archived and must not be sent. The detailed transcript note is a provenance pointer to the scoped answer record.
Any organizer follow-up proposal or unresolved question-row reference retained inside historical W0035–W0037 notes is archive context only; it is not an active MOX question or task. Do not revive it from those historical sections.

Core confirmed constraints captured: seven classes including `air`; Pack-local analyte semantics; one common preprocessing/model architecture across Packs; ADC overrange and unavailable R11/R12 as missing; optional BME with missing/all-zero fallback; target use restricted to informative V-shaped sweeps outside service zones; Pack-by-Pack test batches; independent per-file inference; distinct target-information modes; and granular per-Pack reporting.

**Scope:** documentation-only. No raw CSV, cache tensor, checkpoint, sample-level prediction, Target data or label was opened. No training, inference, calibration, transform fitting, preprocessing/cache change or experiment was run. W0036 still holds: EXP-029 is NOT authorized.

## Historical W0039/W0038 documentation is superseded for active MOX Q&A

The former shared 1–115 index, broad applicability document and residual follow-up draft are retained only as archive/provenance artifacts. Do not treat their question rows as MOX-owned questions or active blockers. The project-scoped record above is authoritative for the answers contained in the supplied transcripts.

## W0037 data and measurement-physics diagnosis (2026-12-27)

Read-only review of existing code and reports is documented in docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md. No raw CSV, cache tensor, sample-level prediction, Target data, training, inference, calibration, transform fitting or new experiment was run.

Main findings:
- Q58 directly conflicts with the old M13 pooled loader: it strips Pack:: from Analyte_i, although organizers say equal suffixes may denote different chemicals. Keep class semantics Pack-local until crosswalk.
- The old PT-004 Pack_4 feature path selected 0/3,811 phase sweep pairs inside a broad diagnostic full-V envelope. PT-005 uses a newer shared-trough V-cycle selector, but its source-derived numeric thresholds are not official Q40 approval; Q61 below-200 C eligibility remains unanswered.
- PT-005 compensation compresses the three phase curves into a background-referenced analyte response and mask. M10 evidence shows that absolute phase levels and post-purge residual contain information; the post-purge residual sign varies strongly by Pack/file side.
- Historical channel support is uneven (Pack_4 lacks R11/R12; ADC-censored values must remain missing). M15 pairwise centroid diagnostics also show low local distances for selected difficult pairs.
- EXP-026 matched Source same/cross BACC is 0.487901/0.283834 (delta -0.204068). EXP-027 does not support one universal cross-sensor shift. These are Source results, not competition Target metrics.
- MOX temperature/humidity effects are physically credible, but no project-specific causal attribution is yet proven.

EXP-029 remains NOT authorized. This diagnosis does not approve any new training, Target inference, compensation change, channel imputation or PT-005 production promotion.

## W0036 strategy reset - experiment hold (2026-12-27)

**Decision: stop the experiment treadmill. EXP-029 is NOT authorized.** The W0035 EXP-029 proposal is superseded. Current evidence does not provide a validated route from the best historical Target BACC 0.406282 to the 0.80 KPI. M20 Target 0.404075 and M22 Target 0.403021 both failed to improve M18, despite modest Source-CV gains; M21 failed its Source gate and had no Target evaluation. The repeated local Target holdout is not an untouched test set and must not be used for iterative candidate selection.

The bottleneck is not one proven cause: official score/calibration rules, Q40 physical phase eligibility, Q61 below-200 C eligibility, Q58 Pack-local chemistry mapping and physical A/B mapping remain unresolved. EXP-026 shows a large matched Source same/cross-sensor gap (0.487901 vs 0.283834); EXP-027 broad shift hypothesis was NO-GO; EXP-028 describes class-specific errors but does not prove a causal fix. Source BACC is not Target progress.

**Current work is a strategy/protocol reset only:** reconcile existing evidence, close organizer blockers, define a Q40-compliant Pack-local data contract, and design one end-to-end candidate with a falsifiable mechanism and genuinely independent evaluation. No new training, inference, Target access, calibration, preprocessing change, cache rebuild or EXP-029 until all W0036 approval gates pass. Details: docs/RESEARCH_STRATEGY_RESET_2026-12-27.md.

## Current experiment status - do not repeat
- **EXP-025 actual run-bound Source CV:** 72 fits, 12 date folds, 72 prediction files / 17,193 prediction rows; independent integrity audit PASS. Actual run preregistration SHA `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`. Equal-weight mean of 8 Pack/direction run-BACC contexts: **0.281841**; mean across 72 run-level BACC rows: **0.283834**. Direction context means: A->B **0.303006**, B->A **0.260676**. This EXP-025 run is cross-sensor only; it does not contain same-sensor A->A/B->B controls.
- **EXP-026 matched common-ID control:** 2,863 synchronized Source IDs; cross BACC **0.283834**, same-sensor BACC **0.487901**, paired difference **-0.204068**; cross lower in 71/72 matched run pairs. This is the actual same-sensor comparator; keep its common-ID estimand separate from EXP-025 full direction-specific cohorts.
- **EXP-027:** diagnostic-only Source feature-shift analysis complete; 2,863 common-ready pairs, 78/112 primary cells repeatable. Only Pack_3 and Pack_4 pass breadth; 2/4 vs 3/4 required = preregistered broad-hypothesis NO-GO. Do not rerun or relax gates.
- **EXP-028 corrected run-bound decomposition:** complete, read-only. Uses actual EXP-025 run-bound metric files, actual EXP-026 common-ID confusion matrices and EXP-027 primary shift aggregates. Detailed result: `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`. Local aggregate outputs: `reports/exp028_source_oof_error_decomposition_final_20261227/`.
- EXP-028 row counts: 24 fold/direction metrics; 168 fold/direction/class metrics; 56 Pack/direction/class summaries; 1,176 confusion cells; 8 Pack/direction BACC summaries; 56 EXP-026 common-ID class rows; 8 cohort reconciliation rows; 224 EXP-027 overlay rows. Integrity summary SHA-256 `01b4d66039d0e19e3900fba315fd8e8a373cde5d2dd33b057138706296fb94ab`.

## W0035 provenance erratum - important
The older `reports/exp025_pt005_pack_local_source_cv_20261225/summary.json` belongs to a distinct 2,867-ID lineage (run fingerprint `5cd08018603edace5d1a8b761ab57c06c9cf6c911156d2897cda81e6a0c34c61`, preregistration SHA `174b8b80...`). Its companion preflight says preflight_only=true/training_performed=false, while the summary says training_performed=true and lists 72 fits / 144 OOF prediction sets. This internal status conflict is unresolved. Those metrics are not attributable to the actual 2,868-ID run manifest. Old W0026 same-sensor EXP-025 values must not be used for the actual 72-fit run; the correct same-sensor comparator is the EXP-026 matched common-ID control. Historical worklog text is retained with this W0035 erratum.

## Organizer constraints and hard blockers
The Q&A register combines multiple teams; other teams' questions/proposals/scores are not this project's evidence. Q13 confirms semantic UserLabel order `purge -> analyte -> air`; Cycle=1 is historical. Q40 prohibits service/unstabilized zones in target model/demo but permits research; exact numeric sweep boundaries are not confirmed. Q61 below-200 C target-feature eligibility is unanswered. Q58 prohibits unverified cross-Pack chemistry pooling; physical experiment-to-sensor A/B mapping remains unresolved. Q43/Q55/Q57 and Q11/Q15 scoring/calibration aggregation remain unresolved.

M23 alpha=0.25 remains frozen, unimplemented and untrained. M0/PT-004/P8 defaults are unchanged. PT-005 is not promoted to production. No Target access, training, inference, calibration, transform fitting, clipping or cache rebuild occurred in EXP-028/W0035.

## Execution efficiency and validation
Follow `docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md`. EXP-028 runner `scripts/run_exp028_source_oof_error_decomposition_runbound.py` passed `py_compile` and completed the corrected read-only run with all registered input hashes and structural checks. W0035 was aggregate/report/documentation work only: no full test suite, raw CSV processing, cache access/rebuild, checkpoints, training or Target data. Use the narrowest applicable test tier; docs-only changes require `git diff --check`.

## Current next action

Continue the existing W0036 research hold. Use `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md` as the active organizer-answer record. No organizer follow-up is active; no new experiment, model run or Target processing is authorized.


---
# Historical status - W0030 and earlier (superseded by W0031)
---
# Historical status — W0026 / EXP-025 complete (superseded by W0027)
> W0035 ERRATUM: the EXP-025 BACC and 144 OOF prediction-set figures in this historical W0026 block were sourced from the alternate 2,867-ID lineage with conflicting preflight/summary training metadata. They are not actual run-bound 2,868-ID metrics. Use the W0035 current status and EXP-028 report above.

**PT-005 Source cache:** 5,736/5,736 sensor CSV files processed; 5,731 feature-ready; 5 segmentation_not_ready; zero exceptions. Independent cache integrity audit PASS: all raw and tensor hashes checked; 5,736/5,736 exact parity with the previous full Source audit. Four workers; full cache build 601.92 s.

**Cache reader:** six new unit tests PASS; 8/8 real Pack × sensor Source batches loaded and validated, all seven local classes present. New code: src/torch_native/preprocessing/pt005_cache_reader.py; tests and batch audit scripts under tests/torch_native/ and scripts/.

**Regression:** fast 55/55 PASS; preprocessing 194 PASS + 4 expected SKIP; full 407 PASS + 10 expected CUDA SKIP; zero failures/errors.

**EXP-025 preregistered pack-local date-held-out Source CV:** 12/12 folds preflight PASS. Seventy-two fits, exactly 30 epochs each, three seeds; 144 same/cross sensor prediction sets. Independent checkpoint/OOF audit: 72/72 files valid, complete duplicate-free OOF coverage, 48 aggregates independently recomputed, zero audit errors.

| Source OOF mode | BACC |
|---|---:|
| A→A same-sensor | 0.490973 |
| B→B same-sensor | 0.504948 |
| A→B cross-sensor | 0.298496 |
| B→A cross-sensor | 0.264680 |
| Cross-sensor mean | 0.281588 |
| Same-sensor mean | 0.497961 |

Cross-sensor by Pack: P1 0.319785; P2 0.255798; P3 0.276243; P4 0.274526.

**Interpretation:** reproducible PT-005 preprocessing does not remove domain shift. The same/cross sensor penalty is large (~0.216 BACC). Cross-sensor recall is strong for air (~0.89) but weak for several local analyte indices, particularly Analyte_2 (~0.046) and Analyte_4 (~0.029); these indices are not asserted chemically equivalent across Packs. These are Source-only date-held-out metrics, not Target BACC and not evidence of reaching 0.90.

**Next:** source-only mechanistic analysis of sensor baseline/gain/temperature-response effects and class confusion; preregister one hypothesis/ablation. No Target access, no pooled cross-Pack chemistry, no production PT-005 promotion. Q40/Q58 remain blockers. Full details: docs/RESEARCH_WORKLOG.md W0026 and docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md.

---
# Latest engineering update — PT-005 cache builder, resume and worker benchmark (25.12.2026)

W0025 implemented a separate resumable Source-only PT-005 cache. It does not replace PT-004 and does not authorize training or Target evaluation.

- New files: src/torch_native/preprocessing/pt005_source_cache.py, scripts/build_pt005_source_cache.py, tests/torch_native/test_pt005_source_cache.py. The fast test tier includes the new cache utility tests.
- Exact M13 SourceTrainPlan selection, pack-scoped labels, Source-only labels, per-file raw/config/code/runtime fingerprints, atomic .pt writes, JSONL result ledger, progress checkpoints, cache integrity verification and restart support are implemented.
- 56-file benchmark across all 4 Packs × 7 pack-local classes × A/B: workers 1/2/4/8 took 16.942/11.050/8.660/8.454 s. Exact output parity held for statuses, feature tensors and masks. Four workers selected; 8 workers add only ~2.4% throughput over 4.
- Smoke cache: 8/8 ready; repeated run reused 8/8 with no rebuild; after deliberate corruption, only the damaged 1/8 entry was rebuilt.
- Latest fast tier: **49/49 PASS**, 0 SKIP/FAIL/ERROR, 8.297 s including compileall.
- Full cache completed: **5,736 planned files**, fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743, local folder %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3. Completed 5,736/5,736 files in 601.92 s (10:02) with four workers: 5,731 feature-ready, 5 selector rejections (Pack_2 A=4, Pack_4 A=1), zero no_feature_support, exceptions or preflight errors.
- No Target data, training, inference, or production/MT0/P8 changes. No Git staging/commit/push/merge.
- Q40 remains not officially confirmed: PT-005 broad source diagnostics do not establish organizer numeric bounds or UserLabel-to-physical-cycle mapping. Q58 chemistry ontology remains unresolved, so do not pool local Analyte suffixes across Packs. Pack_3 count reconciliation: measurement_manifest, strict_sync row_alignment and fold_assignments all contain the same 1,025 IDs; the historical P5 repeat-0 ID cohort has 1,024 per direction and omits only Pack_3__Analyte_4__20261019_184001. That record is still primary-CV-eligible and present in both paired raw files; its reason for omission from the P5 cohort is not documented. Keep it in the SourcePlan; do not label it officially excluded.

Independent cache integrity audit **PASS**: rehashed all 5,736 raw Source CSVs (0 raw-hash mismatches), loaded and hash-checked all 5,731 `.pt` entries, revalidated every feature/mask contract, matched all 5,736 statuses and diagnostics to the earlier full feature audit (0 differences), and found no missing/extra cache entries. Report: `reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json` (35.625 s). Full chronology: `docs/RESEARCH_WORKLOG.md` W0025. Next: preregister a **Pack-local** Source CV using PT-005 cache. Pack_3 cohort discrepancy is now narrowed to the P5 repeat-0 ID list, but official per-ID pairing membership is not locally documented. No cross-Pack local-analyte pooling, Target inference or production promotion.

---
# Current project status - 2026-12-25

## Latest engineering update — PT-005 v2 Source audit and test tiers (25.12.2026)

PT-005 v2 full Source audit completed on 2,868 Source IDs / 5,736 A/B CSV files:
- Selector audit: 17,202 phase segments accepted, 11 phase blocks rejected, 0 audit exceptions; elapsed 20:31.2. Accepted sweeps satisfy the broad source-derived full-V diagnostic envelope (start peak ≥349.081 °C, trough 172.863–174.201 °C, end peak ≥346.328 °C, cooling/heating spans ≥175.024/172.330 °C, peak mismatch ≤13.759 °C, maximum contiguous 295–305 °C dwell ≤0.703 s).
- Feature build: 5,731/5,736 feature-ready, classification-eligible, finite tensors with valid masks; 5 rejected; 0 no_feature_support and 0 exceptions; elapsed 55:03.0. All successful tensors are [36,100], masks [2,17,100].
- Pack readiness: P1 1,586/1,586; P2 826/830; P3 2,050/2,050; P4 1,269/1,270. Pack_3 SourcePlan still has 1,025 IDs vs 1,024 previously confirmed paired core; reconcile one extra ID before calling all P3 IDs paired.
- PT-005 v2 fingerprint: `87451a925e42f75970a051b335374fa020c36ae4ae60ddc45356eb99765c0d8d`; phase-specific median timestamp cadence controls filtering; native cadence retained without resampling/decimation.

**Interpretation:** this is distinct from W0023's old PT-004 Pack_4 selector audit (0/3,811 full-V diagnostic matches). PT-005 v2 has strong Source-only full-cycle evidence, but it is not an official Q40 PASS: exact organizer bounds and UserLabel-to-physical-thermocycle mapping remain unresolved. Keep PT-004 historical caches/results separate. Q58 Pack-local chemistry mapping remains a hard stop for pooled M23/M24+ training.

**Test infrastructure:** `scripts/run_test_tiers.py` verified on Python 3.12.1 / P5 clean CPU environment:
- fast: 42 PASS, 0 SKIP/FAIL/ERROR, 15.341 s runner elapsed;
- preprocessing: 181 PASS, 4 SKIP, 0 FAIL/ERROR, 19.254 s;
- full: 394 PASS, 10 SKIP, 0 FAIL/ERROR; 404 tests run from 414 collected, 38.156 s including compileall.
The previous single full-suite failure was the M22 `torch.bincount` AST policy violation. It was replaced with equivalent Torch `zeros + scatter_add_`; fast and full tests confirm the dependency policy and M22 weighting invariants. Test execution strategy and measured runtimes: `docs/TEST_EXECUTION_OPTIMIZATION.md`.

**Measured long-run cost:** selector audit 20:31.2 + full feature build 55:03.0 = 75:34.2 across two separate full CSV passes. The unit test suites take ~15–38 seconds, not 90 minutes. Do not repeat full data passes for small edits; prioritize fingerprinted resumable caches and measured CPU-worker benchmarks.

Chronology and full evidence: `docs/RESEARCH_WORKLOG.md` W0024; `experiments/exp024_paired_vcycle_preprocessing_preregistration.md` §10; reports under `reports/pt005_source_pilot_20261225/` and test tier JSON under `reports/test_tiers/`.

## Latest result - M22 Source GO / Target NO-GO; M23 preregistered

M22 passed the preregistered nested Source CV gate but failed the strict-zero-shot Target research gate. M18 remains the best validated local target research reference. Production M0, preprocessing and P8 defaults are unchanged.

- M22 Source: BACC 0.599583; Macro-F1 0.571029; independent source audit PASS.
- M22 Target: BACC 0.403021; Macro-F1 0.361270. M18: BACC 0.406282; Macro-F1 0.365621. M22 minus M18: -0.003261 BACC / -0.004351 Macro-F1.
- M22 independent Target audit: 10/10 checks PASS; checkpoint/prediction hashes, coverage and target-label access order verified.
- Source-only inner post-hoc: M22 gained recall on Analyte_2/6 and lost on Analyte_3/5 versus M21; inner validation is epoch-selection data, not an unbiased test.
- M23 is preregistered but not implemented or trained. Its single hypothesis is a softer Pack-by-class weighting exponent alpha=0.25; all other model/training controls remain frozen. Source-only gates are defined; target inference is disabled.
- Authoritative M22/M23 chronology: docs/RESEARCH_WORKLOG.md W0016-W0022. Code audit: docs/AUDIT_Q58_Q40_2026-12-25.md. Reports: experiments/exp022_pack_class_balanced_loss_results.md and experiments/exp023_softened_pack_class_balanced_loss_preregistration.md.

## Organizer meeting update — 2026-12-25

The organizer meeting transcript and updated answer register are recorded in docs/ORGANIZER_MEETING_2026-12-25.md and docs/ORGANIZER_QA_REGISTER_2026-12-21.md.

Critical new clarifications:
- Q40: only the informative V-shaped cooling/heating sweep segments may be used for the target model and final demonstration. Gas-replacement transitions, the approximately 300 °C hold and related service segments are explicitly prohibited for target training/demo.
- Q58: local Analyte_1…Analyte_6 identifiers may represent different substances in different Pack folders. Do not pool/merge labels across Pack by suffix until an organizer-provided real-substance mapping is available.
- Q41: official competition evaluation is expected on the same four provided Pack datasets with a held-out time segment; evaluation on physically new chips is a separate, practically valuable test.
- Q52/Q56: three possible target-input scenarios were described (unlabeled target pack; target pack plus labeled examples; target pack plus labeled timestamp-synchronized examples). Strict zero-shot remains the preferred operating scenario; official scoring selection is still pending.
- Q43/Q55/Q57 remain open: official BA aggregation and which calibration regime determines the official score have not been confirmed.
- Q59: organizers will try to provide an additional paired dataset, possibly with one previously seen chip and one new chip, for team self-check by 2026-12-28. This is not guaranteed and is not confirmed as the official test.

### Code-audit findings — Q58/Q40 (25.12.2026)

Detailed evidence: [AUDIT_Q58_Q40_2026-12-25.md](AUDIT_Q58_Q40_2026-12-25.md).

- **Q58 — critical blocker confirmed in code.** Per-Pack labels are preserved as `Pack::run_type`, but M13 `stack_batches()` strips the Pack prefix and converts the suffix to a shared global class id (scripts/run_m13_multipack_source_training.py:243–253). M22 pools all Packs via this loader (scripts/run_m22_source_cv.py:199–203) and its weighting compares the same numeric class id across Packs (src/torch_native/m22_pack_class_balanced_loss.py:70–145). Since organizers said local Analyte suffixes may mean different substances, pooled chemical semantics are unverified and block further pooled training until the Pack × local label → real substance mapping is available.
- **Q40 — current Pack_4 feature path BLOCKED by full Source-cohort audit.** The static builder selects the longest cooling and heating subsequences independently within each phase, without proving they are the two halves of one complete V-cycle. The full Pack_4 Source audit processed 635 SourceTrainPlan IDs × files A/B = 1,270 CSVs (3,811 selected phase pairs): the broad diagnostic V-envelope matched 0/3,811; Sensor B median selected ranges were approximately 286→344 °C around the service region, and Sensor A also showed incomplete/mismatched halves. `feature_ready` remained 634/635 for side A and 635/635 for side B, so the readiness gate does not detect Q40 violations. See `docs/AUDIT_Q58_Q40_2026-12-25.md` §7 and W0023.
- **M23 remains frozen and blocked.** Its preregistration must not be retroactively edited. If organizer chemistry mapping changes the pooled class contract, register a separate/amended protocol before code or training.
- Optional BME fallback remains mandatory; zero means missing. Common-frequency decimation is allowed but needs a documented source-cadence/anti-aliasing audit before preprocessing changes.

### Mandatory blockers before new pooled training

1. Obtain the organizer's real-substance mapping for every Pack-local Analyte label and the experiment-ID → physical-sensor mapping.
2. Complete a source-only sample-boundary audit of all eligible phase/sweep bounds, temperatures and timestamps against Q40 service zones; also reconcile Q33's temperature-separation preference with the existing UserLabel-phase + temperature-sweep pipeline.
3. Do not implement/train M23 or start M24+ pooled experiments until the class mapping is resolved and Q40 sample-level audit is complete. No Target inference is authorized under M23.
4. Keep M23 preregistration immutable; if the mapping requires a different label ontology, register a new protocol before any code changes/training.
5. Keep optional BME fallback and document sampling cadence/anti-aliasing before any resampling or filter change.

## Distance to the target KPI

- Primary Target BACC 0.80: latest 0.403021; gap 0.396979 (39.70 percentage points).
- Stretch Target BACC 0.90: latest 0.403021; gap 0.496979 (49.70 percentage points).
- Source BACC 0.599583 is not target performance and must not be used to calculate the target gap.
- No reliable number of future experiments can be estimated from the current evidence.

## Next mandatory work

1. **Organizer dependency — chemical mapping.** Obtain the Pack × local Analyte label → actual chemical substance table and experiment ID → physical sensor mapping. M13/M22 currently collapse matching suffixes into one global class ID; do not infer chemical equivalence from numeric suffix.
2. **Organizer dependency — Q40 physical phase mapping.** Ask for explicit boundaries of the three informative V-shaped cooling/heating sweeps per phase, how they map to UserLabel purge/analyte/air, and how the 300 °C service sub-cycle is separated. The current Pack_4 feature path is blocked by the full Source audit (W0023): 0/3,811 selected phase pairs satisfy the broad full-V diagnostic envelope.
3. **Preprocessing redesign protocol (not implementation yet).** After organizer clarification, design a new separately preregistered feature-extraction rule that pairs cooling/heating halves from the same complete V-cycle and rejects service zones. Preserve historical pipeline/cache fingerprints and do not patch production defaults ad hoc.
4. **M23 decision after blockers.** Keep alpha=0.25 preregistration immutable. Do not implement/train M23 or start M24+ experiments until the chemical mapping and Q40 feature definition are resolved. If the class ontology or feature pipeline changes, preregister a new/amended experiment first.
5. **Scoring/calibration clarification.** Close Q43/Q55/Q57 and confirm the exact calibration budget, whether calibration samples are excluded from BA, and which mode determines official score.
6. Await Q59 additional self-check Pack (target date 2026-12-28); delivery is not guaranteed and it is not confirmed as official test. M18 remains the best historical local strict-zero-shot Target reference, but not yet evidence of Q40-compliant final features. Production M0 and P8 defaults remain unchanged.

---

Historical M21 and earlier project status entries follow. They are retained for chronology and must not override this current snapshot.

---

## Последнее обновление — M21 закрыт, source-only diagnosis завершена (25.12.2026)

**Текущий исследовательский статус: M21 Research NO-GO; M18 остаётся target research reference; Production M0 / preprocessing / P8 defaults не менялись.**

- M21 whole-humidity-modality dropout p=0.20 завершён на 72 outer run/seed rows и 216 inner folds. Source BACC 0.582499 (порог 0.585809); macro-F1 0.553692 (порог 0.556899). Оба primary source gate не пройдены.
- Independent integrity audit PASS: outer/inner predictions воспроизводят сохранённые метрики; outer sample keys/true classes совпадают с M18/M20; inner split keys/groups совпадают с M20.
- Target stage не запускался: target_used=false, target_inference_authorized=false. Target features/labels, final checkpoints и target predictions M21 не создавались.
- Последующая paired source-only diagnosis M18/M20/M21 завершена: 16,737 prediction keys, 72 fold/seed groups; результаты в artifacts/m21_humidity_modality_dropout_20261225/source_cv/posthoc_error_structure/REPORT.md.
- Полная хронология и hashes: docs/RESEARCH_WORKLOG.md (W0009–W0012). Следующий этап P6: сформулировать и preregister одну M22 гипотезу на source-only evidence; не начинать обучение до регистрации протокола.
- Git publication: 67 files уже опубликованы commit 9522a2d в feature branch fix/audit-corrections-20261224; raw/sample-level predictions, run JSON, checkpoints и dataset/cache files в Git не включались.

---

# Текущий статус проекта

## Последний разбор — M18/M20 nested Source-CV diagnostics (25.12.2026)

**Статус: COMPLETE — source-only post-hoc diagnostics. No training, no target data/labels, no model selection/tuning.** Полная хронология и anti-repeat журнал: docs/RESEARCH_WORKLOG.md.

### Outer Source CV — exact paired comparison

- M18/M20: 72 outer run/seed rows and 16,737 source outer-test prediction rows per model.
- Exact key parity on (direction, fold_id, seed, sample_id); exact true-class parity; 5,579 unique source sample identifiers.
- Both source gates PASS; M18 legacy audit TargetUsed=false; M20 independent source audit PASS, target_used=false.
- 1,440 recomputed scalar values matched saved metrics (BACC, accuracy, macro-F1, seven class recalls); confusion matrices exact; maximum absolute difference 5.0e-7.
- M18: BACC 0.587424, accuracy 0.579619, macro-F1 0.557488.
- M20: BACC 0.590809, accuracy 0.581826, macro-F1 0.561899.
- Δ M20−M18: BACC +0.003385, accuracy +0.002207, macro-F1 +0.004412.
- M20 BACC higher in 34/72 run/seed rows, lower in 38/72, ties 0. Paired correctness: M20-only 974, M18-only 954, net +20 on 16,737 seed-level decisions.

### Direction, class and date heterogeneity

- Direction Δ BACC: A→B +0.008103; B→A −0.001333.
- Pack×direction Δ BACC: P1 A→B −0.001838 / B→A +0.001174; P2 +0.012763 / −0.001650; P3 +0.010821 / +0.002966; P4 +0.011315 / −0.009359.
- Mean-run class recall shows opposing direction-specific trade-offs: B→A Analyte_1 −0.0304, Analyte_2 −0.0142, Analyte_3 −0.0220, while Analyte_5 +0.0296 and Analyte_6 +0.0179. A→B has small gains in most classes but Analyte_6 −0.0130.
- Across all 72 source runs, largest mean-run class-recall drop is Analyte_3 −0.010542 (still within the M20 source guard); Analyte_5 +0.016612, air +0.013537.
- Date effects can reverse within the same Pack/direction: P1 A→B 2026-10-07 −0.036474 vs 2026-10-06 +0.018731; P3 A→B 2026-10-19 +0.046986 vs 2026-10-18 −0.025212; P4 B→A 2026-10-19 +0.021391 vs 2026-10-20 −0.026906 and 2026-10-21 −0.022563.
- Class transitions are reciprocal: M20 corrects some M18 errors (e.g. Analyte_4←Analyte_2 104 rows) but also reverses correct M18 decisions into errors (Analyte_2→Analyte_4 112 rows). No single class-independent M20 gain was established.

### Existing inner validation — paired comparison

- 216 inner rows/model; exact inner key parity and exact validation_groups parity; 72 outer run/seed groups, each with three inner folds.
- Mean best inner validation BACC: M18 0.610834; M20 0.618851; Δ +0.008017.
- M20 higher on 140/216 inner folds; averaged across three inner folds, higher in 57/72 outer run/seed groups.
- Inner direction deltas: A→B +0.008134; B→A +0.007900.
- Inner-vs-outer delta correlation is weak: Pearson 0.1780, Spearman 0.2298. Inner values were already used in epoch selection and are not an independent holdout; this is descriptive only.
- Artifact inventory: M18/M20 saved inner BACC/best-epoch/validation-group metrics only; no inner sample-level predictions/confusion matrices exist. Do not infer inner class-level errors or choose class-weight corrections from outer TEST confusion.

### Reproducible files and decision

- Scripts: scripts/analyze_m18_m20_source_cv.py; scripts/analyze_m18_m20_inner_validation.py.
- Main report: experiments/exp020_source_cv_posthoc_analysis.md.
- Outputs: artifacts/m20_residual_humidity_gating_20261225/source_cv_comparison_M18_M20_20261225/ (outer), plus inner_validation/.
- M20 remains Target Research NO-GO; M18 remains the stronger target research reference; Production GO=false.
- These source outer-test diagnostics are descriptive after the completed experiments. Do not use them to tune M21. M21 must be predeclared and selected using its own source TRAIN/inner-validation protocol; target labels must never enter fit or selection.
- No training, target inference/label access, M0/preprocessing/P8 changes, staging, commit, push or merge in this diagnostic stage.

---
## Актуальное обновление — M20 sample-wise residual humidity gating (25.12.2026)

**Статус: COMPLETE. Source GO; Target Research NO-GO; Production GO = false.** M20 завершён по заранее объявленному протоколу. Этот блок supersedes промежуточные записи о текущем исполнении M20.

### Гипотеза и архитектура

M20 сохранил без изменений M18 versioned 14-feature humidity input и M13 mask-aware MOX encoder. Единственное новое звено — sample-wise scalar residual gate:
- MOX: 7000 → 128 → 64;
- humidity: 14 → 32 → 16, затем projection 16 → 64;
- gate: sigmoid(Linear(concat(MOX_64, humidity_16), 1)), initial weights zero, bias −1;
- fusion: MOX_64 + gate(sample) × projected_humidity_64;
- head: 64 → 7.

Humidity CSV использован read-only и с тем же SHA-256, что M18: ca49401f26f41242bf5f70202af1e1fc41bdc0858f58993774f7a0bea3ea0422. Feature schema остаётся m18_humidity_feature_schema_v2_h_available_contract. Никакие target-side statistics, adaptation, few-shot calibration или новые environmental inputs не применялись.

### Nested Source CV — Source GO

Протокол nested_pack_date_grouped_3fold_v1, 72 outer runs (4 Pack × 3 даты × 2 направления × 3 seeds):
- M13: mean BACC 0.437603, macro-F1 0.397099.
- M18: mean BACC 0.587424, macro-F1 0.557488.
- M20: mean BACC 0.590809, macro-F1 0.561899.
- M20−M18: BACC +0.003385, macro-F1 +0.004411; M20−M13 BACC +0.153206.
- Направления: A→B 0.566641 vs M18 0.558538; B→A 0.614977 vs M18 0.616310. Прирост не одинаков по направлениям.
- Самое большое снижение mean class recall относительно M18 — 0.010542 (Analyte_3), ниже лимита 0.05.
- Все 8/8 Pack × direction контекстов не хуже M18 более чем на 0.01 BACC.
- H-signal gate: 12/12 folds в A→B и 12/12 в B→A; all-source eta² A→B 0.339464, B→A 0.393722 при threshold 0.01.

Заранее заданные source thresholds выполнены: mean BACC ≥0.577424; macro-F1 ≥0.547488; max mean class-recall drop ≤0.05; минимум 5/8 контекстов не хуже M18−0.01. Source gate = PASS.

### Независимая source integrity audit

- 72/72 run JSON; M13/M18/M20 — по 72 unique metric rows.
- 16,737 outer-test prediction keys на каждую модель; точный ID/key parity M13/M18/M20.
- 216 inner metrics; duplicate keys — 0; outer TEST нигде не использовался для выбора.
- Все 14 integrity checks — PASS; target data/labels на source этапе не использованы.

### M20 Final — Target Research NO-GO

После Source GO обучены 6 final source-only checkpoints (3 seeds × 2 направления). Target metrics получены в strict zero-shot режиме и сравнены с тем же M18 M0 reference:
- M13 target BACC 0.297723.
- M18 target BACC 0.406282, accuracy 0.404818, macro-F1 0.365621.
- M20 target BACC 0.404075, accuracy 0.403618, macro-F1 0.364652.
- M20−M18: BACC −0.002207, accuracy −0.001200, macro-F1 −0.000969; M20−M13 BACC +0.106352.

Post-hoc sample-gate diagnostic (target inference outputs only; not used for fitting, tuning or GO selection):
| Pack | A→B mean gate | B→A mean gate | Humidity usable |
|---|---:|---:|---:|
| Pack_1 | 0.9908 | 0.6846 | 100% |
| Pack_2 | 0.9882 | 0.9922 | 100% |
| Pack_3 | 0.9965 | 0.6352 | 100% |
| Pack_4 | 0.9229 | 0.5483 | 100% |

Gate >0.95 frequency was 93.9–98.8% in A→B Pack_1–3, 66.4% in Pack_4; in B→A it was 4.7% in Pack_1, 99.6% in Pack_2, 6.1% in Pack_3 and 0.2% in Pack_4. This direction/Pack asymmetry is a diagnostic hypothesis for source→target mismatch, not a proven causal explanation.
- Средний target class-recall drop максимален у Analyte_3: 0.025340, всё ещё ниже 0.05; Analyte_5 drop 0.022777. Но class-recall guard сам по себе не компенсирует отсутствие target BACC gain.

Pack × direction BACC deltas (M20−M18):
| Контекст | Δ BACC |
|---|---:|
| Pack_1 A→B | −0.020561 |
| Pack_1 B→A | −0.008331 |
| Pack_2 A→B | +0.039447 |
| Pack_2 B→A | +0.002026 |
| Pack_3 A→B | −0.010390 |
| Pack_3 B→A | −0.010425 |
| Pack_4 A→B | +0.002368 |
| Pack_4 B→A | −0.011792 |

Target research criteria не выполнены:
- средний BACC gain ≥0.02 — FAIL (факт −0.002207);
- положительные Pack × direction contexts ≥5/8 — FAIL (факт 3/8);
- положительные Packs ≥3/4 — FAIL (факт 1/4);
- улучшение в обоих направлениях — FAIL (A→B +0.002716; B→A −0.007130);
- macro-F1 не ниже M18 — FAIL;
- положительные seeds ≥2/3 — PASS (2/3);
- class recall drop ≤0.05 — PASS;
- fallback integrity — PASS.

Итог M20: Research NO-GO. Production GO = false. M20 не заменяет M18 и не меняет production M0. Target BACC 0.90 не достигнут; gap M20 до 0.90 — 0.495925.

### Target-label, hash, checkpoint и fallback integrity

- 6/6 checkpoint SHA-256 совпали; reloaded inference — 0 differing predictions.
- M13, M20 и M20 fallback prediction files имеют по 15,462 строк каждый; missing/extra/duplicate — 0.
- Все prediction files были записаны и SHA-256 сохранены до доступа к labels; затем загружено 5,154 target labels. Labels в prediction files отсутствуют.
- Prediction SHA-256: M13 a0d1ccbc26607785a495b63966daadd168f75fa9b4af627c83ed3e17698df872; M20 120393b529bf31ed3ceae560cebfda57af7ebefa3db9f9227d62ec1aeaef9698; M20 fallback e963fb5239ff53a83a1443be687205649be5b0f7815682ee0e7653b3be84d511.
- Fallback tests all_missing, all_zero, coverage_025, coverage_075: по 15,462 rows, 0 mismatches — PASS.
- Strict zero-shot: source-only fit; target features открыты после source fit; target labels после hashes; target statistics/adaptation/few-shot не использовались.

### Локальные проверки и файлы

- test_m20_residual_humidity.py: 6/6 passed.
- Real-data smoke: PASS, source A 2,730 samples, 7 classes, 64 inference rows; target не использовался.
- M13/M18 preflight: PASS; M20 source preflight: PASS; M20 Final preflight: PASS.
- py_compile и git diff --check — PASS.
- Финальный audit: artifacts/m20_residual_humidity_gating_20261225/audit_summary.json; target decision: go_no_go_decision.json; source gate: source_cv/source_gate.json; independent integrity audit: source_cv/m20_postrun_audit.json; hashes/leakage/fallback: evaluation/.
- Код, checkpoints, raw data, feature CSV/cache и sample-level predictions остаются локальными; в Git ничего не staged/committed/pushed. Production M0/preprocessing/P8 defaults не менялись.

### Вывод и единственный следующий шаг

Post-hoc target и source CV diagnostics завершены; подробная хронология находится в docs/RESEARCH_WORKLOG.md. Target-диагностика не подтвердила gate как объяснение relative M20/M18 target gains. Source-диагностика выявила небольшой и неоднородный outer BACC прирост M20 (+0.003385), 34/72 положительных run/seed, парный баланс +20; inner BACC выше на +0.008017, но связь inner/outer deltas слабая (Spearman 0.2298). На момент этой записи следующей гипотезой был M21; его последующий исход Research NO-GO и source-only error-structure diagnosis описаны в разделах M21 ниже. Outer TEST использовать только как описательный анализ, не для подбора. Target labels не использовать для fit/selection; M18 оставить target research reference; production M0 не менять. См. experiments/exp020_source_cv_posthoc_analysis.md.

## Актуальное обновление — M18 Nested Source CV и Final (25.12.2026)

**Статус: COMPLETE. Research GO; Production GO = false.** Этот блок supersedes все более ранние промежуточные пометки ниже о том, что M18 Source CV выполняется, M18 Final ожидает допуска или Final ещё заблокирован.

### Nested Source CV — завершён

Протокол: `nested_pack_date_grouped_3fold_v1`; полный run, не smoke.

- M13 и M18: **72/72 outer metric rows** у каждой модели; M18 inner metrics — **216**. Метрики и prediction IDs/key parity совпадают между моделями; duplicate metric/prediction keys — 0.
- H-gate прошёл **12/12 fold в A→B и 12/12 в B→A** (минимум протокола — 6 на направление). Source gate — PASS; target data/labels на source этапе не использовались.
- Source CV mean BACC: M13 **0.437603**, M18 **0.587424**, Δ **+0.149821**. Mean macro-F1: **0.397099 → 0.557488**, Δ **+0.160389**. Наибольшее снижение class recall — **0.022850**, ниже порога 0.05.
- Final all-source H-signal gate также прошёл отдельно по направлениям: eta² A→B **0.339464**, B→A **0.393722** при threshold 0.01.

### I-01 schema/data gate и M18 Final — завершены

- Versioned feature schema: `m18_humidity_feature_schema_v2_h_available_contract`; 14-feature order validated; checkpoint schema v3.
- Отдельный rebuild реальных humidity features подтвердил **точное совпадение SHA-256** с CSV, использованным в Source CV: `ca49401f26f41242bf5f70202af1e1fc41bdc0858f58993774f7a0bea3ea0422`. Feature CSV не менялся.
- Final обучил шесть source-only моделей. Checkpoint hashes совпали; reloaded inference exact, различий в предсказанных классах — 0.
- Target Final: 24 run rows (4 Packs × 2 направления × 3 seeds). Mean BACC M13 **0.297723**, M18 **0.406282**, Δ **+0.108559**. Mean accuracy: **0.298662 → 0.404818**. Mean macro-F1: **0.243322 → 0.365621**, Δ **+0.122299**.
- Улучшение положительное во всех 4 Packs, обоих направлениях, всех 8 Pack × direction contexts и во всех 3 seeds. По class recall улучшились 6/7 классов; у air изменение **−0.003378** (небольшое снижение), новых collapsed classes нет.
- Порог целевого BACC **0.90 не достигнут**; расстояние от M18 — **0.493718**. Это сильный исследовательский прирост относительно M13, но не решение конкурсной задачи.

### Target-label / fallback / integrity audit

- M13, M18 и fallback prediction files имеют по **15,462** строк; уникальность ID и точное покрытие подтверждены до чтения labels: missing/extra/duplicate — 0.
- Все три prediction files были записаны и SHA-256 сохранены **до** чтения target labels. После этого загружено 5,154 target labels; labels в prediction files отсутствуют.
- Prediction SHA-256: M13 `a0d1ccbc26607785a495b63966daadd168f75fa9b4af627c83ed3e17698df872`; M18 `303cbf559ceed2543e647e336edffca53a43636c2eb86c447c00944ed99bcf6a`; fallback `dd21a28bfa922ed454ccf062ab462b4fe7944ea70eb9fff73cafd487db77c5dc`.
- Fallback validation passed для отсутствующей H-колонки, полностью отсутствующих humidity values, all-zero/constant humidity, частичного покрытия и отсутствия всех BME-колонок. В реальном primary target set humidity была доступна во всех строках, поэтому primary fallback не активировался.
- Все заранее объявленные research criteria — PASS. No target adaptation, target-statistics fitting или M2 в M18 Final не использовались.

### Проверки и решение

- `test_m18_humidity.py`: **9/9 passed**; ранее `test_nested_source_cv.py`: **5/5**, `test_target_label_access.py`: **8/8**; `py_compile` и `git diff --check` — OK.
- Production M0, production preprocessing и P8 defaults не изменялись. M18 остаётся research-only; **Production GO = false**.
- Raw data, feature CSV/cache, checkpoints и sample-level prediction files остаются локальными и не включались в Git.
- Полные локальные отчёты: `artifacts/m18_optional_humidity_transfer_20261224_nested_cv/audit_summary.json`, `go_no_go_decision.json`, `source_cv/autonomous_postrun_audit.json`, `source_cv/autonomous_pipeline_report.json`.



## Обновление I-01 — M18 humidity feature contract (24.12.2026)

**Кодовая ветка:** `fix/audit-corrections-20261224`; PR #5 открыт как Draft. Реализация опубликована двумя commits: `df03bcb` (единый CSV/parser contract и integration test) и `78aeabc` (полная inventory-запись при missing raw file).

### Что изменено

- `src/torch_native/m18_humidity.py`: добавлен общий `humidity_values_from_row()`; parser требует `h_available` и `humidity_available`, проверяет бинарные значения 0/1 и их согласованность; stale/malformed CSV отклоняется с явной ошибкой.
- `src/torch_native/m18_humidity.py`: versioned feature/checkpoint schemas и fail-closed validators; старый M18 checkpoint v2 без корректной версии/feature order явно несовместим и отклоняется.
- `scripts/build_m18_humidity_features.py`: builder записывает `h_available` в обычные и fallback-строки, включая missing raw file; inventory missing-file path теперь задаёт все три `column_present_H/T/P=False`. Builder теперь экспортирует `schema_version` в `humidity_feature_definitions.json` и использует канонический `HUMIDITY_FEATURES` из общего модуля.
- `scripts/run_m18_source_cv.py` и `scripts/run_m18_final.py`: обе реализации `humv()` делегируют общий parser.
- `tests/torch_native/test_m18_humidity.py`: добавлен integration test builder → serialized CSV → оба runner parser → 14-value vector → humidity tensor. Проверяются доступные H-данные, отсутствующие BME688 columns, all-zero H/T/P и missing sensor files; отдельно проверяется fail-closed поведение для stale/inconsistent schema.
- Сохранён порядок и размерность `HUMIDITY_FEATURES`: 14 признаков, `h_available` находится на индексе 13. Production M0/defaults не менялись.

### Локальная проверка владельца

Окружение: P5 clean venv, Python 3.12.1, PyTorch 2.16.0+cpu, Windows.

- `py_compile` пяти изменённых Python-файлов — успешно.
- `python -m unittest discover -s tests/torch_native -p "test_m18_humidity.py" -v` — **9/9 passed** after schema/checkpoint compatibility tests.
- `git diff --check` — успешно.
- Первый integration-test запуск выявил неполную inventory-запись missing-file path; исправление опубликовано в `78aeabc`, повторный запуск прошёл.

### Пересборка реальных humidity features

Пользователь локально запустил builder на manifest из `reports/competition_transfer_7class/measurement_manifest.csv` и raw data из локального каталога датасетов. Успешный запуск: 2 876 manifest samples/pairs, 5 752 sensor files/feature rows; Pack_1 — 1 586 sensor rows, Pack_2 — 830, Pack_3 — 2 050, Pack_4 — 1 286. Все 5 752 строки имеют `h_available=1` и `humidity_available=1`; missing/invalid availability rows — 0; duplicate (sample_id, sensor) keys — 0; A/B — по 2 876 строк. Builder inventory: все H/T/P columns присутствуют, 5 752 numeric-H records, all-zero/constant-H/disabled-sensor candidates — 0. Отчёт builder показал `H_delta_eta2=0.36601`; это descriptive feature diagnostic, не оценка predictive transfer performance.

Локальный output: `artifacts/m18_optional_humidity_transfer_20261224_i01_contract/`. Raw data и generated artifacts не добавлялись в Git; в Git фиксируется только агрегированная сводка.

### Статус и ограничения

**I-01 implementation, integration validation и explicit compatibility guard реализованы.** Добавлены `HUMIDITY_FEATURE_SCHEMA_VERSION = m18_humidity_feature_schema_v2_h_available_contract` и `M18_CHECKPOINT_SCHEMA = m18_optional_humidity_checkpoint_v3_feature_schema_v2`; builder пишет schema version и берёт порядок признаков из единого модуля. M18 Source CV/Final fail-closed отклоняют отсутствующую/устаревшую schema definition; Final checkpoint validator отклоняет старые v2/unversioned weights и проверяет architecture + точный 14-feature order. Новые focused tests — **9/9 passed**, включая builder→versioned schema и rejection старого checkpoint. Реальный M18 humidity CSV будет повторно сформирован с версией после завершения текущего Source CV; его SHA-256 должен остаться неизменным, чтобы подтвердить, что metadata-only versioning не изменило feature data. Старые M18 checkpoints и historical BACC 0.406691 не переиспользовать.

**Статус I-02:** полный M13 Nested Source CV и аудит завершены; матрица валидна (72 outer + 216 inner rows). Полный M18 Nested Source CV сейчас выполняется на том же M13 split protocol. M18 Final может стартовать только при полном 72-row matrix, совпадении split/metric/prediction keys, успешных H/source gates и реальной versioned schema rebuild с неизменным humidity CSV hash. M0 остаётся production/reference baseline.

---


## Реализация I-02 — nested Source CV для M13/M18 (24.12.2026)

**Кодовая ветка:** `fix/audit-corrections-20261224`; PR #5 остаётся Draft. M13 Nested Source CV завершён и прошёл post-run audit; M18 Nested Source CV запущен непосредственно на подключённом Windows PC через P5 clean venv. Local run сохраняет каждый fold/seed отдельным JSON record; отдельный local orchestrator ожидает завершения source CV, проверяет matrix/gates и условно запускает M18 Final только при полном GO. Target labels не используются на source этапе. Активный process был загружен до logging-only фикса raw `train_humidity_available_fraction`: его `history` поле может показывать 0 из-за стандартизации постоянного `h_available=1`; это не участвует в training, H-gate, metrics или fallback. Обновлённая функция считает исходный availability flag; `py_compile` и `test_m18_humidity.py` 9/9 повторно прошли.

### Единый протокол

Версия: `nested_pack_date_grouped_3fold_v1`.

- Outer folds сохраняют существующие 12 групп `(Pack, measurement_date)`. Для каждого fold все sample IDs held-out Pack/date образуют outer TEST, остальные source IDs — outer TRAIN.
- Внутри outer TRAIN строятся три deterministic inner folds по целым `(Pack, measurement_date)` groups: сортировка групп, round-robin назначение в validation buckets; sample-level random split не используется.
- Inner validation применяется только для early stopping / определения best epoch. Normalizer, class weights и M18 humidity scaler fit только на соответствующем inner TRAIN.
- При валидных трёх inner folds с полными семью классами выбирается lower median из трёх `best_epoch`.
- Если валидные inner folds построить нельзя (менее трёх групп или неполный класс в inner TRAIN/validation), используется predeclared fixed fallback **30 epochs**; причина записывается. Outer TEST не используется для выбора fallback.
- Модель переинициализируется и refit на полном outer TRAIN ровно выбранное число эпох; outer TEST не передаётся в training API и используется один раз после refit для scoring.
- M13/M18 используют одинаковые outer/inner group assignments и seeds. M18 повторно строит split и сравнивает его с M13 nested plan; mismatch останавливает запуск.
- M18 H_delta gate вычисляется отдельно на каждом outer TRAIN. Если gate не проходит, M18 не fit-ится на этом fold, а для этой outer TEST группы используется corrected M13 prediction. Global H diagnostic не влияет на nested fold selection; all-source gate сохраняется для допуска последующего all-source M18 Final.
- M13 runner откладывает загрузку target cohorts до завершения nested Source CV и all-source M13 fitting. M18 Final откладывает target cohort loading до завершения source-only M18 fitting.

### Изменённые файлы

- `src/torch_native/nested_source_cv.py` — protocol constants, deterministic grouped splitter, validation/fallback metadata, lower-median epoch selector.
- `tests/torch_native/test_nested_source_cv.py` — проверки group integrity, отсутствия outer TEST в inner splits, deterministic assignment, incomplete-class fallback, epoch selector и invalid partitions.
- `scripts/run_m13_multipack_source_training.py` — Pack/date metadata, outer/inner plan manifest, inner tuning, lower-median epoch selection, outer TRAIN refit, untouched outer TEST scoring; target loading deferred until after source fitting.
- `scripts/run_m18_source_cv.py` — same split protocol as M13, split/key parity guards, per-outer-TRAIN H gate, nested M18 tuning/refit/scoring, fail-closed rejection of stale non-nested run JSON, explicit all-source Final gate artifact.
- `scripts/run_m18_final.py` — requires M13 `nested_cv_plan.json` with expected protocol version and points to new M13 output directory by default; target loading is deferred until M18 source fit/checkpoints are complete.
- `scripts/build_m18_humidity_features.py` — supports explicit `--out`, defaults to the new nested M18 output directory, and does not read class labels during feature extraction.
- `src/torch_native/target_eval.py` — label-free target IDs/feature metadata and explicit post-hash target-label reader.
- `scripts/preflight_m13_nested_source_cv.py` — no-training local preflight of source batches, 24 outer plans, inner folds, P5 ID inventory and 72-row expected matrix.
- `tests/torch_native/test_target_label_access.py` — covers label-free ID/feature-metadata outputs, exact post-hash label mapping and fail-closed missing/unknown labels.
- `configs/m13_multipack_source_training.json`, `configs/m18_optional_humidity_transfer.json` — nested protocol and gate policy predeclared; historical non-nested M18/M13 Source CV values labelled non-independent and excluded from corrected baseline comparison.

### Новые output directories (локальные, не добавлять в Git)

- M13: `artifacts/m13_nested_source_cv_20261224/`
- M18 humidity + Source CV + subsequent Final: `artifacts/m18_optional_humidity_transfer_20261224_nested_cv/`

### Дополнительные safeguards I-02

- Final all-source M13 model per direction/seed is refit for the lower median of that direction/seed's nested outer-fold `refit_epochs`; these epoch counts originated from inner validation only. The previous unconditional 30-epoch all-source refit is no longer used (30 epochs remains only the declared fallback for invalid inner CV).
- M18 Final follows the same selection rule using outer folds whose outer-TRAIN H gate passed; the selected epochs and contributing fold IDs are written to `source_cv/final_all_source_refit_epochs.json` and checkpoint metadata.
- M18 source GO additionally requires available/reliable H-signal eta-squared to pass on at least 6 of 12 outer TRAIN folds independently for A→B and B→A. The eta calculation excludes unavailable or low-reliability humidity rows. The all-source Final H gate is also checked separately by direction.
- M18 Source CV and M18 Final stream/filter humidity CSV rows by the exact source `(sample_id, sensor)` set before fit; M18 Final loads only the target humidity subset after all source-only M18 models are trained and checkpointed. Target humidity is not part of inner/outer fit or source gate.
- New `src/torch_native/target_eval.py` separates target-ID/technical-metadata access from label extraction. M13 reads measurement metadata/eligibility without class fields, then extracts `run_type` only for sample IDs selected into the source TRAIN plan; rows outside that source ID set do not have `run_type`/`class_label` extracted. M13 target cohorts construct a label-free `PairedTransferPlan`; the target feature manifest is streamed using only sensor paths/date/status/version, without extracting `class_label`. M13 validates full M0/M2 prediction coverage for every evaluation ID/seed before opening labels. M18 validates P5 ID coverage plus M13/M18/fallback prediction coverage for every evaluation ID/seed before opening labels. M13 and M18 read target class labels only after prediction artifacts are written and SHA-256 hashes persisted; exact `(pack, direction, sample_id)` label coverage and canonical class names are validated.
- `scripts/build_m18_humidity_features.py` now reads only `sample_id`, Pack, date and raw file paths from the measurement manifest; it does not read `class_label` and no longer writes a class-separability report during feature build. M18 source diagnostics use source-only labels and source humidity rows.
- The historical per-Pack Source CV mean is now retained as a descriptive diagnostic only; it is no longer compared against nested Source CV to decide M13 GO.

### Проверка / ограничения

- Локальная проверка владельца после schema/checkpoint hardening: `py_compile` пяти изменённых M18 files — успешно; `test_m18_humidity.py` — **9/9 passed**; test suite проверяет schema version, exact feature order и rejection старого checkpoint v2. Ранее: `test_nested_source_cv.py` — **5/5**, `test_target_label_access.py` — **8/8**; `git diff --check` и `git diff --check origin/main...HEAD` — успешно.
- Ошибка первого M18 integration-test запуска устранена: builder принимает явный `argv`, тест вызывает `main([])` (commits `7ccb59d`, `d6c8049`).
- Добавлен `scripts/preflight_m13_nested_source_cv.py`: локально проверяет source cache/manifest availability, source tensor/metadata alignment, все 24 direction/fold plans, outer TEST class coverage, inner-fold validity/fallback, 72 expected metrics и P5 evaluation ID inventory. Он не обучает модель, не загружает target features и не читает target labels.
- Preflight владельца: **`PREFLIGHT_PASS`**; 12 outer folds, 24 direction/fold plans, 3 inner folds на каждый план, 0 fixed-epoch fallbacks; source rows A→B — 2 730, B→A — 2 849; P5 evaluation IDs — 5 154.
- Полный M13 run: **COMPLETE**, `smoke=false`, runtime 1 783.108 s; outer metrics — **72/72**, inner metrics — **216/216**. Directional source BACC: A→B **0.414893**, B→A **0.460313**, overall **0.437603**.
- Post-run protocol audit: duplicate metric keys — 0; invalid protocol rows — 0; `outer_test_used_for_selection=true` — 0; fallback rows — 0. Target-label audit: 5 154/5 154 labels, 30 924/30 924 prediction rows, `target_labels_loaded_after_prediction_hash=true`, target labels absent from prediction CSV.
- Predictions SHA-256 recorded by runner and independently re-hashed via locally composed PowerShell path: `8a9e4adee6661e2211652053c923ca18c4c4c2a3213e49124c5267fd4c5da99d`; exact match confirmed.
- M13 target comparison: M0 BACC **0.297723** vs P5 **0.260567** (Δ **+0.037156**); M2 BACC **0.300779** vs P5 **0.292416** (Δ **+0.008363**). M0: positive across 3/3 seeds and 5/8 contexts, both directions, all four Packs; worst class-recall delta **−0.070208**. `Analyte_2` (−0.005740) and `Analyte_5` (−0.018821) are both slightly below P5 M0. Predeclared M13 research GO is **NO-GO** because M2 gain is below +0.02 and A2/A5 are both worse; production GO remains false. M13 M0 result remains a useful research comparator, not a production change.
- M13 pooled source loading has asymmetric exclusions worth retaining in interpretation: Pack_3 B — 1/1 025 unsupported; Pack_4 A — 138/635 excluded (137 `no_feature_support`, 1 absent manifest row); Pack_4 B — 18/635 unsupported. All 24 outer plans still retained seven classes.
- M18 Nested Source CV is running as a separately predeclared test of whether humidity improves the corrected M13 baseline; it does not require M13's pooled-research GO to be true. Feature build completed: 5,752 rows; duplicate `(sample_id, sensor)` keys — 0; invalid availability flags — 0. Source runner filters to exact source keys and verifies M13/M18 split and prediction-key parity. A post-run orchestrator performs an isolated versioned real-data rebuild and requires the humidity CSV SHA-256 to remain identical before M18 Final is considered.
- M18 Final/target evaluation remains blocked until M18 nested source gate passes and the separate I-01 feature-schema/checkpoint-compatibility gate is explicitly closed. Do not reuse historical M18 checkpoints or historical non-nested metrics.
- Focused validation by owner: `py_compile` OK; `test_nested_source_cv.py` 5/5, `test_target_label_access.py` 8/8, `test_m18_humidity.py` **9/9**; `git diff --check` OK. The latest one-line availability-diagnostic correction was separately recompiled and the 9-test suite passed again. M0 production/reference baseline, production preprocessing and P8 defaults unchanged. M0 production/reference baseline, production preprocessing and P8 defaults unchanged. Raw data, feature caches, checkpoints and sample-level predictions are not committed.

**Текущий локальный процесс:** M18 Nested Source CV выполняется; каждый завершённый fold/seed сохраняется атомарно в `source_cv/runs/`. `m18_autonomous_pipeline_20261224.ps1` ожидает завершения процесса, независимо проверяет 72/72 metric keys, prediction ID parity и inner-metric coverage (ровно 3 inner rows на каждый gate-positive direction/fold/seed; gate-negative runs не обучаются и inner rows не создают). Он также проверяет H/source gates. При source NO-GO Final пропускается; при GO builder rebuild выполняется в отдельной validation directory, сравнивается SHA-256 humidity CSV, versioned schema переносится только при exact hash match, после чего запускается M18 Final. Скрипт локальный/untracked, не включать в Git.

---

## Актуальный статус EXP-014 — 22.12.2026

**Рабочая ветка:** `exp014-domain-shift`; код и M6–M12 research modules опубликованы отдельной веткой. **PR #3:** Draft, target `main`; не слит. На момент проверки branch head `46d917e`, `main` — `8761af4`; ветка содержит 2 коммита сверх общей точки и отстаёт от `main` на 19 коммитов. Нужна отдельная безопасная синхронизация до merge.

- **M9:** metadata/leakage audit не выявил сильного metadata-only shortcut; tested UDA и fixed one-analyte corrections не дали принятого универсального strict-zero-shot улучшения. M6 остаётся отдельным supervised few-shot режимом.
- **M10:** 255 physics-aware features повышают same-sensor date-OOF LDA до `0.5901`, но full strict cross-sensor LDA даёт `0.2399` против M0 `0.2581`. R1/R2-only `0.2704` сопровождается снижением Air recall до `0.413` против `0.819` у M0. Research-only.
- **M11:** cross-Pack PDS best mean `0.1541`; shuffled-pair control `0.1520`; `0/24` контекстов лучше M10 baseline. NO-GO для проверенной постановки.
- **M12:** M0+M10 equal-weight soft voting достиг `0.2832` на общей выборке (`+0.0255` к M0 `0.2577`), улучшил `7/8` контекстов, но снизил mean A5 recall на `0.060`. Ни один ансамбль не проходит заранее заданный GO-критерий. M7 soft probabilities отсутствуют; one-hot fallback является только диагностическим.
- **M12 audit caveats:** oracle `0.505` относится только к label-aware выбору среди готовых hard argmax и не ограничивает soft probability fusion. Полнота OOF и независимая оценка temperature должны быть проверены nested date-held-out процедурой; текущая полная проверка M12 на локальном cache после hardening ещё не выполнена.
- **Production:** M0 остаётся primary strict zero-shot baseline; production preprocessing, checkpoints, P8 default и inference не менялись. Raw measurements, caches, checkpoints и sample-level predictions остаются локальными.
- **Следующий шаг:** завершить M12 code hardening, прогнать focused tests в Windows clean venv, затем выполнить детерминированный M12 inference/audit без retraining. После этого отдельно синхронизировать exp014 с актуальным main.

Подробная сводка и ограничения: `docs/EXP014_M9_M12_RESEARCH_SUMMARY.md`.

## Актуальный статус проекта — 21.12.2026

**Кодовый baseline:** commit 333829e (P4 runtime/scripts/tests); **публикация P4/P5 отчётов:** commit 5115a4c; последующие изменения этой ветки — документационная синхронизация. **PR #1:** открыт как Draft из exp011-model-development в main; main не обновлялась.
**Последний code commit:** 333829e (P4 runtime/scripts/tests); **последний documentation/report commit:** 5115a4c.
**PR #1:** открыт как Draft из exp011-model-development в main; main пока не обновлялась.

- **P4 завершён:** полный 7-class source-domain CV (48 runs) и strict zero-shot transfer evaluation (32 runs), 0 errors. Агрегированные отчёты, метрики, confusion matrices и Pack_4 diagnosis опубликованы в Git.
- **P5 завершён:** compliant clean venv Windows 11 x64 + Python 3.12.1 (torch 2.16.0+cpu, NumPy 2.5.5) прошёл проверки; Python 3.10.20 — только дополнительная диагностика ниже официального минимума. Clean evaluation и P4 совпали по метрикам и SHA-256 prediction/summary outputs.
- **Pack_4:** пять проверенных no-support records теряют общий температурный support на пересечении трёх фаз. Это подтверждённая особенность данных при no-extrapolation policy; preprocessing не ослаблялся.
- **Модель:** MLP — provisional default по source CV (mean BA 0.4318 против CNN 0.4023), но target transfer остаётся слабым (primary target mean BA около 0.2581); финальный победитель не объявлен.
- **Локально не коммитятся:** raw CSV/датасеты, feature caches, virtual environments, checkpoints и sample-level prediction CSV. В Git опубликованы code, tests, configs и агрегированные отчёты.
- **P6 (updated 2026-12-21):** Organizers confirmed that unlabeled target data and few-shot calibration are permitted as separately reported modes, not strict zero-shot. Open questions remain: BA aggregation (Q11), source-held-out/target calibration/evaluation split (Q15), A/B physical mapping, TEST composition, timebase/gap, and UserLabel-to-p1/p2/p3 mapping. See docs/ORGANIZER_QA_REGISTER_2026-12-21.md, docs/ORGANIZER_MEETING_2026-12-21.md and docs/ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md.
- **P7 follow-up (21.12.2026):** расширен `scripts/predict_7class_checkpoint.py` режимами M0 (default strict)/M2 (unlabeled target-batch z-score)/M3 (one-analyte few-shot, calibration rows excluded), добавлены `src/torch_native/p7_inference.py`, `tests/torch_native/test_p7_inference_modes.py`, `notebooks/p7_inference_modes.ipynb`; CPU smoke cache/raw, M0 совпал с P4 baseline. ADC ablation Pack_2/Pack_4: exclude vs clip — support Pack_2 −17.7%/−22.8%, Pack_4 без изменений; separability почти без изменений; BA mixed (P2 A→B MLP +0.9 pp, CNN −3.7 pp; P4 A→B CNN −0.7 pp; P2 B→A/P4 B→A нейтрально) → production не менялся. Raw→cache consistency: 112/112 rebuild exact, 0 mask/phase/grid/channel/direction mismatches; raw/cache eta² различаются из-за unaligned all-row vs selected-sweep masked grid. Отчёты — `reports/p7_followup_adc_inference_20261221/`.
- **P7 sweep-matched raw root-cause (21.12.2026, та же ветка):** на всех eligible sample IDs Pack_2/Pack_4 (900 пар, 1800 raw-файлов) raw, построенный на тех же production sweeps, grid 168–395/100 и masks, совпадает с cache: heating R1/R2 eta² Δ≤0.0023, sample-level Pearson 0.9986–0.99997; raw all-row P7-A воспроизведён (0.290–0.318 / 0.074–0.069 / 0.154–0.248 / 0.729–0.632). Расхождение raw/cache объясняется **preprocessing/alignment** (выбор sweeps + temperature alignment + общие masks), а не физической инверсией сенсоров, Butterworth/cubic или ADC; на matched production-сегментах порядок сенсоров сохраняется (Pack_2 A≫B, Pack_4 A>B). Production pipeline/ADC/model/inference не менялись; M0 — default. Отчёт: `reports/p7_followup_sweep_matched_20261221/report.md`; root-cause закрыт, следующий шаг — финализация submission.
- **P8 Competition Submission (21.12.2026, та же ветка):** пакет `submission/` готов к локальному запуску: `P8_SUBMISSION.ipynb` (M0 default; M2/M3 explicit optional; optional training или existing checkpoint → raw files → transfer → predictions CSV + metadata + run manifest), `run_p8_inference.cmd`, `run_p8_training.cmd`, `README.md`, `SUBMISSION_READINESS_REPORT.md`, `verification/`. CPU smoke clean venv Python 3.12.1/torch 2.16.0+cpu, offline: notebook code cells (Jupyter отсутствует; sequential cell runner, не Jupyter kernel) default M0 14/14; full 2-epoch Pack_2 MLP training + M0/M2/M3 (14/14, 14/14, 12 + 2 calibration excluded); multi-run A/B M0 14/14; CMD M0/M2/M3, training и inference с новым manifest — exit 0. Production preprocessing/ADC/model/inference не менялись; commit/push не выполнялись. Отчёт: `submission/SUBMISSION_READINESS_REPORT.md`; финальный audit: `submission/P8_FINAL_AUDIT.md` (raw 8/8, training/source-only/class order PASS, sample-ID uniqueness/metadata PASS; Jupyter-kernel execution NOT VERIFIED — Jupyter отсутствует, code cells проверены cell runner). Следующий шаг — финализация submission.
- **M6 supervised few-shot (21.12.2026, та же ветка):** Stage 1: same-sensor LODO OOF BACC 0.25–0.61 (max Pack_3 B MLP 0.605; Pack_4 0.25–0.35), cross-sensor ниже target-sensor ceiling на 4–34 pp → feature/classifier ceiling + sensor domain shift. Stage 2 (MLP, 4 Packs, K=1/3/5 all 7 classes incl air, 3 repeats, 3 checkpoint seeds for head/prototypes): **M6_head K=5** best — mean 0.3498 vs M0 0.2553 (+9.45 pp), 7/8 contexts positive, 6/8 contexts improved in all 9 seed×repeat runs; A1/A2/A3/A4/A6 improve, A5 drops; Pack_4 B→A unresolved; prototypes 0.3301; last_block 0.2999 (seed42 only). M4 K5 .2912/M5 .2701; 0.8 not reached; production/P8 unchanged; M0 default, M6 non-strict optional. Reports: `reports/m6_supervised_fewshot_20261221/`; code/config: `scripts/run_m6_supervised_fewshot.py`, `src/torch_native/m6_fewshot.py`, `configs/m6_fewshot.json`.
- **M7 Feature Representation Improvement (21.12.2026, та же ветка):** compact cache-derived 250-feature representation (shape/relative/mask; common rules). Same-sensor date-grouped OOF: `all` mean .4705 vs baseline MLP .4400/CNN .4070 (+3.05 pp; best .690); Pack_4 neutral (.290 vs .298); Analyte_5 .324 vs .219, Pack_4 A5 .340 vs .115; A3/A4 slightly down. Transfer same P7/M6 splits (K=3/5, 3 repeats, 3 seeds): M7+M6_head K5 mean .3825 vs old M6 .3498 (+3.27 pp; 6/8 contexts better); Pack_4 A→B .323 (+.062), B→A .307 (+.140); A5 +.044 vs old M6, A1 −.107; strict M7 M0 .2067 vs .2553 (−4.86 pp). 0.8 not reached; partial improvement, M7 research-only; production/P8 unchanged; M0 default. Reports: `reports/m7_representation_20261221/`; code/config: `src/torch_native/m7_features.py`, `scripts/run_m7_same_sensor.py`, `scripts/run_m7_transfer.py`, `configs/m7_representation.json`.
- **M8 phase-preserving multi-view (21.12.2026, та же ветка): NEGATIVE pilot, stopped.** Pack_4 only; raw phase views (purge/analyte/air-post-purge/heating/cooling) + multi-view model; same-sensor date folds (6 folds, 0 overlap): CE .258, SupCon .231, metric .250, pair-aware .207 vs M7 .290 / MLP .298; A5 improves (.404–.436) but A1/A2/A4 collapse; transfer and M6 K=5/10/20 not run per stopping rule; production/P8 unchanged; no commit/push. Report: `reports/m8_phase_multiview_20261221/`; code: `scripts/build_m8_phase_features.py`, `src/torch_native/m8_multiview.py`, `scripts/run_m8_same_sensor.py`, `scripts/run_m8_pair_aware.py`, `configs/m8_multiview.json`.
- **P7 (21.12.2026, та же ветка):** выполнен P7-A raw-trace/phase/temperature/ADC root-cause для Pack_2 B и Pack_4 и P7-B сравнение M0–M5 на shared post-calibration cohort. P7-A: Pack_2 B теряет class-separating heating signal уже в raw phase means (R1/R2 eta² .074/.069 vs A .290/.318), с ~9–11% ADC out-of-range R1/R2 и ~70% R11/R12 missing; Pack_4 — 100% R11/R12 missing, M_feature 1.6–1.7%, common temperature support 2.4%; raw/cache separability Pack_4 расходятся, physical vs preprocessing не разделено. P7-B: M0 strict MLP .2553/CNN .2419; M2 .2860/.2947; M4 K=2–3 MLP source-only .2957–.2970; M3 one-analyte ~.279–.284; M1 ~.12–.13 (провал); M5 .264–.270 (не upper bound). Pack_2 A→B: M0 лучший, M2 сильно ухудшает air recall. Отчёты и код — `reports/p7_root_cause_adaptation_20261221/`, `configs/p7_adaptation_protocol.json`, `src/torch_native/adaptation_protocol.py`, `tests/torch_native/test_p7_adaptation_protocol.py`. Production preprocessing/model/inference не менялись; артефакты не закоммичены.
- **EXP-014 (21.12.2026, ветка `exp014-domain-shift` от `a8d5fc0`):** выполнена диагностика провалов и domain shift на 3 seed / 96 группах; отчёты и воспроизводимые скрипты — в `reports/exp014_domain_shift_research_20261221/`. Причины: class-specific domain shift (air стабилен, analytes сдвигаются), потеря class separability в Pack_2 B и Pack_4, крайне низкий support Pack_4. Strict zero-shot универсального улучшения не дал: MLP/CNN per-sample transforms, clipping, ensembles и source-only не устойчивы; MLP остаётся provisional default. Отдельный не-strict target-batch zscore даёт CNN primary mean BA 0.2958 (+5.37 pp, 7/8 контекстов), source-only CNN 0.3011 (+6.56 pp, 7/8), но ухудшает Pack_2 A→B, требует unlabeled target batch и разрешения организаторов. Production preprocessing/model/inference не менялись; новые артефакты и checkpoints seed 43/44 остаются локальными/uncommitted.
- **Среда:** P5 зафиксировал Windows 11 x64 и Python 3.12.1 — обе характеристики соответствуют допустимой среде и минимуму Python. Обучение/проверка выполняются локально, внешние сервисы запрещены. Пользователь подтвердил установленную RAM 32 GB — ровно в пределах официального лимита. Ассистент не выполнял независимый hardware inventory; peak memory процесса отдельно не измерен. Ubuntu runtime не проверялся; Linux не обязателен, так как Windows разрешён.

## Исторические инженерные checkpoints — 20.12.2026

> Ниже сохранён журнал на момент соответствующих локальных checkpoints. Любые старые формулировки «локально/не закоммичено» и прежние следующие шаги superseded актуальным snapshot выше; история экспериментов не переписывается.

**Ветка:** exp011-model-development
**Последний локально проверенный P3 code HEAD:** 910ebdb10618f097101f9afd129bd7639a8e9dd9

- **PT-004H source-only workflow интегрирован.** На code HEAD 539accb56fc8f307be5d3ec599839358eafa6099 пользователь подтвердил py_compile, focused source-only workflow **6/6 OK** и полный tests/torch_native **272/272 OK**. Эти результаты получены из Windows CMD лога пользователя.
- **P3 seven-class metadata manifest/source-fold preflight выполнен локально на HEAD 910ebdb.** py_compile для manifest builder/test завершился успешно; test_manifest_protocol.py — **3/3 OK**; read_source_train_plans() построил 12 планов непосредственно из новой локальной папки reports/competition_transfer_7class.
- Сгенерированный manifest содержит **2 876** candidate paired rows; **2 868** primary-CV rows; **429** supervised air rows; **8** sparse-date exclusions (Pack_4 / 2026-10-22); **197** retained quality warnings; **12** date folds. В каждом fold TRAIN и TEST содержат 7 классов.
- Реальные SourceTrainPlan sizes (TRAIN): Pack_1 — 624, 426, 536; Pack_2 — 228, 187; Pack_3 — 933, 662, 675, 805; Pack_4 — 560, 332, 378. Во всех 12 планах семь Pack-scoped классов, TRAIN не включает sample IDs из своего held-out test_date.
- Candidate exp mapping из manifest: Pack_1 exp150↔exp151 (793), Pack_2 exp161↔exp165 (415), Pack_3 exp167↔exp168 (1 025), Pack_4 exp171↔exp172 (643). Это кандидат по текущим metadata, не organizer approval и не подтверждённое направление sensor A/B.
- Исправлен bug вывода manifest_report.md: генератор пишет реальные переводы строк; regression test проверяет многострочный Markdown и source-plan compatibility.
- Папка reports/competition_transfer_7class/ — локальный untracked output пользователя. Не удалять, не перезаписывать и не включать в Git без отдельного решения пользователя.
- **Историческая запись P3/P4:** 20.12.2026 были построены local-кэши по четырём Pack и выполнен полный 7-class evaluation (48 source-CV + 32 strict-transfer runs, 0 errors). На момент первоначальной записи агрегированные отчёты ещё были локальными; они опубликованы коммитом 5115a4c в exp011-model-development. Raw/cache outputs остаются локальными.
- **Bounded real-data cache smoke (PT-004F/G) и full cache (20.12.2026):** smoke 4 pairs / 8 files: 8/8 technical feature-ready, 3 eligible pairs and 1 no_feature_support pair (Pack_4 A). Full primary cache: Pack_1 793, Pack_2 415, Pack_3 1 024, Pack_4 485 eligible pairs (Pack_4 149 no-support pairs); full cache/transfer выполнены, не «не запускались».
- Preprocessing и configs/pt004_provisional_pipeline.json остаются **PROVISIONAL**; полная numerical parity с закрытым organizer transform code не заявлена. Compensation air−p2 и interpolation R cubic → G=1/R определены официальным baseline.
- **Текущий P6 приоритет:** получить ответы на открытые вопросы Q11 и Q15 (BA aggregation и held-out/deferred test), уточнить физическое соответствие experiment A/B, а также закрыть engineering questions по Timestamp cadence/gap и UserLabel→p1/p2/p3. Pack pairs уже подтверждены Q14. Актуальные вопросы и draft письма — в organizer follow-up; письмо ещё не отправлено.
- Timestamp gap cutoffs 1 000/500 ms остаются provisional/diagnostic-only; Q10 BME/environment permission уже закрыт. Full cache/training выполнены на CPU в пределах минут; официальная агрегация BA₁/BA₂ не выполнялась.
- Read-only BME/environmental audit остаётся отдельной последующей задачей.

## P1 grouped phase segmentation — завершён 19.12.2026

- Full-data read-only timestamp-gap audit: 6 021/6 021 accepted CSV; interval distributions and candidate threshold effects split by Pack, sensor A/B and phase; maximum within-phase gap 7 600 ms. Detailed reports: [phase gap audit](../reports/pt004d_phase_timestamp_gap_audit_20261219.md) and [feature-ready policy audit](../reports/pt004d_feature_ready_gap_policy_audit_20261219.md).
- Full-data segmentation policy comparison: conservative 10× nominal median cadence (Pack_1–3: 1 000 ms; Pack_4: 500 ms; UNMAPPED: 510 ms) retains 6 020/6 021 sensor files and 2 875/2 876 paired measurements. One Pack_4 sensor-A Analyte_6 file is correctly flagged after segmentation changes from 3 to 8 continuous segments.
- Numeric preservation: segmentation returns the complete original grouped sequence; synthetic tests assert exact input/output group and numeric-record equality, including annotation interruptions. Independent raw-numeric preservation audit previously found 0 mismatches over 13 855 216 timestamp groups. No feature cache, training or inference was performed.
- The 10× cutoff remains a provisional diagnostic policy; it is not an organizer-confirmed production default. See [P1 closeout](P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md).


## P2.3 phase/sweep engineering synchronization — опубликована 19.12.2026

- Unknown nonempty phase labels теперь нормализуются в `AMBIGUOUS` с `phase=None`, `cycle=None`, raw label и `UNKNOWN_PHASE_LABEL`; numeric payload сохраняется.
- Cooling/heating имеют раздельные статусы `READY / TOO_SHORT / MISSING`; короткие 2–3 sample bounds остаются для диагностики и не считаются interpolation-ready. Eligibility threshold связан с `interpolation_min_points=4`.
- Measurement gate требует ровно `purge → analyte → air`, один normalized Cycle, оба READY sweeps в каждом из трёх blocks.
- `PreprocessingSpec` обновлён до schema v2, default tie-break `earliest` входит в fingerprint. Production gap cutoff остаётся явным параметром без default.
- Regression tests добавлены/обновлены; пользователь подтвердил полный `tests\\torch_native` прогон **241/241 OK (5.982 s)** после синхронизации P2.3-кода. Пользователь также подтвердил успешный `py_compile` изменённых preprocessing source modules и P2.3 test modules (20.12.2026).
- **P2.3 bounded full-data readiness differential audit выполнен 20.12.2026:** все 6 021/6 021 accepted files и 2 876/2 876 manifest pairs оценены под baseline без practical gap cutoff и под шестью candidate multipliers; 0 file errors, 0 normalization rejects. Baseline без practical cutoff: 6 021 files / 2 876 pairs ready. Newly lost files/pairs: 1.5× — 2 593 / 1 443; 2× — 680 / 646; 3× — 24 / 23; 4× — 16 / 16; 5× — 13 / 13; 10× — 1 / 1. Подробный Pack × policy breakdown: [P2.3 gap-policy audit](PT004D_GAP_POLICY_AUDIT_2026-12-20.md). 10× остаётся diagnostic-only; production threshold не выбран.
- **Exact-gap inspection completed 20.12.2026:** updated inspector ran on all **24/24 affected files**, found **30 unique same-phase/Cycle Timestamp-gap events** (cumulative policy counts: 3× 30, 4× 20, 5× 17, 10× 5), with **0 consistency mismatches** against `added_segments_by_phase` and **0 file errors**. Relative gap bands: 10 events in (3×,4×], 3 in (4×,5×], 12 in (5×,10×], 5 above 10×. User confirmed full suite **245/245 OK (9.591 s)** after CLI import fix. Aggregate report: [exact Timestamp-gap inspection](PT004D_GAP_CASE_INSPECTION_2026-12-20.md). Пользователь предоставил и проверил все 30 точных строк: 199–7 600 ms; распределение по Pack/sensor/phase и UTC/source-line границы опубликованы в [exact-gap inspection report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md). Все 5 событий >10× находятся в одном Pack_4 sensor-A Analyte_6 файле (3 analyte + 2 air); это не определяет физическую причину пауз. Production cutoff по-прежнему не выбран.
- No feature cache, training or inference. Остальные blockers P2.2/P2.4 и official preprocessing parity остаются open.

## PT-004H — sensor-level eligibility and model mask guard (20.12.2026)

- Implemented independent sensor cache records in sensor_feature_manifest.csv; source-only loaders can use any eligible A or B record even when the opposite sensor failed technically or has no_feature_support.
- The paired feature_manifest.csv remains strict: both A and B must be technically ready and classification-eligible. This preserves the synchronized zero-shot evaluation cohort.
- New load_sensor_source_train_batch filters only the selected sensor, gets labels from FoldPlan, and requires all seven classes to remain.
- Mask-aware MLPClassifier.forward rejects any sample with an all-false M_feature; direct inference inherits the guard.
- Regression tests were added for asymmetric sensor outcomes and empty-mask model calls. Исходная PT-004H implementation committed (`a867f16`, `3a54f7b`); follow-up integration and runtime validation — ниже. Preprocessing remains provisional and official parity is not claimed.

## PT-004H follow-up — source-only workflow integration (20.12.2026, provisional)

- **Standard source TRAIN plans:** `source_plan.py` adds `SourceTrainPlan` and builders from the full measurement manifest / original fold assignments, without requiring `feature_manifest.csv`. Full source plan (`build_source_train_plan_from_measurements`), leave-one-date-out plans (`build_lodo_source_train_plans`), and fold-derived plans (`read_source_train_plans`/`build_source_train_plans_from_fold_assignments`) preserve all 7 classes. Historical six-class folds add only unassigned rows explicitly identified as eligible air controls (`run_type=air`, `excluded_reason=control_only_not_supervised_class`). A sparse-exclusion reason removes the entire Pack/date from source plans, including any air control on that date; unknown or empty eligibility metadata fails closed. Unassigned primary-eligible supervised non-air rows indicate an incomplete split and are rejected. Labels come from the validated measurement manifest / fold TRAIN rows; `sensor_feature_manifest.csv` remains label-free.
- **Source loader + real workflow:** `load_sensor_source_train_batch` accepts `SourceTrainPlan` or `FoldPlan`, loads only the chosen sensor from `sensor_feature_manifest.csv`, includes eligible unpaired source records, skips missing/no-support rows, and re-checks all seven classes after filtering. `run_paired_transfer_inference` now supports source-only mode; `run_source_only_paired_transfer_inference` is the explicit standard source-only entrypoint, and `evaluate_source_only_paired_transfer_result` scores against the paired target plan. Results expose `source_sample_ids` and `source_plan_id`.
- **Target strictness / isolation:** target TEST remains strictly paired from `feature_manifest.csv`; `build_paired_transfer_plan` optional `target_dates` filters paired rows for fold test dates and rejects missing/excluded dates. Unpaired sensor records never enter target plans/evaluation. The runner loads target features/masks only after source fit; source-only workflow tests verify event order and exact model/normalizer equality with direct source-only training (no target leak).
- **Проверки на HEAD 539accb56fc8f307be5d3ec599839358eafa6099 (20.12.2026):** базовые результаты на 933e0ba (4 integration tests; 270/270 full suite) являются историческими. После review fixes пользователь выполнил py_compile трёх source/test файлов, focused test_source_only_workflow **6/6 OK** и полный tests/torch_native **272/272 OK**. Это пользовательские результаты из Windows CMD лога, а не независимый запуск ассистента. Full cache/training не запускались.
- **Открыто:** production/organizer preprocessing policies, окончательный Pack-specific A/B channel subset и подтверждение official mask-aware input contract/parity; full cache/training; BA новой реализации не измерялась. Локальная Windows runtime verification PT-004H review fixes подтверждена пользовательским логом: py_compile и tests 272/272 OK на code HEAD 539accb.

## PT-004H Pack_4 no_feature_support root cause (20.12.2026)

- Проверены все пять записей из smoke `7class_28` с `shared_support_true_counts=[0,0]`: `Pack_4__Analyte_1__20261019_191139:A`, `Pack_4__Analyte_3__20261019_192217:A`, `Pack_4__Analyte_4__20261019_210321:A`, `Pack_4__Analyte_4__20261019_210321:B`, `Pack_4__Analyte_5__20261019_190824:A` (команда `scripts\diagnose_pack4_support.py`, отчёт `reports\pt004h_pack4_support_diagnosis_20261220.json`).
- Причина однозначно одна: support теряется на этапе **common temperature mask** — пересечение температурных интервалов `purge ∩ analyte ∩ air` пусто в обоих направлениях (`loss_stage=three_phase_temperature_intersection_empty`). Это не segmentation, не выбор sweep, не Butterworth, не monotonicity, не интерполяция и не R1/R2.
- Подтверждения по всем пяти: `feature_ready=true`, 3 сегмента и phase order `purge, analyte, air`; в каждом phase/direction есть валидный cooling/heating sweep, `kept_n == raw_group_count` (monotonicity ничего не удалила), per-phase temperature support 11–45 grid points; raw R1/R2 — 100% valid, 0 missing/out-of-range/ADC; max gap внутри sweep ≤ 100 ms при cutoff 500 ms; `Chip_T0_C` и `Chip_T1_C` по отдельности дают ту же несовместимость; config fingerprint совпадает с `cache_metadata` smoke (`41179fae…`), независимый пересчёт из raw воспроизводит `shared=[0,0]`/`feature_mask=0`. Контрольные успешные Pack_4 и Pack_1 дают ненулевое общее температурное окно.
- Вывод: это реальная особенность температурных программ Pack_4 в этих измерениях при текущей provisional no-extrapolation политике, а не ошибка реализации. Preprocessing/config/кэш не менялись; записи остаются `no_feature_support` и не попадают в paired target TEST.
- Добавлен regression test test_disjoint_phase_temperature_windows_yield_no_feature_support; на момент диагностического checkpoint скрипт/JSON ещё не были опубликованы. Впоследствии scripts/diagnose_pack4_support.py, regression test и JSON вошли в P4 публикацию коммитами 333829e и 5115a4c.

## 7-class full cache and source-domain CV (20.12.2026, provisional)

- Построены четыре локальных primary-кэша из `reports\competition_transfer_7class\measurement_manifest.csv` (`--eligible-only`, config `configs\pt004_provisional_pipeline.json`): Pack_1 — 793 eligible pairs / 1 586 eligible sensor records; Pack_2 — 415 / 830; Pack_3 — 1 024 eligible pairs (1 no-support pair, 2 049 eligible sensor records); Pack_4 — 485 eligible pairs (149 no-support pairs; 1 114 eligible sensor records; 155 no-support sensors: A 137, B 18; 1 pair technical skip). Всего **2 717** paired target rows; в каждом Pack и каждом target плане присутствуют все 7 классов. Кэш и prediction-артефакты локальные (data/processed и reports), не коммитятся.
- Source-domain LODO CV (`scripts/run_7class_transfer_eval.py --mode source-cv`, source sensor only, 12 date folds × 2 sensors × 2 models; preprocessing/weights fit only on fold TRAIN): mean BA по фолдам:

| Pack | Sensor | Folds | MLP mean BA | CNN mean BA |
|---|---|---:|---:|---:|
| Pack_1 | A | 3 | 0.4479 | 0.4022 |
| Pack_1 | B | 3 | 0.4721 | 0.4299 |
| Pack_2 | A | 2 | 0.4642 | 0.4084 |
| Pack_2 | B | 2 | 0.3944 | 0.3545 |
| Pack_3 | A | 4 | 0.5076 | 0.4411 |
| Pack_3 | B | 4 | 0.5721 | 0.5314 |
| Pack_4 | A | 3 | 0.2581 | 0.3033 |
| Pack_4 | B | 3 | 0.3381 | 0.3473 |

- MLP выбран predeclared кандидатом по source-domain CV: выше в 6/8 Pack×sensor контекстах и выше по среднему; CNN лучше в Pack_4 source CV, где coverage существенно ниже (Pack_4 A test 50/75, B 68/75). Итоговый transfer comparison обоих кандидатов и primary/source-only вариантов — в `reports\competition_transfer_7class_eval_20261220\report.md` и `transfer_metrics.csv`; отдельные Pack результаты не объединяются в официальный score.
- Код новых кандидатов: `MaskedCNN1D` + `CNN_MODEL_ARCHITECTURE` в `model.py`, optional `model_factory` в `training.train_source_model`/paired runner; target features по-прежнему открываются только после fit. `py_compile` новых/изменённых файлов — exit 0; targeted tests модели/обучения — 3/3 OK; preprocessing/config не менялись.

## 7-class zero-shot transfer results (20.12.2026, provisional)

- Запуск: `scripts\run_7class_transfer_eval.py --cache-root "data\processed\pt004_7class_{pack}_20261220" --out reports\competition_transfer_7class_eval_20261220 --mode both --models mlp cnn`; max_epochs=30, batch_size=128, lr=1e-3, weight_decay=1e-4, dropout=0.2, base_seed=42, CPU 8 threads; **48 source CV runs + 32 transfer runs, 0 errors** (~17 min fit time). Fixed seed, source-only fit; target opened only after fit; target labels used only for scoring.
- **Primary paired MLP** (BA; Pack-scoped, no pooling):

| Pack | A→B | B→A | A→B source-only | B→A source-only |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2947 | 0.3323 | 0.2947 | 0.3323 |
| Pack_2 | 0.3177 | 0.1429 | 0.3177 | 0.1429 |
| Pack_3 | 0.2738 | 0.3355 | 0.3131 | 0.3355 |
| Pack_4 | 0.1877 | 0.1805 | 0.2250 | 0.1751 |

- **Model selection:** MLP выбран по source-domain CV (mean BA 0.432 vs CNN 0.402; выше в 6/8 Pack×sensor контекстах); CNN target comparison: Pack_1 A→B 0.378, B→A 0.282; Pack_2 A→B 0.314, B→A 0.189; Pack_3 A→B 0.243, B→A 0.221; Pack_4 A→B 0.234, B→A 0.171; source-only CNN Pack_3 A→B 0.145 (нестабильно). CNN не выбран. Source-only MLP — отдельно маркированный вариант (небольшой прирост Pack_3/Pack_4 A→B, без изменения Pack_1–2); основной строгий результат — `primary_paired`. Официальная агрегация по Pack не выполнялась.
- **Error analysis:** per-class recall сильно смещён; в Pack_2 B→A MLP предсказывает `air` для 414/415 записей; air recall высок в большинстве primary-прогонов, часть Analyte-классов близка к нулю. Это ограничение domain shift + текущей модели, не target leakage; target adaptation/calibration/pseudo-labeling не применялись.
агрегированные отчёты опубликованы в commit 5115a4c, sample-level prediction CSV и caches остаются локальными.

## P5 — Windows reproducibility verification (20.12.2026, provisional)

- **Host:** Windows 11 (`Windows-11-10.0.22631-SP0`), 20 logical CPUs; NVIDIA RTX 3060 present, но все P5 проверки выполнены на CPU. P4 reference env: Python 3.12.1, torch 2.16.0+cu135, numpy 2.5.5 (CPU execution). Arm: `py -3.12 -m venv` в `%LOCALAPPDATA%\sber-hakaton-p5-clean-20261220`, затем `python -m pip install -r requirements-competition.txt` -> **torch 2.16.0+cpu, numpy 2.5.5, cuda_available=False**; clean Python 3.10.20 venv `%LOCALAPPDATA%\sber-hakaton-p5-py310-20261220` -> **torch 2.14.1+cpu, numpy 2.2.6, cuda_available=False**.
- **Tests:** P4 reference CUDA-capable env — **276/276 OK (47.451 s)**. Clean 3.12 CPU-only venv — 276 discovered, **Ran 266 tests / skipped 10 / 21.279 s / OK**, 0 errors; clean 3.10 CPU-only venv — **Ran 276 tests / skipped 10 / 19.087 s / OK**, 0 errors. Пропущены ровно 10 тестов `@skipUnless(torch.cuda.is_available())`; различие в счётчике `Ran` — особенность unittest 3.12/3.10, фактически выполнено 266 тестов в обоих CPU-окружениях.
- **Pack_4 diagnosis:** clean 3.12 из `%TEMP%` с абсолютными путями, 12 записей: **0 различий** с P4 JSON по всем общим полям (status/shared/feature counts/segmentation/directions/temperature ranges/pairwise intersections/loss stage); fingerprint `41179fae…` совпадает. P5 JSON добавляет новые поля run-length/raw temperature; 3.10 smoke одной записи даёт тот же `shared=[0,0]`, `feature=0`, loss stage `three_phase_temperature_intersection_empty`.
- **Clean full evaluation:** 3.12 CPU-only venv, запуск из `%TEMP%` с абсолютными путями: 48 source-CV + 32 transfer runs, **0 errors**, fit sum 540.8 s (~9 мин wall). Сравнение с P4: все **32 transfer метрики/confusion/per-class recall** и **48 source-CV метрик** — 0 различий; SHA-256 `transfer_predictions.csv`, `source_cv_predictions.csv`, `transfer_summary.csv`, `source_cv_summary.csv` совпадают; target/source counts и eligibility совпадают. Единственное расхождение — P4 вспомогательный **manual `cohort_counts.json`** (unscoped class keys и ошибочный Pack_3 `sensor_no_support=0`); P5 auto-generation пишет Pack-scoped keys и корректный `Pack_3 sensor_no_support=1`. P4 auxiliary `cohort_counts.json` исправлен по P5 auto-generated authoritative counts; P4 metrics/report/predictions не изменялись. После исправления `cohort_counts` P4/P5 равны и совпадают с cache metadata/manifests. `run_config` ожидаемо отличается абсолютными путями и torch build (`+cu135` vs `+cpu`), остальные параметры идентичны.
- **Fresh cache smoke:** clean 3.12 из raw, 2 sample IDs (Pack_1/Pack_4), запуск из repo root и из `%TEMP%`: 2/2 cached, 4 sensor records, fingerprint `41179fae…`, gap cutoffs 1000/500; старые кэши для сборки не использовались. Код raw→cache в clean venv работает.
- **Location/encoding:** repo и data root содержат кириллицу и пробелы; скрипты запускались из `%TEMP%` с абсолютными путями; зашитых абсолютных путей в новых скриптах нет; `PROJECT_ROOT` берётся из `__file__`; пути — `pathlib`; записи — UTF-8/UTF-8-SIG; каталоги выводов создаются; вне repo root нужно передавать абсолютные `--manifest/--config/--protocol/--cache-root/--out` (или запускать из корня). Тесты запускались из корня репозитория.
- **Python compatibility:** Python 3.12.1 (текущий; соответствует минимуму конкурса) и Python 3.10.20 (Windows clean venv; ниже конкурсного минимума) проверены; на 3.10 прошли полный `tests/torch_native`, 1-epoch transfer smoke Pack_1 (2 runs, 0 errors) и diagnosis smoke. `ast.parse(feature_version=(3,10))` для 11 новых/изменённых файлов — 0 ошибок. Python 3.11 не тестировался; Ubuntu/Linux не тестировались. Для конкурсной чистой проверки нужен Python >=3.11. Текущие torch 2.16.0/numpy 2.5.5 требуют Python >=3.11/>=3.12, поэтому на 3.10 pip разрешил torch 2.14.1/numpy 2.2.6; lower-bound requirements это допускают.
- **Windows/Linux portability audit (static):** новые скрипты используют `pathlib`, не содержат OS-specific вызовов/subprocess/chmod/абсолютных путей; manifest backslash-пути конвертируются; cache builder использует `PurePosixPath`, имена артефактов — lowercase hashes; explicit UTF-8; CUDA не требуется. **Linux фактически не тестировался.** Непроверенные риски: Linux runtime/wheels (default pip torch может тянуть CUDA wheel; CPU-only index), Windows-oriented README/`py`/backslashes, файловая case sensitivity, UTF-8 BOM/CRLF, Python <3.11 (не соответствует официальному минимуму).
- **Найденные проблемы/исправления:** функциональных ошибок кода не обнаружено; preprocessing/config/cache не менялись. Исправлены только комментарии в `requirements-competition.txt` (зафиксированы реально проверенные clean-версии) и P4 auxiliary `cohort_counts.json` (Pack_3 `sensor_no_support` 0→1, Pack-scoped class keys; P4 metrics/report/predictions не менялись); P5 auto-generation теперь корректна. Verification JSON: `reports\p5_windows_clean_venv_verification_20261220.json`; clean eval artifacts: `reports\p5_eval_clean_venv_20261220\`.

## P6 — readiness, open organizer questions, model-choice sufficiency (20.12.2026, provisional)

**Подтверждено организаторами/протоколом:** 7 Pack-scoped классов (`air` — supervised class); synchronized paired target TEST; strict zero-shot как основной приоритет; unpaired source допустимы только в отдельно маркированном source-only варианте; unpaired target исключены из primary paired TEST; compensation/interpolation baseline; Pack↔exp-pair соответствие зафиксировано в текущем ТЗ/протоколе (экспериментальная карта остаётся candidate mapping до явного письменного подтверждения). Target adaptation/calibration/pseudo-labeling не использовались.

**Открытые вопросы (нет письменного ответа организаторов):**
1. Точная формула агрегации BA₁/BA₂ и вес четырёх сценариев/экспериментов; в текущем отчёте результаты не объединяются и приводятся отдельно по Pack × direction.
2. Явное правило A/B mapping: какой experiment относится к sensor A/B и каково правило pairing measurement files; текущие пары — protocol candidate, не формальное подтверждение.
3. Допустимость использования неразмеченных или размеченных данных целевого сенсора, парной калибровки и adaptation в отдельном треке; strict zero-shot подтверждён как приоритет, остальные режимы формально не перечислены; до ответа target-side fit/calibration не применяются.
4. Правила объединения и использования отложенных/held-out данных и официального hidden-test protocol; внутренние 12 date-LODO folds — проектная диагностика, не официальный split; отложенные данные не использовались для fit или агрегации.
- Дополнительно остаются открытыми production Timestamp cadence/gap boundary и UserLabel phases → physical p1/p2/p3/multi-Cycle mapping (см. [ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md)).

**Достаточно ли результатов для честного выбора модели:** Для честного **provisional default** — да: MLP выбран по predeclared source-CV правилу (mean BA 0.432 vs CNN 0.402; лучше в 6/8 source контекстах), target-сравнение обоих кандидатов опубликовано полностью (target primary диагностический mean BA 0.2581 vs 0.2541; MLP лучше в 5/8 primary contexts; CNN ниже MAD, но нестабилен в source-only Pack_3 A→B = 0.145). Для окончательного вывода «MLP — лучший» или официального leaderboard score — нет: target-сравнение смешанное, выбор по target был бы test-set selection, а BA₁/BA₂ aggregation и hidden-test protocol не подтверждены. MLP остаётся predeclared default; новых экспериментов в P5/P6 не запускалось; до ответов организаторов не подбирать параметры по target labels и не включать target adaptation. Если потребуется улучшение, допустима только отдельная predeclared гипотеза (например, source-target feature-scale shift) с проверкой на source-LODO CV и одним frozen target comparison.

## PT-004G code review fixes — mask-aware ML path, eligibility, Pack-specific gap (20.12.2026, provisional)

- **M_feature end-to-end:** `dataset`/`paired_transfer` loaders возвращают `feature_masks [N,2,17,100]`; `normalization.fit_normalizer`/`apply_normalizer` используют mask, исключают sentinel zeros из статистик, сохраняют `0.0` в invalid positions и поддерживают empty channels (mean=0/scale=1/count=0); `train_source_model` принимает `feature_mask`/`validation_feature_mask`; mask-aware `MLPClassifier` (7000 inputs: flattened masked X + flattened M_feature) используется в training/inference; legacy 3600-input путь сохранён. Checkpoint schema 2 поддерживает обе архитектуры; `load_sensor_from_manifest`/`load_sensor_feature_record` не читают `class_label` и opposite-sensor path.
- **Eligibility и manifests:** технический `feature_ready` отделён от `classification_eligible = M_feature.any()`; pipeline result имеет `has_feature_support`, `no_feature_support`, `eligibility_status`, `diagnostic_codes`. Cache builder сохраняет no-support artifacts и diagnostics (`status=no_feature_support`, `technical_status=feature_ready`), main `feature_manifest.csv` содержит только eligible пары, no-support пары идут в `feature_ineligible_manifest.csv`. Source/target/pair loaders и training отвергают no-support; paired plan пропускает такие rows; исходные CSV не удаляются и не изменяются.
- **Pack-specific gap:** provisional config использует `max_timestamp_gap_ms_by_pack={Pack_1:1000, Pack_2:1000, Pack_3:1000, Pack_4:500}` и `gap_cutoff_policy=provisional_diagnostic_10x_cadence` (P1 diagnostic 10×; не official). Unknown Pack fail closed. Cache builder резолвит cutoff per row; per-Pack resolved versions пишутся в manifest/mask manifest/metadata; metadata содержит `resolved_gap_cutoffs_ms` и `pack_preprocessing_versions` (Pack_1–3 `6c55bad8…`, Pack_4 `394fc1d7…`; base identity `41179fae…`). Scalar config/`--max-timestamp-gap-ms` — явный all-Pack diagnostic override.
- **Фактические проверки (20.12.2026):** `py_compile` изменённых source/test/CLI файлов — exit 0; новые `test_mask_aware_pipeline.py` (6 tests) и `test_feature_eligibility_and_gap.py` (5 tests); обновлены inference/paired/feature-pipeline tests; полный `tests\torch_native` — **263/263 OK (16.733 s)**. Покрыты normalization на artificial sentinels/empty channels, cache→loader→normalizer→mask-aware training→inference→checkpoint, удаление unused A/B artifacts и label guard, no-support pipeline/cache/manifests/loaders/training, Pack_4 500 ms cutoff на 800 ms gap, per-Pack versioning.
- **Bounded real smoke:** 4 pairs / 8 files (Pack_1–4 × A/B): **8/8 technical feature_ready, 3 eligible pairs в main manifest, 1 no_support pair (Pack_4 A shared support 0) в ineligible manifest**; gap cutoffs применены 1000/500; loader отверг ineligible row, audit load показал all-false mask и finite X. Full cache/training не запускались.
- **Blockers/next:** official/production policies (compensation, interpolation/filter/cadence, monotonicity, missing/out-of-range, production gap cutoff, Pack-specific A/B subset, official mask-aware input contract), official parity, full cache/training. Full command та же; главный manifest теперь eligible-only. Детали: [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) PT-004G и [validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §11.

## PT-004F raw→feature orchestration and cache builder — реализовано 20.12.2026 (provisional; исходная реализация, обновления см. PT-004G выше)

- **Код:** `src/torch_native/preprocessing/pipeline.py` (raw-grouped→feature), `src/torch_native/preprocessing/cache_builder.py` (paired manifest→cache), `scripts/build_torch_cache.py` (CLI), `configs/pt004_provisional_pipeline.json`; расширены `io.py` (mask sidecar save/load + `load_sensor_feature_record`), `contracts.py` (`M_feature` contract + validation), `spec.py` (`per_channel_feature_mask` choice) и exports.
- **Реализованная цепочка:** raw CSV → grouped normalization → phase/sweep segmentation (explicit `max_timestamp_gap_ms`) → Butterworth filter temperature coordinate на выбранном sweep → cooling orientation → monotonicity policy → channel policy → per-channel cubic interpolation на grid 168–395 °C/100 → conductance → three-phase compensation → shared temperature masks + per-channel `M_feature[2,17,100]` → `X[36,100]` → `.pt` + mask sidecar + manifest/metadata.
- **Provisional config (не official):** `reject_malformed`; `zero_phase_filtfilt`/`steady_state`/`skip`/`min=6`; `resistance` + not-a-knot; `drop_non_increasing`; `air_minus_cycle2`; `missing=exclude_points`; `out_of_range=clip`; `max_timestamp_gap_ms=1000`; mask sentinel `0.0`. Configurable variants `fill_adc_max` и out-of-range `exclude_points` также реализованы и покрыты tests. Все policy fields входят в SHA-256 pipeline fingerprint; `cache_metadata.json` содержит full fingerprint, config, counts и diagnostics, manifest `preprocessing_version` — короткий cache identity.
- **Masks/cache:** shared mask rows 17/35 остаются только temperature support; `M_feature` true только при shared support + accepted channel support во всех трёх phase curves + ≥4 accepted points + target inside support + finite interpolation/compensation; false cells = deterministic `0.0`. Fully empty channel all-false, R1–R17 order preserved. `X` files сохраняют existing feature schema и совместимы с existing training loader; masks лежат в `cache_masks/`, `feature_mask_manifest.csv` и `cache_metadata.json` сопровождают cache; label-free `load_sensor_feature_record` не открывает opposite sensor. Labels используются только как metadata; target statistics/adaptation не применяются.
- **Фактические проверки (20.12.2026):** `py_compile` новых/изменённых source+test files — exit 0; новый `tests\torch_native\test_feature_pipeline.py` — **7/7 OK**; полный `tests\torch_native` — **252/252 OK (10.800 s)**; bounded real smoke на 4 manifest pairs (Pack_1–4 × A/B, 8 файлов): **8/8 sensor feature_ready, 4 pairs cached, 0 skipped**; повторный clean build дал равные fingerprint/tensors/masks/manifests и **byte-identical** feature/mask `.pt`. Diagnostics зафиксировали Pack_4 sensor A с shared support 0 / mask all-false (`no_feature_mask_support`); measurement сохранён с diagnostic, остальные 7 sensor files имеют nonzero support. Full cache/training не запускались.
- **Blockers/next:** official/production policies для compensation, interpolation/filter/cadence, monotonicity, missing/out-of-range, production gap cutoff, Pack-specific A/B channel subset и model-side `M_feature` consumption остаются open; official parity не заявлена. После policy review — full cache командой:
  `py scripts\build_torch_cache.py --data-root "<DATASET_ROOT>" --manifest reports\baseline\measurement_manifest.csv --config configs\pt004_provisional_pipeline.json --out data\processed\pt004_features`
  (local-only output; `--overwrite` only for explicit rebuild). Детали: [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md) §PT-004F/PT-004G и [feature validity spec](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md) §11.

## Инженерное обновление PyTorch-only preprocessing (19.12.2026)

- PT-004A/B/C: пользователь подтвердил focused suites **124/124**, **139/139** и **158/158 tests OK**; для PT-004C отдельно подтверждён `py_compile`.
- PT-004D CSV reader и bounded inventory: пользователь подтвердил **182/182 tests OK за 11.434 s**; inventory обнаружил 6 040 CSV, 6 021 accepted по header/sample, 19 rejected. Среди accepted файлов одна схема из 59 столбцов.
- PT-004E raw-row normalizer: пользователь сообщил успешные `py_compile`, **196/196 tests OK** и one-file real-data smoke: 1 834 logical rows, 1 828 accepted, 6 rejected (все `missing_user_label`). В этом файле R3–R10, R13–R15 были полностью пусты; это не объявлялось ошибкой.
- **PT-004D-FULL-AUDIT закрыт 19.12.2026.** Полный metadata-only отчёт по 6 021 accepted CSV существует локально в `%TEMP%` (JSON и Markdown; создан 18.12.2026 после checkout `b9131ca`) и проверен, не перезаписывался. Покрытие: 6 040 CSV; 6 021 accepted; 19 rejected; одна схема из 59 columns; 6 021/6 021 successfully normalized; **0 file errors**; **0 row-accounting failures**. Rows: 13 808 437 accepted; 46 779 rejected (`missing_user_label`); 5 290 917 duplicate Timestamp rows; 0 invalid Timestamp. Channels: 11 полностью пустых R-каналов (R3–R10, R13–R15); 5 551 файл с out-of-ADC warning (≥1% raw records); invalid non-numeric R = 0. Значения не заполнялись и clipping не выполнялся.
- **Фактические фазы (PT-004D):** во всех 6 021/6 021 файлах ровно 3 группы `(UserLabel, Cycle)`; `cycle=1` для всех 13 808 437 accepted rows; порядок первого появления — **purge → analyte → air**; missing phases = 0, incomplete cycles = 0, unrecognized phase labels = 0. Это три фазы одного цикла, а не «cycles 1–3». 19.12.2026 `configs/baseline_protocol.json` исправлен на наблюдаемый порядок `purge → analyte → air`; regression guard — `tests/torch_native/test_phase_order_contract.py`. Compensation direction и interpolation policy не утверждены.
- После последнего phase/cycle fix: focused suite **200/200 OK (7.105 s)**, отдельный `py_compile` — **exit code 0**. Полный project suite в этой сессии не перезапускался; исторически: 225 tests, 214 passed, 11 import errors из-за отсутствующих pandas/scikit-learn (assertion failures нет). Не устанавливать эти зависимости в основное PyTorch-only окружение.
- **Отдельный dataset-wide duplicate Timestamp / UserLabel audit (19.12.2026):** [scripts/audit_duplicate_timestamp_conflicts.py](../scripts/audit_duplicate_timestamp_conflicts.py) (Standard Library-only streaming), regression test [test_duplicate_timestamp_conflict_audit.py](../tests/torch_native/test_duplicate_timestamp_conflict_audit.py). 6 021/6 021 файлов, 0 file errors; 5 274 804 duplicate groups; 5 290 917 rows removed — совпадает с PT-004D (per-Pack counts также); **R1–R17 и chip temperatures differ = 0** во всех группах; UserLabel conflicts 4 401, blank+nonblank 1 483, multiple distinct nonblank 2 918, keep-first сохраняет blank и отбрасывает nonblank в 1 483 группах; 2 671 209 групп с различиями только auxiliary. **Вывод:** keep_first безопасен для sensed R/chip-значений, но не нейтрален для фазовой разметки; duplicate policy остаётся PROVISIONAL для legacy row API. Отдельный отчёт в `%TEMP%` (JSON 59 333 bytes, MD 8 808 bytes) не перезаписывался. После добавления regression test: focused suite **201/201 OK**, `py_compile` exit 0.
- **Phase-aware measurement normalization (19.12.2026):** в [normalization.py](../src/torch_native/preprocessing/normalization.py) добавлен grouped contract `normalize_timestamp_groups` / `normalize_timestamp_groups_csv` и типы `NumericTimestampRecord`, `TimestampAnnotation`, `TimestampGroup`, `AnnotationStatus`. Numeric layer сохраняет один record на unique Timestamp: R1–R17 и chip temperatures по first row, missing/invalid/out-of-range resistance с `ResistanceStatus` и masks; auxiliary/control поля не включаются. Annotation layer имеет **LABELED/UNLABELED/AMBIGUOUS**, canonical phase aliases, не назначает phase для AMBIGUOUS, не восстанавливает UserLabel; `AMBIGUOUS` не входит в `CLASS_NAMES`. Старый row API и его legacy-compatible tests сохранены. Synthetic tests: 16 в `test_timestamp_group_normalization.py` + 2 config guard в `test_phase_order_contract.py`; torch-native suite **219/219 OK**. Полный project suite: 244 tests, 233 OK, 11 import errors из-за отсутствующих pandas/sklearn (assertion failures нет). Ограниченный smoke 8 файлов (Pack_1–Pack_4, A/B): 25 584 rows, 7 307 duplicates, 18 277 numeric groups, 18 208 LABELED, 62 UNLABELED, 7 AMBIGUOUS, 0 rejected; blank+nonblank 3, purge→analyte 2, analyte→air 2; phase first-appearance order purge→analyte→air во всех 8 выбранных файлах. Полный 6 021 validation выполнен 19.12.2026 (см. следующий bullet); feature cache/training/inference не запускались.
- **Full-data grouped validation (19.12.2026, фактически выполнен):** 6 021/6 021 accepted CSV через `normalize_timestamp_groups_csv` (один файл за раз; без feature cache и individual records); 0 file errors; 19 146 133 rows; **13 855 216** unique/numeric groups; **LABELED 13 805 519**; **AMBIGUOUS 4 401** (1 483 blank+nonblank; 2 918 conflicting nonblank); **UNLABELED 45 296** (15 572 all-blank duplicate groups; 29 724 unique blank timestamps); rejected rows **0**; timestamp/temperature rejections **0**. Per-Pack и per-sensor shared aggregates совпали с PT-004D/conflict audit; 10/10 semantic guards pass; all 6 021 files have phase order purge→analyte→air; все LABELED cycles = 1. Numeric: all 13 855 216 groups имеют ≥1 missing R; 3 279 804 группы имеют ≥1 out-of-range R; total missing 200 027 089, out-of-range 4 869 891; missing→None, out-of-range не clipped, masks consistent (0 mismatches). Processing 714.6 s; peak working set 541 233 152 bytes. **Raw numeric preservation audit (19.12.2026):** все 13 855 216 groups (235 538 672 R-ячеек; 27 710 432 temperature values) сравнены с independent raw first-row parse; **0 mismatches** (значения, статусы, masks, timestamp, temperature; 0 file errors); 899.3 s, peak working set 553 218 048 bytes. Reports: `%TEMP%\pt004d_grouped_full_validation_20261219.json`/`.md` и `%TEMP%\pt004d_grouped_numeric_preservation_20261219.json`/`.md`. Общие normalization audits остановлены; phase segmentation integration реализована 19.12.2026 (10 synthetic tests, torch-native 229/229 OK; full-data segmentation audit выполнен; P1 закрыт (см. P1_PHASE_SEGMENTATION_CLOSEOUT_2026-12-19.md)); следующий шаг — downstream filtering/interpolation/compensation.
- **Phase segmentation integration (19.12.2026):** [segmentation.py](../src/torch_native/preprocessing/segmentation.py) расширен `segment_timestamp_groups`, `PhaseSegment`, `PhaseSegmentationResult`, `PhaseSegmentStatus`, `PhaseSegmentationError`. Непрерывные LABELED-блоки по `(phase, cycle)`; смена phase/cycle или AMBIGUOUS/UNLABELED завершает блок; gaps не склеиваются; все numeric records сохраняются. Для каждого блока — longest cooling/heating sweeps через `find_longest_directional_sweep` (0.2 °C, явный tie-break); неполные sweeps получают diagnostic status. Проверка порядка purge→analyte→air и отдельный cycle; unknown phase в LABELED и LABELED без cycle fail closed. 10 synthetic tests; torch-native suite **229/229 OK**. Полный real-data segmentation/cache/training не запускались.
- **PT-004D завершён именно как CSV inventory and metadata-only normalization audit; это не означает, что feature preprocessing, raw→feature orchestration, feature cache builder, 7-class train/inference или конкурсный ML pipeline завершены.** Official preprocessing parity не заявлена.
- Источники `experiment_class`: baseline `measurement_manifest.csv:run_type` без переименования; `manifest_class_label` хранится отдельно. Фаза `air` остаётся phase label, не маппится в competition class. Не сопоставленные manifest файлы получают unknown experiment_class.
- Missing/invalid сопротивления в новом row normalizer не заполняются и не обрезаются; legacy reconstruction заполняет missing/invalid через `ADC_MAX`. Это расхождение зафиксировано как открытое. Пустые каналы сохраняются как наблюдаемая характеристика; не удаляются автоматически.
- Неоднозначные `interpolation_domain`, `monotonicity_policy`, filter application/edge/short-series, sampling frequency/resampling, `compensation_direction`, missing-R feature policy, per-channel validity feature policy и feature-level integration of AMBIGUOUS points не получают production defaults. См. [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md). Raw→feature orchestration, real-data feature cache и preprocessing parity не готовы.
- Следующий шаг: выполнить локальные `py_compile` и focused torch-native tests на commit с P2.3 synchronization, затем bounded differential readiness audit на существующих локальных raw CSV (сравнить прежний bounds-exist predicate с новым min-four + exact-three gate). Не строить cache и не обучать модель. После приёмки перейти к следующему отдельному unresolved preprocessing policy; см. [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md).

**Дата актуализации:** 20.12.2026
**Рабочая ветка эксперимента:** exp011-model-development; полный EXP-013 опубликован commit ce5d327.
**План этапов и текущая инженерная задача:** [WORK_PLAN_PYTORCH_ONLY.md](WORK_PLAN_PYTORCH_ONLY.md). Обновлять после каждой рабочей сессии; он является единственным источником текущего этапа PyTorch-only миграции.
**Подробный промт для нового чата:** [CHATGPT_HANDOFF.md](CHATGPT_HANDOFF.md).
**Ответы организаторов 18.12.2026:** [ORGANIZER_CLARIFICATIONS_2026-12-18.md](ORGANIZER_CLARIFICATIONS_2026-12-18.md).
**Последняя завершённая модельная оценка:** EXP-013 PyTorch source-only top-2 — 12/12 outer folds, 48 metric rows, 80 inner tuning records, 0 fold errors на CUDA. Средняя BA: A→B 0.2110, B→A 0.2078; controls A→A 0.3290 и B→B 0.3594. Относительно EXP-012 transfer немного снизился: Δ A→B −0.0014, Δ B→A −0.0022. Top-2 selector на всех 24 outer source-model runs выбрал R1/R2 для cooling и heating; адаптивного выигрыша не обнаружено. Pack_2 (4 runs) и Pack_4 (4 runs) использовали tuning fallback. EXP-013 не становится новым лучшим кандидатом. Исторические EXP-012/013 были шестиклассовыми и остаются исследовательскими. Организаторы подтвердили конкурсный 7-й класс air, предпочтение strict zero-shot, синхронные target TEST пары и оба направления переноса. Точная агрегация четырёх экспериментов и конкретная карта exp-pairs ещё требуют подтверждения; preprocessing parity не подтверждён.
**Следующая официальная дата загрузки решения по текущему README:** 11.01.2027 23:59 МСК; защита — 30.01.2027. Сверить даты с последней версией положения.

Подробный устойчивый контекст: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## 1. Краткое резюме

Инфраструктура данных, строгая синхронизация, feature extraction и baseline-оценка уже созданы. Два source-only PyTorch эксперимента (EXP-012 и EXP-013) показывают ограниченный above-chance transfer BA около 0.21 против uniform reference 0.1667, но same-sensor controls существенно выше (около 0.33–0.36), а ошибки отдельных классов остаются выраженными. EXP-013 с top-2 не улучшил EXP-012. Надёжный перенос классификации пока не продемонстрирован.

EXP-002 (температурная калибровка классификатора) не дал устойчивого улучшения. EXP-003 выполнен на всех 535 eligible-парах Pack_4: независимый per-sensor selector на полном потоке подтверждает низкий температурный overlap (42.63% cooling, 31.57% heating). Перебор альтернативных runs повышает медиану лишь до 42.64% и 35.98%, поэтому дальнейший подбор run selector малоперспективен. У выбранных окон B медианные длительности и температурные размахи примерно вдвое меньше, чем у A; постоянный signed temperature offset не объясняет расхождение.

EXP-004 завершён: EXP-004A дал локальные улучшения same-sensor controls, но не стал новым baseline; EXP-004B не дал общего выигрыша. EXP-005 подтвердил временную близость candidate sessions на 2 439 парах, но не доказал physical session leakage. EXP-006 проверил embargo 0/30/60 минут: cross-sensor BA практически не изменился, same-sensor controls немного снизились; 0-minute run точно повторил baseline. EXP-007–011 завершены; их результаты описаны ниже и в отдельных experiment-документах. EXP-013 уже завершён и не показал улучшения относительно EXP-012. Текущий инженерный приоритет — PT-004: воспроизводимо реконструировать torch-native preprocessing по tracked письменному описанию, отдельно зафиксировать расхождения legacy reconstruction и не заявлять official parity без подтверждения. Новые model sweeps не запускать; baseline cache и production preprocessing не менять.

## Актуальные требования организаторов и инженерный статус (18.12.2026)

- **7 классов:** air плюс Analyte_1…Analyte_6. Air — полноценный supervised target class.
- **Primary transfer:** strict zero-shot. Fit только source sensor; target TRAIN, target labels, paired target features и target adaptation не используются.
- **Evaluation:** target TEST содержит синхронные измерения, парные с source TRAIN. Один sample_id намеренно играет две роли, но только через разные sensor-specific файлы; pair ID не является входом модели. Target tensors загружаются после source fit.
- **Направления:** A→B и B→A раздельно, в каждом Pack/domain. Организаторы хотят переносимость в обоих направлениях. Точное определение «четырёх экспериментов» и итоговая aggregation rule пока открыты — pooled score не публиковать.
- **Unpaired:** unpaired source measurements допускаются для source-only training в отдельном эксперименте; unpaired target measurements исключаются из paired TEST. Первый baseline paired-only.
- **Split:** команды выбирают split самостоятельно. Date LODO сохраняется как source-only inner-validation/diagnostic split, но это не тот же split, что paired cross-sensor TEST.
- **Дополнительные признаки (Q10):** по сводной таблице ответов организаторы разрешают BME688_H/T/P и другие environmental inputs. Это снимает вопрос о допустимости, но не означает, что поля уже внедрены: нужно проверить coverage/finite values, единицы и семантику по Pack × sensor × class, deployment availability на обоих сенсорах и обработку duplicate Timestamp. Ранее duplicate audit обнаружил отличия BME688 в 2 650 653 duplicate groups; текущий grouped numeric contract их не агрегирует и не сохраняет как числовой sidecar. Следующий шаг — read-only field inventory/duplicate-group audit; cache и обучение не запускаются.
- **Timestamp gaps (Q17):** в ответах № 1–10 правило не уточнено. Exact-gap review выполнен для 30 событий в 24 файлах; 10× остаётся diagnostic-only. Фактическая cadence, допустимость штатных пауз и production segmentation threshold требуют отдельного ответа; см. [organizer follow-up Q17](ORGANIZER_FOLLOWUP_QUESTIONS_2026-12-19.md) и [exact-gap report](PT004D_GAP_CASE_INSPECTION_2026-12-20.md).
- **Preprocessing:** организаторы не планируют предоставлять example_run.ipynb/transform code; требуется самостоятельная реконструкция по описанию. Знак/порядок compensation остаётся неоднозначным — parity не заявлять до разрешения.
- **Data count estimate:** 2,876 candidate paired rows; 430 air rows in total, из них 429 входят в текущий 12-date cohort после исключения Pack_4 / 2026-10-22; плюс 2,439 eligible analyte rows — ожидаемо 2,868 metadata rows до feature extraction failures.
- **Code state:** PT-006 seven-class runtime, competition config, manifest support for supervised air and paired zero-shot runner/tests опубликованы в exp011-model-development; ранее подтверждены 99/99 focused tests. **PT-004D-FULL-AUDIT закрыт 19.12.2026:** 200/200 focused tests после последнего phase/cycle fix, py_compile exit code 0, полный metadata-only отчёт проверен. Реальный 7-class feature cache, обучение, inference и метрики отсутствуют; preprocessing policies не утверждены; official parity не заявлена.
- **PT-004 preprocessing audit:** read-only comparison of 2026.07.14 - data_preprocessing_pipeline.md and src/preprocessing.py is documented in [PT004_PREPROCESSING_RECONSTRUCTION_AUDIT.md](PT004_PREPROCESSING_RECONSTRUCTION_AUDIT.md). Torch-native CSV reader, raw-row normalization, Butterworth filter, not-a-knot cubic interpolation, feature primitives и новый grouped numeric/annotation contract реализованы и synthetic-проверены, но полный raw→feature orchestration, feature cache и official parity не готовы. Фактические данные: 6 021/6 021 файлов имеют 3 phase groups, cycle=1, порядок purge → analyte → air; [configs/baseline_protocol.json](../configs/baseline_protocol.json) исправлен на purge → analyte → air 19.12.2026, regression guard добавлен. Compensation sign, interpolation domain, monotonicity, filter application/edge/short-series, sampling frequency/resampling, raw observed/ADC mask semantics и per-channel feature-mask contract документированы в [P2.2 specification](PT004_FEATURE_VALIDITY_SPEC_2026-12-19.md). Missing/invalid fill, out-of-range clip/reject, sidecar model consumption и Pack-specific A/B channel mapping остаются открытыми; см. [PT-004 decision register](PT004_PREPROCESSING_DECISION_REGISTER.md).
- **P2.3 phase/sweep contract:** документально выбраны earliest tie-break, минимум 4 distinct temperature samples на sweep, unknown phase → AMBIGUOUS at normalization boundary, и strict one-cycle purge→analyte→air sequence. Инженерная синхронизация normalizer/segmentation/spec and tests ещё не выполнена; прежние P1 readiness counts требуют bounded differential check после внедрения min-four gate. См. [P2.3 specification](PT004_PHASE_SWEEP_CONTRACT_2026-12-19.md).
- Исторические результаты EXP-001–013, шестиклассовые конфиги, NPZ/cache и метрики не переписываются.

## 2. Выполнено

- Инвентаризированы 6 021 CSV-файл и около 19,1 млн строк.
- Выполнена строгая взаимно-однозначная синхронизация 2 876 предварительных пар файлов; ошибок — 0.
- Сформированы metadata manifest и 12 date-blocked folds для 2 439 CV-eligible пар.
- Реализован и протестирован базовый preprocessing reconstruction; построено 2 439 парных feature tensors (36×100), ошибок — 0.
- Выполнен EXP-001: bidirectional cross-sensor SVC и same-sensor controls; 96 строк метрик, 19 512 predictions, 0 fold errors.
- Выполнена первичная диагностика feature shift, validity masks, temperature ranges и выбора heating/cooling участков.
- EXP-005 завершён: 2 439/2 439 пар, 0 ошибок; time-gap sessions остаются эвристикой, а не подтверждёнными физическими сессиями.
- EXP-006 завершён: 3 запуска (embargo 0/30/60 min), каждый 96 metric rows и 0 fold errors; 0-minute results точно совпали с baseline, exclusions 0/107/212 TRAIN rows.
- EXP-008 завершён локально: пользователь подтвердил `py_compile`, smoke-run (40 measurements / 2 720 channel rows / 0 errors), full-run (2 439 / 165 852 channel rows / 816 fold-stability rows / 576 OOF confusion rows / 0 errors) и полный unit suite 44/44. Численные выводы по каналам и ошибкам ещё требуют review локального `report.md` и CSV; production preprocessing/baseline не изменялись.
- EXP-009 выполнен и reviewed по report и fold-level CSV: `py_compile`, focused tests 6/6, полный suite 50/50; smoke — 24 metric rows / 3 480 predictions / 0 errors; full run — 12/12 folds, 288 metric rows / 58 536 predictions / 0 errors. `baseline_full` совпал с EXP-001 по 96 строкам (max |ΔBA| = 0). Средняя cross-sensor BA для `train_top2` выше baseline в 6/8 комбинаций Pack × направление, но fold-level выигрыш смешанный; `train_top2` ухудшает большинство A→A folds Pack_1–3 и часть B→B. Top-2 стабильно выбирает R1/R2; `train_all_scored` добавляет R11 только для сенсора B Pack_3. Production preprocessing/cache не менялись.
- Выполнен полный EXP-002: 2 439 paired measurements, 12/12 folds, 144 metric rows, 29 268 predictions, 0 errors.
- Joint-direction smoke-test после исправления max-span: 11 пар, 990 candidate rows, 0 errors.
- **Выполнен полный joint-direction diagnostic:** 571 парное измерение, 51 390 candidate rows, 0 pair-level errors; timestamp tolerance 1 sec. Результаты опубликованы в reports/joint_direction_diagnostics/.
- Пользовательский EXP-003 smoke-test: 5 пар, 90 pair rows, 1 732 runs, 0 ошибок.
- Пользовательский полный EXP-003: 535/535 пар, 9 630 pair rows, 176 195 runs, 0 ошибок; создано 12 графиков по trace_selection.
- Пользовательские unit-тесты EXP-003: 4/4 прошли; py_compile прошёл.

## 3. Ключевые численные результаты

### EXP-001: cross-sensor и same-sensor controls

SVC_RBF mean Balanced Accuracy:

| Pack | A→B | B→A | A→A control | B→B control |
|---|---:|---:|---:|---:|
| Pack_1 | 0.1667 | 0.2340 | 0.3739 | 0.3843 |
| Pack_2 | 0.1639 | 0.1639 | 0.3408 | 0.2345 |
| Pack_3 | 0.1667 | 0.1829 | 0.4383 | 0.5512 |
| Pack_4 | 0.1624 | 0.1761 | 0.1854 | 0.3059 |

Исходные таблицы:
- reports/baseline/model_results_with_controls/metrics_summary.csv
- reports/baseline/model_results_with_controls/metrics_by_fold.csv

### EXP-002: температурная калибровка классификации

Полный запуск завершён без ошибок. SVC_RBF:

| Pack / direction | Identity | Affine | Isotonic |
|---|---:|---:|---:|
| Pack_1 A→B | 0.1667 | 0.1667 | 0.1667 |
| Pack_1 B→A | 0.2340 | 0.1926 | 0.1996 |
| Pack_2 A→B | 0.1639 | 0.1903 | 0.1768 |
| Pack_2 B→A | 0.1639 | 0.1667 | 0.1667 |
| Pack_3 A→B | 0.1667 | 0.1667 | 0.1667 |
| Pack_3 B→A | 0.1829 | 0.1784 | 0.1632 |
| Pack_4 A→B | 0.1624 | 0.1713 | 0.1632 |
| Pack_4 B→A | 0.1761 | 0.1705 | 0.1760 |

Identity полностью воспроизводит baseline на 24 соответствующих SVC fold scores. Относительно identity affine: 6 оценок лучше, 11 равны, 7 хуже; mean delta −0,0031. Isotonic: 6 лучше, 11 равны, 7 хуже; mean delta −0,0062. Вывод: устойчивого улучшения нет; temperature calibration пока не кандидат на final pipeline.

Полный отчёт: reports/temperature_calibrated_baseline_full/report.md.

### Joint-direction diagnostic: полный прогон 571 пар

Метрика overlap — доля сетки 168–395 °C, покрытая пересечением выбранных температурных диапазонов A и B; это не процент совпадения строк по времени. Независимые варианты выбирают своё окно по температурному ряду каждого сенсора, но диагностика выполняется на timestamp-matched строках A/B.

Для `ind_med11_t005`:

| Pack | Групп | Cooling median / p10 | Heating median / p10 | Zero-overlap cooling / heating |
|---|---:|---:|---:|---:|
| Pack_1 | 36 | 82.44% / 77.19% | 81.45% / 81.11% | 0% / 0% |
| Pack_2 | 36 | 81.56% / 77.75% | 82.27% / 78.24% | 0% / 0% |
| Pack_3 | 36 | 91.01% / 80.16% | 94.74% / 91.27% | 0% / 0% |
| Pack_4 | 1 605 | 42.63% / 23.80% | 31.56% / 1.30% | 1.74% / 8.97% |

Pack_1–3 представлены 12 контрольными парами на Pack, не полной выборкой. Pack_4 включает 535 eligible-пар; 1 605 строк summary — это 535 пар × 3 сегментные группы.

В Pack_4 проблема стабильна во всех трёх группах (аналит, воздух, продувка): медианный overlap около 41.6–42.7% cooling и 31.4–31.7% heating. При `ind_med11_t005` медианное покрытие температурной сетки диапазоном A/B: cooling 77.92% / 44.86%, heating 74.96% / 41.01%. Медианная длина выбранных окон A/B — 239/129 строк cooling и 232/124 heating.

`ind_span_med11_t005` не дал существенного улучшения (42.64% cooling, 31.75% heating). Порог `t020` существенно хуже в Pack_4: median overlap 18.69% cooling и 0% heating; zero-overlap 17.76% / 66.04%.

Совместный ориентир `mean_med11_t005` даёт в Pack_4 92.50% cooling и 93.68% heating median overlap, без нулевых пересечений, но выбирает единое окно по средней температуре A/B. Это paired-sensor вариант, не single-sensor rule.

Подробный разбор: [review_2026-12-18.md](../reports/joint_direction_diagnostics/review_2026-12-18.md). Основные файлы:
- reports/joint_direction_diagnostics/report.md
- reports/joint_direction_diagnostics/joint_direction_summary.csv
- reports/joint_direction_diagnostics/joint_direction_candidates.csv

Вывод: не менять production preprocessing и baseline. Новый метод выбора окна пока не подтверждён как общее решение для всех Pack и не оценивался как классификатор.

## 4. Блокирующие вопросы

1. Подтвердить у организаторов карту физических пар exp150/151, exp161/165, exp167/168, exp171/172.
2. Подтвердить семантику Analyte_1…Analyte_6 внутри каждого Pack и между сенсорами.
3. Получить официальный example_run.ipynb / исходный preprocessing и сверить реконструкцию src/preprocessing.py.
4. Подтвердить, разрешены ли paired-unlabeled TRAIN records целевого сенсора для калибровки/domain adaptation.
5. Уточнить фактические условия inference: доступен только один сенсор или доступна пара A/B? От этого зависит допустимость joint preprocessing.
6. Проверить, какая метрика и какой hidden-test protocol используются организаторами.

## 5. Приоритетный план

### P0 — подтвердить ограничения задачи

Получить ответы организаторов на вопросы о парах, метках, официальной предобработке и допустимых данных target sensor. Уточнить, какие сенсоры доступны в момент inference. Не делать метод, который использует недоступные или запрещённые во время inference данные.

### P1 — EXP-003 завершён: нативные температурные кривые Pack_4

Полный EXP-003 выполнен на 535/535 eligible-парах, 9 630 строк pair/segment/selector, 176 195 кандидатных runs, 0 ошибок. Анализ: [review_2026-12-18.md](../reports/pack4_trace_diagnostics/review_2026-12-18.md).

Основные результаты для независимого med11/t005 longest selector:
- Cooling median overlap 42.63%, p10 23.80%, zero-overlap 1.74%, median time overlap 91.25%.
- Heating median overlap 31.57%, p10 1.30%, zero-overlap 8.85%, median time overlap 80.83%.
- Post-hoc best candidate pair: 42.64% cooling и 35.98% heating; этот selector использует информацию обоих сенсоров и не является deployable single-sensor правилом.
- Выбранные B окна примерно вдвое короче по длительности и температурному размаху.
- Median per-segment signed temperature A−B близок к нулю, но median per-segment mean absolute difference около 4.27–5.63 °C.

Вывод: простая смена longest на max-span и перебор альтернативных runs не устраняют проблему. Это диагностический результат, не оценка классификатора. В локальном output остались два SVG от smoke-test (14 файлов в plots при 12 sample_id в trace_selection); на метрики это не влияет, но скрипту стоит очищать старые plots перед повторным запуском.

### P2 — EXP-004 завершён: экспериментальная температура как признак

Проверены два независимых per-sensor варианта без изменения baseline:
- med11_t005_longest + абсолютная температура 168–395 °C;
- тот же selector + относительное линейное преобразование собственного диапазона каждого sweep на 168–395 °C.

Протокол: [exp004_relative_temperature_features.md](../experiments/exp004_relative_temperature_features.md). Оба feature cache и обучения завершены: 2 439/2 439 measurements, 96 metric rows и 0 fold errors для каждого варианта. Результаты: reports/exp004_med11_absolute/ и reports/exp004_med11_relative/. Ни один вариант не улучшил общий cross-sensor результат в обоих направлениях; production baseline не менять.

Новый feature builder запрещает записывать экспериментальные варианты в data/processed/baseline_features. Исходные CSV и NPZ cache не загружать в GitHub.

### P3 — EXP-005: acquisition session integrity audit (завершён)

Полный локальный прогон выполнен на 2 439/2 439 eligible-парах, 0 ошибок. Все A/B интервалы внутри пары пересекаются; 1 файл сенсора B имеет немонотонный Timestamp. Календарные границы всех четырёх Pack попадают внутрь больших time-gap candidate groups; 8 переходов между датами имеют разрывы 10.97–413.95 с. Candidate groups по порогам 15/30/60 минут дают 16/10/7 групп; на каждом пороге 5 групп пересекают даты. В 39 fold/session строках один candidate group представлен в TRAIN и TEST (строки повторяются для нескольких folds и порогов). Embargo 30/60 минут удаляет суммарно 107/212 fold-TRAIN строк и сохраняет все классы во всех 12 folds. Результаты локально: reports/exp005_session_integrity/. Эти результаты подтверждают временную близость, но не доказывают physical session leakage.

### P4 — EXP-006: temporal embargo sensitivity (завершён)

Полный локальный запуск выполнен для embargo 0/30/60 минут: каждый вариант дал 96 metric rows и 0 fold errors. 0-minute результат точно воспроизвёл старый baseline (максимальная разница BA по 96 строкам — 0.0). При 30/60 мин исключено 107/212 TRAIN rows; все 12 folds сохранили все 6 классов.

A→B почти не изменился. Для A→B mean BA по Pack оставался около baseline; отдельные изменения были не более нескольких тысячных. B→A снизился умеренно в Pack_1/Pack_3 при 60/30–60 мин, Pack_2/Pack_4 почти неизменны. Same-sensor controls немного снизились, особенно B→B в Pack_4. Вывод: embargo 30/60 min не объясняет плохой cross-sensor transfer. Primary date-blocked CV и baseline остаются без изменений; embargo — только sensitivity analysis.

### P5 — EXP-007: mask-aware sensor-domain shift audit (full run выполнен)

Добавлены scripts/mox_exp007_domain_shift.py, tests/test_exp007_domain_shift.py и протокол experiments/exp007_mask_aware_domain_shift.md. Скрипт читает локальный baseline feature cache и ровно один TEST fold на sample_id. Он отдельно сравнивает signal medians по собственным masks сенсоров, paired curve metrics только по общим valid points, mask disagreement, class separability внутри Pack и (опционально) OOF error association с SVC_RBF predictions. Нет обучения модели, адаптации или изменения preprocessing. Пользователь подтвердил локальную компиляцию без ошибок, focused tests 5/5, полный suite 28/28, smoke-test 40 measurements / 1 360 channel rows / 0 errors и полный прогон 2 439 measurements / 82 926 channel rows / 0 errors. Численные выводы ожидают анализа report.md; далее выполнить OOF prediction join с EXP-006.

### P6 — проверить официальный preprocessing

Сверить одни и те же CSV и промежуточные выходы с notebook организаторов. Особое внимание: порядок первых трёх групп, разбор UserLabel/Cycle, правило выбора длиннейшего run, фильтрация T_mean, интерполяция и знак компенсации. Не менять основной pipeline до сопоставления.

### P7 — модельная настройка после аудита

После завершения аудита данных и сверки официального preprocessing сформулировать новые ablation experiments; рассматривать SVC C/gamma, альтернативные классификаторы и domain adaptation только при подтверждённых данных и допустимости inference-протоколом:
- отдельно проверить несколько заранее заданных значений SVC C/gamma;
- сравнить подходящие альтернативные классификаторы;
- выбирать модель только внутри корректной validation-стратегии;
- не подменять основной baseline до независимого подтверждения выигрыша.

### P8 — стабилизация решения

После появления честного выигрыша: зафиксировать зависимости, чистую установку, end-to-end инструкцию, финальную модель/сборку, отчёт с метриками и презентацию.

## 6. Локальные команды и безопасность Git

Команды выполняются из корня репозитория. Сырые CSV и NPZ-кэш не загружать в GitHub. Перед добавлением отчётов обязательно проверять `git status --short` и размеры файлов. Обычно сохранять report.md, metrics_summary.csv, metrics_by_fold.csv, calibration_parameters_by_fold.csv, confusion_matrix.csv и fold_errors.csv; `predictions.csv` добавлять только при осознанной необходимости.

После каждого эксперимента обновлять этот файл и соответствующий protocol/review.


### История первого smoke-test EXP-004

Первоначальные 12-sample smoke caches и неуспешные запуски trainer на неполных caches были только проверкой раннего этапа и не являлись оценкой модели. Они полностью заменены последующими полными запусками: для EXP-004A и EXP-004B построено по 2 439/2 439 feature pairs, каждый trainer сформировал 96 metric rows и 0 fold errors. Актуальные результаты находятся в reports/exp004_med11_absolute/ и reports/exp004_med11_relative/.


### EXP-007 результаты (первичный review)

Полный mask-aware domain-shift audit обработал 2 439/2 439 measurements, 82 926 channel rows, 0 ошибок. Pack_1–3 имеют median common mask coverage 68.5–78%; Pack_4 — 0% в cooling/heating, поэтому paired curve metrics для Pack_4 не поддержаны. Максимальные robust shift values для R11 Pack_3 heating не интерпретировать: R11/R12 имеют ранее подтверждённые near-zero signal levels, из-за чего нормирующий IQR может быть нестабилен. R1/R2 Pack_3 — кандидаты для дополнительной проверки. OOF error association не показывает устойчивой положительной корреляции; анализ не контролирует class/date confounding. См. experiments/exp007_results_review_2026-12-18.md.


**EXP-007 OOF-only fix:** после пользовательского OOF join выявлена ошибка pandas dtype: string columns из sample-shift CSV агрегировались как строки. Исправлено явным `pd.to_numeric(..., errors="coerce")` для shift score и mask metrics; добавлен regression test для string-valued CSV input. Commit `b54cffd`. Требуется локальный py_compile/unit tests и повтор OOF-only join; полный 2 439-sample feature diagnostic повторять не нужно.


## 7. Обновление 18.12.2026 — EXP-007 OOF denominator audit и EXP-008

EXP-007 OOF join исправлен: общий error rate рассчитывается по всем SVC_RBF predictions через left join; Spearman и error rate на scored subset — только по строкам с finite shift score. В отдельные поля вынесены отсутствующие строки sample-shift и строки с пустым score. Добавлены проверки duplicate prediction keys, duplicate sample IDs и нулевого совпадения. На маленьком тесте 3/4 неверных prediction означают all-prediction error rate 0.75; среди двух scored rows ошибочен 1/2, то есть 0.50.

Добавлены EXP-008 script, unit tests, protocol и README. Скрипт предназначен для локального feature cache: channel summary, class separability, TRAIN-only fold rank stability, TEST-only diagnostic metrics, SVC_RBF OOF confusion, target-side mask support/error table и Pack_4 canonical-grid support. Не обучает модель и не меняет baseline. Пользователь подтвердил `py_compile`, smoke/full run и 44/44 unit tests. Full run обработал 2 439 measurements, сформировал 165 852 channel rows, 816 fold-stability rows и 576 OOF confusion rows при 0 ошибках. Локальные EXP-008 CSV/report остаются вне Git и ожидают содержательного review; до него никакие каналы не выбираются и preprocessing не меняется.



### EXP-008 audit refinements

The EXP-008 diagnostic additionally compares A/B channel-rank agreement using Spearman correlation of the two sensor-specific TRAIN ranks within each fold/phase. OOF channel-margin diagnostics compare each target TEST sample with source-TRAIN class medians per channel; this is not attribution of the fitted multivariate SVC and is marked diagnostic-only. For 2,439 measurements the feature table contains 165,852 rows and the 12 date folds produce 816 fold-stability rows. User-side compile/tests/full run remain pending.


## 8. EXP-008 review и EXP-009 запуск

EXP-008 report, переданный пользователем 18.12.2026, показывает, что R1/R2 стабильно занимают первые два места в TRAIN-fold channel ranking. В 14–15 из 17 каналов на комбинацию Pack × phase × sensor отмечены near-zero signal/variability флаги; это относится к текущему компенсированному feature cache и не доказывает физическую неработоспособность каналов. Разделимость R1/R2 умеренная и сильно зависит от Pack/sensor: Pack_3 B наиболее выражен (between/within до 3.35, mean pair overlap около 0.38–0.45), Pack_2 B слабый (overlap около 0.89–0.91). A/B TRAIN-rank agreement преимущественно низкий/нестабильный; fold count мал.

Pack_4 support особенно ограничен: медианное покрытие абсолютной температурной сетки A — 8% cooling / 13% heating, B — 19% / 15%; медианное A∩B coverage равно 0% в обеих фазах. В OOF error-by-coverage нет устойчивого монотонного снижения ошибок при большем coverage в Pack_1–3; в Pack_4 почти все измерения попадают в нижний coverage bin, поэтому градиент там не оценивается. Coverage недостаточно, чтобы объяснить transfer gap в одиночку.

Подготовлен EXP-009: baseline_full parity control против train_top2 и train_all_scored. Отбор channel IDs пересчитывается отдельно для каждой fold/direction/phase только по labeled TRAIN measurements исходного сенсора; target TEST не участвует. Production preprocessing/cache не изменяются. Локальный прогон ещё не выполнялся.


## 9. EXP-009 local execution (18.12.2026)

Пользователь подтвердил после pull commit `162ef23`:
- `py_compile` прошёл;
- focused EXP-009 tests: 6/6 OK;
- полный unit suite: 50 tests, OK;
- smoke run: 1/12 fold, 24 metric rows, 3 480 predictions, 0 fold errors;
- full run: 12/12 folds, 288 metric rows, 58 536 predictions, 0 fold errors.

Baseline parity проверен по переданному report: 96 строк `baseline_full` сопоставлены с EXP-001, max absolute BA delta = 0.0. Подробный результат — ниже.

## 10. EXP-009 results review (18.12.2026)

`train_top2` сокращает 3 600 признаков до 600 (−83.3%). По средним SVC_RBF BA cross-sensor результат улучшился в 6 из 8 комбинаций Pack × direction:

| Pack | A→B baseline → top-2 | B→A baseline → top-2 |
|---|---:|---:|
| Pack_1 | 0.1667 → 0.1750 | 0.2340 → 0.2488 |
| Pack_2 | 0.1639 → 0.1667 | 0.1639 → 0.1777 |
| Pack_3 | 0.1667 → 0.1806 | 0.1829 → 0.1961 |
| Pack_4 | 0.1624 → 0.1624 | 0.1761 → 0.1761 |

Но fold-level картина слабее среднего: в A→B `train_top2` выше baseline в 5 folds, ниже в 2 и равен в 5; в B→A выше в 7, ниже в 2 и равен в 3. Для Pack_4 все 12 направленных/контрольных fold scores совпали с baseline, несмотря на сокращение признаков. Выигрыш не следует считать устойчивым междатным эффектом при 2–4 folds на Pack.

Same-sensor controls показывают цену абляции: A→A top-2 выше baseline только в 1 fold, ниже в 8, равен в 3; B→B выше в 2, ниже в 6, равен в 4. Наиболее заметные просадки B→B наблюдаются в Pack_3 (включая −0.0951 на дате 2026-10-17). Поэтому feature selection не является универсальным улучшением классификатора.

`train_all_scored` совпадает с `train_top2` во всех Pack/направлениях, кроме Pack_3 при source sensor B: он добавляет R11 к R1/R2 (800 вместо 600 features). В B→A средняя BA ниже top-2 (0.1884 против 0.1961); в B→B чуть выше (0.5117 против 0.5078), но с отдельными fold-level просадками. Top-2 выбор R1/R2 повторяется во всех folds, направлениях и фазах. R11 в Pack_3 B all-scored выбирается во всех четырёх folds для обеих фаз, но это не доказывает его переносимость.

Вывод: EXP-009 — положительный exploratory сигнал именно для cross-sensor transfer в Pack_1–3 при сокращении признаков, но не подтверждённый новый baseline. Средние BA остаются близки к случайному ориентиру, fold count мал, same-sensor controls часто ухудшаются. Сохранить production preprocessing, cache, feature schema и baseline без изменений. Следующий анализ — confusion matrix/per-class recall и error pairs для cross-sensor top-2 против baseline; после этого отдельно решать, стоит ли проверять более устойчивую/регуляризованную схему выбора.

Локальные отчёты и predictions не загружать в Git.

## 11. EXP-009 pooled OOF class-error review (18.12.2026)

Пользователь передал pooled out-of-fold confusion matrix для SVC_RBF, cross-sensor directions, сравнение `baseline_full` и `train_top2`.

Ключевые наблюдения по per-class recall:
- Pack_1 A→B: baseline recall = 1.0 только у Analyte_6; top-2 частично восстанавливает Analyte_1/2/3 (0.115/0.185/0.133), но снижает Analyte_6 до 0.632; Analyte_4/5 остаются 0.
- Pack_3 A→B: baseline также распознаёт только Analyte_6; top-2 даёт recall Analyte_4=0.220 и Analyte_5=0.308, небольшие значения для Analyte_1–3, но Analyte_6 падает до 0.473.
- Pack_2 A→B: baseline в основном распознаёт Analyte_1 (0.558) и Analyte_5 (0.391); top-2 переносит значительную часть распознавания с Analyte_1 (0.000) на Analyte_2 (0.569), Analyte_5 остаётся 0.391.
- Pack_3 B→A: top-2 повышает Analyte_6 с 0.062 до 0.479 и Analyte_1 с 0.507 до 0.581, но снижает Analyte_5 с 0.308 до 0.035; Analyte_3 становится 0.
- Pack_1 B→A также показывает trade-off: Analyte_1/2/6 улучшаются, Analyte_4/5 ухудшаются.
- Pack_4: per-class recall baseline и top-2 совпадает во всех показанных классах и направлениях.

Pooled confusion pairs показывают, что Pack_3 A→B top-2 сокращает ошибочные предсказания Analyte_6 для истинных Analyte_1–5, но часть ошибочной массы переводится в Analyte_5 (например, истинный Analyte_1→predicted Analyte_5: 0→75; Analyte_3→Analyte_5: 0→71). Для Pack_1 A→B ошибки многих классов в Analyte_6 также снижаются, но часть объектов всё ещё ошибочна. В Pack_3 B→A top-2 резко сокращает Analyte_6→Analyte_5 (57→3), одновременно меняя другие class-pair confusions.

Важно: это pooled OOF recalls, рассчитанные по суммарным confusion counts всех folds, а не средние recall по folds; они не обязаны давать ровно то же значение, что unweighted mean fold BA. Названия Analyte_1…6 остаются pack-scoped, их физическая/химическая семантика не подтверждена. Наблюдения свидетельствуют о перераспределении ошибок, а не о решённой задаче transfer.

Следующий шаг: read-only аудит исходных OOF predictions/confusion matrix с проверкой sample counts, per-fold × per-class recall, истинного распределения и predicted distribution, а также top confusion pairs. Не обучать новую модель и не менять preprocessing/cache/baseline до выяснения, устойчив ли эффект по датам и какие ошибки исправляются/создаются.

## 12. EXP-010 — prediction-level error transition audit (18.12.2026)

**Статус:** полный локальный audit завершён; агрегированные отчёты опубликованы в reports/exp010_prediction_error_audit/ на ветке exp010-prediction-error-audit и доступны также из ветки EXP-011.

Результат integrity gate:
- Проверено 58 536 OOF predictions в 288 группах.
- 879 integrity checks, ошибок — 0.
- Пересчитаны все 288 Balanced Accuracy; максимальная абсолютная разница с metrics_by_fold.csv — 0.
- Между baseline_full и двумя ablation variants проверены парные переходы sample-level; raw predictions остались локально.

Для SVC_RBF train_top2 дал положительный net correct count в cross-sensor направлениях Pack_1–3, но эффект не универсален: Pack_3 B_to_B потерял 32 правильных измерения, а same-sensor A_to_A в Pack_1/2/3 потерял 13/9/50 соответственно. В Pack_4 predictions не изменились. Для Pack_3 B_to_A train_top2 дал +16 net correct, тогда как train_all_scored дал −3. Это умеренный exploratory сигнал для top-2 в части transfer tasks, но не новый production baseline.

Главный вывод: train_top2 меняет решения на уровне отдельных samples и иногда улучшает cross-sensor counts, но сохраняет существенный trade-off исправленных и новых ошибок. Среднюю BA нельзя интерпретировать как универсальное улучшение. Подробные таблицы — в EXP-010 report, error_transitions.csv, confusion_pair_changes.csv и per_fold_class_recall.csv.

Production preprocessing/cache/baseline не изменялись. EXP-010 не обучал модели.

## 13. EXP-011 — date-aware model development: full results reviewed (18.12.2026)

**Статус:** полный EXP-011 выполнен, агрегаты проверены и опубликованы в `reports/exp011_model_development_v2/` (commit `70a1f66`, ветка `exp011-model-development`). Production preprocessing/cache/baseline не изменялись.

### Проверки целостности
- Полный run: 12/12 outer folds, 384 строки `metrics_by_fold.csv`, 78 048 sample-level predictions (локально), 144 строки `tuning_by_fold.csv`, 0 fold errors.
- `metrics_summary.csv`: 128 агрегированных строк; `confusion_matrix.csv`: 13 824 ячейки для 384 групп.
- `fold_errors.csv` пуст.
- Сверка `baseline_full + SVC_RBF_baseline` с EXP-001: 48/48 совпадений, max |ΔBA| = 0.
- Проверены `outer_train_dates` и `inner_fold_dates`: 0 пересечений внутренних train/validation и 0 попаданий outer TEST date во внутренние splits.
- Из 144 tuning records: 36 `tuned_inner_date_cv`, 96 `fixed_predeclared`, 12 `fallback_no_valid_inner_date_cv`. Восемь fallback относятся к Pack_2 (в outer TRAIN только одна acquisition date); четыре — к Pack_4 `train_top2`, где inner top-2 selection завершился recorded ValueError fallback.
- `selected_channels_by_fold.csv`: 96 строк, только `source_sensor_labeled_TRAIN_only`; в этом run выбраны R1/R2.
- Локальная проверка: py_compile пройден; EXP-011 tests 8/8; полный unit suite 74/74; smoke и full run завершились.

### Результаты cross-sensor transfer

Balanced Accuracy, среднее по outer folds, только `baseline_full`:

| Pack | A→B ExtraTrees | A→B SVC_RBF baseline | B→A ExtraTrees | B→A SVC_RBF baseline |
|---|---:|---:|---:|---:|
| Pack_1 | 0.2606 | 0.1667 | 0.2360 | 0.2340 |
| Pack_2 | 0.2070 | 0.1639 | 0.1457 | 0.1639 |
| Pack_3 | 0.2659 | 0.1667 | 0.2473 | 0.1829 |
| Pack_4 | 0.1822 | 0.1624 | 0.1781 | 0.1761 |

- `ExtraTrees + baseline_full` превзошёл SVC_RBF baseline в A→B на 12/12 outer folds (P1 3/3, P2 2/2, P3 4/4, P4 3/3). Это наиболее устойчивый сигнал EXP-011.
- В B→A тот же ExtraTrees неоднороден: 6 folds лучше и 6 хуже; заметный выигрыш Pack_3, ухудшение Pack_2.
- `LinearSVC_fixed` даёт более высокие средние B→A BA, чем SVC baseline, но во время smoke/full run оставались `ConvergenceWarning`; этот кандидат нельзя объявлять победителем до отдельной проверки сходимости.
- `train_top2` не универсально лучше `baseline_full`; RBF tuning также не даёт стабильного cross-sensor выигрыша.
- Cross-sensor BA остаётся низкой и pack-/direction-dependent. Результат exploratory, не production baseline.

### Следующий шаг: PyTorch compliance gate
EXP-012 перепроектирован как PyTorch source-only baseline, чтобы основная обучаемая модель соответствовала техническому требованию. Оригинальный preprocessing и официальный split/scoring всё ещё требуют уточнений, но не блокируют разработку изолированного source-only кандидата на текущем исследовательском протоколе. Target adaptation остаётся запрещённой до подтверждения target-data policy. Подробности: [EXP-012 PyTorch protocol](../experiments/exp012_pytorch_source_only.md) и [compliance audit](official/COMPLIANCE_AUDIT_2026-12-18.md).



## 14. Официальные требования и блокирующие вопросы (18.12.2026)

Текст конкурсного задания, положения и технического описания извлечён и проверен. Подробная матрица «требование → реализация → доказательство → пробел» находится в [docs/official/COMPLIANCE_AUDIT_2026-12-18.md](official/COMPLIANCE_AUDIT_2026-12-18.md).

Основные выводы:
- Официальный baseline описывает 168–395 °C, 100 точек, G=1/R, маски и компенсацию air − p2. Слайд технического описания показывает противоположный знак p2 − p2_air; требуется parity-check с оригинальным notebook.
- src/preprocessing.py остаётся независимой реконструкцией. Оригинальный example_run.ipynb в текущем дереве GitHub отсутствует.
- Собственные 12 leave-one-date-out folds не являются подтверждённым official hidden-test protocol; split, BA₁/BA₂, направления и агрегация будут уточнены организаторами.
- Target unlabeled/calibration access не подтверждён. Не использовать target adaptation до ответа.
- Технические требования указывают PyTorch и/или TensorFlow; принято решение обучать основную финальную модель на PyTorch. SVC/ExtraTrees из EXP-011 остаются исследовательскими ориентирами.
- По EXP-011 модельные результаты остаются исследовательскими. EXP-012 перепроектирован на PyTorch и будет использовать те же folds как source-only candidate.

Официальные сроки: сдача 11.01.2027, 23:59 МСК; очный финал 30.01.2027. Раздел 11 Положения предусматривает широкую безвозмездную неисключительную лицензию; согласие каждого правообладателя команды и перечень сторонних компонентов нужно проверить до отправки.


## 15. План до сдачи — 18.12.2026

Полный пошаговый план и критерии перехода между этапами: [docs/official/ROADMAP_TO_SUBMISSION_2026-12-18.md](official/ROADMAP_TO_SUBMISSION_2026-12-18.md).

Этап 1 локального поиска завершён: Pack_1…Pack_4, пять диагностических ZIP, тематические архивы в Downloads и стандартные папки Windows проверены; оригинальный example_run.ipynb/transform classes не найдены. Подробнее — в разделе 16 и roadmap. Текущий этап — PyTorch EXP-012.

Работа выполняется пакетами безопасных read-only команд (обычно 3–6 за раз). Перед изменяющими командами отдельно проверять точный список файлов. Не использовать git add ., не удалять untracked reports, не загружать raw CSV/cache/NPZ/predictions.

## 16. Локальный поиск оригинального preprocessing — завершён (18.12.2026)

Папки Pack_1…Pack_4 содержат в сумме 6 021 CSV и не содержат вспомогательного кода. Пять диагностических ZIP из папки датасетов содержат только отчёты. Три тематических ZIP в Downloads оказались копиями нашего репозитория; оригинальные `example_run.ipynb` и transform classes не найдены. Поиск по Desktop/Downloads/Documents выявил только нашу реконструкцию, тесты, копию проекта и сторонние файлы виртуальных окружений. Массовый перебор архивов с произвольными именами прекращён.

**Следующий шаг:** выполнить read-only аудит локальной среды для PyTorch; затем реализовать source-only MLP smoke в EXP-012. Параллельно запросить у организаторов notebook/transform-код, официальный split/scoring, target-data policy и знак компенсации. Target adaptation остаётся отложенной.


## 17. Переход на PyTorch для соответствия технической среде (18.12.2026)

**Решение:** основной конкурсный train/inference path реализовать на PyTorch. В конкурсном задании в разделе «Техническая среда» указано «PyTorch и/или TensorFlow»; п. 6.2 Положения повторяет это требование. П. 7.5 о сторонних библиотеках трактуется как разрешение вспомогательных компонентов в пределах кейса, но не как отмена явного framework requirement.

- EXP-001/011 SVC, LinearSVC и ExtraTrees не удаляются; они остаются исследовательскими baseline/reference, не основным финальным кандидатом.
- Новый EXP-012: PyTorch source-only MLP на исходном входе 36×100; затем при оправданном результате — компактная 1D-CNN.
- Все fit-параметры, нормализация, early stopping и выбор модели обучаются только на source TRAIN; inner CV date-grouped внутри outer TRAIN; outer TEST — только итоговая оценка.
- Target unlabeled/pair adaptation не применяется до подтверждения правил организаторов.
- Перед установкой PyTorch проверить доступные Python-интерпретаторы, точные версии ОС/torch и CPU/GPU. В PyTorch 2.14 заявлена поддержка Windows wheels для Python 3.15; финально сверить wheel/устройство на локальной машине.

План: [experiments/exp012_pytorch_source_only.md](../experiments/exp012_pytorch_source_only.md).


## 18. EXP-012 — локальная среда и подготовка runner (historical checkpoint, 18.12.2026)

Пользователь подтвердил:
- отдельное окружение `%LOCALAPPDATA%\sber-hakaton-pytorch-venv`, Python 3.12.1;
- PyTorch 2.16.0+cu135, CUDA runtime 13.5, NumPy 2.5.5;
- `torch.cuda.is_available() == True`, GPU NVIDIA GeForce RTX 3060 Laptop;
- матричное умножение 2048×2048 выполнено на `cuda:0`, результат конечный, NumPy bridge работает;
- local baseline feature cache: 2 439 cached measurements, 7 838 fold rows, 12 unique outer folds, 0 missing sample IDs; NPZ содержит конечные `X_A/X_B` формы 36×100.

Добавлены в ветку:
- `scripts/mox_exp012_pytorch.py` — source-only MLP trainer/evaluator без pandas и scikit-learn;
- `tests/test_exp012_pytorch.py` — unit tests формы, бинарных масок, train-only normalization, date splits и metrics;
- обновлён протокол `experiments/exp012_pytorch_source_only.md`.

Модель: MLP 3600→128→64→6 с GELU и AdamW. Два predeclared dropout кандидата (0.20/0.35) выбираются только по inner leave-one-date-out CV в outer TRAIN. Если inner split неполон по классам, используется фиксированный fallback без случайного sample split. Нормализация обучается отдельно только на валидных source TRAIN значениях; target TEST получает эти же статистики. A→B/B→A — transfer, A→A/B→B — диагностические controls.

**Статус проверки кода:** код опубликован в рабочей ветке, но локальный compile, unit tests и один-fold CUDA smoke-test ещё не выполнялись. Full run не запускать до review smoke. Sample-level `predictions.csv` остаётся локальным; raw CSV и NPZ cache не загружать.


## 19. EXP-012 — one-fold smoke review (historical checkpoint, 18.12.2026)

Один fold `Pack_1_leave_date_2026-10-06` успешно завершён на CUDA: 4 metric rows, 8 tuning records, 0 fold errors; unit tests 10/10, py_compile OK.

Balanced Accuracy: A→B 0.2681; A→A 0.2742; B→A 0.2700; B→B 0.2376. A→B per-class recall (Analyte_1…6): 0.000/0.000/0.971/0.000/0.238/0.400. B→A: 0.364/0.455/0.000/0.190/0.571/0.040. Качество выше uniform six-class reference 0.1667, но наблюдается сильный class-collapse; одного fold недостаточно для оценки устойчивости. Следующий шаг — полный заранее запланированный 12-fold EXP-012 без изменения архитектуры и без использования outer TEST для выбора.


## 20. EXP-012 — full 12-fold evaluation reviewed (18.12.2026)

Пользователь выполнил полный CUDA-run и отправил агрегированные результаты в рабочую ветку (commit 4da89a2). Run metadata подтверждает Python 3.12.1, PyTorch 2.16.0+cu135, CUDA runtime 13.5, NVIDIA RTX 3060 Laptop GPU, seed 42 и deterministic algorithms. Получено 48 metric rows, 96 tuning records и 0 fold errors.

### Результаты EXP-012

Средняя Balanced Accuracy:

| Pack | A→B MLP | B→A MLP | A→A control | B→B control |
|---|---:|---:|---:|---:|
| Pack_1 | 0.1982 | 0.2232 | 0.3292 | 0.2905 |
| Pack_2 | 0.1863 | 0.2003 | 0.2913 | 0.2981 |
| Pack_3 | 0.2581 | 0.2309 | 0.4471 | 0.4643 |
| Pack_4 | 0.1832 | 0.1755 | 0.2109 | 0.3466 |
| **Все 12 folds** | **0.2124** | **0.2100** | **0.3326** | **0.3637** |

Transfer modestly exceeds six-class uniform reference 0.1667, but controls remain higher in every Pack. Pooled confusion matrices show severe class-specific weaknesses: A→B Analyte_4 recall is only 0.00–0.05 across Packs; B→A has very low recall for Analyte_2/Analyte_4 in Packs 2–4. A single overall BA therefore overstates uniformity of class recognition.

Pack_2 requires a caveat: both outer folds and both source sensors used the predeclared fallback, with inner_folds=0 and fixed 50 epochs, because a valid date-grouped inner CV was unavailable. These four metric rows did not undergo inner-CV tuning.

Compared with EXP-011 baseline_full ExtraTrees, the PyTorch MLP does not show a universal gain: A→B is lower in Packs 1–3 and roughly tied in Pack_4; B→A improves notably only in Pack_2 and is close/lower elsewhere. ExtraTrees remains a historical reference, not the compliant PyTorch train/inference path.

**Decision:** EXP-012 passes the technical full-run gate, but is not a validated transfer solution or official competition score. Do not start a broad hyperparameter sweep. The next priority is preprocessing parity against the organizers' notebook/transform code, confirmation of class mapping and official hidden-test/scoring rules, and clarification of target-data policy. Only after parity should a narrow, predeclared source-only PyTorch improvement be evaluated. Target adaptation remains off-limits until explicitly confirmed.

Detailed protocol and class-wise review: [EXP-012](../experiments/exp012_pytorch_source_only.md#14-полный-12-fold-запуск-и-review-результатов-18122026). Aggregate reports: reports/exp012_pytorch_source_only/.


## 21. EXP-013 — PyTorch source-only top-2 channel selection (исторический checkpoint до full run)

Гипотеза основана на EXP-009: source-TRAIN-only выбор двух физических каналов на каждую фазу дал небольшой прирост cross-sensor SVC BA в 6 из 8 сочетаний Pack × направление. EXP-012 использовал все 17 каналов на каждой фазе. Проверяется, снизит ли top-2 вход переобучение MLP на сенсор-специфичные признаки.

Добавлены:
- scripts/mox_exp013_pytorch_top2.py — PyTorch runner;
- tests/test_exp013_pytorch_top2.py — focused tests селектора;
- experiments/exp013_pytorch_source_top2.md — зафиксированный протокол и команды запуска.

В каждом inner fold каналы выбираются заново на inner TRAIN. После tuning selector обучается на полном outer source TRAIN. Те же физические IDs применяются к source TRAIN/source TEST/target TEST; маски валидности сохраняются. Target TRAIN и target labels для подбора не используются. EXP-012, baseline cache и src/preprocessing.py не изменяются.

**Исторический статус на момент первоначальной записи (до полного запуска):** runner и протокол были опубликованы, а локальные py_compile, focused tests, CUDA smoke и full 12-fold run ещё ожидали подтверждения. Этот checkpoint более не актуален; фактический compile/tests/smoke/full-run результат и сравнение с EXP-012 приведены в разделе 22.


### EXP-013 smoke-test checkpoint (18.12.2026; историческая запись до полного запуска)

Этот checkpoint superseded разделом 22 ниже. Полный run и review завершены.

Runner compilation succeeded, four focused tests passed, and one-fold CUDA smoke completed with 4 metric rows and 0 fold errors. На момент первоначальной записи full 12-fold evaluation ещё ожидался; впоследствии он был выполнен и reviewed (см. раздел 22). Smoke-test сам по себе не доказывает улучшение качества.


## 22. EXP-013 — полный 12-fold review и решение (18.12.2026)

Полный результат опубликован в рабочей ветке exp011-model-development, commit ce5d327. Локальный пользовательский лог подтверждает CUDA, 12/12 outer folds, 48 metric rows и 0 fold errors. Run metadata: Python 3.12.1, PyTorch 2.16.0+cu135, NumPy 2.5.5, NVIDIA GeForce RTX 3060 Laptop GPU, seed 42. В tuning_by_fold.csv — 80 успешных inner tuning records.

### Balanced Accuracy

| Pack | A→B | B→A | A→A control | B→B control |
|---|---:|---:|---:|---:|
| Pack_1 (3 folds) | 0.1982 | 0.2547 | 0.3292 | 0.2696 |
| Pack_2 (2 folds) | 0.1729 | 0.2003 | 0.2790 | 0.2981 |
| Pack_3 (4 folds) | 0.2581 | 0.2092 | 0.4471 | 0.4776 |
| Pack_4 (3 folds) | 0.1865 | 0.1641 | 0.2046 | 0.3323 |
| **Все folds (fold-weighted mean)** | **0.2110** | **0.2078** | **0.3290** | **0.3594** |

Сравнение с EXP-012 на тех же folds:
- A→B: 0.2124 → 0.2110 (Δ −0.0014);
- B→A: 0.2100 → 0.2078 (Δ −0.0022);
- A→A control: 0.3326 → 0.3290;
- B→B control: 0.3637 → 0.3594.

По Pack transfer delta EXP-013 − EXP-012:
| Pack | Δ A→B | Δ B→A |
|---|---:|---:|
| Pack_1 | 0.0000 | +0.0315 |
| Pack_2 | −0.0134 | 0.0000 |
| Pack_3 | 0.0000 | −0.0217 |
| Pack_4 | +0.0033 | −0.0115 |

### Selector stability and tuning fallbacks

В 24 final outer source-model runs выбран один и тот же набор: cooling R1/R2, heating R1/R2. Это означает, что адаптивный selection фактически свёлся к фиксированному top-2 набору.

Четыре Pack_2 source-model runs использовали fallback_fewer_than_two_train_dates (inner_folds=0, фиксированные 50 epochs). Ещё четыре Pack_4 runs для outer dates 2026-10-20 и 2026-10-21 использовали fallback_inner_channel_selection_failed:ValueError (inner_folds=0, 50 epochs). Runner сохраняет только тип исключения, поэтому точная причина Pack_4 fallback из текущего run log не установлена. Outer run при этом завершился без fold errors.

### Интерпретация и решение

- EXP-013 не улучшил общий transfer BA относительно EXP-012: оба transfer направления немного ухудшились.
- Один локальный плюс Pack_1 B→A не является устойчивым меж-Pack улучшением.
- Same-sensor controls остаются существенно выше transfer; class-specific errors остаются предметом диагностики.
- EXP-013 — законченный исследовательский отрицательный/нейтральный результат, не production baseline.
- Не расширять hyperparameter grid и не выбирать модель по outer TEST.
- Не менять reconstructed production preprocessing, baseline cache или EXP-012.
- **Исторический следующий приоритет после EXP-013 (до PT-004F/G/H):** запросить оригинальный organizer notebook/transform code, выполнить parity audit и уточнить split/scoring, class mapping, target-data policy и inference scenario. Он заменён более поздним активным приоритетом из актуального snapshot в начале этого документа: получить ответы на шесть текущих вопросов и пройти preprocessing decision gate.

Агрегаты: reports/exp013_pytorch_source_top2/. Подробный экспериментальный разбор: experiments/exp013_pytorch_source_top2.md. Исторический раздел 21 ниже описывает состояние до полного запуска EXP-013; текущим считается этот раздел 22.

## M21 — humidity modality dropout (25.12.2026; PRE-REGISTERED, NOT STARTED)

- Registered one source-only research hypothesis in configs/m21_humidity_modality_dropout.json and experiments/exp021_humidity_modality_dropout.md.
- Intervention is fixed sample-wise whole-humidity-modality dropout p=0.20 in training only; inference architecture and full M18 14-feature input remain unchanged. No probability sweep.
- Motivation uses only saved source-side evidence: M20 source BACC +0.003385 over M18, inner-validation +0.008017 (descriptive; already used for epoch selection), weak inner/outer delta Spearman 0.2298, and high gate means in six all-source source-only refit histories. Training gate telemetry is not validation evidence and does not prove overfitting. No target errors/gates/labels informed the hypothesis.
- Frozen protocol: same nested_pack_date_grouped_3fold_v1, seeds 42/43/44, 72 outer / 216 inner rows, source-only normalization and epoch selection, plus inner sample predictions/per-class metrics/confusion matrices/gate trajectories.
- Source GO: BACC ≥0.585809, macro-F1 ≥0.556899, max mean class-recall drop vs M18 ≤0.05, ≥5/8 Pack×direction contexts no worse than M18−0.01, ≥6/12 outer-TRAIN H-signal gates per direction, and all integrity gates pass.
- Target stage remains conditional on Source GO; strict zero-shot, source-only fit, prediction hash/key coverage before labels; research-only, never automatic production promotion.
- Pre-registration file hashes and all evidence hashes are recorded in W0009 of docs/RESEARCH_WORKLOG.md.
- No M21 code/training, target access, M0/preprocessing/P8 changes, staging, commit, push or merge.

**Next single task:** implement M21 in isolated module/runner and focused tests; validate compile and source-only smoke before any nested Source CV.


## M21 Source CV result — Research NO-GO (25.12.2026)

- Full registered source-only matrix completed: 72 outer run/seed rows, 216 inner folds; predictions, inner validation diagnostics and gate histories persisted.
- M21 mean Source BACC 0.582499 vs frozen minimum 0.585809; macro-F1 0.553692 vs minimum 0.556899. Both primary source gates failed.
- Delta vs M18: BACC -0.004925; macro-F1 -0.003796. Delta vs M20: BACC -0.008310; macro-F1 -0.008207.
- Other checks: max mean class-recall drop 0.034030 (limit 0.05); Pack-by-direction contexts 5/8 (minimum 5); H-signal gates A-to-B 12/12; B-to-A 12/12.
- Independent audit: PASS. Outer/inner predictions reproduce stored metrics, split/key/true-class parity verified; exact details in artifacts/m21_humidity_modality_dropout_20261225/source_cv/INDEPENDENT_AUDIT_REPORT.md.
- Target stage blocked: target_used=false; target_inference_authorized=false. No target labels/features/checkpoints/predictions used or created. Production M0/preprocessing/P8 unchanged.
- See W0010 in docs/RESEARCH_WORKLOG.md and experiments/exp021_humidity_modality_dropout_results.md.


## M21 source error-structure diagnosis — descriptive only (25.12.2026)

- Completed paired outer source prediction diagnosis across M18/M20/M21: 16,737 prediction keys, 72 direction/fold/seed groups; key and true-class parity preserved.
- Mean-run BACC: M18 0.587424; M20 0.590809; M21 0.582499. Mean-run macro-F1: M18 0.557488; M20 0.561899; M21 0.553692.
- Paired correctness transitions, Pack×direction results, class recalls and confusion transitions are in artifacts/m21_humidity_modality_dropout_20261225/source_cv/posthoc_error_structure/.
- This is descriptive only; M21 remains Research NO-GO. No M21 retuning and no target features/labels accessed.
- W0011 in docs/RESEARCH_WORKLOG.md records methods, limitations and hashes.


## W0045 — phase-residual model strategy review (2026-12-27)

- Selected one candidate for future review: phase-residual representation [purge reference, analyte−purge, post-air−purge] with independent masks, using the existing mask-aware MLP family. This preserves post-exposure recovery instead of averaging purge and post-air into one reference. It is a falsifiable hypothesis, not a measured improvement.
- Owner-confirmed local Pack_3 working cohort: **1,025 paired IDs**. Lock all 1,025 for a local Source-only control/candidate comparison and retain the disputed ID. This is not relabelled as the organizer's official 1,024-pair core; official membership remains a separate caveat, not a blocker to local Source research.
- The same control/candidate IDs, folds, directions, seeds and Source-TRAIN-only normalization are required. Draft gate: +0.03 equal-weight Source OOF BACC, ≥6/8 Pack×direction improvements, no context loss worse than -0.03, no new class zero-recall collapse, and air recall loss ≤0.03; exact uncertainty/aggregation and compute cap still need preregistration.
- **No run authorized.** Q40 event-level eligibility is not fully validated; no independent authorized Target evaluation source is established; candidate compute budget and final preregistration remain open. Source OOF must not be presented as Target BACC.
- Full rationale and single next action: docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md. Production M0/PT-004/P8 and PT-005 remain unchanged.

## W0045 - phase-residual model strategy review (2026-12-27)

- Selected one candidate for future review: phase-residual representation [purge reference, analyte-minus-purge, post-air-minus-purge] with independent masks, using the existing mask-aware MLP family. It preserves post-exposure recovery instead of averaging purge and post-air into one reference. This is a falsifiable hypothesis, not a measured improvement.
- Owner-confirmed local Pack_3 working cohort: 1,025 paired IDs. Lock all 1,025 for a local Source-only control/candidate comparison and retain the disputed ID. This is not the organizer official 1,024-pair core; official membership remains a separate caveat, not a blocker to local Source research.
- Use the same IDs, folds, directions, seeds and Source-TRAIN-only normalization for control and candidate. Draft gate: +0.03 equal-weight Source OOF BACC, at least 6/8 Pack-by-direction improvements, no context loss worse than -0.03, no new class zero-recall collapse, and air-recall loss no greater than 0.03. Exact uncertainty, aggregation and compute cap still need preregistration.
- NO RUN AUTHORIZED. Q40 event-level eligibility is not fully validated; no independent authorized Target evaluation source is established; candidate compute budget and final preregistration remain open. Source OOF is not Target BACC.
- Full rationale and single next action: docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md. Production M0/PT-004/P8 and PT-005 remain unchanged.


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


## W0077 — Q40 executable protocol static audit (28.12.2026)

**Result: Q40 remains OPEN / NOT PROVEN.** W0074 already supplies useful synthetic primitives in `src/torch_native/q40_protocol.py`: inclusive segment-local peak→minimum→next-peak masks for purge/analyte/air, caller-supplied service-zone exclusion across modalities, separate channel-validity masks and a three-segment residual helper. W0048/W0049 separately provide timestamp-bound per-phase annotations, review comparison and adjudication.

The layers are not integrated into a provenance-bound three-phase attestation. W0074 trusts caller-supplied extrema and service masks; it does not authenticate or validate them against real event evidence, raw-file identity or reviewer records. It does not produce an aggregate per-channel mask digest. Synthetic tests are not evidence of real Q40 compliance.

Phase-reference semantics were reconciled against W0043/W0047: `purge` is the pre-air reference and `air` is the post-air reference, so `analyte - mean(purge, air)` is consistent with W0073's mean of two air-segment sweeps. No formula change is needed. Exact grid alignment and provenance binding remain open.

W0077 report: `docs/W0077_Q40_EXECUTABLE_PROTOCOL_STATIC_AUDIT_2026-12-28.md`. Q40 contract addendum and master checklist updated. No code/test/data/model/production changes; no tests or experiments run. W0036 remains active; H1 blocked, H2 blocked, H3 partial, H4 blocked. No Source OOF, Target, calibration, BACC or compute pilot.
