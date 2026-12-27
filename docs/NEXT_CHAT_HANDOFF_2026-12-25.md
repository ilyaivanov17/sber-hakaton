# W0037 handoff - data/physics root-cause audit; EXP-029 on hold (2026-12-27)

## Repository and Git state
- Repository: `ilyaivanov17/sber-hakaton`.
- Work branch: `research/exp026-aggregate-review-20261226`.
- Main and origin/main remain `a04df4714ea844e38de31f34a296ab8f4c67b1e7`.
- PR #8 is OPEN against main, not merged. URL: https://github.com/ilyaivanov17/sber-hakaton/pull/8. Do not merge automatically.
- The previous worktree snapshot showed 3,277 untracked paths. Preserve them; do not bulk-stage or mass-delete. Stage an explicit allowlist only.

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

## W0037 data/physics audit - current evidence map

- Read-only report: docs/DATA_AND_PHYSICS_ROOT_CAUSE_AUDIT_2026-12-27.md.
- Confirmed ontology issue: old M13 pooled loader removes Pack scope from Analyte suffixes; Q58 says same suffix may represent different chemicals. Keep Pack-local labels.
- Old PT-004 Pack_4 full-V diagnostic failed (0/3,811); PT-005 uses a newer shared-trough V selector but numerical Q40 boundaries and Q61 below-200 eligibility remain unresolved.
- PT-005 compensation compresses phase curves into a baseline-referenced analyte response; old M10 summaries show post-purge residual signs reverse by Pack/file side. Its effect on current PT-005 features has not been isolated.
- EXP-026 matched Source same/cross BACC .487901/.283834; EXP-027 heterogeneous shifts; M15 old within-Pack centroid distances expose several difficult pairs. These are diagnostics, not a causal explanation.
- No raw CSV, cache tensor, sample-level predictions, Target access, training, inference, calibration, transform fitting, preprocessing changes or experiment were run in W0037.
- EXP-029 remains NOT authorized. Next: consolidated organizer blocker follow-up for Q58/Q75, Q40/Q61, Q11/Q15/Q43/Q55/Q57 and Q59 self-check delivery/allowed use.

## Historical-note precedence
Historical W0026 text below contains the superseded EXP-025 summary metrics. Apply the W0035 provenance erratum above and `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`; do not reuse the stale 144-prediction / same-sensor EXP-025 numbers.

# Historical W0029 handoff — PR #5 merged and main verified (25.12.2026)

## Repository/release state
- PR #5 merged: https://github.com/ilyaivanov17/sber-hakaton/pull/5.
- Verified remote main HEAD: ba0f94747951a5c8de3e8c8264981f256b97449d (merge commit).
- Main contains the PT-005 cache builder/reader, EXP-025/026 runners/preflight/audits/tests, canonical EXP-025 preregistration, and W0027/W0028 documentation.
- Post-main-integration full regression: 431 collected; 421 executed; 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP; 20.769 s; success=true. JSON: reports/test_tiers/full_after_main_merge_20261225.json.
- PR file audit: aggregate M20–M22 metric/confusion/diagnostic CSV/JSON reports are included; raw CSV, caches, checkpoints, sample IDs, per-sample prediction files and submission/runs are not included.
- Keep the registered EXP-025 protocol reference exact: docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md, SHA-256 174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0.

## Exactly one next research task
Read-only scientific review of EXP-026 aggregates: paired feature/domain shift, standardized shift, R1/R2 affine relations, heating outlier census and per-class confusion. Account for common-mask coverage and Pack/direction heterogeneity. Do not train or run Target inference.

## Hard stops
Q40 allowed V-cycle boundaries and UserLabel/physical-cycle mapping unresolved. Q58 cross-Pack chemical mapping unresolved. M23 frozen/unimplemented. No cross-Pack Analyte pooling, PT-005 production promotion, M0/P8 changes, Target access or model sweep.

---

# Historical W0028 handoff — release integration verified (25.12.2026)

## Repository/release state
- Working branch: fix/audit-corrections-20261224.
- Local branch contains W0027 release commit e276079 and origin/main merge commit a0aa699 (main snapshot 4ac23ff, including Target-label access isolation).
- Full regression after main integration: 431 collected; 421 executed; **411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP**; JSON elapsed 20.769 s; success=true.
- Report: reports/test_tiers/full_after_main_merge_20261225.json.
- Canonical EXP-025 registration is docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md with SHA-256 174b8b80a6646638f5d73771ca1a73c2f6a5694deb85948b923d7d7f9f113fd0. The differently hashed experiments/exp025... document was not the registered input and must not be presented as such.
- W0028 documentation and worklog now record this integration. PR #5 is the intended release vehicle; after committing the W0028 doc update, push the branch, verify PR #5 head/base, mark ready and merge it into main using the PR merge operation. Then verify main HEAD and PR merged state.

## Exactly one next research task after publication
Read-only scientific review of the existing EXP-026 aggregate diagnostics: paired feature/domain shift, standardized shift, R1/R2 affine relation, heating outlier census and per-class confusion. Account for common-mask coverage and Pack/direction heterogeneity. Do not train or run Target inference.

## Hard stops
Q40 permitted V-cycle boundaries and UserLabel/physical-cycle mapping remain unresolved. Q58 cross-Pack chemical mapping remains unresolved. M23 is frozen/unimplemented. No cross-Pack Analyte pooling, PT-005 production promotion, M0/P8 changes, Target access or model sweep.

---

# Historical W0027 handoff — EXP-026 completed (25.12.2026)

## Start here
1. Read AGENTS.md and docs/COMPETITION_MISSION.md.
2. Read the W0027 header in docs/PROJECT_STATUS.md and docs/WORK_PLAN_PYTORCH_ONLY.md.
3. Read docs/RESEARCH_WORKLOG.md W0027, then docs/AUDIT_Q58_Q40_2026-12-25.md and the EXP-025/026 preregistrations.
4. Verify the current branch, HEAD, worktree status and PR state before any Git mutation. Do not assume the previous branch/HEAD still applies.

## Exact current finding
- EXP-026 is complete: 72 fits, 17,193 predictions, prediction lock and independent integrity audit PASS, no Target labels accessed.
- Paired EXP-025/026 Source comparison: 72 matched runs; zero TRAIN metadata mismatches; cross BACC 0.283834; same BACC 0.487901; mean paired difference −0.204068; cross lower in 71/72.
- Common TEST-ID comparison is 2,863 IDs. Twelve paired runs have differing TEST ID sets. EXP-025 preregistered 2,867 IDs; EXP-026 preregistered 2,868 IDs.
- The result demonstrates a substantial file-side Source domain-shift penalty for the registered PT-005/MLP protocol. It does not identify physical sensor identity or estimate competition Target score.

## One next task
Perform a read-only review of the already-generated EXP-026 analysis files:
- paired_feature_domain_shift_summary.json;
- paired_feature_standardized_shift_summary.json;
- paired_affine_sensor_mapping_r1_r2.json;
- heating_r1_r2_outlier_census.json;
- per_class_sensor_shift_comparison.json.

Separate stable patterns from mask-coverage limitations and sparse outliers. Do not apply a calibration, transform or clipping rule from these post-hoc descriptions. Based on that review, decide whether one EXP-027 Source-only preregistration is justified.

## Hard stops
- Q40: no confirmed organizer-defined physical V-cycle boundaries / UserLabel mapping; service-zone exclusion must be proven.
- Q58: no chemical mapping across Pack; do not pool Analyte suffixes. M23 remains frozen/unimplemented.
- Q43/Q55/Q57: official aggregate score/calibration scenario not fixed.
- No Target raw/features/labels/inference in the next task; no new model training; no M0/PT-004/P8 defaults changes.
- Keep caches, checkpoints, raw measurements, sample-level predictions and detailed sample IDs local.

Latest full regression after origin/main integration: 411 PASS, 0 FAIL, 0 ERROR, 10 CUDA SKIP (431 collected / 421 run, 20.769 s). Target-label access isolation tests passed. Do not repeat EXP-025/026 or rebuild the PT-005 cache.

---
# Historical W0026 handoff — EXP-025 completed (superseded by W0027)

**Most recent validated milestone**
- PT-005 full Source cache: 5,736/5,736; 5,731 ready; 5 rejected; no exceptions. Cache SHA/fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743; local %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3.
- Cache integrity: PASS, exact parity on 5,736/5,736 prior Source audit rows.
- Reader 6/6 tests; real batch audit 8/8 Pack × sensor PASS.
- Test tiers: fast 55/55; preprocessing 194 PASS +4 SKIP; full 407 PASS +10 CUDA SKIP; zero failures/errors.
- EXP-025 prereg frozen. Preflight 12/12 date folds PASS. 72 fits × 30 epochs × 3 seeds; 144 OOF prediction sets. All artifacts/checkpoints local outside Git.
- Independent OOF audit reports/exp025_pt005_pack_local_source_cv_20261225/integrity_audit.json: 72/72 fits validated, complete unique OOF, 48 aggregates recomputed, 0 errors.
- Metrics: A→A .490973; B→B .504948; A→B .298496; B→A .264680; cross mean .281588; same mean .497961. Cross by Pack: P1 .319785, P2 .255798, P3 .276243, P4 .274526.
- Read W0026 in docs/RESEARCH_WORKLOG.md before continuing.

**Decision:** PT-005 is technically reproducible but cross-sensor Source transfer remains weak. Do not equate these Source results with Target BACC. Q40 and Q58 still block production promotion / cross-Pack chemical pooling. M0/P8/M18/M22 historical results and the frozen M23 prereg remain unchanged.

**Next:** a single preregistered Source-only mechanistic diagnosis of sensor baseline/gain/temperature response and the class confusion pattern. No model zoo, no Target access.

---
# W0025 continuation checkpoint — 25.12.2026

**Full PT-005 Source cache is complete and integrity-audited; do not rebuild it.**
- Full PT-005 Source cache fingerprint: 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Local output folder: %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3.
- Planned files: 5,736. Completed 5,736/5,736 files in 601.92 s with 4 workers: 5,731 feature-ready, 5 selector rejections, zero no_feature_support/exceptions/preflight errors. Independent integrity audit PASS: all raw hashes and tensor/mask entries checked; zero drift from previous full feature audit. Report: reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json.
- Worker benchmark: 56 Source files; exact parity at 1/2/4/8 workers. Times 16.942/11.050/8.660/8.454 s. Decision: 4 workers.
- Smoke/resume/recovery proof: 8 ready; 8 reused on identical restart; after intentional corruption 1 rebuilt and 7 reused.
- Fast test suite: 49/49 PASS in 8.297 s. Cache utility tests included.
- New code/scripts/tests: src/torch_native/preprocessing/pt005_source_cache.py, scripts/build_pt005_source_cache.py, tests/torch_native/test_pt005_source_cache.py.
- Worklog: docs/RESEARCH_WORKLOG.md W0025. Runtime guide: docs/TEST_EXECUTION_OPTIMIZATION.md.

No Target access, training, Target inference or Production change. PT-005 is not official Q40-approved, Q58 blocks cross-Pack pooled chemistry training, and Pack_3 local manifests all match at 1,025; P5 repeat-0 cohort has 1,024 and omits one SourcePlan-eligible, strict-synced ID. Do not drop it without official per-ID evidence.

---
# Current handoff - MOX Gas Sensor Transfer (2026-12-25)

**Authoritative status (updated W0025, 25.12.2026):** M22 Source Research GO / strict-zero-shot Target Research NO-GO; M18 remains the best historical local Target reference. M23 alpha=0.25 remains preregistered, unimplemented and untrained because Q58 chemical ontology is unresolved. Q40 interpretation is pipeline-specific: W0023 blocked the old PT-004 Pack_4 path (0/3,811 broad full-V matches); PT-005 v2 Source-only audit in W0024 accepted 17,202 phase segments and built 5,731/5,736 valid feature tensors, but exact physical UserLabel mapping and organizer bounds remain unresolved, so this is not official Q40 approval.
**PT-005 v2:** config fingerprint `87451a925e42f75970a051b335374fa020c36ae4ae60ddc45356eb99765c0d8d`; full selector 20:31.2, full feature build 55:03.0. Five files rejected, 0 no_feature_support, 0 exceptions; Pack_3 reconciliation (W0025): all local source/strict_sync/fold manifests contain the same 1,025 IDs; historical P5 repeat-0 ID cohort has 1,024 per direction and omits only Pack_3__Analyte_4__20261019_184001. It remains source-eligible and present on both file sides; official per-ID pairing membership is not locally documented. Details: W0024 and EXP-024 §10.
**Test tiers:** `scripts/run_test_tiers.py` verified: fast 42/42 PASS (15.341 s); preprocessing 181 PASS + 4 SKIP (19.254 s); full 394 PASS + 10 SKIP (38.156 s); zero failures/errors in all tiers. Runtime plan: `docs/TEST_EXECUTION_OPTIMIZATION.md`.
**Next engineering action:** preregister a pack-local PT-005 cross-sensor, date-held-out Source validation using the completed cache. Preserve the existing Pack/date outer splits, train only on one file side from TRAIN IDs, evaluate the opposite side on outer TEST IDs, keep each Pack's seven labels separate, and hash predictions before reading outer-test labels for scoring. Treat this as a source-derived cross-sensor validation proxy, not an official Target score. No cross-Pack pooling, Target inference or production promotion.
**Repository:** ilyaivanov17/sber-hakaton
**Working feature branch:** fix/audit-corrections-20261224; last published docs commit before current W0023 update 2e3e4fe. Re-check live refs before Git operations. Do not modify or merge main.
**M22 Source:** BACC 0.599583; Macro-F1 0.571029; independent source audit PASS.
**M22 Target:** BACC 0.403021; Macro-F1 0.361270. M18 reference: BACC 0.406282 / Macro-F1 0.365621. M22 Target Research NO-GO; independent target audit 10/10 PASS.
**KPI gap:** Target BACC 0.80 primary (gap 0.396979); 0.90 stretch (gap 0.496979). Source BACC is not a target score.
**M23 preregistration:** configs/m23_softened_pack_class_balanced_loss.json and experiments/exp023_softened_pack_class_balanced_loss_preregistration.md. One fixed change: Pack-by-class weighting alpha=0.25 vs M22 alpha=0.50. Keep frozen; do not amend retroactively.
**Q58 audit finding:** M13 `stack_batches()` strips the Pack prefix from `Pack::Analyte_i` and maps the suffix to a shared global class id; M22 pools all Packs with this loader and balances the same numeric id across Packs. The actual chemical equivalence is unverified. Obtain organizer Pack × local label → chemical substance mapping before any new pooled training.
**Q40/W0023 finding:** full Pack_4 Source audit processed 635 SourceTrainPlan IDs × files A/B = 1,270 CSVs and 3,811 selected phase pairs. Zero met a broad diagnostic full-V envelope (cool ≥340→≤220 °C, then heat ≤220→≥340 °C in time order). Sensor B median selected loops were approximately 286→344 °C; Sensor A also had incomplete/mismatched halves. `feature_ready` remained 634/635 on A and 635/635 on B, so the existing readiness gate misses this physical issue. Q40 is BLOCKED for the current Pack_4 feature path. The diagnostic envelope is not an organizer-defined numeric threshold. Historical M18/M22 metrics remain recorded but are not evidence of Q40-compliant final features.
**Next research/engineering action:** reconcile Pack_3 1,025 SourcePlan IDs vs the 1,024 official paired core using the strict-sync pair manifest. Then preregister a pack-local PT-005 Source CV using the completed local cache, preserving Pack/date outer folds, nested three-fold inner validation, fixed seeds and strict outer-test isolation. Report it as within-Pack/source-domain separability, not Target or cross-sensor BACC. Do not pool local Analyte suffixes across Packs (Q58), access Target, or promote PT-005 to production while Q40 physical phase mapping and numeric bounds remain unresolved.
**Organizer status:** Q43/Q55/Q57 (official score aggregation and calibration scoring rules) remain open. Q52/Q56 describe three possible target inputs; strict zero-shot is most preferred. Organizers will try to provide an additional paired self-check set by 2026-12-28 (Q59); delivery is not guaranteed and is not confirmed as the official test.
**Detailed records:** docs/AUDIT_Q58_Q40_2026-12-25.md §§6–7; docs/ORGANIZER_MEETING_2026-12-25.md; docs/ORGANIZER_QA_REGISTER_2026-12-21.md; docs/RESEARCH_WORKLOG.md W0021–W0025; docs/TEST_EXECUTION_OPTIMIZATION.md; reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json.
**Target-set warning:** local paired target labels have already been evaluated by previous research models. Reuse is repeated research validation, not an untouched independent holdout.
**Production:** M0, preprocessing and P8 defaults unchanged.
**User worktree:** preserve tests/torch_native/test_dependency_policy.py and all unrelated untracked/user files. Do not stage broadly.

## Git and artifact rules

- No git add . / git add -A. Use explicit allowlists only; do not stage sample-level predictions, run JSONs, checkpoints, raw MOX/humidity data, caches or feature CSVs.
- No force-push, reset, clean or direct main update. Publish only to fix/audit-corrections-20261224 unless the user separately authorizes another branch.
- Preserve all current dirty/untracked user files and the user-owned dependency-policy test modification.

## Что завершено последним

### M18 reference
- Nested Source CV BACC 0.587424, macro-F1 0.557488; target M0 BACC 0.406282, macro-F1 0.365621.
- Research GO; Production GO=false.
- Полный отчёт и артефакты: `artifacts/m18_optional_humidity_transfer_20261224_nested_cv/`.

### M20 — complete
M20 проверил sample-wise residual humidity gate: M18 14-feature humidity embedding проецируется в MOX embedding через обучаемый per-sample scalar gate. Full source CV и target Final завершены.

**Source CV — GO:**
- 72 outer runs, 216 inner metrics, protocol `nested_pack_date_grouped_3fold_v1`.
- M13 BACC 0.437603 / macro-F1 0.397099.
- M18 BACC 0.587424 / macro-F1 0.557488.
- M20 BACC 0.590809 / macro-F1 0.561899.
- Δ M20−M18: BACC +0.003385; macro-F1 +0.004411.
- 8/8 Pack×direction contexts не хуже M18 более чем на 0.01; max mean class-recall drop 0.010542.
- H-signal gate 12/12 folds в обоих направлениях.
- Independent source integrity audit: PASS (14 checks); 72/72 keys; 16,737 prediction IDs exact parity; 216 inner metrics.

**Target Final — Research NO-GO:**
- M13 M0 BACC 0.297723.
- M18 M0 BACC 0.406282 / macro-F1 0.365621.
- M20 M0 BACC 0.404075 / macro-F1 0.364652.
- Δ M20−M18: BACC −0.002207; macro-F1 −0.000969.
- Positive Pack×direction contexts 3/8, positive Packs 1/4; gain A→B +0.002716, B→A −0.007130.
- 2/3 seeds positive; class recall guard PASS (max drop 0.025340).
- Research verdict NO-GO; Production GO=false; M20 does not replace M18.

**Integrity:**
- 6/6 checkpoints hash-match; reloaded inference 0 differing predictions.
- M13/M20/M20-fallback prediction files each 15,462 rows; missing/extra/duplicate 0.
- 5,154 target labels loaded only after prediction files were saved/hashed/coverage-checked.
- Fallback variants all_missing/all_zero/coverage_025/coverage_075 each 15,462 rows, 0 mismatches.
- Target humidity usable 100%; fallback not active on the primary target set.
- M0/preprocessing/P8 defaults unchanged.

**Post-hoc gate diagnostic (descriptive only):** A→B mean sample-gate near saturation in all Packs (0.923–0.997). B→A means were Pack1 0.6846, Pack2 0.9922, Pack3 0.6352, Pack4 0.5483. Humidity usable 100% in all contexts. This direction/Pack asymmetry is a hypothesis, not a proven cause.

### Actual validation
- `tests.torch_native.test_m20_residual_humidity`: **6/6 OK**.
- `py_compile` changed M20 files: passed.
- `git diff --check`: passed.
- Real-data smoke / M13-M18 preflight / M20 source preflight / M20 Final preflight: PASS.
- No active PC processes/sessions at end of run.

## Локальные файлы M20

Reproducible source code/config/docs:
- `src/torch_native/m20_residual_humidity.py`
- `tests/torch_native/test_m20_residual_humidity.py`
- `configs/m20_residual_humidity_gating.json`
- `scripts/run_m20_source_cv.py`
- `scripts/audit_m20_source_cv.py`
- `scripts/run_m20_final.py`
- `scripts/analyze_m20_target_posthoc.py` — paired target error analysis (post-hoc only).
- `scripts/smoke_m20_real_data.py`
- `scripts/report_m20_partial.py`
- `experiments/exp020_residual_humidity_gating.md`
- scripts/analyze_m18_m20_source_cv.py — paired M18/M20 source outer-CV diagnostics.
- scripts/analyze_m18_m20_inner_validation.py — existing inner-validation comparison.
- `experiments/exp020_posthoc_target_error_analysis.md` — completed paired M18/M20 target diagnostics.
- `docs/PROJECT_STATUS.md` now has M20 result block at the top.

Large artifacts remain local:
`artifacts/m20_residual_humidity_gating_20261225/`.
Do not stage raw data, feature CSV/cache, checkpoints or sample-level predictions.

## Git/worktree protection

Historical branch status at the earlier M20/M21 checkpoint (superseded):
The branch then displayed origin/main [ahead 85, behind 4]. Current upstream is origin/fix/audit-corrections-20261224; refresh live Git before any operation.
`M tests/torch_native/test_dependency_policy.py`.
Many unrelated user untracked reports/artifacts/files exist; preserve all. No staging, commit, push or merge was performed for M20. Production M0 unchanged.

Two one-off assistant-created helpers were used for execution and may be removed:
`scripts/_prepare_m20_source_cv.py` and `scripts/m20_autonomous_final_orchestrator.ps1`. Keep all reproducible runner/audit/smoke scripts above.

## M20 post-hoc target error analysis — COMPLETE

The post-hoc diagnostic on fixed, hashed M18/M20 predictions and M20 sample-gate outputs is complete. Reproducible script: scripts/analyze_m20_target_posthoc.py; detailed note: experiments/exp020_posthoc_target_error_analysis.md; outputs: artifacts/m20_residual_humidity_gating_20261225/posthoc_target_error_analysis_20261225/.

**Integrity:**
- 5,154 target sample keys × 3 seeds = 15,462 fixed prediction rows per model.
- M18/M20 prediction keys and M20 gate keys match exactly; no missing, extra or duplicate keys.
- Target labels loaded after prediction hashes/coverage checks through read_eval_labels_posthash.
- Recomputed 48 run rows / 480 scalar values match saved M18/M20 target metrics; max absolute difference 4.97e-7.
- py_compile and git diff --check: PASS.

**Paired outcomes:** both correct 5,985; M20-only correct 681; M18-only correct 765; both wrong 8,031; net −84 seed-level decisions for M20. M20 mean target BACC 0.404075 vs M18 0.406282 (Δ −0.002207); macro-F1 0.364652 vs 0.365621 (Δ −0.000969).

**Gate hypothesis:** sample-level Spearman(mean gate, paired correctness delta M20−M18) = 0.0404, practically no monotonic association. Gate/correctness relationship varies by Pack/direction; similar saturated gates accompany gains and regressions. Do not run a gate-threshold sweep.

**Class trade-off:** pooled over all seed-level prediction rows, M20 recall deltas vs M18 are Analyte_1 −0.0212, Analyte_3 −0.0258, Analyte_5 −0.0344; Analyte_4 +0.0171 and Analyte_6 +0.0190. Equal-weight mean-per-run deltas (the M20 class guard aggregation) are Analyte_1 −0.0116, Analyte_3 −0.0253, Analyte_5 −0.0228; Analyte_4 +0.0198 and Analyte_6 +0.0203. Net paired errors worsen overall; this is heterogeneous class substitution, not one gate failure mechanism. Both aggregations are documented in experiments/exp020_posthoc_target_error_analysis.md.

M20 remains Target Research NO-GO; M18 remains the stronger target research reference; Production GO=false. No training, threshold tuning, prediction edits, M0 changes, staging, commit, push or merge were performed.

## Последний завершённый шаг — M18/M20 source-CV diagnostics (25.12.2026)

- Outer source predictions: 16,737 rows/model; 72 run/seed rows/model; exact M18/M20 key and true-class parity; 5,579 unique source sample identifiers.
- 1,440 recomputed scalar metrics match saved metrics within max absolute diff 5.0e-7; confusion matrices exact.
- M18 BACC 0.587424 / accuracy 0.579619 / macro-F1 0.557488.
- M20 BACC 0.590809 / accuracy 0.581826 / macro-F1 0.561899.
- Δ M20−M18: BACC +0.003385; accuracy +0.002207; macro-F1 +0.004412. M20 better BACC in 34/72 run/seed rows, worse in 38/72; paired correctness net +20 only (974 M20-only wins, 954 M18-only wins).
- Direction Δ BACC: A→B +0.008103; B→A −0.001333. Effects vary by Pack, date and class; see experiments/exp020_source_cv_posthoc_analysis.md.
- Existing inner validation: 216 rows/model, exact validation-group parity; M20 mean best inner BACC +0.008017; 57/72 outer run/seed groups improved on inner means. Inner/outer delta Spearman = 0.2298, weak. Inner results were already used in epoch selection and are not an independent holdout.
- Artifact inventory: M18/M20 retain only 216 inner metric rows/model (BACC, best_epoch and validation-group metadata); no inner sample-level predictions or confusion matrices were saved. Inner class-level errors cannot be reconstructed. Do not select class-specific M21 corrections from outer TEST confusion.
- Source-only scope: no target data/labels, no training or selection in this diagnostic. Production M0 unchanged.
- Reproducible outputs: artifacts/m20_residual_humidity_gating_20261225/source_cv_comparison_M18_M20_20261225/.
- Full chronological record and hashes: docs/RESEARCH_WORKLOG.md.

## Следующий приоритет — M22 preregistration

M21 and its paired source-only diagnosis are complete. Read W0010/W0011 in docs/RESEARCH_WORKLOG.md, experiments/exp021_humidity_modality_dropout_results.md, and artifacts/m21_humidity_modality_dropout_20261225/source_cv/posthoc_error_structure/REPORT.md.

- M21 is Research NO-GO (BACC 0.582499 vs 0.585809; macro-F1 0.553692 vs 0.556899). Do not retune M21 on outer TEST results.
- Independent M21 integrity audit PASS; 72 outer runs, 216 inner folds. Target stage not authorized and not run.
- Source-only diagnosis shows strong Pack×direction heterogeneity and reciprocal class-level error transitions; details and hashes are in W0011.
- Historical next action at the W0011 checkpoint: preregister M22 from source-side evidence. This was completed in W0013-W0016 and is superseded. Current next action: implement M23 separately as stated in the current handoff header.
- Preserve strict target isolation. No target features or labels in fitting/selection; Production M0, preprocessing and P8 stay unchanged.
- Before any command, read AGENTS.md, docs/COMPETITION_MISSION.md, docs/PROJECT_CONTEXT.md, docs/PROJECT_STATUS.md, docs/CHATGPT_HANDOFF.md, this handoff and docs/RESEARCH_WORKLOG.md. Check exact artifacts/hashes before considering reruns.

## M21 closed — Research NO-GO (25.12.2026)

Read docs/RESEARCH_WORKLOG.md entry W0010 and experiments/exp021_humidity_modality_dropout_results.md before continuing.

- M21 full source-only nested CV complete: 72 outer run/seed rows, 216 inner folds. Independent audit PASS.
- M21 BACC 0.582499 vs threshold 0.585809; macro-F1 0.553692 vs threshold 0.556899. Both primary source gates failed; M21 Research NO-GO.
- M21 is below M18 and M20 on mean BACC and macro-F1. Do not retune this experiment using outer source TEST results.
- Target stage was not run; target_used=false and target_inference_authorized=false.
- Artifacts: artifacts/m21_humidity_modality_dropout_20261225/, including independent audit JSON/report. Code: src/torch_native/m21_humidity_modality_dropout.py, scripts/run_m21_source_cv.py; tests: tests/torch_native/test_m21_humidity_modality_dropout.py.
- No production M0, preprocessing or P8 change. Research code/reports were published in commit 9522a2d on fix/audit-corrections-20261224; no merge to main.

**Historical next step at that checkpoint (superseded by W0016-W0020):** preregister M22. M22 is complete; M23 is now preregistered, and the current next step is its separate implementation and tests as stated at the top of this handoff.


## Source-only diagnosis follow-up — M21 (25.12.2026)

Read W0011 in docs/RESEARCH_WORKLOG.md and artifacts/m21_humidity_modality_dropout_20261225/source_cv/posthoc_error_structure/REPORT.md before proposing M22.

- The paired M18/M20/M21 source outer prediction diagnosis is complete; it is descriptive only and does not change M21 Research NO-GO.
- Exact prediction keys and true classes match across all three models; 72 direction/fold/seed groups.
- No target data/labels accessed. No model fit or tuning occurred.
- Next: use the descriptive report to formulate one new source-only M22 hypothesis, register splits/metrics/stopping rules before any implementation or training.


## GitHub publication — M20/M21 (25.12.2026)

- Published commit: 9522a2d9c263e97909c6d37936de33ea23422025 (9522a2d).
- Branch: fix/audit-corrections-20261224; remote ref verified equal to local commit.
- 67 files published: reproducible code/configs/tests, experiment documents, chronological worklog, independent audit and aggregate source diagnostics.
- Sample-level prediction CSVs, M21 run JSONs, raw data, feature/cache files and checkpoints remain local.
- main was not updated; no merge or force-push.
- The publication event and exclusions are recorded in W0012 of docs/RESEARCH_WORKLOG.md.
