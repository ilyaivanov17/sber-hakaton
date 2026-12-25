# Current handoff - MOX Gas Sensor Transfer (2026-12-25)

**Authoritative status:** M22 Source Research GO; M22 strict-zero-shot Target Research NO-GO. M23 alpha=0.25 remains preregistered, unimplemented and untrained. W0022/W0023: Q58 pooled-label semantic blocker confirmed; Q40 full Pack_4 Source audit blocks the current Pack_4 feature path (0/3,811 selected phase pairs met the broad diagnostic full-V envelope).
**Repository:** ilyaivanov17/sber-hakaton
**Working feature branch:** fix/audit-corrections-20261224; last published docs commit before current W0023 update 2e3e4fe. Re-check live refs before Git operations. Do not modify or merge main.
**M22 Source:** BACC 0.599583; Macro-F1 0.571029; independent source audit PASS.
**M22 Target:** BACC 0.403021; Macro-F1 0.361270. M18 reference: BACC 0.406282 / Macro-F1 0.365621. M22 Target Research NO-GO; independent target audit 10/10 PASS.
**KPI gap:** Target BACC 0.80 primary (gap 0.396979); 0.90 stretch (gap 0.496979). Source BACC is not a target score.
**M23 preregistration:** configs/m23_softened_pack_class_balanced_loss.json and experiments/exp023_softened_pack_class_balanced_loss_preregistration.md. One fixed change: Pack-by-class weighting alpha=0.25 vs M22 alpha=0.50. Keep frozen; do not amend retroactively.
**Q58 audit finding:** M13 `stack_batches()` strips the Pack prefix from `Pack::Analyte_i` and maps the suffix to a shared global class id; M22 pools all Packs with this loader and balances the same numeric id across Packs. The actual chemical equivalence is unverified. Obtain organizer Pack × local label → chemical substance mapping before any new pooled training.
**Q40/W0023 finding:** full Pack_4 Source audit processed 635 SourceTrainPlan IDs × files A/B = 1,270 CSVs and 3,811 selected phase pairs. Zero met a broad diagnostic full-V envelope (cool ≥340→≤220 °C, then heat ≤220→≥340 °C in time order). Sensor B median selected loops were approximately 286→344 °C; Sensor A also had incomplete/mismatched halves. `feature_ready` remained 634/635 on A and 635/635 on B, so the existing readiness gate misses this physical issue. Q40 is BLOCKED for the current Pack_4 feature path. The diagnostic envelope is not an organizer-defined numeric threshold. Historical M18/M22 metrics remain recorded but are not evidence of Q40-compliant final features.
**Next action:** request the Pack × local Analyte → actual chemical substance mapping and experiment→physical-sensor map; ask organizers for the exact V-sweep bounds, UserLabel-to-thermocycle mapping and 300 °C service-zone boundaries; then design a separately preregistered preprocessing protocol that pairs cooling/heating halves of the same V-cycle. Do not patch current preprocessing ad hoc. No M23/M24+ training or Target inference until both Q58 and Q40 blockers are resolved.
**Organizer status:** Q43/Q55/Q57 (official score aggregation and calibration scoring rules) remain open. Q52/Q56 describe three possible target inputs; strict zero-shot is most preferred. Organizers will try to provide an additional paired self-check set by 2026-12-28 (Q59); delivery is not guaranteed and is not confirmed as the official test.
**Detailed records:** docs/AUDIT_Q58_Q40_2026-12-25.md §§6–7; docs/ORGANIZER_MEETING_2026-12-25.md; docs/ORGANIZER_QA_REGISTER_2026-12-21.md; docs/RESEARCH_WORKLOG.md W0021–W0023.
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
