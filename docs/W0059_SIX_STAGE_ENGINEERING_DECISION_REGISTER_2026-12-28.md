# W0059 — six-stage engineering decision register and handoff

**Date:** 2026-12-28  
**Status:** Consolidated static engineering review; no new model experiment or implementation.  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`  
**PR:** #10 (draft, open, unmerged).

## 1. Owner direction

Execute the six stages in order, do not ask repeated questions answered by organizer materials, and keep the GitHub project record current. This register consolidates the W0052–W0058 engineering work.

## 2. Current decision by stage

| Stage | Work packages | Decision | Next engineering action |
|---|---|---|---|
| 1. Baseline MLP/CNN | W0053 | Existing architectures/trainer/contracts audited; fair matched comparison specified. No new comparative fit. | Retain existing baseline; do not rerun historical experiments. |
| 2. Physical features | W0054/W0055 | Phase-Residual design and local source reviewed. Tensor/mask equations and matched PT-005 control are coherent. Q40 is disconnected from builder/trainer/inference. | Design a typed, provenance-bound Q40 eligibility object; keep candidate hard-disabled. |
| 3. Domain adaptation | W0056 | Legacy CORAL/DANN/M2 and PDS exist; MMD and synchronized-pair contrastive were not found in inspected modules. Legacy methods use 36×100 input, not Phase-Residual. | Specify Phase-Residual adapter interfaces only after eligibility and authorization gates. |
| 4. Few-shot | W0057 | Legacy M6 supports head fit, last-block fine-tune and prototypes. Prototype currently requires all seven classes in target calibration; no ID-bound calibration manifest. | Define sparse-class fallback and immutable calibration/evaluation ID manifest before any fit. |
| 5. Ensemble | W0058 | M12 is a historical diagnostic, equal-weight voting; M7 soft probabilities are one-hot pseudo-probabilities. Oracle selector is not deployable. | Only combine individually validated, calibrated models with source-only frozen weights. |
| 6. Finalization | W0058 | Baseline checkpoint/inference tooling exists; Phase-Residual path has a separate checkpoint but no enforced Q40 eligibility proof. | Freeze one versioned offline pipeline only after a model/protocol is authorized and all gates pass. |

## 3. Non-negotiable implementation decisions

1. Keep Pack-local ontology: `air`, `Analyte_1`…`Analyte_6`; never pool analyte suffixes across Packs.
2. Report A→B and B→A separately, all four Packs, class-level recall and coverage.
3. Preserve measured support/masks; ADC saturation is missing; no extrapolation; no physical zero imputation.
4. Phase-Residual blocks remain purge, analyte-minus-purge and post-air-minus-purge with independent operand masks. Never average purge and post-air in the candidate.
5. The builder's `feature_ready` is a technical tensor-construction status, not competition eligibility.
6. Q40 remains `Q40_UNVERIFIED`; no inference or training pipeline may silently upgrade it based on a caller boolean.
7. M0 remains strict zero-shot reference. M1/M2/M3/M4/M5 regimes are separate and require their own calibration provenance/budget.
8. Source TRAIN-only statistics and model selection; calibration/evaluation IDs disjoint; no evaluation labels in fitting or selection.
9. Keep M0/PT-004/P8 defaults, PT-005 cache and historical artifacts immutable.
10. Publish source/docs/tests/configs and aggregate results only; never raw CSV, cache tensors, checkpoints, private sample-level predictions or Target labels.

## 4. W0036 — explicit blockers retained

The following gates remain open or partial; this register closes none of them:
- Q40 executable event eligibility and independent validation across Packs and both sensor sides;
- independent organizer-authorized Target evaluation path for any final KPI claim;
- full preregistration including exact folds, uncertainty, compute budget, success/failure/guardrail rules;
- measured real execution compute budget.

The synthetic historical W0047/W0048 test reports are software contract evidence only. They are not real-data validation or competition metrics. No new tests were run in W0053–W0059.

## 5. Git/worktree state

- W0052–W0059 documentation is saved on `research/w0052-six-stage-training-roadmap-20261228` and included in draft PR #10.
- PR #10 is stacked on draft PR #9, open and unmerged; `main` is untouched.
- The separate Windows worktree `sber-hakaton-w0047` remains on `research/w0050-shared-organizer-qa-provenance-20261228`, HEAD `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`, with 12 modified tracked files and 24 untracked files at the last inspection. No upstream was configured.
- No local changes were staged, overwritten, switched, reset, cleaned, committed or pushed.
- Local W0047/W0048 implementation remains outside PR #10; the PR currently publishes the static audit and decisions, not those local source files.

## 6. One next step

Prepare a Q40 eligibility provenance/interface specification that closes the W0055 API gap on paper (typed feature object, raw-file digest, annotation digest, phase/leg masks, reviewer/adjudication provenance, and explicit fail-closed status). Do not implement or test candidate integration until W0036's specific authorization conditions are met.


## Update 28.12.2026 — W0068/W0069 Stage 4–6 integration

- **Stage 3:** generic multi-kernel MMD loss and legacy baseline-MLP \`train_mmd\` adapter are implemented and synthetic-tested; paired sensor InfoNCE loss is implemented with explicit pair-ID set alignment. No authoritative pair-manifest loader or real-data paired training.
- **Stage 4:** sparse few-shot head fitting/prediction exists; head can now be saved as a safe, checkpoint-SHA-bound artifact. Artifact metadata retains only calibration-roster digest, sample count, aggregate seven-class counts and M6Config; no raw calibration IDs or labels.
- **Stage 5:** baseline/few-shot probability outputs share \`ProbabilityPrediction\`; weighted soft-vote fusion aligns by sample ID and checks Pack, class order, preprocessing, inference sensor and probability-status consistency. Softmax scores are explicitly \`softmax_uncalibrated\`; no calibration claim, no selected weights and no deployable ensemble winner.
- **Stage 6:** release manifest can include both the base checkpoint and few-shot head artifact; \`OfflinePredictor\` loads and applies the checkpoint-bound head. Existing class-index prediction API remains compatible.
- **Validation:** Python 3.12.16 / PyTorch 2.16.0+cpu; \`compileall\` PASS; full unfiltered suite **553 passed, 10 skipped, 16 warnings, 45 subtests**, no failures or collection errors (CI run 52255295051).
- **Execution boundary:** synthetic tests only. No real-data preprocessing/cache rebuild, real training/inference, Source OOF, Target access, calibration fitting or BACC computation. W0036/W0045 unchanged; Phase-Residual/Q40 integration remains blocked.
