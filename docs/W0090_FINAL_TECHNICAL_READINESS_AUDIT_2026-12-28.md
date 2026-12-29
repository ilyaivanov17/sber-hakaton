# W0090 — FINAL TECHNICAL READINESS AUDIT (28.12.2026)

**Final status: READY FOR OWNER REVIEW; NOT READY FOR SOURCE-ONLY TRAINING AUTHORIZATION.**
Real Source-only training, Source OOF, Target access, calibration/adaptation, real inference/evaluation, new real caches, BACC, hyperparameter tuning on real data, compute pilot and production checkpoints remain **forbidden** under W0036. H1/Q40 real evidence is OPEN.

## 1. Direct answers

1. **Can a Q40-aware Phase-Residual sample be built?** YES on synthetic fixtures: `build_q40_aware_phase_residual_sample` validates aggregate attestation, applies Q40 masks to raw selected sweeps before filtering/interpolation, produces exact grid mapping, tensors, control and provenance. Real samples remain blocked by absent real Q40 annotations/reviews/governance.
2. **Can its provenance be verified?** YES: exact mapping digest, raw/Timestamp/Q40/config/selected-bound/tensor digests and canonical provenance digest; W0083 protected path re-verifies before dataset/checkpoint/inference. Cryptographic hash binding, not external signatures.
3. **Can the trainer accept naked tensors?** The **legacy research** API `train_phase_residual_model` still accepts tensors (kept for historical tests, explicitly research-only). The **protected** path `train_provenanced_phase_residual_model` accepts only `VerifiedPhaseResidualDataset` built from verified provenance-bound samples; naked tensors/labels are rejected. No optimizer step was run on a valid dataset in W0083/W0087.
4. **Can legacy PT-005 bypass Q40?** It cannot enter the protected dataset/checkpoint/inference path: builder contract must be `q40_aware_phase_residual_builder_w0084_v1` and mapping policy `q40_exact_grid_mapping_v1`; legacy PT-005/W0079 provenance is rejected (`LEGACY_OR_UNPROVENANCED_BUILDER`). Legacy APIs remain separate and must not be presented as Q40-compliant.
5. **Is provenance checked in checkpoints?** YES in the protected path: sidecar binds checkpoint SHA-256, dataset provenance digest, sample digests, identity/class order/preprocessing, target-ineligible and Q40 status; load verifies sidecar, hash, dataset digest, identity and existing checkpoint metadata. Legacy checkpoints have no such sidecar and are not protected.
6. **Is provenance checked at the inference boundary?** YES in `predict_provenanced_phase_residual_sample`: sample provenance/builder contract/identity plus loaded protected model are required; legacy `predict_phase_residual_file` is research-only. No real inference was run.
7. **Is Python 3.12 reproducible?** Locally verified on Python 3.12.1 x64 clean P5 venv (torch 2.16.0+cpu, NumPy 2.5.5; 128 focused tests PASS). A fresh W0085 clean-install/full-suite attempt is recorded below; CI pinned to 3.12.1 was **not** rerun. NumPy canonical pin remains 2.5.4 in CI lock vs 2.5.5 in P5 venv — unresolved until clean-install/CI decision.
8. **Do all synthetic tests pass?** W0079 14/14; W0080 128/128; W0082–W0087 E2E suite — see §5 actual result; only runs actually observed are claimed. No real-data test exists.
9. **Is a Source pipeline contract ready?** CODE + preregistration template exist and are ready for owner review; preregistration is **not frozen**, cohort/uncertainty/GO-STOP/compute budget/target evaluation remain UNKNOWN/BLOCKED.
10. **Which requirements depend on real Q40 annotations?** H1 closure, real V-sweep/extrema/service/ADC validation, real exact grid mapping validation, real Q40-aware samples/provenance, real Source training, any real Q40-compliant model/KPI claim.
11. **Which depend on organizer decisions?** Official-core membership (1,024 vs local 1,025), five-pair set, physical A/B/p1-p2-p3 mapping/crosswalk (Q58), one-Pack official inference/calibration mode (W0075), official score aggregation (Q43/Q55/Q57), calibration budget, deadline/submission format, independent Target evaluation.
12. **Which actions remain forbidden until separate permission?** Real Source-only training/OOF; real preprocessing/cache rebuilds; Target labels/features/statistics/calibration/adaptation/inference/evaluation; new BACC; hyperparameter tuning on real data; compute pilot on real data; production checkpoints/defaults; publishing/submitting; anything beyond W0036 and this task's synthetic scope.

## 2. Provenance architecture (implemented)

```
raw CSV identity → raw SHA-256 → normalize/Timestamp axis → Q40 annotations
→ two independent reviews / resolved adjudication → governance evidence
→ aggregate attestation (W0078) → Q40-aware builder (W0084)
→ Q40 masks + ADC/channel validity applied to raw selected sweeps BEFORE filter/interp
→ exact grid mapping with raw group indices, timestamps, spline weights (W0082)
→ Phase-Residual + matched averaged-air control tensors
→ provenance digest (raw/Timestamp/Q40/config/grid/mapping/tensor/selected bounds)
→ W0083 protected dataset → protected trainer / checkpoint sidecar → protected inference
```

- W0079 legacy binding remains for legacy PT-005 results and explicitly rejects unprovenanced/tampered results; it is not the Q40-aware path.
- Averaged-air `analyte − mean(purge, air)` and three-block `[purge, analyte−purge, air−purge]` remain separate. Phase order purge → analyte → air; service/transition zones excluded; below-200 °C allowed; no universal 200 °C cutoff; ADC censoring per channel; BME optional; no silent extrapolation.

## 3. Files changed/created in W0082–W0090

New source:
- `src/torch_native/q40_grid_mapping.py`
- `src/torch_native/q40_phase_residual_builder.py`
- `src/torch_native/phase_residual_provenance_pipeline.py`

New tests:
- `tests/torch_native/test_q40_pipeline_e2e.py`

New configs/docs:
- `configs/source_pipeline_preregistration_w0086.json`, `.schema.json`
- `docs/W0082_W0090_TECHNICAL_COMPLETION_2026-12-28.md`
- `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md`
- `docs/SUBMISSION_PACKAGE/` (README, INSTALL_GUIDE, INFERENCE_USAGE, REPRODUCIBILITY_GUIDE, FINAL_REPORT_TEMPLATE, SLIDES_PDF_TEMPLATE, SUBMISSION_CHECKLIST, CHECKPOINTS_README, example config)

Shared docs updated: MASTER_PROJECT_CHECKLIST, PROJECT_STATUS, CHATGPT_HANDOFF, RESEARCH_WORKLOG, Q40 contract. Earlier W0079/W0080/W0081 files and concurrent static-audit docs preserved.

## 4. Leakage audit

- SourceTrainPlan/`source_plan.py`: Pack-scoped labels; no Target IDs.
- `dataset.py`: Source/Target batches separated; Target batch has no labels; `target_eval.py` labels only via post-hash API.
- Protected dataset: verifies Pack/sensor/provenance; labels must be Pack class order and all seven classes; no Target argument.
- Normalizer: fit on Source TRAIN only in legacy trainer; protected dataset feeds only Source TRAIN/validation; no Target statistics.
- Calibration/eval: `adaptation_protocol.py` and `deployment.py` enforce disjoint/complement; no real adaptation/calibration run.
- Legacy M13 pooled labels remain historical and must not be reused; physical A/B mapping not invented.
- Q40 masks/ADC/service applied before filter/interp in Q40-aware builder; target eligibility remains False; W0079/W0084 provenance does not authorize Target use.
- No Target leakage test failure observed; no Target access occurred.

## 5. Actual test/verification evidence

| Run | Result |
|---|---|
| W0079 provenance tests (`test_phase_residual_provenance.py`) | **14/14 PASS** (previous run: 73.201 s) |
| W0080 Python 3.12 clean venv focused suite | **128/128 PASS** (previous run: 178.347 s) |
| W0087 E2E (`test_q40_pipeline_e2e.py`) | **10/10 PASS** after final engineering-gate fixes/regressions (conductance transform parity, grid-mapping re-verification, SourceTrainPlan label binding, forged-dataset rejection); `53 passed, 11 subtests` across E2E+Q40+provenance+dependency-policy in 243.70s |
| W0085 clean-install `.venv_w0085` | **PASS** — Python 3.12.1/torch 2.16.0+cpu/NumPy 2.5.4; `pip check` clean; `compileall` 0; full pytest **717 passed, 11 skipped, 16 warnings, 61 subtests in 589.16s** (after fixing `.numpy()` policy finding; first run 1 failed) |
| Base py -3.12 / clean venv py_compile | PASS for changed modules where run |
| Real data / Target / training / OOF / BACC | **NOT RUN — forbidden** |

## 6. W0085 environment / CI status

- Base `py -3.12`: Python 3.12.1 x64, no torch. P5 clean venv: Python 3.12.1 x64, torch 2.16.0+cpu, NumPy 2.5.5; 128 focused tests PASS.
- CI workflow: Python `"3.12.1"` pinned; **not rerun**; no CI PASS claim. GitHub Actions access not exercised.
- Canonical NumPy: CI lock 2.5.4 vs P5 2.5.5 — documented divergence; no dependency change made without clean-install evidence.
- `.venv_w0085` clean-install/full-suite result: footer below (only observed evidence).

## 7. Source pipeline readiness

- Contract-ready: Pack-local labels, SourceTrainPlan, source/Target batch separation, post-hash labels, source-only normalizer, fold template, candidate/control parity, protected provenance path, Q40-aware builder/exact mapping on synthetic data.
- Not frozen: exact final cohort, outer folds/seeds/uncertainty/GO-STOP/failure policy/compute budget, official Target evaluation, physical mapping, real Q40 annotations/governance.
- Research template: P1 793/793 (3 folds), P2 415/411 (2), P3 1025/1025 (4; not official 1,024), P4 635/634 (3); 3 seeds 42/43/44; 72 fits/variant. No fits run.

## 8. Submission readiness (W0089)

- Prepared: README index, install guide, inference usage, reproducibility guide, report/slide templates, submission checklist, checkpoint contract, example config.
- Not ready: no trained weights, no real report/metrics, no PDF/presentation, no clean-install/CI final evidence, no authorized Target score, no submission/release permission. No fake artifacts created.

## 9. Git state

- Branch `research/exp026-aggregate-review-20261226`; HEAD `c3b1653`; upstream/PR unchanged; staged 0; worktree dirty/untracked preserved; new files untracked; no commit/push/merge/rebase/reset/clean/force-push; no deletion of old results; user artifacts and concurrent static-audit docs preserved.

## 10. Remaining real blockers

1. Owner W0036 authorization for any bounded real Source-only experiment.
2. H1/Q40 real annotations, independent reviews, adjudication, governance authority, cross-Pack/both-sensor validation.
3. Real-data validation of Q40-aware builder/exact mapping; legacy PT-005 remains research-only.
4. Frozen preregistration: cohort, folds, seeds, uncertainty, GO/STOP, failure policy, compute budget.
5. Independent authorized Target evaluation path and official aggregation/calibration mode (Q43/Q55/Q57; W0075 one-Pack).
6. Physical A/B and p1-p2-p3/crosswalk decisions (Q58) or explicit Pack-local scope.
7. Clean-install/CI final PASS and canonical NumPy pin decision.
8. Final report/PDF/presentation and owner release approval.

## 11. Immediately runnable after separate owner authorization

- A bounded real Q40 annotation/governance pilot (if authorized separately).
- Real Source-only training via Q40-aware builder → W0079/W0084 provenance → `VerifiedPhaseResidualDataset` → protected trainer/checkpoint, with frozen preregistration and no Target access.
- Source OOF/fold evaluation and aggregate reporting under the frozen protocol; no Target calibration/adaptation/Target inference unless separately authorized.
- Clean Python 3.12.1 install + full pytest + CI rerun (release/CI authorization).

## 12. Still requires separate permission after that

Target labels/features/statistics, Target calibration/adaptation, real Target inference/evaluation, new BACC claims, new real feature caches, production M0/PT-004/P8 changes, production checkpoints, compute pilots/hyperparameter tuning on real data, public release/submission.

## Footer — actual final run evidence (filled only if observed)

- W0087 final engineering-gate run: **10/10 PASS**; combined E2E+Q40+provenance+dependency-policy **53 passed, 11 subtests in 243.70s**; synthetic only; no optimizer step; no real data.
- Engineering-gate defects fixed: (a) Q40-aware curves were raw resistance instead of PT-005 conductance transform — fixed in `q40_grid_mapping.py`, parity regression added; (b) protected path did not re-verify grid mappings — now recomputes each mapping digest and combined provenance digest; (c) labels were not bound to a SourceTrainPlan — optional plan binding added, duplicate/missing/mislabelled IDs rejected; (d) forged `VerifiedPhaseResidualDataset` could reach train/save — now re-verified before training and checkpoint save.
- W0085 clean-install: **PASS** — fresh `.venv_w0085` from `py -3.12`: Python 3.12.1 x64, torch 2.16.0+cpu, NumPy **2.5.4**, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0; `pip check`: No broken requirements found; `compileall -q src scripts` exit 0.
- Full pytest in `.venv_w0085`: first run **716 passed, 1 failed, 11 skipped, 16 warnings in 627.06s**; the failure was `test_runtime_package_has_no_banned_imports_or_numpy_bridges` because `q40_attestation._sha256_tensor` called `.numpy()`. Fixed to a torch-only canonical payload; focused rerun `test_dependency_policy` + `test_q40_attestation` + `test_phase_residual_provenance`: **43 passed in 95.50s**. Full-suite rerun after fix: **717 passed, 11 skipped, 16 warnings, 61 subtests passed in 589.16s (exit 0)** — includes W0087 E2E and all clean-venv tests. CI itself was not rerun.
- CI: workflow pinned 3.12.1; **not rerun**; no CI PASS claimed. NumPy canonical decision: clean-install validated the CI lock 2.5.4; P5 inference venv remains 2.5.5; divergence documented, not silently unified.
