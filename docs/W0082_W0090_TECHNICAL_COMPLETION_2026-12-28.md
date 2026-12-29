# W0082–W0090 — техническая интеграция Q40-ready pipeline (28.12.2026)

**Итог:** техническая интеграция выполнена на уровне кода и синтетических тестов; **реальные данные, обучение, Target, OOF, BACC, кэши и production checkpoints не запускались**. H1/Q40 real evidence остаётся OPEN. Финальный статус: **READY FOR OWNER REVIEW; NOT READY for real Source-only training authorization.**

## W0082 — exact Q40 grid mapping

- `src/torch_native/q40_grid_mapping.py`: `Q40GridCell` (grid index, temperature, raw global Timestamp indices, timestamps, exact spline weights), `Q40ChannelGridMapping`, `Q40PhaseGridMapping`, `build_q40_grid_mapping`, `verify_q40_grid_mapping`, `compute_q40_grid_mapping_digest`.
- Mapping policy: `q40_exact_grid_mapping_v1` (PROJECT PROPOSAL, not organizer rule). It reuses the existing Butterworth + not-a-knot cubic transform, measured-cadence override, accepted-channel/ADC policy, Q40 channel validity and Q40 temperature/service masks applied **before** filtering/interpolation; no new interpolation rule.
- Every grid cell records raw-group indices, timestamps and exact linear weights obtained by evaluating the same spline on an identity basis. Weights must sum to 1; non-finite/empty/ambiguous support fails closed. Raw indices, weights, masks, grid, config and selected bounds are in the mapping digest.
- Fail-closed cases tested: service-zone selected sample, duplicate raw index, temperature-grid mismatch, all-channel invalid support, raw-index/weights/mask tamper, config reuse, invalid ADC removing the channel's raw contribution.
- Limitation: legacy W0079 binder still uses the earlier conservative envelope policy for legacy PT-005 results; the new Q40-aware builder uses exact mapping. No claim of organizer parity for the reconstruction.

## W0083 — mandatory provenance boundary

- `src/torch_native/phase_residual_provenance_pipeline.py`: `VerifiedPhaseResidualDataset`, `build_verified_phase_residual_dataset`, `train_provenanced_phase_residual_model`, `save_provenanced_checkpoint`, `load_provenanced_checkpoint`, `predict_provenanced_phase_residual_sample`, `ProvenanceBoundaryError`.
- Protected path accepts only verified `Q40ProvenanceBoundPhaseResidualSample` values produced with the Q40-aware builder/exact mapping; it rejects naked tensors, legacy PT-005/W0079 provenance, missing/tampered provenance, wrong Pack/sensor, wrong builder contract, wrong grid-mapping policy, tampered attestation/mask/config/tensor, and unverified checkpoint sidecars.
- Checkpoint protection: existing weights_only checkpoint + `.provenance.json` sidecar binding checkpoint SHA-256, dataset provenance digest, sample digests, identity, class order, preprocessing version, target-eligibility and Q40 status. Loader verifies sidecar/hash/dataset/identity and existing metadata; inference verifies sample provenance and checkpoint model.
- Legacy `train_phase_residual_model` / `predict_phase_residual_file` remain available and are explicitly research-only; they are not the protected path. They cannot enter `VerifiedPhaseResidualDataset` as naked tensors.
- No actual optimizer step was run on the valid synthetic dataset in W0083/W0087; trainer boundary validation and checkpoint serialization use a manually constructed model result. Real/Synthetic optimization remains a separate step.

## W0084 — unified Q40-aware Phase-Residual builder

- `src/torch_native/q40_phase_residual_builder.py`: `build_q40_aware_phase_residual_sample`; pipeline order: attestation → raw SHA-256/Timestamp/config grid → Q40 extrema/service/channel masks at raw selected sweeps → exact grid mapping (Q40 masks before filter/interp) → `[purge, analyte−purge, air−purge]` residual + matched averaged-air control → `PhaseResidualBuildResult` → provenance-bound sample.
- Three phases are processed separately; cooling/heating and temperature/channel masks stay independent; MOX R1–R17 required; optional BME is not required by the builder and cannot break it; service/invalid ADC samples are excluded before filtering; no extrapolation; missing/ambiguous support fails closed.
- The legacy PT-005 builder is not accepted by the protected path (`LEGACY_OR_UNPROVENANCED_BUILDER`). The averaged-air `analyte−mean(purge,air)` control and the three-block Phase-Residual representation remain separate and are not mixed.
- Provenance binds exact mapping digest (`mapped_masks_sha256` = combined mapping digests), source Q40 mask digest, selected bounds, tensor/config/raw/Timestamp/Q40 digests. `target_feature_eligible` is False.

## W0085 — Python 3.12 and CI

- W0080 established: base `py -3.12` = 3.12.1 x64 without torch; P5 clean venv = Python 3.12.1 x64, torch 2.16.0+cpu, NumPy 2.5.5; 128 focused tests PASS.
- W0085 created a **fresh isolated venv** `.venv_w0085` from `py -3.12` and installed `requirements-ci.txt` + CPU index: **PASS** — Python 3.12.1 x64, torch 2.16.0+cpu, NumPy **2.5.4**, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0; `pip check` clean; `compileall -q src scripts` exit 0. First full pytest: 716 passed, 1 failed, 11 skipped; failure was the dependency-policy check on `.numpy()` in `q40_attestation._sha256_tensor`; fixed to torch-only payload; focused 43 tests passed; **full rerun after fix: 717 passed, 11 skipped, 16 warnings, 61 subtests passed in 589.16s (exit 0)**; CI itself was not rerun.
- CI workflow Python pinned `"3.12.1"` in W0080; canonical NumPy lock remains `requirements.txt` **2.5.4**; P5 inference venv is 2.5.5. The divergence is documented in `requirements-competition.txt`; changing the lock requires a successful clean install/CI rerun and is not silently done. Clean install validated the CI lock 2.5.4; CI itself was not rerun.

## W0086 — Source pipeline readiness and preregistration

- Machine-readable template/schema: `configs/source_pipeline_preregistration_w0086.json`, `configs/source_pipeline_preregistration_w0086.schema.json`.
- Confirmed: Pack-local 7-class labels, SourceTrainPlan, source-only normalizer, candidate/control parity, A→B/B→A separation, no Target in Source plan.
- Template (PROJECT PROPOSAL, not frozen): folds P1 3/P2 2/P3 4/P4 3, seeds 42/43/44, 72 fits; cohort P1 793/793, P2 415/411, P3 1025/1025, P4 635/634. P3 local 1,025 is not official 1,024.
- UNKNOWN/BLOCKED: exact final cohort, uncertainty estimator, Source GO/STOP thresholds, failure policy, compute budget, official score/calibration mode, target evaluation path, physical A/B/p1-p2-p3 mapping/crosswalk, real Q40 evidence.
- Existing contracts checked: `source_plan.py` Pack-local labels; `dataset.py` Source/Target separation; `target_eval.py` post-hash Target labels; `adaptation_protocol.py`/`deployment.py` calibration/eval complement; `nested_source_cv.py` outer/inner split. No fits run.

## W0086/W0087 — end-to-end synthetic validation

- New `tests/torch_native/test_q40_pipeline_e2e.py` covers: synthetic CSV → normalized Timestamp → dual-review Q40 annotation → governance → aggregate attestation → Q40-aware builder → exact mapping → provenance verification → protected dataset → protected checkpoint save/load → protected inference boundary; mapping tamper/raw-index/config/service/duplicate/invalid-ADC; naked tensors; legacy builder; missing/tampered provenance; wrong Pack/sensor/config/grid-policy/feature contract; tampered attestation/mask; checkpoint sidecar hash; legacy inference marker.
- **No optimizer/training loop, no real/Target data, no real inference.** The checkpoint test uses a manually constructed untrained model result; inference only exercises the boundary with synthetic tensors.
- Final test count/result: **7/7 PASS** (`Ran 7 tests in 380.631s`, OK; synthetic only; no optimizer step; earlier 2 errors were fixed and the rerun passed); see `W0090` footer; only passes actually observed are claimed.

## W0088 — final technical checklist (summary)

- Этап A: V-sweep/Q40 primitives and synthetic exact mapping — synthetic ready; real Q40 annotations/service detection still BLOCKED/PARTIAL.
- Этап B: Pack-local Source plan, source-only normalizer, A→B/B→A separation, protected path — code ready; physical A/B mapping and official Target path BLOCKED.
- Этап C: metrics/uncertainty/calibration burden — metric code exists, but no real run, no new BACC, uncertainty estimator UNKNOWN, five pairs UNKNOWN.
- Этап D: clean install/CI, weights, README, full report, PDF, presentation, public repo — clean-install status in W0090; weights/final report/PDF/presentation/submission BLOCKED.

## W0089 — submission package preparation

- Prepared `docs/SUBMISSION_PACKAGE/`: README index, INSTALL_GUIDE, INFERENCE_USAGE, REPRODUCIBILITY_GUIDE, FINAL_REPORT_TEMPLATE, SLIDES_PDF_TEMPLATE, SUBMISSION_CHECKLIST, CHECKPOINTS_README, example config shape.
- No fake checkpoints, fake metrics or real predictions. Nothing published/submitted.
- Package is a scaffold only; final report/PDF/weights require an authorized real run.

## W0090 — final audit / handoff

See `docs/W0090_FINAL_TECHNICAL_READINESS_AUDIT_2026-12-28.md`. Shared docs (MASTER, PROJECT_STATUS, CHATGPT_HANDOFF, RESEARCH_WORKLOG, Q40 contract) updated. Git: branch `research/exp026-aggregate-review-20261226`, HEAD `c3b1653`; no commit/push/merge/clean/reset; all old artifacts and concurrent static-audit docs preserved.

## W0085 clean-install / test footer (filled only from actual job evidence)

- `.venv_w0085`: PASS (Python 3.12.1 x64, torch 2.16.0+cpu, NumPy 2.5.4, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0); `pip check` clean; `compileall` exit 0.
- Full pytest: first run 716 passed / 1 failed (`.numpy()` dependency-policy violation in `q40_attestation`), 11 skipped; fixed to torch-only digest; focused 43 passed; rerun **717 passed, 11 skipped, 16 warnings, 61 subtests passed in 589.16s, exit 0**.
- CI workflow 3.12.1 pin was not executed remotely; no CI PASS claim.
