# W0047 — assignment-aligned phase-residual research path (2026-12-27)

**Branch:** research/w0047-phase-residual-tensor-prototype-20261227  
**Base:** f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb (published W0046 branch head)  
**Status:** isolated implementation + synthetic verification complete. Not a real-data experiment, not a Target result, and not authorized as the competition's final feature path.

## 1. Owner priority and assignment objective

The owner directed the project to prioritize engineering progress toward strict cross-sensor Target Balanced Accuracy 0.90 and to defer emphasis on outstanding organizer questions. The 0.90 target is a stretch objective, not an achieved or guaranteed result. The intermediate 0.80 objective is also not achieved.

Assignment constraints carried into this work:
- seven Pack-scoped classes in canonical order: air, Analyte_1 ... Analyte_6;
- strict zero-shot reference: fit all preprocessing/model parameters on Source TRAIN only;
- no target labels or target-batch statistics for fitting, checkpoint selection or model selection;
- distinct A→B and B→A transfer tasks; same-sensor evaluation is diagnostic only;
- per-file target inference; sample_id is metadata/alignment only and is never a model feature;
- reproduce the competition baseline representation and keep the baseline model/inference path unchanged;
- train/infer locally with the project's PyTorch-only model path and fixed seeds/configuration.

Outstanding organizer score/calibration questions remain open and are deferred, not resolved.

## 2. Motivation and single candidate

The strongest relevant matched Source evidence remains EXP-026:
- cross-sensor Source OOF BACC: 0.283834;
- matched same-sensor diagnostic BACC: 0.487901;
- absolute transfer gap: -0.204068 on 2,863 common measurement IDs.

The size of the cross-vs-same gap makes sensor-transfer representation/domain shift a higher-priority problem than unconstrained hidden-width, dropout or learning-rate sweeps.

The one candidate retained from W0045 preserves three masked views:
1. purge reference;
2. analyte response = analyte - purge;
3. recovery residual = air - purge.

The network retains the existing compact MLP family (128/64, GELU, dropout 0.20) and seven outputs. No CNN sweep, per-Pack architecture sweep or hyperparameter search was added.

## 3. Implemented research-only modules

### 3.1 Tensor representation and model

File: src/torch_native/phase_residual.py

- Input semantic phase order: purge → analyte → air.
- Input and output feature shape: [N, 3, 2, 17, 100].
- Output blocks: purge reference, analyte-minus-purge, air-minus-purge.
- Independent masks: M_purge; M_purge AND M_analyte; M_purge AND M_air.
- Unsupported cells are zero sentinels. Validators reject non-finite data, wrong shape/dtype/device, invalid mask relationships and unsupported samples.
- PhaseResidualMLP has 20,400 input values, hidden layers 128/64, GELU, dropout 0.20 and seven logits.
- Legacy M0/PT-004 MLP, tensor contracts, P8, checkpoints and defaults remain unchanged.

The official baseline formula is reconstructed algebraically on common support:
(purge + air)/2 - analyte = 0.5 * (air - purge) - (analyte - purge).
A synthetic parity test confirms equality within float32 tolerance.

### 3.2 Source-TRAIN-only normalization

File: src/torch_native/phase_residual_normalization.py

- Mean/std are fitted independently for every block, direction, channel and temperature position.
- Only valid Source TRAIN cells contribute to counts and statistics.
- Float64 accumulation is used for fitted statistics.
- Empty Source positions remain mean 0 / scale 1 / count 0.
- Applying the fitted state never fits target statistics and intersects incoming masks with positions observed in Source TRAIN; target-only support is excluded.
- The fitted state records Source TRAIN sample count and is validated before use.

### 3.3 Source-only trainer

File: src/torch_native/phase_residual_training.py

- Uses the existing TrainingConfig, EpochRecord, seven-class metric implementation and baseline training conventions.
- API accepts Source TRAIN plus optional Source inner-validation features/masks/labels only. There are no outer TEST or Target arguments.
- Pack-scoped class order and all seven classes are required.
- The normalizer is fitted on Source TRAIN only and then applied unchanged to Source inner-validation.
- Reproducible model/dropout/batch-order seeding, weighted CrossEntropy and AdamW are retained.
- Early stopping is selected only from Source inner-validation BACC.
- Returns model, normalizer, Pack/sensor identity, preprocessing version, seed/config and aggregate history.

This is an isolated trainer; it is not connected to the existing production trainer or any real dataset.

### 3.4 Per-file inference, A↔B

File: src/torch_native/phase_residual_inference.py

- Accepts exactly one file's [3,2,17,100] phase curves and masks.
- Requires a frozen Source fit, the opposite sensor, matching preprocessing version and a non-empty sample_id.
- Does not accept target labels, a second-sensor paired record, target-batch statistics or a fit operation.
- Returns Pack-scoped predicted class/index, logits, probabilities and support counts.
- sample_id is retained as output metadata only; it is not passed to the model.
- Both A→B and B→A directions have synthetic tests.

Important limitation: the API caller must supply data screened by an authorized Q40-compliant builder. The current raw phase builder below is explicitly not authorized for Target inference.

### 3.5 Safe inference checkpoint

File: src/torch_native/phase_residual_checkpoint.py

- Separate versioned checkpoint schema.
- Stores model weights, Source normalizer statistics, Pack/class/sensor/preprocessing identity, TrainingConfig and aggregate epoch history.
- Uses atomic save and weights_only=True load.
- Validates exact keys, architecture, tensor shape/dtype/device/finiteness and expected task identity.
- Does not store optimizer state, raw observations, target labels or sample-level predictions.
- Overwrite is refused by default.

### 3.6 Raw Source phase-curve extractor and matched baseline control

File: src/torch_native/phase_residual_builder.py

- Reuses the existing PT-005 shared-trough paired V-cycle selector and the existing PT-004 filter/interpolation implementation.
- Reads/uses semantic UserLabel phases in the order purge → analyte → air.
- Exposes all three phase curves before compensation, with channel masks and shared temperature-support masks kept separately.
- Builds residual candidate tensors with independent intersections.
- Reconstructs the unchanged PT-005 compensated control from the same internal phase-curve objects; no second CSV read or selector invocation is required.
- Synthetic regression confirms the control tensor and masks equal the existing build_feature_sample_pt005 output exactly on the same measurement.
- The selector diagnostics and preprocessing config fingerprint are retained.

**Q40 gate remains open.** PT-005's 295–305 °C / 2.5 s service-band setting is an engineering selector rule, not an organizer-approved event boundary. It cannot certify every gas-replacement, service-hold, short-loop or unstable interval. Therefore every result from this builder is hard-marked:
- q40_semantic_status = Q40_SEMANTICS_CLARIFIED;
- q40_event_mask_status = Q40_UNVERIFIED;
- q40_validated = false;
- target_feature_eligible = false.

The raw builder is a Source-side engineering/fixture path only. It must not be used to produce competition Target features or final-demo predictions until an independently validated Q40 event-level mask is connected.

## 4. Synthetic verification

Combined command was run in the P5 CPU environment:

python -m py_compile on all six new modules and their six test modules, followed by focused new tests and existing model/contracts/PT-005/PT-004 preprocessing regression suites.

**Final result: 66 tests run, all passed except two CUDA-only tests skipped** because the selected environment is PyTorch 2.16.0+cpu and CUDA is unavailable.

Coverage includes:
- residual equations, mask intersections, sentinel and support invariants;
- exact baseline compensation identity;
- Source-only normalizer fit and target support intersection;
- deterministic training, all-seven-class / Pack identity checks and Source-only early stopping;
- per-file A→B and B→A inference with no target labels or target batch fitting;
- checkpoint save/load prediction parity and task identity rejection;
- raw phase extraction, shared phase/direction layout, temperature/channel masks and control parity;
- long service-hold rejection in a synthetic fixture;
- unchanged baseline MLP/contracts and existing PT-004/PT-005 preprocessing regression.

No real Source or Target CSV rows, feature caches, checkpoints, labels, sample-level features or predictions were loaded. No real-data training, inference, calibration, transform fitting, cache build, Source OOF or Target BACC was run. Synthetic test metrics are software checks only and must not be presented as competition performance.

## 5. W0036, project phase and competition readiness

W0036 remains active for data-dependent research and competition claims. This W0047 work is narrowly limited to isolated implementation and synthetic tests. It does not authorize:
- real Source dataset processing or feature-cache generation;
- training/inference on real measurements;
- Target/holdout access, target adaptation or calibration;
- EXP-029 or another model/diagnostic experiment;
- any new BACC/competition score claim.

Remaining gates include:
1. a Q40 event-level eligibility mask validated against normal monotonic V-crossings and excluded service/transition intervals across Packs and both sensors;
2. complete preregistration (exact folds, cohort, uncertainty, guardrails, failure handling and selection rules);
3. measured candidate builder/fit compute budget;
4. independent organizer-authorized Target evaluation for any final KPI claim;
5. official BA1/BA2 and calibration rules remain unresolved, although organizer follow-up is currently deprioritized.

Project phase: P4/P5 candidate engineering prerequisites are progressing synthetically. P2 raw-data/competition-eligibility correctness is still blocked by Q40. No experiment number is assigned. The best historical local Target reference is reused/biased and must not be used for iterative tuning.

## 6. Git and publication

- Separate worktree: C:\Users\User\Desktop\гит хакатон\sber-hakaton-w0047.
- Branch: research/w0047-phase-residual-tensor-prototype-20261227.
- Base: f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb.
- Original clone and W0044 worktree/local edits remain untouched.
- No commit, push or PR has been made in W0047. User instruction to commit/publish has not been given.
- PR #8, PR #9 and main have not been changed.

## 7. Next technical task

Design and test a conservative Q40 service-event eligibility validator on synthetic thermal traces. It must retain ordinary monotonic crossings near 300 °C while failing closed on holds, short loops, gas-replacement/unstable transitions and ambiguous boundaries. Do not invent organizer thresholds or claim official compliance. Until labelled examples/authoritative boundaries and cross-Pack/sensor validation are available, keep Q40_UNVERIFIED and do not process real datasets or use this builder for Target inference.
