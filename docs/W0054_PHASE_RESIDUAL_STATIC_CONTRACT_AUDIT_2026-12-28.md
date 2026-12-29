# W0054 — W0047 phase-residual static contract audit (2026-12-28)

**Type:** read-only source-code review; no code execution.  
**Worktree:** `sber-hakaton-w0047`; branch `research/w0050-shared-organizer-qa-provenance-20261228`.  
**Reviewed:** phase_residual.py, phase_residual_normalization.py, phase_residual_training.py, phase_residual_inference.py, phase_residual_checkpoint.py, phase_residual_builder.py and their declared contracts.  
**Not reviewed:** raw CSV, cache tensors, annotations, labels, checkpoints, sample-level features or predictions.

## 1. Executive decision

The W0047 prototype has a sound isolated **research-software skeleton** for the tensor, masks, Source-only normalization/training, per-file inference and safe checkpoint serialization. However, it is **not ready for a competition Target path**, even after the research hold is lifted, without additional contract/provenance work.

Three material gaps were identified:
1. Q40 eligibility is not enforced by the inference API. The raw builder hard-codes Q40_UNVERIFIED / target_feature_eligible=false, but inference accepts plain phase tensors/masks without a validated Q40 eligibility token or bound annotation identity.
2. The raw-CSV builder accepts an arbitrary path and Pack string; it is not bound to a frozen SourcePlan/Source manifest allowlist or raw-file SHA-256. It cannot itself prove the input is Source-only.
3. The checkpoint stores Pack/class/sensor/preprocessing-version and training history/config, but not the source cohort/manifest hash, outer fold, feature-builder code/config hash, Q40 policy/annotation hash or eligibility state. A human-readable preprocessing_version alone is insufficient provenance for a frozen competition artifact.

W0036 remains active. This audit does not authorize implementation or use of the prototype.

## 2. Static contract checks that pass

### Representation and masks
- Raw phase tensor shape is `[N,3,2,17,100]`, float32, finite; phase order is purge → analyte → air.
- Candidate blocks are purge reference, analyte-minus-purge and post-air-minus-purge.
- Response/recovery masks intersect their respective phase mask with purge support.
- Unsupported values are zero sentinels; output masks cannot claim response/recovery support without purge support.
- Model input concatenates masked values and mask indicators: 10,200 values + 10,200 mask values = 20,400 input values; output is seven logits.
- The unchanged control is recomputed from the same internal phase curves using the three-phase compensation and common support.

### Normalization and training
- Normalizer fits per-block/per-direction/per-channel/per-grid masked population mean/std from the explicit Source TRAIN tensors only, using float64 accumulation.
- Empty positions retain neutral mean/scale and are removed from downstream masks; applying the state does not refit on the input batch.
- Trainer accepts Source TRAIN and optional Source-inner-validation tensors only; it has no outer TEST or Target arguments.
- Class weights derive from Source TRAIN labels. All seven classes and the exact Pack-specific `class_order` are validated.
- Validation statistics are transformed using the frozen Source TRAIN normalizer; early stopping uses Source-inner-validation BACC only.
- Model seed and training settings are retained in TrainingConfig/history.

### Inference and checkpoint
- Inference accepts exactly one unbatched `[3,2,17,100]` file, requires the opposite A/B side and matching preprocessing_version, and returns sample_id as metadata only.
- Inference has no target labels, paired counterpart, batch statistics, adaptation or fit operation.
- Checkpoint save is atomic and refuses overwrite by default.
- Load uses `torch.load(..., weights_only=True)`, exact schema keys, strict architecture/tensor validation and expected Pack/class-order/sensor/preprocessing identity.
- Checkpoint stores weights, Source normalizer, TrainingConfig and aggregate epoch history; it does not store raw observations or sample-level predictions.

## 3. Material gaps / blockers

### G1 — Q40 is documented but not enforced end-to-end
- `phase_residual_builder.py` explicitly sets `Q40_EVENT_MASK_STATUS="Q40_UNVERIFIED"` and `TARGET_FEATURE_ELIGIBLE=False`; every result from the current builder remains ineligible.
- `feature_ready` means the tensors were technically constructed; it does not mean Q40 eligibility passed. `q40_validated` is a separate property.
- `predict_phase_residual_file` accepts raw phase tensors and masks, not a typed builder result or eligibility object. It cannot verify Q40 status, raw-file identity, annotation hash or event-mask policy before prediction.
- The docstring places the burden on the caller, but the API does not fail closed when a caller passes Q40_UNVERIFIED tensors.
- W0048/W0049 annotation utilities validate supplied annotations/consistency; they do not establish event truth or authenticate reviewers.

**Required before any future Target use:** introduce a typed eligible-sample contract or equivalent signed/hashed eligibility token bound to Pack, sensor, measurement ID, raw-file SHA-256, Q40 policy version, annotation/adjudication hashes and exact timestamp mask. The inference entry point must reject missing, mismatched, incomplete or unvalidated eligibility. Do not implement this under the current W0036 hold.

### G2 — Source-only input provenance is not enforced by the builder
- `build_phase_residual_sample_from_csv_pt005(path, config, pack)` accepts an arbitrary file path and Pack string.
- It does not require a SourcePlan row, source cohort manifest, approved Pack/sensor identity mapping or raw-file SHA-256 allowlist.
- The result records source_path and PT-005 config fingerprint, but not a verified raw content hash or source-manifest hash.
- Therefore the function's "Source CSV" docstring is a caller convention, not a programmatically enforced Source-only guarantee.

**Required before any future real-data run:** the builder must accept a validated Source manifest/record rather than an arbitrary path, verify the raw-file SHA-256 and Pack/sensor/sample identity, reject any path/hash not in the locked Source cohort, and persist the full provenance in its output record.

### G3 — checkpoint provenance is incomplete for preregistered OOF
Current checkpoint metadata keys are Pack, class_order, sensor, preprocessing_version, training_config, history, best_epoch, best_validation_balanced_accuracy, model_dropout and model_architecture. It does not bind:
- Source manifest/cohort hash and exact Source TRAIN IDs or their manifest hash;
- outer Pack/date fold ID and transfer direction;
- raw-builder code revision/hash and full feature-policy/config fingerprint;
- Q40 event-mask policy version, annotation/adjudication hashes and eligibility status;
- paired control/candidate run ID or preregistration manifest hash.

The current checkpoint is structurally safe to deserialize, but not sufficiently self-describing to prove which frozen fold/cohort/feature policy produced it.

**Required before a future registered run:** version the checkpoint schema and include the non-sensitive provenance hashes/IDs above. Keep raw records, sample-level predictions and Target labels out of the checkpoint.

### G4 — Source validation class-support contract may conflict with date folds
- `train_phase_residual_model` requires all seven classes in Source TRAIN, which is appropriate for the seven-output classifier.
- If optional Source validation is supplied, `validate_label_tensor(..., require_all_classes=True)` also requires all seven classes in that validation subset.
- EXP-025 uses 12 date-held-out outer folds and fixed 30 epochs specifically because the small number of date groups does not support a stable inner epoch-selection procedure in every Pack.
- W0052's draft reference to optional Source-inner-validation stopping must not be assumed compatible with every Pack/date split.

**Required before preregistration freeze:** inspect only aggregate class-support metadata for the proposed inner split (when authorized). If all seven classes cannot be guaranteed in every inner validation subset, use a predeclared fixed-epoch/compute-budget policy or revise the API under a separately approved code change. Never weaken the seven-class outer scoring contract or inspect outer TEST labels to select epochs.

### G5 — matched compute still unresolved
- Candidate model input width is 20,400 vs baseline 7,000; W0045's 2.896× ratio is static arithmetic, not measured runtime.
- W0047 uses a separate model/trainer path. Equal epochs alone do not establish equal compute.
- No candidate builder/fit wall-clock, peak RAM or checkpoint-size measurement was made in this audit.

A deterministic approved pilot and a matched per-fit compute cap remain prerequisites; neither is authorized under W0036.

## 4. W0052 alignment required

W0052 must explicitly preserve these conditions:
- keep the W0047 builder's current output ineligible; never pass its plain tensors to Target inference;
- future inference must require a validated Q40 eligibility object/token;
- future raw builder must enforce SourcePlan membership and raw-file hash provenance;
- checkpoint schema must bind fold/cohort/feature/Q40/preregistration provenance;
- resolve the all-seven-classes Source-validation requirement before selecting inner-validation versus fixed-epoch training;
- keep compute cap open until a permitted measured pilot exists.

No code change is proposed or made in W0054.

## 5. W0036 status

- Static representation/mask contract: PASS by source inspection only.
- Source-only normalization/training API: PASS by signature/control-flow inspection; data behavior not executed.
- Per-file/no-batch-statistics inference shape: PASS, but Q40 gate is not enforced.
- Safe checkpoint serialization/identity: PASS for serialization safety and basic task identity; provenance completeness BLOCKED.
- Source-only builder provenance: BLOCKED (arbitrary path; no SourcePlan/raw hash enforcement).
- Q40 eligibility: BLOCKED (no real annotation corpus and no inference gate).
- Compute budget: BLOCKED (no measured candidate runtime).
- No W0036 gate passed and the hold is not lifted.

## 6. Scope and validation

This was a static source read only. No Python code was executed, no tests were run, and no data/cache/annotation/label/checkpoint/prediction was opened. No raw-data preprocessing, training, inference, calibration, Source OOF, Target access, BACC calculation or experiment was performed. No code/config/model/production path changed.

## 7. Next single action

Update the W0052 preregistration and MASTER_PROJECT_CHECKLIST with the five implementation/provenance requirements above, then stop at the W0036 hold. Do not implement them until explicit gate approval.
