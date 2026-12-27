# W0045 - phase-residual model strategy review (2026-12-27)

**Status:** DESIGN REVIEW ONLY. No implementation, training, inference, cache build, Target access or experiment authorization.

## 1. Decision

Carry forward one candidate only: a **phase-residual representation with the existing mask-aware MLP**, not another architecture or hyperparameter sweep.

Use semantic UserLabel phases in the confirmed order purge -> analyte -> air:
- Reference block: X_ref = X_purge
- Analyte-response block: X_response = X_analyte - X_purge
- Recovery-residual block: X_recovery = X_postair - X_purge

For each cooling/heating direction, channel and temperature bin, preserve the three blocks separately. Their masks are independent:
- M_ref = M_purge
- M_response = M_purge AND M_analyte
- M_recovery = M_purge AND M_postair

Unsupported values remain masked; they are not zero-filled as physical measurements. Do not average purge and post-air into one reference in the candidate.

Keep the existing seven-output mask-aware PyTorch MLP family (hidden 128/64, GELU, dropout 0.20). Only the input representation changes. The matched control is frozen PT-005 compensation recomputed from the exact same raw rows, measurement IDs and eligibility masks.

## 2. Why this is the best candidate

Evidence already available:
- EXP-026 matched Source comparison: cross-sensor BACC 0.283834 versus same-sensor 0.487901 on 2,863 common IDs.
- EXP-028 showed Pack-, direction- and class-dependent errors rather than one global correction.
- M10 phase summaries showed post-air residual signs can vary by Pack and sensor side; first and third phases are not safely interchangeable as one clean-air reference.
- M18 remains the best historical local Target reference (0.406282 in the current W0036 record). M20 (0.404075) and M22 (0.403021) did not improve it despite modest Source-CV increases.

Falsifiable mechanism: the existing compensation, (purge + post-air)/2 - analyte, can suppress or confound phase-specific recovery information when the pre-exposure purge state and post-exposure air state differ. Keeping reference, analyte response and recovery residual separate may help distinguish chemical response from incomplete recovery, hysteresis and sensor-specific baseline state.

This is a hypothesis, not a proven physical cause. It is falsified for this candidate if matched Source OOF does not improve or if gains are isolated to a few Pack contexts.

## 3. Input and model contract

1. Phase identity comes from semantic UserLabel order confirmed by Q13: purge -> analyte -> air. Do not infer this mapping from p1/p2/p3 aliases, function argument order or temperature alone.
2. Within each semantic phase, use only a coherent measured cooling/heating V-sweep that passes the applicable eligibility contract. Preserve timestamps, native cadence and independent support masks.
3. Build the three blocks before compensation. Do not invert the existing PT-005 cache; it discarded the independent phase curves.
4. Any difference is valid only where both operand masks are valid.
5. Apply the same normalizer implementation and Source-TRAIN-only fit boundary to both variants. Exact tensor flattening and mask layout must be taken from code during implementation review, not guessed here.
6. Reuse the same MLP family and training protocol. No CNN sweep, width/depth sweep, loss sweep, per-Pack model or Target-side transform.
7. Record the actual candidate input width. Since the candidate is wider, equal epochs do not imply equal compute; define a measured per-fit compute cap before preregistration.

### 3.1 Existing-code compatibility and static compute review (read-only)

The current baseline implementation was inspected in `src/torch_native/model.py`, `contracts.py`, `normalization.py` and `training.py`:

- `MLPClassifier` requires `X[N,36,100]` and `M_feature[N,2,17,100]`; it masks the signal rows and concatenates flattened values and masks into the existing 7,000-wide input (`3,600 + 3,400`). Its dense layers are `7000 -> 128 -> 64 -> 7`.
- Under the draft W0045 representation, the three model blocks are `[N,3,2,17,100]` (10,200 values) and their independent masks have the same size, for a 20,400-wide input. `phase_temperature_masks[N,3,2,100]` remain eligibility/support metadata and are not additional network inputs in this draft. If they are later appended to the model input, the width changes to 21,000 and this review no longer applies.
- Dense-layer forward work per sample, excluding bias/activation: baseline `7000*128 + 128*64 + 64*7 = 904,640 MAC`; candidate `20400*128 + 128*64 + 64*7 = 2,619,840 MAC`; ratio `2.896x`. Corresponding parameter counts are 904,839 and 2,620,039. These are analytical shape-based counts, not measured training FLOPs or wall-clock runtime.
- The existing normalizer also validates only the baseline feature/mask shapes. `train_source_model` validates baseline tensors before model creation and restricts a custom `model_factory` to `MLPClassifier` or `MaskedCNN1D`. Therefore, the phase candidate cannot be integrated by merely changing a first-layer dimension. It needs a separately versioned phase-input validator/contract, a Source-TRAIN-only normalizer for the phase blocks, and an explicitly validated trainer/model adapter. Keep production M0/PT-004/P8 code unchanged.

This static review advances the architecture and resource specification only. No code, test, preprocessing, cache, model, training or inference was changed or run. The analytical MAC ratio does **not** close W0036 gate 7: a measured per-fit compute budget remains open.

## 4. Local Pack_3 cohort decision

The owner explicitly confirmed that the local Pack_3 extraction is complete and that **1,025 paired IDs are the working local cohort**.

For a local Source-only comparison:
- lock and hash all 1,025 local Pack_3 pair IDs;
- use exactly the same IDs in control and candidate;
- retain the previously disputed ID;
- describe the result as a local 1,025-ID Source cohort, not the organizer's official 1,024-pair core.

The missing authoritative 1,024-ID membership does not block a clearly labelled local Source-only diagnostic. It still blocks any claim that the 1,025-ID cohort is the official core or complete official evaluation coverage.

## 5. Validation protocol - draft, not preregistered

- Reuse the established 12 date-fold structure, both directions, and seeds 42/43/44 only after checking exact manifests and fixing the eligible common cohort.
- Run control and candidate on identical Pack-local sample IDs, date folds, directions and seeds.
- Keep A->B and B->A separate; report all eight Pack-by-direction contexts equally weighted.
- Primary metric: cross-sensor Source OOF Balanced Accuracy. Also report paired date-fold deltas, per-class recall, air recall, confusion matrices, support coverage and failure counts.
- Normalizer statistics, learned parameters, epoch/checkpoint decisions and feature-domain choices use Source TRAIN / permitted inner validation only. Outer OOF is sealed from selection.
- A positive Source OOF result is evidence only for a source-domain transfer proxy. It is not Target BACC, official competition score or proof of KPI gain. Do not query the reused local Target holdout to select or tune this candidate.
- A final Target claim requires one genuinely independent, organizer-authorized paired evaluation source, which has not been established in the current project record.

Draft decision thresholds:
- at least +0.03 absolute equal-weight mean Source OOF BACC versus matched control;
- improvement in at least 6 of 8 Pack-by-direction contexts;
- no context worse by more than 0.03;
- no new Pack-local class with zero recall;
- air recall no worse than control by more than 0.03 in any context;
- all paired-fold, cohort, mask and provenance checks pass.

Final preregistration must define uncertainty calculation, aggregation, inner-validation/checkpoint rule and failure handling. Do not relax thresholds after seeing outer OOF results.

## 6. W0036 gate review

| Gate | Review |
|---|---|
| 1. Decision question | Drafted: does preserving phase-specific reference, response and recovery improve Source OOF over PT-005 compensation? |
| 2. Falsifiable mechanism | Drafted: phase averaging can suppress a recovery residual when purge and post-air differ. |
| 3. Novelty/evidence | Supported: separate phase blocks differ from the prior compensated tensor; EXP-025-028 and M10 already reviewed. |
| 4. Protocol eligibility | OPEN: W0044 supports the frozen selector on accepted Source A windows but does not certify the full Q40 service-event mask. Use semantic UserLabel; do not invent p1/p2/p3 aliases. |
| 5. Independent validation | PARTIAL: matched Source date-OOF is defined for a source-only question; no independent authorized Target evaluation set is established for a final KPI claim. |
| 6. GO/NO-GO | DRAFT ONLY: thresholds above; uncertainty and exact aggregation remain to be preregistered. |
| 7. Resource budget | OPEN: candidate input is wider; measured per-fit cap/runtime is not established. |
| 8. KPI relevance | UNPROVEN: Source-side improvement is only a screening signal; M20/M22 show why it cannot be translated directly into Target progress. |

**Decision: NOT AUTHORIZED TO RUN.** The local Pack_3 working-cohort choice is fixed at 1,025 for a local Source comparison and is no longer the reason to stop. Q40 event eligibility, an independent final evaluation source, final preregistration and a measured resource budget remain open. No experiment number is assigned.

## 7. Exactly one next action

Resolve Q40 eligibility using organizer-backed example timestamp intervals for normal monotonic V-crossings versus gas-replacement, service holds, short transitions and unstable intervals, with explicit event-boundary handling. W0044's 8,589 accepted phase-window trace is useful supporting evidence, but is not a labelled event-level validation set.

## 8. Scope

This is a strategy/design and read-only code-compatibility review only. Existing model, tensor-contract, normalizer and trainer source files were inspected; no raw CSV, cache tensor, checkpoint, prediction, Target feature or Target label was read. No code, tests, preprocessing, feature builder, cache, model, training, inference, calibration or experiment was run. Production M0/PT-004/P8 defaults, M18 research reference, PT-005 cache and prior experiment artifacts remain unchanged.

## W0046 organizer Q40 amendment (27.12.2026)

The additional organizer transcript clarifies the qualitative Q40 contract: target features/demo may use only informative V-shaped cooling/heating sweeps (approximately 395–400 °C high region toward a low setpoint described as ~175 °C, not always reached). Gas replacement, 300 °C service holds, short loops/transitions such as 390→295→300→390 and other unstable service segments are excluded. Normal monotonic cooling/heating crossings around 300 °C inside the informative V-sweep remain valid. The 175 °C description is not a universal cutoff; the organizer did not specify exact timestamp/derivative boundaries.

**Gate interpretation:** the organizer-semantic part of Q40 is now CLARIFIED; the executable event-level eligibility mask and validation remain OPEN. W0044's accepted-window trace audit is supportive but is not a complete service-event detector. The previous W0045 next action to request broad organizer examples is superseded; do not re-ask the already answered semantic question. W0036 remains active and still does not authorize implementation/tests/training/Target access. The exact documentation contract is `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md`; outstanding score/calibration questions are listed in `docs/ORGANIZER_OPEN_QUESTIONS_MOX_W0046_2026-12-27.md`.
