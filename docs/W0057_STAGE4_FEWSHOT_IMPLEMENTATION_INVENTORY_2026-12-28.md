# W0057 — Stage 4 few-shot implementation inventory and Phase-Residual gap

**Date:** 2026-12-28  
**Status:** STATIC CODE INVENTORY — no fitting, tests or target-data access.  
**Branch:** `research/w0052-six-stage-training-roadmap-20261228`  
**Reviewed file:** `src/torch_native/m6_fewshot.py` on the W0045 base.

## 1. Decision

The repository has a legacy M6 few-shot toolkit with three methods:
1. frozen feature extractor + classifier-head fitting;
2. L2-SP-regularized last-block/head fine-tuning;
3. cosine class prototypes blending Source and target-calibration prototypes.

This is useful prior art, but it is **not ready for the owner's Stage 4 protocol as-is** and is not compatible with PhaseResidualMLP without a separate adapter. It also has a notable coverage limitation: the current prototype helper requires every one of the seven classes in both Source and target calibration, whereas the organizer's few-shot regimes include calibration of one analyte (M3) and multiple analytes (M4), which need not contain all seven classes.

## 2. Existing code inventory

### 2.1 Frozen encoder + head

`train_head`:
- extracts/fixes embeddings outside the helper;
- initializes a new linear head from the Source model's classifier;
- concatenates Source and target-calibration embeddings and labels;
- weights Source and target domains by configured total domain weights;
- anchors the head to the Source initialization with an L2 penalty.

The helper accepts `target_labels` by design. That is valid only for a predeclared, explicitly permitted few-shot calibration subset; it must never receive evaluation labels.

### 2.2 Last-block fine-tuning

`train_last_block` deep-copies the baseline MLP/CNN, freezes all parameters, unfreezes the final MLP block/head or final CNN encoder block/classifier, and fine-tunes on Source plus labelled target-calibration examples with an L2-SP anchor.

This method has higher overfit risk than a frozen linear head and must be treated as a separate M3/M4 variant with a smaller, predeclared budget and stronger reporting.

### 2.3 Class prototypes

`prototype_predict`:
- L2-normalizes Source and target-calibration embeddings;
- computes a prototype for every class in both domains;
- blends Source and target prototypes with a fixed source weight;
- predicts by cosine similarity.

Current helper raises if any class is absent from either Source or target calibration. It therefore does not support a sparse one-analyte calibration set without redesign (for example, updating only prototypes for classes actually observed and retaining Source prototypes for all other classes). Any such change must be versioned and tested separately; do not silently change this legacy method.

### 2.4 Calibration/evaluation separation

The module documentation delegates calibration/evaluation disjointness to the caller. The fitting helpers receive calibration tensors/labels but no sample IDs, pair-roster hash, budget manifest or evaluation-ID set. Thus the helper itself cannot prove ID disjointness, calibration selection provenance or that the budget was followed.

A future Stage 4 adapter must accept a typed calibration manifest with exact sample IDs, class labels, Pack, source/target sensor, synchronization provenance, selection rule and budget. It must reject overlap with the sealed evaluation IDs before exposing calibration tensors to a fitting method.

## 3. Compatibility gap with Phase-Residual

M6 helper dispatch is written for legacy `MLPClassifier` and `MaskedCNN1D` model classes. The Phase-Residual candidate has a distinct `PhaseResidualMLP`, 20,400-wide input and separate normalizer. Existing `extract_embeddings`, `train_last_block` and `predict_model` cannot be assumed to work with it.

A future adapter must:
- extract the 64-dimensional penultimate representation from PhaseResidualMLP without changing the Source checkpoint;
- preserve the Phase-Residual masks and Source-TRAIN-only normalizer;
- accept only a Q40-validated calibration/evaluation feature object after W0036 gate closure;
- preserve M0 as the frozen zero-shot reference;
- log every calibration ID/class and report performance against calibration budget.

## 4. Stage 4 experimental contract

Keep modes separate:
- M0: frozen Source model, zero target labels.
- M3: one-analyte few-shot calibration, exact budget and selection rule predeclared.
- M4: multi-analyte calibration, exact class coverage/budget predeclared.
- M5: synchronized-pair calibration; report separately from label-only few-shot if pair identity adds information.

Compare in this order:
1. frozen Source embedding + regularized linear probe;
2. class prototype update for observed calibration classes, preserving Source prototypes for unobserved classes;
3. last-block fine-tuning only as a higher-risk, separately preregistered variant.

Do not assume the organizer's calibration count; no exact count has been confirmed. Use multiple predeclared budgets as research settings, with calibration and evaluation IDs fixed and disjoint. Never choose calibration examples based on evaluation performance.

## 5. Acceptance criteria

Before any Stage 4 run:
- Q40 eligibility and W0036 gates must be resolved;
- calibration manifest must bind exact IDs, class labels, Pack, sensor and pair provenance;
- calibration/evaluation disjointness must be validated mechanically;
- budget and selection rule must be frozen before fitting;
- every class absent from calibration must have an explicit fallback policy;
- Source-only and M0 baselines must remain unchanged;
- fit/selection must not see evaluation features/labels unless the exact adaptation mode explicitly permits unlabeled evaluation features;
- report all Pack × direction contexts, per-class recall, BACC, Macro-F1, calibration budget, coverage, uncertainty, runtime and memory.

## 6. W0036 boundary and conclusion

No M6 helper was executed. No calibration labels/features, Target records, raw data or caches were opened. No new code or tests were created. W0036 remains active.

**Stage 4 status: LEGACY FEW-SHOT METHODS INVENTORIED; SPARSE-CLASS PROTOTYPE LIMITATION IDENTIFIED; PHASE-RESIDUAL ADAPTER AND ID-BOUND CALIBRATION CONTRACT ABSENT.**

Next action: inventory the ensemble implementation and define the final offline inference packaging contract; keep all real-data fitting and evaluation gated.


## W0063 implementation update — sparse target-label calibration

The earlier limitation that the M6 prototype helper required all seven target classes remains true of the original \`prototype_predict\` API. W0063 adds sparse-label alternatives in \`src/torch_native/m6_fewshot.py\`:

- \`validate_sparse_fewshot_split\`: allows any non-empty target calibration class subset while requiring all seven Source classes and exact disjoint calibration/evaluation ID partitions.
- \`fit_sparse_fewshot_head\`: source-initialized frozen-extractor head fit with sparse target calibration labels; no evaluation features/labels in the API.
- \`sparse_prototype_predict\`: updates prototypes only for target-observed classes and retains Source prototypes for absent classes.

Added \`tests/torch_native/test_m6_sparse_fewshot.py\` with five synthetic unit tests. Test execution is pending; no PASS claim is made. The helpers use the legacy embedding/head contract, not Phase-Residual. No K budget was selected, no Target data was opened and W0036 remains unchanged.
