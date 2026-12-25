# exp022 — M22 square-root Pack-balanced class loss

**Status:** pre-registered; isolated implementation, unit tests and bounded source-only smoke complete; full nested Source CV has not started.
**Stage:** P6 research support; strict zero-shot; production unchanged.
**Date:** 2026-12-25.

## 1. Hypothesis

The current M20 objective uses global class-weighted cross-entropy. This balances the seven classes across the pooled source set, but within each class the loss contribution from a Pack remains proportional to the number of source samples contributed by that Pack. The nested source evaluation gives equal weight to Pack-by-direction contexts, so the training objective and evaluation aggregation are not fully aligned.

M22 tests one fixed source-only intervention: **square-root inverse Pack×class frequency weighting within each class**. The hypothesis is that attenuating the dominance of larger source Packs while retaining their majority contribution can improve cross-Pack robustness without the instability of exact equal-cell weighting.

This is a testable hypothesis, not a claim that Pack weighting will improve target transfer.

## 2. Source-only evidence

M13-eligible pooled source records contain:

| Direction | Pack_1 | Pack_2 | Pack_3 | Pack_4 |
|---|---:|---:|---:|---:|
| A→B | 29.05% | 15.20% | 37.55% | 18.21% |
| B→A | 27.83% | 14.57% | 35.94% | 21.66% |

Under the fixed alpha=0.5 objective, the full-pool weighted Pack contribution (aggregated over the seven classes) would be:

| Direction | Pack_1 | Pack_2 | Pack_3 | Pack_4 |
|---|---:|---:|---:|---:|
| A→B | 27.39% | 19.79% | 31.16% | 21.66% |
| B→A | 26.72% | 19.30% | 30.39% | 23.59% |

The resulting objective moves weight away from Pack_3 and toward the lower-volume Pack_2/Pack_4, but does not force all Packs to exactly 25%.

M21's paired source diagnosis found cross-Pack/direction heterogeneity, including weak M21 contexts Pack_4 A→B, Pack_2 B→A and Pack_4 B→A. M21 itself remains Research NO-GO and is not modified or retuned. Its outer-fold findings are descriptive background only.

## 3. Fixed intervention and loss

For the current source TRAIN partition, let n[p,c] be the count of samples in Pack p and canonical class c, and let P_c be the set of Packs represented for class c in this TRAIN partition.

For a sample i with Pack p and class c, define:

\[
w_i = \frac{N}{7}
\frac{n_{p,c}^{-1/2}}
{\sum_{q\in P_c}\sqrt{n_{q,c}}}
\]

where N is the number of samples in the current TRAIN partition.

The loss is:

\[
\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} w_i\,
\operatorname{CE}(f(x_i), y_i)
\]

This guarantees:
- each of the seven classes contributes total weight mass N/7;
- mean sample weight is one;
- within each class, Pack-cell mass is proportional to the square root of that Pack's source support;
- Packs absent from a particular inner TRAIN partition are excluded from that class's active Pack set; no validation or TEST Pack statistics are used.

Weights are recomputed independently for each inner TRAIN fit and each outer TRAIN refit. The source Pack ID is used only as metadata to compute loss weights; it is never an input feature.

**Why alpha=0.5 is fixed:** the precheck tested the geometry of the nested training partitions, not model scores. Exact equal-cell weighting (alpha=1) would give a maximum/minimum sample-weight ratio of 31.25 in some inner partitions. Square-root weighting reduces the maximum observed ratio to 6.237, while retaining exact global class mass N/7. No alpha sweep is allowed.

## 4. Everything else remains M20

Unchanged:
- M20 residual-humidity architecture and exact M18 14-feature schema;
- M13 MOX feature tensor and masks;
- existing preprocessing and feature hashes;
- source-only normalizer and humidity scaler;
- M20 H-signal eligibility gate and M13 fallback;
- AdamW, LR 1e-3, weight decay 1e-4, batch size 128, hidden dropout 0.20, max 30 epochs and patience 6;
- three seeds 42/43/44, both directions, 72 outer rows and 216 inner folds;
- grouped nested_pack_date_grouped_3fold_v1 splits and lower-median inner-best-epoch outer refit policy.

M22 replaces only the global M20 class_weight_tensor(y) CrossEntropyLoss weighting with the fixed square-root Pack×class sample weights.

## 5. Frozen source acceptance gate

M20 is the frozen source control. Source Research GO requires **all** conditions:
1. complete 72-row metric matrix and 216 inner-fold rows, exact split/group and outer prediction-key/true-class parity with M20, unique keys, all outer TEST selection flags false;
2. mean Source BACC ≥ 0.590809 and mean macro-F1 ≥ 0.561899 (M20 observed means);
3. at least 5/8 Pack×direction contexts above M20, and at least 6/8 no worse than M20−0.01;
4. at least 2/3 seed-level mean BACC values above M20;
5. maximum mean class-recall drop versus M18 ≤ 0.05;
6. H-signal TRAIN gate passes at least 6/12 outer folds in each direction;
7. all finite-value, training-weight, schema, split, prediction and leakage audits pass.

Any failure is Research NO-GO. Do not train final M22 checkpoints and do not load target features or labels.

### Metric aggregation

- Overall BACC and macro-F1: equal-weight arithmetic mean across all 72 outer run/seed rows.
- Pack×direction context metrics: equal-weight mean over the 9 date×seed outer rows in that context.
- Seed mean BACC: equal-weight mean over that seed's 24 outer rows.
- Per-class recall: equal-weight mean of that class's recall over the 72 outer run/seed rows.
- Every M22 result is compared to the exact paired M20 direction/fold/seed/sample keys and source true classes.

## 6. Conditional target protocol

Only after a complete Source GO: train six source-only final models (two directions × three seeds), hash checkpoints before opening target features, run frozen strict-zero-shot inference, hash predictions and verify full key coverage before reading target labels.

Target Research GO criteria are frozen:
- mean target BACC gain versus M18 ≥ 0.02;
- at least 5/8 Pack×direction contexts positive, at least 3/4 Packs positive, both directions positive, at least 2/3 seeds positive;
- target macro-F1 not below M18;
- maximum mean class-recall drop versus M18 ≤ 0.05;
- full prediction key coverage and fallback tests pass.

The absolute target KPI remains BACC 0.80, with 0.90 as a stretch goal. These are reported separately and do not imply production GO.

## 7. Precheck results and audit artifacts

A source-only partition audit covered all 24 outer TRAIN and 72 inner TRAIN partitions:
- all seven classes occur in every training partition;
- four inner TRAIN partitions omit some Pack×class cells because a complete Pack is held in the inner validation groups; the active-Pack-per-class formula handles this without reading validation statistics;
- minimum observed non-empty Pack×class support is 4;
- active Pack count per class is at least 3;
- alpha=0.5 maximum sample-weight ratio is 6.237;
- class total weight mass is equal to numerical precision.

Artifacts:
- artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic/source_pack_class_balance_summary.json
- source_pack_class_counts.csv
- training_partition_weight_envelope.csv

Reproducible script: scripts/analyze_m22_pack_class_balance.py.

The full input hashes, method, constraints, no-target status and next action are recorded in W0013 of docs/RESEARCH_WORKLOG.md.

**M22 is registered and its isolated implementation/tests/source-only smoke have passed.** The next step is the full preregistered nested Source CV; do not open target data unless all source gates pass.


## Implementation and bounded source smoke — 2026-12-25

- Implemented src/torch_native/m22_pack_class_balanced_loss.py and scripts/run_m22_source_cv.py; M22 reuses the unchanged M20 inference architecture.
- Pack IDs are read only from the current inner/outer TRAIN group_keys; no validation/outer TEST Pack IDs enter the loss. pack_ids is not accepted by the model forward or inference.
- Every inner/outer TRAIN produces weight diagnostics; source gate requires mean weight=1, class mass N/7, finite positive weights, fixed alpha=0.5 and complete diagnostics.
- M22 unit tests: 13/13 PASS. M20/M21 regression tests: 15/15 PASS. py_compile passed for M22 model, runner, tests and smoke.
- Static AST contract audit: PASS. Two train_m22 calls bind inner_train_pack_ids / outer_train_pack_ids and preregistered pack_balance_alpha; no validation/test Pack IDs passed.
- Real-source smoke: 42 source TRAIN samples (6/class; Pack counts per class 1/1/3/1 across Pack_1/2/3/4), 7 source validation samples, 2 epochs. BACC 0.285714 and macro-F1 0.166667 on this tiny technical smoke only; not a model performance result. Weight mean 1.00000003, max/min 1.732051, class-mass error 0. Target not used.
- M22 preflight-only PASS: M13/M18/M20 each 72 metric rows, 16,737 paired prediction keys; humidity feature hash matches preregistration; training_started=false.
- No full nested Source CV has run yet; target features/labels remain unopened.
