# EXP-023 — softened Pack×class-balanced loss (M23) — preregistration

**Date frozen:** 2026-12-25
**Status:** PREREGISTERED; implementation and training NOT started.
**Stage:** P6 research support; strict zero-shot remains the primary protocol.
**Production:** unchanged (M0, preprocessing and P8 defaults are frozen).

## 1. Single hypothesis

M22 used a fixed Pack×class inverse-frequency weighting exponent α=0.50. Source-only inner-validation diagnostics show a mixed class trade-off: relative to M21, M22 improves Analyte_2 and Analyte_6 mean recall, but reduces Analyte_3 and Analyte_5 mean recall. The M22 TRAIN weight max/min ratio averages 2.423666 and reaches 6.237130.

**Hypothesis:** reducing the fixed weighting exponent from **α=0.50 to α=0.25** may retain some Pack-balancing benefit while reducing class-level decision trade-offs and improving source stability.

This is one fixed intervention. It is not an alpha sweep, not a feature sweep and not a target-tuned adjustment.

## 2. Source-only evidence supporting the hypothesis

The source-only M20/M21/M22 inner-validation analysis is stored at:

artifacts/m22_pack_class_balanced_loss_20261225/source_cv/inner_validation_posthoc/REPORT.md

Key results:
- 216 identical inner folds and validation groups for M20/M21/M22.
- M21 and M22 have 184,107 paired inner-validation prediction rows with exact key and true-class parity.
- Mean inner BACC: M20 0.618851, M21 0.612614, M22 0.616706.
- Mean inner Macro-F1 (saved for M21/M22): M21 0.606091, M22 0.610563.
- M22 vs M21 paired decisions: 10,533 errors corrected, 9,656 correct answers broken, net +877 across 184,107 fold/seed-level predictions.
- Mean recall changes M22−M21: Analyte_2 +0.027224; Analyte_6 +0.020946; Analyte_3 −0.018551; Analyte_5 −0.007100.
- M22 was above M20 on mean inner BACC in only 1/8 Pack×direction contexts; M22 was above M21 in 5/8 contexts.
- M20 did not save inner per-class predictions/metrics; no M20 inner per-class result is inferred.

**Limits:** inner-validation metrics participate in the frozen best-epoch selection policy. They are descriptive and are not an independent unbiased test estimate. The 184,107 prediction decisions are repeated fold/seed evaluations, not 184,107 independent physical samples. These results motivate a testable hypothesis; they do not prove that the weights caused the class trade-off.

No target feature, label, prediction or metric was used to form this hypothesis.

## 3. Exact intervention

Change exactly one parameter:

| Setting | M22 | M23 |
|---|---:|---:|
| Pack×class weighting exponent α | 0.50 | **0.25** |

Within each current source TRAIN partition:
- \(N\): number of source TRAIN samples.
- \(n_{p,c}\): number of source TRAIN samples in Pack \(p\), class \(c\).
- \(P_c\): active Packs with \(n_{p,c}>0\).

For a sample \(i\) in cell \((p,c)\):

\[
w_i = \frac{N}{7}\,
\frac{n_{p,c}^{-0.25}}
{\sum_{q\in P_c}n_{q,c}^{0.75}}
\]

Loss:

\[
L = \frac{1}{N}\sum_i w_i\,
\mathrm{CE}(\mathrm{logits}_i,y_i)
\]

Invariants:
- Each class has total sample-weight mass \(N/7\) within the current TRAIN partition.
- Mean sample weight is 1.
- Pack-cell mass within each class is proportional to \(n_{p,c}^{0.75}\).
- Missing Pack/class cells are excluded from that class's active Pack set.
- All seven classes must be represented globally in the training partition.
- Weights are computed from current TRAIN labels and Pack metadata only.

## 4. Frozen controls — unchanged from M22

- Same M13 pooled source records and same M_feature [N,2,17,100] contract.
- Same M18 humidity 14-feature order/schema; expected feature SHA-256 remains the M22 preregistered hash.
- Same M22 ResidualHumidityGateMLP architecture and inference path.
- Same feature extraction, preprocessing, normalization policy and masks.
- Same AdamW optimizer, learning rate 0.001, weight decay 0.0001, batch size 128, max epochs 30, patience 6 and dropout 0.20.
- Same seeds: 42, 43, 44.
- Same directions: A→B and B→A.
- Same four Packs and same nested_pack_date_grouped_3fold_v1 outer/inner date-grouped splits.
- Same inner best-epoch selection and lower-median-of-three-inner-best-epochs outer-refit policy.
- Same H-signal gate and M13 fallback behavior.
- Pack metadata is used only for loss-weight construction; it is never appended to the model feature vector.
- No target features or labels in fitting, validation, feature selection, early stopping or model selection.

Only α changes. M22 implementation and artifacts remain immutable.

## 5. Registered run matrix and required outputs

- 72 outer metric rows: 4 Packs × 3 held-out dates × 2 directions × 3 seeds.
- 216 inner folds: three inner validation folds per outer run.
- Exact fold/group and source true-class parity with M22.
- Save per inner fold: validation predictions, gate values, metrics, per-class precision/recall/F1/support and 7×7 confusion matrix.
- Save per inner and outer TRAIN partition: Pack/class counts, derived weights and weight diagnostics.
- Save aggregate outer metrics and source predictions needed for paired comparison with M22.
- Do not use outer TEST for selection. It is only scored once under the frozen source gate.

## 6. Frozen M23 Source GO/NO-GO criteria

All integrity checks are mandatory:
- 72 unique outer rows and 216 unique inner rows.
- Exact M22 outer/inner split and validation-group parity.
- Exact outer prediction key and true-class parity with M22.
- All seven classes present in every training partition.
- Finite positive weights and class-mass invariants.
- Outer TEST never used for selection.
- H-signal gate passes at least 6/12 outer folds in each direction.
- Independent source-output audit passes.

Numerical criteria (equal-weight means under the registered aggregation):
- Mean outer Source BACC ≥ **0.599583** (M22 baseline).
- Mean outer Source Macro-F1 ≥ **0.571029** (M22 baseline).
- At least **5/8** Pack×direction contexts above M22 BACC.
- At least **6/8** contexts no worse than M22 BACC − 0.01.
- At least **2/3** seed means above M22.
- Maximum mean per-class recall drop versus M22 ≤ **0.05**.
- Specific preservation guard: mean recall drop for Analyte_3 ≤ **0.01** and for Analyte_5 ≤ **0.01** versus M22.

Failure of any required integrity or numerical gate means **Source Research NO-GO**. No final checkpoints and no target inference after a source NO-GO. Do not adjust α, class guards or thresholds after observing M23 runs.

## 7. Target-stage restriction

**Target inference is not authorized by this preregistration.** It remains disabled until M23 has a passing source gate and a separate target-stage decision is registered.

Important test-set limitation: the local paired target set has already been scored by previous research models (including M18 and M22). Reusing it for M23 would be a **repeated research holdout**, not an untouched independent final test. Prefer a fresh organizer-held-out target set for an independent final estimate. If the same local target set is ever reused, report it as repeated research validation, never use its score to tune/select M23, and do not claim independent generalization.

No target adaptation, target-statistics fitting, few-shot calibration or pseudo-labeling is part of this M23 hypothesis. The primary protocol remains strict zero-shot.

## 8. Stop rules and current state

Stop immediately on any hash/schema mismatch, split/key mismatch, non-finite value, missing class, duplicate key, weight invariant violation or leakage-audit failure.

Current preregistered state:
- Configuration: configs/m23_softened_pack_class_balanced_loss.json.
- no_m23_training_started=true.
- full_nested_source_cv_started=false.
- target_inference_authorized=false.
- target_used=false.
- Production M0, preprocessing and P8 defaults unchanged.

**Next permitted action:** independently review the M23 code/config implementation and tests, then run source-only preflight. Training may start only when the implementation matches this frozen protocol. No target files may be opened.
