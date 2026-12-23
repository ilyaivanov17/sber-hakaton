# M13 — Multi-Pack Source-Only MLP Training

**Date:** 22.12.2026
**Repo:** `C:\Users\User\Desktop\гит хакатон\sber-hakaton-git`
**Stage:** M13 — one bounded pooled source-training experiment; research-only; production unchanged; no commit/push.
**Script:** [scripts/run_m13_multipack_source_training.py](../scripts/run_m13_multipack_source_training.py)
**Config (predeclared before target results):** [configs/m13_multipack_source_training.json](../configs/m13_multipack_source_training.json)
**Artifacts:** `artifacts/m13_multipack_source_training_20261222/` (32 files)
**Smoke:** `artifacts/m13_multipack_source_training_20261222_smoke/` (successful; earlier failed attempts preserved as `..._smoke_failed1/2`).

## Decision

**Formal M13 GO for further pooled research: NO-GO** under the predeclared joint criteria. A positive **strict M0** signal exists: pooled source training improves mean BACC from P5 M0 **.2606 → .3010 (+.0404)**, positive on all 3 seeds, 6/8 contexts, all four Packs and both directions, with pooled source CV **.4784 vs per-Pack .4318 (+.0466)**. However, the predeclared criterion also required **M2 gain ≥ +.02**; M13 M2 improves only **+.0127** (.2924 → .3051), is positive on 2/3 seeds and 5/8 contexts, and trades A5/A4 gains for A3/A1/air losses. Because the predeclared joint condition was not met, M13 is **NO-GO formally**, while the M0 result is a reproducible positive signal that merits a focused follow-up validation, not production.

**Target 0.90:** not approached. Best mean BACC is **.3051** (M13 M2); M13 M0 **.3010**; best single context **.4006**; gap to 0.90 is **.5949**. A2 remains collapsed. **Production GO: NO.**

---

## 1. Protocol and data

- Paired synchronous protocol: source sensor records train the source-only model; target sensor counterparts with the same `sample_id` are target evaluation only. Same `sample_id` across sensors is expected (Q3/Q7/Q12) and is not leakage.
- **A→B:** train only on sensor A from Pack_1/2/3/4. **B→A:** train only on sensor B from Pack_1/2/3/4. No sensor mixing; Pack ID is not a feature; target-sensor features/labels never enter training.
- **Source training data (loaded):** A→B **2,730** samples (P1 793, P2 415, P3 1025, P4 497); B→A **2,849** samples (P1 793, P2 415, P3 1024, P4 617). Includes eligible unpaired source records. Exclusions: P3 B 1 `no_feature_support`; P4 A 137 `no_feature_support` + 1 absent; P4 B 18 `no_feature_support`; P1/P2 none. Details: `source_cv/source_exclusions.csv`, `source_cv/source_counts_A.csv`, `source_cv/source_counts_B.csv`.
- **Evaluation cohort:** exact P5 evaluation IDs (`calibration/p5_calibration_eval_ids.csv`, repeat 0); 35-row calibration pool per Pack/direction excluded; **P1 758, P2 380, P3 989, P4 450** per direction; 5,154 rows per mode/seed across 8 contexts. ID manifest: `evaluation/m13_evaluation_ids.csv`.
- **Preprocessing fingerprints (documented confound):** Pack_1/2/3 `pt004_provisional_pipeline_v1:6c55bad8b1480dee`; Pack_4 `pt004_provisional_pipeline_v1:394fc1d76feeed76` (resolved gap cutoff 1000 ms vs 500 ms; same feature representation shape/pipeline). Pooled training therefore mixes two preprocessing versions; no preprocessing was changed. This is an explicit limitation; P4 source folds are the weakest in source CV.
- **Target labels** were used only after predictions were written and hashed; no target labels/features in source training, normalization, or selection.
- **P4** disjoint diagnostic is not used; P5 per-Pack checkpoints are baseline and were not retrained.

## 2. Model and training (unchanged recipe)

- Architecture: existing mask-aware MLP **`mask_aware_mlp_7000_128_64_7_gelu`** (default MLPClassifier; 128/64 hidden; GELU; mask-aware), selected in P5 by source-only CV (MLP .4318 vs CNN .4023).
- Training config from existing M0/source-only checkpoints: `max_epochs=30`, `batch_size=128`, `lr=1e-3`, `weight_decay=1e-4`, `dropout=0.2`, `patience=6`, `min_delta=0.0`; existing class-weighted cross-entropy, AdamW; seeds **42/43/44**.
- Target models: trained on all pooled source data, no validation, exactly 30 epochs (same as existing source-only checkpoints); one model per direction and seed = **6 target models**. Source-CV models: same config, early stopping on the held-out source group.
- No new architecture, feature group, preprocessing, loss, ensemble, PDS, calibration sweep, or target-label tuning.

## 3. Source-only validation

**Folds:** existing `fold_assignments.csv` defines **12 fixed Pack-date groups**; for each fold, validation = eligible source-loaded records in the held-out Pack-date group; train = all pooled source records from every other Pack/date. No train/validation sample overlap (0 for all 24 direction-fold pairs); all 12 folds contain all seven classes. Folds/seeds: 12 × 3 seeds × 2 directions = **72 source-CV models**.

| Direction | Mean CV BACC | Std (runs) | Min fold mean | Max fold mean | All 7 classes/fold |
|---|---:|---:|---:|---:|---|
| A→B | **.4598** | .1026 | .2926 | .6179 | 12/12 |
| B→A | **.4970** | .1117 | .3339 | .7154 | 12/12 |
| **Pooled overall** | **.4784** | — | — | — | — |
| P5 per-Pack source-only MLP | .4318 | — | — | — | — |

Pooled source CV is **+0.0466** above the P5 per-Pack source-only MLP mean; this satisfies the predeclared source-consistency check (pooled ≥ per-Pack − .01). P4 folds are the lowest (A→B P4 means .293–.365; B→A .334–.389), consistent with Pack_4 support/preprocessing/domain limitations. Source-CV class recall: A→B air .944, A1 .372, A2 .237, A3 .753, A4 .318, A5 .268, A6 .327; B→A air .905, A1 .454, A2 .172, A3 .649, A4 .344, A5 .360, A6 .596. Source CV improves on target M0 but does not imply 0.90.

## 4. Target evaluation: M13 vs P5 on identical IDs

Means over **3 seeds**; M0 = strict zero-shot; M2 = same P5 target-batch z-score on the same evaluation cohort.

| Pack | Direction | P5 M0 | **M13 M0** | Δ M0 | P5 M2 | **M13 M2** | Δ M2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pack_1 | A→B | .3015 | **.4006** | +.0991 | .3654 | .3546 | −.0108 |
| Pack_1 | B→A | .3316 | .3111 | −.0205 | .4161 | .3166 | −.0995 |
| Pack_2 | A→B | .3064 | **.3351** | +.0287 | .2012 | .2321 | +.0309 |
| Pack_2 | B→A | .1429 | **.2190** | +.0762 | .2721 | **.3648** | +.0927 |
| Pack_3 | A→B | .2885 | **.3693** | +.0808 | .3377 | .3509 | +.0133 |
| Pack_3 | B→A | .3365 | **.3494** | +.0130 | .3922 | .3638 | −.0285 |
| Pack_4 | A→B | .2019 | .1868 | −.0151 | .1764 | **.2407** | +.0643 |
| Pack_4 | B→A | .1755 | **.2368** | +.0613 | .1783 | **.2176** | +.0393 |
| **Mean** | | **.2606** | **.3010** | **+.0404** | **.2924** | **.3051** | **+.0127** |
| A→B mean | | .2746 | **.3229** | +.0484 | .2702 | .2946 | +.0244 |
| B→A mean | | .2466 | **.2791** | +.0325 | .3147 | .3157 | +.0010 |
| Worst context | | P2 B→A .1429 | P4 A→B .1868 | | P4 A→B .1764 | P4 B→A .2176 | |
| Best context | | P3 B→A .3365 | P1 A→B .4006 | | P1 B→A .4161 | P2 B→A .3648 | |

**Accuracy / macro-F1 (mean over 24 runs/mode):** P5 M0 .2644/.1958 → M13 M0 **.3005/.2500**; P5 M2 .2975/.2312 → M13 M2 **.3052/.2578**. Best M13 mean **.3051** (M2); best strict M0 mean **.3010**.

**Seed-level gains (mean over 8 contexts):**

| Seed | M0 M13 | M0 P5 | Δ M0 | M2 M13 | M2 P5 | Δ M2 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | .2929 | .2657 | +.0272 | .3170 | .2897 | +.0273 |
| 43 | .3072 | .2620 | +.0452 | .3130 | .2958 | +.0172 |
| 44 | .3029 | .2540 | +.0490 | .2855 | .2917 | −.0062 |

M0 is positive on **all 3 seeds**; M2 on 2/3. Per-context seed std: M0 mean .0172 (max .0489); M2 mean .0189 (max .0510). Full runs: `metrics/m13_target_run_metrics.csv`; comparisons: `comparison/m13_vs_p5_*.csv`.

## 5. A2 / A5 and other classes

Mean per-class recall over contexts/seeds (P5 baseline in parentheses):

| Mode | air | A1 | A2 | A3 | A4 | A5 | A6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P5 M0 | .826 | .282 | .046 | .104 | .087 | .296 | .182 |
| **M13 M0** | .810 | .292 | **.023** | **.257** | **.196** | **.391** | .138 |
| P5 M2 | .728 | .364 | .055 | .392 | .173 | .080 | .254 |
| **M13 M2** | .683 | .287 | **.061** | .288 | **.221** | **.340** | .255 |

- **A5 improved substantially** in both M13 modes: M0 **.391 vs .296 (+.094)**; M2 **.340 vs .080 (+.260)** — the largest single class recovery.
- **A2 did not improve**: M0 **.023 vs .046 (−.023)**; M2 .061 vs .055 (+.006); A2 remains collapsed at 2–6% recall.
- Within M0, A3 (+.153), A4 (+.109) and A5 (+.094) improved; A6 fell −.044, air −.016, A1 +.011; worst mean class recall drop = **−.044** (≤ .10 threshold).
- Within M2, A5 (+.260) and A4 (+.048) improved, but A3 (−.104), A1 (−.077), air (−.044) fell; M2 is not class-neutral. The formal joint GO failure is due to the predeclared M2 mean-gain threshold; the M2 class trade-off is an additional caution.

**Pooled M0 confusion matrix** (rows true air,A1…A6; columns predicted):

```
[1962, 170,   9, 107,  10,  37,  27]
[  86, 644,  85, 249, 294, 643, 165]
[ 104, 363,  61, 274, 375,1082, 141]
[ 149, 482, 120, 487, 335, 543,  92]
[  36, 267,  43, 262, 478, 789, 117]
[  37, 242,  49, 219, 393, 960, 164]
[  53, 355,  41, 239, 465, 838, 319]
```

M2 confusion is in `metrics/m13_target_overall_summary.csv`; per-run matrices are in `m13_target_run_metrics.csv`.

## 6. Predeclared GO evaluation

Criteria were fixed in `configs/m13_multipack_source_training.json` before target results. Observed:

| Criterion | Required | Observed | Result |
|---|---|---|---|
| M0 mean gain vs P5 M0 | ≥ +.02 | **+.0404** | PASS |
| M2 mean gain vs P5 M2 | ≥ +.02 | **+.0127** | **FAIL** |
| M0 positive seeds | ≥ 2/3 | **3/3** | PASS |
| M0 positive contexts | ≥ 5/8 | **6/8** | PASS |
| M0 breadth | ≥2 Packs and both directions | **4 Packs, both directions** | PASS |
| M0 class preservation | no recall drop > .10; A2/A5 not both worse | worst −.044; A2 −.023, A5 +.094 | PASS |
| Source CV consistency | pooled ≥ per-Pack − .01 | **.4784 vs .4318** | PASS |
| **Formal joint GO** | all above | **M2 gain criterion fails** | **NO-GO** |

The M0 sub-result passes all M0-specific checks. The formal M13 GO is **NO-GO** because the predeclared joint rule required both strict M0 and M2 gains ≥ +.02; M2 only reached +.0127. This is not a post-hoc relaxation.

## 7. Leakage / provenance checks

- Source training contains only source-sensor features; no target-sensor features or target labels; no Pack ID input.
- Source CV train/validation overlap **0** on all 24 direction-fold pairs; all 12 folds have all seven classes in validation.
- Target evaluation IDs are **exactly** the P5 evaluation IDs (5,154 rows; repeat 0); P5 M0/M2 baseline rows reused, no per-Pack retraining.
- Predictions written to `predictions/m13_predictions_fixed.csv` (30,924 rows; no true-label column) and hashed **before** target labels were used: `3e4f46b010bf030c0296ee17458e59b6359b0c83df801441d3637754f7215d3a`.
- M2 uses only unlabeled target evaluation features/masks; same P5 target-batch z-score, mask handling and cohort; M0 uses source normalizer only.
- No NumPy/SciPy/sklearn in the M13 compute/evaluation path; PyTorch + standard library only.
- No production `src/`, configs (except new M13 config), feature caches, manifests, P1–P5/M12 artifacts changed; no cache rebuild/ADC policy change; no commit/push.

## 8. Checkpoints, fingerprints and artifacts

Six target checkpoints (`checkpoints/`):

| Direction | Seed | n_source | Epochs | SHA-256 |
|---|---:|---:|---:|---|
| A→B | 42 | 2730 | 30 | `62a13be00968a52b75a9549380eb387e7902348639f553c87a08dede53f7a12c` |
| A→B | 43 | 2730 | 30 | `7eef98718aaff3df7d05825610fdb128fee4b6afa8b4c05334b78df5ba5fc5c3` |
| A→B | 44 | 2730 | 30 | `39686510b04cebdc0ff160d37fc282f3c7ff8e97c1913081e59b9b7c9d24d9ab` |
| B→A | 42 | 2849 | 30 | `532cd24a5fdb5092c6d96389251b64ee6d9f6a0f6463597a648f074289eef3b1` |
| B→A | 43 | 2849 | 30 | `654536b05316627a01e356a3c4df03cd27550ca755759e3d890eee6d2d2aaad0` |
| B→A | 44 | 2849 | 30 | `03226740613050d26a82fc4c694a90e7a13dd2fbba67ef64db05fce2ba900d02` |

- Source CV folds, sample IDs, class counts: `source_cv/`; exclusions: `source_cv/source_exclusions.csv`; source CV metrics/predictions: `m13_source_cv_metrics.csv`, `m13_source_cv_predictions.csv`.
- Target evaluation IDs: `evaluation/m13_evaluation_ids.csv`; predictions: `predictions/m13_predictions_fixed.csv`; per-run metrics/confusion/support: `metrics/m13_target_run_metrics.csv`; overall/class summary: `metrics/m13_target_overall_summary.csv`; P5 comparisons: `comparison/`; checks: `metrics/m13_checks.json`; environment/config: `configs/m13_effective_config.json`; execution log: `diagnostics/execution.log`.
- Full run: **COMPLETE**, 589.3 s, 72 source-CV models + 6 target models; smoke succeeded before full. Failed smoke attempts preserved; no results masked.

## 9. Answers to the four M13 questions

1. **Did pooled source-only training help compared with per-Pack source-only training?**
   **Yes for strict M0: +.0404 mean BACC (.2606 → .3010), positive on 3/3 seeds, 6/8 contexts, all four Packs and both directions, with source CV +.0466.** For M2 the gain is smaller and below the predeclared threshold: **+.0127** (positive 2/3 seeds, 5/8 contexts, Packs 2–4); M2 is not a clean win. Best M13 mean is **.3051** (M2), still far from 0.90.

2. **Did A2 and A5 improve, or did the problem remain?**
   **A5 improved strongly** (M0 .391 vs .296; M2 .340 vs .080). **A2 did not improve** and remains collapsed (M0 .023 vs .046; M2 .061 vs .055). The A2 problem remains; pooled training is not a fix for A2.

3. **Did improvement hold in both directions and all Packs?**
   **M0:** both direction means improved (A→B +.0484, B→A +.0325) and every Pack improved on average, but not every context: Pack_1 B→A −.0205 and Pack_4 A→B −.0151. **M2:** both direction means essentially flat/positive (A→B +.0244, B→A +.0010), 5/8 contexts; Pack_1 both directions worse (A→B −.011, B→A −.099), Pack_3 B→A −.028; Packs 2/3/4 positive. Not universal; compromise is explicit.

4. **Basis for the next experiment, or change source information/representation?**
   There is a **reproducible positive strict-M0 signal** for pooled source training, sufficient for **one focused follow-up validation of pooled M0** (not production; formal M13 GO remains NO because M2 failed its predeclared gain threshold). However, M13 does **not** justify more adaptation-only or architecture work: best mean .3051 vs 0.90 (gap .5949), A2 remains collapsed, and Pack_4/Pack_1 B→A/Pack_4 A→B are weak. Reaching 0.90 requires changing **source information/representation** (e.g., preprocessing/ADC policy, environmental covariates, or a stronger sensor-invariant representation) — not merely pooling the same features. Production remains unchanged. **Formal M13 decision: NO-GO under predeclared joint criteria; M0 positive for focused follow-up; 0.90 not met.**
