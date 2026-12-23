# M12 — Heterogeneous Ensemble Benchmark (seed 42, strict zero-shot)

**Scope:** seed-42 only; all 4 Packs × A→B/B→A; strict zero-shot; no Few-Shot; no backbone retraining; no production/P8/M0–M11 changes; no commit/push. Branch `exp014-domain-shift`, HEAD `a8d5fc0`.

**Verdict: no ensemble meets the predeclared go criteria.** The best mean is **M0+M10 soft voting .2832** (+.0255 vs M0; improves 7/8 contexts), but it is below +.03 and drops A5 recall by −.060; air −.042. Hard-voting all three reaches .2745 (+.0168; 6/8; mean air/A5/A3 positive) but is also below +.03 and has context-level A5/A6 drops. M7 does not add robust value in soft voting (M7 probabilities unavailable; one-hot fallback); **M0+M10 is the minimal best composition**, and it fails the quality criteria. The oracle upper bound on these three experts is only **BACC .505 / accuracy .520** (unreachable; labels used for analysis only).

## 1. Prediction audit / common evaluation IDs

- **M0:** saved full-cohort `transfer_predictions.csv` (N=793/415/1024/485 per context) and seed-42 P4 primary-paired MLP checkpoints (softmax recomputed; argmax mismatch vs saved predictions **0**).
- **M7:** saved `m7_transfer_predictions.csv`; strict `M0_strict_zero_shot`, seed42, **repeat 0** (predeclared; each repeat defines a different 35-pool-excluded evaluation cohort), N=758/380/989/450. **No M7 compact-model checkpoints were saved**, and no per-sample probability/temperature artifact exists; probabilities are **unavailable** and were not recovered by retraining (prohibited). M7 enters hard voting by class and soft voting as a **one-hot pseudo-probability** (uncalibrated diagnostic only).
- **M10:** R1/R2-only shrinkage LDA (M11 baseline features); deterministic scores/probabilities recomputed from existing R1/R2 cache; full-cohort predictions/metrics match M11 baseline (.2704 full; .2701 on common IDs). No M10 model checkpoint is needed (closed-form LDA); no new training.
- **Common IDs:** per Pack/direction, intersection by `sample_id` of M0, M7 (repeat 0), M10: **758, 758, 380, 380, 989, 989, 450, 450** (N=5,154 total). No array-index alignment; M0/M10 full-cohort rows restricted to the common IDs. All seven classes present; class order `air, Analyte_1..Analyte_6`; probability rows normalized.
- **Not attempted:** source-side global fusion weights — source-side OOF probabilities are unavailable for M0 (source-CV checkpoint probabilities not saved) and M7 (no model/probabilities), and retraining is prohibited; equal weights only, no target-label weight tuning. M10 temperature scaling is source-OOF only.

## 2. Single experts on common IDs

| Expert | Mean BACC | Air | A5 | A3 | A6 |
|---|---:|---:|---:|---:|---:|
| M0 original MLP | .2577 | .820 | .293 | .115 | .165 |
| M7 compact MLP | .2123 | .594 | .212 | .121 | .266 |
| M10 R1/R2 LDA | **.2701** | .409 | .283 | .455 | .394 |

Per-context BACC and full per-class recall/confusion are in `m12_pairwise_predictions.csv`; examples: M0 Pack_1 A→B .296, B→A .334, Pack_2 A→B .309, B→A .143, Pack_3 A→B .271, B→A .337, Pack_4 A→B .194, B→A .177. M7 Pack_3 B→A .151 (air .026), Pack_4 A→B .179; M10 improves A3/A6 and several contexts (Pack_2 A→B .420, Pack_1 B→A .391) but air collapses (.409 vs .820) and Pack_4 B→A .155. Numbers differ slightly from full-cohort reports because the common cohort excludes the 35-row M7 pool per repeat (M0 .2581 full, M10 .2704 full, M7 .2067 averaged across seeds/repeats).

## 3. Error complementarity and oracle upper bound

Pooled over 5,154 common samples (`m12_error_complementarity.csv` has per-context counts):

| Pattern | n | share |
|---|---:|---:|
| only M0 correct | 625 | 12.1% |
| only M7 correct | 368 | 7.1% |
| only M10 correct | 725 | 14.1% |
| only M0+M7 correct | 355 | 6.9% |
| only M0+M10 correct | 279 | 5.4% |
| only M7+M10 correct | 246 | 4.8% |
| all three correct | 174 | 3.4% |
| none correct | 2,382 | 46.2% |

- At least one expert is correct on 53.8% of samples; all three fail on 46.2%. M10 adds the largest unique-correct share (14.1%), M0 12.1%, M7 7.1%; pairwise complements exist but are modest.
- **Oracle** (choose M0 if correct, else M7 if correct, else M10, else M0): mean **accuracy .520, BACC .505** (per-context BACC .335–.646; `m12_oracle_results.csv`). This is an **unreachable upper bound** computed with evaluation labels for analysis only; it is far below 0.8/0.9 and shows the remaining error is not merely a voting problem.

## 4. Ensemble results (all 7 variants; equal weights)

| Ensemble | Hard mean BACC | Soft mean BACC | Hard Δ vs M0 | Soft Δ vs M0 | Hard contexts >M0 | Soft contexts >M0 |
|---|---:|---:|---:|---:|---:|---:|
| M0 | .2577 | .2577 | — | — | — | — |
| M7 | .2123 | .2123 | −.0455 | −.0455 | 2/8 | 2/8 |
| M10 | .2701 | .2701 | +.0124 | +.0124 | 4/8 | 4/8 |
| M0+M7 | .2577 | .2129 | 0 | −.0448 | 0/8 | 2/8 |
| M0+M10 | .2577 | **.2832** | 0 | **+.0255** | 0/8 | **7/8** |
| M7+M10 | .2701 | .2131 | +.0124 | −.0446 | 4/8 | 2/8 |
| M0+M7+M10 | **.2745** | .2567 | +.0168 | −.0010 | **6/8** | 4/8 |

- **Hard voting tie rule M0 > M10 > M7** makes M0+M10 hard ≡ M0 and M7+M10 hard ≡ M10; M0+M7 hard ≡ M0. Hard-all can differ when two models agree.
- **M0+M10 soft is the best mean (.2832, +.0255, 7/8).** Per context: Pack_1 A→B .322 (+.026), B→A .415 (+.081); Pack_2 A→B .317 (+.008), B→A .154 (+.011); Pack_3 A→B .307 (+.036), B→A .350 (+.013); Pack_4 A→B .227 (+.033), B→A .174 (−.003). It improves 7/8 but not +.03 and fails class preservation: mean air −.042, **A5 −.060**, A3 +.131, A6 +.207. A5 falls especially in Pack_1 B→A (−.522) and Pack_4 A→B (−.384); air drops in Pack_1 A→B (−.208), Pack_3 A→B (−.093), Pack_3 B→A (−.245), Pack_4 B→A (−.082).
- **Hard all three is second (.2745, +.0168, 6/8)** with mean air +.020, A5 +.078, A3 +.023, A6 +.068; per-context it improves Pack_1 A→B (+.038), Pack_2 A→B (+.024), Pack_2 B→A (+.005), Pack_3 B→A (+.031), Pack_4 A→B (+.050), Pack_4 B→A (+.002), loses Pack_1 B→A (−.012) and Pack_3 A→B (−.005). Even so it is below +.03 and has context-level A5 drop −.130 in Pack_1 B→A and A6 drop −.312 in Pack_3 B→A.
- **M7 does not add robust value:** soft M0+M7 .2129, M7+M10 .2131, all soft .2567 (one-hot M7 drags); hard all gains only +.0044 over M10 and +.0168 over M0; M7 unique-correct share 7.1% and its standalone air/A5 are weak (.594/.212). **Exclude M7 from the selected composition; M0+M10 soft is the minimal best.**
- All 7 variants and per-context/per-class/confusion rows: `m12_hard_voting_results.csv`, `m12_soft_voting_results.csv`, `m12_ensemble_summary.csv`, `m12_comparison_vs_M0.csv`, `m12_go_no_go.csv`.

## 5. Probability calibration / reliability

- **M0:** raw checkpoint softmax; source-side **OOF** probabilities are not saved, so only source-train in-sample reliability was computed (ECE .037–.115, NLL .57–1.16). Target ECE .093–.609, NLL 2.09–5.28. No M0 temperature scaling was fitted (no honest source OOF).
- **M10:** LDA scores + **source-date OOF temperature scaling** (temperature 1.75–4.75 per context; `m12_m10_temperatures.csv`). Source OOF ECE improved in 7/8 contexts (e.g., Pack_4 A→B .287→.052; Pack_2 B→A .218→.127; Pack_1 A→B .166→.168 slight worse), NLL improved in all 8. Target ECE after scaling remains .113–.653, NLL 1.76–7.35: source calibration does **not** transfer to target.
- **M7:** one-hot pseudo-probability; no calibrated probabilities; target ECE .68–.85 and NLL ~18.8–23.6 reflect the one-hot convention, not a usable probability model. Soft voting with M7 is therefore diagnostic only, not a calibrated probability ensemble.
- **Comparability:** M0 raw softmax, M10 temperature-scaled LDA, M7 one-hot are **not** equivalent probability scales. Soft M0+M10 uses the best available comparable pair (M0 raw + M10 calibrated); M7 soft results must not be over-interpreted. Target calibration/reliability is diagnostic scoring only; no target labels or features were used to fit calibration or weights (`m12_target_calibration.csv`, `m12_reliability_bins.csv`, `m12_source_calibration.csv`).
- **Global fusion weights:** not fitted; source-side OOF probabilities unavailable for M0/M7 and retraining is prohibited. All ensembles are equal-weight; no target-label tuning.

## 6. Go / No-Go

| Criterion | Best candidates | Result |
|---|---|---|
| Mean Δ ≥ +.03 vs M0 | soft M0+M10 +.0255; hard all +.0168 | **FAIL** |
| Improved in ≥6/8 contexts | soft M0+M10 7/8; hard all 6/8 | passes for these two |
| No air/A5/A3 drop >.05 | soft M0+M10: air −.042, **A5 −.060**; hard all mean classes positive but context A5/A6 drops | **FAIL** (soft M0+M10 on A5/context; hard all on context) |
| Not driven by one Pack | soft M0+M10: Pack_1 B→A +.081, Pack_3 A→B +.036, Pack_4 A→B +.033; loses Pack_4 B→A | mixed; not one Pack, but Pack_4 B→A fails |
| Robust across seeds/draws | seed-42 only; M7 repeat-0; no multi-seed | **limited** |

**No ensemble passes.** The M0+M10 soft ensemble is the minimal best lead (+.0255, 7/8), but it misses the +.03 mean target and loses A5; the all-three hard ensemble is also below target and less clean on classes. M7 does not add robust value and is excluded from the minimal composition. No production/P8 change; no Few-Shot/M6 training in this stage; no claim of 0.8/0.9.

## 7. Few-Shot perspective (not run)

Not evaluated here: no M6 Head training, no K=3/5, no M7+M6 few-shot; these are separate protocols and must not be mixed with strict zero-shot (M7+M6 K5 previously ≈.3825 on old same-date splits, not comparable to M12 common IDs). If followed up, it requires a separate protocol/approval; no M6 training was started.

## 8. Artifacts / checks

- `reports/m12_ensemble_20261222/`: `report.md`, `m12_pairwise_predictions.csv`, `m12_error_complementarity.csv`, `m12_hard_voting_results.csv`, `m12_soft_voting_results.csv`, `m12_ensemble_summary.csv`, `m12_comparison_vs_M0.csv`, `m12_go_no_go.csv`, `m12_oracle_results.csv`, `m12_target_calibration.csv`, `m12_reliability_bins.csv`, `m12_source_calibration.csv`, `m12_m10_temperatures.csv`, `m12_checks.json`, `m12_metadata.json`; code `scripts/run_m12_ensemble.py`, `configs/m12_ensemble.json`, `tests/torch_native/test_m12_ensemble.py`.
- Checks: M0 checkpoint argmax mismatch 0; common IDs 758/758/380/380/989/989/450/450; no target labels in calibration/weights; M7 probability unavailable and documented; no backbone training; no production/P8/M0–M11 changes; no commit/push. M13 not started.

---

## Review clarification — 22.12.2026

This addendum narrows two interpretations in the original seed-42 report. The reported aggregate scores and confusion matrices above are not changed.

1. **Oracle scope.** The reported BACC `.505` / accuracy `.520` is a label-aware ceiling for selecting among the existing M0/M7/M10 hard `argmax` predictions only. It is not an upper bound for soft probability fusion. A soft average can select a class that is not the hard `argmax` of any individual expert. The statement that the oracle bounds all voting/fusion methods is therefore withdrawn. The `46.2%` all-three-hard-experts-wrong rate remains valid for the saved predictions.
2. **M10 source calibration metrics.** The old `source_oof_*_cal` values were computed on the same OOF score matrix used to fit the final temperature. They are apparent/post-fit metrics, not independent calibration validation. The final target temperature remains source-only, but an independent source-side calibration estimate requires outer-held-date validation with the temperature itself fitted on inner dates that exclude the outer date.

A hardening patch has been prepared but **has not yet been run on the user's Windows clone or on the real M12 caches**. It adds complete OOF and sample-ID coverage guards, nested outer-held-date calibration diagnostics (explicitly `not_estimable` when dates/classes are insufficient), probability validation, and `m12_sample_audit_LOCAL_ONLY.csv`. That audit file is intentionally local-only and must not be added to public GitHub. The previous report's metrics should not be presented as if they were produced by the hardened runner until the deterministic M12 audit has been rerun and checked.
