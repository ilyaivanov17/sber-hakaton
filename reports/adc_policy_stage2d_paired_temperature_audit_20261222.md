# Stage 2D — Ambiguity-Aware Temporal Alignment & Paired Temperature Analysis (Pack_2)

**Date:** 22.12.2026
**Scope:** read-only research audit over all 415 Pack_2 pairs; no raw timestamp/temperature modification, no interpolation, no cache/ADC/production/Stage 2A/2B/2C change, no model training, no commit/push.
**Script:** [scripts/audit_stage2d_paired_temperature.py](../scripts/audit_stage2d_paired_temperature.py)
**Artifacts:** `artifacts/adc_policy_audit_fast_20261222_run01/paired_temperature_audit/`
**Inputs:** Stage 2A pair summary, Stage 2B per-pair diagnostics, Stage 2C summary/per-pair clock diagnostics, manifest, Q14 clarification; SHA-256 in `inputs_hashes.json`.
**First attempt:** failed after processing due to a variable-name bug; preserved as `paired_temperature_audit_failed1/`; final run succeeded with the fix. No prior Stage 2A/2B/2C artifact was modified.

## Decision: **WARN**

A useful, majority subset of paired observations has **mutually confirmed, locally unambiguous temporal matches**: **617,033 / 760,519 matched observations (81.13%)** are unambiguous; **143,486 (18.87%)** are ambiguous; 1,640 timestamps remain unmatched. Paired Chip temperatures on aligned observations show a systematic but strongly temperature-dependent A/B difference (mean absolute ~**8.3 °C**, p90 ~**21.1 °C**, mean signed A−B ≈ **−3.1 °C**), similar across classes and stable/moderate/unstable pairs, and similar between unambiguous and ambiguous matches. Because 18.9% of matches are ambiguous, 75 pairs have <50% unambiguous matches, 15 pairs are unstable by Stage 2C residual, and exact raw timestamp identity is still not met (Stage 2B), the result is **WARN**, not PASS. Paired temperature differences are usable for **research-only** analysis on the unambiguous/stable subset with explicit ambiguity gating, not for production or exact-Q14 claims.

---

## 1. Method (ambiguity-aware, no production tolerance)

- Streamed only `Timestamp`, `Chip_T0_C`, `Chip_T1_C`, `UserLabel` from all 830 raw CSVs; exact integer Unix ms; unique timestamps; first-row temperatures; `keep_first` duplicate semantics.
- **Primary matching:** greedy maximum-cardinality **monotonic one-to-one** matching; `|t_B − t_A| ≤ 50 ms`; earlier ambiguous timestamp skipped; no many-to-one mapping, no rounding/shift/interpolation. The 50 ms is **half the observed 100 ms median cadence** — a cadence-derived research bound, not a production tolerance.
- **Ambiguity:** for each matched pair:
  - nearest B for A, second-nearest B for A → `margin_A = d2_B − d1_B`;
  - nearest A for B, second-nearest A for B → `margin_B = d2_A − d1_A`;
  - `mutual_nearest = (nearest B for A == matched B) AND (nearest A for B == matched A)`;
  - local cadence = mean of adjacent intervals at A and at B; local minimum; `relative_margin = min(margin_A, margin_B) / min(local_cadence_A, local_cadence_B)`;
  - **unambiguous** = mutual nearest **AND** relative_margin ≥ 0.5 (i.e., min margin ≥ half the smaller local cadence). No universal absolute threshold; ambiguity is evaluated relative to local cadence.
  - **ambiguous** = matched but not meeting the above; **unmatched** = not in the one-to-one matching.
- **Sensitivity:** matching coverage at 20/30/40/50 ms; diagnostic only, not selected by temperature metrics.
- **Stability groups** from Stage 2C constant-offset residual mean abs: **stable ≤5 ms**, **moderate 5–10 ms**, **unstable >10 ms**.
- **Temperature:** raw `Chip_T0_C`, `Chip_T1_C`, and `mean_chip_t0_t1` at aligned timestamps; signed difference = **A − B**; no interpolation or missing substitution. Phase from `UserLabel` (canonical purge/analyte/air plus cycle, blank/mixed annotation handling); A/B label mismatch is separated from labeled matches and from unlabeled/ambiguous labels.
- **Aligned timestamp records:** all 760,519 matched observations saved with timestamps, deltas, nearest/second distances, margins, local cadences, mutual flag, ambiguity class, label states, temperatures and temperature differences (`aligned_timestamp_records.csv`, ~239 MB).

## 2. Matching coverage and ambiguity

| Metric | Result |
|---|---:|
| Pairs | 415 |
| Matched observations (50 ms primary) | **760,519** |
| Unmatched A / B | 872 / 768 |
| Mutual-nearest matched observations | **758,155** |
| **Unambiguous** matched observations | **617,033 (81.13%)** |
| **Ambiguous** matched observations | **143,486 (18.87%)** |
| Unmatched observations | 1,640 |
| Pairs with no unmatched points | 236/415 |
| Pairs with <50% unambiguous matches | **75/415** |
| Minimum pair unambiguous fraction | 0.0 |
| Mean pair unambiguous fraction | 0.810 |
| Mean / minimum match coverage | 99.90% / 95.16% |

**Sensitivity (coverage only):**

| Diagnostic bound | Matched observations | Mean coverage | Min coverage | Fully matched pairs |
|---:|---:|---:|---:|---:|
| 20 ms | 573,542 | 75.31% | 0.0 | 190 |
| 30 ms | 648,641 | 85.19% | 0.0 | 293 |
| 40 ms | 712,653 | 93.60% | 0.0 | 336 |
| **50 ms (primary)** | **760,519** | **99.90%** | **95.16%** | **358** |

Coverage increases monotonically with the diagnostic bound; at 20–40 ms some pairs have zero matches. The primary 50 ms bound was not chosen using temperature metrics.

**Stability groups:**

| Group | Pairs | Matched observations | Mean unambiguous fraction |
|---|---:|---:|---:|
| stable (Stage 2C residual ≤5 ms) | 393 | 720,722 | **0.842** |
| moderate (5–10 ms) | 7 | 12,637 | 0.462 |
| unstable (>10 ms) | 15 | 27,160 | **0.134** |

Ambiguity is concentrated in the moderate/unstable pairs; stable pairs still contain 15.8% ambiguous observations.

## 3. Paired Chip temperature differences (A − B)

**Overall (all matched observations; 760,519; zero missing temperatures):**

| Channel | Signed mean | Signed median | Signed p10 / p90 | Absolute mean | Absolute median | Absolute p90 |
|---|---:|---:|---:|---:|---:|---:|
| Chip_T0_C | **−3.870 °C** | −1.395 | −22.16 / +9.71 | **8.670 °C** | 7.205 | 22.28 |
| Chip_T1_C | **−2.399 °C** | +0.339 | −19.75 / +10.91 | **8.276 °C** | 6.615 | 20.14 |
| mean_chip_t0_t1 | **−3.135 °C** | −0.266 | −20.98 / +10.35 | **8.321 °C** | 6.932 | 21.09 |

- A is on average colder than B (mean signed −3.1 °C), but the signed median is near zero and the distribution is broad (signed p10 −21.0, p90 +10.3; abs p90 21.1; range −56.1…+42.1 °C). It is **not** a single constant offset.
- A/B temperature difference has a strong temperature dependence (mean signed/abs by aligned mean temperature):

| Mean-temperature bin | n | Signed mean | Signed median | Abs mean | Abs p90 |
|---|---:|---:|---:|---:|---:|
| <200 °C | 161,147 | −0.01 | +0.16 | **1.85** | 5.61 |
| 200–250 °C | 87,462 | +0.44 | +5.34 | 7.40 | 9.31 |
| 250–300 °C | 176,610 | +0.31 | −0.24 | 4.37 | 9.28 |
| 300–350 °C | 192,130 | −0.27 | −0.64 | 9.23 | 16.63 |
| ≥350 °C | 143,170 | **−16.94** | **−21.36** | **19.82** | **31.40** |

- Pearson correlation between signed temperature difference and aligned mean temperature: **−0.407** (T0), **−0.362** (T1), **−0.385** (mean). The negative correlation is driven by the high-temperature region, where A reads ~17–21 °C colder; below 350 °C mean signed differences are near zero, with large spread.
- **Phase:** labeled-match observations are nearly balanced (purge 252,404; analyte 252,407; air 252,310). Abs mean: purge **7.64 °C**, air **8.65 °C**, analyte **8.72 °C**; signed means purge −3.66, air −2.89, analyte −2.84. Phase effects are much smaller than the temperature-region effect.
- **Class:** abs mean **8.21–8.46 °C**, signed means −3.09…−3.20 °C; no class is an outlier. Class does not explain the temperature pattern.
- **Label status:** labeled_match 757,121 (mean abs 8.34 °C); **label_mismatch only 23 observations** (mean abs 9.04 °C; signed −5.88 °C; separated, not included in phase groups); unlabeled/ambiguous 3,375 (mean abs 4.86 °C; signed −3.91 °C; early/unlabeled record sections; separated).
- **Ambiguity groups:** unambiguous 617,033 (abs mean 8.353 °C; signed −3.172 °C; p90 21.32); ambiguous 143,486 (abs mean 8.186 °C; signed −2.975 °C; p90 20.33). The two groups have very similar temperature-difference distributions; ambiguity does **not** create an obvious temperature bias, but ambiguous matches are less safe for inference.
- **Stability groups:** stable 393 pairs/720,722 obs (unambiguous 84.2%; mean abs 8.333 °C); moderate 7 pairs/12,637 obs (46.2%; mean abs 8.292 °C); unstable 15 pairs/27,160 obs (13.4%; mean abs 8.019 °C). Temperature-difference magnitudes are similar across groups; instability primarily degrades **matching confidence**, not the observed temperature difference.
- **Representative pairs:** high-exact-overlap pairs (`A4 231845`, `A1 232839`, `A5 231529`) are 100% unambiguous, mean abs temp diff ≈8.0 °C; zero-exact-overlap pairs (`A1 124921`, `A1 130510`, `A1 131149`) have unambiguous fractions 1.3%, 0%, 0.2% and mean abs diffs 8.2–8.4 °C; unstable pairs (`A1 131149`, `A1 191232`, `A1 141137`) have unambiguous fractions 0.2%, 0%, 7.0% and mean abs diffs 5.4–8.4 °C. Exact timestamp overlap is a property of clock phase, not the temperature offset.

## 4. Scientific interpretation

- **How different are temperatures at matched moments?** On average A is ~3.1 °C colder than B (mean signed), but the difference is highly variable: absolute mean 8.3 °C, absolute median 6.9 °C, absolute p90 21.1 °C; T0 and T1 are similar (abs means 8.67 / 8.28 °C). In the ≥350 °C band, A is ~17 °C colder on average (abs mean 19.8 °C); below 350 °C the mean signed difference is near zero with broad spread.
- **Is there a stable A/B temperature offset?** There is a **systematic negative mean** and a **strong temperature-dependent offset**, not a single constant offset. Phase and class effects are small; temperature region explains much more. A clock-alignment correction does **not** correct these temperatures.
- **Is it large enough to affect resistance representation?** The absolute differences (mean 8.3 °C, p90 21.1 °C, ≥350 °C band ~19.8 °C) are large relative to typical chip-temperature variation and can plausibly affect temperature-dependent resistance/compensation; however, this audit did not train a model or quantify downstream effect. Treat this as a **material physical offset requiring separate control**, not as a proven causal effect on transfer.
- **Stable vs unstable pairs?** Temperature-difference magnitudes are similar (8.33 / 8.29 / 8.02 °C), while unambiguous fractions drop sharply (84.2% / 46.2% / 13.4%). The instability is a **timing/ambiguity** issue, not a different temperature-offset regime.
- **As research features?** Paired temperature differences are potentially useful **research-only** auxiliary information when restricted to the unambiguous/stable subset and stratified by temperature region; they should not be used as exact-Q14 evidence, should not replace sensor-specific temperature inputs, and should not be introduced into production or training without a separate controlled experiment. Clock offset and temperature offset are distinct: temporal alignment only selects the moments; it does not adjust T0/T1 values.

## 5. Answers to the six required questions

1. **How different are the two sensors' temperatures at matched temporal points?** Mean absolute difference **8.3 °C** (median 6.9 °C, p90 21.1 °C); mean signed A−B **−3.1 °C** (median −0.27 °C); T0/T1 similar. The ≥350 °C band dominates the mean offset (A ≈17 °C colder; abs mean 19.8 °C).
2. **Is there a stable A/B temperature offset?** A systematic negative mean exists, but it is **not a single stable constant**: it varies strongly with temperature (near zero below 350 °C; strongly negative at ≥350 °C) and has broad scatter; phase/class differences are small. It is a physical sensor/heater difference, separate from clock offset.
3. **Does it depend on temperature, phase, or class?** **Temperature: strongly** (bins/correlation −0.39 to −0.41). **Phase: weakly** (abs mean 7.6–8.7 °C; air/analyte slightly larger than purge). **Class: essentially not** (abs means 8.21–8.46 °C). Label mismatches are rare (23 observations) and separated.
4. **Are differences large enough to influence resistance representation?** Plausibly yes: mean abs 8.3 °C and p90 21.1 °C, with ~20 °C in the high-temperature region, are material relative to temperature-dependent resistance; downstream magnitude was **not** tested (no model training allowed), so no causal claim.
5. **Do stable and unstable pairs differ?** Temperature-difference distributions are similar (mean abs 8.33 vs 8.02 °C), but unambiguous fractions differ drastically (stable 84.2%, moderate 46.2%, unstable 13.4%). Instability is a matching-confidence problem, not a different temperature-difference regime.
6. **Is there a basis for using paired temperature differences as research-only features?** **Yes, conditionally:** for unambiguous (617k, 81.1%) and stable (393 pairs/720k) observations, with temperature-region stratification and explicit ambiguity gating; not for production, not as exact-Q14 matches, and not without a separate controlled transfer experiment. The 18.9% ambiguous matches and 75 pairs with <50% unambiguous observations must not be silently included.

## 6. GO / WARN / FAIL

- **Verdict: WARN.** A majority (81.1%) of matched observations is mutually confirmed and locally unambiguous; paired temperatures are available for 760,519 aligned observations with 0 missing temperatures; the temperature difference is consistent across unambiguous/ambiguous and stable/unstable groups. However, 18.9% of matches are ambiguous, 75 pairs have <50% unambiguous matches, 15 pairs are unstable, 1,640 points are unmatched, sensitivity at 20–40 ms drops coverage substantially, and Q14 exact timestamp identity remains unmet.
- **Research-only use:** Yes, on the unambiguous/stable subset with gating and temperature stratification; no production timestamp correction or temperature correction; no training run; no cache/ADC/Stage 2A/2B/2C/P1–P5/M12/M13 change.
- **Limitations:** local-cadence relative ambiguity rule is an explicit research definition, not a production threshold; greedy one-to-one matching is cadence-bounded; peak/high-temperature region drives the mean offset; no downstream model/transfer evaluation; UserLabel mismatch/unlabeled counts are small but separated; clock alignment cannot resolve physical temperature differences.

## 7. Artifacts and checks

```
artifacts/adc_policy_audit_fast_20261222_run01/paired_temperature_audit/
  paired_temperature_summary.json
  ambiguity_summary.json
  checks.json
  inputs_hashes.json
  aligned_timestamp_records.csv            # 760,519 matched observations; all fields/margins/temperatures
  pair_level_alignment_summary.csv
  temperature_differences_by_group.csv
  sensitivity_coverage.csv
  stable_moderate_unstable_comparison.csv
  label_mismatch_examples.csv
  representative/representative_pairs.csv
```

- Run: `py_compile` OK; final run completed in 121.5 s; 415/415 pairs, 830 raw files; 760,519 matched observations; zero missing temperatures; label status: 757,121 labeled_match, 23 label_mismatch, 3,375 unlabeled_or_ambiguous. First failed attempt preserved as `paired_temperature_audit_failed1/`; no results masked.
- Checks: one-to-one and monotonic by construction; no rounding/shift/interpolation; raw files not modified; Stage 2A/2B/2C artifacts not modified; production not modified; no model training; no NumPy/SciPy/sklearn in the Stage 2D compute path.
- Input hashes cover manifest, Stage 2A pair summary, Stage 2B per-pair, Stage 2C summary/per-pair, Stage 2A/2B/2C scripts, Q14 clarification.
- **Production unchanged; no training; no raw timestamp/temperature correction.**
