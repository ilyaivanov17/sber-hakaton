# Stage 2F — Cross-Pack Thermal Domain Shift Replication (Pack_1–Pack_4)

**Date:** 22.12.2026
**Stage:** P6 research support (strict zero-shot transfer; not production); P7 follow-up domain-shift axis.
**Scope:** all four Packs, all cached paired measurements; read-only raw access; no raw timestamp/temperature changes, no production/ADC/cache/model change, no training, no target-label use for alignment/correction, no commit/push.
**Scripts:** [audit_stage2f_cross_pack_thermal.py](../scripts/audit_stage2f_cross_pack_thermal.py), [combine_stage2f_cross_pack_thermal.py](../scripts/combine_stage2f_cross_pack_thermal.py)
**Artifacts:** `artifacts/adc_policy_audit_fast_20261222_run01/cross_pack_thermal_audit/`
**Run:** per-Pack runs (Pack_2 full run first; P1/P3/P4 in parallel), combined; Pack_2 exactly reproduces Stage 2D/2E (760,519 matched; 617,033 unambiguous; 608,543 primary; 340 sample IDs). Bootstrap seed 20261323, 2000 resamples, cluster by sample_id.

## Verdict: **WARN**

The **absolute** A/B thermal difference is present in every Pack, and **heating vs cooling** is a strong, direction-dependent structure in every Pack. But the **signed residual shift is not consistent across Packs**:

- mean sample-level signed A−B (common-time): **P1 +3.21 °C**, **P2 −3.17 °C**, **P3 −0.11 °C**, **P4 +0.19 °C**;
- ≥350 °C signed: **P1 +15.30**, **P2 −17.27**, **P3 −1.33**, **P4 +1.39 °C**; absolute: **19.66 / 20.09 / 15.08 / 5.39 °C**;
- in every Pack heating and cooling signed differences have **opposite signs**; P1/P3 are heating-positive/cooling-negative, P2/P4 are heating-negative/cooling-positive;
- the Pack_2 negative high-temperature effect is **not replicated in sign**: Pack_1 is its positive mirror; Pack_3/Pack_4 net near zero; Pack_4 has the smallest magnitude and lowest unambiguous coverage.

The result is a **Pack- and direction-dependent thermal dynamics difference**, not a single consistent static A−B offset. It merits a **limited, direction-aware, sensor-role-verified research experiment**, not production correction. Pack_2 is typical in absolute magnitude but **not typical in signed direction**; Pack_4 differs materially (50 ms cadence, 39.5% unambiguous, 190 primary samples, smallest effect).

---

## 1. Cohort, exclusions, and support

| Pack | Manifest pairs | Primary-CV pairs | Cached paired | Used | Excluded paired | Used raw files | Unpaired raw files | Pack raw dir |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pack_1 | 793 | 793 | 793 | **793** | 0 | 1,586 | **269** | 1,855 |
| Pack_2 | 415 | 415 | 415 | **415** | 0 | 830 | 0 | 830 |
| Pack_3 | 1,025 | 1,025 | 1,024 | **1,024** | 1 (no_feature_support) | 2,048 | 0 | 2,050 |
| Pack_4 | 643 | 635 | 485 | **485** | **158** | 970 | 0 | 1,286 |

- Paired comparison uses **cached paired measurements only**: 2,717 pairs / 5,434 raw files. Excluded from paired comparison: 318 paired-manifest raw files (Pack_3 2, Pack_4 316) and 269 unpaired Pack_1 raw files (5,434 used of 6,021 Pack raw CSVs; 19 report CSVs outside Pack dirs are not measurements).
- Pack_3 excluded: `Pack_3__Analyte_4__20261019_184001` (`no_feature_support`).
- Pack_4: 8 non-primary rows, 149 `no_feature_support` pairs, and 150 primary pairs without cached features; 149 are in the ineligible manifest and one (`Pack_4__Analyte_6__20261021_155239`, `coverage_below_threshold`) is absent from both cache and ineligible manifest. 158 paired rows / 316 raw files excluded.
- **Temperature support (native mean temperature):** P1 173.4–384.8 °C; P2 173.3–394.8 °C; P3 173.6–394.7 °C; P4 173.1–393.0 °C. All five bins (<200, 200–250, 250–300, 300–350, ≥350) have support in every Pack; high-temp primary observations: P1 85,795 (411 samples), P2 114,716 (340), P3 169,613 (503), P4 126,014 (190). Bin support is in `temperature_bin_and_phase_support.csv`.

## 2. Pack-specific cadence and alignment

The matching bound was **0.5 × each Pack's measured common median cadence**, not a transferred 50 ms constant; interpolation limit was **1.5 ×** that cadence.

| Pack | Median A/B | Modal A/B | A/B long gaps >150 ms | Bound / interp limit | Matched | Unamb. fraction | Offset med. (ms) | Constant-residual med. (ms) | Primary obs / samples | Common invalid |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pack_1 | 100 / 100 | .873 / .954 | 7,105 / 1,739 | 50 / 150 ms | 1,439,736 | **50.48%** | 1.0 | **24.32** | 422,753 / **411** | 9,791 |
| Pack_2 | 100 / 100 | .957 / .888 | 3 / 0 | 50 / 150 ms | 760,519 | **81.13%** | 5.0 | 1.11 | 608,543 / **340** | 655 |
| Pack_3 | 100 / 100 | .927 / .966 | 0 / 3 | 50 / 150 ms | 1,867,867 | **49.05%** | 1.0 | 1.05 | 883,785 / **503** | 1,245 |
| Pack_4 | **50 / 50** | .900 / .959 | 14 / 3 | **25 / 75 ms** | 1,764,514 | **39.47%** | −2.0 | 0.70 | 659,433 / **190** | 11,560 |

- Cadence is compatible in every Pack, but **Pack_4 is a 50 ms Pack**; its matching bound and interpolation limit are correspondingly 25 / 75 ms. Pack_1 has heavy long-gap/jitter structure (A 7,105 gaps >150 ms; B 1,739) and many count differences (−49…+3); Pack_4 count differences span −18…+25.
- **P1 timing alignment is weak**: 50.5% unambiguous and median pair residual 24.3 ms; its primary is only 411/793 samples. P3 (49.1%) and P4 (39.5%) also have low unambiguous coverage. **Only P2 has majority unambiguous observations (81.1%).** Primary samples: P1 411/793, P2 340/415, P3 503/1,024, P4 190/485.
- Ambiguity rule: mutual nearest + min margin ≥ 0.5 × min(local cadence A,B). Ambiguous observations kept separate, not folded into primary; ambiguity does not reverse Pack signs (P1 amb +3.28/unamb +3.34; P2 −2.97/−3.17; P3 −0.41/−0.36; P4 +0.16/+0.18).
- Common-time: `t_ref=(tA+tB)/2`, piecewise-linear interpolation in a real bracket, no extrapolation, both neighbours valid, interval ≤ Pack limit. Excluded counts: P1 9,791, P2 655, P3 1,245, P4 11,560 (edge/outside/interval-limit; no temperature-tuned shifts).

## 3. Primary temperature comparison (common-time)

**Observation-weighted, primary, all channels** (signed A−B; abs mean; n observations / samples):

| Pack | Channel | n obs | n samples | Native signed | Native abs | Common signed | Common abs |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 | T0 | 422,753 | 411 | +2.590 | 8.409 | +2.590 | 8.410 |
| P1 | T1 | 422,753 | 411 | +3.821 | 8.630 | +3.820 | 8.632 |
| P1 | mean | 422,753 | 411 | **+3.205** | **8.438** | **+3.205** | **8.439** |
| P2 | T0 | 608,543 | 340 | −3.906 | 8.729 | −3.905 | 8.692 |
| P2 | T1 | 608,543 | 340 | −2.440 | 8.336 | −2.438 | 8.300 |
| P2 | mean | 608,543 | 340 | **−3.173** | **8.380** | **−3.171** | **8.342** |
| P3 | T0 | 883,785 | 503 | +0.800 | 11.744 | +0.800 | 11.736 |
| P3 | T1 | 883,785 | 503 | −1.065 | 11.619 | −1.065 | 11.611 |
| P3 | mean | 883,785 | 503 | **−0.133** | **11.524** | **−0.133** | **11.516** |
| P4 | T0 | 659,433 | 190 | −0.153 | 4.690 | −0.154 | 4.688 |
| P4 | T1 | 659,433 | 190 | +0.538 | 4.617 | +0.538 | 4.614 |
| P4 | mean | 659,433 | 190 | **+0.192** | **4.618** | **+0.192** | **4.615** |

- Common-time correction changes observations only marginally in every Pack (e.g. P1 8.438→8.439; P2 8.380→8.342; P3 11.524→11.516; P4 4.618→4.615); the large absolute differences are not timestamp artifacts.
- Signed `mean` differs by channel: P3 T0 +0.80 vs T1 −1.07; P4 T0 −0.15 vs T1 +0.54 — sensor/heater asymmetry within A/B, consistent with a dynamic thermal effect.

### Requested comparison table (sample-level equal weight; CIs from cluster bootstrap)

Each Pack weight = **0.25** in any equal-Pack mean; no observation-weighted pooled score. CIs: 95% percentile, 2000 resamples, cluster by sample_id, seed 20261323.

| Metric | P1 | P2 | P3 | P4 |
|---|---:|---:|---:|---:|
| Primary sample IDs | 411 | 340 | 503 | 190 |
| Aligned observations | 1,439,736 | 760,519 | 1,867,867 | 1,764,514 |
| Unambiguous fraction | 0.5048 | 0.8113 | 0.4905 | 0.3947 |
| Mean sample-level signed A−B (°C) | **+3.205** | **−3.169** | **−0.109** | **+0.194** |
| Mean sample-level absolute A−B (°C) | **8.447** | **8.348** | **11.790** | **4.611** |
| High-temp signed A−B (°C) | **+15.302** | **−17.271** | **−1.330** | **+1.395** |
| High-temp absolute A−B (°C) | **19.658** | **20.090** | **15.076** | **5.389** |
| Heating difference (°C) | **+7.950** | **−8.773** | **+10.906** | **−4.101** |
| Cooling difference (°C) | **−1.681** | **+2.876** | **−12.137** | **+5.010** |
| Equal Pack mean (weight 0.25 each) | | | | |
| sample-level signed / abs | **+0.030 / 8.299** | high-temp signed / abs | **−0.476 / 15.053** | heating / cooling **+1.495 / −1.483** |

**95% bootstrap CIs (mean channel; n sample IDs in parentheses):**

| Pack | Sample signed | Sample abs | High-temp signed | High-temp abs | Heating | Cooling |
|---|---|---|---|---|---|---|
| P1 (411) | +3.205 [3.117, 3.297] | 8.447 [8.368, 8.524] | +15.302 [15.150, 15.468] | 19.658 [19.554, 19.762] | +7.950 [7.880, 8.018] | −1.681 [−1.850, −1.523] |
| P2 (340) | −3.169 [−3.220, −3.117] | 8.348 [8.268, 8.443] | −17.271 [−17.559, −16.997] | 20.090 [19.863, 20.311] | −8.773 [−8.858, −8.697] | +2.876 [2.791, 2.967] |
| P3 (503) | −0.109 [−0.195, −0.023] | 11.790 [10.928, 12.580] | −1.330 [−1.572, −1.079] | 15.076 [14.121, 16.072] | +10.906 [10.050, 11.760] | −12.137 [−12.917, −11.356] |
| P4 (190) | +0.194 [0.171, 0.217] | 4.611 [4.547, 4.673] | +1.395 [1.335, 1.450] | 5.389 [5.306, 5.472] | −4.101 [−4.163, −4.042] | +5.010 [4.944, 5.074] |

- The CIs are narrow within each Pack because bootstrap resamples **sample IDs**; they do not remove Pack-selection, ambiguity, or sensor-role-mapping uncertainty. T0/T1 CIs are in `sample_level_metrics.csv` / `bootstrap_confidence_intervals.csv`.
- The equal-Pack mean demonstrates why pooling is misleading: signed means cancel (+0.03 overall; high-temp −0.48), while absolute high-temp remains 15.05 and heating/cooling means are ±1.5. The underlying Pack-level effects are large and opposite.

## 4. High temperature (≥350 °C)

| Pack | High-temp obs / samples | High-temp native signed / abs | High-temp common signed / abs | Native→common abs change |
|---|---:|---:|---:|---:|
| P1 | 85,795 / 411 | +15.270 / 19.633 | **+15.270 / 19.637** | +0.004 |
| P2 | 114,716 / 340 | −17.223 / 20.055 | **−17.222 / 20.034** | −0.021 |
| P3 | 169,613 / 503 | −1.550 / 14.122 | **−1.550 / 14.108** | −0.014 |
| P4 | 126,014 / 190 | +1.396 / 5.399 | **+1.396 / 5.394** | −0.006 |

- ≥350 °C is **strongly positive in P1, strongly negative in P2, near-zero signed but broad in P3** (signed p10 −29.3, p90 +22.1 °C; abs p90 40.2 °C), and **smaller in P4**. P1/P2 are mirror extrema; P3 has large scatter with cancellation; P4 is the weakest.
- Common-time correction leaves the high-temp effect essentially unchanged.
- Temperature-bin absolute means (mean channel, primary) show no single bin is responsible: P1 high-temp abs 19.6; P2 high-temp 20.1; P3 high-temp 14.1 and 200–250 °C 16.8; P4 max 7.0 (200–250 °C). Full bin support/statistics are in the artifacts.

## 5. Heating/cooling, phase, class, label status

**Heating vs cooling (primary, signed common-time, mean channel):**

| Pack | Heating signed | Cooling signed | ≥350 heating | ≥350 cooling |
|---|---:|---:|---:|---:|
| P1 | **+7.92** | **−1.72** | +23.11 | +8.26 |
| P2 | **−8.77** | **+2.87** | −25.08 | −8.32 |
| P3 | **+10.72** | **−11.79** | +10.74 | −15.72 |
| P4 | **−4.10** | **+5.01** | −3.54 | +7.49 |

- **Heating/cooling sign is opposite within every Pack**; P1/P3 are heating-positive/cooling-negative, P2/P4 are heating-negative/cooling-positive. At ≥350 °C, P1 and P2 remain same-sign for both directions, while P3/P4 flip sign between heating and cooling.
- This is the central physical structure: a **dynamic / directional A−B thermal difference** (sensor heating/cooling response, thermal lag, heater coupling), not a static offset. It is why the overall signed mean can be near zero in P3 (heating +10.7, cooling −11.8) and P4 (+/−5) while absolute differences remain large (11.8 and 4.6 °C).
- **Phase (primary signed):** P1 purge +3.00 / analyte +3.26 / air +3.34; P2 −3.71 / −2.85 / −2.96; P3 +1.47 / −0.12 / −1.76; P4 −0.45 / +0.34 / +0.68. Phase differences are much smaller than direction effects; within each Pack, phase does not remove the pattern.
- **Class (primary signed):** within-Pack ranges are small: P1 +3.08…+3.37; P2 −3.25…−3.09; P3 −0.27…+0.004; P4 +0.14…+0.23 °C. No class drives the thermal difference; class labels were used only descriptively.
- **Label mismatch / unlabeled:** kept out of primary and phase groups. Label-mismatch observations (P1 724, P2 23, P3 13,183, P4 582 common-valid) can be extreme — **P3 mismatch signed −33.90 °C / abs 34.71 °C**; P4 +7.46/7.46; P1 +1.09/8.82; P2 −5.88/9.04. Unlabeled/ambiguous-label observations (P1 4,369, P2 3,015, P3 7,603, P4 5,352) have different distributions (e.g. P3 +0.07/7.69; P4 −2.77/2.91). These are reported separately and not mixed into phase statistics.
- **Ambiguity sensitivity:** ambiguous observations do not reverse the sign (P1 +3.28/8.32 vs unamb +3.34/8.29; P2 −2.97/8.19 vs −3.17/8.36; P3 −0.41/11.47 vs −0.36/11.78; P4 +0.16/4.71 vs +0.18/4.62), but primary remains the unambiguous/label-matched subset.

## 6. Answers to the seven final questions

1. **Is the thermal domain shift reproduced in all four Packs?**
   **Partially.** A large **absolute** A/B temperature difference is present in all four (mean sample-level abs 4.61–11.79 °C; high-temp abs 5.39–20.09 °C) and direction-dependent heating/cooling structure is present in all four. A consistent **signed** offset is **not** reproduced: P1 +3.21 vs P2 −3.17; P3/P4 near zero; high-temp P1 +15.30 vs P2 −17.27, P3/P4 near zero. Pack_2's negative high-temperature result is not general.

2. **Are direction and temperature dependence the same?**
   **No for sign; shared magnitude/temperature structure only partly.** Sign is Pack-dependent and heating/cooling-dependent; P1/P3 vs P2/P4 have opposite heating orientation. Absolute differences increase at ≥350 °C in P1/P2/P3, less in P4; signed high-temp effect is strong only P1/P2 with opposite signs. A/B physical sensor-role mapping across experiments is not organizer-confirmed; the P1/P3 vs P2/P4 pattern may partly reflect swapped sensor roles and must be verified before physical interpretation.

3. **How pronounced is the ≥350 °C difference?**
   **Strong in P1/P2, large-absolute/cancelling in P3, modest in P4:** signed +15.30 (P1), −17.27 (P2), −1.33 (P3), +1.39 °C (P4); absolute 19.66 / 20.09 / 15.08 / 5.39 °C. P1 and P2 are opposite extrema; P3's signed mean hides very broad scatter (abs p90 40.2 °C); P4 is clearly smaller.

4. **Does the effect depend on heating/cooling dynamics?**
   **Yes, strongly.** Within every Pack heating and cooling signed differences are opposite (P1 +7.9/−1.7; P2 −8.8/+2.9; P3 +10.7/−11.8; P4 −4.1/+5.0); at ≥350 °C P1/P2 stay same-sign while P3/P4 flip. The near-zero overall means in P3/P4 are cancellation of large directional effects, not absence of thermal difference. Common-time correction does not remove this.

5. **Is Pack_2 typical or anomalous?**
   **Not typical in signed direction; not anomalous in absolute magnitude.** P2 has the largest negative high-temp signed effect (−17.3) and is the positive mirror of P1 (+15.3); P3/P4 have near-zero signed means; P2 has the best alignment quality (81.1% unambiguous, median residual 1.1 ms), so its direction is not a timing artifact. P1 is the opposite extreme, and P4 is materially different (50 ms cadence, 39.5% unambiguous, 190 primary samples, smallest abs effect).

6. **Are the results sufficient for a controlled temperature-aware transfer experiment?**
   **Yes, but only a limited, direction-aware, sensor-role-verified research experiment — not a static A−B temperature correction and not production.** A single signed offset is not supported; the candidate domain-shift axes are heating/cooling direction, absolute thermal state/rate, and possibly experiment/sensor-role orientation. Sample-level CIs, P1–P4 raw support, and cohort exclusions are documented. Downstream transfer benefit is not tested here.

7. **Which next experiment has the highest scientific value?**
   A **controlled strict-zero-shot, direction-aware thermal dynamics experiment** with: (a) explicit verification of A/B physical sensor/experiment orientation for all four Packs; (b) separate heating/cooling and temperature-regime strata; (c) comparison of direction-aware thermal-history representations vs direction-agnostic ones on A→B and B→A; (d) P1/P2 (high contrast, opposite orientation) versus P3/P4 (low net contrast) as separate contexts; and (e) no target-label use for fitting/correction. P4 should be treated as a low-support/low-magnitude context, not pooled silently. A controlled temperature-aware transfer run is justified only after the sensor-role orientation is resolved.

## 7. GO / WARN / NO-GO, limitations, and artifacts

- **Verdict: WARN.** The effect is present in all Packs and has a robust dynamic structure (large absolute differences; heating/cooling anti-symmetry), but it depends on Pack and thermal regime, the signed direction is not consistent (P1 opposite P2; P3/P4 cancellation), P4 differs substantially, and P1/P3/P4 have low unambiguous coverage. Not GO (no consistent signed residual shift; Pack_2 not representative), not NO-GO (absolute/dynamic thermal difference is reproduced; P2 validation exact; P1 mirror is not noise).
- **Production unchanged:** no raw/timestamp/temperature modification, no automatic temperature correction, no target-label use, no model training, no ADC policy/cache/production/P1–P5/M12/M13 change. Downstream transfer remains untested.
- **Physical limits:** chip temperature is not necessarily the MOX sensing-material temperature; sensor measurement bias, heater thermal dynamics, physical temperature difference, timestamp residual, and dT/dt dependence cannot be fully separated here. The P1/P3 vs P2/P4 orientation difference may be sensor-role mapping, not only physics. Causal claims are not made.
- **Artifacts:** `cross_pack_thermal_summary.json` (verdict WARN, key findings, pack summaries, equal-Pack means, checks, inputs), `cross_pack_comparison_table.csv`, `cohort_and_exclusions.csv`, `per_pack_alignment_summary.csv`, `per_pair_alignment_summary.csv`, `per_sample_thermal_summary.csv`, `observation_level_group_metrics.csv`, `sample_level_metrics.csv`, `bootstrap_confidence_intervals.csv`, `high_temperature_summary.csv`, `temperature_bin_and_phase_support.csv`, `inputs_hashes.json`; per-Pack outputs and large observation-level CSVs local only under `pack_runs/Pack_X/` (~3.5 GB total, not in Git).
- **Checks:** all four Packs processed; Pack_2 exact Stage 2D/2E validation (760,519 / 617,033 / 608,543 / 340); bootstrap 2000/seed 20261323; no extrapolation; Pack-specific cadence bounds; no NumPy/SciPy/sklearn; `git diff --check` clean; no production changes.
- **Next step:** verify A/B sensor/experiment orientation for all Packs; then run the limited direction-aware thermal transfer experiment (P1/P2 vs P3/P4, A→B and B→A separately, strict zero-shot); keep production/P8 untouched until that experiment has a clear positive, replicated result.
