# Stage 2A Pack_2 raw ADC/temperature audit — analytic addendum

**Run:** completed successfully after the earlier KeyboardInterrupt; new controlled run with pair-level checkpoints (no valid `.partial` existed before the run).
**Primary report produced by the audit:** `reports/adc_policy_stage2a_pack2_raw_adc_temperature_audit_20261222.md`
**This addendum:** answers the eight required analytic questions and records the policy decision. It does not alter the audit script's generated report or the final output directory.
**Final output:** `artifacts/adc_policy_audit_fast_20261222_run01/raw_adc_temperature_audit_v1/`
**Retained checkpoints/progress:** `artifacts/adc_policy_audit_fast_20261222_run01/raw_adc_temperature_audit_v1.partial/`
**Execution log:** `reports/adc_policy_stage2a_pack2_raw_adc_temperature_audit_20261222_resume02.log` (stderr 0 bytes)
**Previous interrupted log:** `reports/adc_policy_stage2a_pack2_raw_adc_temperature_audit_20261222.log` — preserved unchanged.

## Run and integrity status

- Exit code: **0**; audit status: **PASS**; 415/415 pairs; 830/830 raw files; 415 checkpoints; elapsed **235.2 s**; `resumed_from_checkpoints=false` (new checkpoint session, not a resumed old process).
- Fingerprint: `5dac6e2014e0f1a1c45d423a7963b8e50f659413574d6e3e2360f2180a5a3bc4`; manifest fingerprint equals summary fingerprint; 415 unique sample IDs; 830 unique raw files; 14,110 channel rows (830 × 17); 415 pair rows; 112 phase rows; progress log ends with `complete`; no read/normalization errors; no staging leftovers.
- Output counts: file rows 830; pair classes air 67, A1 52, A2 72, A3 55, A4 61, A5 46, A6 62 (sum 415). No sample exclusions in this audit; cohort is the 415 Pack_2 cache pairs.
- The audit is raw/read-only; no cache, production preprocessing, ADC config, or model was changed.

## 1. Share of ADC values above 10,400,000 Ω by sensor/channel/phase

**Active channels** are R1, R2, R11, R12. R3–R10 and R13–R17 are 100% missing in Pack_2 (zero valid, zero above-max). Rates below are `above_max / numeric_groups` (missing included in denominator), with `above_max / observed_nonmissing` in parentheses.

| Sensor | Channel | Numeric groups | Valid | Missing | Above max | Above/numeric | Above/observed | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | R1 | 761,391 | 576,833 | 183,585 | 973 | 0.128% | 0.168% | 24.11% |
| A | R2 | 761,391 | 595,515 | 155,558 | 10,318 | 1.355% | 1.703% | 20.43% |
| A | R11 | 761,391 | 423,568 | 243,981 | 93,842 | 12.325% | 18.137% | 32.04% |
| A | R12 | 761,391 | 307,187 | 279,217 | 174,987 | 22.983% | 36.291% | 36.67% |
| B | R1 | 761,287 | 596,285 | 95,544 | 69,458 | 9.124% | 10.433% | 12.55% |
| B | R2 | 761,287 | 588,085 | 89,144 | 84,058 | 11.042% | 12.506% | 11.71% |
| B | R11 | 761,287 | 108,336 | 530,965 | 121,986 | 16.024% | **52.963%** | 69.75% |
| B | R12 | 761,287 | 112,252 | 538,138 | 110,897 | 14.567% | **49.696%** | 70.69% |

- **Active-channel totals:** A: 280,120 above / 3,045,564 numeric = **9.20%** (12.83% of observed non-missing); B: 386,399 / 3,045,148 = **12.69%** (21.57% of observed). Missing: A 28.31%, B 41.17%.
- **Phase (R1/R2 only; the audit's phase summary is R1/R2):** B air R1/R2 **10.50%/12.34%**, purge 8.89%/11.04%, analyte 8.10%/9.89%. A is flat: R1 0.12–0.14%, R2 1.33–1.41%. B air is the highest phase; the analyte phase is lower; phase contrast is much smaller than sensor/channel contrast. Unlabeled/ambiguous groups have 0 above-max.
- Other channels' phase breakdown was not part of the audit's R1/R2 phase aggregate; all 17 channels were audited overall.

## 2. Distribution of valid / above-max / below-min

- **Below-min = 0 and invalid = 0** in every channel/sensor. All non-valid observations are missing or above-max.
- **R1/R2:** A above-max 0.128%/1.355%; B 9.124%/11.042%; A missing ~24%/20%, B missing ~12.6%/11.7%.
- **R11/R12:** A above-max 12.3%/23.0%, missing 32.0%/36.7%; B above-max 16.0%/14.6%, missing 69.8%/70.7%; among observed B R11/R12, about half are above-max.
- Distributions are heavily right-censored at 10.4 MΩ; above-max values can be far above the limit (maximum observed 26.0 MΩ; above-max medians: A R1/R2 10.93/11.12 MΩ, B R1/R2 18.20/18.90 MΩ, A R11/R12 14.78/12.65 MΩ, B R11/R12 17.15/16.73 MΩ; exact quantiles are in `raw_channel_summary.csv` and `audit_summary.json`). Clipping to 10.4 MΩ materially compresses the upper tail; `exclude_points` would turn these into missing values.
- R3–R10 and R13–R17 are entirely missing; zero valid, zero above-max.

## 3. ADC distributions by class

Class differences are modest relative to sensor/channel differences; no class has a unique ADC regime. R1/R2 above-max rates by class:

| Class | A R1 | A R2 | B R1 | B R2 | A R11 | A R12 | B R11 | B R12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| air | 0.14 | 1.46 | 9.57 | 11.52 | 18.5 | 35.9 | 53.0 | 50.0 |
| A1 | 0.18 | 1.31 | 9.50 | 11.33 | 18.8 | 36.7 | 52.8 | 49.6 |
| A2 | 0.10 | 1.32 | 8.33 | 10.12 | 18.9 | 36.9 | 53.4 | 49.9 |
| A3 | 0.09 | 1.44 | 9.28 | 11.52 | 17.3 | 36.3 | 54.9 | 51.5 |
| A4 | 0.16 | 1.41 | 9.13 | 11.03 | 16.6 | 34.0 | 54.1 | 50.7 |
| A5 | 0.17 | 1.42 | 8.54 | 10.19 | 17.3 | 35.6 | 53.3 | 50.3 |
| A6 | 0.08 | 1.13 | 9.55 | 11.57 | 19.3 | 38.6 | 49.8 | 46.6 |

Rates above are percentages; class range is e.g. B R1 8.33–9.57%, B R2 10.12–11.57%. Class ordering is weak and not consistent across channels/sensors; class alone does not explain the saturation structure. Class support in the audit: air 67, A1 52, A2 72, A3 55, A4 61, A5 46, A6 62.

## 4. Systematic sensor A vs B difference

- **Yes, strongly systematic.** B has much higher above-max rates on R1 (9.12% vs 0.128%) and R2 (11.04% vs 1.355%); A has higher above-max rates on R11/R12 (12.3%/23.0% vs B 16.0%/14.6%, but B's R11/R12 are ~70% missing, so among observed B R11/R12 ~50% are above-max).
- **Missingness is also sensor-specific:** A R1/R2 missing 24.1%/20.4% vs B 12.6%/11.7%; A R11/R12 missing 32–37% vs B 70–71%. B's R1/R2 have more observed points but a much larger saturated fraction; B's R11/R12 are mostly missing.
- **Valid resistance levels:** A R1 median 1.656 MΩ, B R1 1.171 MΩ; A R2 1.400 MΩ, B R2 1.314 MΩ. B's high-resistance tail is much heavier.
- Matched-timestamp temperature comparison (below) also shows A/B are not temperature-identical. Sensor differences are multi-factor: saturation/range, missingness and channel availability, not a single artifact.

## 5. Temperature sources actually used

- For **both sensors, all 415 files**, the selected temperature source is **`mean_chip_t0_t1`** (mean of `Chip_T0_C` and `Chip_T1_C` in the normalization pipeline). File counts: A `{"mean_chip_t0_t1": 415}`, B `{"mean_chip_t0_t1": 415}`.
- Available chip-temperature columns in the raw CSVs: `Chip_T0_C|Chip_T1_C|Chip_T(R1)|Chip_T(R2)`. The audit's `T_mean` vs chip comparison had n=0: no `T_mean` column was available/populated for comparison; `T_analit`, `T_outside`, `BME688_T`, etc. are not used by the current normalization temperature source.
- Numeric temperature values inspected: A 761,391 groups; B 761,287 groups. A: min 173.21, p50 299.08, p90 357.58, max 395.59 °C. B: min 173.24, p50 298.59, p90 374.08, max 395.76 °C.
- Per-file mean temperature: A mean 278.51 °C (p50 278.58; range 276.18–280.93); B mean 281.64 °C (p50 281.58; range 281.18–282.88).
- Per-file temperature ceiling (median max): A 367.9 °C (range 352.9–395.6), B 393.4 °C (range 391.0–395.8); B reaches and stays near the upper ceiling more consistently.

## 6. A/B temperature agreement at matched timestamps

- Matched timestamp values: **22,537**; pairs with at least one matched timestamp: **117/415 (28.2%)**; 298 pairs have no matched timestamps.
- Signed A−B at matched timestamps: mean **−3.67 °C**, p50 −0.35, p10 −22.74, p90 +9.64, range −56.14…+20.19.
- Absolute A−B: mean **8.53 °C**, p50 7.07, p90 **22.74 °C**, max 56.14 °C.
- Per-pair mean-temperature difference (all 415 pairs): mean −3.13 °C, p10/p50/p90 −3.7/−3.0/−2.8 °C.
- Conclusion: temperatures are **not** equivalent between A and B; the matched subset has large absolute disagreement even where timestamps align. Pair-level temperature comparisons in the audit are computed only on matched timestamps (not interpolated/filled); the 28.2% coverage limits inference on the other 298 pairs.

## 7. Association of problematic ADC values with temperature range, phase, channel, class

- **Channel/sensor is the dominant association:** above-max concentration is in A R11/R12 (up to 23% of numeric groups; 36% of observed R12) and B R1/R2 (9–11% numeric; 10–12.5% observed) and B R11/R12 (~50% of observed). Inactive channels have 0 above-max and 100% missing.
- **Phase:** modest effect. B air has the highest R1/R2 above-max rates (10.5%/12.3%), analyte the lowest (8.1%/9.9%), purge in between; A is nearly flat. Not a phase-driven phenomenon comparable to channel/sensor effects.
- **Class:** weak/mixed; e.g. B R1 8.33–9.57%, B R2 10.12–11.57%; air/A6 slightly elevated on some channels, A5 slightly lower; no class-specific saturation regime. Class differences do not explain the sensor/channel patterns.
- **Temperature:** file-level mean-temperature correlations with above-max rate are weak for R1 (A r=.087, B r=.134), weak positive for B R2 (r=.16), and moderate negative for A R2 (r=−.409). Mean-temperature quartiles show B R2 rates 8.6–12.1% without a monotonic trend; A R2 decreases from 1.89% to 0.98% across file-mean quartiles. B has a much higher per-file temperature ceiling (median 393.4 vs A 367.9 °C), so the B saturation is co-located with a different temperature regime, but file-level mean temperature does not explain the above-max rates. The audit does not retain per-observation temperature for above-max rows; these are ecological file-level associations, not causal evidence.
- **Bottom line:** problematic ADC values are primarily a **channel/sensor saturation/availability** phenomenon, secondarily phase-related; class and mean-temperature effects are weak. Temperature and sensor/channel are confounded; causality is not established.

## 8. Sufficiency of evidence for ADC policy choice (Stage 2A)

**No sufficient evidence to choose one ADC policy over the other; no policy switch.**

Raw audit evidence:
- Above-max values are substantial and concentrated in B R1/R2 and in R11/R12; clipping at 10.4 MΩ compresses a heavy tail (observed values up to ~26 MΩ), while `exclude_points` converts them to missing and reduces support. There is no raw-level ground truth for whether clipped high values are informative or distorted.
- `below_adc_min` is zero and invalid is zero; the decision is specifically about how to treat above-max values.

Existing Stage 2A downstream transfer evidence (already completed; not rerun here):
- 48 transfer runs (Pack_2 and Pack_4, A→B/B→A, MLP/CNN, 3 seeds, clip vs exclude_points, same cohorts and paired seeds). Mean delta `exclude_points − clip` across 8 context/model pairs: **−0.45 percentage points**.
- Pack_2 A→B: CNN **−3.72 pp**, MLP **+0.88 pp**; Pack_2 B→A: CNN **+0.15 pp**, MLP 0.0; Pack_4 A→B: CNN −0.74 pp, MLP −0.20 pp; Pack_4 B→A: CNN 0.0, MLP +0.06 pp. No consistent improvement; the largest effect is a Pack_2 A→B CNN degradation under exclude_points.
- Support/cost: exclude_points removes all above-max observations; the raw audit shows how large that loss is for B R1/R2 and for R11/R12; retaining more samples under clip is **not** by itself evidence of better signal quality.
- Downstream evidence does not establish a quality win for either policy; the two policies trade censoring vs missingness differently by sensor/channel. **Both raw and downstream evidence are insufficient for a production policy change.**

## Decision

- **Stage 2A raw audit:** **PASS/COMPLETE** — full cohort 415 pairs / 830 files / 415 checkpoints, fingerprint consistent, all required outputs present.
- **ADC policy selection:** **NO-GO** — insufficient evidence to choose between `clip` and `exclude_points`; production policy remains **`clip` unchanged**.
- **Further Stage 2A:** **NO-GO for additional ADC policy sweeps/production change** as currently scoped. Further work would require a new, decision-relevant hypothesis (e.g., sensor-B saturation-aware signal-quality analysis with matched support/temperature controls), not simply more samples retained or another policy rerun.
- **Code:** no changes made to `scripts/audit_pack2_raw_adc_temperature.py`, `src/`, `csv_reader.py`, ADC configs, or caches. Only new run artifacts/logs and this addendum were created; the prior interrupted log and all P1–P5/M12 artifacts remain untouched.
