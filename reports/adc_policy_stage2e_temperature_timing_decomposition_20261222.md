# Stage 2E — Decomposition of Physical Temperature Difference and Timestamp-Induced Error (Pack_2)

**Date:** 22.12.2026
**Scope:** research-only decomposition on Stage 2D aligned observations + raw Timestamp/Chip_T0_C/Chip_T1_C; no raw timestamp/temperature change, no production/cache/ADC/Stage 2A–2D/P1–P5/M12/M13 change, no model training, no commit/push.
**Script:** [scripts/audit_stage2e_temperature_timing.py](../scripts/audit_stage2e_temperature_timing.py)
**Artifacts:** `artifacts/adc_policy_audit_fast_20261222_run01/temperature_timing_decomposition/`
**Inputs:** Stage 2D aligned records / pair summary / summary, Stage 2A pair summary, manifest, Q14 clarification, Stage 2A–2D scripts; SHA-256 in `inputs_hashes.json`.

## Decision: **GO (research-only)**

After common-time correction, a **large, stable residual temperature difference remains**. Timestamp offsets explain only a **small** part of the observed A/B difference: primary mean absolute difference changes from **8.380 °C to 8.342 °C** (mean absolute reduction **0.037 °C**, median **0.012 °C**; ~**0.5%** of variance; timing error mean absolute **0.083 °C**, p90 0.222 °C, max 0.930 °C). The **≥350 °C** effect persists: signed A−B **−16.943 → −16.943 °C**, absolute mean **19.820 → 19.805 °C**. Residual is similar across classes/phases and stable/moderate/unstable pairs, and is only weakly related to `delta_t`; it remains strongly temperature-dependent. Therefore the residual is a **stable thermal domain-shift candidate** for the next research-only transfer experiment, **not** a production/temperature correction.

---

## 1. Data and primary sample

- Stage 2D aligned records (`aligned_timestamp_records.csv`) were reused for pair identity, ambiguity flags, stability groups, labels, local cadence, native timestamps and native temperatures.
- Raw CSVs were re-streamed **only** for `Timestamp`, `Chip_T0_C`, `Chip_T1_C` because Stage 2D did not persist the **unmatched neighbouring** sensor observations needed for true local derivatives and common-time interpolation. No Stage 2A/2B/2C/2D audit was rerun; no ADC/cache/model work.
- Native temperatures matched Stage 2D exactly: **max abs mismatch = 0.0 °C**.
- **Primary sample:** unambiguous observation **AND** pair unambiguous fraction ≥ 0.5 **AND** label_status = `labeled_match`. This excludes the 75 predominantly ambiguous pairs (pair unamb <50%) and label mismatch/unlabeled observations from the main physical conclusion.
  - Primary common-valid observations: **608,543**; **340 sample IDs**.
  - All unambiguous common-valid sensitivity: 616,484; ambiguous common-valid: 143,380.
- **Common-time interpolation validity:** 759,864 / 760,519 matched observations valid; **655 excluded** (276 A outside observation range, 375 B outside, 4 A bracket interval >150 ms; 381 sample IDs affected). No extrapolation; no missing temperatures (0 missing); both neighbours valid; bracket interval ≤150 ms.
- Sensitivity: ambiguous observations, stable/moderate/unstable pairs, phase, class, high temperature, label mismatch/unlabeled kept separate. No ambiguous observations were folded into the primary physical conclusion.

## 2. Method

- **Local derivatives:** actual-neighbour central difference in °C/s using consecutive unique raw timestamps (`(T[i+1]−T[i−1])/(t[i+1]−t[i−1])`); one-sided only at sequence edges; separate `dT0/dt`, `dT1/dt`, `dmean/dt`; no constant-cadence assumption.
- **Method A (native):** `T_A(t_A) − T_B(t_B)` on matched timestamps.
- **Method B (common time):** `t_ref=(t_A+t_B)/2`; piecewise-linear interpolation of T0 and T1 for each sensor inside a real bracketing interval; no extrapolation; both adjacent points valid; interval ≤150 ms.
- **Timing effect:** expected timing contribution = `mean(dT_A/dt, dT_B/dt) · (t_A−t_B)/1000` (signed convention A−B; `delta_t_ms = t_A − t_B`). Alignment was **not** selected/tuned by temperature; `t_ref` and derivatives use timestamps only.
- **Regimes:** local-cadence/temperature-rate quantiles: `plateau_slow` = |dmean/dt| ≤ Q1; `transition_fast` ≥ Q3; split by heating/cooling sign. No universal absolute threshold. `delta_t` magnitude bins: 0–10, 10–25, 25–50 ms (no primary observation >50 ms).
- **Decomposition metrics:** absolute reduction = |native diff|−|common diff|; signed change; variance explained `1−Var(common)/Var(native)`; relative residual energy `1−mean(common²)/mean(native²)`; correlations of native/common/timing effect with `delta_t`, `dmean/dt`, expected timing; temperature-region, phase/class/stability and ambiguity sensitivity.

## 3. Primary decomposition (common-time valid, 608,543 observations / 340 pairs)

| Channel | Native signed mean | Native abs mean | Common signed mean | Common abs mean | Abs reduction mean | Abs reduction median | Signed change | Variance explained | Residual energy reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chip_T0_C | −3.906 | 8.729 | −3.905 | **8.692** | **0.037** | 0.012 | −0.0014 | 0.53% | 0.49% |
| Chip_T1_C | −2.440 | 8.336 | −2.438 | **8.300** | **0.036** | 0.009 | −0.0014 | 0.55% | 0.53% |
| mean_chip_t0_t1 | **−3.173** | **8.380** | **−3.171** | **8.342** | **0.037** | 0.012 | −0.0014 | **0.53%** | **0.50%** |

- Mean absolute reduction is **0.037 °C** on an 8.38 °C native absolute difference (~**0.44%**); median **0.012 °C**. Timestamp timing contribution is real but small, not the main source of the observed A/B temperature difference.
- Common-time absolute p90 (mean) remains **21.42 °C**; signed p10/p90 **−21.30 / +10.32 °C**; median −0.256 °C. The broad distribution and near-zero median remain essentially unchanged.
- Timing expected versus actual: expected timing effect mean **−0.0014 °C**, absolute mean **0.083 °C**, p90 **0.222 °C**, max **0.930 °C**; correlation of actual timing effect (`native−common`) with expected timing = **0.988**. The timing model is internally consistent but explains little variance.

## 4. High-temperature range (≥350 °C) and temperature dependence

| Metric (`≥350 °C` subset) | Native | Common-time | Change |
|---|---:|---:|---:|
| mean_chip_t0_t1 signed mean | **−16.943 °C** | **−16.943 °C** | −0.0002 |
| mean_chip_t0_t1 absolute mean | **19.820 °C** | **19.805 °C** | −0.015 |
| Chip_T0_C signed / abs mean | −18.014 / 20.567 | −18.014 / 20.553 | −0.0004 / −0.015 |
| Chip_T1_C signed / abs mean | −15.872 / 19.093 | −15.872 / 19.077 | −0.0001 / −0.016 |

- **The −16.94 °C ≥350 °C effect persists after common-time correction.** It is not a timestamp-offset artifact.
- Common-time signed difference still correlates strongly with local temperature rate: **−0.592** (native −0.595), and with temperature bin (see Phase/class below); this reflects the physical temperature-dependent A/B offset. `delta_t` correlation with common-time difference is only **+0.016** (native +0.016); timing effect correlates mostly with expected timing (0.988), not with the temperature offset itself.
- Method B removes only a small part of the temperature dependence; the residual remains strongly structured by temperature.

## 5. Phase, class, stability, ambiguity, and sensitivity

**Primary groups (common-time valid):**

| Group | n | Native abs mean (°C) | Common abs mean (°C) | Abs reduction (°C) |
|---|---:|---:|---:|---:|
| **primary (mean)** | 608,543 | 8.380 | 8.342 | 0.037 |
| stable pairs | 720,091* | 8.336 | 8.308 | 0.028 |
| moderate pairs | 12,630* | 8.292 | 8.244 | 0.048 |
| unstable pairs | 27,143* | 8.021 | 8.023 | −0.002 |
| purge | 252,402 | 7.635 | 7.609 | 0.026 |
| analyte | 252,406 | 8.720 | 8.690 | 0.031 |
| air | 252,018 | 8.652 | 8.628 | 0.024 |
| all unambiguous | 616,484 | 8.355 | 8.318 | 0.037 |
| ambiguous | 143,380 | 8.188 | 8.205 | **−0.017** |
| label_mismatch | 23 | 9.044 | 9.129 | −0.085 |
| unlabeled_or_ambiguous | 3,015 | 5.268 | 5.253 | 0.014 |

*Stability/primary group counts are shown on their own common-valid samples; stable/moderate/unstable include all label/ambiguity statuses and therefore sum to more than the primary label-matched subset. Stable/moderate/unstable residual magnitudes remain 8.31 / 8.24 / 8.02 °C after common-time correction.

- **Phase:** residual common-time abs means purge **7.61**, analyte **8.69**, air **8.63 °C** — all large; phase differences are small relative to temperature-region effects. Label mismatch 23 and unlabeled 3,015 kept separate; ambiguity does not improve under common-time correction (ambiguous abs mean slightly increases, −0.017).
- **Class:** native abs means 8.21–8.46 °C; common-time residual remains similar across classes (no class-specific temperature regime).
- **Temperature bins (native; common-time change small):** <200 °C abs 1.85; 200–250 7.40; 250–300 4.37; 300–350 9.23; **≥350 19.82 °C**; the high-temperature region is the source of the largest residual.
- **Regimes (primary, quantile-based):**

| Regime | n | Native abs mean | Common abs mean | Abs reduction |
|---|---:|---:|---:|---:|
| plateau_slow | 152,136 | 1.955 | 1.952 | 0.003 |
| intermediate | 304,268 | 10.369 | 10.332 | 0.037 |
| transition_fast_heating | 72,748 | 8.894 | 8.812 | **0.081** |
| transition_fast_cooling | 79,391 | 12.597 | 12.534 | **0.064** |
| high-temp fast heating | 1,004 | 19.775 | 19.659 | **0.116** |
| high-temp fast cooling | 8,376 | 14.901 | 14.895 | 0.006 |

Fast transitions show the largest timing-induced reduction (0.06–0.12 °C), as expected; plateau regions are nearly unchanged; even in high-temperature fast heating, the residual signed difference remains **−19.65 °C** after correction.

**`delta_t` magnitude:** abs reduction 0.016 °C for 0–10 ms (383,382 obs), 0.073 °C for 10–25 ms (225,048), 0.178 °C for 25–50 ms (113). Timing error grows with |delta_t| as expected, but the residual absolute difference remains ~6–8.5 °C and even the largest timing correction is far smaller than the high-temperature physical offset.

## 6. Answers to the six final questions

1. **What part of the A/B temperature difference is explained by timestamp offsets?**
   **A small part.** Primary mean absolute reduction **0.037 °C** (median 0.012 °C) on an 8.38 °C absolute difference; variance explained **0.53%**; residual energy reduction **0.50%**; timing error abs mean **0.083 °C** (p90 0.222; max 0.93). At |delta_t| 25–50 ms the mean reduction reaches 0.178 °C, but only 113 primary observations are in that bin. Timestamp mismatch is not the main cause.

2. **Does a substantial physical temperature difference remain after common-time comparison?**
   **Yes.** Common-time abs mean **8.34 °C** (median 6.88, p90 21.42), signed mean **−3.17 °C**, T0 8.69 °C, T1 8.30 °C; unchanged in broad shape. The physical A/B difference remains substantial.

3. **Does the −16.94 °C ≥350 °C effect persist?**
   **Yes.** Signed mean **−16.943 → −16.943 °C**; abs mean **19.820 → 19.805 °C**; T0/T1 both persist. Common-time correction removes only 0.015 °C in this region. This is not a timestamp artifact.

4. **Is temperature dependent on dT/dt and heating/cooling direction?**
   **Yes, strongly for the residual and modestly for timing.** Native/common difference correlates with local `dmean/dt` at **−0.595 / −0.592**, far stronger than with `delta_t` (+0.016); fast-transition timing reduction is larger (0.06–0.12 °C) than plateau (0.003 °C); signed difference differs by heating vs cooling regime. The dominant structure is the physical temperature-dependent A/B offset; timing contributes a small additional component concentrated in fast transitions and large |delta_t|.

5. **Is the residual stable enough to investigate as a domain-shift source?**
   **Yes — GO for research.** After common-time correction, residual magnitude is similar for stable (8.31), moderate (8.24) and unstable (8.02 °C) pairs, across phases (7.61–8.69 °C), across classes (8.21–8.46 °C), and across ambiguity (unambiguous 8.35, ambiguous 8.20 °C); high-temperature residual persists. It is a robust thermal difference, not an artifact of one unstable subset. Downstream transfer effect remains to be tested separately.

6. **Can temperature features be used in the next transfer experiment?**
   **Yes, as research-only features**, with explicit use of common-time/ambiguity definitions, separate high-temperature behavior, and stable-pair sensitivity; no production temperature correction, no raw modification, no training in this stage. The residual thermal offset is a candidate domain-shift factor; its downstream benefit/harm must be tested in the next controlled study.

## 7. Verdict and limitations

- **GO (research-only):** a stable residual thermal domain shift remains after temporal correction; timing explains ~0.5% of variance, not the effect.
- **Not a production GO:** no timestamp/temperature correction; no training; no cache/ADC/Stage 2A–2D/P1–P5/M12/M13 changes; downstream transfer not tested here.
- **Limitations:** primary sample excludes 75 predominantly ambiguous pairs and label mismatch/unlabeled; sensitivity reported separately; 655 common-time observations excluded (edge/outside/interval >150 ms); piecewise-linear interpolation is research-only; correlations/regression are descriptive, not causal; `delta_t`/`t_ref` derived from timestamps, not temperature; no model.

## 8. Artifacts and checks

```
artifacts/adc_policy_audit_fast_20261222_run01/temperature_timing_decomposition/
  temperature_timing_decomposition_summary.json
  inputs_hashes.json
  common_time_aligned_observations.csv      # all 760,519 matched rows; native/common temps, derivatives, validity, flags
  per_pair_temperature_timing_summary.csv
  temperature_timing_group_summary.csv
  thermal_regime_and_delta_sensitivity.csv
```

- Runtime: **168.9 s**; matched processed **760,519**; common-time valid **759,864**; excluded 655 (276 A outside range, 375 B outside, 4 A bracket >150 ms; 381 pairs affected); primary **608,543** obs / **340** sample IDs; native-vs-Stage2D temperature max mismatch **0.0 °C**.
- Checks: all 415 pairs processed; no raw modification; no Stage 2A/2B/2C/2D artifact change; no production change; no model training; no temperature-based alignment tuning; interpolation only in real bracketing intervals ≤150 ms; no NumPy/SciPy/sklearn in Stage 2E compute path.
- Input hashes: manifest, Stage 2A pair summary, Stage 2D aligned/pair/summary, Stage 2A–2D scripts, Q14 clarification.
- **Production unchanged; original timestamps and temperatures unchanged.**
