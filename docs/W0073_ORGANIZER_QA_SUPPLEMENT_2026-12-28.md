# W0073 — organizer clarification on Q38/Q40 and target calibration modes

**Date received:** 28.12.2026  
**Source:** user-supplied organizer Q&A table dated 25.12.2026; the owner later clarified that the questions in that table were asked by other participating teams.  
**Status:** secondary cross-team organizer evidence. General measurement-semantics answers are useful technical guidance; team-specific interface, chip, split, sampling-performance, and evaluation-set details must not be attributed to this project. See W0081 for the provenance and applicability boundary. Documentation only; no data processing or experiment authorized.

## Q38 / Q40 — service zones, BME and full V-sweep

- The service-zone exclusion applies to **all modalities**, not only MOX. BME688_H and any other channel recorded during service/gas-replacement/transition zones must also be excluded from model features.
- Each segment is approximately 61 s. The first approximately 20 s contain a service subcycle (390→295 °C, 300 °C hold, 300→390 °C). The informative V-shaped sweep occupies approximately seconds 20–60; the organizer's rule is temperature-profile based, not a fixed-time crop.
- Define the V-sweep from the temperature peak immediately preceding the minimum (peak varies approximately 363–392 °C by Pack), through the minimum (approximately 173 °C), and through heating to the next peak.
- The full available temperature range inside the valid V-sweep is eligible, including points below 200 °C. Do not truncate the V-sweep at 200 °C or at the approximate 175 °C setpoint.
- ADC-censored MOX readings remain missing/censored values, not physical measurements. Their presence does not justify deleting the entire temperature interval; retain the sample/temperature position and apply the channel's existing missingness mask.
- The primary feature may use the analyte V-sweep minus the mean of the two air-segment V-sweeps from the same file. All three segments' V-sweeps are allowed for transfer-model construction. Service zones from all three segments remain excluded.

## Target option (1) — unlabeled target Pack calibration and streaming inference

- The Pack is delivered as a batch, but the intended data flow is to reserve a subset of measurements for calibration.
- All remaining measurements must be interpretable one at a time, as if files arrive sequentially.
- This does not authorize using future evaluation files jointly to estimate batch statistics. Exact calibration subset size/selection and official score treatment remain open unless separately specified.

## Target option (2) — few labeled target examples

- The other team was told it could choose several synchronized measurements from the provided Pack for labeled target calibration.
- Those selected calibration measurements were stated to be excluded from BA calculation.
- The exact maximum count and selection constraints were not stated in this answer. Do not assume these are our official scoring details without our own confirmation.

## Target option (3) — labeled synchronized pairs

- The other team was told that Source and Target training files have synchronized counterparts identifiable by matching start time.
- Five synchronized measurements were described as a very good calibration amount, preferably concentrated on one or two analytes rather than spread across five analytes.
- This is a cross-team answer and does not override W0075's one-Pack official input boundary for our project.

## Applicability

1. Treat service-zone exclusion, temperature-extrema V-sweep boundaries, full valid V-sweep support, channel-level ADC masking and permission to use V-sweeps from all three semantic segments as general organizer measurement guidance.
2. Do not import the other team's physical experiment-to-chip map, exact file naming, 10/20 Hz performance observation, arbitrary holdout choice, seven-class holdout guarantee, or extra 13-class Pack into our project manifests or evaluation assumptions.
3. W0075 remains the controlling project-specific statement for the official evaluation input: one Pack, with no cross-Pack pair table in the official path unless separately authorized in writing.
4. The Q40 executable mask and its validation remain separate engineering/evidence gates. This note does not close W0036 or W0045.

## Safety boundary

No real-data preprocessing, feature building, training, calibration, inference, Source OOF, Target evaluation or metric computation was performed. W0036/W0045 remain OPEN.
