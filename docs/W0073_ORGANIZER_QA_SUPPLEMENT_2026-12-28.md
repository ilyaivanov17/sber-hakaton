# W0073 — organizer clarification on Q38/Q40 and target calibration modes

**Date received:** 28.12.2026  
**Source:** user-supplied organizer Q&A table dated 25.12.2026.  
**Status:** organizer answers incorporated as authoritative project protocol clarification. Documentation update only; no data processing or experiment authorized.

## Q38 / Q40 — service zones, BME and full V-sweep

- The service-zone exclusion applies to **all modalities**, not only MOX. BME688_H and any other channel recorded during service/gas-replacement/transition zones must also be excluded from model features.
- Each segment is approximately 61 s. The first approximately 20 s contain a service subcycle (390→295 °C, 300 °C hold, 300→390 °C). The informative V-shaped sweep occupies approximately seconds 20–60; the organizer's rule is temperature-profile based, not a fixed-time crop.
- Define the V-sweep from the temperature peak immediately preceding the minimum (peak varies approximately 363–392 °C by Pack), through the minimum (approximately 173 °C), and through heating to the next peak.
- The full available temperature range inside the valid V-sweep is eligible, including points below 200 °C. Do not truncate the V-sweep at 200 °C or at the approximate 175 °C setpoint.
- ADC-censored MOX readings remain missing/censored values, not physical measurements. Their presence does not justify deleting the entire temperature interval; retain the sample/temperature position and apply the channel's existing missingness mask. This preserves the distinction between temperature-domain eligibility and channel-value validity.
- The primary feature may use the analyte V-sweep minus the mean of the two air-segment V-sweeps from the same file. All three segments' V-sweeps are allowed for transfer-model construction. Service zones from all three segments remain excluded.

## Target option (1) — unlabeled target Pack calibration and streaming inference

- The Pack is delivered as a batch, but the intended data flow is to reserve a subset of measurements for calibration.
- All remaining measurements must be interpretable one at a time, as if files arrive sequentially.
- This supports a calibration-roster / inference-roster partition. It does **not** authorize using future evaluation files jointly to estimate batch statistics. Exact calibration subset size/selection and official score treatment remain open unless separately specified.

## Target option (2) — few labeled target examples

- The team may choose several synchronized measurements from the provided Pack for labeled target calibration.
- Those selected calibration measurements are excluded from BA calculation.
- The exact maximum count and selection constraints were not stated in this answer.

## Target option (3) — labeled synchronized pairs

- Source and target training files have synchronized counterparts identifiable by matching start time.
- Five synchronized measurements are described as a very good calibration amount.
- Prefer concentrating the five pairs on one or two analytes rather than spreading them across five analytes.
- These selected calibration measurements are excluded from BA under the preceding clarification for labeled target examples; confirm exact official scoring details if the competition specifies a different regime.

## Consequences / unresolved items

1. Q40 service-zone semantics are now explicit across MOX and BME. The V-sweep boundary rule is temperature extrema: preceding peak → minimum → next peak. No fixed 20 s crop should replace this rule.
2. Q40 executable mask and validation across Packs/sensor sides remain a separate engineering/evidence gate. W0036/W0045 are not waived.
3. Keep the three target-information regimes separate. Option (1) must support a frozen calibration subset followed by independent per-file inference; options (2)/(3) must record calibration IDs and exclude them from BA.
4. Official scoring aggregation, exact calibration caps and physical experiment-ID-to-chip mapping remain unresolved.
5. No real-data preprocessing, feature building, training, calibration, inference, Source OOF or Target evaluation was performed as part of W0073.

