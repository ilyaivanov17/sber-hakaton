# Residual organizer questions — draft only, after transcript reconciliation

**Prepared:** 2026-12-27  
**Status:** DO NOT SEND YET. This is a residual list after reconciling the two meeting fragments supplied on 27.12.2026. The owner indicated that more transcripts may follow. Reconcile all remaining recordings before sending a final follow-up.

This document intentionally does **not** repeat answers already received. The master status index is `docs/ORGANIZER_QUESTION_STATUS_INDEX_1-115_2026-12-27.md`; full transcript reconciliation is `docs/ORGANIZER_TRANSCRIPT_RECONCILIATION_2026-12-27.md`.

## Already answered — do not re-ask

- Q1: `air` is the seventh class.
- Q3: Target measurements are synchronized with Source training measurements.
- Q13: semantic phase order is `purge → analyte → air`; `Cycle=1` is historical.
- Q14: Pack pairings and synchronized timestamps are confirmed.
- Q19/Q45: full target batch is supplied; Packs are supplied separately; independent per-file inference is operationally preferred.
- Q23/Q31: ADC-censored values are missing; R11/R12 missingness relates to ADC limit.
- Q25/Q47: small cross-Pack discrepancy calibration is allowed in principle; same-Pack calibration pairs are supplied separately; cross-Pack success is a practical bonus.
- Q27: post-Air differences may be due to residual analyte/carryover.
- Q30: one common preprocessing/model architecture across Packs.
- Q33: UserLabel is expected, but temperature is recommended for phase separation.
- Q38/Q44: BME is optional, weak/unreliable, all-zero means unavailable; system must work without it.
- Q39: experiment identity or equivalent metadata will identify the sensor type.
- Q40: service/gas-replacement zones, ~300 °C hold and transitions are forbidden in target model/demo; use only informative V-shaped sweeps.
- Q41/Q42: official test is expected on a held-out portion of the provided Packs, with all seven classes; new-chip testing is a separate practical check.
- Q46/Q48/Q49/Q51: per-Pack/per-scenario plus aggregate reporting; ~100+ test files; include conceptual materials; ~10–30 minutes is a reasonable runtime guide.
- Q52: three possible target input options and their preference ordering have already been described.
- Q58: local analyte suffixes may differ by Pack; common-frequency decimation is allowed.
- Q59: an additional paired set was only promised as a plan, not confirmed delivered.

## Residual critical questions

### 1. Chemical identity and physical chip crosswalk — Q58/Q75/Q104

Please provide the promised authoritative table:
- Pack × local label (`air`, `Analyte_1…Analyte_6`) → actual chemical identity.
- Experiment ID (exp150, exp151, exp161, exp165, exp167, exp168, exp171, exp172) → physical chip/sensor identifier and A/B side.
- Whether the two physical chips are the same across all Packs, and whether local analyte labels are consistent between the two experiments inside a Pack.

We will continue to keep class labels Pack-local until this is supplied.

### 2. Q40 implementation boundaries — Q60/Q61/Q76/Q91

Q40 itself is answered. Please clarify only the details not resolved by the meeting:
- **Q61:** exact accepted bounds for the informative V-sweep (peak/trough, cooling/heating spans, endpoint agreement and order); specifically whether valid, non-ADC-censored positions below 200 °C may be used, and the lower bound if allowed.
- **Q60:** whether the service-zone prohibition applies to every modality, including BME688_H/T/P and timestamp-derived features, or only MOX channels. Our conservative choice is to exclude all modalities from prohibited service intervals.
- **Q76:** mapping of technical p1/p2/p3 aliases to the already confirmed semantic UserLabel order `purge/analyte/air`.
- **Q91:** whether `Chip_T0_C/Chip_T1_C` are measured temperatures or commanded setpoints.

### 3. Official scoring and data split — Q11/Q15/Q35/Q43/Q55/Q56/Q57/Q63/Q66/Q68/Q71/Q81/Q103/Q111

Please provide a single written evaluation contract:
- exact BA₁/BA₂ definitions, Pack/direction weights and a worked numerical example;
- Source train and Source held-out membership, Target calibration membership and scored Target evaluation membership;
- which target-information mode is officially scored: Pack-only strict zero-shot, unlabelled Target adaptation, labelled few-shot, synchronized-pair calibration; whether several tracks are scored separately;
- exact calibration budget (files/pairs, class coverage, selection procedure), and whether calibration files are removed from the BA denominator;
- whether full-batch unlabelled statistics over the actual scored Target files are permitted;
- whether unlabelled Source-1 files from the held-out Target interval can be used.

We understand the qualitative preference hierarchy and the three possible input options already described; the missing information is the official scored mode and its exact isolation/denominator rules.

### 4. Additional synchronized dataset — Q59/Q73/Q110

Please confirm whether the set was actually delivered and, if so:
- Pack/experiment/chip IDs, class coverage and number of pairs;
- overlap with the original chips and acquisition sessions;
- whether it is independent by chip, session or both;
- whether it is one-time self-check only or may be used for training, calibration or candidate selection.

Until the provenance and permitted use are explicit, do not use it to fit transforms, tune models or select a candidate.

## Other unanswered items in the shared register

Q62, Q64–Q66, Q69–Q70, Q72, Q77, Q79–Q80, Q82, Q86–Q90, Q92–Q100, Q101–Q102, Q105–Q108, Q110–Q115 contain additional interface, hardware, sampling and reporting questions. See the master status index. Do not assume every row is owned by this project; send only questions confirmed to affect our submission.

**No new experiment, Target access, training, inference, calibration, transform fitting or preprocessing/cache change is authorized by this draft.**
