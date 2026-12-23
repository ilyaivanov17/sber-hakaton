# P3 — Joint Sweep Selection & Acquisition-State Audit

**Date:** 22.12.2026
**Repo:** `C:\Users\User\Desktop\гит хакатон\sber-hakaton-git`
**Branch / HEAD:** `exp014-domain-shift` / `45a76d2712d475ab8249d7e0d8b1f876c7c4efe9`
**Status:** read-only research audit, `COMPLETE`; production preprocessing, `src/`, configs, caches, models and manifests not changed; no commit/push.
**Script:** [scripts/audit_p3_joint_sweep_acquisition.py](../scripts/audit_p3_joint_sweep_acquisition.py) — PyTorch + standard library, no NumPy/SciPy/sklearn.
**Artifacts:** `artifacts/p3_joint_sweep_acquisition_audit_20261222/`; earlier attempts preserved as `..._failed1/` and `..._run1/`.
**Protocol:** source-only fixed date folds; no target labels/features for fitting or selection; no acquisition/control fields in any classifier; no neural training; strict zero-shot context unchanged.

## Decisions

- **Track A: GO — conditional, research-only fallback branch.** Joint selection of **real** candidate sweeps (same segmentation, same phase/cycle/direction rules) restores full two-direction support for **152/155 no-support sensor records and 146/149 pairs (97.99%)**, without extrapolation. The current longest-sweep selection is confirmed as the source of the Pack_4 support loss. A **separate fallback branch** (old 485 pairs keep current features; only previously unsupported records use joint sweeps) preserves the old cohort exactly. A unified retrain using joint features **does degrade** the old cohort slightly (old A .293→.284; mean .338→.334) and is **not** recommended. Recovered quality is near baseline overall (.333 fallback vs .338 old), strong for B (.464) but weak for A (.202); therefore **production change: NO-GO**; next step is a bounded fallback validation, not a production switch.
- **Track B: NO-GO.** Acquisition-state fields are present and usable diagnostically, but no consistent class-specific acquisition state explains A5 date drift; BME688_H lower on bad A5 dates is a **date-level** effect also seen in other classes, with inconsistent within-date A5-vs-other differences. Pack_4 A/B support asymmetry is explained by sweep selection (Track A), not by measured acquisition-state differences; A−B differences are small/heterogeneous. Acquisition fields remain diagnostic only.

**Answer to the 0.80 question:** there is a new **coverage/support** source (146 Pack_4 pairs), but no new discriminative signal and no evidence of improved mean BACC or 0.80. Recovered A quality is weak; old 485 unchanged under fallback; 0.80 remains unsupported.

---

## Track A — Joint sweep selection

### A1. What production does

- `segment_timestamp_groups` fixes phase/cycle blocks using `UserLabel`, timestamp gap cutoff and one Cycle; no change was made to phase, timestamp, cycle or direction rules.
- `_build_segment` computes mean temperature per group and calls `find_longest_directional_sweep` **independently** for cooling and heating, threshold 0.2 °C, tie policy earliest/latest. Only the longest run per phase/direction is retained in `PhaseSegment`.
- Candidate runs are, however, deterministically recoverable from the same segment temperatures using the **same** qualifying condition (`delta > 0.2` for heating / `< −0.2` for cooling), without introducing a new segmentation rule. All real runs are contiguous runs of qualifying adjacent deltas, using the same sample indexing as production.

Candidate constraints (predeclared, not label/target tuned):

- **Primary:** min 30 groups, temperature span ≥ 20 °C, R1/R2 accepted fraction ≥ 0.90; one sweep per phase; cooling/heating never mixed; Cycle kept fixed.
- Selection: maximize common grid support (intersection of real phase temperature intervals), then total groups, then total span; top interval candidates verified by building the real phase curves and measuring exact common **R1/R2** support. No class labels, target scores or acquisition state were used.
- **Strict sensitivity:** min 50 groups, span ≥ 30 °C, validity ≥ 0.95 (technical recoverability only; no classifier evaluated).

### A2. Candidate recovery

| Metric | Result |
|---|---:|
| Candidate-sweep rows enumerated | 3,564 |
| Candidate rows selected by joint rule | 921 (3 phases × 2 directions × 152 sensors) |
| Failures (no joint candidate both directions) | 3 B records: `Pack_4__Analyte_1__20261020_222822`, `Pack_4__Analyte_4__20261019_221400`, `Pack_4__air__20261020_011152` |
| Recovered sensors, strict both directions | **152/155** (A 137/137, B 15/18) |
| Recovered pairs | **146/149 (97.99%)** |
| Common R1/R2 support (median) | cooling **18** grid points; heating **27** |
| Selected sweep length | mean **80.1** groups vs baseline 92.4 |
| Selected sweep span | mean **68.1 °C** vs baseline 75.1 |
| Strict-profile sensitivity (50 groups / 30 °C / 0.95) | 137 records evaluated; 127 both directions; 136 any direction |

- The selected joint sweeps are shorter than the longest baseline sweeps, as expected, but remain physical sweeps under the predeclared constraints (minimum 30 groups / 20 °C / 90% valid R1/R2); they are not a handful of points or interpolated/synthetic sections.
- Pair coverage: 146 of 149 no-support pairs now have both sensors with a full two-direction support. The 3 remaining B records are genuine candidate failures under the constraints.
- The joint candidate selection is fixed before any OOF; no target data were used.

### A3. Source-only OOF (Pack_4, fixed date folds, M10 255 features, LDA; diagnostic)

| Candidate | Cohort | n | Mean BACC | A2 | A5 | A6 |
|---|---|---:|---:|---:|---:|---:|
| Old fixed | old 485/485 | 970 | **.3382** | .196 | .269 | .544 |
| Unified expanded train | old under expanded | 970 | .3339 | .143 | .308 | .563 |
| Unified expanded train | expanded all | 1122 | .3334 | .138 | .297 | .548 |
| Unified expanded train | recovered only | 152 | .3178 | .292 | .243 | .538 |
| **Fallback: old-only train** | **recovered only** | 152 | **.3331** | .542 | .243 | .500 |

Per sensor:

| Sensor | Old fixed BACC | Old under unified expanded | Recovered under old-only train | Recovered unified |
|---|---:|---:|---:|---:|
| A | .2927 | .2843 | .2020 (n=137) | — |
| B | .3837 | .3834 | .4643 (n=15) | — |

- **Old 485 are preserved exactly by the fallback branch** (old predictions unchanged).
- A **unified retrain** with recovered records slightly degrades old A (.293→.284) and old mean (.338→.334); the old 485 are not safe under a unified retrain. This is why the GO is for a **separate fallback branch**, not for replacing the current features.
- Recovered quality: fallback overall .333 vs old .338, B .464, **A only .202**; unified recovered-only .318; A recovered is weak. Coverage increase alone is not counted as success; the A weakness is the main blocker to production use.
- Full per-class/support rows: `pack4_support/evaluation/joint_sweep_oof.csv`; summary: `joint_sweep_oof_summary.csv`.

### A4. Answers to Track A questions

1. **Could 149 no-support exclusions have been avoided without violating physical meaning?** **Yes, for 146/149 pairs** (152/155 sensor records) using real candidate sweeps with the same segmentation/phases/cycle/direction and predeclared minimum length/span/validity constraints; no extrapolation or synthetic values. 3 B records remain unrecovered.
2. **Is longest sweep selection the source of the loss?** **Yes.** It selects one run independently per phase/direction; many real alternative runs exist (median 3–4 candidates per phase/direction in the smoke; 3,564 candidates total). Joint selection recovers common R1/R2 support where the longest-run baseline has zero; exact common support median 18 cooling / 27 heating points.
3. **Is recovered quality acceptable?** Mixed: overall fallback .333 vs old .338, B strong (.464), A weak (.202). Old cohort is unchanged only under the fallback branch; unified retrain degrades old A. Therefore **GO for a separate fallback validation, NO-GO for production/unified replacement**.
4. **Physical validity of chosen sweeps?** Real runs only; same threshold and direction; constraints min 30 groups, span ≥20 °C, R1/R2 accepted ≥90%; selected means 80 groups / 68 °C (vs baseline 92 / 75); no cycle/direction mixing; no labels used.
5. **Coverage/support:** 146 pairs recovered strict both directions; 152 sensors; median common support 18/27; 3 B failures. No old cohort changes under fallback.
6. **Production preprocessing change?** **No.** Production untouched; next is a bounded, independent fallback validation, not a production switch.

---

## Track B — Acquisition-state audit

### B1. Fields actually present

Raw CSVs contain 59 columns. Diagnostic acquisition/control fields include `Valve 0..3`, `Pump`, `MFC_set`, `MFC_state`, `UV_LED`, `Chip_function_set`, `Chip_temp_set`, `Chip_grad_set`, `Chip_heater_state`, `Chip_T(R1)`, `Chip_T(R2)`, `Chip_T0_C`, `Chip_T1_C`, `Chip_heater_power`, `P_analit/T_analit/h_analit`, `P_outside/T_outside/h_outside`, `BME688_T/P/H`, `Output_interval_ms`, `Profile_*`, `Current_segment_length_ms`, timestamps. Schema is in `acquisition/acquisition_schema.json`; sample-level features in `a5_date_state_samples.csv` and `pack4_ab_state_samples.csv`. No acquisition/control field entered any classifier.

Data used: 490 raw files read — A5/A2/A6/air samples across dates (up to 2 per Pack/sensor/date/class) and both sensors of all 149 no-support pairs.

### B2. A5 date instability

Bad dates were taken from P2 A5 recall < 0.30 (`bad_a5_dates`): P1 A/B 2026-10-08; P2 A/B 2026-10-13; P3 A 2026-10-16; P4 A 2026-10-19/21; P4 B 2026-10-19/20/21. P3 B had no date below the .30 cut-off and was left as control.

- **BME688_H** (ambient humidity) is lower on bad A5 dates in **6/6** Pack/sensor contexts (A5 mean standardized −18.2 air phase, −16.7 analyte, −15.7 purge; range −58.8 to −0.07). But the same direction appears in A2, A6 and air (sign not consistent in all due date mix: e.g., P3 A 10-16 has slightly higher bad-date humidity), and **within-date A5 vs non-A5** differences are small/inconsistent (BME688_H mean standardized −0.87, range −3.15 to +1.19; no consistent sign). This is a date-level ambient-condition confound, not an A5-specific acquisition state.
- Other top date contrasts are unstable/artifacts of tiny variance: BME688_P standardized differences huge but sign-inconsistent; MFC_state, Chip temperatures, heater power show mixed signs across dates/classes. `a5_date_bad_vs_good_contrasts.csv` and `a5_date_feature_consistency.csv`.
- **A5 classification instability is not explained by a single reproducible class-specific acquisition state.** Ambient humidity/date conditions are a documented confound; no acquisition-based correction was attempted.

### B3. Pack_4 A/B asymmetry

- Paired A−B acquisition state over 149 no-support pairs: mean differences are small/heterogeneous: Chip_T(R2) +0.75 °C, Chip_T0 −0.78 °C, BME688_H −1.54 to −1.67 (phase-dependent), MFC_state −5.35, BME688_T small; large standardized values in the CSV are mostly due to very small per-pair variance and should not be over-read. `pack4_ab_state_top_differences.csv`.
- A vs B support asymmetry (A 137 vs B 18) is not explained by heater/MFC/valve/cadence differences; Track A shows the asymmetry is produced by **sensor-specific sweep selection/temperature sub-range trajectories** (A selected supports wider but analyte–air gaps larger; B fewer no-support records but 3 unrecovered cases).
- No causal claim; acquisition fields diagnostic only.

### B4. Answers to Track B questions

1. **Does acquisition state explain A5 date drift?** **No** — BME688_H shows a date-level difference, but not a class-specific consistent A5 state; within-date A5 vs others is inconsistent; other fields are unstable.
2. **Does it explain A/B asymmetry?** **No** — support asymmetry follows sweep selection; acquisition differences are small/heterogeneous.
3. **Track B decision:** **NO-GO** for an acquisition-state hypothesis as the driver of A5 drift or Pack_4 asymmetry. BME688_H/date conditions are documented as a confound; fields are sufficient (not BLOCKED), no classifier use.

---

## Final answers

1. **Can 149 no-support exclusions be avoided without violating physical meaning?** Yes, **146/149 pairs (152/155 sensors)** using joint selection of real candidate sweeps under predeclared constraints; 3 B records remain. Old 485 unchanged if fallback branch is used.
2. **Is longest sweep selection the source of data loss?** **Yes** — it is the confirmed cause of empty triple temperature support; real alternative sweeps exist and restore support.
3. **Does acquisition state explain A5 date drift?** **No** — BME688_H is a date-level humidity confound, not a consistent class-specific A5 state; no reproducible acquisition-state mechanism.
4. **Does it explain A/B asymmetry?** **No** — asymmetry is from sweep selection/temperature trajectories; acquisition differences are small/heterogeneous.
5. **Is there a new source of information for improving strict zero-shot?** A new source of **Pack_4 sample support/coverage** (146 pairs) exists; **no new discriminative feature/channel signal** and no evidence of mean BACC improvement toward 0.80. Unified retrain degrades old A; fallback preserves old; recovered A is weak.
6. **Is there justification for the next classifier experiment?** **Yes, one bounded research experiment:** independent validation of the **fallback joint-sweep branch** on held-out source dates/Pack with the old 485 fixed and separate A/B reporting; no production change; no raw-sequence/architecture sweep; stop if A recovered quality remains weak or old cohort cannot be kept intact.

## Checks / provenance

- `py_compile`: passed; execution `COMPLETE`; runtime 124.6 s; no production files changed; existing P1/P2/M12 artifacts untouched.
- Track A: 8-record bounded smoke before the 155-record pass; same segmentation/threshold/cycle/direction; candidate rows with start/stop, length, span, R1/R2 validity, timestamps, baseline vs joint; no labels/target used; fixed existing date folds; old fixed/old-under/expanded/fallback metrics reported separately.
- Track B: 490 raw files read for acquisition metadata only; 59-column schema verified; A5 bad dates from P2 existing OOF; no acquisition field used in any classifier; no causal claim.
- Full per-context/per-class files: `pack4_support/evaluation/joint_sweep_oof.csv`, `pack4_support/candidates/joint_candidate_sweeps.csv`, `pack4_support/recovery/*`, `acquisition/*`.
