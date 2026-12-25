# EXP-024 — paired V-cycle preprocessing (PT-005) preregistration

**Status:** preregistered preprocessing research protocol; implementation and Source pilot may proceed under this protocol. No model training or Target inference is authorized by this protocol.  
**Date:** 2026-12-25  
**Supersedes:** none. PT-004 remains the historical baseline.  
**Related evidence:** `docs/AUDIT_Q58_Q40_2026-12-25.md` §§6–7; `docs/RESEARCH_WORKLOG.md` W0021–W0023.

## 1. Objective

Replace the PT-004 rule that independently selects the longest monotonic cooling and heating subsequences inside each UserLabel phase block. The independent rule can select service fragments or different parts of different thermal cycles.

PT-005 will select the two legs of the **same complete V-shaped cycle** inside each already-labelled phase block, using:
- the last high-temperature peak region before the phase's global temperature minimum;
- the first high-temperature peak region after that minimum;
- the shared minimum as the junction between cooling and heating.

The feature tensor contract remains `X[36,100]` and `M_feature[2,17,100]`. The existing interpolation, compensation, resistance handling and channel mask logic are retained unless a separately preregistered change is later required.

## 2. Data and label policy

- Initial validation uses the four available Pack datasets and only the SourceTrainPlan cohorts produced by the existing M13 source-selection policy, including its date exclusions.
- Target files, Target labels and Target predictions are prohibited in this experiment.
- `UserLabel` remains the phase-boundary source (`purge → analyte → air`); temperature is used to locate the thermal cycle **inside** a phase. Do not infer the chemical phase from temperature alone.
- Class labels remain Pack-scoped (`Pack::run_type`). PT-005 does not merge `Analyte_i` suffixes across Pack because Q58 confirms that equal suffixes may represent different chemical substances.
- No training is performed. Results are preprocessing coverage and diagnostics only.

## 3. Frozen PT-005 selector

For each continuous labelled phase block:
1. Compute the mean of the available temperature channels per Timestamp group, matching the current normalizer's temperature semantics.
2. Apply a 500 ms rolling median **for boundary detection only**. Never replace raw temperature or resistance values with the smoothed signal in the feature builder.
3. Find the global minimum of the smoothed temperature trace.
4. Within the indices before the minimum, find contiguous high-temperature runs where smoothed temperature is at least 340 °C; choose the **last** such run.
5. Within the indices after the minimum, find contiguous high-temperature runs at or above 340 °C; choose the **first** such run.
6. In each selected high run, take the last sample within 0.5 °C of that run's maximum as the turning boundary. This preserves a possible short high-temperature plateau but excludes earlier service excursions.
7. Set cooling bounds from the pre-minimum peak to the minimum and heating bounds from the minimum to the post-minimum peak. Both bounds share exactly the same minimum sample.
8. Keep original unsmoothed Timestamp groups inside the chosen contiguous bounds. Existing PT-004 filter/interpolation/compensation code then builds the features.

If the selector cannot identify an unambiguous pair or any quality gate fails, the phase is rejected and the whole measurement is marked not feature-ready. It is not silently repaired or filled.

## 4. Source-derived quality gates

These are conservative **engineering diagnostics derived from the observed Source distributions**, not numeric requirements supplied by the organizer.

| Gate | PT-005 value | Rationale |
|---|---:|---|
| Rolling median window | 500 ms | Smooths point noise while retaining the broad ~38–40 s cycle |
| High-run threshold | ≥340 °C | Source high peaks observed at roughly 360–395 °C |
| High-run minimum duration | ≥2.0 s | Rejects short spikes; observed main high regions are several seconds |
| Trough temperature | 160–200 °C | Observed main minima cluster tightly around 173–174 °C |
| Minimum cooling and heating leg amplitude | ≥160 °C each | Lower than observed main-cycle spans, but rejects local service subcycles |
| Maximum difference between endpoint peaks | ≤15 °C | Source endpoints are normally closely matched |
| Minimum complete-cycle duration | ≥25 s | Broadly below observed ~37–40 s cycles, rejects short fragments |
| Trough position within selected cycle | 0.30–0.70 | Allows broad asymmetry but rejects edge minima |
| Service-band diagnostic | longest contiguous run in 295–305 °C ≤2.5 s | Distinguishes normal crossing from an extended hold; a hold inside the selected cycle causes rejection |

The 295–305 °C criterion is applied to the **longest contiguous run**, not the total time spent in the band across both legs. A normal V-cycle crosses this band twice; deleting all samples near 300 °C would be physically incorrect.

## 5. Sampling-rate policy

Source timestamp diagnostics show a median cadence of approximately:
- Pack_1: 100 ms (~10 Hz)
- Pack_2: 100 ms (~10 Hz)
- Pack_3: 100 ms (~10 Hz)
- Pack_4: 50 ms (~20 Hz)

PT-005 therefore overrides the PT-004 fixed 40 Hz temperature-filter rate with 10/10/10/20 Hz respectively, keeping the 1 Hz cutoff in physical units. No resampling or decimation is done in PT-005 v1; the interpolation remains temperature-grid based. The resolved per-Pack filter rate is part of the PT-005 fingerprint. This is a declared local reconstruction choice, not a claim that the organizer's private filter uses the same implementation.

## 6. Pack-specific labels and model boundary

PT-005 only changes feature extraction. It retains the original per-Pack local labels and does not create a shared chemical ontology. Any later classifier must either use separate Pack-specific output heads/models or obtain independent chemical mapping evidence; that modelling decision is outside EXP-024.

## 7. Validation plan and stop rules

### 7.1 Unit tests
- A service pre-cycle with a long ~300 °C hold followed by a full high→low→high V-cycle must select only the latter.
- Cooling and heating bounds must share exactly one trough sample and be time ordered.
- A long 295–305 °C dwell inside the selected V must reject the phase.
- A short local temperature loop, insufficient leg amplitude, edge trough, mismatched endpoints, short duration, missing high run, non-finite temperature and non-increasing timestamps must fail closed.
- The legacy PT-004 builder must remain unchanged in output for existing test fixtures.

### 7.2 Source pilot
- First test a fixed, deterministic set spanning all four Packs, both sensor sides and all three phases.
- Compare PT-004 and PT-005 statuses, cycle bounds, phase failures, interpolation coverage, feature finiteness, and mask invariants.
- If the selector has unexplained attrition or selects the service plateau, stop and revise this protocol before full cache generation.
- After pilot success, a full Source-only cohort validation may be run. Record exact coverage and failure reasons by Pack/sensor/phase.

### 7.3 Explicit prohibitions
- No Target access, Target inference, Target-label inspection, or model training.
- No M0/P8/production change.
- No mutation of PT-004 code paths/configs/cache or M18/M22 historical artefacts.
- No amendment to M23 preregistration.
- No pooling of same-suffix analytes across Pack.

## 8. Go/no-go criteria for a PT-005 Source cache

A PT-005 cache may be generated only after:
1. unit tests pass;
2. deterministic Source pilot confirms full paired cycles and correct service-band exclusion;
3. every selected phase passes all frozen quality gates;
4. output feature shapes/masks satisfy the existing feature contract;
5. the cache identity is distinct from PT-004 and includes the selector specification, per-Pack cadence and base preprocessing fingerprint.

Passing preprocessing validation does not establish contest performance or organizer compliance by itself. Physical phase mapping remains unconfirmed because the user cannot obtain further organizer clarification; all such conclusions must be described as source-data-derived reconstruction.

## 9. Amendment 2026-12-25 ? measured native cadence for filtering

The full Source cadence audit found that Pack_1 and Pack_2 use a 100 ms
median interval in all scanned files, while Pack_4 uses 50 ms. Pack_3 is
almost entirely 100 ms, but the paired Source measurement
"Pack_3__Analyte_4__20261019_184001" has 50 ms median cadence on both A and B
for all three UserLabel phases. Other Pack_3 A-side air-phase records contain
only isolated 50 ms intervals among roughly 600 intervals; their phase median
remains 100 ms. Evidence is retained in
"reports/pt005_source_pilot_20261225/pack3_phase_cadence_audit_v2.json".

A single fixed Pack_3 filter rate would therefore be wrong for either the
large 10 Hz cohort or this 20 Hz pair. PT-005 v2 now derives the effective
Butterworth sample rate independently for each labelled phase as 1000 divided
by the median positive Timestamp delta in milliseconds. The nominal
Pack-specific values remain in config as reference/default metadata only.
No resampling or decimation is performed; the original Timestamp groups and
native sampling cadence are preserved. The measured-rate policy is included
in the PT-005 fingerprint and the config identity is versioned to v2.

The V-cycle selection thresholds and algorithm above are unchanged. This
amendment does not resolve the organizer's open question about how UserLabel
phase boundaries map to the physical thermocycle, and it does not establish
official Q40 compliance. PT-004/M0/P8, existing caches, training runs, and
Target evaluation remain unchanged. The full Source feature-build audit must
verify the new per-phase filter policy before any PT-005 cache is considered.

 
## 10. Full Source validation of PT-005 v2 — 2026-12-25

The v2 cadence amendment in §9 has now been exercised across the full M13 SourceTrainPlan cohort. This section records measured results; it does not change the frozen selector thresholds or claim official organizer parity.

### Selector-only pass

- 2,868 Source IDs × A/B = 5,736 CSV files.
- Elapsed: 1,231.2 s (20:31.2).
- 17,202 accepted UserLabel phase segments; 11 rejected phase blocks; zero audit exceptions.
- All accepted phase diagnostics remained within these observed ranges: start peak 349.081–395.624 °C; trough 172.863–174.201 °C; end peak 346.328–396.855 °C; cooling span 175.024–221.726 °C; heating span 172.330–223.155 °C; endpoint mismatch 0–13.759 °C; cycle duration 35.499–39.914 s; trough fraction 0.413–0.583; maximum contiguous 295–305 °C dwell 0.4–0.703 s.
- 11 phase rejections: Pack_2 A had four endpoint-peak mismatch failures; Pack_4 A had seven analyte/air failures due to trough-at-phase-edge or missing high-temperature run.
- Source reports: `reports/pt005_source_pilot_20261225/full_source_selector_audit.json` and `full_source_selector_compact.json`.

The selected cooling and heating legs share a single detected trough sample in each phase block. The 295–305 °C rule rejects an extended contiguous dwell; it does not delete all normal crossings through 300 °C. These thresholds remain source-derived engineering diagnostics, not official Q40 thresholds.

### Full feature-build pass

- 5,736 CSV files processed; elapsed 3,303.0 s (55:03.0).
- 5,731 feature-ready / classification-eligible / finite outputs with valid masks; 5 rejected; no audit exceptions; no `no_feature_support` outputs.
- All successful tensors [36,100], masks [2,17,100].
- Pack readiness: Pack_1 1,586/1,586; Pack_2 826/830; Pack_3 2,050/2,050; Pack_4 1,269/1,270.
- Four Pack_2 A endpoint mismatches; one Pack_4 A Analyte_6 record failed because of analyte/air trough-at-edge or missing high-temperature run.
- Pack_3 has 1,025 SourcePlan IDs while prior organizer confirmation states paired core 1,024; reconcile the one extra ID against the pair manifest before claiming paired coverage.
- Feature reports and per-file row manifest are under `reports/pt005_source_pilot_20261225/`.

### Interpretation

The PT-005 v2 selector has materially different evidence from the old PT-004 selector audited in W0023: the accepted PT-005 sweeps cover broad high→low→high cycles and satisfy the current broad source diagnostic, while the old PT-004 Pack_4 selector did not.

This does **not** close Q40 formally. Organizer-defined numeric sweep bounds and the physical mapping of UserLabel phases to thermocycles are still missing. Do not call PT-005 officially compliant or use this result to bypass the Q58 Pack-local chemistry blocker. No target data, target labels, model training, Target inference or production changes were part of these audits.

