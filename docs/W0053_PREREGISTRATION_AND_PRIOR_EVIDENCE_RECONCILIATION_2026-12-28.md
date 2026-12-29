# W0053 — preregistration and prior-evidence reconciliation (2026-12-28)

**Type:** read-only documentation/provenance audit.  
**Worktree:** `sber-hakaton-w0047`; branch `research/w0050-shared-organizer-qa-provenance-20261228`.  
**Scope:** W0041/W0043/W0045/W0047 design documents and EXP-025/026/027/028 preregistration/aggregate reports. No raw data, cache tensors, sample-level predictions or labels opened.

## 1. Executive result

**W0052 is a consolidation of an existing candidate design, not a newly selected model idea.** The phase-aware residual candidate was already selected in W0041 and refined in W0043/W0045. W0047 implemented an isolated synthetic-only prototype. W0052 now consolidates the protocol and decision gates.

The first W0052 draft contained a weaker/different screening rule (3 of 4 Packs per direction plus group-bootstrap CI). This conflicted with the earlier W0043 draft thresholds. W0052 was amended to retain the W0043 proposal:
- equal-weight mean cross-sensor Source OOF BACC gain at least +0.03 absolute;
- improvement in at least 6 of 8 Pack × direction contexts;
- no Pack × direction loss worse than −0.03 BACC;
- no new Pack-local class zero-recall collapse and no material air-recall degradation;
- paired date-fold directional consistency and all cohort/mask/provenance checks pass.

These remain **draft project thresholds**, not organizer requirements, not a completed preregistration and not permission to run.

## 2. Evidence lineage checked

### W0041 / W0043 / W0045 / W0047
- W0041 selected the phase-aware representation: pre-air/purge reference, analyte-minus-purge response and post-air-minus-purge recovery residual.
- W0042 established that existing PT-005 cache stores only compensated features and intersected masks; the three phase views cannot be recovered or inverted from cache.
- W0043 specified a separate raw-Source builder, explicit timestamp-level Q40 eligibility, independent phase masks and matched PT-005 control recomputed from the same raw observations and same eligible timestamps.
- W0043 also recorded the local Pack_3 cohort distinction: 1,025 local paired IDs may be used only as a clearly labelled local diagnostic; never claim it is the organizer-confirmed 1,024-pair core.
- W0045 retained the phase-residual candidate and documented the 20,400 candidate input values versus 7,000 baseline input values (2.896× dense input width). This is static arithmetic, not measured runtime.
- W0047 implemented the phase-residual model/trainer/inference/checkpoint and raw phase builder as an isolated synthetic-only path. The builder remains `Q40_UNVERIFIED`, `q40_validated=false`, `target_feature_eligible=false`.

### EXP-025
- Existing preregistration uses 12 Pack/date outer folds: P1=3, P2=2, P3=4, P4=3.
- Both A→B and B→A directions and three seeds (42,43,44) are evaluated separately: 12 × 2 × 3 = 72 fits.
- Held-out acquisition date is excluded from all fitting/normalization/class weighting/selection within that fold.
- EXP-025 used the frozen PT-005 cache and its own historical feature-eligibility contract. These folds are only a starting point for the phase-aware study; reuse is conditional on exact cohort, pair identity and Q40-eligible support reconciliation. Otherwise a new fold manifest must be locked before outcomes are inspected.
- Actual run-bound cohort provenance differs from an older tracked 2,867-ID preregistration: the actual trained run uses the local 2,868-ID registration. The discrepancy is documented in the EXP-026 aggregate audit and must not be silently erased.

### EXP-026
- The 72-pair comparison reports a strong Source file-side penalty: cross BACC 0.283834 vs same-side 0.487901, delta −0.204068; common-ID comparison delta −0.204003.
- It is a matched cross-vs-same diagnostic, not a candidate-vs-control model comparison and not an independent Target estimate.
- 12 of 72 run pairs have different TEST sets because of side-specific feature readiness. W0052's candidate/control comparison must enforce exact same eligible IDs/masks per fold; do not treat EXP-026's existing matrices as proof that this is already satisfied for the new raw builder.

### EXP-027
- It is a paired Source feature-shift diagnostic, not model training or candidate evaluation.
- It uses 2,863 common-ready pairs, 12 acquisition-date groups, R1/R2, and a primary historical grid region >=200 °C because Q61 was unresolved in that protocol.
- Its 3-of-4 Pack criterion and 78/112 repeatable-cell result belong to the descriptive shift hypothesis. They must not be transplanted as the phase-residual model GO rule.
- The later active MOX answer record has no universal 200 °C lower cutoff. W0052 therefore correctly requires a Q40-approved event mask and measured support rather than blindly inheriting EXP-027's >=200 °C analysis region.

### EXP-028
- It is a read-only aggregate error decomposition of prior EXP-025/026/027 outputs.
- The registered outputs include 72 run-level metric rows and 504 Pack-local class rows, plus date/direction summaries and confusion-destination tables.
- It did not train a new model and does not supply candidate-vs-control evidence. Its error patterns are motivation/context only.

## 3. Required corrections carried into W0052

W0052 now explicitly states:
- a new, separately versioned raw-Source builder is required; the PT-005 cache cannot be inverted;
- PT-005 control must be recomputed from the exact same raw observations and Q40-eligible timestamps as the candidate;
- Pack_3 local 1,025-ID cohort is not the official 1,024-pair roster;
- EXP-025's 12 date folds are a starting point only and must be reconciled to the final Q40 cohort before reuse;
- paired date folds, not rows/grid points/seed predictions, are the uncertainty unit;
- equal epochs do not guarantee equal compute; a measured, approved per-fit compute cap is required;
- W0043's +0.03 / 6-of-8 / −0.03 draft thresholds supersede the weaker initial W0052 wording.

## 4. Remaining preregistration gaps

W0052 is still **not executable and not fully preregistered**:
1. No real, independently reviewed Q40 positive/negative event annotation package exists in the inspected project record.
2. The W0047 builder is not target-feature eligible and is not connected to a validated Q40 event mask.
3. The exact final Q40-eligible cohort, raw-file hashes, fold assignment and per-variant mask parity manifest do not exist.
4. Official Pack_3 1,024-pair membership is unresolved; local 1,025 is only a local diagnostic cohort.
5. The candidate/control per-fit compute cap and measured builder/fit/RAM/checkpoint budget are not established. The 2.896× input-width ratio is not a runtime measurement.
6. Official BA1/BA2 and scored information regime remain unresolved; no organizer-authorized independent Target evaluation cohort/interface is established.
7. Exact uncertainty estimator and the small-date-count limitations must be frozen before execution.

No amount of editing the preregistration can substitute for Q40 truth, independent evaluation authorization or measured resource evidence.

## 5. W0036 disposition

- Documentation/provenance review: permitted and completed.
- Decision question/mechanism: drafted in W0041/W0043/W0052.
- Evidence novelty: reviewed against EXP-025–028; no duplicate descriptive run is justified.
- Protocol eligibility: BLOCKED by Q40 and scoring/evaluation regime.
- Validation path: DRAFT only; final cohort/folds/masks are not locked.
- GO/NO-GO: DRAFT only; W0043 thresholds retained, not formally frozen.
- Resource budget: BLOCKED pending authorized measurement.
- Independent Target evaluation: BLOCKED pending organizer authorization and genuinely independent cohort.

**W0036 remains active.** No code, tests, synthetic expansion, raw data, cache, labels, annotations, checkpoints, predictions, Source OOF, training, inference, calibration, Target access, BACC computation or experiment was performed in W0053.

## 6. Next single action

Perform a read-only static contract audit of the existing W0047 phase-residual modules against W0052/W0043: input shape, mask semantics, Source-only normalization/training, per-file inference, checkpoint identity, and the explicit Q40-unverified fail-closed status. Do not execute code or tests and do not load data.
