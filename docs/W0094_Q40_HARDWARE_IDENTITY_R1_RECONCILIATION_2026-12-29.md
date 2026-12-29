# W0094 — H1/Q40, hardware identity, Pack-local chemistry and R1 reconciliation

**Date:** 2026-12-29  
**Type:** read-only evidence reconciliation  
**Status:** review complete; evidence gaps classified; no real-data work authorized.

## 1. Scope and sources

Reviewed existing project documentation only:
- M43 read-only audit and W0092/W0093 records;
- Q40 target feature eligibility contract;
- W0048 annotation-driven validator and W0049 dual-review governance;
- W0073 organizer clarification as recorded in the active organizer QA register;
- W0075 official evaluation protocol supplement;
- W0051 mentoring clarification;
- W0076 BACC/scoring audit;
- official challenge statement and regulation excerpts already stored in the repository;
- current project working protocol and open organizer clarification register.

No raw CSV, cache tensors, prediction CSV, Target files, labels, or new annotations were opened. No training, inference, calibration, preprocessing, cache build, tests, or Git mutation was performed. This report does not authorize any such operation.

## 2. H1 / Q40 — engineering implementation vs real evidence

**Engineering implementation: IMPLEMENTED / DOCUMENTED. Real-data eligibility proof: OPEN / NOT PROVEN.**

The project has implemented Q40-related software contracts and pipeline components across W0048–W0090, including:
- timestamp-bound annotation manifest and exact timestamp-to-index mapping;
- fail-closed eligibility validation for cooling/heating legs and paired V-sweeps;
- dual independent annotation comparison and adjudication-record validation;
- Q40-aware grid mapping, Phase-Residual builder and provenance-bound data/training/inference interfaces;
- synthetic and adversarial tests and static integration audits.

These are engineering controls. They do not create or authenticate real event annotations and do not prove that the real Pack files are correctly masked.

### Organizer-confirmed Q40 semantics

From W0073 / active organizer QA register:
- Eligible target features come from informative V-shaped cooling/heating sweeps.
- The V-sweep is identified by peak immediately before a minimum, then the next peak.
- Service/gas-replacement/hold/transition regions must be excluded from every channel, including BME688_H.
- The approximate 175 °C setpoint is not a universal cutoff; valid V-sweep portions below 200 °C are not to be discarded merely for being below 200 °C.
- ADC-censored MOX values are missing/masked, not physical resistance values.
- All three segments may contribute eligible V-sweep features; analyte response relative to air V-sweeps in the same file is an allowed feature hypothesis.
- The ~20 s service subcycle / ~20–60 s informative region is descriptive only, not a universal timestamp mask.

### Evidence still absent

- Real, timestamp-bounded positive examples of valid informative V-sweeps tied to exact raw-file hashes and Pack/sensor/measurement/phase identity.
- Real, timestamp-bounded negative examples for gas replacement, service hold, short transition and unstable/ambiguous intervals.
- Independent human review by two identifiable reviewers, a documented adjudication path, and provenance that can be audited.
- Validation of annotation coverage and rejected/boundary cases across all Packs and both sensor sides.
- Evidence that the real builder consumes these reviewed annotations and produces the expected masks on the authorized cohort.

W0048/W0049 explicitly state their fixtures are synthetic and reviewer IDs/flags are not authenticated. W0082–W0090 report engineering integration and synthetic/E2E validation, not real Q40 ground truth.

**Decision:** Q40 engineering implementation is not to be redone. Keep the implementation status complete, but keep real-data Q40 eligibility status OPEN / NOT PROVEN. PT-005 remains a research reconstruction, not an independently proven substitute for event annotations.

## 3. R2 — physical sensor/chip/channel identity

**Status: BLOCKED / UNKNOWN.**

Available organizer notes say Experiment ID or equivalent metadata should identify sensor type, but the supplied transcript does not include the actual mapping. The project record still lacks an authoritative machine-readable crosswalk for:
- each physical experiment ID (including exp150, exp151, exp161, exp165, exp167, exp168, exp171, exp172) to physical sensor/chip identity and logical A/B;
- whether a physical chip/board is reused across multiple Packs or experiment IDs;
- physical signal/channel aliases p1/p2/p3 to semantic UserLabel phases;
- confirmation that logical A/B naming is stable across all Packs and the evaluation interface.

The semantic UserLabel phase order purge → analyte → air is documented. That does not establish physical p1/p2/p3 aliases. Do not infer the mapping from filenames, score patterns, or Pack number.

**Decision:** do not claim four Packs represent four independent physical sensor domains. Do not run physical-domain generalization or build chip-specific correction tables based only on Pack labels. Keep unknown mappings explicitly UNKNOWN.

## 4. Pack-local chemistry mapping

**Status: BLOCKED / UNKNOWN across Packs; Pack-local label contract is known.**

Official task and organizer clarifications warn that identical suffixes such as Analyte_1 in different Pack folders may represent different substances. The project must therefore:
- preserve the seven-class ontology within each Pack (air + Analyte_1…Analyte_6);
- avoid pooling equal Analyte suffixes across Packs as if they were the same chemical;
- avoid cross-Pack chemical transfer claims unless an authoritative chemical crosswalk is supplied.

No verified mapping from Pack-local Analyte_1…Analyte_6 to actual chemical identities, or across Packs, was found in the reviewed project documents. This is not a reason to guess chemical names.

**Decision:** Pack-local labels remain the valid working contract. Cross-Pack chemistry equivalence remains UNKNOWN.

## 5. R1 — official score and calibration protocol

**Status: PARTIALLY CONFIRMED; exact aggregation and mode accounting remain OPEN.**

### Confirmed from official challenge materials

- Technical score is expressed using BA₁ and BA₂, with the published expression T = 100 × (BA₁ + BA₂).
- The challenge material describes BA₁ as performance on the source sensor and BA₂ as performance on the other sensor; the official score range is 0–200 technical points.
- The challenge requests precision, recall and confusion matrices in addition to Balanced Accuracy.
- The stored W0092 audit reports that WASS is undefined in the reviewed repository/PDFs/Q&A; do not invent a WASS definition.

### Confirmed from organizer clarifications

- W0075: submit all supported evaluation options and state which option the team expects to perform best.
- Official evaluation input is described as one Pack, with a small calibration portion plus remaining measurements supplied without labels and timestamps.
- The proposed use of synchronized pairs from the other three Packs to construct a cross-Pack chip-difference table was rejected for that official evaluation setup. Follow the one-Pack boundary unless a later written clarification explicitly changes it.
- W0073: the remaining files should be processed independently, one file at a time; do not use the whole evaluation batch as a joint statistics pool for sequential inference.
- In the described calibration options, selected calibration examples are excluded from BA.
- Option (3) uses synchronized Source/Target pairs by start time; five pairs were described as a good volume, preferably concentrated on 1–2 analytes. This is a calibration mode, not strict zero-shot.
- BME is optional and may be absent, zero-filled or unreliable; fallback is required.

### Still unresolved

- Whether BA₁ and BA₂ are first computed per Pack and then averaged equally, pooled across all examples, or aggregated in another order.
- Exact direction-wise and Pack-wise aggregation, including whether both A→B and B→A are combined before or after Pack aggregation.
- Whether same-sensor controls are diagnostic only (project practice says yes) or enter any official score component; no contrary official rule was found.
- Whether options (1), (2), and (3) are each scored separately, and how their scores contribute to the final score or comparison.
- Exact calibration count and composition for each option, including whether air-only or one-analyte subsets are mandatory.
- Exact official handling of calibration examples in each option, beyond the stated exclusion from BA in the relevant clarification.
- Whether any precomputed cross-Pack-derived information is allowed in the official path; W0075 rejects the proposed cross-Pack pair table and should be treated as the controlling boundary.
- The exact meaning of WASS remains undefined in reviewed materials.

**Decision:** use T = 100 × (BA₁ + BA₂) only as the published top-level formula. Do not implement an assumed Pack/direction aggregation or assume mode-level scores are combined in a particular way. Keep strict zero-shot, unlabeled target adaptation, labeled few-shot calibration and synchronized-pair calibration as distinct operating modes.

## 6. Reconciled status table

| Area | Status | What is established | What remains open |
|---|---|---|---|
| Q40 software implementation | IMPLEMENTED | validators, governance structures, provenance pipeline and synthetic checks | no need to reimplement |
| Q40 real eligibility | OPEN / NOT PROVEN | qualitative V-sweep and service-exclusion semantics | real timestamp annotations, independent review, cross-Pack/both-sensor evidence |
| Physical A/B identity | BLOCKED / UNKNOWN | logical A/B and Experiment IDs are referenced | authoritative physical crosswalk |
| p1/p2/p3 mapping | BLOCKED / UNKNOWN | semantic UserLabel phase order is known | physical alias mapping |
| Pack-local chemistry | PARTIAL | labels must remain Pack-local | chemical identity/cross-Pack mapping unknown |
| R1 top-level formula | CONFIRMED | T = 100 × (BA₁ + BA₂) | none for the formula itself |
| R1 aggregation | OPEN | BA₁/BA₂ are named score components | exact Pack/direction aggregation |
| Calibration modes | PARTIAL | submit all supported options; one-Pack input; calibration excluded from BA where stated | exact counts/composition and mode score accounting |
| WASS | UNKNOWN | no definition found in reviewed materials | do not use or invent |

## 7. Consequences for project execution

1. Do not reopen Q40 engineering implementation as if it were unfinished.
2. Do not mark H1/Q40 real-data evidence as closed.
3. Do not infer physical sensor identity or chemistry from Pack labels.
4. Do not use cross-Pack synchronized-pair tables in the official evaluation path under the current W0075 clarification.
5. Do not freeze an official score aggregation implementation until the unresolved Pack/direction/mode accounting is explicitly settled or the team documents a conservative reporting-only convention that does not claim to be the official score.
6. Continue reporting each Pack, both directions, and all seven classes separately as diagnostics; also report BA₁/BA₂ only with a clearly stated provisional aggregation definition.
7. No new real-data experiment, preprocessing, cache build, training, inference, calibration or Target access is authorized by this reconciliation. W0036 remains active.

## 8. Next action

The next task should be a bounded documentation/contract task: reconcile the unresolved R1 aggregation and calibration-mode accounting into the preregistration as explicit UNKNOWN fields and define a reporting table that preserves Pack × direction × class without pretending an unofficial average is the official score. In parallel, retain the exact evidence request for Q40 annotations and physical crosswalk; do not restart already-completed engineering implementation.

**Final decision:** READ-ONLY RECONCILIATION COMPLETE; H1/Q40 real evidence, R2 physical identity and R1 exact aggregation remain OPEN/BLOCKED. No training GO.
