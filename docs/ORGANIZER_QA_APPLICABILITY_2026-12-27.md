# Organizer Q&A applicability and protocol boundaries

**Date:** 2026-12-27
**Scope:** consolidated question table supplied in the conversation (rows 1–115), combined with existing organizer clarification/meeting notes.
**Purpose:** distinguish general organizer answers from questions, proposed methods and results belonging to different hackathon participants.

## 1. How to interpret the consolidated table

The table is a shared multi-participant Q&A register. The question text does **not** establish that the question, proposed experiment, numerical result, preferred method or assumption belongs to this project. A question with no organizer answer is not an approved policy or confirmed fact. Row numbers are register identifiers, not authorship markers.

For this project:
1. Treat explicit organizer answers as general competition constraints where their scope applies.
2. Treat the question text as a request for clarification, not as evidence.
3. Do not import another participant's claimed score, feature engineering, calibration budget, split, data volume or architecture into our experiment records.
4. Where an answer is partial, preserve the unresolved portion. A later, more specific answer takes priority over an earlier assumption.
5. Keep engineering choices and hypotheses clearly labelled as our own, not as organizer instructions.

The project has its own Source manifests, preregistrations, cache fingerprints and model results. Those remain the authority for what this team actually executed.

## 2. Confirmed organizer answers relevant to this project

| Register row | Confirmed answer | Project consequence |
|---:|---|---|
| Q1 | air is a full seventh target class. | Preserve seven-class contracts and Balanced Accuracy. |
| Q2 | Practical preference: zero-shot first; one-analyte examples next; multiple analytes next; synchronized pairs for all classes are least attractive operationally. | This is a preference hierarchy, not a blanket prohibition. Keep strict zero-shot as the primary research mode; label any Target data use as a separate protocol. |
| Q3 | Evaluation on the second sensor uses measurements synchronized in time with first-sensor training data to control common background impurities. | Paired Source diagnostics are relevant; keep common-ID comparison distinct from unpaired training data. |
| Q7 | Unpaired Source files may be used for same-sensor model training, but not as cross-sensor transfer test pairs. | Do not use unpaired source examples to claim paired transfer performance. |
| Q8 | Channel subsets may be chosen, provided the same selected channels are available on both sensors being compared. | R1/R2 are a valid shared-channel diagnostic subset; do not treat absent channels as zero. |
| Q10 | BME688 environmental inputs are allowed. | BME is optional; do not make inference fail if absent. |
| Q13 | Each measurement consists of three sequential thermal cycles: air purge, analyte exposure, then air purge. UserLabel identifies these phases in that order. Cycle=1 is historical and has no separate meaning for these data. | Use UserLabel for phase identity; do not interpret Cycle=1 as the physical cycle index. The semantic phase order is answered. |
| Q14 | Pack pairings are Pack_1 exp150/151, Pack_2 exp161/165, Pack_3 exp167/168, Pack_4 exp171/172; synchronized experiments share timestamps. | These file pairings and timestamps are supported. This does not itself assign each experiment to physical A/B labels. |
| Q17 | Expected validation environment is Linux, likely Ubuntu 24/26, Python >=3.10; minutes to tens of minutes are reasonable. | Keep final path offline/local and record exact dependency versions; current Windows-only local checks do not prove Linux compatibility. |
| Q18 | Humidity within a thermal cycle may be treated as approximately constant because the same air is used before/after analyte dosing. | Do not invent a within-cycle humidity transient as a guaranteed physical effect. |
| Q21 | Publicly available libraries including NumPy/SciPy/sklearn are permitted if the solution runs locally. | This is permission, not a requirement. The project's PyTorch/stdlib final-path preference remains an engineering choice. |
| Q22 | Duplicate rows in Pack_2/3 may be removed; truncated high-temperature data (around 370 °C files) reflect data loss. | Deduplication by timestamp and explicit completeness checks remain appropriate. |
| Q23 | Values beyond the ADC upper limit may be treated as missing and excluded. | Do not interpret ADC saturation plateaus as physical resistance values. |
| Q25 | A small amount of unlabeled cross-Pack paired data may be used to estimate chip difference; organizer prefers minimizing the amount. | This permits a separate low-volume unsupervised research mode in principle; it does not make it the primary zero-shot method or justify pooling chemical labels. |
| Q27 | Air-phase carryover may be caused by residual analyte from previous measurements. | Air-phase contamination/carryover is a known plausible acquisition effect, not a confirmed label error. |
| Q29 | Individual damaged/distorted files may be excluded if the exclusion is justified. | Require deterministic, auditable exclusion reasons; do not drop files merely because they are difficult. |
| Q30 | Preprocessing and model architecture should be common across all four Packs. | Use the same feature definition and thresholds across Packs; do not tune a separate pipeline per Pack. Native timestamp-aware handling can still use the same rule for all files. |
| Q31 | Partial R11/R12 missingness is related to reaching the ADC limit. | Low R11/R12 coverage is an expected measurement-support limitation, not evidence that missing positions equal zero. |
| Q33 | UserLabel will be present in test files; the organizer recommends separating phases by temperature. | Retain UserLabel as phase metadata, while validating the physical sweep boundaries from temperature. |
| Q37 | The contest test is expected to be one held-out time interval; teams may subdivide time domains with an explanation. | Time-held-out Source validation is a defensible proxy, not the official hidden split. |
| Q38 | BME columns will be available, but may be absent/zero; humidity may be used for training if the solution handles missing values. | Keep all-zero/missing BME fallback. |
| Q39 | Test filenames or metadata will identify the experiment/sensor sufficiently to identify the file side. | Inference should use the provided identity metadata; exact experiment→physical A/B mapping is still outstanding. |
| Q40 | Service/unstabilized temperature zones (air/analyte replacement, ~300 °C dwell, transitions such as 390→295→300→390) may be studied but must not be used in the target model or target demonstration. Only informative V-shaped cooling/heating sweeps are eligible. | Exclude service zones from any target-use feature pipeline. A Source research diagnostic may inspect them separately, but cannot promote them into target features. |
| Q42 | Every test Pack is expected to contain all seven classes. | Primary evaluation must retain seven classes; still guard against missing classes in local folds. |
| Q44 | All-zero BME values mean data unavailable; mixed files with and without BME may occur in one batch. | Interpret all-zero BME as missing modality, not physical zero humidity/temperature/pressure. |
| Q45 | Test files will be provided separately by Pack. | Pack identity is available at batch level; avoid cross-Pack batch normalization by default. |
| Q46 | Organizers prefer per-Pack/per-scenario metrics and confusion matrices plus an aggregate summary. | Report granular and aggregate diagnostics; do not infer official score weights from this reporting request. |
| Q47 | Synchronized calibration pairs, if used, are supplied separately and belong to the same Pack/dataset being evaluated; success with pairs from another dataset would be an operational advantage. | Keep same-Pack calibration separate from cross-Pack generalization research. The precise official calibration budget/scoring remains open. |
| Q48 | Expected evaluation batch size is at least about 100 files. | Do not assume very small evaluation batches, but keep robust small-batch fallback as an advantage. |
| Q51 | Around 10 minutes is explicitly not critical. The organizer did not specify a hard time limit in this answer. | The existing cache reuse and bounded diagnostics are appropriate. |
| Q52/Q56 | Possible evaluation input modes: target Pack only; target Pack plus several labelled target examples; or target Pack plus labelled target examples with timestamps for synchronization. | Keep these as distinct modes. The strict zero-shot path is the preferred default; exact calibration budgets and official mode are unresolved. |
| Q58 | Analyte suffixes may denote different chemicals in different folders; do not reuse analyte mapping between folders. Common-frequency decimation is allowed. Organizers said they would add experiment→sensor mapping. | Never pool Analyte_i across Packs. Downsampling is permitted but not mandatory. Actual experiment→physical A/B mapping remains outstanding. |

## 3. Q40 and Q13 interpretation for PT-005

Two separate points are now clear from the answered questions:

1. **Phase semantics/order:** Q13 answers that there are three sequential thermal cycles corresponding to UserLabel phases: purge → analyte → air. Cycle=1 is not a physical cycle counter. This resolves the semantic phase order; it should no longer be described as wholly unknown.
2. **Target-eligible temperature regions:** Q40 prohibits the service subcycle/air replacement, dwell near 300 °C and transition zones in target model training/demonstration. Those zones may be inspected in research only. PT-005 v2 selects a complete high→low→high V-shaped cooling/heating pair inside each UserLabel segment, using the last high-temperature run before the segment minimum and the first high-temperature run after it. This selector is materially different from the old PT-004 independent-monotonic selector that failed the historical Pack_4 diagnostic.

**Still open:** Q61 asks whether the whole detected V, especially grid positions below 200 °C where ADC saturation is common, may be used. No answer is recorded in the supplied table. The precise numerical V-cycle limits, low-temperature eligibility and organizer parity of PT-005's source-derived threshold values are therefore not formally closed. UserLabel semantic order is answered; exact software p1/p2/p3 aliases should be checked against the actual code, not guessed from their names.

For cautious future diagnostic work, use grid positions >=200 °C as the primary domain and report positions below 200 °C separately as source-only sensitivity diagnostics. Do not claim that the latter are approved target features until Q61 is answered.

## 4. Relevant questions still unanswered or only partially answered

| Register row | Still unresolved | Current handling |
|---:|---|---|
| Q11/Q15/Q35/Q55 | Exact BA₁/BA₂ aggregation, Pack/direction weights and numerical example. | Do not report a calculated official competition score. |
| Q43/Q57 | Which target-information mode is officially scored; exact calibration budgets/selection/exclusion rules. | Strict zero-shot remains primary; keep other modes separate. |
| Q39/Q58/Q75 | Actual mapping of experiment IDs to physical sensor A/B; promised table not present in the supplied answers. | Use file-side A/B names only; do not infer physical sensor identity. |
| Q60 | Whether BME samples from the prohibited service interval are also disallowed. | Conservative policy: no target features of any modality from prohibited service zones; preserve BME research as separate Source diagnostics if needed. |
| Q61 | Exact V bounds and whether points below 200 °C are allowed. | Primary diagnostic uses >=200 °C; <200 °C is sensitivity-only and not target-approved. |
| Q70 | Full target CSV naming/content details beyond Q33/Q39. | Use confirmed UserLabel and available experiment identity; do not assume further fields. |
| Q72/Q91/Q92/Q115 | Exact target sampling cadence distribution, temperature sensor semantics, missing-value variants and ADC edge semantics. | Retain robust timestamp/cadence handling; Q23 establishes >10.4M as missing for the cited ADC rule; do not infer more. |
| Q73/Q59 | Additional independent dataset delivery and permitted use. | Treat it as unconfirmed until files and provenance are actually delivered. |

The supplied table contains many unanswered rows (especially Q60–Q115) that discuss other participants' proposed algorithms, scores, file formats or compute setups. They are not adopted by this project unless a corresponding organizer answer explicitly defines a general rule and the topic applies here.

## 5. Consequences for the current MOX work

- EXP-026 remains a Source-only paired diagnostic. Its feature statistics include some low-temperature grid positions; those results are descriptive and not evidence that all such positions are approved for target inference.
- PT-005 v2's full V-cycle selector is aligned with the general Q40 direction (exclude service transitions, select a complete V), but its numerical thresholds remain reconstructed from Source data. Do not call it an officially verified organizer implementation.
- EXP-027 must remain Source-only, diagnostic-only and Pack-local. It must not turn a descriptive shift into a target-side calibration or a production transform.
- Use the existing PT-005 cache fingerprint. Do not rebuild it just to revisit these aggregate findings.
- Preserve the strict-zero-shot primary path and the M23 frozen preregistration. Do not use any other participant's reported score or method as this project's result.


## 6. Reconciled full question inventory 1–115

The complete status table is maintained in [ORGANIZER_QUESTION_STATUS_INDEX_1-115_2026-12-27.md](ORGANIZER_QUESTION_STATUS_INDEX_1-115_2026-12-27.md). It distinguishes answered questions, partial answers, genuinely open questions and planned-but-unconfirmed deliverables. In particular:
- Q27 is answered (carryover accepted as a possible cause), not left open.
- Q39 sensor-type identification is answered; Q75 physical chip mapping remains open.
- Q40 prohibition on service-zone use is answered; Q60/Q61/Q76 concern narrower unresolved details.
- Q47 logistics are partially answered; calibration-file budget and BA-denominator treatment remain open.
- Q52's three options and preference hierarchy are already described; Q43/Q57/Q66/Q111 concern the official scoring decision.
- Q13 phase semantics are answered; Q76's p1/p2/p3 aliases remain a distinct unresolved point.

Rows Q60–Q115 are retained as a shared-table inventory. Their presence does not establish that the associated method, score or proposed experiment belongs to this project.
