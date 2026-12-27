# Consolidated organizer blocker follow-up

**Prepared:** 2026-12-27  
**Purpose:** close the protocol blockers preventing a scientifically valid, competition-comparable MOX transfer study.  
**Status:** drafted for the 2026-12-28 organizer follow-up; answers have not yet been received.

This request consolidates unresolved items from Q11, Q15, Q39, Q43, Q47, Q55, Q57–Q61, Q73 and Q75. It deliberately does not repeat resolved points: Q1 confirms seven classes including `air`; Q13 confirms the semantic `UserLabel` order `purge → analyte → air`; Q14 confirms Pack pairings and synchronized timestamps; Q40 prohibits service/unstabilized temperature zones in the target model and demonstration. The open details below are narrower implementation/evaluation questions.

## Priority 1 — chemical identity and physical sensor mapping

### A. Pack-local analyte crosswalk (Q58/Q75)

We understand that `Analyte_1…Analyte_6` are folder-local identifiers and the same suffix may represent different chemical substances in different Packs. Please provide the authoritative crosswalk for every Pack:

| Pack | Local label | Actual chemical/substance identity |
|---|---|---|
| Pack_1 | air, Analyte_1…Analyte_6 | |
| Pack_2 | air, Analyte_1…Analyte_6 | |
| Pack_3 | air, Analyte_1…Analyte_6 | |
| Pack_4 | air, Analyte_1…Analyte_6 | |

Please also confirm whether all four Packs contain the same seven physical classes, merely in different local order, or whether the underlying class sets differ. If available, please include an unambiguous substance name and any official identifier already used in the experiment records. We will not infer chemical identity from the numeric suffix.

### B. Experiment ID → physical chip/sensor mapping (Q39/Q58/Q75)

Please provide the mapping for both experiments in each synchronized Pack pair, including a stable chip/sensor identifier where available:

| Pack | Experiment 1 | Physical chip / sensor | Experiment 2 | Physical chip / sensor |
|---|---|---|---|---|
| Pack_1 | exp150 | | exp151 | |
| Pack_2 | exp161 | | exp165 | |
| Pack_3 | exp167 | | exp168 | |
| Pack_4 | exp171 | | exp172 | |

Please confirm whether the physical A/B assignment is consistent across Packs and whether any experiment or chip changes physical identity between sessions. We understand that file metadata will identify the experiment; the missing item is the authoritative experiment-to-physical-chip mapping.

## Priority 2 — target-eligible thermocycle and feature boundaries

### C. Exact Q40 V-cycle eligibility and low-temperature rule (Q40/Q60/Q61)

Q13 already establishes the semantic phase order `purge → analyte → air`. Q40 establishes that target-model training and target demonstration may use only informative V-shaped cooling/heating sweeps; gas replacement, the approximately 300 °C hold and related service/transition zones are prohibited.

Please confirm the following operational details:

1. What are the officially eligible temperature boundaries for a complete V-sweep? In particular, what minimum/trough temperature, high-temperature start/end range, minimum cooling/heating span, endpoint agreement and temporal ordering should be accepted? The meeting description of approximately 395–400 °C → 175–200 °C → 395–400 °C is understood as an illustration; please identify which parts are binding limits versus approximate examples.
2. **Q61:** Are measured points below 200 °C allowed as target-model inputs when they are valid and not ADC-censored, or must all positions below 200 °C be excluded regardless of validity? If allowed, what is the official lower bound and should the rule be applied before or after interpolation onto the temperature grid?
3. **Q60:** Does the Q40 prohibition apply to every model input derived from the service intervals, including BME688_H/T/P, timestamps, temporal summaries and features computed across service intervals—not only MOX resistance channels? Our conservative implementation assumption is to exclude all modalities from prohibited intervals.
4. How should the physical `p1/p2/p3` names in the technical description map to the three `UserLabel` phase blocks (`purge/analyte/air`)? Q13 confirms the semantic order, but the software alias/physical segment mapping and treatment of repeated/fragmented label blocks remain unclear.
5. Is the correct general extraction contract: use `UserLabel` to identify the three semantic phases, then locate the eligible complete temperature V-sweep inside each phase and exclude all service sub-cycles? Please confirm or provide the required alternative.

A short annotated temperature-vs-time example showing the included V-sweeps and excluded service zones would resolve this more reliably than a verbal threshold alone.

## Priority 3 — official scoring, data split and calibration rules

### D. Which target-information mode is officially scored? (Q43/Q52/Q56/Q57)

Please state which of the following modes determines the official competition score:

- strict zero-shot: labelled Source only; no Target data used before inference;
- unsupervised Target adaptation: unlabelled Target batch may be inspected or used to estimate transforms;
- labelled few-shot: a fixed number of labelled Target examples is supplied;
- synchronized-pair calibration: labelled Target examples plus timestamps/pairs to Source are supplied.

Will one mode be scored, will several modes be scored separately, or may a team submit multiple tracks? Please identify the primary mode and confirm whether batch-level/transductive statistics over the full unlabelled Target Pack are permitted in each mode.

### E. Exact train/calibration/evaluation split (Q15/Q47/Q57)

For each Pack and transfer direction, please specify:

1. Which Source files belong to model training and which to Source held-out evaluation?
2. Which Target files are available for calibration, and which remain in the scored Target evaluation set?
3. Are synchronized Target calibration files paired to Source TRAIN, Source held-out, or another subset?
4. Are calibration files excluded from the Balanced Accuracy denominator, or are their predictions also scored?
5. Who chooses the calibration files and labels: organizers or the team? Can the team choose them after inspecting the Target batch?
6. Is calibration restricted to the same Pack, and are cross-Pack calibration examples allowed only as an additional research scenario?

### F. Calibration budget (Q47/Q57)

Please give the exact maximum number of labelled Target files/examples and/or synchronized pairs:
- per Pack;
- per transfer direction;
- per analyte/class (if class coverage is required).

Please clarify whether `air` must be included, whether examples are selected randomly or by the team, whether timestamps are always supplied for synchronized-pair calibration, and whether the same budget applies to all teams.

### G. Exact score formula (Q11/Q55)

Please provide:
- exact definitions of `BA₁` and `BA₂`;
- which Pack(s), sensor direction(s) and scenarios contribute to each;
- whether Balanced Accuracy is calculated per Pack/direction and then averaged, or from pooled predictions;
- whether Pack and direction weights are equal;
- how missing/invalid files or organizer-approved exclusions affect the denominator;
- one numerical worked example showing how the final score `T = 100 × (BA₁ + BA₂)` is calculated.

We will not report a derived “official score” until this formula and its aggregation order are confirmed.

## Priority 4 — additional synchronized self-check data

### H. Q59/Q73 delivery, provenance and permitted use

The 25.12 meeting described a planned additional synchronized dataset on other chips, potentially with one previously seen and one new physical chip, around 28.12. Please confirm:

1. Whether the dataset is ready and when/how it will be delivered.
2. Its Pack/experiment composition, local label coverage, number of synchronized pairs, timestamps and stable physical chip IDs.
3. Which chip(s), acquisition sessions and source files overlap with the original four Packs.
4. Whether it is genuinely independent by physical chip, acquisition session, both, or neither.
5. Its permitted use: independent final self-check only, Source training, model/feature selection, unsupervised calibration, labelled few-shot calibration, or some subset.
6. Whether results on this set may be used to select or modify the submitted model, or must remain a one-time untouched validation.

Until these conditions are explicit, we will preserve the set (if delivered) without using it for training, calibration or candidate selection.

## Requested response format

A written answer in the existing Q&A register is sufficient. For unresolved items, please mark them explicitly as **not yet decided** and provide the expected decision date. A compact attachment is ideal for the two mappings (chemical crosswalk and experiment→chip) and for the Q40 temperature-boundary diagram.

## Project-side gates until answers arrive

- Keep analyte labels Pack-local. No cross-Pack pooled-class training based on matching suffixes.
- Do not start EXP-029 or any new model/Target run. The W0036 experiment hold remains in force.
- Do not promote PT-005 source-derived thresholds as official Q40 compliance or use below-200 °C bins as approved target features.
- Keep strict zero-shot, unsupervised adaptation, few-shot and synchronized-pair calibration as separate tracks.
- Do not calculate/report an official score from an assumed BA aggregation formula.
- Do not use any Q59/Q73 set until its provenance and permitted use are confirmed.

**This document is a question draft, not an organizer response and not an authorization to run experiments.**
