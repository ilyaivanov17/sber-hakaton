# Organizer Q&A master status index — questions 1–115

**Snapshot date:** 2026-12-27  
**Scope:** the 115-row consolidated Google Sheet/table supplied by the user in this conversation.  
**Purpose:** preserve the complete question inventory and reconcile each row against existing written answers and the newly supplied meeting-transcript text. This index is the status/navigation layer; detailed answers remain in `ORGANIZER_QA_REGISTER_2026-12-21.md`, `ORGANIZER_MEETING_2026-12-25.md`, and the dated transcript reconciliation note.

## Important source and attribution rules

1. The source table is a shared organizer Q&A register. A row number does not, by itself, prove that the question, proposed method, score, or experiment belongs to this project. Do not attribute another participant's claimed result or method to our repository.
2. Rows with an empty organizer-comment field remain unanswered unless a separately supplied transcript or written organizer response resolves them.
3. "Answered" means the question as asked received a useful answer. "Partial" means the answer resolves only part of the wording or leaves a protocol detail open. "Planned" means delivery/response was promised but is not yet confirmed. "Conflict" preserves an oral answer that conflicts with the formal competition regulations; the formal regulation takes precedence for compliance.
4. The transcript pasted on 2026-12-27 contains two distinct meeting fragments: one addressing Q38–Q59 and, after a clear sign-off/new opening, another addressing Q18–Q34. They are not treated as one continuous meeting.
5. The current snapshot is not a request to repeat every unanswered row. The next organizer follow-up must contain only material unresolved items after all available recordings have been reconciled.

## Q1–Q59 — question status reconciliation

| Q | Date | Topic | Status | Confirmed answer / remaining nuance |
|---:|---|---|---|---|
| 1 | 18.12 | Whether `air` is the seventh target class | **ANSWERED** | Yes. `air` is a full seventh class. |
| 2 | 18.12 | Which target-sensor information is acceptable; zero-shot vs calibration | **PARTIAL / PREFERENCE ANSWERED** | Preference hierarchy: strict zero-shot is best; calibration on one analyte is next; several analytes is less preferred; many synchronized pairs is least preferred. Later Q36 confirms target-side unlabelled data was envisaged. Exact official scoring mode and budgets remain open. |
| 3 | 18.12 | Whether Target data are synchronized with Source training | **ANSWERED** | Target measurements are intended to be synchronized with Source training measurements to control common background/air impurities. |
| 4 | 18.12 | Whether both transfer directions are assessed | **PARTIAL** | Both transfer directions matter. Exact aggregation across four Packs and directions is not answered. |
| 5 | 18.12 | Whether VM/Kaggle/Colab may be used | **CONFLICT** | Oral answer suggested external compute can be used if final training/checking has no external-service dependency. Formal competition rules require local execution and prohibit external services during training/checking. Follow the formal rules. |
| 6 | 18.12 | Availability of `example_run.ipynb` and preprocessing code | **ANSWERED** | These are internal organizer materials; reproduce preprocessing from the written description. |
| 7 | 18.12 | Use of unpaired measurements | **ANSWERED** | Unpaired Source data may train the single-sensor/source model; they should not be used as paired transfer-test examples. |
| 8 | 18.12 | Missing channels and channel selection | **ANSWERED** | Empty channels are expected when material is not deposited on every lane. A selected channel subset must be the same on the two sensors being compared. |
| 9 | 18.12 | Who creates train/validation/test splits | **PARTIAL** | Teams create splits, but the exact source-held-out / target-paired / calibration split contract remains unresolved. |
| 10 | 18.12 | Use of BME688/environmental inputs | **ANSWERED** | Additional environmental inputs are allowed. BME is optional and cannot be a hard dependency. |
| 11 | 20.12 | Exact BA₁/BA₂ and total-score aggregation | **OPEN** | No formula, weights, or numerical example has been supplied. |
| 12 | 20.12 | Unlabelled or labelled Target data for adaptation | **PARTIAL** | Q36 later confirms unlabelled Target data was intended to be usable; few-shot examples are also discussed. Limits, exact allowed transforms, and official scoring mode remain open. |
| 13 | 20.12 | Meaning of `Cycle=1` and three phases | **ANSWERED** | Three sequential thermal phases: air purge → analyte → air purge. `UserLabel` denotes these phases. `Cycle=1` is historical and has no separate physical meaning here. |
| 14 | 20.12 | Pack pairing and synchronization | **ANSWERED** | Pack_1 exp150/151; Pack_2 exp161/165; Pack_3 exp167/168; Pack_4 exp171/172. Synchronized experiments share timestamps. This does not yet provide a complete physical chip A/B crosswalk. |
| 15 | 20.12 | Relation between Source held-out, paired Target test, and score | **PARTIAL** | General calibration workflow was described, but exact Source train/held-out membership, pairing relationship, BA₁/BA₂ split and Target evaluation denominator remain unresolved. |
| 16 | 20.12 | Whether submission may omit pretrained weights | **ANSWERED** | Yes, if the submitted code can fully retrain from the original data. |
| 17 | 20.12 | OS, Python, dependencies and training time | **CONFLICT / FORMAL RULE PREVAILS** | Oral answer: Linux, likely Ubuntu 24/26, Python ≥3.10. Formal regulations specify Windows 10–11 or Ubuntu 22.04+, Python ≥3.11 and local/offline-compatible execution. Keep the formal requirement as the submission contract. |
| 18 | 21.12 | Use of humidity/BME688_H within a cycle | **ANSWERED WITH QUALIFICATION** | Initial advice: humidity may be treated as approximately constant within a thermal cycle because the same air is used. Q38 later clarifies that use is permitted, but the signal is considered weak/unreliable and may be absent. |
| 19 | 21.12 | Whether test files are supplied singly or as a batch | **ANSWERED** | The whole Target file set is supplied together and metrics are computed over the set. Nevertheless, the organizer prefers an inference method that can interpret each file independently. |
| 20 | 21.12 | Expected submission interface and calibration selection | **PARTIAL** | A notebook is expected. In calibration mode, the team selects a small set of known Target examples and then predicts the rest without access to their paired Source responses. Exact input/output API and official split are not fixed. |
| 21 | 21.12 | Use of NumPy/SciPy/scikit-learn and other libraries | **ANSWERED** | Public libraries are allowed, provided the final solution runs locally. |
| 22 | 21.12 | Duplicate rows and reduced maximum temperature in Pack_2/3 | **ANSWERED** | Duplicate Pack_2/3 rows may be removed. Some runs stop near 370 °C because the earlier hardware revision could not reach the higher temperature / upper-range data are unavailable. Compare only on shared observed temperature support; do not extrapolate. |
| 23 | 21.12 | ADC over-range values | **ANSWERED** | Values above the ADC limit are unmeasured/censored and should be treated as missing, not as real resistance plateaus. |
| 24 | 21.12 | Random vs temporal split and observed drift | **PARTIAL** | Organizers expected one time interval but had not fixed its exact location/size. Teams may define smaller time domains and train separately if justified. The meeting described sensor-film relaxation/annealing as a plausible drift mechanism; recalibration every 1–3 days was described as operationally tolerable, not as an official split rule. |
| 25 | 21.12 | Cross-Pack synchronized data for a chip-difference mapping | **ANSWERED WITH CAVEAT** | Formally allowed, but use as few calibration samples as possible. Same-Pack calibration is preferred for practical deployment; cross-Pack success is an operational advantage. |
| 26 | 21.12 | Whether analyte concentration is identical across repetitions | **ANSWERED** | It can vary slightly with temperature/evaporation, especially for liquid and lower-boiling analytes. |
| 27 | 21.12 | Whether post-Air differences may be caused by analyte carryover | **ANSWERED** | In the supplied transcript the organizer agreed ("Так и есть") that residual analyte/carryover can explain the post-Air difference. This supports carryover as a real acquisition effect; it does not prove that every individual file's residual has that cause. |
| 28 | 21.12 | Conductance loops near 295 °C | **OPEN** | Organizer asked for a more detailed question/example. The later Q40 discussion explains that the short 390→295→300→390 service sub-cycle is not informative and must not be used in the target model/demo; it does not fully characterize every loop mechanism. |
| 29 | 21.12 | Excluding damaged or distorted files | **ANSWERED WITH CONDITION** | Allowed when damage/distortion is evidenced and the exclusion is justified and documented. |
| 30 | 21.12 | Whether preprocessing and architecture should be Pack-specific | **ANSWERED** | Pipeline and architecture should be common across all four Packs. |
| 31 | 21.12 | R11/R12 missingness | **ANSWERED** | Missingness is related to reaching the ADC measurement limit. |
| 32 | 21.12 | Whether organizers cleaned the dataset | **ANSWERED** | No preliminary cleanup was performed; data were supplied as-is. |
| 33 | 21.12 | Presence of `UserLabel` and phase segmentation | **PARTIAL** | `UserLabel` is expected to be present, but the organizer recommends separating/identifying phases by temperature. The precise target-file completeness/temperature-field guarantee remains open. |
| 34 | 21.12 | Mixture-vs-single-analyte discrimination | **ANSWERED, OUTSIDE CURRENT CORE TASK** | Organizers had tried mixtures on other chips, not these exact chips. Not a current seven-class protocol rule. |
| 35 | 21.12 | More detailed BA₁/BA₂ calculation | **OPEN** | Organizer said the calculation would be clarified in the shared table; no complete answer is recorded. |
| 36 | 21.12 | Whether unlabelled Target or a small number of labelled Target examples may be used | **PARTIAL** | Organizer answered "yes, that was intended" and referred to Q2. This confirms these modes are contemplated, not their limits or official scoring priority. |
| 37 | 21.12 | Whether evaluation uses one time interval and whether smaller temporal domains are allowed | **ANSWERED WITH QUALIFICATION** | One time interval was expected; teams may define smaller time domains and train separately with an explanation. The official interval and exact percentage/location remain unknown. |
| 38 | 21.12 | Whether BME humidity may be used and whether it will be present at test time | **ANSWERED WITH QUALIFICATION** | BME may be used in training; organizer considers it weakly informative and not guaranteed to be present/valid in every file. The solution must continue working without it. |
| 39 | 21.12 | Whether test files identify the originating sensor/experiment | **ANSWERED** | Yes. Experiment ID or equivalent metadata will identify the file type sufficiently to choose the required sensor-side transformation. |
| 40 | 21.12/25.12 | Whether the service sub-cycle and ~300 °C hold may be used | **ANSWERED — HARD TARGET RESTRICTION** | No. Gas replacement, the ~300 °C hold, 300→390 °C transitions and other non-stabilized service regions may be inspected for research understanding but must not be used for target-model training or target demonstration. Only informative V-shaped cooling/heating sweeps are target-eligible. |
| 41 | 21.12/25.12 | Same Packs vs new physical chips for official testing | **PARTIAL** | Official competition scoring is expected on a held-out time portion of the same four provided Packs. Evaluation on different physical chips is a separate, practically valuable challenge. The additional set was only a plan under Q59. |
| 42 | 21.12/25.12 | Whether all seven classes occur in each test Pack | **ANSWERED** | Organizers said every test Pack should contain all seven classes including `air`. |
| 43 | 21.12/25.12 | Which target-information mode determines official score | **OPEN** | Organizer deferred the decision for consultation. |
| 44 | 21.12/25.12 | Meaning of all-zero BME columns | **ANSWERED** | All-zero BME means unavailable data, not physical zero; a batch may mix files with valid BME and files without it. |
| 45 | 21.12/25.12 | Whether test files are mixed across Packs | **ANSWERED** | Test data are supplied Pack-by-Pack, not mixed across Packs. |
| 46 | 21.12/25.12 | Desired metrics and confusion matrices | **ANSWERED** | Report per-Pack and per-scenario/direction metrics and confusion matrices, plus an integrated summary. This does not define official score weights. |
| 47 | 22.12/25.12 | Source and Pack for synchronized calibration pairs | **PARTIAL** | Calibration pairs are supplied separately and belong to the same Pack/dataset being evaluated. Cross-Pack calibration can be a bonus if it works. Whether calibration samples are excluded from official BA and the exact budget remain open. |
| 48 | 22.12/25.12 | Approximate size of Target evaluation batch | **ANSWERED** | Organizer expects at least about 100 files; the ability to handle smaller batches is an advantage. |
| 49 | 22.12/25.12 | Whether to include technical/conceptual materials | **ANSWERED** | Include materials explaining concepts, hypotheses, method and validation; the jury is multidisciplinary. |
| 50 | 22.12/25.12 | Whether Windows will be used at evaluation | **PARTIAL / FORMAL RULE PREVAILS** | Oral response was not final; organizer expected to find a way to run solutions on familiar environments. Follow the formal OS requirements until a definitive test environment is announced. |
| 51 | 22.12/25.12 | Execution time/resources | **ANSWERED WITH APPROXIMATE GUIDANCE** | About 10 minutes is not critical; up to roughly 30 minutes was described as reasonable. No strict resource envelope was specified in the spoken answer. |
| 52 | 24.12/25.12 | Available Target input modes | **PARTIAL — MODES DESCRIBED** | Three possible inputs: (1) Target Pack only; (2) Target Pack plus some labelled Target examples; (3) Target Pack plus labelled examples with timestamps for synchronization. Option 1 is preferred; option 2 is somewhat less preferred; option 3 is acceptable but operationally less attractive. Which mode is officially scored remains open. |
| 53 | 24.12/25.12 | Organizer explanation for Source–Target performance gap | **NO TECHNICAL ANSWER** | Organizer stated they lack expertise to attribute the gap among sensitivity, nonlinearity, measurement conditions, drift, device batches or class distribution. This remains our research problem. |
| 54 | 24.12/25.12 | Best route to generalization to unseen chips | **RESEARCH IDEA, NOT SPECIFICATION** | Organizer mentioned a physics/thermospectral analogy: infer characteristic temperature-dependent response peaks/patterns from chemical properties. They have no ready analytic model or validated method. |
| 55 | 24.12/25.12 | Detailed score formula across Packs and directions | **OPEN** | Organizer confirmed this is important and promised to clarify a common scoring methodology. No exact formula/example is recorded. |
| 56 | 24.12/25.12 | Exact use of Source-1, Target-2, and paired Target examples | **PARTIAL** | Source sensor 1 is labelled for training; possible additions are unlabelled Target data, labelled Target examples, or labelled Target examples with timestamps. "Evaluation data from one folder" does not fully specify train/calibration/evaluation separation or the score denominator. |
| 57 | 24.12/25.12 | Exact calibration restrictions and official scoring mode | **OPEN** | Organizer deferred and promised a unified evaluation method after consultation, expected by 28.12.2026. No exact budget or mode selection is recorded yet. |
| 58 | 24.12/25.12 | Pack-local chemistry, sensor mapping, phase mapping, sampling rate | **PARTIAL — CRITICAL** | Same Analyte suffixes may mean different substances in different folders; do not reuse chemistry mapping across Packs. Organizer promised to add experiment→sensor mapping. Decimation to a common sampling frequency is allowed. Exact physical chip mapping, p1/p2/p3 mapping and numerical rate/anti-aliasing detail are not yet in the received answer. |
| 59 | 24.12/25.12 | Additional held-out/synchronized data for self-check | **PLANNED, NOT CONFIRMED** | Organizer would try to prepare an additional synchronized pair, possibly involving one previously seen chip and one new chip, around 28.12.2026. Delivery, independence and permitted use are not yet confirmed. |

## Q60–Q115 — outstanding rows in the supplied table

Unless stated otherwise, the comment/answer cell was empty in the supplied 115-row snapshot. Rows may originate from different participants; do not import their proposed methods or reported scores into this project's experiment history.

| Q | Date | Topic / question summary | Status after reconciliation |
|---:|---|---|---|
| 60 | 25.12 | Whether the Q40 service-zone prohibition also applies to BME688_H in the replacement interval | **OPEN** |
| 61 | 25.12 | Exact V-sweep boundaries; eligibility of valid sub-200 °C measurements despite ADC censoring | **OPEN — CRITICAL** |
| 62 | 25.12 | Whether baseline compensation may use the two air-phase V-sweeps as well as analyte V-sweep | **OPEN** |
| 63 | 25.12 | Whether unlabelled Target batch statistics may be computed from the actual files to be scored or from a separate calibration batch | **OPEN / NEEDS SCORING RULE** |
| 64 | 25.12 | Number and class coverage of labelled Target examples under option 2 | **OPEN / CALIBRATION BUDGET** |
| 65 | 25.12 | Number and matching semantics of timestamp-synchronized labelled calibration pairs under option 3 | **OPEN / CALIBRATION BUDGET** |
| 66 | 25.12 | Whether one official input option must be selected or several are scored separately | **OPEN — RELATED TO Q43/Q57** |
| 67 | 25.12 | Whether training is Pack-local or may pool other Packs/sensors; use of other-Pack synchronized pairs | **PARTIAL** — Q25 permits small cross-Pack discrepancy data in principle, but the official evaluation contract is unresolved. |
| 68 | 25.12 | Which physical side is Source 1 per Pack; whether both directions and Source BA₁ are scored | **PARTIAL** — both directions matter (Q4); exact A/B assignment and score partition remain open. |
| 69 | 25.12 | Required executable interface (train/predict scripts, CSV outputs, probabilities, notebook) | **PARTIAL** — notebook is expected (Q20); exact interface/output schema remains open. |
| 70 | 25.12 | Test filenames, labels and required fields | **PARTIAL** — UserLabel is expected (Q33) and experiment identity is available (Q39); exact naming/content contract remains open. |
| 71 | 25.12 | Size, position and temporal gap of held-out test interval | **PARTIAL** — one time interval expected and smaller domains may be justified (Q37); exact size/location/gap unanswered. |
| 72 | 25.12 | Sampling cadence distribution in target files | **OPEN** |
| 73 | 25.12 | Whether the planned additional Pack is labelled, paired, seven-class and usable for tuning or only final check | **PLANNED / OPEN** — Q59 is not proof of delivery or permission. |
| 74 | 25.12 | Whether cross-Pack calibration is evaluated by calibrating on Pack A and scoring Pack B | **PARTIAL** — cross-Pack calibration is a stated practical bonus (Q25/Q47); exact evaluation arrangement remains open. |
| 75 | 25.12 | Whether the same two physical chips are used across Packs and exact experiment→chip A/B mapping | **OPEN — CRITICAL** — organizer promised an experiment→sensor mapping under Q58, but no mapping table is yet recorded. |
| 76 | 25.12 | Mapping of technical p1/p2/p3 aliases to UserLabel purge/analyte/air | **PARTIAL** — semantic order is answered by Q13; exact p1/p2/p3 alias mapping remains unanswered. |
| 77 | 25.12 | Expected behavior for incomplete files: omit vs predict with reliability flag | **PARTIAL** — damaged files may be excluded if justified (Q29); output handling and metric protocol remain open. |
| 78 | 25.12 | Format/length for conceptual/hypothesis materials | **PARTIAL** — additional explanatory materials are welcome (Q49); no mandatory format/length specified. |
| 79 | 25.12 | Balanced Accuracy behavior if a class is missing despite Q42 | **PARTIAL** — all seven classes are expected (Q42); fallback scoring if this assumption fails is not specified. |
| 80 | 25.12 | Class coverage of labelled Target examples in few-shot option | **OPEN / CALIBRATION BUDGET** |
| 81 | 25.12 | Whether labelled calibration examples are excluded from BA denominator | **OPEN — CRITICAL TO SCORE CONTRACT** |
| 82 | 25.12 | Whether runtime mode is chosen by data presence or by an explicit organizer flag | **OPEN** |
| 83 | 25.12 | Whether organizers train/test both directions for each Pack | **PARTIAL** — both directions matter (Q4); exact operational split and A/B orientation remain open. |
| 84 | 25.12 | Whether unlabelled synchronized pairs from other Packs may be used when scoring one Pack separately | **PARTIAL** — small cross-Pack discrepancy estimation is allowed in principle (Q25); official limits/evaluation arrangement remain open. |
| 85 | 25.12 | Whether calibration on Pack A is used to transfer to Pack B in the official bonus | **PARTIAL** — related to Q25/Q47; exact official protocol is not recorded. |
| 86 | 25.12 | Which MOX channels are guaranteed in test; whether channel subset can vary by Pack | **PARTIAL** — selected channels must match across the two compared sensors (Q8); common pipeline across Packs (Q30); exact test-channel contract is open. |
| 87 | 25.12 | Whether temperature support can be selected by a per-Pack common-valid coverage rule | **OPEN / INTERPRETATION OF Q30** |
| 88 | 25.12 | Whether timestamps/date can support drift compensation using neighboring air files | **OPEN** |
| 89 | 25.12 | Whether environmental columns may be used on V-segments | **PARTIAL** — environmental inputs are allowed (Q10/Q38), but no information from prohibited service zones may enter target features (Q40). |
| 90 | 25.12 | Whether the described 40 Hz filter is mandatory or temperature-bin aggregation/raw values are acceptable | **OPEN** — Q58 permits common-frequency decimation but does not mandate one filter. |
| 91 | 25.12 | Whether chip temperature columns are measured temperature or programmed setpoint | **OPEN — PHYSICS/FEATURE CONTRACT** |
| 92 | 25.12 | Exact ADC limit and missing-value encodings beyond 10.4 MΩ | **PARTIAL** — above-limit values are missing (Q23); alternative encodings and exact threshold semantics remain open. |
| 93 | 25.12 | Required packaging format and whether Docker is required | **OPEN** |
| 94 | 25.12 | Internet availability during setup and whether offline wheels are needed | **OPEN** — obey local/offline requirements in formal rules; exact setup connectivity is unanswered. |
| 95 | 25.12 | Whether checkpoints/pretrained model weights must be submitted | **PARTIAL** — full retraining from raw data without ready weights is permitted (Q16); exact artifact preference is not explicit. |
| 96 | 25.12 | Required deterministic reproducibility and dependency pinning | **OPEN** |
| 97 | 25.12 | Whether model size/runtime are evaluated | **PARTIAL** — approximate runtime guidance exists (Q51); formal size/performance scoring is unanswered. |
| 98 | 25.12 | Whether submissions may be updated until the stated deadline and which version is scored | **OPEN** |
| 99 | 25.12 | Private/public repository and reviewer access details | **OPEN** |
| 100 | 25.12 | Oral final presentation and presentation time limit | **PARTIAL** — supporting materials are welcome (Q49); oral presentation format/time unanswered. |
| 101 | 25.12 | Whether organizers have a reference baseline score T | **OPEN** |
| 102 | 25.12 | Whether target files always contain complete three-phase, full V-cycle records | **PARTIAL** — semantic phases and target-eligible V-sweeps are described (Q13/Q40); completeness guarantees are not. |
| 103 | 25.12 | Whether unlabelled Source-1 files from the held-out Target time interval can be used | **OPEN / SOURCE-TARGET LEAKAGE BOUNDARY** |
| 104 | 25.12 | Whether same analyte suffixes retain identity within one Pack while differing across Packs | **PARTIAL** — Q58 confirms cross-Pack differences; within-Pack identity is the implied working assumption but has not been explicitly crosswalked. |
| 105 | 25.12 | Whether full raw-data Linux recalculation is needed vs synthetic Docker validation | **OPEN** |
| 106 | 25.12 | CPU architecture of evaluation machine (x86_64 vs ARM) | **OPEN** |
| 107 | 25.12 | Exact Python version and whether multiple dependency sets may be supplied | **PARTIAL** — broad minimum versions were mentioned verbally and formal regulations differ; exact runtime is unanswered. |
| 108 | 25.12 | CPU cores, RAM and whole-run time envelope | **PARTIAL** — approximate time guidance exists (Q51); machine specification is unanswered. |
| 109 | 25.12 | Whether evaluation temperature profile matches supplied V-cycle and how changed profiles should be handled | **PARTIAL** — informative V-sweeps are expected (Q40); exact numeric profile is the subject of Q61 and remains open. |
| 110 | 25.12 | Whether additional Q59 Pack may be used to build an unlabelled inter-chip mapping | **OPEN** — dataset delivery/provenance/use are not confirmed. |
| 111 | 25.12 | Whether multiple input options are scored separately or best score is selected | **OPEN — RELATED TO Q43/Q57** |
| 112 | 25.12 | How integrated precision/recall are aggregated across Packs and directions | **PARTIAL** — report granular and integrated views (Q46); exact aggregation formula remains unspecified. |
| 113 | 25.12 | How test files identify sensor side and whether both sensors share a folder | **PARTIAL** — sensor/experiment identity will be available (Q39); exact filename/folder format is not confirmed. |
| 114 | 25.12 | Timing, quantity and class coverage of separate unlabelled Target calibration files | **OPEN / CALIBRATION INPUT CONTRACT** |
| 115 | 25.12 | Whether all values above 10.4 MΩ are ADC-censored and how other missing values are represented | **PARTIAL** — above-limit values must be treated as missing (Q23); exact boundary/encoding details are unanswered. |

## Critical blockers for this project's current research

These are the small subset that directly prevent a compliant data contract or a valid interpretation of next-stage results:

1. **Chemical semantics and physical identity:** Q58/Q75/Q104 — explicit Pack × local analyte → substance crosswalk and experiment ID → physical chip mapping. Keep labels Pack-local until supplied.
2. **Target-eligible temperature regions:** Q60/Q61/Q76/Q91/Q109 — Q40's prohibition itself is already answered. Still unresolved: exact V limits, below-200 °C eligibility, whether Q40 covers BME/environmental/time modalities from service intervals, actual temperature semantics, and p1/p2/p3 aliases.
3. **Official score and evaluation protocol:** Q11/Q15/Q35/Q43/Q55/Q56/Q57/Q63/Q66/Q68/Q71/Q81/Q103/Q111 — BA₁/BA₂, temporal split, target-data modes, calibration budget/selection, calibration-file scoring and held-out pairing.
4. **Additional validation set:** Q59/Q73/Q110 — delivery, true chip/session independence, and permitted one-time self-check vs training/calibration/model-selection use.
5. **Signal acquisition contract (secondary but important):** Q72/Q90/Q92 — target sampling cadence, filter/resampling expectation, and ADC/missing encoding details.

**Do not reopen resolved questions as generic questions.** In particular: Q1/Q3/Q6–Q10/Q13/Q14/Q16/Q19/Q21–Q23/Q26/Q27/Q29–Q32/Q38–Q42/Q44–Q46/Q48–Q49/Q51 and the general permissions/preferences in Q2/Q25/Q36/Q39/Q47/Q52 are already answered to the extent described above.

## References

- Detailed project Q&A: `ORGANIZER_QA_REGISTER_2026-12-21.md`.
- 25.12 meeting notes: `ORGANIZER_MEETING_2026-12-25.md`.
- Applicability of the shared multi-team register: `ORGANIZER_QA_APPLICABILITY_2026-12-27.md`.
- Latest transcript reconciliation: `ORGANIZER_TRANSCRIPT_RECONCILIATION_2026-12-27.md`.
