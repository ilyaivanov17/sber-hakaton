# Organizer transcript reconciliation — supplied 2026-12-27

**Source:** long ASR transcript pasted by the project owner in the conversation on 2026-12-27.  
**Important limitation:** the audio was not available for independent listening. ASR defects, misheard technical words and missing speaker turns remain possible. The text clearly contains two separate meeting fragments and must not be treated as one continuous recording.

## Fragment A — Q38–Q59 (25.12 meeting)

The transcript starts mid-conversation, proceeds through questions 38–59, and ends with a meeting sign-off. It aligns with the 25.12 meeting record.

### Reconciled answers

- **Q38 (BME):** permitted to use, but organizer considers BME data weakly informative and did not verify coverage/validity during their own modelling. Columns are expected in many files but may be missing, zeroed or deliberately removed. A hard BME dependency is not acceptable. This supplements Q18's suggestion to treat humidity approximately constant within a cycle; it does not prohibit features from BME.
- **Q39 (sensor identification):** the input will include experiment identity or equivalent metadata sufficient to determine the sensor type, because the correct source→target transformation depends on knowing the incoming sensor. This answers identification availability, not the physical chip crosswalk promised separately under Q58/Q75.
- **Q40 (service zones):** only informative V-shaped cooling/heating passes are eligible for target-model training and demonstration. The intended informative sweep is approximately high temperature (~395–400 °C) down toward ~175–200 °C and then back to high temperature. Gas replacement, the ~300 °C hold, short transitions such as 390→295→300→390, and other unstable service sections are explicitly non-target regions. They may be inspected for understanding, but must not contribute target features. This is a confirmed prohibition, not an open permission question.
- **Q41 (official vs new chips):** official competition check is expected to use the same supplied datasets with an internally held-out part. The organizer values checking a new physical chip as a separate practical challenge. At that time an additional paired set was being collected; one chip might be previously seen and the other new.
- **Q42:** all seven classes, including air, are expected in each test Pack.
- **Q43:** no final answer; organizer deferred until consultation with a colleague.
- **Q44:** zero BME values mean no data; one batch can mix valid BME and missing/zeroed BME files.
- **Q45:** files will be provided Pack-by-Pack, not mixed among Packs.
- **Q46:** provide per-Pack/per-scenario metrics and confusion matrices, as well as an integrated summary. This is a reporting preference, not the official score aggregation formula.
- **Q47:** calibration pairs are provided separately and belong to the same Pack/dataset being evaluated. A method that can calibrate from another Pack is an additional practical advantage. The transcript does not settle whether calibration samples are included in BA or excluded, nor the exact budget.
- **Q48:** approximately 100 or more files are expected. Handling smaller batches is considered an advantage.
- **Q49:** include explanatory materials, concepts, hypotheses and validation evidence; the jury is multidisciplinary.
- **Q50:** no final OS answer; organizer expected to find a way to run solutions in familiar environments. Formal regulations remain controlling.
- **Q51:** around 10 minutes is not critical; up to roughly 30 minutes was described as reasonable. This is guidance, not a fully specified hardware/runtime contract.
- **Q52:** three input modes were described: Target Pack alone; Target Pack plus labelled Target examples; Target Pack plus labelled examples with timestamps for synchronization. Preference order favours Pack-only, then labelled examples, then timestamp-synchronized pairs. This is an operational preference, not a final scoring decision.
- **Q53:** organizer explicitly said they lacked the expertise to diagnose Source–Target gap causes.
- **Q54:** organizer described a thermospectral/physics-informed concept based on temperature-dependent conductivity patterns and chemical properties, while stating that no ready analytical model exists. Treat as research inspiration, not a required method or confirmed solution.
- **Q55:** no formula supplied; organizer promised to clarify common scoring methodology.
- **Q56:** labelled Source sensor-1 data are used for transfer training; additional input may be unlabelled Target pack, labelled Target examples, or labelled examples with timestamps. "Data for checking will be taken from one folder" does not define the exact calibration/evaluation split.
- **Q57:** no exact calibration budget or official mode; organizer deferred to a unified procedure and promised to return around 28.12.2026.
- **Q58:** Analyte_1…6 numbers can mean different chemicals in different folders. The organizer said experiment→sensor mapping would be added. Common-frequency decimation is allowed. The p1/p2/p3-to-UserLabel mapping was not answered in this fragment.
- **Q59:** organizers would try to prepare a new synchronized dataset for self-check around 28.12, possibly with one known chip and one new chip, and send it by email/Telegram. This was a plan, not a guaranteed delivery. Permitted use and independence were not specified.

## Fragment B — Q18–Q34 (earlier meeting, corresponding to the 21.12 register)

After Fragment A's explicit sign-off and a fresh meeting introduction, the transcript restarts and answers earlier questions 18–34. The numbering and statements align with the 21.12 register. Do not assign Fragment B to the 25.12 session simply because it appears later in the pasted concatenation.

### Reconciled answers / detail

- **Q18:** organizer's initial engineering view was that humidity within the same cycle should be approximately constant because the same air is used for pre/post purge and analyte flow. Q38 later clarifies that BME may still be used, but its signal is weak/unreliable and not guaranteed.
- **Q19:** all target files are supplied together for assessment, but an operationally robust system should ideally interpret a single measurement without requiring batch statistics from other files.
- **Q20:** expected submission format is a notebook. The team is expected to choose a small number of calibration examples from the supplied data when using a calibration scenario; remaining files are interpreted without knowing their paired Source responses. Exact official split and input/output contract remain open.
- **Q21:** no restriction on public libraries if the final solution runs locally.
- **Q22:** duplicate rows in Packs 2/3 may be removed. Higher-temperature coverage differs because earlier hardware/stabilizer revisions could not heat some sensors as high; compare over observed common support, without extrapolation.
- **Q23:** values that exceeded the ADC range were not actually measured and must be excluded/treated as missing.
- **Q24:** organizer expected one held-out time interval but did not give its exact size or placement. Smaller time domains and separate models may be proposed with rationale. The organizer explained possible drift through gradual relaxation/annealing of the deposited sensor material under repeated heating; calibration intervals of about 1–3 days were described as operationally tolerable, not as a competition split rule.
- **Q25:** building an inter-chip discrepancy function using other Packs is formally allowed, but organizers prefer the smallest possible sample volume. For practical operation, calibration from a small number of samples in the same Pack is preferred; success with data from another Pack is a bonus.
- **Q26:** concentration may vary slightly across repeats because liquid analytes evaporate more as temperature rises; the effect may be more relevant for lower-boiling substances.
- **Q27 — correction to the previous register:** organizer directly agreed that post-Air differences can be due to residual analyte/carryover ("Так и есть"). Mark as answered. It remains inappropriate to claim that carryover is the only cause in every sample without local evidence.
- **Q28:** organizer asked the team to supplement the question with an example; this remains unanswered.
- **Q29:** damaged/distorted files may be excluded if a concrete, reproducible reason is documented.
- **Q30:** preprocessing and model architecture should be common across all four Packs.
- **Q31:** missing R11/R12 measurements are related to ADC limit.
- **Q32:** organizer did not pre-clean the dataset; it was provided as-is.
- **Q33:** UserLabel is expected to be present, but the organizer recommends separating phases using the temperature profile/peak rather than relying on labels alone.
- **Q34:** organizers had tried mixture discrimination on other chips, not on the exact supplied chips. This is contextual background, not a defined requirement for the seven-class task.

### Additional sample-count remark

At the end of Fragment B, a question about test size was answered approximately: about 100 files or more, and less than roughly 15 measurements was said to degrade recognition quality. The ASR does not make the denominator of "15" fully clear (per class, analyte, experiment or another unit). The later Q48 answer more clearly states an expected batch of at least about 100 files. Do not infer a firm minimum of 15 per class.

## Corrections to the previous documentation state

1. Q27 is **ANSWERED**, not open/partial: carryover/residual analyte was accepted by the organizer as an explanation for post-Air differences.
2. Q40 is **ANSWERED as a hard target-use restriction**. The open issues are numerical V-cycle bounds and the lower-temperature rule (Q61), modality scope for BME in service regions (Q60), and physical p1/p2/p3 aliases (Q76); do not ask again whether service zones are allowed.
3. Q39 is **ANSWERED for sensor-side identification metadata**. The still-missing item is the actual experiment-ID-to-physical-chip mapping promised in Q58 and queried in Q75.
4. Q47 is **PARTIALLY ANSWERED**: calibration pairs are separate and from the Pack being evaluated; cross-Pack calibration is a bonus. Exact number, selection and whether these files count in BA remain open.
5. Q52's three possible input options and preference ordering are already explained; only the official scored mode/multiple-track policy remains open (Q43/Q57/Q66/Q111).
6. Q13 semantic phase order and Q33 availability of UserLabel are not to be re-asked. The physical p1/p2/p3 alias mapping is a distinct unresolved question (Q76).
