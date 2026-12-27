# W0046 — organizer transcript supplement: Q40, evaluation input and remaining protocol questions

**Recorded:** 27.12.2026 (date the owner supplied this additional ASR transcript)
**Source provenance:** owner-provided Russian ASR transcript in the current conversation. It contains overlapping Q38–Q59 material already represented in the existing organizer answer register, plus a further mentoring-session fragment that revisits earlier questions. The exact meeting date/time of that additional fragment is not stated in the transcript. The audio was not independently replayed.
**Purpose:** preserve only organizer statements with direct relevance to MOX; distinguish clarified rules, permitted options, unresolved scoring/protocol questions, and future promises. Do not manufacture new Q numbers for the repeated segment.

## 1. Q40 — target-feature eligibility: semantic rule clarified

The organizer's verbal explanation is now more specific than the earlier short summary:

- The measurement sequence remains `purge → analyte → air` (`UserLabel`, Q13). Each semantic phase is associated with an informative V-shaped thermal sweep: cooling from a high-temperature region of approximately 395–400 °C toward a low-temperature setpoint region, followed by heating.
- The spoken low setpoint was approximately 175 °C; the speaker explicitly noted that the hardware did not always reach it. This is a description of the measurement programme, **not** an organizer-issued universal numeric lower cutoff. Do not convert 175 °C into a hard feature boundary or invent another universal cutoff.
- Target features and target demonstrations must use the informative V-shaped cooling/heating portions. Gas replacement/displacement periods, unstable service transitions, the approximately 300 °C hold, short transition loops such as `390 → 295 → 300 → 390`, and the transition from a 300 °C service segment toward the next high-temperature sweep are service/non-stabilized regions. They may be inspected separately to understand the apparatus, but must not be used by the target model or target demonstration.
- The organizer described these service portions as deliberately non-repeatable because flow/replacement behaviour (including purge speed) can vary. Predictive signal in those sections is not a valid competition feature source.
- Ordinary monotonic cooling/heating legs of the informative V-sweep still pass through the vicinity of 300 °C. Do not blanket-delete a fixed temperature band such as 295–305 °C; exclude service events/segments, not valid V-sweep crossings.

**Status:** organizer-level semantic scope is now clarified sufficiently to update the feature contract. Exact sample/timestamp boundaries, an event-mask algorithm, and a labelled event-level validation set were not supplied. Therefore implementation-level Q40 eligibility is **not yet validated** and W0036 gate 4 is not automatically closed. PT-005's 295–305 °C / 2.5 s thresholds remain engineering settings, not organizer limits.

## 2. Further confirmed/clarified operating facts

### BME688 / Q18, Q38, Q44

- BME688 fields may be used, but are weakly informative in the organizer's experience and were not part of their own MOX model development.
- The organizer did not give a scientifically validated formula for BME humidity. An earlier answer described humidity as plausibly near-constant during a cycle because the same air stream is used; the later clarification explicitly did not prohibit using available phase-to-phase differences or other BME fields. Treat such features as optional hypotheses, not a mandated physical correction or a guaranteed source of gain.
- BME values may be missing, zero-filled when the auxiliary sensor is unavailable, or otherwise unreliable. The solution must continue to work when BME fields are absent/all-zero; do not make BME a hard dependency.

### File/batch and test organisation / Q19, Q20, Q41, Q42, Q45, Q48

- The complete target Pack is expected to be provided as a batch for evaluation; test files are separated by Pack, not mixed across Packs. The expected target batch size was described as about 100 files or more.
- The evaluator may score the complete set, but the organizer explicitly values a solution that can interpret each incoming measurement independently in practical operation. Do not assume that batch-level target statistics are required for per-file inference. Any batch-derived adaptation must be an explicitly declared permitted mode, not a hidden dependency.
- The competition evaluation was described as using the same four provided Pack datasets with an internally withheld portion. Evaluation on physically new chips was described as a separate practical/generalization scenario, not the stated official contest dataset.
- Every test Pack is expected to contain all seven classes, including `air`.
- A Jupyter Notebook is the expected submission/run artifact. The team is responsible for making its own train/test split; the organizer did not promise to provide the team's split lists.

### Calibration / target information modes / Q2, Q25, Q47, Q52, Q56, Q57

The organizer described three possible target-input regimes:

1. Target Pack to classify only (highest operational preference / best case).
2. Target Pack plus a few labelled examples from the target sensor.
3. Target Pack plus labelled target-sensor examples and timestamps for synchronization with Source examples.

The stated preference is (1), then (1+2), then (1+3). These are different information regimes and must not be merged into a single reported metric. The transcript does not give a definitive official-score rule choosing among them.

- Synchronized calibration pairs, when supplied, are to be provided separately and come from the same Pack/dataset being evaluated. The organizer prefers a method that can use fewer such pairs; successful transfer using pairs from another Pack is an additional practical advantage.
- A label-free cross-sensor discrepancy/reference table built from synchronized pairs in other Packs was verbally allowed, but the organizer said to minimize the amount of data used to construct it. No numeric sample cap was specified.
- The exact allowed number/selection of labelled or synchronized calibration examples, whether calibration examples are excluded from scored BA, and which of the three modes determines the official result remain unresolved (Q43/Q55/Q57). Do not infer the official score mode from the permission to research these modes.

### Sampling frequency / Q58

- Harmonizing sampling frequency by downsampling to a common lower rate was explicitly allowed; downsampling to the lowest relevant acquisition frequency was discussed as a reasonable simple option.
- The organizer did not specify an anti-aliasing filter, resampling algorithm, or exact target frequency. Those remain engineering choices that must be documented and kept common across Packs.
- `Analyte_1…Analyte_6` suffixes remain Pack-local and may refer to different chemicals across Packs.
- Experiment ID or equivalent metadata is expected to identify sensor type. The transcript says the organizer would add/clarify experiment-to-physical-sensor information, but does not itself deliver a verified exp150/151/... → physical A/B mapping. Do not infer the physical A/B mapping or p1/p2/p3 aliases from the new transcript.

### Other clarifications / Q26, Q29, Q30, Q32, Q51, Q53, Q54

- Repeated liquid-analyte measurements may have small concentration changes associated with temperature; do not assume concentration is exactly invariant across repeats.
- Individual corrupted/distorted files may be excluded when the exclusion is demonstrated and justified.
- Preprocessing and model settings are expected to be common across all four Packs; Pack-specific tuning is not the intended protocol.
- The organizer stated that the distributed dataset had not undergone prior cleaning and was provided as collected. Any exclusions therefore need a reproducible technical justification.
- Around 10 minutes was called non-critical; a runtime on the order of tens of minutes (roughly up to 30 minutes in the discussion) was described as reasonable. This is guidance, not a formal hardware/resource limit.
- On the question of why Source performance may differ from transfer performance, the organizer explicitly said they lacked the expertise to attribute the cause among physical factors. This is not evidence for any one mechanism.
- The organizer mentioned a physics/thermospectral research direction: temperature-dependent conductivity/response patterns might relate to chemical properties. They do not currently have a validated analytical model or catalogue of activation signatures; this is a research analogy, not a prescribed algorithm.

## 3. Additional hidden dataset promise / Q59

The organizer said they would **try** to prepare an additional synchronized dataset involving two other physical chips and distribute it to all teams for self-checking. The transcript does not confirm that the dataset was actually delivered, that it is guaranteed, or that it is the official competition test set. Treat this as a future promise only. It is not yet an independent evaluation asset and cannot close W0036's independent-validation gate until received, inspected for provenance/permissions, and explicitly designated for a one-time evaluation.

## 4. Questions that remain open

| Topic | Current state | Do not assume |
|---|---|---|
| Q43: which information regime is used for official scoring | Awaiting organizer clarification | That teams may submit/select the best of multiple modes for official T |
| Q55: exact `BA1` / `BA2` aggregation and Pack weights | Awaiting organizer clarification | Equal Pack weighting, pooled predictions, or a particular average |
| Q57: exact calibration count, selection, Pack constraints and official-scoring treatment | Awaiting organizer clarification | That “a few” means exactly five, or that calibration samples are excluded from BA |
| Q50: Windows/Ubuntu evaluation environment | No final confirmation in this transcript | That Windows execution is guaranteed or that Ubuntu is already tested by this team |
| Q58: physical experiment-to-A/B mapping and p1/p2/p3 mapping | Experiment metadata is expected; exact mapping not supplied here | Any physical A/B mapping or p1/p2/p3 alias inferred from ordering |
| Q40: executable event boundaries | Semantic rule clarified; exact boundaries/labelled intervals not supplied | A universal temperature threshold or that the current PT-005 selector is a complete service-event detector |
| Q59: extra two-chip dataset | Organizers said they would try to prepare it | That the dataset exists, is delivered, or is an official test set |

The recording also does not give a complete quantitative answer to the general cooling-versus-heating hysteresis question beyond identifying the named short service loop and other non-stabilized transition regions as non-target service segments.

## 5. Consequences for current MOX work

1. Q40 no longer needs another broad organizer question about whether service/gas-replacement zones are target-eligible: the answer is no. The next design task is to translate the qualitative rule into an auditable event/phase eligibility contract without pretending that exact numeric boundaries were supplied.
2. Any future target input adapter must accept a complete Pack batch while preserving deterministic per-file inference. If batch-level adaptation is tested, register it as a separate information regime.
3. Keep BME optional and test explicit absent/all-zero fallback.
4. Keep strict zero-shot, target-unlabelled adaptation, labelled few-shot and synchronized-pair adaptation as separate modes. Do not choose an official score mode until Q43/Q55/Q57 are answered.
5. Keep Pack-local chemistry and common all-Pack preprocessing/model settings. Frequency harmonization is permitted but must be explicit.
6. If the promised two-chip dataset arrives, quarantine it from model tuning and reserve it for a predeclared one-time independent self-check unless the organizer explicitly states otherwise.

**Authorization:** this supplement is documentation/protocol clarification only. W0036's eight gates remain mandatory. No implementation, tests, preprocessing change, cache build, training, inference, calibration, transform fitting, Target access or experiment is authorized by these answers.
