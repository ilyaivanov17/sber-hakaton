# W0081 — provenance and applicability of cross-team organizer Q&A

**Date recorded:** 2026-12-28  
**Underlying Q&A date:** 2026-12-25  
**Source:** user-supplied table explicitly identified by the project owner as questions asked by other participating teams.  
**Status:** secondary organizer evidence; not a record of questions asked by this team and not a substitute for this team's own written protocol.

## 1. Provenance rule

The supplied rows are **not our team's questions**. They must not be represented as our questions, our implementation choices, our data properties, or our experimental results.

The answers are organizer statements. Where an answer describes general sensor/data semantics, it is useful as shared technical guidance. Where it describes another team's hardware, files, split, interface, or validation set, it remains specific to that team's setup unless independently confirmed for our project.

Keep this record separate from project-owned organizer answers, especially W0075. If a cross-team answer appears broader than a later project-specific answer, the project-specific written boundary controls our official evaluation path.

## 2. Shared technical clarifications useful to our engineering

- **Service zones:** do not use data from service zones. The answer explicitly says the restriction applies to BME688 channels as well as MOX, because later instrument-construction changes may alter service-zone dynamics.
- **V-sweep boundaries:** identify the informative sweep from the temperature peak immediately before the minimum, through the minimum, to the next peak. The stated temperatures are approximate and Pack-dependent; use the temperature profile, not a fixed-time crop.
- **Full V-sweep support:** the entire available temperature range within the valid V-sweep may be used, including values below 200 °C. Do not impose a 200 °C or 175 °C cutoff based on these answers.
- **ADC censoring:** a channel value at the ADC limit is invalid/censored. This does not invalidate the entire temperature interval or other independently valid channels; preserve the sample position and mask the censored channel value.
- **Three semantic segments:** the answer permits V-sweep data from purge/air, analyte, and post-analyte air segments for transfer-model construction. An analyte response relative to the two air sweeps is explicitly described as permissible.
- **Phase order:** the answer confirms p1, p2, p3 correspond to purge, analyte, air, respectively. Treat this as corroborating organizer evidence; retain the project's own phase-label contract and validation.
- **Incomplete files:** the answer considers prediction with a reliability flag, while separately listing unreadable files, a good handling approach. This is a recommendation from another team's interface discussion, not a binding output schema for our submission.

These points are consistent with the project's current service-zone/V-sweep design notes. They do not prove that our executable Q40 event mask is complete or validated.

## 3. Other-team-specific details — do not silently import

| Topic | What the other team was told | Treatment in our project |
|---|---|---|
| Chip directions | Both A→B and B→A would be evaluated | Not evidence of our own sensor identity, direction roster, or Pack coverage. Follow our own experiment matrix. |
| Train/predict interface | Two commands; probabilities may be retained; Python function/notebook optional | Interface precedent only. Check our adapter contract separately. |
| Test filenames | Existing naming retained without class name; UserLabel present, temperature segmentation preferred | Do not infer our hidden-file naming or metadata schema from this answer. |
| Holdout selection | Several files chosen arbitrarily | Does not establish our holdout policy or justify random splitting in our experiments. |
| Sampling rate | 10 or 20 Hz; the other team observed higher BA at 20 Hz | Not our measured performance evidence. Preserve native cadence and document any resampling; do not claim a 20 Hz benefit for our model. |
| Extra Pack | A 28.12 Pack with 13 classes, different chips, similar substances | Not evidence that this Pack is available to us or authorized for our tuning/model selection. |
| Physical chip map | Their listed experiment IDs were grouped into two physical sensors | Do not copy their experiment-to-chip mapping into our manifests. |
| Class presence | Their held-out files were expected to contain all seven classes | Does not establish class presence in our own evaluation cohort. |
| BA1 on sensor 1 | The answer row supplied here does not answer whether held-out sensor-1 BA1 enters the score | Keep this item open unless answered in our own project record. |

## 4. Calibration answers and boundary with W0075

The other team received these answers:

1. **Unlabeled target calibration:** reserve some measurements for calibration; interpret all remaining files one at a time, as if they arrive sequentially.
2. **Labeled target examples:** the team may select synchronized labeled measurements from the Pack; selected examples are excluded from BA.
3. **Synchronized pairs:** synchronized twins can be matched by start time; five pairs were described as a good amount, preferably concentrated on one or two analytes rather than five.
4. **Cross-Pack bonus:** a small synchronized-pair sample from one Pack may be used to estimate chip shift for another Pack in the context of that team's bonus question.

These are valuable design precedents, but do not override the project-specific W0075 clarification: our official evaluation input is one Pack with a calibration portion and remaining unlabeled/untimestamped measurements. W0075 explicitly narrows the earlier broad cross-Pack interpretation for our official evaluation path. Do not use other Packs' pairs or a cross-Pack chip-difference table in our official adapter unless our organizers separately authorize it in writing.

The answer that all options should be submitted and the team should identify the expected best option is also consistent with the separate W0075 project record. Continue to rely on W0075 for our submission requirements.

## 5. Required documentation discipline

- [ ] Keep cross-team Q&A in this supplemental record, not in the project-owned question log.
- [ ] Do not attribute other-team implementation decisions, score observations, or physical chip maps to our team.
- [ ] Preserve W0075's one-Pack official evaluation boundary.
- [ ] Keep the BA1-on-sensor-1 scoring question open until our own organizer record resolves it.
- [ ] Treat the extra 13-class Pack and its tuning permission as unconfirmed for our project.
- [ ] Do not relax W0036/W0045 or initiate real-data operations based on this cross-team table.

## 6. Safety and experiment status

This is a documentation/provenance correction only. No raw Pack, Target data, cache, model, or experiment was accessed or changed. No training, inference, calibration, evaluation, or metric computation was run. W0036 and W0045 remain OPEN.

## 7. Additional cross-team calibration answers received 2026-12-28

The project owner supplied two further rows from the same 25.12.2026 cross-team Q&A table and explicitly confirmed they are **general answers to other teams' questions**, not questions asked by our team:

- For labeled Sensor-2 calibration, **air plus two analytes** was described as the upper-bound option.
- Calibration examples are excluded from BA. A set of 14 examples dominated by air, with a couple of examples from one or two analytes, was considered acceptable; taking two examples of every analyte was discouraged.

These answers may inform conservative design discussion, but they do not establish our team's exact calibration quota, do not authorize a broader data scope, and do not replace W0075. In particular, W0075 remains the controlling one-Pack official evaluation boundary. Do not import the other team's reported score changes or class/sample composition as our own evidence.

## 8. Additional cross-team interface and chip-direction answers received 2026-12-28

The project owner supplied three more rows from the same 25.12.2026 Q&A table and explicitly stated that these are **general answers to other teams' questions**, not questions asked by our team:

- **Explicit run-mode key:** organizers said they are prepared to launch the solution by a key and asked teams to describe this. This is interface guidance for the team that asked. For our code, keep the run mode explicit and document the CLI contract; do not infer mode from the incidental composition of supplied files. The exact accepted key/value syntax for our submission still needs to be checked against our own adapter requirements.
- **Both chip directions:** the other team was told that both directions would be evaluated in each Pack. This is consistent with the project's engineering matrix requiring A→B and B→A, but is not independent proof of our physical sensor-ID mapping or of the official scoring roster. Retain both directions in our internal transfer validation and verify chip identity from our own source.
- **Cross-Pack synchronized pairs:** organizers advised against using unlabeled synchronized pairs from the other three Packs to construct a chip-difference matrix for the Pack currently under evaluation, because that setup is not sufficiently similar to the practical calibration procedure. Treat this as additional evidence against cross-Pack pair calibration. It does not relax W0075; the official path remains one Pack with its own calibration portion and remaining unlabeled files.

These are secondary, cross-team clarifications. They do not grant permission to access other Packs during official evaluation, do not establish a fixed calibration quota, and do not resolve BA1 scoring or the physical experiment-ID-to-chip mapping for our project.
