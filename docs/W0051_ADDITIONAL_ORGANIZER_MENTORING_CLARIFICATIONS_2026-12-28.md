# W0051 — additional organizer mentoring transcript: operational data and evaluation clarifications (2026-12-28)

**Source provenance**
- Source: Russian speech-to-text transcript pasted by the project owner in this ChatGPT conversation on 2026-12-28.
- The pasted transcript does not state the meeting date/time, speaker identity, recording URL or transcript-generation method. Audio was not supplied or independently replayed.
- Treat all meeting statements below as **oral organizer clarification**, not a formal amendment to the Regulation or Challenge. Preserve ambiguity where the ASR wording is unclear. No new Q-number is assigned.
- This is an additional mentoring-session fragment. It overlaps thematically with W0046/W0050, but should not be assumed to be the same recording or source segment.

## 1. Target evaluation and adaptation regimes

The organizer stated that the complete target-sensor file batch is expected to be made available together and that evaluation quality is assessed over the batch (e.g. confusion matrix / aggregate metrics). Separately, the organizer prefers an operational solution that can classify each measurement independently.

The organizer explicitly said that unlabeled target-sensor data may be used for training/adaptation. A few-shot scenario was also described: select a small number of synchronized target files with known analyte labels, calibrate/learn a mapping, then evaluate the remaining files. The fewer labeled calibration files required, the better. A mapping estimated from paired data in other Packs was described as formally possible, while calibration using a small number of examples from the same target Pack was presented as closer to the intended practical scenario.

**Project interpretation (not a formal scoring rule):** keep three information regimes distinct in all future protocols and reports:
1. **Zero-shot:** no target examples used for fitting/adaptation.
2. **Unsupervised target adaptation:** unlabeled target batch may be used, with a precisely declared split and permitted operations.
3. **Few-shot calibration:** a declared small labeled target calibration subset is used; scored evaluation records must be disjoint from calibration records.

The transcript does **not** specify the official scored regime, exact calibration count/selection, whether calibration examples are excluded from the score, an authorized independent evaluation interface, or the exact target data-access procedure. Permission described orally does not close W0036 gate 2 or authorize a run under the current hold.

## 2. BME688 / humidity

- The organizer's team installed BME for temperature/humidity monitoring but did not use it in its model.
- BME fields were described as optional bonus inputs if they improve quality; presence in the test system is not guaranteed.
- The organizer described one setup where the auxiliary sensor failed and zero values were inserted so acquisition could continue.
- In response to a question, humidity within a thermal cycle was described as approximately constant because the same atmospheric air is purged through the system. This is a rough oral assumption, not a validated physical law or guaranteed property.
- The organizer did not prescribe a single correct treatment of phase differences and said available information may be used.

**Decision:** BME must remain optional. Model/inference must have a defined fallback when fields are absent, zero-filled, incomplete or unreliable. Constant-within-cycle and phase-difference treatments may be compared only under an approved future protocol; do not encode the oral assumption as a universal correction.

## 3. Pack_2 / Pack_3 duplicate rows and acquisition frequency

The organizer confirmed that some Pack_2/Pack_3 CSV rows were duplicated because an attempted increase in polling frequency did not actually increase the sensor sampling frequency. The suggested handling was to remove duplicate rows by Timestamp, retaining singleton records.

**Decision:** add duplicate-Timestamp detection and a documented de-duplication policy to the data contract. Do not silently alter the provided baseline pipeline or raw source files. Before implementation, define whether duplicate timestamps with conflicting channel values are rejected, adjudicated or handled by a deterministic rule; the transcript only clearly supports removing repeated rows while retaining singleton observations.

## 4. Temperature support and hardware limits

- Some experiments/sensors reach only approximately 370 °C, while others reach approximately 390–395 °C.
- The organizer attributed this to hardware limitations in earlier stand revisions, including current-regulator/heating-power limitations.
- For sensor-to-sensor comparison, use the common overlapping temperature support. Use the widest range available where both sensors have support; if one side lacks the higher-temperature region, compare only over the shared region.

**Decision:** explicitly distinguish the native per-record temperature support from the common support used for paired comparison. Do not extrapolate one sensor to the other's unsupported range. Keep the existing baseline pipeline documented as supplied; implement any common-support wrapper as a separately versioned decision after the W0036 hold is lifted.

## 5. ADC saturation sentinel

The organizer confirmed that resistance values above the ADC measurement limit that were replaced with 10_400_000 are invalid/unmeasured values, not genuine resistance readings.

**Decision:** treat the sentinel as invalid/missing in any future approved data contract and validity mask. Do not interpret it as a physical resistance value or feed it as an ordinary numeric observation. The transcript does not specify whether other sentinel values exist.

## 6. Temporal drift and split strategy

- The organizer described a 2–3 day drift associated with relaxation/annealing of sensor material under repeated thermal cycling, with thermistor/heater characteristics changing over time.
- Temporal splits were said to be allowed. The team may justify shorter temporal domains/intervals.
- The organizer suggested the eventual test may be one temporal segment, but did not confirm exact dates or a fixed test interval.
- An alternative testing interval may be considered if justified.

**Decision:** future evaluation design should compare random and temporal splits as separate diagnostics, document drift evidence and the rationale for the selected split. Do not infer hidden-test dates or claim that a particular time window is official.

## 7. Common preprocessing/model policy and file exclusions

- Organizer expectation: preprocessing parameters and model architecture should be common across all four Packs because the data come from the same sensors; per-Pack parameter tuning is undesirable.
- Dataset was described as supplied without prior cleaning.
- Individual damaged/outlying files may be excluded, but each exclusion must be justified and explained.
- Tools/libraries may be selected by the team, provided the final solution runs locally.

**Decision:** keep one common preprocessing/model configuration across Packs unless a documented, organizer-approved exception is obtained. Maintain an auditable file-exclusion ledger with objective evidence, reason, affected IDs and impact. Do not equate unusual values with corruption without evidence.

## 8. Concentration, replicates and physical interpretation

- Repeated liquid-analyte concentration may vary slightly. The organizer explained that analytes are delivered through an aperture and evaporation can change with temperature, especially for lower-boiling substances.
- Concentration is intended to be roughly similar, not guaranteed identical.
- The initial air-purge signal may be close to the analyte signal, while post-experiment air may differ substantially.

**Decision:** do not assume repeated measurements are physically identical or that purge and post-air baselines are interchangeable. Preserve replicate, phase, time and temperature context. This is consistent with investigating phase-residual representations, but does not itself prove that any representation improves transfer.

## 9. Additional statements with unresolved meaning

- Expected test size was described as “around 100 or more” files; this is an estimate, not a guaranteed count.
- Whether all seven classes/all repeats are present was not answered clearly in this transcript.
- UserLabel was mentioned as potentially available; the speaker recommended using temperature to identify/split phases. This does not establish a new authoritative label mapping or override the existing phase-contract review.
- The organizer said mixtures may be separable from individual substances and concentration differences may be distinguishable on other chips, but did not confirm this specifically for the supplied chips.
- Balanced Accuracy formula/aggregation was not resolved; the speaker said a later answer would be provided in a shared table. Do not infer the official score formula from this meeting.
- The expected output was recalled as a notebook, but the exact interface (one notebook vs scripts, automatic split behaviour) was not fully specified.
- A question about whether temperature-dependent conductance on cooling behaves the same was not understood; no answer was obtained.

## 10. W0036 impact and prohibited conclusions

This transcript adds useful oral operational guidance, but does not close any W0036 gate:
1. Q40 still lacks validated event-level labels and a reproducible eligibility mask tied to real file hashes and exact Timestamp boundaries.
2. An independent organizer-authorized Target evaluation path is still not established.
3. Full preregistration of folds, uncertainty, compute budget, success/failure rules and target-information regime is still required.
4. Real execution compute budget remains to be measured under an approved protocol.

Until all four gates are formally closed, continue to prohibit real-data preprocessing/cache rebuild, real training/inference, Target access/calibration/transform fitting, Source OOF and new experiments. W0047 raw phase builder remains Q40_UNVERIFIED and target_feature_eligible=false. No experiment ID or performance metric is assigned by this documentation update.

## 11. Required follow-up evidence

1. Obtain the dated recording or organizer-published transcript/Q&A entry and verify the ASR wording, especially duplicate Timestamp handling and ADC sentinel semantics.
2. Obtain an official statement specifying the scored target-information regime, calibration count/exclusion policy and independent evaluation procedure.
3. Obtain timestamp-bounded Q40 positive/negative event examples with raw-file SHA-256, Pack/sensor/measurement/phase identity and independent review.
4. Obtain exact test-period/class-coverage and scoring/aggregation clarification.
5. Only after the W0036 gates close, translate the operational clarifications into versioned data-contract and preprocessing decisions; retain the original provided baseline unchanged.

**Scope of W0051:** documentation/provenance only. No raw CSV, cache, labels, annotations, checkpoints, sample-level features or predictions were accessed. No source code or tests were changed or run. No Git staging, commit, push, merge or PR was performed.
