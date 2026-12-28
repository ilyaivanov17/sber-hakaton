# Remaining organizer clarifications — MOX / W0046–W0073 / 2026-12-28

## W0073 status update — Q40 boundary request narrowed (28.12.2026)

The organizer has now confirmed the temperature-extrema definition: peak immediately before the minimum → minimum → next peak; service-zone exclusion applies to all channels, including BME688_H. Therefore the general Q40 semantic question is closed and must not be repeated.

Only the optional request for **annotated edge-case examples** remains useful for validation: incomplete/ambiguous sweeps, adjacent service transitions, multiple extrema/noisy extrema, and ADC-censored low-temperature regions. This is not a blocker to the semantic interpretation itself, but implementation validation remains an engineering gate. See `docs/W0073_ORGANIZER_QA_SUPPLEMENT_2026-12-28.md`.


**Status:** draft for the team's own Google Docs/organizer register; not sent. This list was distilled only from unanswered or incompletely resolved points in the newly supplied transcript. It does not revive archived questions from the shared multi-team table.

## Priority 1 — official score aggregation (Q55)

**Why it matters:** BA₁/BA₂ and Pack weighting determine the actual competition KPI. We must not optimize an assumed average or pooled score.

**Draft wording:**

> Please confirm the exact calculation of the official score T = 100 × (BA₁ + BA₂). For each transfer direction, is Balanced Accuracy first calculated separately for each Pack and then averaged with equal Pack weights, pooled over all predictions, or aggregated in another way? Please specify the order of averaging and provide a small numerical example with four Packs and unequal sample counts. Are same-sensor controls included in the official score or reported only as diagnostics?

## W0075 — answered: submit all supported options; one-Pack evaluation input

Organizers recommend submitting all supported options and stating which one the team expects to score highest. The evaluation input is described as one Pack with a small calibration portion and remaining unlabeled, timestamp-free measurements. The earlier proposed use of other Packs' synchronized pairs to build a cross-Pack chip-difference table was rejected for this evaluation setup.

Do not re-ask whether the team must choose only one option in advance. Remaining narrow clarifications:
- Are the supported options scored and reported separately, and how are their scores compared/aggregated?
- What is the exact calibration count and composition for each option?
- Is any cross-Pack-derived information permitted at all in the official path, or is the one-Pack boundary absolute?

Full record: `docs/W0075_ORGANIZER_EVALUATION_PROTOCOL_SUPPLEMENT_2026-12-28.md`.

## Priority 2 — remaining scoring/calibration details (W0075)

**Already answered:** submit all supported options and state which the team expects to score highest; evaluation input is one Pack with a small calibration portion plus remaining unlabeled, timestamp-free measurements. Do not ask whether only one option must be selected in advance.

**Remaining draft wording:**

> For reporting, will each submitted option be scored separately, and how will the results be compared or aggregated into the official score? Please specify the exact calibration count and composition permitted for each option, and confirm whether calibration examples are excluded from the scored Balanced Accuracy. Does the one-Pack input rule prohibit all cross-Pack-derived calibration statistics in the official evaluation path?

## Priority 3 — physical sensor and phase mapping (Q58 follow-up)

**Why it matters:** experiment ID is expected to identify sensor type, but the transcript says the physical mapping would be added later and does not provide it. Semantic `UserLabel` phase order is known; the physical p1/p2/p3 alias map is not.

**Draft wording:**

> Could you provide a machine-readable mapping from each experiment ID (exp150, exp151, exp161, exp165, exp167, exp168, exp171, exp172) to the physical sensor/chip designation used in evaluation? Could you also provide the explicit mapping, if one exists, between the three signal-processing phase aliases p1/p2/p3 and semantic UserLabel phases purge/analyte/air? We will continue to use semantic UserLabel order unless this alias mapping is explicitly confirmed.

## Priority 4 — Q40 labelled boundary examples (narrow follow-up only)

**Why it matters:** the qualitative rule is answered: use informative V-shaped cooling/heating sweeps and exclude service/gas-replacement/hold/transition regions. Exact timestamp-level boundary logic was not supplied.

**Draft wording:**

> We understand that target features may use only informative V-shaped cooling/heating sweeps, while gas replacement, ~300 °C holds, short transition loops and unstable service segments must be excluded. To validate our event segmentation, could you share one or more annotated examples with start/end timestamps for (a) a valid cooling/heating V-sweep and (b) an excluded gas-replacement or service-transition interval? We will not assume a universal temperature cutoff; the approximately 175 °C value is treated only as a described setpoint.

This is a request for boundary examples, not a repeat of the already answered Q40 semantic question.

## Priority 5 — execution environment (Q50)

**Draft wording:**

> Could you confirm the actual evaluation OS/runtime: Windows 10/11, Ubuntu 22.04+, or either? Please specify the Python version if fixed. We understand that the exact environment was still being checked and do not assume Windows execution is guaranteed.

## Priority 6 — promised additional two-chip dataset (Q59)

**Draft wording:**

> You mentioned that you would try to prepare an additional synchronized dataset from two other physical chips for participant self-validation. Has it been collected and will it be distributed? If so, please clarify whether it is strictly for one-time self-check (not official scoring), which labels/metadata are supplied, and whether any restrictions apply to using it for model development.

Until received and designated, this remains a promise, not an available independent evaluation set.

## Optional clarification — temperature hysteresis / Q28

The new transcript explains that the short `390 → 295 → 300 → 390` loop and nearby service regions are non-target service segments. It does not give a general quantitative explanation of every cooling-versus-heating hysteresis pattern. Ask only if that distinction changes a concrete implementation decision.

## Already answered — do not re-ask

- Q40 semantic rule: only informative V-sweeps are target-eligible; named service/transition zones are excluded.
- Q42: all seven classes, including air, are expected in each test Pack.
- Q45: test batches are provided separately per Pack.
- Q48: approximately 100 or more target files are expected.
- Q38/Q44: BME is optional and may be absent/all-zero; fallback is required.
- Q58 frequency: downsampling to a common lower rate is allowed; implementation details are not prescribed.
