# Remaining organizer clarifications — MOX / W0046–W0073 / 2026-12-28

## W0073 status update — Q40 boundary request narrowed (28.12.2026)

The organizer has now confirmed the temperature-extrema definition: peak immediately before the minimum → minimum → next peak; service-zone exclusion applies to all channels, including BME688_H. Therefore the general Q40 semantic question is closed and must not be repeated.

Only the optional request for **annotated edge-case examples** remains useful for validation: incomplete/ambiguous sweeps, adjacent service transitions, multiple extrema/noisy extrema, and ADC-censored low-temperature regions. This is not a blocker to the semantic interpretation itself, but implementation validation remains an engineering gate. See `docs/W0073_ORGANIZER_QA_SUPPLEMENT_2026-12-28.md`.


**Status:** draft for the team's own Google Docs/organizer register; not sent. This list was distilled only from unanswered or incompletely resolved points in the newly supplied transcript. It does not revive archived questions from the shared multi-team table.

## Priority 1 — official score aggregation (Q55)

**Why it matters:** BA₁/BA₂ and Pack weighting determine the actual competition KPI. We must not optimize an assumed average or pooled score.

**Draft wording:**

> Please confirm the exact calculation of the official score T = 100 × (BA₁ + BA₂). For each transfer direction, is Balanced Accuracy first calculated separately for each Pack and then averaged with equal Pack weights, pooled over all predictions, or aggregated in another way? Please specify the order of averaging and provide a small numerical example with four Packs and unequal sample counts. Are same-sensor controls included in the official score or reported only as diagnostics?

## Priority 2 — which target-information regime is scored (Q43/Q57)

**Why it matters:** the organizer described three possible regimes but did not say which one determines official T or how they are compared.

**Draft wording:**

> We understand three possible test inputs: (1) the unlabelled target Pack only; (2) the target Pack plus a few labelled examples from the target sensor; (3) the target Pack plus labelled synchronized examples/timestamps. Which regime or regimes will be used for the official score? Must we submit one primary mode, or will several modes be evaluated separately? If several are evaluated, how are their scores combined and are teams allowed to choose the best? Please specify the exact number or maximum number of labelled/synchronized examples, whether teams may select them, whether they must come from the same Pack, and whether calibration examples are excluded from the scored Balanced Accuracy.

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
