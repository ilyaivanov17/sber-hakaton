# W0075 — official evaluation modes and single-Pack input boundary

**Date received:** 28.12.2026  
**Source:** additional user-supplied organizer Q&A rows dated 25.12.2026.  
**Status:** authoritative clarification recorded; documentation only.

## Answer 1 — submit all supported evaluation options

Organizer answer: “Лучше предоставить все опции и указать, какая дает максимальную на ваш взгляд оценку.”

Operational interpretation:
- The team should provide all supported options rather than choose only one in advance.
- The submission should identify which option the team expects to produce the highest score and explain why.
- This answer supports presenting options (1), (2) and (3) as separate operating modes of the same codebase, selected by the supplied data.
- The organizer did not explicitly specify the score-comparison protocol, whether each mode receives a separately published numeric score, or how any mode-level scores enter the final official score. Do not invent such a rule.

## Answer 2 — evaluation input is one Pack

The organizer rejected the described setup of training/evaluating with data from portions of all four Packs, including a cross-Pack table of chip differences estimated from synchronized pairs in the other three Packs. They described the evaluation input as **one Pack**, containing:
- a small calibration portion, described as several measurements and preferably one analyte (the answer mentions air as a preferred example);
- the remaining measurements, supplied without labels and without timestamps, for interpretation.

Consequences:
- Treat the official evaluation interface as Pack-local. Do not assume that synchronized pairs from the other three Packs, or a cross-Pack chip-difference table derived from them, may be used in the official evaluation path.
- This is a narrower and more recent evaluation-protocol answer than the earlier general Q25 statement that a small number of cross-Pack pairs could be used to estimate chip differences. For official evaluation, follow this W0075 one-Pack input boundary unless organizers explicitly reconcile the two answers in writing.
- The answer does not define the exact calibration count, whether the calibration portion is labeled in every mode, whether it must contain air only, or the exact score exclusion/accounting for that portion.
- The phrase “without labels and timestamps” applies to the remaining interpretation data as described; do not extend it to the calibration portion.

## Decisions and open points

1. Keep one codebase with explicit input-driven modes: (1) unlabeled target Pack + reserved calibration subset; (2) target Pack + selected labeled target examples; (3) target Pack + synchronized labeled Source/Target examples, only where the supplied evaluation input actually includes those pairs.
2. Submit all supported modes and nominate the team's expected best mode; do not collapse them into one blended metric.
3. Enforce a strict one-Pack boundary in the official evaluation adapter. Cross-Pack synchronized-pair research must remain outside that path unless separately authorized.
4. Clarify only the remaining specifics if needed: calibration count/content, whether all three modes are scored separately, score aggregation, and whether any cross-Pack precomputed information is explicitly permitted.
5. This clarification does not waive W0036/W0045 or authorize real-data processing, training, calibration, inference or scoring.

