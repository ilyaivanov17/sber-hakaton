# W0087 — official one-Pack submission adapter contract

**Date:** 2026-12-28  
**Status:** IMPLEMENTED AS A VALIDATION CONTRACT; 10 SYNTHETIC TESTS ADDED  
**Scope:** static/synthetic only; no data processing, training, calibration or evaluation.

## Organizer answers recorded from 25.12.2026

These answers were supplied again in this conversation. Some duplicate earlier shared answers; this document preserves the complete set and the new clarifications. They are common organizer answers, not a record of questions uniquely submitted by this team.

| Topic | Organizer answer and project interpretation |
|---|---|
| Options (2)/(3), calibration files | Calibration files are from the same Pack/folder as the evaluation cohort and are excluded from BA. If 100 files include 14 calibration files, BA is calculated on the remaining 86. The 14 should be predominantly air plus a few measurements of 1–2 analytes; two examples of every analyte are discouraged. No universal quota beyond this guidance is inferred. |
| Mode selection | The run is selected by an explicit key. The exact key spelling/schema for this project remains to be finalized; do not infer mode from the composition of submitted files. |
| Transfer directions | Both A→B and B→A are evaluated in every Pack. Keep the two directions separately identifiable and report them separately. |
| Other-Pack pairs in official Pack-k evaluation | Do not use unlabeled synchronized pairs from the other three Packs to construct the official Pack-k calibration matrix. Organizers said this does not resemble the practical calibration scenario. |
| Cross-Pack bonus | The separate bonus scenario was confirmed: train on Pack A, use a small number of synchronized pairs from Pack B and evaluate on Pack B. Pair composition should be air plus 1–2 analytes. “Small” was not assigned a numeric cap. This bonus path must remain separate from the official one-Pack path. |
| Channels | R1/R2 columns are expected. R3–R12 may be used where available, but their presence is not guaranteed. Validate per-channel completeness/support; do not assume a universal channel roster. |
| Temperature range | Team choice. Organizers referenced Pipeline range 168–395 °C; narrower Pack-derived ranges may be used if justified and consistently documented. No universal 233–360 or 249–354 °C rule was mandated. |
| Time/drift | Do not use measurement date/Timestamp for temporal drift correction. Timestamp remains usable for matching synchronized pairs where required. |
| Environment columns | Inlet/outlet temperature, pressure and humidity may be used; they are not classified as service-only by this answer. |
| Filtering | Any preprocessing filter is permitted. A 40 Hz filter is not mandatory; the team's log-G interval averaging is allowed. |

## Implemented contract

Added \`src/torch_native/submission_contract.py\`:

- Requires an explicit non-empty \`mode_key\`; it is passed through unchanged. The validator does not guess the official CLI spelling.
- Requires a Pack identity and explicit source/target sensor direction.
- Exposes the two required directions: A→B and B→A.
- Requires exact sample-ID roster provenance to Pack identity.
- Requires calibration and evaluation rosters to be disjoint and to partition the submitted Pack roster.
- Defines \`scoring_ids\` as evaluation IDs only; calibration IDs are excluded.
- Rejects foreign-Pack samples and any cross-Pack synchronized-pair matrix in the official one-Pack request.
- Does not implement or silently fold the separate cross-Pack bonus scenario into the official path.

Added \`tests/torch_native/test_submission_contract.py\`: ten synthetic tests cover explicit mode key, both directions, one-Pack identity, roster integrity, disjoint calibration/evaluation, scoring complement and rejection of cross-Pack pairs.

## Important limits / open items

- The validator is a contract primitive, not yet a full executable CLI adapter or an organizer-approved mode-key schema.
- The exact official launch-key name, supported values, argument shape and per-mode reporting still need confirmation/finalization.
- The cross-Pack bonus workflow requires a separate adapter and explicit provenance; this increment intentionally does not implement it.
- Calibration composition guidance is recorded, not hard-coded as a quota. The 14/100 example is not a universal fixed requirement.
- R3–R12 and environmental columns are allowed conditionally; the actual feature builder still needs completeness and missingness checks.
- No time-based drift adjustment is to be added. Pair matching is a distinct allowed use of timestamps.
- W0036 and W0045 remain OPEN. No real Target data, cache rebuild, real training/inference, calibration, evaluation, Source OOF or BACC computation was performed.

## Test status

Ten synthetic tests passed on Ubuntu and Windows in CI run 52297394651; aggregate report was pending at documentation update. Synthetic tests do not establish model-transfer improvement or official KPI achievement.
