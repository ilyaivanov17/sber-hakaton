# W0058 — consistency review: W0057 pipeline vs W0052 preregistration (2026-12-28)

**Type:** documentation-only static consistency review. No code/data/outcomes opened.  
**Compared:** W0057 typed pipeline blueprint against W0052 decision-driven candidate preregistration, with W0043/W0045 constraints as already reconciled there.  
**W0036:** remains active; no execution or implementation authorized.

## 1. Decision

W0057's architecture is compatible with W0052's proposed candidate/control study, provided the following protocol constraints are added explicitly to the blueprint before any future preregistration freeze. No direct contradiction was found in the typed object flow. The important omissions are grouping, Pack-local ontology, exact fold/seed template, GO thresholds, and the one-shot Target decision boundary.

## 2. Required alignment points

### 2.1 Cohort and grouping
- Candidate and PT-005 control must use the exact same eligible measurement IDs, timestamp masks, pair identities, outer folds and seeds.
- Keep synchronized A/B counterparts and repeated measurements in the same outer group; no counterpart or repeat may cross TRAIN/outer TEST.
- The current local Pack_3 cohort is 1,025 paired IDs as owner-confirmed. It is a local working cohort only, not the organizer-confirmed official 1,024-pair core. Lock/hash it identically for candidate and control if/when authorized; do not silently drop the disputed ID or claim official-core membership.
- The measurement/fold manifests must be reconciled to Q40-eligible files before the folds are frozen. Do not reuse a historical fold assignment merely because its date labels match.

### 2.2 Fold, direction and seed structure
- EXP-025 provides a starting template of 12 Pack/date outer folds: Pack_1=3, Pack_2=2, Pack_3=4, Pack_4=3.
- Evaluate A→B and B→A independently with 3 seeds. This yields 72 fits per variant if the same 12-fold structure remains valid.
- Reuse is conditional on exact Q40 cohort, pair identity and mask reconciliation. Otherwise produce and hash a new fold manifest before inspecting outcomes.
- The eight reporting contexts are four Packs × two directions, equally weighted for the primary context-level summary. Same-sensor results remain diagnostic only.
- Preserve exact Pack-local `class_order`; never pool `Analyte_i` across Packs without an organizer-provided chemical crosswalk. Physical experiment-ID-to-sensor A/B mapping remains unresolved; do not infer physical chip identities from the letters alone.

### 2.3 Metric and GO/NO-GO
- Primary Source screening metric: seven-class macro BACC by Pack × direction × outer date fold; report all eight contexts, class support/recall, air recall, confusion matrices, paired fold differences and uncertainty at the date-fold level.
- Draft GO requires equal-weight mean cross-sensor Source OOF BACC gain of at least +0.03, improvement in at least 6/8 Pack×direction contexts, no context loss worse than −0.03, no new Pack-local zero-recall collapse, no material air-recall degradation, directional consistency across paired date folds and all provenance/leakage checks passing.
- Define the exact uncertainty estimator and what "material" air-recall degradation means before execution; do not tune these definitions after seeing results.
- These are project research thresholds, not organizer pass thresholds. Do not label Source OOF as official BA1/BA2; the official scoring aggregation and information regime remain unresolved.

### 2.4 Information regime and Target decision boundary
- Strict zero-shot is the primary reference: all trainable parameters and normalizer statistics fit on Source TRAIN only. No Target labels, Target statistics, adaptation, calibration, batch-wide inference statistics or paired Target counterpart features.
- Unlabeled adaptation and few-shot calibration, if ever permitted, are separate protocols and separate metrics, not zero-shot.
- Target evaluation occurs only after the candidate passes the frozen Source GO rule, W0036 gates are passed and organizers authorize the exact independent Target cohort/interface/information regime.
- Freeze candidate and control checkpoints before opening the independent Target cohort; evaluate once. No repeated Target-driven tuning.

### 2.5 Compute
- Equal epochs do not prove equal compute. Candidate and control require the same predeclared per-fit compute cap based on an explicitly authorized deterministic pilot.
- Measure builder/fit time, peak RAM and checkpoint size; record updates/epochs and stop on any cap or provenance breach.
- W0045's 2.896× input-width ratio remains analytical, not a measured runtime.

## 3. W0057 blueprint amendments required

Add the following to W0057 before any future protocol freeze:
1. synchronized A/B counterparts and repeated measurements stay in the same outer group;
2. Pack_3 local 1,025 is not official 1,024; cohort lock must be exact and common to candidate/control;
3. 12 Pack/date folds × 2 directions × 3 seeds is only the EXP-025 starting template, conditional on exact Q40/pair reconciliation;
4. preserve eight Pack×direction contexts, Pack-local class ontology and unresolved physical A/B mapping;
5. include W0052's +0.03 / 6-of-8 / −0.03 / zero-recall / air-recall GO guardrails and date-fold uncertainty;
6. enforce the one-shot independent Target boundary only after Source GO and organizer authorization.

## 4. Gate status

- H1 Q40: BLOCKED — no real independently reviewed/adjudicated event corpus across all Packs and both sides.
- H2 independent Target: BLOCKED — no authorized independent Target interface/cohort.
- H3 preregistration: PARTIAL — candidate and draft thresholds exist; exact Q40 cohort/fold/seed/mask manifest, uncertainty estimator and formal freeze remain outstanding.
- H4 compute: BLOCKED — no authorized measured candidate runtime/resource budget.
- R1 official scoring/information regime: unresolved.
- R2 Pack ontology and physical sensor mapping: unresolved.

W0058 passes no W0036 gate and authorizes no code or experiment.

## 5. Scope and next action

No code was changed or executed; no tests were run; no raw data, data manifests, cache, labels, annotations, checkpoint, sample-level feature/prediction or experiment outcome was accessed. No Source OOF, training, inference, calibration, Target access, BACC computation or compute pilot occurred. No Git stage/commit/push/PR/merge.

**Next single action:** W0059 — amend W0057 with the six protocol-alignment requirements above and record the remaining preregistration fields that must stay unresolved until formal authorization. Documentation only; keep W0036 active.
