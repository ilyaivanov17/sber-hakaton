# W0052 — decision-driven candidate preregistration draft (2026-12-28)

**Status:** design-only draft. NOT approved to execute. W0036 hold remains active.  
**Worktree:** `sber-hakaton-w0047`  
**Branch:** `research/w0050-shared-organizer-qa-provenance-20261228`  
**HEAD before this documentation change:** `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`  
**Scope:** documentation only; no code, data, tests, cache, model or experiment changes.

## 1. Decision this candidate is meant to settle

**Decision question:** after Q40 eligibility and evaluation protocol are independently established, does the existing W0047 phase-residual representation improve cross-sensor classification over the matched unchanged PT-005 compensated-feature control, under strict zero-shot, without relying on target-side fitting or batch statistics?

If the answer is no, do not expand this architecture or start a model sweep. Retain the simpler control and revisit the physical/feature contract rather than tuning hidden widths, dropout or learning rates.

This is not a proposal for a new model family. W0047 already implemented the candidate and synthetic tests. This dossier specifies the evidence needed before it may be evaluated on real data.

## 2. Falsifiable mechanism

The candidate exposes three phase-relative views:
1. purge reference;
2. analyte response relative to purge;
3. post-air recovery relative to purge.

Hypothesis: separating the absolute purge baseline from analyte response and recovery may reduce sensor-specific baseline offsets while preserving analyte-dependent response and recovery information.

The hypothesis is falsified if, on the same eligible samples and frozen splits, the phase-residual candidate does not improve paired cross-sensor BACC over the unchanged PT-005 control, or if any apparent gain depends on target statistics, Pack suffix pooling, non-Q40 service regions, or an evaluation split that leaks synchronized measurement groups.

This is a plausible engineering mechanism, not an established physical explanation. Existing EXP-026 transfer gap motivates investigation but does not prove that purge-relative residualization will fix it.

## 3. Frozen candidate and control

### Candidate — existing W0047 only
- Tensor: `[N, 3, 2, 17, 100]`; semantic order purge, analyte, air.
- Blocks: purge reference, analyte-minus-purge, air-minus-purge.
- Independent support masks; unsupported values remain masked.
- Existing compact MLP: 128/64, GELU, dropout 0.20, seven outputs.
- Existing Source-TRAIN-only normalizer; all fitted statistics from Source TRAIN only.
- Existing per-file inference interface; one file per call.
- Existing A→B and B→A task separation.
- No target labels, target statistics, target adaptation, paired target counterpart features, or batch-wide inference statistics.

Do not alter the W0047 implementation as part of this preregistration. Any code change requires a new version and a new review.

### Matched control
- Unchanged PT-005 compensated feature path from the same eligible phase curves and same raw-file cohort.
- Same outer split, pair identities, class labels, direction, random seeds and evaluation metric.
- No control-side tuning after candidate results are seen.

### Not included
- No M23 or M24+ model family.
- No CNN, architecture, optimizer, hyperparameter or feature-selection sweep.
- No cross-Pack pooling of `Analyte_i`.
- No humidity/BME dependence.
- No pseudo-labeling, CORAL, DANN, target calibration or target-statistic fitting in strict zero-shot.

## 4. Data and protocol prerequisites — hard blockers

No real-data execution is permitted until all applicable W0036 gates are explicitly passed.

### Q40 eligibility
- A timestamp-bound event annotation package must identify each raw file by SHA-256, Pack, physical sensor, measurement ID and semantic phase.
- It must contain positive informative V-sweep intervals and negative gas-replacement, service-hold, short-transition, unstable and ambiguous intervals.
- Two independent reviews and adjudication are required; reviewer IDs/flags alone are not authentication.
- Coverage must include all Packs and both physical sensor sides, including ordinary monotonic crossings near 300 °C that must remain eligible.
- W0048/W0049 software validates annotation structure and agreement; it does not create event truth or detect gas replacement from temperature alone.
- Until a real event package passes review, every W0047 raw-builder output remains `Q40_UNVERIFIED`, `q40_validated=false`, `target_feature_eligible=false`.

### Evaluation authorization and scoring
- Obtain an organizer-authorized independent Target evaluation cohort and explicit permitted access/interface.
- The reused local Target holdout is not eligible for iterative model selection or final unbiased evaluation.
- Confirm the official scored information regime: strict zero-shot vs unlabeled adaptation vs few-shot calibration. Report these as separate protocols if more than one is later permitted.
- Confirm BA1/BA2 and aggregation rules before claiming an official score. Until then report per Pack and direction only.
- Do not assume a promised extra Pack/self-check exists or is authorized.

### Ontology and identity
- Keep the seven labels Pack-scoped.
- No pooling of same-suffix `Analyte_i` across Packs without an organizer-provided real-chemical crosswalk.
- Physical experiment-ID → sensor A/B and p1/p2/p3 aliases must be verified before constructing paired folds.
- A→B and B→A remain separate; same-sensor controls are diagnostic only.

### Implementation/provenance requirements found by W0054

The current W0047 prototype is not a Target-ready path. Before any future authorized real-data run, a separately reviewed implementation revision must:
- require a typed Q40-validated sample/eligibility token at inference, bound to Pack, sensor, measurement ID, raw-file SHA-256, Q40 policy version, annotation/adjudication hashes and exact timestamp mask; plain phase tensors from the current Q40_UNVERIFIED builder must be rejected;
- bind raw builder inputs to a locked SourcePlan/Source manifest allowlist, verify raw-file SHA-256 and Pack/sensor/sample identity, and reject arbitrary paths not in the Source cohort;
- version the checkpoint schema to include Source cohort/manifest hash, outer fold, transfer direction, builder code revision/hash, feature-policy/config fingerprint, Q40 policy/annotation/adjudication provenance and preregistration manifest hash;
- resolve the trainer's validation contract: the current API requires all seven classes in optional Source validation as well as Source TRAIN. If this cannot be guaranteed in every inner split, use a predeclared fixed-epoch/compute-budget policy or submit a separately approved API revision;
- measure builder/fit time, peak RAM and checkpoint size under an explicitly approved bounded pilot, then freeze an equal per-fit compute cap for candidate and control.

These are future implementation requirements, not changes made in W0052/W0054. W0036 currently prohibits implementing them.

## 5. Proposed Source-only validation design (reconciled draft; not executable yet)

This section consolidates, and does not replace, the earlier design decisions in `docs/W0041`, `docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md`, `docs/W0045_PHASE_RESIDUAL_MODEL_STRATEGY_REVIEW_2026-12-27.md` and the implemented W0047 prototype.

1. **Builder and control:** a separately versioned raw-Source builder must emit the three phase curves and independent masks before compensation. The existing PT-005 cache cannot supply these views and must not be inverted. Recompute the unchanged PT-005 control from the same raw observations, exact same Q40-eligible timestamp mask and exact same sample cohort. Historical cache tensors are parity/reference artifacts, not a substitute if support differs.
2. **Eligibility:** use only a versioned, independently validated Q40 event mask. Preserve ordinary monotonic V-sweep crossings near 300 °C; exclude service/gas-replacement/unstable events and ambiguous boundary samples. Do not invent a numeric temperature cutoff. The W0047 raw builder remains Q40_UNVERIFIED and target_feature_eligible=false until this gate passes.
3. **Cohort:** keep all classes Pack-local. The current local Pack_3 cohort is 1,025 paired IDs as confirmed by the owner; lock and hash that same local cohort for both variants, but never call it the organizer-confirmed 1,024-pair official core. Exact official membership remains unresolved. Do not remove the disputed 1,025th ID based only on cadence.
4. **Grouping and folds:** use the existing EXP-025 Pack/date fold assignment as the starting point: 12 outer Pack/date folds (P1=3, P2=2, P3=4, P4=3), with each held-out date excluded from every fit/normalizer/selection operation in its fold. Reuse only if the final Q40-eligible cohort and pair identity reconcile exactly; otherwise create and hash a new fold manifest before any outcomes are inspected. Group synchronized A/B counterparts and repeated measurements together.
5. **Directions and fit:** evaluate A→B and B→A independently. Fit the model and all normalizer parameters on Source TRAIN only. Any inner validation or stopping rule must be fixed in the manifest and use Source-only data; no Target-side fit, statistics, adaptation or labels. The current W0047 trainer requires all seven classes in optional Source validation; if a date split cannot guarantee that, do not use that validation path without a separately approved API change. A fixed-epoch policy is an alternative only when predeclared and compute-matched.
6. **Matched comparison:** same eligible measurement IDs, timestamp masks, outer folds, seeds and class order for candidate and control. Candidate is the existing W0047 three-block phase-residual input; control is the frozen PT-005 compensation recomputed from those same raw observations. Same-sensor results are diagnostic, not transfer score.
7. **Model/compute matching:** preserve the existing compact MLP family and no architecture/hyperparameter sweep. W0045's static dimensional analysis found 20,400 candidate input values versus 7,000 baseline values (2.896× dense input width); this is analytical, not measured runtime. Equal epochs alone do not prove equal compute. Before registration, define a per-fit compute cap from an approved deterministic runtime/parity pilot and apply the same cap to both variants. Record updates/epochs, builder/fit time, peak RAM and checkpoint size.
8. **Metrics:** primary metric is seven-class macro BACC per Pack × direction and outer date fold. Report all eight contexts, per-class support/recall, air recall, precision, confusion matrices, paired fold differences and uncertainty across date folds. Every metric must serialize explicit Pack-specific `class_order`, cohort/fold/seed/variant and feature-policy fingerprints. Do not label an aggregate as official BA1/BA2 before the organizer's scoring rule is known.
9. **Uncertainty:** use paired outer date folds as the resampling/uncertainty unit. Do not treat temperature-grid points, repeated rows or three seed predictions for the same measurement as independent observations. Exact estimator and its limitations with only 2–4 dates per Pack must be frozen before execution.

The exact raw-file/cohort hashes, Q40 mask version, fold manifest, seeds, training/compute cap and uncertainty implementation must be frozen in a machine-readable preregistration before execution. No sample IDs or outcomes may be used to adjust the protocol after inspection.

## 6. Proposed decision gates — reconciled with W0043; still require formal approval

These are project research thresholds, not organizer requirements and not a passed W0036 gate. They preserve the earlier W0043 draft rather than introducing a weaker alternative.

**GO to a single frozen independent evaluation only if all are true:**
- Q40, independent Target authorization, Pack-local ontology/identity and official information-regime prerequisites are resolved;
- candidate and PT-005 control run on the identical frozen eligible cohort, timestamp masks, folds and seeds;
- equal-weight mean cross-sensor Source OOF BACC improves by at least **+0.03 absolute** over the matched PT-005 control;
- candidate improves at least **6 of 8 Pack × direction contexts**;
- no Pack × direction context loses more than **0.03 BACC**;
- no Pack-local class develops a new zero-recall collapse and air recall does not materially degrade;
- paired date-fold results are directionally consistent; uncertainty is summarized at the date-fold level, not by treating repeated rows/seeds/grid points as independent;
- every Q40, cohort, mask, class-order, leakage and reproducibility check passes.

**NO-GO:** any primary threshold fails, a Pack/direction or class support contract is invalid, Q40 eligibility fails, the control/candidate cohorts differ, or any leakage/provenance check fails. A NO-GO ends this candidate. Do not relax thresholds, change splits, remove a Pack, or tune after seeing outcomes.

The +0.03 / 6-of-8 / −0.03 thresholds are inherited from the earlier W0043 candidate design and remain draft-only until formally frozen. They supersede the provisional 3-of-4-per-direction and group-bootstrap wording in the initial W0052 draft. The earlier W0043 source also requires a measured compute cap before preregistration; that requirement remains.

**Independent Target evaluation:** only after all applicable W0036 gates pass, the Source candidate passes the frozen GO rule, and organizers authorize the exact cohort and information regime, freeze one candidate and one control checkpoint before opening the independent Target cohort. Evaluate once. Report BACC per Pack/direction, class support, uncertainty and failure cases. 0.80 is the primary project KPI and 0.90 is the stretch KPI; neither is achieved by this draft. No repeated evaluation-driven tuning.

## 7. Compute and execution budget

Known historical measurements (not candidate runtime):
- PT-005 full Source cache: 5,736 files in 601.92 s, 4 workers.
- 56-file preprocessing benchmark: 4 workers in 8.660 s with exact parity.
- Existing test tiers: fast 59/59 in 10.382 s; preprocessing 198 run / 194 pass / 4 expected skip in 15.123 s; integrated 421 run / 411 pass / 10 CUDA-only skip in 20.769 s.

These measurements cannot be used to claim W0047 candidate fit/runtime. Candidate builder/fit time, peak RAM and checkpoint size are not measured in this hold.

After explicit W0036 approval, the execution budget must be set by:
1. a bounded, approved preflight on the exact frozen cohort;
2. measuring builder time, fit time per fold/seed, peak RAM and checkpoint size;
3. reusing the verified cache only when raw/config/code fingerprints match;
4. checkpoint/resume for long folds;
5. stopping immediately on contract mismatch, Q40-invalid sample, leakage, missing class support or resource budget exceedance.

No preflight, cache access or runtime measurement is authorized by this document.

## 8. Current gate disposition

| Gate | State after W0052 | Why |
|---|---|---|
| Decision question | [x] drafted | One decision tied to an existing W0047 candidate and matched control |
| Falsifiable mechanism | [x] drafted | Explicit residualization hypothesis and falsifiers |
| Evidence/novelty | [~] partial | EXP-026 and W0047 inventoried; full artifact/fingerprint inventory still needed before execution |
| Protocol eligibility | [!] blocked | Real Q40 annotation and official scoring/information regime unresolved |
| Validation path | [~] draft | Source-only grouped/date-held-out design specified; actual manifest/folds not created |
| Preregistered gates | [~] draft | Proposed GO/NO-GO policy written; formal review/freeze still required |
| Resource budget | [!] blocked | Candidate builder/fit runtime and peak memory not measured; measurement itself awaits authorization |
| KPI relevance | [~] partial | Cross-sensor Source screening is a necessary filter, not proof of Target BACC gain |

**W0036 remains active. This draft does not authorize code changes, tests, synthetic expansion, raw data access, cache reads/builds, Source OOF, training, inference, calibration, Target access, BACC computation or an EXP number.**

## 9. What this iteration did and did not do

Done:
- converted the existing W0047 candidate into one explicit, falsifiable decision proposal;
- specified the matched unchanged PT-005 control;
- drafted Pack-local, direction-separated, group/date-held-out Source-only validation;
- drafted GO/NO-GO gates and the one-shot independent Target evaluation boundary;
- separated measured historical infrastructure runtimes from unknown candidate runtime.

Not done:
- no code or configuration changed;
- no real or synthetic data accessed;
- no tests or experiments run;
- no cache, labels, annotations, checkpoints, predictions or Target artifacts opened;
- no W0036 gate passed or hold lifted;
- no new experiment ID assigned.

## 10. Single next action

Perform a documentation-only gate review of this preregistration against the existing EXP-026/027/028 manifests and reports, confirming that the proposed independent unit, grouping and decision thresholds do not contradict prior registered protocols. Do not open sample-level predictions or raw data. Keep W0036 active.


## W0055 implementation-contract amendment (2026-12-28)

The detailed future implementation contract is now maintained in `docs/W0055_FAIL_CLOSED_IMPLEMENTATION_CONTRACT_2026-12-28.md`. This amendment keeps the W0052 model/protocol draft intact and adds explicit prerequisites discovered by W0054:

- Q40-validated typed sample attestation must bind raw file, exact timestamp mask, Pack/sensor/measurement, policy, independent reviews and adjudication; public inference must reject naked tensors and any mismatch.
- Builder must consume a locked SourcePlan record, constrain the canonical path to the approved Source root and verify raw SHA-256 plus Pack/sample/sensor identity.
- Checkpoints must bind source manifest/cohort/train IDs, outer fold/direction, builder/config, Q40 and preregistration provenance.
- Seven-class Source TRAIN remains mandatory. Inner-validation policy must be frozen before outcomes: fixed epochs or a separately reviewed validation contract if seven-class validation support is not guaranteed. EXP-025's 30 epochs are not automatically transferable.
- Builder/fit runtime, peak RAM and checkpoint size may be measured only in an explicitly authorized bounded pilot; candidate/control compute cap must be matched.

This is a documentation amendment only. W0036 remains active; no code, tests, data or experiment was executed. W0055 does not pass any hold gate or authorize implementation.

## W0056 contract-reuse amendment (2026-12-28)

Read-only reconciliation is documented in `docs/W0056_EXISTING_Q40_SOURCEPLAN_CONTRACT_RECONCILIATION_2026-12-28.md`.

- Reuse Q40 schema-v1 per-phase annotations, canonical annotation hashing, exact timestamp mapper, V-sweep validation, two-review comparison and adjudication binding. Add only an aggregate three-phase attestation/mask-digest wrapper; explicitly require original review flags/completeness, full coverage/no overlaps and resolved adjudication. Existing functions do not enforce all those outer conditions.
- Compose SourceTrainPlan (IDs and Pack-local labels) with the existing A/B file-task pattern from `build_source_file_tasks`; reuse path confinement, raw SHA-256 and fingerprint helpers from PT-005. SourceTrainPlan itself has no raw path/hash fields.
- Keep PT-005 feature cache/tensors separate; reuse helper patterns only.
- W0036 remains active. This amendment does not authorize implementation, tests, data access, compute pilot or experiments.
