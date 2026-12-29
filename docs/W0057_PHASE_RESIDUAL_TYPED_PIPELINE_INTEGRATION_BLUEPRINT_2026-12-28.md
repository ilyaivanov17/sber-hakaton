# W0057 — phase-residual typed pipeline integration blueprint (2026-12-28)

**Status:** architecture/integration blueprint only. NOT implementation authorization. W0036 remains active.  
**Worktree:** `sber-hakaton-w0047`; branch `research/w0050-shared-organizer-qa-provenance-20261228`; HEAD `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`.  
**Basis:** W0043 data contract, W0047 prototype, W0048/W0049 Q40 primitives, W0052 preregistration, W0054 static audit, W0055 fail-closed contract, W0056 reuse reconciliation.  
**Scope:** documentation only; no code execution, tests, data/cache/annotation/checkpoint/prediction access or experiment.

## 1. Architectural separation

There are two distinct input paths. They must not be conflated.

### Path S — Source training / Source OOF

A Source sample is admitted through:
`SourceTrainPlan + Source A/B file task + Q40 aggregate attestation`.

The SourceTrainPlan defines Source TRAIN sample IDs and Pack-local labels. A separate validated file task binds one sample ID to one sensor-side raw CSV. The candidate builder accepts only this validated Source task; arbitrary path/Pack arguments are prohibited.

### Path T — authorized Target inference

A Target file is **not** a member of SourceTrainPlan. It must arrive through the organizer-authorized evaluation/submission interface and an authorized Target file handle/task. Do not fabricate a SourcePlan entry for Target, do not read Target labels, and do not infer Target authorization from a valid path or Q40 annotation.

Path T uses the same Q40 per-file attestation contract, but its access authorization and file-task provenance come from the approved evaluation interface, not the Source cohort planner. H2 remains blocked until that interface/cohort is authorized.

This separation prevents a Source-only planner from being misrepresented as permission to read Target.

## 2. Typed object chain

Conceptual immutable objects (names are design labels, not implemented classes):

1. `FrozenRunContract`
   - preregistration manifest hash, Pack-local class order, split/fold manifest hash, seed, direction, feature policy, model/training config, compute-budget policy and declared information regime.
2. `SourceFileRecord` (Path S only)
   - validated SourceTrainPlan plan ID, Pack, sample ID, Pack-local class label, sensor A/B, deterministic task key, canonical relative path, expected raw SHA-256, measurement-manifest hash, protocol hash and Source cohort hash.
3. `AuthorizedTargetFile` (Path T only)
   - opaque file handle/task supplied by the approved evaluation interface, Pack/sample/sensor identity, raw SHA-256 and authorization/session reference; no Target label field.
4. `Q40PhaseReviewBundle`
   - for one raw file: purge/analyte/air phase manifests, two independent review records per phase, comparison reports, adjudication records and final phase annotations.
5. `Q40EligibilityAttestation`
   - policy/validator version, raw-file identity, all three phase annotation/review/adjudication hashes, exact combined timestamp-mask digest, phase order, coverage status and final eligibility decision.
6. `EligiblePhaseSample`
   - one file's `phase_curves [3,2,17,100]`, `phase_masks [3,2,17,100]`, phase-temperature masks, identity, builder/config fingerprint and Q40EligibilityAttestation.
7. `PhaseResidualCheckpointV2`
   - model/normalizer state plus strict Source cohort/fold/direction, feature, Q40, training, seed and preregistration provenance.

Objects are immutable after construction. Any transformation that changes raw file, phase mask, tensor content, identity, policy or configuration must produce a new digest and a new object; never mutate an attested sample in place.

## 3. Future call sequence

### Step 0 — freeze the run contract

Before touching real data, freeze and hash the exact preregistration, Source cohort, fold assignments, pair roster, Pack-local class order, direction, seeds, feature/Q40 policies, training policy, compute budget and GO/NO-GO rules. This is H3 and remains incomplete.

### Step 1 — construct Source cohort and per-sensor file tasks (Path S)

1. Read the approved measurement manifest and competition protocol.
2. Build the SourceTrainPlan using the existing SourcePlan functions.
3. Derive A and B file tasks using the existing `build_source_file_tasks` pattern.
4. Validate task membership against the SourceTrainPlan, Pack-local class label, selected sensor side, protocol and frozen manifest hashes.
5. Resolve the relative path under the approved Source root using the existing path-confinement helper.
6. Verify the raw-file SHA-256 before parsing; bind the task and hashes to the run fingerprint.

Do not use Path S for Target files. Do not open a file merely because it exists under the dataset directory.

### Step 2 — build and validate Q40 review bundle

For each individual raw file and sensor side:
1. Load exactly one annotation set for each semantic phase: purge, analyte, air.
2. For each phase, load two independent review manifests bound to the same Pack/sensor/measurement/phase/raw-file SHA-256.
3. Require both source reviews to be `reviewed=true` and `complete=true`, with distinct reviewer IDs.
4. Run existing exact Timestamp mapping and two-review comparison. Require full coverage and zero overlaps for both reviews. Preserve disagreements; do not call them consensus.
5. Validate an independent adjudication record binding both canonical annotation hashes. Require `decision="resolved"`, a distinct adjudicator, and a final annotation that is reviewed, complete and bound to the same file identity.
6. Reviewer IDs/roles must be authorized by the external annotation-governance process. Software string checks are not identity authentication.

A missing phase, review, adjudication, timestamp boundary or authorization record blocks the file.

### Step 3 — derive the combined Q40 mask and attestation

1. Map final adjudicated annotations to exact observed Timestamp indices for each semantic phase.
2. Apply the existing leg and paired V-sweep validators to both cooling and heating legs in each phase.
3. Require both legs and their exact shared trough to pass; do not accept a half-cycle.
4. Preserve semantic order `purge → analyte → air`. Do not guess chemical labels from temperature shape.
5. Build one exact phase-local eligible mask per phase and a canonical combined mask representation with explicit phase/timestamp identity.
6. Compute the combined mask digest from the actual mask bytes plus declared dtype/shape/phase schema; bind it to raw SHA-256, three final annotation hashes, review/adjudication hashes and Q40 policy version.
7. Mark eligible only when every required phase/leg and provenance check passes. Any ambiguous/unresolved component fails closed.

Existing Q40 validators describe structural consistency under supplied annotations; they do not prove the real-world truth of the labels. H1 requires credible real annotations, independent review/adjudication and cross-Pack/both-sensor coverage.

### Step 4 — build the phase-residual sample

The future builder receives a validated SourceFileRecord (Path S) or AuthorizedTargetFile (Path T) plus the matching Q40EligibilityAttestation. It does not receive a free-form path/Pack pair.

Processing order must preserve W0043:
1. verify raw hash and task/attestation identity;
2. deterministic duplicate-row policy with audit counts; do not average conflicting duplicate observations silently;
3. apply ADC/missing-channel masks, retaining distinct structural absence and censored/missing states;
4. preserve Timestamp/UserLabel semantic phase mapping;
5. apply Q40 timestamp eligibility before filtering/interpolation;
6. use only supported measured temperature/channel support; no extrapolation;
7. build phase curves and independent masks in `[3,2,17,100]` layout;
8. construct candidate blocks: purge reference, analyte-minus-purge, post-air-minus-purge;
9. reconstruct unchanged PT-005 control from the same raw observations and same eligibility support;
10. persist only local fingerprinted artifacts and aggregate audit reports; never write into the existing PT-005 cache.

The current W0047 builder is not this builder: it remains Q40_UNVERIFIED and must not emit EligiblePhaseSample.

### Step 5 — Source-only training and checkpoint

For each Pack, outer fold, seed and direction:
- fit normalizer only on the frozen Source TRAIN subset and its eligible samples;
- keep Pack-local class order; Source TRAIN must contain all seven classes;
- use only the preregistered fixed-epoch policy or separately reviewed Source-only validation policy;
- keep outer TEST sealed from fit/selection;
- fit candidate and matched PT-005 control on identical cohort, masks, folds and seeds;
- save strict checkpoint schema v2 with manifest/cohort/train-ID/fold/direction/builder/Q40/preregistration/compute provenance.

No Target statistics, Target labels, Target adaptation or paired Target counterpart features enter strict zero-shot training.

### Step 6 — per-file inference (Path T)

For one authorized Target file per call:
1. verify the evaluation-interface authorization and file-task identity;
2. verify raw SHA-256 and Q40 attestation;
3. verify the checkpoint's Pack, class order, source/target sensor sides, direction, preprocessing, cohort/fold and preregistration identity;
4. verify the actual phase tensors/masks against the attestation and mask digest;
5. execute one-file inference only; no cross-file batch statistics, adaptation, calibration or target-side fitting in strict zero-shot;
6. return seven logits/probabilities in the exact Pack-local class order plus non-sensitive audit identifiers.

Any mismatch returns a typed error and no prediction. Never fall back to unverified tensors.

## 4. Invariants at every boundary

| Boundary | Mandatory invariant | Failure behavior |
|---|---|---|
| Source plan → file task | ID/label/Pack/sensor/path all resolve from frozen Source manifest/protocol | Reject task |
| Target interface → file task | Explicit organizer authorization; no Target labels | Refuse access/inference |
| Raw file → Q40 bundle | Exact raw SHA-256 and Pack/sensor/measurement identity | Reject bundle |
| Review bundle → attestation | 3 phases, 2 complete reviews each, full coverage, zero overlaps, resolved adjudication | Reject eligibility |
| Attestation → sample | Exact combined mask digest, shape, phase order and raw identity | Reject sample |
| Sample → model fit | Source TRAIN only, frozen fold/seed/class order | Reject fit |
| Checkpoint → inference | Exact task/direction/policy/provenance match | Reject checkpoint |
| Target file → prediction | One authorized file, Q40 pass, no Target fitting/batch statistics | No logits on failure |

## 5. Error and audit semantics

Use typed error categories rather than free-text warnings:
- source-plan/task mismatch;
- unauthorized Target task;
- raw-file hash mismatch;
- annotation identity/schema mismatch;
- review incomplete/not independently reviewed;
- coverage gap/overlap;
- adjudication unresolved;
- Q40 phase missing/phase-order mismatch;
- V-sweep leg or shared-trough failure;
- eligibility-mask digest mismatch;
- feature schema/mask mismatch;
- checkpoint/task/fold/direction mismatch;
- information-regime violation.

Every rejection should retain a reason code and non-sensitive provenance hashes. Do not write raw CSV rows, Target labels, sample-level predictions or sensitive absolute file paths to public logs/Git.

## 6. W0036 gate mapping

- H1: real, credible, independently reviewed/adjudicated Q40 corpus across all Packs and both sensor sides — **BLOCKED**.
- H2: authorized independent Target interface/cohort and information regime — **BLOCKED**.
- H3: frozen cohort/fold/seed/uncertainty/selection manifest and formal protocol review — **PARTIAL**.
- H4: approved measured builder/fit/runtime/RAM/checkpoint budget — **BLOCKED**.
- R1 official scoring and information regime — unresolved.
- R2 Pack ontology and physical sensor-side identity — unresolved.

This blueprint closes no gate and does not authorize implementation.

## 7. Scope and next action

W0057 is documentation-only. No code/tests were executed; no raw data, data manifests, cache, labels, annotations, checkpoints, sample-level features or predictions were opened. No preprocessing, training, inference, calibration, Source OOF, Target access, BACC, compute pilot or experiment was performed. No Git staging/commit/push/PR/merge.

**Next single action:** W0058 — perform a static consistency check of this blueprint against W0052's preregistered cohort/fold/direction and scoring constraints; document any conflicts without inspecting outcomes or data. Keep W0036 active.


## W0058 protocol-alignment amendment (2026-12-28)

Static comparison with W0052 is recorded in `docs/W0058_W0052_PREREGISTRATION_CONSISTENCY_REVIEW_2026-12-28.md`. The future protocol must additionally preserve:

- synchronized A/B counterparts and repeated measurements stay in the same outer group; no paired/repeated record crosses TRAIN and outer TEST;
- local Pack_3=1,025 paired IDs is not the official 1,024-pair core; candidate/control must share the exact locked local cohort and must not silently drop the disputed ID;
- EXP-025's 12 Pack/date folds (P1=3, P2=2, P3=4, P4=3) × 2 directions × 3 seeds = 72 fits per variant is only a starting template, reusable only after exact Q40/pair/cohort reconciliation;
- report eight equally weighted Pack×direction contexts; preserve Pack-local class order and do not pool `Analyte_i` across Packs without an organizer crosswalk; physical A/B chip mapping remains unresolved;
- draft Source OOF GO rule: +0.03 equal-weight mean BACC, improvement in at least 6/8 contexts, no context loss worse than −0.03, no new zero-recall collapse, no material air-recall degradation, date-fold directional consistency and all provenance/leakage checks. Define uncertainty estimator and the meaning of material air-recall degradation before execution;
- independent Target evaluation is one-shot and only after Source GO, all W0036 gates and explicit organizer authorization. Freeze candidate/control checkpoints before opening the independent cohort.

These are draft project research conditions, not official scoring/pass rules. BA1/BA2 aggregation, exact folds/cohort/masks, seed values, uncertainty estimator, air-recall guardrail definition, Target interface and compute cap remain unresolved. No code/tests/experiments or data access were performed.
