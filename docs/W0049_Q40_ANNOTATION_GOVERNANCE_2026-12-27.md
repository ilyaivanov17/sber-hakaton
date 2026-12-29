# W0049 — Q40 dual-review annotation governance and JSON interchange (2026-12-27)

**Branch:** `research/w0049-q40-annotation-governance-synthetic-20261227`  
**Base:** `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`  
**Status:** synthetic-only implementation and focused tests complete; official Q40 eligibility remains OPEN / NOT PROVEN. All W0047–W0049 changes remain local and uncommitted.

## 1. Purpose and scope

W0049 extends the W0048 timestamp-bound annotation contract into a reviewable annotation-governance workflow. It addresses a missing software control: one reviewed annotation manifest is not independent evidence that its labels and boundaries are reliable.

The new workflow accepts two independent annotation manifests for the exact same raw measurement and phase, compares their labels over the observed Timestamp axis, exposes gaps/overlaps and localized disagreements, and validates a separate adjudication record when the reviewers disagree.

This is a software interface only. It does not create human annotations, infer gas replacement/service events, authenticate real-world reviewer identities, establish ground truth, or prove that either reviewer has correctly interpreted Q40.

## 2. Implemented code

File: `src/torch_native/q40_annotation_review.py`.

### 2.1 Canonical annotation identity

- `q40_annotation_set_to_dict(...)` converts the typed W0048 manifest to a JSON-compatible object.
- `canonical_q40_annotation_json(...)` serializes it deterministically using sorted keys and compact separators.
- `q40_annotation_set_sha256(...)` hashes the canonical annotation document.
- The canonical annotation SHA-256 is distinct from the raw CSV SHA-256 already stored in the manifest. The former identifies the review document; the latter binds it to the measurement file.

### 2.2 Independent review comparison

`compare_q40_annotation_sets(timestamps_ms, first, second)`:

- Requires both annotation manifests to identify the same Pack, sensor, measurement ID, semantic phase and raw-file SHA-256.
- Requires distinct reviewer ID strings (case-insensitive comparison). These IDs are metadata, not authenticated identity.
- Maps each boundary only by exact equality to an observed Timestamp using the W0048 mapper. Unresolvable boundaries reject the comparison.
- Expands intervals to a per-sample event label. Different interval segmentation is not treated as disagreement when the resulting per-sample labels are identical.
- Separately counts uniquely covered samples, gaps and overlapping assignments for each reviewer.
- Reports exact event-kind/direction agreement, event-label disagreements and coverage disagreements.
- Returns inclusive observed Timestamp spans for contiguous samples with the same disagreement labels/reason. Shared gaps are separately represented in coverage counts and prevent unanimity.

Two agreement values are exposed and must not be conflated:
- `sample_level_exact_agreement`: exact label matches divided by the entire supplied Timestamp axis.
- `comparable_label_agreement`: exact label matches divided by samples uniquely covered by both reviewers. This is conditional on common coverage and can be 1.0 even when both reviewers omit the same samples; it is not a completeness measure.

The `unanimous` property is deliberately stricter: both annotation sets must be marked reviewed and complete, both must have full unique coverage without overlaps, and every sample must have the same event-kind/direction label.

No Cohen's kappa, confidence interval, acceptance threshold, or universal minimum agreement rate is imposed. Such a threshold would require an independently justified review protocol and is not invented here.

### 2.3 Adjudication

`Q40AdjudicationRecord` binds a final annotation to:
- SHA-256 hashes of both source annotation manifests;
- an adjudicator ID distinct from both source reviewer IDs;
- a resolved/unresolved decision;
- a non-empty rationale;
- a final annotation manifest with the same raw measurement identity.

`validate_q40_adjudication_record(...)` verifies these structural relationships and source-manifest hashes. A resolved adjudication cannot retain an `AMBIGUOUS_BOUNDARY` interval. An unresolved record may retain an explicit ambiguous interval.

This validates record consistency only. The module cannot authenticate the adjudicator or establish the factual correctness of the final annotation.

### 2.4 JSON interchange

Added:
- `configs/q40_annotation_manifest.schema.json`
- `configs/q40_adjudication_record.schema.json`

Added strict JSON-compatible conversion functions:
- `q40_annotation_set_from_dict(...)`
- `q40_adjudication_record_to_dict(...)`
- `q40_adjudication_record_from_dict(...)`

The parsers reject unknown/missing fields, malformed hashes, invalid event kinds and direction misuse. The manifest and adjudication schema files parse successfully as JSON. The P5 clean environment does not contain the optional `jsonschema` package; therefore, no claim of external Draft 2020-12 metaschema validation is made. Unit tests check the expected required fields, event vocabulary and schema reference structure.

## 3. Synthetic verification

Files:
- `tests/torch_native/test_q40_annotation_review.py`
- `tests/torch_native/test_q40_annotation_review_io.py`
- Existing W0048 tests: `tests/torch_native/test_q40_eligibility.py`

Focused command compiled the new module/tests and ran the two W0049 test modules plus the W0048 Q40 test module.

**Result: 62 tests passed, 0 failed, 0 errors.**

Coverage includes:
- deterministic canonical JSON and annotation hashes;
- raw-file hash vs annotation-document hash distinction;
- same sample labels under different interval segmentation;
- event-kind disagreements localized to exact Timestamp spans;
- missing coverage and overlapping event annotations;
- conditional agreement vs full-axis exact agreement;
- rejection of identical reviewer IDs and raw-file identity mismatch;
- unresolved exact boundaries and invalid Timestamp order;
- independent adjudicator role, source manifest hash binding, final annotation identity and rationale;
- strict JSON round-trip and malformed-field rejection;
- schema/event vocabulary consistency.

`py_compile` passed for the new implementation and test modules. The integrated W0047/W0048/W0049 plus model/contracts/PT-004/PT-005 regression ran **128 tests: 126 passed, 2 CUDA-only skipped, 0 failures/errors** (267.301 seconds unittest; process exit code 0).

## 4. Important limitations and Q40 decision

- All fixtures are synthetic. No real CSV, real Timestamp axis, real annotation, Source/Target label, feature cache, checkpoint or prediction was opened.
- No real-data preprocessing/cache build, training, inference, calibration, transform fitting, Source OOF, Target evaluation or BACC computation was performed.
- No reviewer or adjudicator identity has been authenticated.
- No real inter-reviewer agreement result exists.
- No annotation has been independently confirmed against organizer-backed event labels.
- A gas replacement may be thermally monotonic; temperature structure alone cannot detect it. The event label must come from reviewed external evidence.
- W0049 does not connect the W0048 validator to the W0047 raw phase builder. W0047 builder outputs remain `Q40_UNVERIFIED` and `target_feature_eligible=false`.

**Decision:** W0049 improves the annotation audit trail and makes disagreement visible. It does not close Q40 and does not change the W0036 hold. Q40 remains OPEN / NOT PROVEN pending timestamp-labelled positive and negative examples with credible provenance, dual independent review/adjudication, and authorized cross-Pack/both-sensor validation.

## 5. Git state

- Worktree: `sber-hakaton-w0047`.
- Branch: `research/w0049-q40-annotation-governance-synthetic-20261227`.
- Base/HEAD: `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`.
- W0047, W0048 and W0049 files are local and uncommitted.
- No commit, push or PR was created. PR #8, PR #9 and `main` remain unchanged. The original clone and W0044 worktree remain untouched.
- Do not stage raw data, caches, checkpoints or sample-level predictions; do not make a broad `git add`.

## 6. Next required evidence

The next meaningful Q40 step is not another synthetic temperature heuristic. It is an actual reviewed annotation package tied to the exact raw-file SHA-256 and task identity, containing both positive informative V-sweeps and negative gas-replacement/service/short-transition/unstable intervals. Two independent reviewers should annotate the same samples; disagreements should be adjudicated by a third reviewer or explicitly retained as unresolved.

After such evidence exists, perform a gate review and authorized validation across Packs and both sensor sides. Until then, preserve `Q40_UNVERIFIED`, keep the raw builder out of Target inference, and do not start a real-data experiment.
