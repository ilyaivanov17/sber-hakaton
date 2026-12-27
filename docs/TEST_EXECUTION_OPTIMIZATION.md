# Test execution and research runtime optimization

**Created:** 2026-12-25  
**Scope:** local Windows / Python 3.12 / PyTorch CPU-clean environment. This document distinguishes measured runtimes from optimizations that still require benchmarking.

## 1. Why some runs take 60–90 minutes

Measured on the current Source-only PT-005 v2 audits:

| Operation | Scope | Measured elapsed |
|---|---:|---:|
| PT-005 full selector audit | 2,868 Source IDs × A/B = 5,736 CSV files | 1,231.2 s (20:31.2) |
| PT-005 full feature build audit | same 5,736 CSV files | 3,303.0 s (55:03.0) |
| Both large passes combined | 11,472 file-visits across two separate passes | 4,534.2 s (75:34.2) |
| Previous full `tests/torch_native` suite | 404 tests | 17.426 s |

These are separate passes and should not be casually described as one benchmark. Their combined CPU time is approximately 75.6 minutes; command orchestration, file access and waiting can push wall-clock experience toward 90 minutes.

**Conclusion:** the principal delay is repeated raw-CSV ingestion and feature/selector work, not the unit-test suite. Do not rerun full data audits after every code edit.

## 2. Test tiers introduced

Runner: `scripts/run_test_tiers.py`.

| Tier | Scope | When to run |
|---|---|---|
| `fast` | PT-005 paired V-cycle, PT-004 feature pipeline, phase segmentation, M22 weighting and dependency-policy checks | Every small relevant code change |
| `preprocessing` | `fast` plus CSV reader, filtering, normalization, interpolation, masks, timestamp and eligibility regressions | Any preprocessing / segmentation / feature-build change |
| `full` | All `tests/torch_native/test_*.py` tests | Before a milestone is closed or a branch is published |

Every tier runs `compileall` for `src/torch_native` unless `--no-compile` is set. Optional JSON summary: `--json-report reports/test_tiers/<name>.json`.

PowerShell commands from repository root:

```powershell
$py = Join-Path $env:LOCALAPPDATA 'sber-hakaton-p5-clean-20261220\Scripts\python.exe'
& $py scripts\run_test_tiers.py --tier fast
& $py scripts\run_test_tiers.py --tier preprocessing
& $py scripts\run_test_tiers.py --tier full
```

The runner only compiles and executes unit tests. It does **not** read the MOX dataset, build a feature cache, train a model or access Target data.

Measured first successful `fast` tier: **42/42 passed**, 0 failures/errors/skips; runner elapsed 15.341 s (unittest body 12.093 s). This was after the M22 count-reduction hardening.

## 3. Execution policy: fail early, expensive late

Use this order for every code or research change:

1. **Static checks:** JSON/config parsing, import checks, `py_compile` / `compileall`, `git diff --check`. No dataset access.
2. **Focused synthetic unit tests:** only modules directly affected. Target: seconds, not minutes.
3. **Preprocessing regression tier:** run when data transforms, timestamps, segmentation, filters, masks or feature extraction change.
4. **Full unit suite:** milestone gate, not a per-edit ritual.
5. **Small Source smoke:** a fixed, deterministic set covering all four Packs, both sensor sides and all three UserLabel phases. Record exact IDs, config fingerprint, outputs, elapsed time and failure reasons. No Target access.
6. **Pack-level pilot:** expand only if the smoke is clean and its coverage is sufficient to support a decision.
7. **Full Source pass / nested CV:** run only once the earlier gates pass and the hypothesis is still allowed by Q40/Q58. Persist progress and resume rather than restarting.

Do not reduce preregistered folds, seeds, or audit coverage just to improve runtime. Do not use outer TEST results for selection. A smaller run is a smoke/pilot, not a substitute for the registered evaluation.

## 4. Avoid rebuilding the same raw files

The next engineering investment should be an **immutable, versioned Source feature cache** with a resume manifest. It is not yet implemented by this document.

Recommended cache key per raw file:
- SHA-256 of raw CSV bytes;
- full preprocessing config fingerprint (including PT-005 selector parameters and measured-cadence policy);
- preprocessing code/schema version;
- relevant runtime/library version;
- Pack and sensor-side identity.

Recommended behavior:
- Keep cache roots separate from PT-004 and from any Target-derived artifacts.
- Write each sample to a temporary file, validate it, then atomically rename into its final cache key.
- Mark a file complete only after status, feature finiteness, shape, masks and metadata have passed checks.
- Persist a manifest and progress after a bounded batch (e.g. 25–50 files); a process restart skips only entries whose raw and config hashes still match.
- Keep rejected records and reasons in a small audit table; never silently convert a rejected feature into a valid one.
- Store only aggregate reports in Git; keep feature tensors and raw/sample-level predictions local.

This cache is useful only if all readers validate its manifest and fingerprint. A stale cache must be rejected, not silently reused.

## 5. Benchmark safe parallelism before enabling it

Raw CSV processing is CPU/I/O work. CUDA does not automatically accelerate CSV parsing, timestamp normalization or Python-level orchestration. Do not move the raw-data builder to GPU by assumption.

A controlled benchmark should process the same deterministic 50–100 **Source** files with 1, 2, 4 and 8 worker processes:
- use Windows spawn-safe top-level worker functions;
- set Torch intra-op threads to 1 per worker and avoid oversubscription;
- keep per-worker memory within the 32 GB competition limit;
- compare statuses, selector bounds, feature tensors and masks against the serial reference (exact hashes where deterministic; otherwise explicit numerical tolerance);
- measure cold-cache and warm-cache runs separately;
- choose the fastest worker count that preserves exact acceptance/rejection behavior and numerical parity.

No multiprocessing speed-up is claimed yet. Windows process startup and concurrent disk reads may make 8 workers slower than 2–4.

## 6. Make long jobs observable and resumable

For any future full Source build or nested CV:
- create a run manifest first: run ID, code commit, config fingerprint, data-manifest hash, Python/Torch versions, seeds, split IDs and planned outputs;
- write one atomic completion record per sample / fold / seed;
- append compact structured progress with processed, ready, rejected, elapsed, current item and error count;
- checkpoint after each bounded batch/fold;
- on restart, verify hashes then skip completed work;
- keep a separate failure ledger and a final summary; a progress file alone is not proof of completion;
- emit a heartbeat at least once per batch/fold, not after the entire dataset;
- never load Target labels for progress or preflight.

For nested CV, parallelize across outer folds only after serial-vs-parallel deterministic parity has passed. Avoid launching many GPU-training folds simultaneously on a single RTX 3060; CPU-only feature preparation and GPU training should have separate resource budgets.

## 7. What must not be optimized away

- Q40 sample selection and service-zone rejection.
- Q58 Pack-scoped label semantics.
- Pair/date grouping, split boundaries, source-only fit and strict Target isolation.
- Exact registered seed/fold matrices and independent audits.
- Feature masks, missing-channel handling and failed/unsupported samples.
- Reproducibility and organizer/runtime constraints.

Fast runs may validate code mechanics; only the full registered protocol establishes the corresponding research result.

## 8. Current status / next engineering actions

- Test tiers are implemented and verified on P5 clean Python 3.12.1 / CPU:
  - `fast`: 42 PASS, 0 SKIP/FAIL/ERROR; runner elapsed 15.341 s.
  - `preprocessing`: 181 PASS, 4 SKIP, 0 FAIL/ERROR; 185 tests run from 189 collected; elapsed 19.254 s.
  - `full`: 394 PASS, 10 SKIP, 0 FAIL/ERROR; 404 tests run from 414 collected; elapsed 38.156 s including compileall.
- Machine-readable summaries: `reports/test_tiers/fast_20261225.json`, `preprocessing_20261225.json`, and `full_20261225.json`.
- Full audit results from 2026-12-25 are immutable evidence; do not repeat them merely to fill time. The 75:34.2 combined selector + feature-build time is a reason to implement caching/resume, not a reason to weaken validation.
- Next: build the isolated resume-capable Source cache and benchmark 1/2/4/8 workers on a small deterministic Source subset. Do not start a new training experiment while Q58 chemistry and official Q40 physical mapping remain unresolved.

## 7. Implemented PT-005 resumable cache and measured CPU worker choice (25.12.2026)

The previously recommended resumable cache and worker benchmark have now been implemented and exercised.

**Implementation**
- src/torch_native/preprocessing/pt005_source_cache.py
- scripts/build_pt005_source_cache.py
- tests/torch_native/test_pt005_source_cache.py
- Fast test tier includes the cache module tests.
- Cache is generated locally under %LOCALAPPDATA%\mox_pt005_source_cache_v2; no raw CSV or feature tensor is placed in Git.
- The source selector follows the M13 primary SourceTrainPlan independently per Pack, extracts labels only for the already-selected Source IDs, preserves Pack::local_class, and writes separate A/B sensor entries.
- Run-level fingerprint includes source manifest/protocol/config hashes, the PT-005 config fingerprint, source cohort identity, relevant source-code hashes and Python/Torch versions. Per-file reuse additionally requires a raw CSV SHA-256 match.
- Successful tensor entries are atomically written and validated for shape, dtype, finite values and mask invariants. The append-only JSONL ledger, progress JSON and final summary are separate. Damaged entries are rebuilt rather than reused.
- PT-004 cache artifacts and production defaults are not reused or modified.

**Worker benchmark**
Fixed Source-only slice: one ID per pack-scoped class in each of four Packs, both sensors = 56 files. All four modes matched the serial reference exactly for result status, feature tensors and masks.

| Workers | Elapsed | Files/sec | Speedup |
|---:|---:|---:|---:|
| 1 | 16.942 s | 3.3055 | 1.000x |
| 2 | 11.050 s | 5.0678 | 1.533x |
| 4 | 8.660 s | 6.4663 | 1.956x |
| 8 | 8.454 s | 6.6241 | 2.004x |

Use **4 workers**: 8 is only about 2.4% faster than 4. Benchmark report: reports/pt005_source_pilot_20261225/pt005_worker_benchmark.json.

**Smoke/resume/corruption test**
- 8/8 entries built and validated; 0 rejected, 0 no-feature-support.
- Identical second invocation reused 8/8 entries, rebuilt 0.
- After deliberate corruption of one smoke entry, the next invocation reused 7 and rebuilt only 1. All 8 final entries were valid.
- Smoke cache is a bounded engineering test, not a training/evaluation cache.

**Latest tests**
- fast: 49/49 PASS, 0 FAIL/ERROR/SKIP, 8.297 s including compileall.
- JSON: reports/test_tiers/fast_pt005_source_cache_20261225.json.

**Full Source build completed and independently verified**
- Fingerprint 50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743.
- Local folder %LOCALAPPDATA%\mox_pt005_source_cache_v2\50d14f5d67895cc3.
- 5,736/5,736 files completed in 601.92 s; 5,731 feature-ready, 5 selector rejections, 0 exceptions/preflight errors; workers=4. Independent integrity audit PASS after rehashing all 5,736 raw files and checking all 5,731 tensor/mask entries; report: reports/pt005_source_pilot_20261225/pt005_cache_integrity_audit.json.

**Boundary:** Source-only; no Target files or labels, training, target inference, checkpoint inference or model selection. PT-005 remains unapproved by the organizer's exact Q40 mapping/bounds. Q58 chemistry mapping blocks cross-Pack pooled training. Pack_3 1,025-vs-1,024 discrepancy remains unresolved.

Historical statements in §§4–6 that the cache/parallel benchmark were merely recommendations are superseded by this measured §7 amendment. W0025 records the completed build and independent integrity result.


## 8. Closed PT-005 cache, verified cache reader and EXP-025 acceleration (25.12.2026)

### One-time preprocessing cost
- Full PT-005 v2 Source cache: 5,736 files in 601.92 s (about 10.0 minutes) using 4 CPU workers.
- 5,731 feature-ready tensors and 5 explicit segmentation exclusions; 0 processing exceptions.
- All 5,736 raw CSV SHA-256 values were independently rechecked; all 5,731 tensor/mask entries were reloaded and validated; exact parity with the previous complete PT-005 Source audit.
- Thereafter CV jobs use cached tensors, not 5,736 repeated CSV preprocessing operations.
- The append-only ledger and per-entry atomic files make partial cache builds resumable.

### CPU parallelism decisions
- Preprocessing worker benchmark on 56 balanced files: 1/2/4/8 workers = 16.942/11.050/8.660/8.454 s. Exact tensor/mask equality across modes. Chosen 4 workers; 8 adds only ~2.4% over 4.
- Training fit thread benchmark on the exact same first EXP-025 fold/seed: one Torch thread 6.37 s, four threads 4.19 s. Class predictions on both evaluation sensors were identical. Main EXP-025 run used four Torch threads.
- Never benchmark parallelism only by elapsed time: require exact statuses, feature tensors, masks and (for training) prediction equality.

### Cache-reader boundary
- PT-005 reader loads one Pack and one sensor only, takes labels from SourceTrainPlan, checks the integrity audit and fingerprint, and validates selected entry hashes/contracts.
- Reader tests 6/6 PASS; full cache batch audit validated all 8 Pack × sensor combinations and all seven local classes.
- Corrupt or opposite-sensor entries must fail closed when selected and must not be loaded when outside the selected Pack/sensor.

### EXP-025 Source OOF
- Preregistered 12 date folds, 72 fits, 30 epochs and three seeds. Fit checkpoints saved individually outside Git.
- Completed 72/72 in the initial+resume process. A status-reader collision with an atomic progress-file replacement stopped one invocation after 48 fit checkpoints; resume reused the 48 checkpoints and computed only the remainder. Do not query progress.json concurrently with its atomic replacement; poll process output.
- W0035 run-bound audit: the actual EXP-025 run has 72 prediction files / 17,193 prediction rows, 72 run-metric rows and 504 run x Pack-local class rows. Independent integrity audit PASS. An alternate 2,867-ID summary lineage reports 72 fits / 144 OOF sets, but its companion preflight marks preflight_only=true / training_performed=false; this provenance conflict is unresolved and the lineage is not the actual 2,868-ID run.
- Actual EXP-025 cross-only BACC: equal-weight 8-context mean run BACC 0.281841; mean across 72 run-level BACC rows 0.283834; A->B 0.303006; B->A 0.260676. EXP-026 is the separate matched common-ID same-sensor comparator (cross 0.283834 / same 0.487901 / paired delta -0.204068).
- Tests after cache reader: fast 55/55; preprocessing 194 PASS + 4 SKIP; full 407 PASS + 10 CUDA SKIP. Zero FAIL/ERROR.

### Recommended iteration loop
1. For a code edit, run py_compile/compileall of changed modules and FAST tier first (now about 8–10 seconds).
2. Run focused preprocessing/cache-reader tests when their interfaces change.
3. Reuse the audited PT-005 cache. Do not repeat raw full-feature extraction unless its fingerprint changes.
4. For a model change, preregister its hypothesis and validation before fitting; use per-fit checkpoints and 4 Torch threads; audit OOF IDs/metrics.
5. Run FULL tier after a logically complete milestone or changes to shared contracts/training code, not after every small edit.
6. Run independent cache/OOF integrity audits at milestone boundaries. Keep raw/feature caches and sample-level predictions outside Git.

The 0.90 Target BACC remains an unproven long-term goal. EXP-025 does not close that gap; it shows that a Source-domain sensor mismatch remains a major barrier.


## 9. EXP-026 matched-control regression and current runtime policy (25.12.2026)

The latest branch audit after PT-005, EXP-025 and EXP-026 changes is recorded in `reports/test_tiers/full_branch_audit_retry_20261225.json`:

- 431 tests collected; 421 executed.
- **411 PASS, 0 FAIL, 0 ERROR, 10 CUDA-only SKIP**.
- Elapsed: 24.284 s, Python 3.12.1, clean CPU environment.

The 10 skips are hardware-gated CUDA tests in the CPU-only environment; they are not failures. This is the latest full result after integrating the four newer commits from origin/main, including Target-label access isolation. All collected tests passed.

### EXP-025/026 compute reuse

- PT-005 Source cache is complete and independently integrity-audited. Do not rebuild its 5,736 raw inputs for model-only or documentation changes.
- EXP-025 and EXP-026 both consume cached PT-005 features. Their registered runs and prediction locks are complete; do not rerun them to refresh summaries.
- Four preprocessing workers were selected after exact feature/mask parity across 1/2/4/8 workers. Four Torch CPU threads were used for EXP-025/026; a matched fit benchmark gave exact class-prediction parity against one Torch thread.
- Detailed EXP-026 artifacts remain local. The aggregate result and protocol caveats are in W0027; do not publish per-sample prediction files or checkpoints.

### Updated iteration policy

1. Documentation-only edit: Markdown/JSON validation and `git diff --check`; no model or raw-data run.
2. Small code edit: compile changed modules and FAST test tier.
3. Preprocessing/cache contract change: focused tests plus PREPROCESSING tier.
4. Integration milestone or shared train/inference/leakage contract change: FULL tier.
5. Raw Source reprocessing: only when the preprocessing/cache fingerprint changes and the new experiment protocol requires it.
6. Model experiment: preregister first, reuse audited cache, persist fit-level progress/locks, run independent OOF audit, and preserve the distinction between Source and Target metrics.

The old test totals in §§2 and 8 are historical checkpoints. This §9 and the W0027 worklog record supersede them for the current branch snapshot.

## 10. Full regression after integrating origin/main Target-label isolation (25.12.2026)

The feature branch merged the four newer commits from origin/main at 4ac23ff (merge commit a0aa699), including explicit Target-label access isolation. The full tier was rerun on the combined tree:

- Command: scripts/run_test_tiers.py --tier full --json-report reports/test_tiers/full_after_main_merge_20261225.json.
- 431 tests collected; 421 executed.
- **411 PASS, 0 FAIL, 0 ERROR, 10 CUDA-only SKIP**.
- Elapsed in the JSON report: 20.769 s; success=true.
- All Target-label isolation tests passed. The ten skips require CUDA and are expected in the CPU-only P5 environment.

This is the current full-suite evidence for the integrated feature branch and supersedes the pre-merge checkpoint in §9. Do not rerun PT-005 cache construction or EXP-025/026; those are separate, completed registered research runs.

## 9. W0034 measured update and current use policy (27.12.2026)

The current runner is `scripts/run_test_tiers.py`; fast now includes EXP-025/EXP-026 controls, paired V-cycle, PT-005 cache/reader, feature pipeline, phase segmentation, M22 weighting and dependency-policy checks.

| Tier | Latest successful recorded run | Result | Elapsed |
|---|---|---|---:|
| fast | `fast_exp026_20261225_retry1.json` | 59/59 PASS, 0 SKIP/FAIL/ERROR | 10.382 s |
| preprocessing | `preprocessing_pt005_cache_reader_20261225.json` | 194 PASS, 4 expected SKIP; 198/202 executed | 15.123 s |
| full | `full_after_main_merge_20261225.json` | 411 PASS, 10 expected CUDA SKIP; 421/431 executed | 20.769 s |

The first EXP-026 fast attempt recorded 58 PASS / 1 FAIL (59 run); the immediate retry passed 59/59. Record both; do not cherry-pick only the successful rerun. The integrated full regression passed with 0 failures and 0 errors.

**Decision rules:**
- Documentation-only: `git diff --check`; no test tier.
- Isolated non-preprocessing Python: `py_compile` plus directly affected focused/fast tests.
- Preprocessing/segmentation/mask/cache-reader: fast then preprocessing.
- Full suite only for milestone, shared-core contract or release gate after focused checks.
- Full PT-005 cache and EXP-025/026/027 are completed evidence. Reuse exact-fingerprint artifacts; no routine rerun or cache rebuild.

Detailed policy, cache fingerprint, four-worker choice, progress-report structure and EXP-028 candidate: `docs/RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md`.
