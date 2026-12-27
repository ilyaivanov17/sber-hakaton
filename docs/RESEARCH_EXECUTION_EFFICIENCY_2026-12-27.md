# Research execution efficiency and reporting protocol - W0034 (2026-12-27)

## Purpose

Reduce wall-clock time without weakening scientific validity, registered validation, reproducibility or Git hygiene. Reuse verified outputs and run the smallest test tier that covers the change. A fast smoke is never equivalent to a completed experiment.

## 1. Measured execution baseline

| Operation | Measured scope/result | Elapsed | Decision |
|---|---|---:|---|
| PT-005 full Source cache | 5,736 files; 5,731 feature-ready; 5 rejected; 0 exceptions; 4 workers | 601.92 s (10:02) | Build once; reuse by fingerprint |
| 56-file benchmark, 1 worker | Exact feature/mask parity | 16.942 s | Reference |
| 56-file benchmark, 2 workers | Exact parity | 11.050 s | 1.53x vs 1 |
| 56-file benchmark, 4 workers | Exact parity | 8.660 s | **Selected: 4 workers** |
| 56-file benchmark, 8 workers | Exact parity | 8.454 s | Only ~2.4% faster than 4 |
| Latest successful fast tier | 59/59 PASS, 0 SKIP/FAIL/ERROR | 10.382 s | Directly affected modules |
| Latest successful preprocessing tier | 194 PASS, 4 expected SKIP; 198 run / 202 collected | 15.123 s | Preprocessing changes |
| Integrated full regression | 411 PASS, 10 CUDA-only SKIP; 421 run / 431 collected | 20.769 s | Milestone/release gate |

Evidence is in local `reports/test_tiers/` and `reports/pt005_source_pilot_20261225/`. The first EXP-026 fast attempt had one failure (58/59); the immediate retry passed 59/59. A later integrated full regression passed with 411 PASS and 10 expected CUDA-only skips. Report both attempts; do not conceal retries.

## 2. Test selection - smallest valid tier

Runner: `scripts/run_test_tiers.py`.

| Change type | Minimum required checks | Not needed by default |
|---|---|---|
| Markdown / documentation only | `git diff --check`; inspect exact diff and paths | Python compile, unit suites, cache build, model runs |
| One Python script outside production data path | `py_compile` + directly relevant focused tests | Full regression unless milestone/release gate |
| Model / evaluator / checkpoint / prediction contract | Fast tier + relevant targeted tests | Preprocessing tier unless preprocessing changed |
| Parser / filter / segmentation / normalization / feature/mask/cache reader | Fast, then preprocessing tier | Full raw-CSV audit unless input/config/code fingerprint changed |
| Branch milestone / shared core contract / release | Full tier after focused checks | Re-running old scientific experiments |

PowerShell, from repository root:

```powershell
$py = Join-Path $env:LOCALAPPDATA 'sber-hakaton-p5-clean-20261220\Scripts\python.exe'
& $py scripts\run_test_tiers.py --tier fast
& $py scripts\run_test_tiers.py --tier preprocessing
& $py scripts\run_test_tiers.py --tier full
```

The runner compiles `src/torch_native` unless `--no-compile` is supplied. Optional JSON summary: `--json-report reports/test_tiers/<run-name>.json`. A tier is PASS only when its exit code and JSON summary confirm success.

## 3. Reuse-first research execution

1. Read preregistration, final report, run manifest and artifact hashes before planning another run.
2. If exact input fingerprint and registered config match a completed run, reuse verified outputs. Do not rerun only to recreate the same table.
3. For read-only questions, inspect aggregate reports first. Read sample-level predictions only if the registered question cannot be answered from aggregates; keep those files local.
4. If new code is necessary, preregister it and run deterministic smoke before any full Source analysis.
5. Run one bounded pilot only when it can falsify the hypothesis. If a registered NO-GO gate fails, stop; do not loosen it or rerun to chase GO.
6. Expand to full folds/seeds only after pilot passes and protocol allows it. Persist manifests/checkpoints and resume completed work.
7. Do not repeat EXP-025/026/027, rebuild PT-005, or relaunch M23 without a material input/code/protocol change documented first.

## 4. Cache and parallelism rules

- PT-005 Source cache fingerprint: `50d14f5d67895cc3f9aa10ff93e64e2a0af575f68391158d078147ccaafb6743`.
- Cache completed once: 5,736 files in 601.92 s. Independent integrity audit checked raw hashes and all 5,731 feature/mask tensors.
- Use **4 preprocessing workers** for equivalent future Source work; 8 adds negligible measured gain. Preserve serial-parity checks.
- Read via the supported cache reader. Do not bypass fingerprint validation.
- Rebuild only missing/corrupt entries when raw hash + config + code fingerprint no longer match. Never rebuild all files for documentation or analysis-only work.
- Checkpoint/resume is mandatory for future long training. Do not restart completed folds/seeds after interruption.

## 5. Scientific guardrails that optimization cannot change

- Preserve registered folds, seeds, date boundaries and gates. A smoke/pilot is not a substitute for registered evaluation.
- Keep Pack-local class semantics; never pool `Analyte_i` across Packs without an explicit organizer mapping.
- Preserve paired measurement identity and A/B alignment; A->B and B->A remain separate.
- No Target labels/features for fitting, model selection, normalization, calibration, thresholding or pseudo-labeling in strict zero-shot.
- Q40 service/unstabilized zones are prohibited in target model/demo; exact numeric V-boundary parity remains unresolved. Q61 below-200 C eligibility remains unanswered.
- M23 is frozen/unimplemented/untrained. M0/PT-004/P8 defaults stay unchanged; PT-005 is not production-promoted.
- A fast test or Source diagnostic is never represented as Target BACC or competition score.

## 6. Standard progress report - use after each meaningful task

1. **Milestone and decision:** task ID, PASS/NO-GO/BLOCKED, one-sentence conclusion.
2. **Measured results:** exact numerator/denominator, metrics and elapsed time; separate historical references from new measurements.
3. **Runtime:** operation, input size, worker/thread count, cache reuse, elapsed time and measured speed-up against a named reference.
4. **Validation:** syntax/focused/preprocessing/full status; report failures and retries.
5. **Scope boundary:** state what was not run (Target, training, raw CSV, cache rebuild, full suite).
6. **Repository state:** branch, HEAD, upstream, PR/merge state, tracked changes, staged allowlist and untracked-path count. Never call artifacts cleaned unless actually reviewed and removed.
7. **Exactly one next action:** one concrete task, not a vague list.

Avoid waiting narration. Report completed actions and current blockers only. Use measured values; label estimates as estimates.

## 7. Historical W0034 checkpoint (superseded by W0035)

- Work branch: `research/exp026-aggregate-review-20261226`.
- Previously committed branch head: `f9152c72f63266fc803668a7d10f67035abe745a`; remote branch ref was verified identical.
- Main: `a04df4714ea844e38de31f34a296ab8f4c67b1e7`; local main and origin/main matched during W0034 check.
- Initial W0034 check found no PR. PR #8 was subsequently opened against main; it remains open, not merged, and GitHub reports mergeable=true. PR #8 was opened at the initial W0034 publication head e69fcb0b3d8398f328d7d2c008001559eb10112f. Do not merge automatically.
- Worktree snapshot showed 3,277 untracked paths. They are preserved; no cleanup, broad staging or mass deletion is authorized.
- W0034 edits are documentation-only. No tests/experiments should be rerun for them; use `git diff --check`, inspect exact diff and stage an explicit allowlist only.

## 8. Historical EXP-028 candidate (completed in W0035)

EXP-028 should begin as a **read-only Source OOF error decomposition**, not another model fit: check whether existing EXP-025/EXP-026 aggregate outputs answer per-Pack, per-direction, per-date-fold and Pack-local per-class confusion questions. Reuse existing aggregates first; derive only missing summaries from existing local OOF predictions. Compare error patterns descriptively with EXP-026/EXP-027 shift evidence without asserting causality. No Target access, refit, calibration, transform fitting, cache rebuild or sample-level Git publication. Register exact outputs and GO/NO-GO criteria before running a script.

## 9. W0035 current checkpoint - corrected EXP-025 provenance and EXP-028 completed

- Actual EXP-025 run-bound manifest fingerprint: `9cd68e79f8336f492ed06c94d00fc528af338356729c8eef5aeb11a8ddc637a`; actual run-bound preregistration SHA `3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684`.
- Actual EXP-025: 72 fits, 12 date folds, 72 prediction files / 17,193 rows; cross-sensor only. Equal-weight 8-context mean run BACC 0.281841; mean across 72 run rows 0.283834; A->B 0.303006; B->A 0.260676.
- Same-sensor comparison is a separate EXP-026 matched common-ID analysis: 2,863 IDs, cross 0.283834 / same 0.487901 / paired delta -0.204068.
- The alternate 2,867-ID summary lineage has conflicting metadata: its preflight says preflight_only=true/training_performed=false, while its summary claims training_performed=true, 72 fits and 144 OOF sets. Its provenance is unresolved and it is not the actual run-bound metric source.
- EXP-028 completed from actual run-bound EXP-025 metrics, EXP-026 common-ID matrices and EXP-027 aggregate cells. Corrected report: `docs/EXP-028_SOURCE_OOF_ERROR_DECOMPOSITION_2026-12-27.md`. No training, Target access, cache rebuild, raw CSV or sample-level predictions.
- Current branch: `research/exp026-aggregate-review-20261226`; PR #8 remains open and unmerged. W0035 is published as the next allowlisted branch update; never merge automatically.
- W0035's EXP-029 proposal is superseded by W0036. **Do not start EXP-029.** No new experiment is authorized until a falsifiable mechanism, protocol eligibility, independent validation path, preregistered GO/NO-GO criteria and bounded resource budget are documented. See docs/RESEARCH_STRATEGY_RESET_2026-12-27.md.


## 10. W0036 - research strategy hold (2026-12-27)

Execution efficiency is not only about faster runs; it is also about refusing runs that cannot settle a useful decision. The M18/M20/M22 sequence showed modest Source-CV gains without Target gains. EXP-025-028 established important diagnostics but did not identify a causal remedy. The proposed EXP-029 is therefore not approved.

- Do not launch an experiment by sequence number alone.
- Reuse existing aggregates and reports before opening caches or running code.
- No model fitting, Target inference/label access, threshold/calibration/transform fitting, preprocessing changes or cache rebuild under the current hold.
- Every future proposal must pass the eight approval gates in docs/RESEARCH_STRATEGY_RESET_2026-12-27.md.
- The repeated local Target holdout is not independent and cannot be used for repeated model selection.
- Documentation-only W0036 validation: git diff --check and exact path/diff review; no Python test suite, cache pass or model experiment is needed.
