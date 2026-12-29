# W0099 — W0036 gate review and M22-family FSEL preregistration (29.12.2026)

**Status:** protocol preparation only. **W0036 remains ACTIVE / NOT PASSED.** No real-data experiment, training, inference, calibration, cache build, preprocessing change, or Target access was performed.
**Scope:** close the W0036 gates that are technical/protocol gates, keep the empirical/validation gates open honestly, and prepare one decision-driven next experiment.

## 1. Primary source and verification boundary

The primary W0036 document is [`docs/RESEARCH_STRATEGY_RESET_2026-12-27.md`](RESEARCH_STRATEGY_RESET_2026-12-27.md). The eight gates are defined at lines 60–71; the hold and prohibitions are at lines 87–98. W0036 is a research hold, not project cancellation. It says that a future experiment must pass all eight gates before code or compute starts.

Checked for this task:

- primary W0036 text and its W0043 current-scope amendment;
- [`docs/W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md`](W0043_DATA_CONTRACT_AND_PHASE_AWARE_BUILDER_DESIGN_2026-12-27.md) gate table;
- [`docs/NEXT_TRAINING_READINESS_2026-12-29.md`](NEXT_TRAINING_READINESS_2026-12-29.md) current H1–H4/R1/R2 status;
- M41/M42 summaries and scripts, M22 protocol and logs, and W0095–W0098;
- current GitHub PR #8–#11 and #13 state.

No raw Source/Target CSV, cache tensor, prediction CSV or Target-derived artifact was opened. Existing aggregate summaries, source code, run logs and documentation were read. No code was changed, no tests were required, and no Git mutation was made by W0099.

## 2. The eight W0036 gates and their actual status

Gate status below is for the **W0099 M22-family FSEL protocol**. A gate marked PASS is closed for this protocol version only; it is not a global release of W0036.

| # | W0036 gate and PASS criterion | Status | Evidence / why |
|---:|---|---|---|
| 1 | **Decision question:** name the concrete engineering/model decision the result will settle; if both outcomes lead to the same action, do not run it. | **PASS** | W0099 §5.1 names one decision: whether FSEL on M22-family signal cells advances beyond the matched no-FSEL control. GO advances to a later Q40-valid replication; NO-GO closes this direction. Evidence: this report and `configs/w0099_m22_fsel_preregistration.json`; primary criterion at `docs/RESEARCH_STRATEGY_RESET_2026-12-27.md:62`. |
| 2 | **Mechanism:** state a falsifiable physical/statistical explanation and why the intervention should change the outcome; correlation is not a mechanism. | **PASS** | W0099 §5.2 states a falsifiable feature-shift mechanism: sensor shift is heterogeneous across feature cells; FSEL down-weights high-shift cells while keeping source-discriminative cells. Existing evidence shows a large same-vs-cross gap (M41) and exploratory FSEL direction (M42); the experiment tests it. Evidence: `artifacts/team6_m41_same_cross/summary.json`, `artifacts/team6_m42_dg/summary.json`, `docs/M43_READ_ONLY_AUDIT_2026-12-29.md`; criterion at primary line 63. |
| 3 | **Evidence and novelty:** inventory reports/code/tests/cached aggregates; show exactly what remains unknown and why existing outputs cannot answer it; no repeat of EXP-025–028 or cache rebuild without material reason. | **PASS** | Inventory in W0099 §5.3: FSEL exists only in M42 compact-LDA scripts (`scripts/team6_m42_dg_lda.py`, `scripts/team6_m42_nested_p4_fsel.py`); M38b tested compact M22 without FSEL; no FSEL-on-M22 raw-path run exists. M42 has no P1/P2/P3 nested confirmation and P4 nested FSEL was at baseline; the unknown is unresolved, not repeated. No cache rebuild is proposed. Criterion at primary line 64. |
| 4 | **Protocol eligibility:** resolve organizer constraints for the method, or explicitly design a source-only study that cannot be mistaken for eligible target method; no prohibited phase regions, cross-Pack chemical pooling, target-statistic fitting, or unauthorized adaptation. | **NOT PASSED** | The study is explicitly Source-only and Target-free, but it would use legacy Q40_UNVERIFIED PT-005 features whose service/gas-transition eligibility is not proven, and R2 physical mapping is UNKNOWN. Evidence: `docs/Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT_2026-12-27.md` (real evidence required), `docs/NEXT_TRAINING_READINESS_2026-12-29.md` §1.1/§11, `docs/W0094_Q40_HARDWARE_IDENTITY_R1_RECONCILIATION_2026-12-29.md`; primary line 65. |
| 5 | **Validation path:** define independent unit, folds, seeds, baselines, primary metric, per-class/Pack/direction guardrails, and a genuinely independent final evaluation source; reused local Target holdout cannot drive selection. | **PARTIAL** | W0099 §6 defines Pack×date clusters, 12 date folds, seeds 42/43/44, matched baseline, primary equal-weight 8-context metric, per-class/Pack/direction guardrails and a paired date-cluster bootstrap. But no genuinely independent final evaluation source exists (H2); the old local Target holdout is reused and forbidden for new selection. Evidence: `docs/NEXT_TRAINING_READINESS_2026-12-29.md` H2; `docs/W0095_OFFICIAL_SCORING_AND_REPORTING_CONTRACT_2026-12-29.md`; primary line 66. |
| 6 | **Preregistered decision gates:** set GO/NO-GO thresholds and failure handling before execution; a failed gate closes the hypothesis; do not lower thresholds after results. | **PASS** | W0099 §7 fixes GO/NO-GO thresholds, class/air guardrails, dispersion/CI rules, INVALID handling and stop conditions in protocol version `w0099-v1`; `configs/w0099_m22_fsel_preregistration.json` records them. These are project research thresholds, not organizer rules. Primary line 67; inherited threshold family from `docs/W0052_DECISION_DRIVEN_CANDIDATE_PREREGISTRATION_DRAFT_2026-12-28.md:108-124`. H3 full preregistration freeze is still open because cohort/Q40 masks are unresolved. |
| 7 | **Resource budget:** bounded smoke/preflight, estimated runtime from measured baselines, cache-reuse plan, checkpoint/resume strategy and explicit stop condition; avoid a large multi-seed run before a cheap check. | **PASS** | W0099 §8 defines 288 expected fits, measured historical M22 timing (existing `artifacts/team5_m37b/logs/manual2_*.log`: per-fit median 14.4 s, range 10.0–33.1 s; 18-run variant 247.0 s; 24-run 392.7 s), a 10,800 s hard cap, 8-fit/900 s smoke gate, cache reuse and resume/stop rules. These are historical baseline measurements, not a measurement of an unbuilt FSEL-on-M22 runner. H4 owner approval of the cap is still absent. Primary line 68. |
| 8 | **Expected KPI relevance:** explain how the measured metric could translate into Target BACC and what evidence would falsify that link; Source BACC is never Target progress. | **PASS (protocol-level)** | W0099 §9 states the screening link: improved cross-sensor Source-date BACC in both directions is a necessary, not sufficient, signal for improved transfer; it would be falsified by no paired gain, one-direction-only gain, class/air collapse, or no independent future replication. No official BA1/BA2/T or Target gain is claimed; R1/H2 remain open. Primary line 69; `docs/W0095...` R1. |

**Result:** gates **1, 2, 3, 6, 7, 8 are PASS for W0099-v1**; gate **4 is NOT PASSED**; gate **5 is PARTIAL**. Therefore **W0036 is NOT PASSED and the hold remains in force**. The four hold-gates remain: H1/Q40 BLOCKED; H2 independent Target evaluation BLOCKED; H3 full preregistration PARTIAL/NOT FROZEN; H4 compute cap not approved. R1 aggregation and R2 physical mapping remain open.

## 3. What W0099 actually changed

- Added a protocol-specific eight-gate review with evidence paths (this document).
- Closed gates 1, 2, 3, 6, 7 and 8 **for the M22-FSEL protocol version** by fixing the decision question, mechanism, prior-evidence inventory, GO/NO-GO rules, measured-baseline resource plan and KPI falsifiers.
- Added the machine-readable preregistration: [`configs/w0099_m22_fsel_preregistration.json`](../configs/w0099_m22_fsel_preregistration.json).
- Did **not** close gates 4 or 5, did not lift W0036, did not implement the runner, did not start training/inference, and did not access Target.
- No historical results were edited. No new experiment ID (EXP-029/030 or similar) was assigned; W0099 is a protocol identifier only.

## 4. PR #13 and dependency check

Checked on GitHub at the time of W0099:

| PR | State | Head / base | Mergeable state | Note |
|---:|---|---|---|---|
| #8 | open, non-draft, unmerged | `6c4d950` → `main` | unknown | oldest stack PR; `origin/main` has W0031 docs not in the stack |
| #9 | open, draft, unmerged | `f6d2543` → #8 branch | clean | W0044–W0046 |
| #10 | open, draft, unmerged | `c152e63` → #9 branch | clean | W0052–W0053 |
| #11 | open, draft, unmerged | `42aebf6` → #10 branch | clean | W0076–W0087 |
| #13 | open, draft, unmerged | `57982f0` → #11 branch | clean | W0088–W0098 source release; CI run `52523692955` PASS on Ubuntu, Windows and aggregate report |

PR #13 is still current and contains 164 changed files. It is stacked on #8–#11, so it cannot be merged to `main` without resolving that chain. A simulated merge of the stack into `origin/main` (`6230bf8`) showed documentation conflicts in `CHATGPT_HANDOFF.md`, `PROJECT_STATUS.md`, `RESEARCH_WORKLOG.md` and `WORK_PLAN_PYTORCH_ONLY.md`. No merge, rebase, force-push or history rewrite was performed. W0099 changes are local and are not added to PR #13.

## 5. M22-family FSEL preregistration

### 5.1 Decision question

After the W0036 gates and owner authorization are satisfied, does Source-DG FSEL on the M22-family input improve strict-compatible cross-sensor Source BACC over the matched no-FSEL M22 control across the eight Pack×direction contexts, without class collapse?

- **GO:** advance this Source-DG selection approach to a later Q40-valid, independently evaluated replication; do not open Target automatically.
- **NO-GO:** close the M22-FSEL direction for version `w0099-v1`; do not tune k, seeds, epochs, Packs or thresholds afterward.

This is a Source-DG study. The candidate uses unlabeled opposite-Source data for the FSEL shift term; it is **not strict single-sensor zero-shot**. The matched no-FSEL control is strict-compatible (labeled source sensor only). Their results must be labelled separately.

### 5.2 Falsifiable mechanism

M22 uses a dense 7,000-value input assembled from 34 MOX signal rows × 100 temperature positions, support information, and the 14-feature humidity branch. EXP-026/M41 show a large cross-sensor penalty; M42 FSEL shows that ranking features by source discriminability discounted by source-to-opposite shift can improve compact-LDA transfer in P1/P2/P4, though P4 nested was at baseline and P3 did not improve.

**Hypothesis:** some MOX signal cells are strongly class-discriminative on the labeled source sensor but have large, direction-dependent sensor shift; dense M22 gives those cells equal influence. FSEL keeps cells with high source F-ratio and low labeled-vs-unlabeled opposite-sensor shift. If the mechanism is real, the candidate should improve paired Source-date BACC in both directions, especially in Pack/direction contexts with high feature shift. If the shift term is uninformative or the procedure overfits, the candidate will be equal/worse than the matched control, gains will be confined to one direction/Pack, or class recall will collapse.

### 5.3 Prior evidence and novelty

- M22 strict Source references: P1 .3901 (E1) / .3630 (V); P2 .2761 (E1) / .2810 (V); P3 .3559 (E1) / .3743 (V); P4 .3065 (V); the best strict single-Pack result is P4 nested LDA .4224. These are different protocols and must not be combined into one score.
- M42 FSEL (`scripts/team6_m42_dg_lda.py`, `artifacts/team6_m42_dg/summary.json`) applied FSEL only to a 460-dim compact C2+V14 LDA path. P1/P2/P4 outer maxima were exploratory; P4 nested FSEL was .4140; P3 did not beat BASE. `scripts/team6_m42_nested_p4_fsel.py` has no P1/P2/P3 nested confirmation.
- M38b tested compact features with M22 without FSEL; M40/M41 did not implement FSEL-on-M22. A `grep` of current scripts/docs found only the M42 compact-LDA FSEL implementations. Thus the proposed FSEL-on-M22 question is unanswered and is not a repeat of EXP-025–028.

### 5.4 Data, cohort and folds

- **Feature source:** existing legacy PT-005 Source cache tensors plus clean V-sweep-only 14-feature humidity; no cache rebuild, no preprocessing/feature-builder change.
- **Local template cohort:** P1 793 pairs, P2 411, P3 1,025, P4 634 = 2,863 pairs. Pack_3 1,025 is the local owner-confirmed cohort, not the official 1,024-core. Exact IDs, manifests and Q40-valid support are **NOT frozen**.
- **Outer folds:** Pack-local date-LODO, 12 outer Pack×date folds: P1 3 dates (2026-10-06/07/08), P2 2 (2026-10-12/13), P3 4 (2026-10-16/17/18/19), P4 3 (2026-10-19/20/21); both directions separately.
- **Inner selection:** P1/P3/P4 use leave-one-inner-date-out, seed 42 only; P2 has two dates and if one is held out only one inner date remains, so **P2 uses a predeclared fixed k=680 fallback**, not nested selection.
- **Leakage guards:** outer TEST dates never enter FSEL ranking, k selection, normalizer fit, model fit, epoch selection or checkpoint selection; candidate/control use identical IDs, masks, dates, seeds and class order.

### 5.5 Candidate and matched control

**Both arms:** M22-family `ResidualHumidityGateMLP` (`src/torch_native/m20_residual_humidity.py`), 7000→128→64 + 14→32→16 humidity residual gate, GELU, dropout 0.2, fixed 30 epochs, batch 128, AdamW lr 1e-3, wd 1e-4, sqrt Pack-by-class balanced CE (`alpha=0.5`), clean V-sweep-only 14-feature humidity, fixed class order air, Analyte_1…6. Fixed-30 is predeclared; no early stopping and no outer-performance epoch selection.

- **Control:** no FSEL; full original support mask; no opposite-sensor data.
- **Candidate:** FSEL-selected support mask over the 3,400 MOX signal cells (cooling rows 0–16 and heating rows 18–34 × 100 grid positions); mask rows 17/35, the 3,400-value support mask and all 14 humidity features are not FSEL candidates. The selection mask is applied before the existing mask-aware normalizer; no cache/feature-builder edit. No SNORM (M42 SNORM-alone was negative).
- **k grid:** 340, 680, 1,360 signal cells (10%, 20%, 40% of 3,400), transferred in spirit from M42's 50/100/200 of 460 (about 11%, 22%, 43%); this is a declared design choice, not tuned on outer outcomes. P2 fallback k=680.

### 5.6 FSEL score and nested selection

For each fold, only train rows are used:

1. For each of the 3,400 signal cells, use valid labeled source-sensor train rows per class: `n_c`, `mean_c`, `var_c`; compute `between = Σ n_c(mean_c−mean_all)^2`, `within = Σ(n_c−1)var_c`, and `F = between / max(within/(N−7), 1e-8)`.
2. Compute `shift = |mean_source − mean_opposite| / sqrt((var_source+var_opposite)/2 + 1e-8)` using valid rows of the labeled source sensor and **unlabeled** opposite Source sensor.
3. `score = F / (1 + shift^2)`. Eligible only if each class has at least 2 valid labeled source-train rows, both sensors have at least 10 valid rows, and pooled within variance is finite and >1e-8. Missing values are not imputed. Ties: higher score, then lower feature index.
4. Outer FSEL is recomputed on the full outer train for the chosen k. Inner FSEL/k selection uses only inner-train rows. If fewer than k features are eligible, the fold is INVALID; no fallback imputation.
5. P1/P3/P4 choose k by mean inner date-LODO BACC at seed 42 (higher is better; tie within 1e-6 → smaller k). P2 uses fixed k=680. Outer evaluation refits both arms for seeds 42/43/44.

### 5.7 Success, failure, dispersion and stopping rules

**Primary metric:** equal-weight mean over 8 Pack×direction contexts of paired candidate−control Source-date BACC, each context averaged over its outer dates and seeds 42/43/44.

**GO only if all are true:**
- primary gain ≥ **+0.03 absolute** over matched no-FSEL control;
- at least **6 of 8** Pack×direction contexts positive;
- both mean A→B and mean B→A gains positive;
- no context loses more than **0.03**;
- at least 3 of 4 Packs have positive Pack-level gain;
- lower bound of paired date-cluster bootstrap 95% CI > 0;
- no Pack-local class with positive control recall becomes zero-recall; no class recall drops more than 0.10 absolute in any context; air recall drops no more than 0.05 absolute in any context.

**Dispersion:** per-context seed mean/SD; date-fold range; paired date-cluster bootstrap (12 Pack×date units, both directions/seeds retained, 10,000 resamples, RNG 20261229) 95% CI; report worst-case Pack/direction/date/class, not only the mean. Only 2–4 dates per Pack, so CIs are approximate.

**NO-GO:** any primary criterion/guardrail fails → close M22-FSEL for `w0099-v1`; do not relax thresholds, add seeds/k, drop Packs or tune epochs after seeing results. A failed gate closes the hypothesis.

**INVALID/STOP:** any Target access, outer-test leakage, opposite-label use, missing class support, ID overlap, date non-disjointness, cohort mismatch, preprocessing/cache edit, missing provenance or overwrite of historical outputs → immediate INVALID, no numeric primary, no partial report. Resource stop: one fit >120 s, one FSEL ranking >60 s, peak RSS >8 GiB, smoke >900 s, or total >10,800 s. No silent retry; a corrected run is a new protocol version.

### 5.8 Compute budget (protocol plan; not executed)

- Expected fits: 144 outer fits (72 control + 72 candidate) + 144 inner candidate fits at seed 42 = **288 M22 fits**; 72 FSEL ranking contexts.
- Measured historical M22-family baseline: existing `artifacts/team5_m37b/logs/manual2_*.log` show per-fit incremental elapsed median **14.4 s**, range **10.0–33.1 s**; full 18-run variants 247.0 s, 24-run 392.7 s. These are prior both-sensor runs (conservative vs single-sensor strict training), not a measurement of the unbuilt W0099 FSEL head.
- Estimate: 288 × 14.4 s ≈ 4,147 s; 288 × 33.1 s ≈ 9,533 s plus ranking/I/O. Hard total cap: **10,800 s (3 h)** on CPU 8 threads.
- Smoke prefix (after authorization only): Pack_1 outer 2026-10-06 A→B seed 42, inner 2×3 k = 6 candidate fits + 1 candidate + 1 control outer fit = **8 fits**, cap **900 s**, with cohort/mask/no-leakage/class-support/runtime checks; smoke failure stops the full run.
- Cache reuse: existing PT-005 cache and clean V-sweep humidity; record fingerprints; no rebuild. Resume per Pack×direction×date×arm×seed after validation; new versioned output directory only; never overwrite historical outputs.

### 5.9 KPI relevance and falsifiers

Source cross-sensor BACC is a screening metric for cross-sensor generalization, not Target BA2 or official T. A paired gain in both directions with no class collapse would justify a later Q40-valid, independently evaluated replication; it would not establish 0.90. The link is falsified by no paired Source gain, gain only in one direction/Pack, class/air collapse, selection instability across dates, or failure to replicate under a future independent Q40-valid protocol. Source BACC is never counted as Target progress.

## 6. Current model position

- Best reported strict Source result remains **P4 .4224** (nested C0/C1/C2±humidity LDA, P4 only); equal-Pack strict reports are about **.374** with mixed protocols.
- Best non-strict both-Source results are P1 .6175, P2 .5446, P3 .7484, P4 .6750 (equal-Pack .6464), exploratory and not nested; they are not strict zero-shot.
- M42 FSEL is exploratory except P4 nested (at baseline) and P3 no gain; its source-code and metric caveats remain as documented in W0093.
- **0.90 is not reached.** W0099 does not claim a new BACC, a Target result, or a route guaranteed to reach 0.90. The M22-FSEL experiment is a bounded screening step, not a 0.90 solution.

## 7. Concrete next step

**Immediate:** obtain the real H1/Q40 timestamp-bounded annotation/review/adjudication/governance package and the R2 physical/hardware/cohort crosswalk. Until these exist and are independently reviewed, W0036 gate 4 and H1 remain blocked, and no real Source run (including the W0099 smoke) may start. Parallel to that, obtain H4 owner approval for the 10,800 s cap and resolve R1 aggregation for any future Target claim.

**After gates 4/5 and owner authorization:** implement the versioned FSEL-on-M22 runner with synthetic-only tests (no real data), then run the 8-fit smoke and, only if it passes, the preregistered 288-fit Source-DG comparison. The matched no-FSEL control and both directions are mandatory; P2 is a declared fixed-k fallback and P4 is nested. No Target access until H2 and separate owner authorization.

## 8. Verification record

- Read-only documentation/code/log inspection completed; no raw CSV, cache tensor, prediction CSV or Target artifact opened.
- No training, inference, calibration, cache build, preprocessing change, experiment run, or new BACC computation.
- Protocol-only phase: no Python code change and no full pytest run. The implementation amendment in §9 was added later on the same date.
- `configs/w0099_m22_fsel_preregistration.json` parses as JSON, has all 20 required W0086-schema top-level keys and no extra top-level keys; its current SHA-256 is `6e2cfe5064be16956f1c755a213f600cdfde0e20811b4aa96d274c71a835350f` (protocol-only hash was `cc3ae6a2dd601b671fcf807f9ab38cf109271e3a7a4d39e391e26e58c931ed2c`). Expected-fit arithmetic checks to 288.
- No Git mutation, no merge, no rebase, no force-push, no history rewrite. PR #13 and #8–#11 were only read.
- New files: this report and `configs/w0099_m22_fsel_preregistration.json`; worklog appended. No historical result or artifact was overwritten.

## 9. Implementation amendment (same date; synthetic-only)

The W0099 runner was implemented without real data and without lifting W0036:

- `src/torch_native/m22_fsel.py`: mask-aware FSEL score for the 3,400 MOX signal cells, explicit support eligibility, deterministic top-k selection and mask-restricted feature tensors. The 14 humidity features, mask rows and Target path are outside the selector.
- `scripts/team6_w0099_m22_fsel.py`: nested k selection inside outer train, P1/P3/P4 inner date-LODO, P2 fixed-k fallback, matched no-FSEL control, both directions, seeds 42/43/44, strict seven-class metrics, per-class precision/recall/F1 and confusion outputs, selection/provenance outputs.
- Fail-closed guard: `--real` requires an external authorization manifest containing the exact W0099 config SHA-256 and PASS gate 4/5 plus owner/W0036 approval. No such manifest exists; `--synthetic-smoke` only generates tensors. No real data path was executed.
- Synthetic validation: `tests/torch_native/test_m22_fsel.py` 10 tests PASS (FSEL mechanism, no opposite labels in API, selection/sentinel semantics, split disjointness, P2 fallback, outer-test non-influence on inner k, authorization fail-closed, config constants). `--synthetic-smoke` PASS with 6 outer rows/12 inner rows; it uses shortened k/epochs and is not a BACC result.
- Fixed during implementation: selection changes now zero unselected signal values as required by the M22 mask contract; macro-F1 is computed from confusion precision/recall, not mislabeled mean recall.
- Fallback hypothesis (separate mode): if M22-FSEL is NO-GO, retain the M22-family architecture and move to non-strict both-Source M34/M40 (per-sensor train normalization + sensor-balanced batching + both-Source augmentation), only if the official rules permit that mode. It must never be reported as strict zero-shot.
- Verification boundary: no raw data, cache, prediction, Target, training, inference, calibration or real experiment; no full pytest; no Git mutation. The next implementation step is only after gates 4/5 and owner authorization.

**Publication note:** these W0099 files were subsequently added to the existing draft PR #13 branch `release/w0088-w0097-source-20261229`; no merge, rebase or history rewrite was performed.
