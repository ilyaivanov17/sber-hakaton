# Research strategy reset - W0036 (2026-12-27)


## W0043 current-scope amendment — active MOX answers and temperature contract (2026-12-27)

W0040 narrowed the active organizer record to the two supplied transcript fragments and answered MOX facts only. Shared-table unanswered rows are archive-only and must not be reactivated as MOX blockers or follow-ups. Earlier references in this W0036 document to the shared-table low-temperature question identifier are superseded: the active MOX answer record contains no universal numeric lower-temperature cutoff. Do not invent a 200 °C truncation.

The current actionable temperature rule is the qualitative Q40 answer: exclude gas-replacement/service holds, short service loops/transitions and unstable segments from target features; retain normal monotonic crossings through approximately 300 °C when they are part of an informative V sweep. Do not treat the PT-005 295–305 °C / 2.5 s engineering setting as official policy. See W0043 data contract and builder design for the mask and failure policy. This amendment does not relax any W0036 experiment approval gate.

## Executive decision

**Stop the experiment treadmill. EXP-029 is NOT authorized and must not be started.** The proposed EXP-029 class-destination separability diagnostic is another descriptive Source analysis; EXP-028 already shows where classes collapse, but neither establishes a mechanism that can improve valid Target performance. Running it now would add another report without a justified decision or credible path to the KPI.

The project has useful evidence, but it does **not currently have a validated route from approximately 0.40 Target BACC to 0.80**. We must say this plainly. The next phase is a strategy and protocol reset, not another model run.

This is a research hold, not project cancellation. Existing results, caches, branches and artifacts remain preserved. Production M0/PT-004/P8 defaults remain unchanged; M23 stays frozen, unimplemented and untrained; PT-005 is not production-promoted.

## 1. Evidence that invalidates the previous "one more experiment" rhythm

| Evidence | Result | What it tells us | What it does not prove |
|---|---:|---|---|
| M18 strict-zero-shot Target | BACC 0.406282; Macro-F1 0.365621 | Best validated local Target research reference so far | Official competition score or Q40-compliant final pipeline |
| M20 strict-zero-shot Target | BACC 0.404075; Macro-F1 0.364652 | Did not improve on M18 (BACC -0.002207) | That humidity gating is a useful Target intervention |
| M21 | Source BACC 0.582499; Source gate failed; no Target evaluation | Whole-modality dropout did not pass the Source gate | Any Target gain |
| M22 strict-zero-shot Target | BACC 0.403021; Macro-F1 0.361270 | Did not improve on M18 (BACC -0.003261) | That better Source metrics predict better Target transfer |
| M20/M22 Source CV | M18 0.587424; M20 0.590809; M22 0.599583 | Source metrics rose modestly across these versions | Target improvement: Target results went in the opposite direction |
| EXP-025 actual cross-sensor Source OOF | Equal-weight 8-context mean BACC 0.281841 | Existing PT-005 cross-sensor generalization is weak | Target BACC |
| EXP-026 matched Source control | Same-sensor 0.487901 vs cross-sensor 0.283834; delta -0.204068; 2,863 common IDs | Large transfer penalty in this matched Source comparison | A causal explanation or a direct estimate of the official Target score |
| EXP-027 | 78/112 repeatable cells; 2/4 Packs passed vs preregistered 3/4 requirement | Broad repeated-shift hypothesis failed its registered gate | Permission to relax the gate or promote a Pack-specific correction |
| EXP-028 | Pack/direction/class error decomposition completed | Failure destinations and class-specific collapses are now described | A proven physical cause, feature remedy or model improvement |

The same local Target research holdout has already been used by previous research models. It is not an untouched independent test set. Repeatedly checking it after each model change would turn it into a tuning signal and inflate confidence. No further iterative model selection may use it.

**Interpretation:** We have not demonstrated a monotonic path toward 0.80. M20/M22 show that a Source-CV gain can fail to transfer. EXP-025 through EXP-028 diagnose weaknesses but do not supply a tested correction. The current Target gap to 0.80 is 0.396979 BACC; the 0.90 stretch gap is 0.496979. Do not extrapolate a number of experiments or promise that the target is reachable from current evidence.

## 2. What is actually blocking progress

### A. Evaluation protocol is not fully settled

The official BA1/BA2 aggregation, held-out/deferred/hidden-set construction and scoring/calibration regime remain unresolved in the recorded organizer answers (Q11/Q15 and Q43/Q55/Q57). Until those are explicit, optimizing a locally assumed metric can optimize the wrong objective.

### B. Feature eligibility and physical phase semantics are not fully signed off

Q13 confirms the semantic UserLabel order purge -> analyte -> air; Cycle=1 is historical. Q40 excludes service/unstabilized regions from the target model/demo, but exact numeric boundaries and physical sweep correspondence remain unresolved. Q61 below-200 C eligibility is unanswered. PT-005 source-derived diagnostics are not equivalent to official Q40 approval. Do not patch preprocessing or promote PT-005 by inference.

### C. Class ontology and hardware mapping remain incomplete

Q58 warns that the same Analyte_i suffix can mean different chemicals in different Packs. Physical experiment-to-sensor A/B mapping is also unresolved (Q58/Q75). Keep class semantics Pack-local. Do not pool suffixes or claim chemical equivalence.

### D. Representation and transfer are both weak

EXP-026 shows that the cross-sensor penalty is substantial, but the same-sensor comparator is also far below 0.80. Therefore, "just correct domain shift" is not a sufficient evidence-based plan. We need to establish whether the current feature representation contains enough class information under a protocol-compliant phase selection, then separately address transfer.

### E. Available Target evidence is not independent enough for repeated tuning

M18/M20/M22 Target evaluations are historical research evidence on a reused local holdout. A future result used to choose among many variants cannot be presented as an unbiased final estimate. A genuinely fresh organizer-provided self-check/test set, if delivered and authorized for this role, is materially more valuable than another reuse of the same holdout.

## 3. New operating mode: decision-driven research only

No experiment is approved just because it is the next numbered item. Every future experiment must pass all gates below before code or compute starts:

1. **Decision question:** name the concrete engineering/model decision that the result will settle. If both possible outcomes lead to the same next action, do not run it.
2. **Mechanism:** state a falsifiable physical/statistical explanation for the expected failure and why the proposed intervention should change it. Correlation or another descriptive plot is not a mechanism.
3. **Evidence and novelty:** inventory existing reports, code, tests and cached aggregates first. Show exactly what is unknown and why existing outputs cannot answer it. No repeat of EXP-025 through EXP-028 or rebuild of the PT-005 cache without a material, fingerprinted reason.
4. **Protocol eligibility:** resolve the organizer constraints relevant to the method, or explicitly design a source-only study that cannot be mistaken for an eligible target method. No prohibited phase regions, cross-Pack chemical pooling, target-statistic fitting or unauthorized adaptation.
5. **Validation path:** define the independent unit, folds, seeds, baselines, primary metric, per-class/Pack/direction guardrails and a genuinely independent final evaluation source. The reused local Target holdout cannot be used for repeated candidate selection.
6. **Preregistered decision gates:** set GO/NO-GO thresholds and failure handling before execution. A failed gate closes the hypothesis; do not lower thresholds after seeing results.
7. **Resource budget:** provide a bounded smoke/preflight, estimated runtime from measured baselines, cache-reuse plan, checkpoint/resume strategy and explicit stop condition. Avoid another large multi-seed run until a cheap check demonstrates the required signal.
8. **Expected KPI relevance:** explain how the measured metric could translate into Target BACC and what evidence would falsify that link. Source BACC is never counted as Target progress.

If any gate is missing, the experiment is rejected or returned to design. Do not create a new EXP number for an idea that has not passed these gates.

## 4. Ordered recovery plan - no model run is authorized by this document

**Step 1 - Freeze and reconcile evidence.** Keep M18 as the best historical Target reference. Preserve M20/M21/M22 and EXP-025 through EXP-028 as completed evidence. Do not rerun them. Do not promote a Source-only result as Target progress.

**Step 2 - Close protocol blockers.** Obtain explicit organizer answers for score aggregation, the official evaluation/calibration mode, Q40 permitted V-cycle boundaries and phase mapping, Q58 Pack-local chemistry crosswalk, physical A/B mapping and Q61 low-temperature eligibility. Verify whether the promised additional paired self-check data actually exists and what its permitted use is; do not assume delivery or official status.

**Step 3 - Establish the valid data/feature contract.** Only after Step 2, define which measurements, physical temperature legs, channels and class labels are eligible. Preserve old fingerprints; any corrected preprocessing must be a new version with its own tests and provenance. Do not mutate PT-004/PT-005 history.

**Step 4 - Form one end-to-end candidate, not a model zoo.** Its hypothesis must address both (i) class-information limitations visible in same-sensor results and (ii) the separate cross-sensor penalty. Use Pack-local label semantics unless an organizer crosswalk explicitly proves equivalence. First test the candidate using Source-only, date-held-out, per-Pack/per-direction validation that mirrors the final contract.

**Step 5 - One frozen independent evaluation.** Only after protocol and Source gates pass, evaluate one frozen candidate on a genuinely independent, authorized paired holdout. Keep the existing reused local Target results as historical references, not an endlessly queried tuning oracle. Report uncertainty, per-class recall, Pack/direction variation and failure cases, not only a single mean.

**Step 6 - Make an honest feasibility decision.** If the protocol-compliant candidate and independent data do not show a large, repeatable gain, report that 0.80 is unsupported under the available data/features. Do not disguise this conclusion with more experiments.

## 5. Immediate prohibitions and allowed work

Until a new strategy review explicitly lifts the hold:

- **Do not start EXP-029.**
- No new model fitting, hyperparameter sweep, training, inference or Target-label access.
- No Target adaptation, pseudo-labeling, calibration, threshold tuning or target-statistic fitting.
- No cross-Pack pooling of Analyte_i; no ad hoc PT-005/PT-004 preprocessing edits or production promotion.
- No PT-005 cache rebuild, EXP-025/026/027/028 rerun, or repeated full regression without a material code/protocol/release reason.
- Preserve all untracked files and artifacts; never use broad Git staging or cleanup.

Allowed next work is bounded and decision-oriented: documentation reconciliation, organizer protocol follow-up, code/provenance review against existing artifacts, and designing the single end-to-end recovery candidate. Each task must close a known blocker or settle a concrete decision.

## 6. Current checkpoint

- Current research branch: research/exp026-aggregate-review-20261226.
- PR #8 remains open against main, unmerged; main remains a04df4714ea844e38de31f34a296ab8f4c67b1e7 at this checkpoint.
- W0036 records the strategy reset and supersedes W0035's proposed EXP-029 next step.
- Production M0/PT-004/P8 unchanged; M23 frozen; PT-005 not production-promoted.
- This is a strategy hold, not a claim that the KPI is impossible. Current evidence does not justify promising 0.80 or prescribing another experiment number.
