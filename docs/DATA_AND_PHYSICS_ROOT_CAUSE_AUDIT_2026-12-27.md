# Data and measurement-physics root-cause audit - W0037 (2026-12-27)

## Executive conclusion

The current evidence does not support a single root cause such as "the neural network is too small". The low seven-class score is the combined result of several separable problems:

1. **The historical pooled training label contract is invalid across Packs.** M13 removes the Pack prefix from Pack::Analyte_i and maps equal suffixes to one global class ID. Organizers explicitly warned in Q58 that the same suffix can identify different chemicals in different folders. M18/M20/M22 inherited this pooled label ontology. Their metrics remain historical run results, but they are not proof that one global seven-class chemistry label was learned correctly.
2. **The physical feature eligibility contract is not fully closed.** The old PT-004 Pack_4 selector could choose incomplete/non-paired sweeps while marking samples feature-ready. PT-005 introduced a paired V-cycle selector and has a substantially better Source-derived basis, but its numerical boundaries are reconstructed rather than organizer-approved. Q61 still leaves below-200 deg C use unanswered.
3. **The current compensated tensor discards information.** M_feature is built from an analyte curve compensated against an average of the first and third air phases. That is compact and stable, but it removes separate absolute pre-air/post-air levels and the residual response as independent signals. Old M10 results show those phase-level and residual features carry information within a sensor.
4. **The measured chemical response is not invariant between sensor sides/Packs.** EXP-026 finds a substantial same/cross-sensor Source gap; EXP-027 finds Pack-dependent shift directions and sizes, not one universal affine shift. A single global baseline/gain correction is not supported.
5. **Available channels and temperature support are heterogeneous.** ADC ceiling and missing-channel support constrain the usable response. R11/R12 are unavailable in Pack_4, and support for R1/R2 can also be small over parts of the grid. The mask preserves missingness; it cannot recreate unmeasured signal.
6. **Some class pairs are already close in the existing feature representation.** Older within-Pack centroid diagnostics show low pairwise distances for several problem pairs. This is evidence of limited representation separation, not proof of an irreducible physical limit.
7. **MOX physics gives credible confounders.** Surface adsorption/desorption kinetics depend on operating temperature; water vapour can compete for adsorption sites, change baseline resistance and affect response/recovery. The project's phase residuals vary materially by Pack and file side. These are plausible mechanisms, not individually proven causes of this project's score.

**Consequently:** another architecture or loss sweep is premature. The priority is to establish a chemically valid, Q40/Q61-compliant, Pack-local signal contract and understand what information the present compensation removes. EXP-029 remains on hold; no experiment, model run, Target inference or preprocessing change is authorised by this audit.

## 1. Evidence boundaries and comparability

This review uses existing committed documentation, existing local aggregate reports/metadata and read-only source-code inspection. It did not process raw CSV data, load feature cache tensors, read sample-level prediction files, fit a model or transform, access Target data, rebuild a cache or run an experiment.

The historical results below are not all directly comparable:

- M10 through M22 were developed on earlier PT-004/M13 feature paths and in some cases pooled labels across Packs. They are useful for identifying representation risks and physical hypotheses, not as evidence of a currently compliant competition pipeline.
- EXP-025/026/027/028 are later PT-005 Pack-local Source studies. They measure Source-domain transfer/diagnostics; they are not Target scores.
- The local Target holdout used for M18/M20/M22 is reused research evidence, not an untouched test.
- The old Pack_4 Q40 audit applies to the PT-004 feature path. PT-005 changed the selector; do not transfer the old PT-004 failure mechanically to PT-005. PT-005 is nevertheless not formally approved against organizer numerical limits.

## 2. Root-cause map

| Constraint | Project evidence | Confidence | Consequence |
|---|---|---|---|
| Cross-Pack class ontology | Q58; M13 stack_batches strips Pack:: and pools suffixes | **Confirmed protocol/code mismatch** | Historical pooled M18/M20/M22 class metrics cannot establish chemically valid global seven-class learning |
| Thermocycle selection | PT-004 Pack_4 audit: 0/3,811 selected phase pairs met a deliberately broad full-V diagnostic envelope; PT-005 later selects a paired V around one trough | **Confirmed for old PT-004; improved but not officially closed for PT-005** | Feature-ready alone is not proof of target-eligible physical cycle selection |
| Low-temperature eligibility | Q61 unanswered; primary EXP-027 region starts at 200.101 deg C; below-200 support is sparse/ADC-limited in some Packs | **Confirmed open policy** | Do not treat below-200 deg C features as target-approved |
| Missing/censored channel support | Q23/Q31; Pack_4 has no R11/R12 support in historical M10/M15 diagnostics; ADC ceiling is missing, not signal | **Confirmed measurement limitation** | Masking avoids false zeros but cannot recover lost response dimensions |
| Within-sensor class overlap | M10 same-sensor improvement; M15 Pack-local centroid distances small for some analyte pairs | **Supported, not a formal information ceiling** | Some classes may not be sufficiently distinct in the current response representation |
| Cross-sensor domain shift | EXP-026 same 0.487901 vs cross 0.283834 on 2,863 matched Source IDs; EXP-027 shifts differ by Pack/class/leg | **Strong Source evidence** | No single global affine correction or universal transfer map is justified |
| Baseline/residual contamination | M10 phase summary shows post-purge residual sign varies by Pack and file side | **Strong signal of heterogeneity; compensation impact not isolated** | Treating first and third air phases as equivalent clean baseline may introduce a Pack-/sensor-dependent residual |
| Temperature/humidity sensitivity | MOX literature; M18 humidity result; M14 thermal-feature trial was NO-GO | **Physically credible; project-specific causal contribution unquantified** | Environmental inputs and actual element temperature need separation from analyte chemistry |
| Acquisition-date/batch confounding | Date-held-out metrics and date effects vary; no complete randomization/acquisition-order audit in this review | **Open hypothesis** | Must not infer chemistry from a date/session-correlated baseline without checking the manifest/acquisition sequence |

## 3. Label ontology: a direct validity blocker

The M13 pooling code in scripts/run_m13_multipack_source_training.py::stack_batches() drops the Pack scope and maps every matching suffix into the global CLASS_NAMES order. That is exactly the assumption the organizer's Q58 warns against: Analyte_2 in one Pack need not be the same chemical as Analyte_2 in another Pack. This is a direct code/protocol incompatibility, not a speculation about model capacity.

Implications:

- Do not interpret pooled M13/M18/M20/M22 analyte classes as a chemically consistent global ontology.
- Their numeric metrics must be retained as historical measured results, not silently deleted or rewritten.
- This issue does not invalidate Pack-local EXP-025/026 class comparisons on their own terms. Those diagnostics preserve Pack-local labels.
- A true cross-Pack chemical model requires an organizer-provided Pack-local label to chemical identity crosswalk. Until then, keep class encoding Pack-local.

## 4. Physical measurement and thermocycle selection

### 4.1 Old PT-004 path

The full Pack_4 Source audit for the old PT-004 path processed 635 SourcePlan IDs and 3,811 selected phase sweep pairs. None met a deliberately broad diagnostic envelope representing a full high-to-low-to-high V. The selector could return feature_ready=true even where cooling/heating halves were incomplete, not temporally paired, or near the ~300 deg C service region. This is a concrete example of why engineering readiness is not the same as physical eligibility.

This finding is specific to the old PT-004 Pack_4 path; it must not be generalized to every Pack or to PT-005.

### 4.2 PT-005 improvement and remaining qualification

The PT-005 selector now:
- identifies a high-temperature run before a global trough and a high-temperature run after that same trough;
- enforces minimum leg spans, endpoint agreement, cycle duration and trough position;
- rejects a sustained service-band dwell around 295-305 deg C;
- uses UserLabel phase blocks, while retaining native timestamps/cadence.

Its configured source-derived values include high-run >=340 deg C, trough 160-200 deg C, each leg span >=160 deg C, endpoint peak mismatch <=15 deg C, total cycle >=25 s, and service-band dwell <=2.5 s. These are engineering thresholds, not an organizer-issued numerical specification. Q40 sets the physical restriction; Q61 does not yet confirm whether below-200 deg C points are allowed.

EXP-027's primary diagnostic used PT-005 positions >=200 deg C (86 bins; first 200.101 deg C) and reported median synchronized common-valid coverage of P1 84.9%, P2 79.1%, P3 96.5%, P4 95.3%. The below-200 deg C sensitivity had very sparse P2 support (0-4 eligible pairs per cell in the reported sensitivity). This is consistent with ADC-related mask loss, but does not prove that the remaining valid high-temperature grid is the complete official feature contract.

## 5. What the current representation keeps and loses

PT-005 M_feature contains compensated conductance curves for cooling/heating, 17 channels x 100 temperature positions, plus a mask. Compensation estimates the air reference as the mean of the first and third phases, then subtracts the analyte-phase curve (configured sign is the organizer's air-minus-analyte convention). The validity mask is the intersection of the three phase supports.

This has useful properties: it suppresses some baseline variation, prevents extrapolation across unsupported temperatures, and preserves missingness. It also removes or entangles potentially useful information:

- separate absolute pre-purge and post-purge resistance levels;
- post-purge residual shape as its own response;
- absolute analyte response level before compensation;
- explicit recovery kinetics between analyte and post-purge;
- some temperature/time-history information beyond the gridded cooling/heating curves.

M10 tested a separate 255-feature phase-aware log-resistance representation with absolute phase levels, delta_analyte = logR_analyte minus logR_pre, delta_post = logR_post minus logR_pre, thermal slopes/integrals and heating-cooling hysteresis. It improved same-sensor BACC (M7 .4705 to M10 LDA .5901), but did not improve mean strict cross-sensor BACC (M10 LDA .2399 vs full M0 .2581); best candidate air recall also collapsed (.363 vs .819 for M0). Therefore, M10 is evidence that phase-level information exists, not evidence that simply adding it solves transfer.

M11's feature ablation also found that adding delta_post helped some A3/air discrimination versus analyte-only features, while removing post features hurt those classes. This supports keeping post-purge as a distinct measured phase in any future physical analysis; it does not justify using post-purge as a clean baseline.

## 6. Baseline and residual response are not uniform

The M10 phase-sign summary shows R1/R2 analyte delta_logR is predominantly positive in every Pack/file-side group, but post-purge residual signs are not consistent:

| Pack | File side | Analyte delta-logR R1/R2 | Post-purge delta-logR R1/R2 |
|---|---|---|---|
| P1 | A | +0.089 / +0.087 | -0.121 / -0.118 |
| P1 | B | +0.223 / +0.223 | +0.197 / +0.195 |
| P2 | A | +0.127 / +0.130 | +0.103 / +0.103 |
| P2 | B | +0.055 / +0.055 | -0.070 / -0.068 |
| P3 | A | +0.090 / +0.091 | -0.074 / -0.075 |
| P3 | B | +0.177 / +0.178 | +0.172 / +0.171 |
| P4 | A | +0.180 / +0.187 | +0.234 / +0.240 |
| P4 | B | +0.094 / +0.099 | -0.023 / -0.029 |

This is strong evidence that the third phase is not uniformly equivalent to the first phase. It may contain residual analyte, different recovery state, acquisition-condition differences, or sensor-side effects. The current average of first and third phases may therefore create a baseline estimate whose error changes by Pack/file side.

**Not yet proven:** the table is an older M10 summary on an earlier phase-feature pipeline. We have not run a controlled decomposition on the current PT-005 cache to quantify how much this residual shifts the current compensated feature, and no new test is authorized here. This is a high-priority mechanism to investigate after Q40/Q61 feature eligibility is signed off.

## 7. Channel support and class separability

### 7.1 Missing signal dimensions

Q23 allows ADC-over-limit values to be treated as missing; Q31 says partial R11/R12 missingness is related to reaching the ADC ceiling. These values must not be interpreted as physical resistance plateaus or replaced with valid-looking zeros.

Historically, M10 found R11/R12 absent in Pack_4, leaving R1/R2 as the only usable channels. M15's older Pack_4 feature support table shows zero support for R11/R12 and low mean grid support for R1/R2 in the reported problem analyte group (roughly 0.10-0.19 by leg/file side). This is an old-pipeline diagnostic and should not be treated as a measured PT-005 support rate, but it demonstrates that channel count alone is not channel information.

A mask prevents the model from confusing missing positions with measurements. It cannot restore information never acquired or censored at the ADC ceiling.

### 7.2 Local class overlap

M15's Pack-local pairwise centroid audit reports small standardized distances for some analyte pairs:
- P1 A: A4-A5 0.163;
- P2 B: A2-A4 0.076;
- P3 A: A4-A5 0.182;
- P4 A: A2-A4 0.090 and A4-A5 0.228.

The old M15 own-centroid fraction for the selected difficult-analyte subset ranged about 0.35-0.48 across Pack/file-side groups. These statistics are simple centroid diagnostics on an older feature pipeline, not a Bayes-error estimate and not proof that the classes are physically indistinguishable. They do show that some class groups are not well separated even before cross-sensor transfer is considered.

M16's hard-pair margin intervention did not fix this: Target BACC fell from .301011 to .297867, with no improvement on its preregistered gate. M17 structured-support augmentation reduced Source CV BACC from .478407 to .465241 and failed its Source gate. These are negative results against assuming that a loss tweak or synthetic support perturbation repairs the underlying signal.

## 8. Sensor transfer is heterogeneous, not one offset

EXP-026's matched common-ID comparison measured Source same-sensor BACC .487901 and cross-sensor BACC .283834, a paired gap of -0.204068; cross-sensor was lower in 71/72 paired run comparisons. This is strong evidence of transfer degradation under the registered PT-005/MLP protocol, but still not a Target score.

EXP-027 showed repeated R1/R2 feature shifts in 78/112 primary Pack-local class x leg x channel cells. Only P3/P4 met the Pack-level breadth gate (2/4 Packs; the preregistration required 3/4). P3's supported shifts were usually positive A-to-B; P4's mostly negative; P1/P2 did not pass breadth. Thus one universal sign or global affine sensor correction is unsupported.

M11's old leave-one-Pack-out PDS mapping also failed: mean strict cross-sensor BACC was .1385-.1541, while its R1/R2 LDA no-mapping reference was .2704; the shuffled negative control was .1520, close to the mapped result. This argues against that shared cross-Pack mapping approach. However, after Q58, it is not a valid test of a known chemical crosswalk because same Analyte suffixes may not denote the same substances. Do not retry PDS or infer chemical equivalence from it.

EXP-028 then showed the classification errors are Pack-, direction- and class-dependent (for example P2 B-to-A analytes mapped to air; P3 A-to-B multiple analytes mapped to A1; P4 B-to-A multiple analytes mapped to A3). The error destinations do not map monotonically to EXP-027 shift repeatability. Feature shift is real in parts of the Source cohort, but it is not itself a causal explanation for the classifier's class collapse.

## 9. MOX physics: plausible mechanisms, not project-specific proof

The physical literature supports several mechanisms that must be considered in a metal-oxide chemiresistor:

- The response depends on gas adsorption/desorption and surface-reaction kinetics; both sensitivity/selectivity and response/recovery times depend on operating temperature.
- Water vapour can compete with analyte molecules for surface adsorption sites, form hydroxyl species, alter baseline resistance and change sensitivity/response times.
- Therefore, the same gas can produce different response curves when element temperature, humidity, exposure/recovery history or surface state differs.

Relevant reviews:
- Frontiers review, Influences of Semiconductor Metal Oxide Properties on Gas Sensing Characteristics (2021), especially temperature/humidity section: https://www.frontiersin.org/journals/sensors/articles/10.3389/fsens.2021.657931/full
- Review in PMC, Metal oxide semiconducting nanomaterials for air quality gas sensors: operating principles, performance, and synthesis techniques (2022), humidity and temperature sections: https://pmc.ncbi.nlm.nih.gov/articles/PMC9023411/

Project-specific observations consistent with these mechanisms:
- M14's 27 thermal-context features did not create a robust cross-sensor gain (M14 .301949 vs M13 .301011, preregistered NO-GO). This does not prove thermal dynamics are irrelevant; it shows that those aggregate thermal summaries were insufficient.
- M18's optional humidity branch became the best historical Target research reference (.406282), but M20 residual gating (.404075) and M22 (.403021) did not improve it. Humidity is a potentially informative covariate, not a complete explanation or stable transfer solution.
- BME is optional and may be absent/all-zero; it cannot be a mandatory inference dependency.

## 10. What remains unproven

No current evidence isolates the dominant causal contribution of:
- true chemical cross-sensitivity versus insufficient concentration separation;
- post-purge carryover versus baseline estimation error;
- sensor sensitivity/gain/offset versus element-temperature or heater-control mismatch;
- physical chip identity/aging/poisoning (experiment-to-physical A/B mapping is still unavailable);
- date/session acquisition effects or class-order confounding;
- label annotation errors or sample quality issues;
- the relative contribution of the under-200 deg C region to target performance.

The organizer explicitly said they do not have a supported diagnosis of Source-to-Target degradation (Q53); these causes must remain our hypotheses, not be attributed to organizers.

## 11. Prioritized recovery actions - no experiment authorized

1. **Close ontology first:** obtain the Pack-local chemical crosswalk or permanently preserve Pack-scoped class IDs. Audit every pooled loader/loss/metric path for suffix pooling. Do not use global pooled M18/M22 class claims as chemistry truth.
2. **Close physical input eligibility:** get Q40 numerical V bounds, phase-to-physical sweep mapping and Q61 below-200 deg C answer. Keep PT-004/PT-005 fingerprints separate; no ad hoc selector/compensation change.
3. **Audit the baseline assumption:** use existing M10 phase summaries to formalize pre-air versus post-air residual as a separately measured state. Determine exactly which current PT-005 information is discarded by compensation. Do not assume the post phase is clean air.
4. **Audit support, not only channel count:** distinguish ADC censoring, structural absence, interpolation support and phase-intersection loss per channel/leg/file side. A valid zero mask must never be treated as a signal.
5. **Separate three ceilings:** (a) within-sensor Pack-local class separability; (b) cross-sensor penalty on the same Pack-local classes; (c) temporal/Pack variation. Report each separately; never collapse these into one Source score.
6. **Close scoring and independent validation:** clarify Q11/Q15 and Q43/Q55/Q57; verify if the promised Q59 paired self-check data was actually delivered and its permitted use. Do not reuse the existing local Target holdout for iterative selection.
7. Only after these blockers close, design one end-to-end feature/classifier candidate on an eligible feature contract. It must preserve per-Pack semantics, use the same physical feature rules across Packs, pass Source date-held-out and same/cross controls, and then be tested once on an independent authorized holdout.

**Decision:** This audit is an evidence map, not a new experiment. It does not authorize EXP-029, EXP-030, model training, Target inference, calibration, transform fitting, preprocessing changes or cache rebuild. M0/PT-004/P8 defaults stay unchanged; M23 stays frozen; PT-005 remains research-only until the organizer contract is closed.
