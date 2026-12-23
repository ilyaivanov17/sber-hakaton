# M17 — Source-Only Structured Channel/Support Robustness

**Date:** 23.12.2026
**Stage:** M17 research; strict zero-shot; production unchanged.
**Baseline:** M13 M0 (target 0.301011; source CV 0.478407).
**Config:** [configs/m17_structured_support_robustness.json](../configs/m17_structured_support_robustness.json)
**Artifacts:** `artifacts/m17_structured_support_robustness_20261223/`
**Scripts/module/tests:** [run_m17_source_cv.py](../scripts/run_m17_source_cv.py), [run_m17_final.py](../scripts/run_m17_final.py), [m17_support_aug.py](../src/torch_native/m17_support_aug.py), [test_m17_support_aug.py](../tests/torch_native/test_m17_support_aug.py)

## Verdict: **NO-GO at the predeclared source gate; target evaluation intentionally not run**

The training-only structured channel dropout was active and implemented correctly, but it **degraded source-only validation beyond the predeclared gate**: source CV BACC **0.465241** vs M13 **0.478407** (**−0.013166**), macro-F1 **0.417534** vs **0.436466** (**−0.018932**), max class recall drop **0.075257** (Analyte_5). The predeclared gate required BACC ≥ M13−0.005, no class drop >0.05, macro-F1 ≥ M13−0.01. Gate **FAIL**, so the 6 final target models / 24 target runs were **not trained or evaluated**. M17 is **NO-GO**; M13 M0 remains the baseline. No target BACC can be claimed for M17.

---

## 1. Preflight (actual feature/mask mechanics)

- Feature tensor: `[N,36,100]`; rows **0–16** = cooling R1–R17; row **17** = shared temperature-support; rows **18–34** = heating R1–R17; row **35** = shared temperature-support.
- Feature mask: `bool[N,2,17,100]` in (cooling, heating) × R1–R17 × 100 temperature grid. Mask-true positions hold finite features; **mask-false signal cells are exactly zero**; shared support rows 17/35 are binary and remain unchanged by channel dropout. `validate_feature_batch` / `validate_feature_mask_batch` enforce this.
- Model input: masked signal X flattened (3600) + mask flattened (3400) = **7000**, M13 mask-aware MLP; cache/preprocessing untouched.
- Channel dropout mechanism: for chosen channel c, set feature rows c and 18+c to 0 over all 100 grid points and set `mask[:,c,:]=False` for both directions; leave shared support rows, other channels and labels unchanged; validate.
- Source support preflight: A→B 2,730 samples, mean mask support 0.1060, min 0.00059, mean 4.21 available channels/sample; B→A 2,849 samples, support 0.1094, mean 3.57 available channels/sample. Distribution: A→B {2:501, 3:1, 4:1436, 6:792}; B→A {2:617, 4:2232}; **0% of samples have <2 available channels**; R1/R2 available 100%; R11/R12 available 81.6% (A→B) / 78.3% (B→A). No sample can lose all useful support under the "≥2 available" rule.
- `no cache/preprocessing change` confirmed.

## 2. Targeted tests and M13 equivalence

- **8/8 tests passed** (`tests/m17_targeted_tests.log`): available channels; mask-correct channel exclusion (features zero, mask false, shared rows unchanged, other channels unchanged, ≥3 channels remain when 4 available); p=0 identity; single-channel samples skipped; only available channels selected; deterministic with fixed seed; labels unchanged; no NaN/Inf; model input dimension and finite logits; training finite.
- **p=0 equivalence:** M17 at p=0 on the fixed A→B Pack_1 2026-10-06 fold, seed 42 exactly reproduced M13 source CV: **0 differing predictions**, BACC 0.41191 both, best epoch 11 both. The M13 training recipe is preserved; only the training-batch augmentation differs.
- Target/label handling: augmentation uses masks only (no labels, Pack ID, or target characteristics); validation and target inputs are never augmented.

## 3. Augmentation behavior in source CV

- p = 0.20 fixed; only training batches; validation original. Mean augmented fraction across 72 runs: **0.200514** (per-run range 0.1986–0.2021), exactly as designed.
- Channel drop totals (all 72 runs): R1 **194,320**; R2 **190,832**; R11 **124,186**; R12 **123,783**; R16 16,199; R17 15,902. R1/R2 are dropped most often because they are 100% available; R16/R17 only when present. No all-channel loss; no sample with <2 channels.
- Mean support before → after augmentation per training epoch: **0.107615 → 0.102381**; validation support unchanged. No NaN/Inf; no support-emptying.

## 4. Source-only validation and gate (72 runs; 12 folds × 2 directions × 3 seeds)

| Metric | M13 M0 | M17 p=0.20 | Δ |
|---|---:|---:|---:|
| Source CV BACC | **0.478407** | **0.465241** | **−0.013166** |
| Source CV macro-F1 | **0.436466** | **0.417534** | **−0.018932** |
| A→B BACC | 0.459821 | 0.443569 | −0.016252 |
| B→A BACC | 0.496993 | 0.486914 | −0.010079 |
| Pack_1 | 0.487295 | 0.479463 | −0.007832 |
| Pack_2 | 0.464322 | 0.455259 | −0.009063 |
| Pack_3 | 0.580413 | 0.564625 | −0.015788 |
| Pack_4 | 0.342901 | 0.325162 | −0.017739 |

**Per-class source recall:**

| Class | M13 | M17 | Δ |
|---|---:|---:|---:|
| air | 0.9249 | 0.9215 | −0.0034 |
| Analyte_1 | 0.4129 | 0.4064 | −0.0065 |
| Analyte_2 | 0.2045 | **0.2189** | **+0.0144** |
| Analyte_3 | 0.7010 | 0.7153 | +0.0142 |
| Analyte_4 | 0.3306 | **0.3568** | **+0.0262** |
| **Analyte_5** | **0.3139** | **0.2386** | **−0.0753** |
| Analyte_6 | 0.4611 | 0.3993 | **−0.0618** |

**Predeclared source gate:** pass if mean BACC ≥ M13−0.005 (0.473407), no class recall drop >0.05, macro-F1 ≥ M13−0.01 (0.426466). **Result: FAIL** on all three: BACC 0.465241 < 0.473407; A5 drop 0.0753 > 0.05; macro-F1 0.417534 < 0.426466. All three seeds degraded (42 −.0111, 43 −.0071, 44 −.0213); all four Packs degraded; both directions degraded. A2/A4/A3 improved, but A5/A6/A1/air and overall degraded. Per predeclared protocol, full target evaluation was stopped; no target models/checkpoints/predictions exist for M17.

## 5. Answers to the seven final questions

1. **Did the model become more robust to channel loss?** **Not demonstrated.** The augmentation was implemented and active (20.0% of training exposures; one available channel hidden; mask-correct), but source-only validation with original masks **degraded**; target leave-one-channel-out robustness was not run because the source gate stopped the target experiment. No evidence of improved robustness; no target claim.
2. **Did strict-zero-shot BACC improve vs M13?** **Not evaluated on target.** The predeclared source gate failed; source CV BACC fell **−0.013166**. M13 target 0.301011 remains the baseline; no M17 target BACC exists.
3. **Did A2 improve?** Source A2 recall improved **+0.0144** (0.2045→0.2189); target A2 was **not evaluated** due to gate. No target claim.
4. **Was A4 preserved?** Source A4 improved **+0.0262** (0.3306→0.3568); target A4 was **not evaluated** due to gate. No target claim.
5. **Did Pack_4 improve?** Source Pack_4 **worsened −0.017739** (0.342901→0.325162); target Pack_4 was not evaluated; no target claim. This is consistent with Pack_4's severe support deficit (M15: R11/R12 absent, R1/R2 ~.10–.17) but does not establish target behavior.
6. **Was the effect preserved in both directions?** Source both directions worsened (A→B −0.0163; B→A −0.0101); target not evaluated. No.
7. **How close to BACC 0.90?** No M17 target result; M13 remains at 0.301011, gap to 0.90 **0.598989**. M17 did not produce a target result to narrow the gap.

## 6. Decision, limitations, and next step

- **Decision: NO-GO at the predeclared source gate.** No target final runs were performed, per protocol; no production, M13/M14/M16, cache, preprocessing, ADC, checkpoints or Stage artifacts were changed; no commit/push.
- **Interpretation:** aggressive one-channel dropout (p=0.20) on source data removes R1/R2/R11/R12 information that M13 relies on; source A5/A6 degrade and overall source validation falls. The tested hypothesis (support-dropout robustness) is not supported at this intervention strength. Because p was predeclared and not tuned, no p sweep was performed.
- **Limitations:** channel dropout at p=0.20 removed informative channels without simulating a target-specific support pattern; source CV cannot establish target robustness; target channel support/feature shifts (M15) remain unaddressed; physical A/B identity unproven. No target robustness diagnostic was run because the source gate stopped.
- **Next step:** keep M13 M0 as baseline; do not add this p=0.20 channel-dropout intervention. If support robustness is revisited, it must be a new predeclared experiment with a less destructive support-simulation design (e.g., class-agnostic structured dropout at a predeclared lower rate or source-only support-pattern augmentation validated on source CV), not a target-tuned p sweep. No production/P8 changes before a replicated target gain over M13.
- **Artifacts:** `preflight/m17_preflight.json`, `source_cv/` (72 runs, metrics/predictions, augmentation diagnostics, source gate), `tests/` (8/8 log, p=0 equivalence), `configs/`, `source_gate/`, `go_no_go_decision.json`, `audit_summary.json`, `experiment_manifest.json`, `inputs_hashes.json`, `evaluation/robustness_checks.json`, `m17_progress.jsonl`. No target checkpoints/predictions because the gate stopped target evaluation.
