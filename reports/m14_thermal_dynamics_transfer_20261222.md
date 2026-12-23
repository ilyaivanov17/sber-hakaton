# M14 — Direction-Aware Thermal-Dynamics Transfer (Strict Zero-Shot)

**Date:** 22.12.2026
**Stage:** M14 research (P6 strict-zero-shot transfer support; P7 follow-up domain-shift axis); production unchanged.
**Scope:** one controlled strict-zero-shot experiment; M13 M0 baseline; exact P5/M13 evaluation IDs; 4 Packs × 2 directions × 3 seeds; 7 classes; no M2, no adaptation, no ensemble, no preprocessing/ADC/cache change, no training on target, no commit.
**Scripts:** [run_m14_thermal_dynamics_transfer.py](../scripts/run_m14_thermal_dynamics_transfer.py), [m14_mapping_preflight.py](../scripts/m14_mapping_preflight.py)
**Config:** [configs/m14_thermal_dynamics_transfer.json](../configs/m14_thermal_dynamics_transfer.json)
**Artifacts:** `artifacts/m14_thermal_dynamics_transfer_20261222/`
**Run:** COMPLETE; 6 target models, 24 target evaluations, 72 source-CV runs; runtime 1076 s; target labels read only after predictions were written and hashed.

## Verdict: **NO-GO (research); production unchanged**

Predeclared GO criteria were **not met**. M14 M0 mean target BACC **0.301949** vs M13 M0 **0.301011**: gain **+0.000938**, far below the required **+0.020**. Only **1/4 Packs** improved, only **1/2 directions** improved, **3/8 contexts** improved, **2/3 seeds** positive; A4 mean recall dropped **−0.109** (0.196 → 0.087), a >0.10 class collapse under the predeclared rule. A5 (+0.063) and A6 (+0.061) improved, A2 +0.010, but the overall effect is a near-tie with a class trade-off, not an improvement. M13 M0 remains the research baseline; M14 is not adopted. Target 0.90 remains far away: **0.301949**, gap **0.598051**.

---

## 1. Sensor-role mapping preflight

- Q14-confirmed experiment pairs match the manifest in all four Packs: Pack_1 exp150/exp151, Pack_2 exp161/exp165, Pack_3 exp167/exp168, Pack_4 exp171/exp172; all `file_A`/`file_B` names match `exp_A`/`exp_B`; all paired raw files exist.
- **Physical A/B bench/chip mapping cannot be proven.** Manifest has no bench/station/chip columns; cache metadata has no bench/chip fields; raw filenames do not contain curiosity/bench/chip identifiers; Q14's `curiosity-1v17.150` is an example, and Q14 explicitly leaves experiment→physical A/B mapping open.
- Therefore: logical file roles **A** and **B** are used; direction-specific **A→B** and **B→A** only; **no chip/bench/experiment/Pack identity features** and no inferred chip identity. This limitation is recorded in `mapping_preflight.json/csv` and in the experiment manifest.

## 2. M14 model and thermal context

**Architecture:** existing M13 mask-aware MOX encoder is preserved: flattened masked X + M_feature (7000) → Linear 128 → GELU → Dropout 0.2 → Linear 64 → GELU → Dropout 0.2. Added a small **thermal context branch**: 27 features → Linear 32 → GELU → Dropout 0.2 → Linear 16 → GELU. MOX 64-d representation and thermal 16-d representation are concatenated (80) before the 7-class head. Same M13 training recipe: 30 epochs, batch 128, AdamW lr 1e-3, wd 1e-4, dropout 0.2, patience 6, class-weighted CE, seeds 42/43/44; target models run exactly 30 epochs without validation. Source CV uses the same 12 fixed Pack+date folds with early stopping on source validation; group overlap = 0; all folds contain all 7 classes.

**Thermal features (27; own raw file only, `Timestamp`, `Chip_T0_C`, `Chip_T1_C`; unique exact timestamps; actual adjacent intervals; no UserLabel; no paired A−B values; no target statistics/labels):**

- coverage/support: valid T0/T1/both fractions, median cadence, gap fraction >3× median;
- level/range: mean T0, mean T1, mean/std/min/max/range of Tmean, mean/std of T0−T1;
- dynamics: mean/std/mean-abs/p90-abs local dT/dt, heating fraction, cooling fraction, mean heating rate, mean cooling rate;
- occupancy: fractions <200, 200–250, 250–300, 300–350, ≥350 °C.

Standardization is source-training-only mean/std; target uses the source scaler and its own file's thermal features only. No A−B paired temperatures, no target labels, no Pack ID, no chip/bench/experiment identity, no target statistics. Target evaluation is M0 only; M2 was not run and is not in the primary decision.

## 3. Source-only validation (fixed Pack+date folds)

| | M13 M0 | M14 M0 | Delta |
|---|---:|---:|---:|
| Source CV overall BACC (72 runs) | 0.478407 | **0.480210** | **+0.001803** |
| A→B source CV | 0.459821 | 0.461924 | +0.002103 |
| B→A source CV | 0.496993 | 0.498496 | +0.001503 |

Source CV is consistent with a small average effect; it did **not** predict the target direction split or A4 drop. No feature/architecture sweep was run; the thermal configuration was fixed before target results. Source validation group overlap = 0; all 12 folds have all seven classes.

## 4. Target results (exact P5/M13 IDs; M0; 24 runs)

**Overall:** M14 BACC **0.301949** (M13 0.301011, Δ **+0.000938**), accuracy **0.303810** (M13 0.300456, +0.003354), macro-F1 **0.248676** (M13 0.249997, −0.001321). Prediction artifact: 15,462 rows; SHA-256 `a736a2822240fcd5fbd67502be14be70d3ea2fb1f1999896f337fe31d4babd47`; columns contain no target labels; written and hashed before scoring.

**Pack × direction (mean BACC over 3 seeds; delta vs M13 M0):**

| Context | M14 mean | M13 mean | Delta |
|---|---:|---:|---:|
| Pack_1 A→B | 0.397026 | 0.400646 | −0.003620 |
| Pack_1 B→A | 0.307629 | 0.311076 | −0.003447 |
| Pack_2 A→B | 0.321539 | 0.335056 | −0.013517 |
| Pack_2 B→A | 0.222026 | 0.219048 | **+0.002979** |
| Pack_3 A→B | 0.416388 | 0.369287 | **+0.047101** |
| Pack_3 B→A | 0.330398 | 0.349432 | −0.019033 |
| Pack_4 A→B | 0.199639 | 0.186784 | **+0.012856** |
| Pack_4 B→A | 0.220946 | 0.236762 | −0.015816 |

**Aggregates:** directions A→B **0.333648** vs 0.322943 (**+0.010705**); B→A **0.270250** vs 0.279079 (**−0.008829**). Packs: P1 0.352327 (−0.003534), P2 0.271783 (−0.005269), P3 0.373393 (**+0.014034**), P4 0.210292 (−0.001480). Seeds: 42 0.292795 (−0.000090), 43 0.307379 (+0.000179), 44 0.305673 (+0.002724). Positive contexts: 3/8 (Pack_2 B→A, Pack_3 A→B, Pack_4 A→B); positive Packs: 1/4 (P3); positive directions: 1/2 (A→B).

**Per-class mean recall (24 runs; M14 vs M13):**

| Class | M13 | M14 | Delta |
|---|---:|---:|---:|
| air | 0.810 | 0.814 | +0.004 |
| Analyte_1 | 0.292 | 0.277 | −0.015 |
| Analyte_2 | 0.023 | 0.033 | +0.010 |
| Analyte_3 | 0.257 | 0.250 | −0.007 |
| Analyte_4 | 0.196 | **0.087** | **−0.109** |
| Analyte_5 | 0.391 | 0.454 | **+0.063** |
| Analyte_6 | 0.138 | 0.199 | **+0.061** |

- A4 recall collapse is accompanied by increased A4→A5 confusion: M14 A4 row [50, 193, 93, 237, 171, **1022**, 226] vs M13 [36, 267, 43, 262, 478, 789, 117]. A5 recall rises; A6 rises. This is a class trade-off, not a uniform improvement.
- A2 remains near-floor (0.033); A4 is worse; air is high; no new class below 0.05 that was previously above 0.05, but A4 drop >0.10 triggers the predeclared no-collapse failure.
- Support is balanced (per-class supports approximately 2,000–2,400 across 24 runs); accuracy/macro-F1 shifts are not support artifacts.

**Predeclared GO criteria:**

| Criterion | Result | Pass |
|---|---|---|
| Mean BACC gain ≥ +0.02 | +0.000938 | **FAIL** |
| Positive in ≥2 Packs | 1 (Pack_3) | **FAIL** |
| Positive in both directions | A→B only | **FAIL** |
| Positive seeds ≥2/3 | 2/3 (43, 44) | PASS |
| ≥5/8 positive contexts | 3/8 | **FAIL** |
| A2 and A5 not both worse | A2 −0.015, A5 +0.063 | PASS |
| No new catastrophic class collapse / no recall drop >0.10 | A4 −0.109 | **FAIL** |

**Research verdict: NO-GO.** M14 does not meet the predeclared gain, breadth, direction, or class-preservation criteria. Production GO is false. M2 was excluded from primary and not run.

## 5. Leakage and protocol controls

- Source-only fit; target labels only used after predictions were written and hashed; target label-like columns in predictions: **none**; target thermal features from each target file only; no target statistics used for normalization; no A−B paired temperatures; no target-batch z-score (M2 not run); no target-label or target-metric selection/threshold/exclusion; no Pack ID, bench/chip/experiment identity; no unpaired target records.
- Exact P5 evaluation IDs: 5,154 rows, 8 contexts; predictions 15,462 rows (3 seeds × 2 directions × 5,154). Source CV group overlap 0. Baseline M13 M0 mean recomputed = 0.301011 (matches declared 0.3010).
- Artifacts include 6 checkpoints with SHA-256, 6 target models, 24 target runs, source CV metrics/predictions, evaluation IDs without target labels, thermal feature manifest (5,579 rows), preprocessing fingerprints, environment, inputs hashes, mapping preflight, leakage checks, GO/NO-GO decision.

## 6. Answers to the six final questions

1. **Does thermal-aware representation improve strict-zero-shot transfer vs M13 M0?**
   **No.** Mean BACC gain is **+0.000938** (0.301011 → 0.301949), far below +0.02; accuracy +0.0034 but macro-F1 −0.0013. The result is a near-tie with class trade-offs.

2. **Is the improvement preserved in A→B and B→A?**
   **No.** A→B +0.010705, B→A **−0.008829**; only one direction improves. Positive Packs 1/4, contexts 3/8.

3. **Did A2/A5 improve?**
   A2 **−0.015** (0.292→0.277; still near-floor at 0.033 recall), A5 **+0.063** (0.391→0.454). They are not both worse, but A2 did not improve; A4 collapsed (−0.109), and A5's gain is partly a shift from A4.

4. **Which Packs improved and which worsened?**
   P3 **+0.0140**; P1 −0.0035, P2 −0.0053, P4 −0.0015. At context level: Pack_3 A→B +0.0471 and Pack_4 A→B +0.0129 helped; Pack_3 B→A −0.0190, Pack_4 B→A −0.0158, Pack_2 A→B −0.0135 hurt. No broad replication.

5. **Can M14 be the new research baseline?**
   **No.** M13 M0 remains the baseline. M14 is a negative controlled result; keep it as evidence that this predeclared thermal-context fusion does not improve pooled transfer and causes an A4/A5 class trade-off.

6. **How close are we to BACC 0.90?**
   M14 mean **0.301949**, unchanged for practical purposes; gap to 0.90 is **0.598051**. M13 (0.301011) remains the reference. The target KPI is unmet by a large margin; this experiment does not move the project toward 0.90.

## 7. Decision, limitations, and next step

- **Decision: NO-GO for M14 adoption/research baseline; production unchanged.** The M13 M0 baseline, checkpoints, and all prior artifacts are untouched.
- **Limitations:** physical A/B chip/bench identity unproven; thermal context derived from chip temperatures, not direct MOX sensing-material temperature; single predeclared configuration (no sweep) may be suboptimal; source CV (+0.0018) did not predict the target A4 collapse; only M0 evaluated (M2 excluded); target 0.90 remains untested by any feature-level thermal solution; no target labels used for fitting; no causal claim.
- **Next step:** do **not** integrate M14 or launch more thermal-branch sweeps; keep M13 M0 as research baseline. Analyze the A4/A5 confusion and A2 near-floor using source-only diagnostics / fixed folds, and test a different, predeclared domain-shift hypothesis only if it targets those errors without target-label tuning. Production and P8 remain unchanged until a replicated gain over M13 M0 clears the predeclared criteria and downstream validation.
