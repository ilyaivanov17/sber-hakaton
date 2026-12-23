# P4 — One-shot Strict Transfer Validation of P3 Fallback

**Date:** 22.12.2026
**Repo:** `C:\Users\User\Desktop\гит хакатон\sber-hakaton-git`
**Status:** read-only research validation, `COMPLETE`; one experiment, two directions; no production changes; no commit/push.
**Wrapper:** [scripts/run_p4_fallback_transfer_validation.py](../scripts/run_p4_fallback_transfer_validation.py)
**Artifacts:** `artifacts/p4_fallback_transfer_validation_20261222/`
**Report:** this file.
**Classifier:** existing, unchanged M10 `fit_predict_lda` (LDA shrinkage, seed 42, source-only standardization); no new classifier, no tuning, no ensemble, no seed sweep.
**Frozen fallback:** P3 primary constraints — min 30 groups, span ≥20 °C, R1/R2 accepted fraction ≥0.90, joint sweep selection; no thresholds/features/normalization changed.

## Decision

**P4: NO-GO.** The 146 P3-recovered Pack_4 pairs do not provide a validated strict-transfer benefit. A→B BACC is **.2183** (below historical Pack_4 M10 baseline .2424); B→A is **.1598** (essentially historical baseline .1537, and on a different target cohort). A2/A5/A6 transfer remains poor in both directions. The old 485 samples are unchanged and were not used differently; fallback does not justify production preprocessing changes.

---

## 1. Experiment setup and cohort checks

Target cohort: the **146 P3 strict both-direction recovered pairs** (P3 source-only support selection, no target labels). Same 146 pair IDs in both directions.

| Check | Result |
|---|---|
| Source old 485 A and B sample IDs | identical sets, n=485 each |
| Source ∩ target old-485 → 146 pairs | **0 overlap** |
| Target pairs / target sensor records | 146 / 292 |
| A→B target sensor B: fallback vs production-supported | 15 fallback + 131 production-supported |
| B→A target sensor A: fallback vs production-supported | 137 fallback + 9 production-supported |
| Target feature dimension / names | 255; names/order match M10 exactly |
| P3 fallback features recomputed | 152 sensors; same frozen constraints/selection; P3 artifacts did not persist tensors, so recomputation was technically necessary |
| Production feature extraction vs existing M10 for source samples (A and B) | max abs diff **0.0**; identical SHA-256 |
| Source old 485 feature SHA-256 | A `75480ca8…c8c`; B `4f929948…e93`; read-only M10 cache verified |
| Source labels/features used in fit | only old 485 source; no recovered/target samples |
| Target labels accessed before predictions fixed | **No**; predictions written, then target labels loaded for scoring only |
| Target calibration / target feature fit | none |
| Recovered samples in source training | none |
| New classifier / parameters changed | none |
| Target class support (canonical air, A1…A6) | [21, 31, 25, 15, 19, 20, 15] |
| Historical baseline target class support | [78, 63, 56, 75, 55, 78, 80] |

The target support differs strongly from the historical 485-pair target cohort, so historical numbers are contextual, not a same-ID paired comparison. The 146 target pairs were selected by P3 support recovery only; target labels were used only for final metrics.

## 2. Results

### 2.1 Headline metrics (146 target pairs per direction)

| Direction | n | BACC | Accuracy | Macro-F1 | Historical Pack_4 M10 LDA BACC | Delta vs historical |
|---|---:|---:|---:|---:|---:|---:|
| **A→B** | 146 | **.2183** | .1849 | .1764 | .2424 | **−.0241** |
| **B→A** | 146 | **.1598** | .1438 | .1169 | .1537 | +.0061 |

- A→B is **worse** than the historical M10 Pack_4 baseline.
- B→A is +.0061 vs historical, on a different cohort; not a robust improvement and not a same-ID comparison.
- The old baseline remains the historical Pack_4 M10 strict-transfer result on the old 485 target cohort; baseline was not rerun.

### 2.2 Per-class recall and support (canonical order air, A1…A6)

| Direction | air | A1 | A2 | A3 | A4 | A5 | A6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A→B recall | .5238 | .0323 | **.0000** | .5333 | .1053 | **.0000** | .3333 |
| B→A recall | .3810 | .0645 | **.0400** | .0000 | .0000 | **.1000** | .5333 |
| Target support | 21 | 31 | 25 | 15 | 19 | 20 | 15 |
| Historical A→B recall | .5769 | .0635 | .0000 | .6267 | .0909 | .0385 | .3000 |
| Historical B→A recall | .0897 | .0000 | .0714 | .0267 | .0727 | .1154 | .7000 |

### 2.3 Confusion matrices

**A→B** (rows true, columns predicted air,A1…A6):

```
air  [11, 0,  0,  9,  1, 0, 0]
A1   [ 4, 1,  0, 23,  3, 0, 0]
A2   [ 3, 3,  0, 17,  2, 0, 0]
A3   [ 6, 1,  0,  8,  0, 0, 0]
A4   [ 4, 0,  0, 13,  2, 0, 0]
A5   [ 2, 3,  1, 12,  2, 0, 0]
A6   [ 6, 3,  0,  1,  0, 0, 5]
```

**B→A**:

```
air  [ 8, 1, 0, 3, 0, 1,  8]
A1   [ 4, 2, 1, 6, 1, 9,  8]
A2   [ 5, 0, 1, 2, 0, 5, 12]
A3   [ 1, 2, 0, 0, 0, 3,  9]
A4   [ 3, 1, 0, 3, 0, 1, 11]
A5   [ 2, 1, 0, 3, 0, 2, 12]
A6   [ 1, 1, 0, 2, 1, 2,  8]
```

- **A→B** collapses toward A3: most A2/A5/A1/A4 are predicted as A3; A2 and A5 recall are both zero; A6 is mostly confused with air.
- **B→A** collapses toward A6: most classes, including A2/A3/A4/A5, are predicted as A6; A2 .04, A5 .10, A6 .53.
- A2/A5/A6 transfer quality is poor in both directions; fallback support did not translate into usable class separability.

## 3. Answers to P4 questions

1. **BACC A→B and B→A?** A→B **.2183**, B→A **.1598** (accuracy .1849 / .1438; macro-F1 .1764 / .1169; n=146 each).
2. **Difference from old Pack_4 baseline?** Historical M10 LDA Pack_4: A→B .2424, B→A .1537. P4 A→B **−.0241**, B→A **+.0061**; target cohort/class support differs (146 recovered vs old 485), so no same-ID improvement can be claimed; A→B is worse.
3. **A2/A5/A6?** A→B: A2 **0%**, A5 **0%**, A6 **33.3%**; B→A: A2 **4.0%**, A5 **10.0%**, A6 **53.3%**; main confusions A→B→A3 and B→A→A6.
4. **Were old 485 samples preserved?** **Yes.** Source old 485 feature hashes recorded and unchanged; production rebuild matches M10 exactly (0.0 max diff, identical hashes); source/target overlap 0; old 485 not retrained or replaced; fallback used only for target evaluation.
5. **Is there real fallback benefit for strict transfer?** **No validated benefit.** Coverage increased to 146 pairs, but strict transfer A→B is below the historical baseline, B→A is only marginally above on a different cohort, and A2/A5/A6 are weak. Recovery/support gain does not convert to transfer gain.
6. **Basis to change production preprocessing?** **No.** Production unchanged; fallback remains research-only; no GO.

## 4. Artifacts / provenance

```
artifacts/p4_fallback_transfer_validation_20261222/
  audit_summary.json
  experiment_manifest.json
  diagnostics/execution.log
  checks/p4_checks.json
  features/target_feature_manifest.csv
  predictions/predictions_fixed.csv
  metrics/p4_transfer_metrics.csv
  metrics/p4_confusion_by_direction.csv
  metrics/p4_per_sample_scored.csv
```

- Run: `py_compile` OK; status COMPLETE; runtime 72.7 s; one experiment, two directions only; no seed sweep; no baseline rerun.
- Target labels only after `predictions_fixed.csv` was written.
- No production `src/`, configs, caches, models, manifests, or existing P1/P2/P3/M12 artifacts changed.
- No commit/push. Prior `P3` outputs preserved; P4 created new artifacts only.

**Stage:** P4 (one-shot fallback strict-transfer validation), complete. **Decision: NO-GO.** No further experiment initiated.
