# Final report template (fill only after authorized real runs)

**Status:** TEMPLATE — no real metrics yet. Do not invent numbers.

## 1. Environment
- Python: `<3.12.1>`, arch: `<x64>`, torch: `<2.16.0+cpu>`, NumPy: `<canonical pin>`, OS: `<Windows 11 / Ubuntu 22.04+>`.
- Commit/HEAD, config hashes, seed(s), Q40 policy/validator versions.

## 2. Data boundary
- Source cohort IDs/counts per Pack/direction: `<...>`; official core status: `<...>`.
- Target files used: `<...>`; only one Pack? `<...>`; independent evaluation path? `<...>`.
- Q40 annotations/reviews/adjudication/governance evidence: `<...>`.
- Leakage controls and exclusions: `<...>`.

## 3. Method
- Q40-aware Phase-Residual builder + exact grid mapping policy: `<...>`.
- Normalizer fit only on Source TRAIN: `<...>`.
- Candidate/control parity: `<...>`.
- Modes reported separately: strict zero-shot / target adaptation / few-shot calibration.

## 4. Source results (aggregate)
| Pack | Direction | Folds | Seeds | BACC mean | BACC std | Macro-F1 | Precision | Recall | Confusion matrix ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

## 5. Target / official evaluation results
- Authorized evaluation path: `<...>`; calibration examples excluded from BA: `<...>`.
- Pack/direction/mean/std/precision/recall/confusion: `<...>`.
- Uncertainty estimator and intervals: `<...>`.
- Clearly separate strict zero-shot vs calibration/adaptation; never label adaptation as zero-shot.

## 6. Calibration burden
- Number/type of calibration examples, which Packs, cost, exclusion from evaluation, comparison to zero-shot.

## 7. Limitations / open blockers
- H1/Q40 real evidence status, Q58 cross-Pack, physical A/B/p1-p2-p3 mapping, official score/aggregation/deadline, any failed checks.

## 8. Reproducibility
- Exact commands, clean env evidence, CI/link, checkpoint SHA-256, provenance sidecar, dataset provenance digest, test counts.
