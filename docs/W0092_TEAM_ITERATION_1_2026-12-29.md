# W0092 — Team iteration 1: Source-only diagnostics and first improvement attempts (29.12.2026)

**Iteration:** 1. **Status:** audit + two Source-only experiment families executed; 0.90 target not reached; M22 not promoted; no Target access; all legacy features remain `Q40_UNVERIFIED`; all numbers are Source BACC proxies, not official BA1/BA2/WASS.

## Team findings (four agents)

1. **Data/Signal** (`reports/team_data_20261229/`, `DATA_SIGNAL_AUDIT_2026-12-29.md`): Pack_4 PT-004 lost 137 A + 18 B records (149 pairs + 1 coverage = 150) at the three-phase temperature intersection because `|ΔT| > 0.2 °C` per 50 ms sample = 4 °C/s (vs 2 °C/s at P3 100 ms). Lowering to 0.05 °C recovers 137/137 with 0 ok lost; PT-005 paired-V-cycle recovers 137/137 A, 18/18 B → Pack_4 634 pairs (overall 2,863). PT-004 P4 support A/B .017/.016 vs P3 .120/.163; PT-005 P4 .110/.109 (186/200 shared). Below-200 is 21% of rows; P4 R1/R2 ADC ceiling hits ~50%/25% of below-200 rows; BME688_H coverage 100%; one cycle/file; service zones unlabelable.
2. **ML Researcher** (`artifacts/team_m25_ml_20261229/`, `REPORT.md`, `m26_summary_mlp_pack4/REPORT.md`): M24/M23 numbers reproduce exactly; single-Pack M22 loss weights equal M13 inverse-frequency weights (`max|Δw|=0`) → gain is humidity + residual-gate architecture, not class balancing. Pack_3 gain concentrated on 10-16 (n=92, +.169) and A→B; robust across PT-004 (+.0687) and PT-005 (+.0665). PT-005/PT-004 builder effect is Pack-dependent.
3. **Validator** (`reports/team_validation_20261229/`, `FINAL_VALIDATION_REPORT.md`): official PDFs define only BA1/BA2, `T=100×(BA1+BA2)`, 0.01 BA = 1 point, max 200; **WASS is undefined in all PDFs/docs/Q&A** (only W0091/runner/summaries mention it). Recompute matches W0091 exactly; M24 P3 95% date-cluster Δ CI [+.033,+.135], P1/P2/P4 include 0; equal-Pack nested Δ CI [−.007,+.058] includes 0. M22 NO-GO for promotion; M23 NO-GO; P4 485/635 incomplete; P2 inner diagnostics empty; inner-epoch selection optimism confirmed.
4. **ML Engineer** (`reports/team_engineering_20261229/`, `REPORT.md`): full suite **720 passed, 11 skipped (all CUDA), 63 subtests, 569.51 s**; W0091 7,484 raw SHA + 148 predictions verified; E1 runner audited/reproduced 36/36 prediction SHA identical. Defects: M24 Pack_1/2/4 summaries hardcoded Pack_3 metadata; P1/P3 summaries rewritten after run with BOM; no overwrite guards; M23 checkpoint hashes absent; W0086/submission docs stale. Lead patched M24 `label_scope`, limitation, humidity filename and Pack_3 error strings; old artifacts left intact.

## Experiments actually run

### M25/E1 — Pack_4 PT-005 full cohort + humidity (M24 folds/seeds)
- 634 pairs (plan 635; one A segmentation-rejected); 3 dates × 2 directions × 3 seeds = 18 runs/variant; Q40_UNVERIFIED; 262.23 s main + 313.83 s repro; 36/36 prediction hashes identical.
- PT005 M22+H **.247907 ± .065586** (A→B .2913, B→A .2045; dates .2818/.2153/.2466); PT005 M13 no-H .217706 (A→B .2865, B→A .1489); M24 PT004 M22 .182643; M24 PT004 M13 .190543. Candidate−control **+.0302**; vs M24 M22 **+.0653**; note cohort + representation differ.
- Fixed-epoch diagnostic: PT005 M22 at 30 epochs **.3120** (634) / .2996 (485); PT004 fixed-30 .1850; PT005 fixed-10 .2389/.2308; selected .2479/.2312.

### M26 — Pack_4 masked-summary features + humidity
- 124-dim masked summary; LDA/logreg/MLP (3 seeds, fixed-30); exact probe parity ≤5e-7.
- PT005_634+rawH4: **LDA .4110** (A→B .3194, B→A .5026), LogReg .3032, best MLP **.2932** (A→B .3311, B→A .2554); M18H14 LDA .3346; none .3280. PT005_485+rawH4 LDA .4240. PT004_485+rawH4 LDA .2406, MLP .2009; PT004_485 none .1444.
- Conclusion: the .411 signal is real for regularized linear models on masked summaries + 4 raw humidity summaries, but **does not survive a small MLP**; B→A collapse drives the gap. Feature builder is the dominant lever on Pack_4 (+.183 LDA / +.090 MLP on identical 485 IDs).

### PT-005 vs PT-004 under M24 protocol (ML researcher)
- Pack_4: PT004 485 M22 .1826 → PT005 485 .2312 (+.0486) → PT005 634 .2479; fixed-30 PT005 634 .3120.
- Pack_3: PT004 1024 M22 .3697 → PT005 1024 .3438 (−.0259); M22−M13 remains +.0665 on PT005.
- Builder is Pack-dependent; not a universal replacement.

## Best verified Source results (not a single protocol; Q40_UNVERIFIED)

| Pack | Best Source BACC | Direction detail | Control |
|---|---:|---|---:|
| P1 | M22 PT004 .3165 | A→B .2794 / B→A .3536 | M13 .3002 |
| P2 | M22 PT004 .2720 | A→B .3232 / B→A .2209 | M13 .2674 |
| P3 | M22 PT004 .3697 | A→B .3995 / B→A .3398 | M13 .3009 |
| P4 | LDA PT005 634+rawH4 .4110 (linear, diagnostic); M22 PT005 fixed-30 .3120 (MLP) | LDA A→B .3194 / B→A .5026; MLP fixed-30 .3040/.3200 | M22 PT004 .1826; PT005 M13 .2177 |

Equal-Pack M22 PT004 = .2852; replacing P4 with PT005 fixed-30 .3120 would give .3175 (mixed protocols, not a promoted result). Gap to 0.90 BA proxy remains ~0.50; no 0.90 claim.

## Metric / WASS

Official PDFs: BA1 (source sensor), BA2 (other sensor), `T=100×(BA1+BA2)`; technical scale 0.01 BA = 1 point; no WASS term. BA1/BA2 aggregation, split/regime, Pack/direction weights and calibration rules remain unresolved (Q11/Q43/Q55/Q57, W0075). M24/M25/M26 are cross-sensor Source BA2 proxies only; no same-sensor BA1 run; no Target access; no official T/WASS.

## Errors / limitations

- M22 Pack_3 gain concentrated on n=92 date 10-16; equal-Pack CI includes 0; P4 PT-004 incomplete; inner selection underfits P4; M22→air collapse on P4; B→A collapses on several contexts; M23 Phase-Residual A→B predicts Analyte_6 for 215/220.
- Feature builders Pack-dependent; PT-005 helps P4, hurts P3; PT-004 Q40-blocked; PT-005 Q40_UNVERIFIED; no real Q40 annotations/reviews/adjudication/governance; humidity currently whole-phase median (service-zone leak risk) → V-sweep-only rebuild required.
- M24 artifact metadata defects (hardcoded Pack_3, BOM/post-run rewrite) → old artifacts not regenerated; runner patched for future; no overwrite guard.
- Tests: 720 passed, 11 CUDA-only skipped; full suite not rerun after M24 runner patch/M26/M25 scripts; M25/E1/M26 scripts independently audited; no fake checkpoints/metrics.

## Next step (iteration 2)

1. **M27:** implement regularized linear / LDA-equivalent classifier in PyTorch on 128-dim masked summary + V-sweep-only humidity (no service-zone leak), all Packs, same M24 folds/fixed budget; test whether LDA .411 survives with correct humidity and Q40-aware V-sweep masks; also 1-seed pilot on P3/P1 to see if summary features beat M22.
2. **M28:** M22 humidity/gate attribution and fixed-30 vs selected epoch policy; repair inner epoch selection for P1/P4.
3. **M29:** both-sensor Source augmentation / per-measurement normalization (strict Source-only; label non-strict if opposite-sensor source train used); controls M22/M13.
4. **Q40:** build real Q40 annotation/review/adjudication/governance package and evidence loader + protected runner; before any Target claim, obtain independent Target evaluation authorization.
5. **Target:** forbidden; no Target raw/features/labels/cache/inference/calibration; official BA1/BA2 aggregation still unresolved.

**Bottom line:** we now know where quality is lost: Pack_4 feature support (preprocessing/sweep selection), P4/PT-004 mask collapse, humidity encoding, MLP vs regularized linear on sparse masked summaries, and Pack-dependent feature builders. 0.90 is not reached; next best path is Q40-compliant feature builder + summary/linear model + V-sweep-only humidity, with independent Target evaluation reserved for later.
