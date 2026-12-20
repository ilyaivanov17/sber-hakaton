# Baseline manifest and split plan

- Candidate paired file records: **2876**
- Supervised samples in primary CV: **2868**
- Air samples included as a supervised class: **429**
- Control records excluded from supervised classes: **0**
- Records excluded due to sparse dates: **8**
- Records carrying sync/label quality warnings (not auto-dropped): **197**
- Date-blocked folds: **12**
- Random seed for downstream model fitting: **42**

## Split rule

Leave one complete acquisition date out within each Pack. These folds are for source-domain inner validation/diagnostics; they do not define the paired cross-sensor TEST. The competition TEST consists of target-sensor measurements synchronised with source TRAIN measurements, aligned by pair ID only after predictions are fixed.

## Classes

Classes are Pack-scoped. The exact class names and order are defined by the selected protocol config; classes with the same textual name in different Packs are not merged.

## Fold summary

| Fold | Test date | Train samples | Test samples | Train classes | Test classes |
|---|---|---:|---:|---:|---:|
| Pack_1_leave_date_2026-10-06 | 2026-10-06 | 624 | 169 | 7 | 7 |
| Pack_1_leave_date_2026-10-07 | 2026-10-07 | 426 | 367 | 7 | 7 |
| Pack_1_leave_date_2026-10-08 | 2026-10-08 | 536 | 257 | 7 | 7 |
| Pack_2_leave_date_2026-10-12 | 2026-10-12 | 228 | 187 | 7 | 7 |
| Pack_2_leave_date_2026-10-13 | 2026-10-13 | 187 | 228 | 7 | 7 |
| Pack_3_leave_date_2026-10-16 | 2026-10-16 | 933 | 92 | 7 | 7 |
| Pack_3_leave_date_2026-10-17 | 2026-10-17 | 662 | 363 | 7 | 7 |
| Pack_3_leave_date_2026-10-18 | 2026-10-18 | 675 | 350 | 7 | 7 |
| Pack_3_leave_date_2026-10-19 | 2026-10-19 | 805 | 220 | 7 | 7 |
| Pack_4_leave_date_2026-10-19 | 2026-10-19 | 560 | 75 | 7 | 7 |
| Pack_4_leave_date_2026-10-20 | 2026-10-20 | 332 | 303 | 7 | 7 |
| Pack_4_leave_date_2026-10-21 | 2026-10-21 | 378 | 257 | 7 | 7 |

## Quality handling

Quality flags are retained for analysis and do not automatically remove a sample. The sparse Pack_4 date 2026-10-22 is excluded from the primary date-blocked CV because it does not contain every required class. Air is a supervised seventh class, Pack-scoped as Pack::air.

## Important limitation

The exp-pair map is still provisional. This manifest defines a reproducible candidate split, not an organizer-approved split. No model metrics are claimed by this preparation step.

