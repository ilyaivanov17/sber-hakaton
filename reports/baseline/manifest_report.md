# Baseline manifest and split plan

- Candidate paired file records: **2876**
- Supervised analyte samples in primary CV: **2439**
- Air control records not used as supervised analyte classes: **430**
- Records excluded due to sparse dates: **7**
- Records carrying any sync/label quality warnings (not auto-dropped): **197**
- Coverage warning records: **80**
- Phase agreement warning records: **182**
- Cycle agreement warning records: **14**
- Date-blocked folds: **12**
- Random seed for downstream model fitting: **42**

## Split rule

Leave one complete acquisition date out within each Pack. All other eligible dates from that Pack are TRAIN. Both sensor files belonging to a measurement pair stay together as one sample_id. The same folds are used for A->B and B->A transfer.

## Classes

Classes are Pack-scoped (for example Pack_1::Analyte_1). The same Analyte_n text in different Packs is not merged.

## Fold summary

| Fold | Test date | Train samples | Test samples | Train classes | Test classes |
|---|---|---:|---:|---:|---:|
| Pack_1_leave_date_2026-10-06 | 2026-10-06 | 542 | 145 | 6 | 6 |
| Pack_1_leave_date_2026-10-07 | 2026-10-07 | 373 | 314 | 6 | 6 |
| Pack_1_leave_date_2026-10-08 | 2026-10-08 | 459 | 228 | 6 | 6 |
| Pack_2_leave_date_2026-10-12 | 2026-10-12 | 194 | 154 | 6 | 6 |
| Pack_2_leave_date_2026-10-13 | 2026-10-13 | 154 | 194 | 6 | 6 |
| Pack_3_leave_date_2026-10-16 | 2026-10-16 | 794 | 75 | 6 | 6 |
| Pack_3_leave_date_2026-10-17 | 2026-10-17 | 561 | 308 | 6 | 6 |
| Pack_3_leave_date_2026-10-18 | 2026-10-18 | 568 | 301 | 6 | 6 |
| Pack_3_leave_date_2026-10-19 | 2026-10-19 | 684 | 185 | 6 | 6 |
| Pack_4_leave_date_2026-10-19 | 2026-10-19 | 468 | 67 | 6 | 6 |
| Pack_4_leave_date_2026-10-20 | 2026-10-20 | 280 | 255 | 6 | 6 |
| Pack_4_leave_date_2026-10-21 | 2026-10-21 | 322 | 213 | 6 | 6 |

## Quality handling

Quality flags are retained for analysis and do not automatically remove a sample. The sparse Pack_4 date 2026-10-22 is excluded from the primary date-blocked CV because it contains only seven analyte records and does not contain every class. Air-only records remain available as controls but are not assigned a supervised analyte label.

## Important limitation

The exp-pair map is still provisional. This manifest defines a reproducible candidate split, not an organizer-approved split. No model metrics are claimed by this preparation step.
