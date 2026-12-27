# W0044 — Source-side PT-005 selector trace audit (2026-12-27)

## Decision

**Result: bounded Source-side evidence PASS for the accepted PT-005 windows; organizer Q40 compliance remains NOT PROVEN.** The frozen PT-005 selector was rerun on the 2,863 A-side Source files marked `feature_ready` in the existing `full_source_feature_rows_v2.jsonl` metadata. This reproduced the accepted-versus-rejected status for that selected cohort; the JSONL does not retain per-phase selector bounds, so this is not a byte-for-byte comparison of stored boundaries. Every accepted phase window contains exactly two monotonic crossings of 295–305 °C (cooling and heating) after the existing 500 ms rolling-median boundary smoothing; no within-band direction reversal was observed. This is evidence about the current selector and Source inputs, not an organizer-approved event classifier or a production approval.

No model experiment, feature builder, cache build, inference or Target operation was run. No code, configuration, input CSV or existing cache was modified.

## 1. Dataset inventory confirmation

The owner extracted the four raw Packs into `dataset/` inside the original local clone.

- Total: **6,021 CSV files**, no non-CSV files or sidecars.
- Per Pack: Pack_1 1,855; Pack_2 830; Pack_3 2,050; Pack_4 1,286.
- Pack_3: exp167 1,025 files and exp168 1,025 files; filename class counts are identical across sides (air 156; Analyte_1 136; Analyte_2 173; Analyte_3 130; Analyte_4 141; Analyte_5 143; Analyte_6 146).
- All four newly extracted Pack folders have the same filenames as the previous extraction under `Desktop\\Датасеты для хакатона`; no filename was missing or added.
- The extracted `dataset/` tree contains only CSV data. It does not contain an archive, roster, manifest, README, JSON or spreadsheet identifying an official 1,024-ID Pack_3 subset.

**Interpretation:** the extraction is complete relative to the prior copy. Re-extracting the same archive is not a useful next step. Pack_3's 1,025 local IDs remain the actual local Source cohort; the exact official 1,024-ID core membership is still unresolved. Do not silently drop `Pack_3__Analyte_4__20261019_184001`, adopt the historical P5 subset, or relabel 1,025 as the official core.

## 2. Scope and method

This was a bounded, read-only Source-side audit of the already-existing M13/PT-005 Source cohort.

- Direction: provisional file-side A→B; only `file_A` (Source-side A) raw files were opened. The physical A/B chip mapping is not inferred.
- Cohort: 2,868 SourcePlan IDs in the registered cohort definition. Of these, 2,863 A-side files are marked `feature_ready` in the existing per-file metadata JSONL (`full_source_feature_rows_v2.jsonl`) and were read. The five known A-side selector failures remain excluded from the accepted-window audit (four Pack_2, one Pack_4). Eight additional Pack_4 rows in the broader measurement manifest have no corresponding `sensor=A` entry in the feature-readiness JSONL and are outside the registered SourcePlan.
- Files read: Pack_1 793; Pack_2 411; Pack_3 1,025; Pack_4 634; total **2,863**.
- Fields read from raw CSV: `Timestamp`, `UserLabel`, `Chip_T0_C`, `Chip_T1_C` only. Temperature was calculated as the existing pipeline does: mean of `Chip_T0_C` and `Chip_T1_C`.
- The existing per-file feature-readiness JSONL was read for metadata only (`pack`, `sample_id`, `sensor`, `status`) to identify the registered A-side cohort; no numeric feature arrays were consumed. Duplicate timestamps in raw CSVs were handled by the existing stable `keep_first` policy. Raw CSVs were not edited.
- The exact existing `PairedVCycleSelectionSpec` and `select_paired_vcycle_bounds` implementation were reused. The selected-cycle 295–305 °C band was assessed on the 500 ms rolling-median series, matching the selector's boundary smoothing.
- No `file_B` raw row, Target file, held-out Target label, resistance channel, BME field, checkpoint, prediction or cache tensor was opened.

This audit re-evaluated selector boundaries on the raw Source CSVs. It did not rebuild or validate feature tensors and it did not attempt to reconstruct the discarded phase curves from the old cache.

## 3. Full-cohort results

| Pack | Feature-ready A files | Scored phase blocks | 295–305 °C runs per accepted phase | Phases with within-band reversals | Maximum selected-window dwell |
|---|---:|---:|---:|---:|---:|
| Pack_1 | 793 | 2,379 | exactly 2 in all phases | 0 | 0.703 s |
| Pack_2 | 411 | 1,233 | exactly 2 in all phases | 0 | 0.600 s |
| Pack_3 | 1,025 | 3,075 | exactly 2 in all phases | 0 | 0.649 s |
| Pack_4 | 634 | 1,902 | exactly 2 in all phases | 0 | 0.701 s |
| **Total** | **2,863** | **8,589** | **8,589 / 8,589 phases** | **0 / 8,589** | **0.703 s** |

The accepted phase blocks therefore have the expected two crossings through 295–305 °C: one during cooling and one during heating. No extra in-band run or reversal was observed after applying the selector's existing 500 ms rolling median. The maximum contiguous selected-window dwell remains below the frozen engineering limit of 2.5 s.

The existing per-file feature-readiness status was independently checked against the three phase selectors in this run: all 2,863 processed files marked `feature_ready` passed all three selectors. The five known A-side non-ready files were not reclassified or repaired.

## 4. Duplicate-timestamp accounting

The raw read encountered repeated timestamps, especially in Pack_2 and Pack_3. Applying stable `keep_first` reduced the valid temperature/phase rows as follows:

| Pack | Rows before deduplication | Unique timestamps retained | Later duplicate rows skipped | Duplicate rows differing from first on (UserLabel, mean temperature to 1e-6) |
|---|---:|---:|---:|---:|
| Pack_1 | 1,453,569 | 1,446,830 | 6,739 | 10 |
| Pack_2 | 1,504,829 | 754,064 | 750,765 | 610 |
| Pack_3 | 3,753,155 | 1,881,950 | 1,871,205 | 1,548 |
| Pack_4 | 2,321,918 | 2,320,929 | 989 | 1 |
| **Total** | **9,033,471** | **6,403,773** | **2,629,698** | **2,169** |

The last column counts later duplicate-row occurrences whose selected phase/temperature signature differs from the first row at that timestamp; it is not a count of unique conflicting timestamp groups, and it does not inspect every sensor channel. The organizer permits duplicate-row removal in Pack_2/Pack_3 (Q22), and the existing pipeline uses `keep_first`; this audit did not change that policy. The 2,169 discordant selected-field occurrences are retained as a data-quality caveat, not silently described as exact duplicates.

## 5. Interpretation and limits

1. **Positive evidence:** on all 2,863 cache-ready A-side Source files, the frozen PT-005 selector isolates three accepted V-shaped phase windows per measurement with two monotonic 295–305 °C crossings per window. The full accepted cohort matched the pre-existing cache-ready cohort; no new selector failure or structural mismatch was found.
2. **Why a blanket temperature cut is wrong:** the ordinary cooling and heating legs pass through 295–305 °C. Removing the whole band would erase valid parts of those legs. The selector instead clips the phase to its chosen high→low→high interval.
3. **What is not proven:** Q40 is qualitative and organizer-defined. The engineering 295–305 °C / 2.5 s selector setting is not an official boundary. This audit does not prove that every possible service loop or unstable segment is detected, that the selected physical thermocycle phases correspond to a particular p1/p2/p3 alias, or that the full feature-construction path is Q40-compliant for every deployment condition.
4. **No phase-aware implementation approval:** the existing PT-005 cache still does not preserve independent phase curves/masks. No attempt was made to invert it. W0043's separate raw-Source builder remains design-only.
5. **No roster resolution:** the local Pack_3 extraction and existing SourcePlan contain 1,025 IDs; no official 1,024-ID membership artifact was found in the extracted folder. The exact official core remains BLOCKED.

## 6. Repository and validation

- Current work was performed from a separate clean Git worktree based on PR #8 HEAD `6c4d9506b445a3cd3cc8e2b3ed17c539cd4b379b`; branch `research/w0044-q40-source-audit-20261227`.
- The original clone `sber-hakaton-git`, its untracked artifacts and the local raw `dataset/` were not overwritten, moved, staged or published. A local-only `.git/info/exclude` rule keeps `/dataset/` out of status; no tracked ignore file was changed.
- No code, configuration, model, preprocessing, cache, checkpoint, sample-level output or raw input was modified. Documentation-only validation: `git diff --check` exited 0 and the changed paths/exact diff were inspected; no Python test suite was run.
- No Target operation, training, inference, calibration, transform fitting, model selection or experiment was performed.

**W0036 decision:** this read-only Source trace audit does not authorize EXP-029 or the W0043 phase-aware comparison. The eight approval gates remain mandatory. PT-005 remains research-only; production M0/PT-004/P8 defaults stay unchanged.

**Next single task:** close the Pack_3 official-core gate only from an authoritative organizer 1,024-ID roster, should such a primary artifact be made available; otherwise retain the blocker and do not infer an exclusion from the P5 subset.
