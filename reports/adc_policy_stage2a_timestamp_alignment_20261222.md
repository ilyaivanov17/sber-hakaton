# Stage 2B — Pack_2 Paired Timestamp Alignment & Temperature Coverage Audit

**Date:** 22.12.2026
**Scope:** read-only diagnostic of Pack_2 raw paired CSVs; no cache, ADC policy, production, model, P1–P5/M12/M13 or existing Stage 2A artifacts changed; no commit/push.
**Script:** [scripts/audit_stage2b_timestamp_alignment.py](../scripts/audit_stage2b_timestamp_alignment.py)
**Artifacts:** `artifacts/adc_policy_audit_fast_20261222_run01/timestamp_alignment_audit/`
**Inputs:** Stage 2A `raw_pair_summary.csv` (415 pairs), measurement manifest, Stage 2A audit script and summary, organizer Q14 clarification. Input SHA-256 hashes are in `timestamp_alignment_summary.json` / `inputs_hashes.json`.

## Decision: **FAIL (for exact raw-timestamp identity)**

**Raw timestamps A/B do NOT match exactly for any of the 415 pairs.** 0 pairs have a full raw timestamp intersection; **117/415 (28.2%) have a partial intersection**; **298/415 (71.8%) have no intersection at all**. The total intersection is only **22,537 unique timestamps** out of **~1.52 million unique timestamp groups** across the cohort (mean per-pair intersection ratio **2.96%**, median 0%, p90 8.21%, max 55.76%). This is a **systematic raw timestamp mismatch**, not a temperature-availability issue and not a bug in the Stage 2A matching code.

Important qualification: the mismatch is **sub-cadence (millisecond-level offsets; nearest absolute offset median 10 ms, p90 35 ms, max 50 ms per pair)** — the two sensors share the same acquisition window and cadence, but their actual millisecond timestamps differ; they are not grossly desynchronized by seconds. Q14 states that synchronous experiments have identical timestamps; that condition is **not literally met at the raw millisecond value level** in Pack_2. This is therefore **FAIL against exact timestamp identity**, while the cause is established as acquisition timestamp offset, not temperature availability or audit logic.

---

## 1. Method (no rounding, shifting, interpolation)

- Streaming read of only `Timestamp`, `Chip_T0_C`, `Chip_T1_C` from each raw CSV; full `read_raw_measurement_csv()` was **not** used for the 830-file re-read. No full 59-column dicts, no full-dataset RAM load.
- Raw timestamp key: exact finite float value of the `Timestamp` field (Unix milliseconds as text; observed integer ms; **0 non-integer timestamps**). No rounding, tolerance, shift, interpolation or alignment.
- Raw unique timestamps: exact unique valid Timestamp values; duplicates counted separately (`keep_first` semantics).
- Normalized timestamp key: unique exact Timestamp where the first row of that Timestamp group has **finite numeric `Chip_T0_C` and `Chip_T1_C`** — this mirrors `normalize_timestamp_groups` (`keep_first`, `mean_chip_t0_t1` selection and `_parse_temperature` requiring both columns).
- `raw_intersection` = exact set intersection of raw unique timestamps.
- `normalized_intersection` = exact set intersection of normalized (temperature-valid) timestamps. This is what Stage 2A's `temperature_by_timestamp` intersection computes.
- `lost_after_temp` = `raw_intersection − normalized_intersection` (timestamps present on both raw sides but excluded because at least one side had invalid/missing selected temperature).
- `intersection_ratio_min` = |A∩B| / min(|A|,|B|); Jaccard = |A∩B| / |A∪B|.
- Nearest-neighbor A−B offsets are **descriptive only** and were never used for matching/intersection.
- Deterministic sample: first 3 sorted sample IDs with Stage 2A `matched_timestamp_count > 0` and first 3 sorted with count 0; **the full 415-pair cohort was also audited**, so no inference is based only on the 6-pair sample.

## 2. Selected-pair diagnostics (deterministic sample)

All counts are unique timestamps except raw rows. `T0/T1 numeric` = unique timestamps with both chip temperatures numeric; `missing/non-numeric temp` = unique raw timestamps lacking one/both.

| Stage 2A group | Sample ID | Sensor | Raw rows | Unique raw ts | Unique normalized ts | T0/T1 numeric | Missing/non-numeric temp | Raw intersection | Normalized intersection | Lost after temp | Raw ratio_min |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| matched | `Pack_2__Analyte_1__20261012_161813` | A | 3651 | 1830 | 1830 | 1830 | 0 | 160 | 160 | 0 | 8.74% |
| matched | same | B | 3651 | 1830 | 1830 | 1830 | 0 | | | | |
| matched | `Pack_2__Analyte_1__20261012_164608` | A | 3664 | 1836 | 1836 | 1836 | 0 | 4 | 4 | 0 | 0.22% |
| matched | same | B | 3664 | 1836 | 1836 | 1836 | 0 | | | | |
| matched | `Pack_2__Analyte_1__20261012_165836` | A | 3651 | 1829 | 1829 | 1829 | 0 | 212 | 212 | 0 | 11.59% |
| matched | same | B | 3651 | 1829 | 1829 | 1829 | 0 | | | | |
| unmatched | `Pack_2__Analyte_1__20261012_124921` | A | 3655 | 1832 | 1832 | 1832 | 0 | 0 | 0 | 0 | 0% |
| unmatched | same | B | 3655 | 1832 | 1832 | 1832 | 0 | | | | |
| unmatched | `Pack_2__Analyte_1__20261012_130510` | A | 3651 | 1830 | 1830 | 1830 | 0 | 0 | 0 | 0 | 0% |
| unmatched | same | B | 3651 | 1830 | 1830 | 1830 | 0 | | | | |
| unmatched | `Pack_2__Analyte_1__20261012_131149` | A | 3652 | 1830 | 1830 | 1830 | 0 | 0 | 0 | 0 | 0% |
| unmatched | same | B | 3653 | 1830 | 1830 | 1830 | 0 | | | | |

- In all six selected pairs, normalized = raw (missing temperature = 0); the matched groups have **partial** intersections only (160/1830, 4/1836, 212/1829), never full.
- The two "unmatched" types are not temperature-related: raw timestamp sets are disjoint at the exact-ms level (0 intersection), with temperature fully available on both sides.

### Raw timestamp examples (A vs nearest B; no shift applied)

| Pair | Example | A timestamp (ms) | Nearest B (ms) | A−B (ms) |
|---|---|---:|---:|---:|
| unmatched `...124921` | first rows | 1791798561180 | 1791798561150 | +30 |
| unmatched `...124921` | next | 1791798561282 | 1791798561250 | +32 |
| unmatched `...130510` | first rows | 1791799509987 | 1791799510033 | −46 |
| unmatched `...131149` | first rows | 1791799909787 | 1791799909827 | −40 |
| matched `...161813` | first rows | 1791811093873 | 1791811093881 | −8 |
| matched `...164608` | first rows | 1791812768364 | 1791812768352 | +12 |
| matched `...165836` | first rows | 1791813516469 | 1791813516466 | +3 |

The matched pairs also have nonmatching rows (e.g. −8 ms, +12 ms, +3 ms); their intersection comes from other timestamps where the millisecond values coincide. Full examples are in `samples/nonmatching_timestamp_examples.csv`.

## 3. Full 415-pair cohort

### Raw vs normalized timestamp intersection

| Metric | Count | Share |
|---|---:|---:|
| Pairs with **full** raw timestamp intersection (sets exactly equal) | **0** | 0.0% |
| Pairs with **partial** raw intersection (>0, not full) | **117** | 28.2% |
| Pairs with **no** raw timestamp intersection | **298** | 71.8% |
| Pairs with full normalized intersection | **0** | 0.0% |
| Pairs with partial normalized intersection | **117** | 28.2% |
| Pairs with no normalized intersection | **298** | 71.8% |
| Pairs with at least one matched temperature timestamp (Stage 2A) | **117** | 28.2% |
| Raw intersection total (unique timestamps) | **22,537** | — |
| Normalized intersection total | **22,537** | — |
| Timestamps lost after temperature filtering | **0** | — |
| Pairs with temperature-coverage difference at common timestamps | **0** | — |
| Stage 2A `matched_timestamp_count` mismatches vs normalized intersection | **0/415** | — |

**Conclusion:** Stage 2A's `matched_timestamp_count` is exactly the normalized (temperature-valid) timestamp intersection. **Temperature availability removes zero common timestamps**; the low overlap is entirely due to raw timestamp values not matching exactly. There is **no error in the Stage 2A matched-temperature comparison logic**; the 22,537 count is correct for its definition, but its interpretation as "temperature overlap" is constrained by raw timestamp mismatch.

### Intersection ratios

| Statistic | Raw ratio_min | Raw Jaccard | Normalized ratio_min | Normalized Jaccard |
|---|---:|---:|---:|---:|
| Mean | 0.02962 | 0.01796 | 0.02962 | 0.01796 |
| Median | 0.0 | 0.0 | 0.0 | 0.0 |
| p90 | 0.08213 | 0.04283 | 0.08213 | 0.04283 |
| Max | 0.55756 | 0.38654 | 0.55756 | 0.38654 |

Top partial pair: `Pack_2__Analyte_4__20261012_231845`, 1,022/1,833 = 55.76% intersection; still not full. Most pairs have 0; only 117 have any.

### Class-level summary

| Class | Pairs | Full raw | Partial raw | None raw | Mean raw ratio_min | Mean raw intersection count | Pairs with matched temp |
|---|---:|---:|---:|---:|---:|---:|---:|
| air | 67 | 0 | 16 | 51 | 0.0168 | 30.8 | 16 |
| Analyte_1 | 52 | 0 | 13 | 39 | 0.0196 | 35.8 | 13 |
| Analyte_2 | 72 | 0 | 20 | 52 | 0.0382 | 70.0 | 20 |
| Analyte_3 | 55 | 0 | 20 | 35 | 0.0253 | 46.4 | 20 |
| Analyte_4 | 61 | 0 | 22 | 39 | 0.0454 | 83.5 | 22 |
| Analyte_5 | 46 | 0 | 8 | 38 | 0.0368 | 67.3 | 8 |
| Analyte_6 | 62 | 0 | 18 | 44 | 0.0250 | 45.8 | 18 |

No class has full raw timestamp separation; partial coverage ranges 8/46 (A5) to 22/61 (A4); none ranges 35–52. Class is not the main driver; the timestamp offset is cohort-wide.

### Timestamp group distribution (per file; 415 A + 415 B)

| Metric | A mean (min–max) | B mean (min–max) |
|---|---:|---:|
| Raw rows | 3661.3 (3645–3767) | 3661.8 (3645–3768) |
| Unique raw timestamps | 1834.68 (1826–1888) | 1834.43 (1826–1887) |
| Unique normalized timestamps | 1834.68 (1826–1888) | 1834.43 (1826–1887) |
| T0/T1 numeric timestamps | 1834.68 (1826–1888) | 1834.43 (1826–1887) |
| Missing/non-numeric temperature timestamps | **0 (0–0)** | **0 (0–0)** |

Raw rows ≈ 3,661, unique timestamps ≈ 1,834 per file; duplicates account for the difference. Sensor A/B group-count distributions are nearly identical; no temperature availability problem; **all 830 files have numeric Chip_T0_C and Chip_T1_C for every unique timestamp**.

### Nearest-neighbor offset diagnostics (descriptive only)

| Statistic across 415 pairs | Nearest absolute A−B offset per pair (ms) |
|---|---:|
| Median of per-pair medians | 10.0 |
| Per-pair medians p10 / p90 | 2.0 / 35.0 |
| Per-pair median max | 49.0 |
| Mean nearest absolute offset (pair-level means) | 14.3 |
| Signed nearest median across pairs | −5.0 (p10 −23.6, p90 +21.0) |

Offsets are sub-cadence and vary by pair/time; raw intersection occurs only where exact millisecond values happen to coincide (e.g. 165836 with small +2–4 ms offset reaches 11.6%, while offset ~30–46 ms pairs reach 0%). This explains both the partial 117 and the no-overlap 298: the timestamps are in the same acquisition run but are not identical millisecond values.

## 4. Answers to the six final questions

1. **Do raw timestamps A/B actually coincide in synchronous experiments?**
   **No, not exactly.** 0/415 pairs have a full raw timestamp intersection; 117 have only partial intersection; 298 have none. Raw timestamps are integer Unix milliseconds with sub-cadence A/B offsets (median nearest 10 ms, p90 35 ms), not formatting differences and not temperature missingness. They are in the same acquisition window/cadence, but Q14's "identical timestamps" is not literally true at the raw ms value level.

2. **Why did only 117/415 pairs get matched temperature timestamps?**
   Because Stage 2A matches on the intersection of normalized timestamp keys, which mirror exact raw timestamps from both sensors. Only 117 pairs have any exact-ms timestamp coincidence; 298 have zero raw overlap. **No pair lost a raw overlap to missing/invalid temperature** (lost_after_temp = 0; missing temp = 0 everywhere). Temperature availability is not the cause.

3. **What share of overlap loss is temperature vs timestamp mismatch?**
   **Timestamp mismatch accounts for all of it.** Raw intersection total = normalized intersection total = 22,537; timestamps lost after temperature filtering = **0**; pairs with temperature-coverage differences at common timestamps = **0/415**; 298 zero-match pairs all have `raw_intersection = 0` and zero missing temperature. Temperature availability contributes 0% of the observed overlap loss.

4. **Is there an error in the current Stage 2A matched temperature comparison?**
   **No computational error.** For all 415 pairs, Stage 2A `matched_timestamp_count` equals the normalized timestamp intersection exactly (0 mismatches). The audit correctly computes the intersection of temperature-valid normalized timestamps. The only semantic issue is that the field name can be read as raw timestamp overlap; in fact it is temperature-valid normalized timestamp overlap, and here it equals raw overlap because temperature is fully available. The low overlap is a data/timestamp finding, not an audit bug.

5. **Can paired temperature comparisons be used for further transfer research?**
   Only for the **117 pairs with partial overlap** (22,537 timestamps; mean intersection ratio 2.96%, median 0%, p90 8.21%, max 55.76%), and with the caveat that exact-ms matches are a biased subsample of each run. For the 298 no-overlap pairs, a paired temperature difference at matched timestamps cannot be computed without a decision about alignment; this audit did not apply rounding/shift/interpolation. Therefore current paired temperature comparisons are **not a general 415-pair signal** and should not be treated as full-cohort temperature alignment evidence. A separate temperature-alignment study is needed before using them broadly.

6. **Is separate sensor temperature alignment research required, or is this only temperature availability?**
   **Separate alignment research is required.** Temperature availability is perfect (zero missing T0/T1 in all 830 files); the blocker is systematic raw timestamp mismatch. This is not an availability problem. The next study should determine whether the A/B sub-cadence offsets are a stable acquisition-clock/phase offset or per-run clock drift, and define an explicit, protocol-safe alignment method (e.g. matched phase/temperature-grid comparison) without silently rounding/shifting timestamps or changing production preprocessing.

## 5. GO / NO-GO

- **Stage 2B verdict: FAIL** — systematic mismatch of exact raw timestamps against Q14's "identical timestamps" condition. This is **not** a temperature-availability failure and **not** an audit matching bug.
- **No competition-protocol or production-pipeline change** is made. Temperature comparisons in Stage 2A remain descriptively valid only for the 22,537 exactly matching normalized timestamps; their coverage is too low to treat as a complete paired temperature dataset.
- **Limitations:** timestamp equality is evaluated at exact ms without any tolerance/shift; Q14 is interpreted literally as raw timestamp identity; nearest-offset analysis is descriptive only; temperature validity uses the first row per Timestamp group (normalization `keep_first` semantics); duplicate rows are not separately matched; only Pack_2 was audited (as required by Stage 2B scope).

## 6. Artifacts / integrity

```
artifacts/adc_policy_audit_fast_20261222_run01/timestamp_alignment_audit/
  timestamp_alignment_summary.json
  inputs_hashes.json
  per_pair_timestamp_diagnostics.csv        # all 415 pairs
  per_sensor_timestamp_groups.csv           # all 830 sensor files
  class_summary.csv
  timestamp_group_distributions.csv
  samples/selected_pairs_diagnostics.csv    # 3 matched + 3 unmatched
  samples/nonmatching_timestamp_examples.csv
  samples/selected_sample_ids.csv
```

- Run: `py_compile` OK; streaming audit completed in ~24 s; exit 0; no production/cache/ADC changes; no existing reports/artifacts overwritten; no commit/push.
- Inputs hashed: measurement manifest, Stage 2A `raw_pair_summary.csv`, Stage 2A `audit_summary.json`, Stage 2A script, organizer clarification Q14 file (see `inputs_hashes.json`).
- Script did not modify `src/`, `csv_reader.py`, `audit_pack2_raw_adc_temperature.py`, ADC configs, caches, Stage 2A outputs, P1–P5/M12/M13, or checkpoints.
