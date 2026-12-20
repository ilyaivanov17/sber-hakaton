# PT-004 phase-conditioned Timestamp gap audit

- Created: 2026-12-19T00:43:35.202282+00:00
- Accepted files scanned: 6021/6021
- Mapped to Pack/sensor: 5752
- Normalization rejected rows: 0
- File errors: 0
- Runtime: 1328.48 s

## Overall intervals inside contiguous LABELED phase/Cycle blocks

| Phase | Intervals | Min ms | P50 ms | P90 ms | P95 ms | P99 ms | P99.9 ms | Max ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| air | 4597164 | 9.0 | 100.0 | 100.0 | 100.0 | 110.0 | 111.0 | 5700.0 |
| analyte | 4594058 | 30.0 | 100.0 | 100.0 | 100.0 | 110.0 | 111.0 | 7600.0 |
| purge | 4596234 | 27.0 | 100.0 | 100.0 | 100.0 | 104.0 | 111.0 | 450.0 |

## Effect of diagnostic candidate thresholds

Intervals are counted when strictly greater than the candidate threshold. These values are diagnostic only and do not select a production threshold.

| Phase | Threshold ms | Intervals over threshold | Segments after split |
|---|---:|---:|---:|
| air | 50 | 3088731 | 3094752 |
| air | 75 | 2717608 | 2723629 |
| air | 100 | 100644 | 106665 |
| air | 150 | 3209 | 9230 |
| air | 200 | 1904 | 7925 |
| air | 300 | 6 | 6027 |
| air | 500 | 2 | 6023 |
| air | 1000 | 2 | 6023 |
| air | 2000 | 2 | 6023 |
| air | 5000 | 1 | 6022 |
| analyte | 50 | 3085590 | 3091611 |
| analyte | 75 | 2715607 | 2721628 |
| analyte | 100 | 98729 | 104750 |
| analyte | 150 | 3251 | 9272 |
| analyte | 200 | 1895 | 7916 |
| analyte | 300 | 4 | 6025 |
| analyte | 500 | 3 | 6024 |
| analyte | 1000 | 2 | 6023 |
| analyte | 2000 | 2 | 6023 |
| analyte | 5000 | 2 | 6023 |
| purge | 50 | 3084154 | 3090175 |
| purge | 75 | 2716751 | 2722772 |
| purge | 100 | 94645 | 100666 |
| purge | 150 | 2370 | 8391 |
| purge | 200 | 1297 | 7318 |
| purge | 300 | 4 | 6025 |
| purge | 500 | 0 | 6021 |
| purge | 1000 | 0 | 6021 |
| purge | 2000 | 0 | 6021 |
| purge | 5000 | 0 | 6021 |

## Pack × sensor results

| Pack | Sensor | Phase | Intervals | P50 ms | P95 ms | P99 ms | Max ms |
|---|---|---|---:|---:|---:|---:|---:|
| Pack_1 | A | air | 479591 | 100.0 | 101.0 | 110.0 | 212.0 |
| Pack_1 | A | analyte | 479496 | 100.0 | 101.0 | 110.0 | 212.0 |
| Pack_1 | A | purge | 480383 | 100.0 | 101.0 | 110.0 | 212.0 |
| Pack_1 | B | air | 482240 | 100.0 | 100.0 | 101.0 | 221.0 |
| Pack_1 | B | analyte | 481892 | 100.0 | 100.0 | 101.0 | 204.0 |
| Pack_1 | B | purge | 481929 | 100.0 | 100.0 | 101.0 | 349.0 |
| Pack_2 | A | air | 252314 | 100.0 | 100.0 | 101.0 | 200.0 |
| Pack_2 | A | analyte | 252351 | 100.0 | 100.0 | 101.0 | 159.0 |
| Pack_2 | A | purge | 252301 | 100.0 | 100.0 | 101.0 | 220.0 |
| Pack_2 | B | air | 252209 | 100.0 | 101.0 | 110.0 | 120.0 |
| Pack_2 | B | analyte | 252350 | 100.0 | 101.0 | 110.0 | 121.0 |
| Pack_2 | B | purge | 252294 | 100.0 | 101.0 | 110.0 | 121.0 |
| Pack_3 | A | air | 624194 | 100.0 | 100.0 | 110.0 | 140.0 |
| Pack_3 | A | analyte | 623401 | 100.0 | 100.0 | 110.0 | 120.0 |
| Pack_3 | A | purge | 623797 | 100.0 | 100.0 | 110.0 | 121.0 |
| Pack_3 | B | air | 624571 | 100.0 | 100.0 | 101.0 | 110.0 |
| Pack_3 | B | analyte | 623397 | 100.0 | 100.0 | 101.0 | 200.0 |
| Pack_3 | B | purge | 623788 | 100.0 | 100.0 | 101.0 | 108.0 |
| Pack_4 | A | air | 781530 | 50.0 | 51.0 | 51.0 | 5700.0 |
| Pack_4 | A | analyte | 781052 | 50.0 | 51.0 | 51.0 | 7600.0 |
| Pack_4 | A | purge | 781260 | 50.0 | 51.0 | 51.0 | 450.0 |
| Pack_4 | B | air | 780256 | 50.0 | 50.0 | 60.0 | 150.0 |
| Pack_4 | B | analyte | 779908 | 50.0 | 50.0 | 60.0 | 150.0 |
| Pack_4 | B | purge | 780271 | 50.0 | 50.0 | 60.0 | 300.0 |
| UNMAPPED | UNMAPPED | air | 320259 | 51.0 | 52.0 | 52.0 | 153.0 |
| UNMAPPED | UNMAPPED | analyte | 320211 | 51.0 | 52.0 | 52.0 | 204.0 |
| UNMAPPED | UNMAPPED | purge | 320211 | 51.0 | 52.0 | 52.0 | 103.0 |

## Largest observed within-phase gaps

| Gap ms | Pack | Sensor | Phase | Experiment class | Relative file |
|---:|---|---|---|---|---|
| 7600.0 | Pack_4 | A | analyte | Analyte_6 | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| 7501.0 | Pack_4 | A | analyte | Analyte_6 | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| 5700.0 | Pack_4 | A | air | Analyte_6 | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| 4050.0 | Pack_4 | A | air | Analyte_6 | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| 901.0 | Pack_4 | A | analyte | Analyte_6 | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| 450.0 | Pack_4 | A | purge | Analyte_1 | Pack_4/exp171_Analyte_1_2026-10-19_21-11-11.csv |
| 400.0 | Pack_4 | A | air | air | Pack_4/exp171_air_2026-10-21_10-14-26.csv |
| 350.0 | Pack_4 | A | air | Analyte_1 | Pack_4/exp171_Analyte_1_2026-10-21_16-03-29.csv |
| 350.0 | Pack_4 | A | purge | Analyte_2 | Pack_4/exp171_Analyte_2_2026-10-21_12-07-37.csv |
| 350.0 | Pack_4 | A | analyte | air | Pack_4/exp171_air_2026-10-20_07-08-25.csv |
| 350.0 | Pack_4 | A | air | Analyte_3 | Pack_4/exp171_Analyte_3_2026-10-21_20-18-42.csv |
| 350.0 | Pack_4 | A | air | Analyte_3 | Pack_4/exp171_Analyte_3_2026-10-21_19-47-35.csv |
| 350.0 | Pack_4 | A | purge | Analyte_5 | Pack_4/exp171_Analyte_5_2026-10-20_06-20-11.csv |
| 349.0 | Pack_1 | B | purge | air | Pack_1/exp151_air_2026-10-07_19-40-11.csv |
| 300.0 | Pack_4 | A | purge | Analyte_5 | Pack_4/exp171_Analyte_5_2026-10-21_13-19-59.csv |
| 300.0 | Pack_4 | A | air | Analyte_5 | Pack_4/exp171_Analyte_5_2026-10-20_11-48-41.csv |
| 300.0 | Pack_4 | A | air | Analyte_1 | Pack_4/exp171_Analyte_1_2026-10-20_10-33-07.csv |
| 300.0 | Pack_4 | B | purge | Analyte_6 | Pack_4/exp172_Analyte_6_2026-10-21_11-33-03.csv |
| 250.0 | Pack_4 | B | purge | air | Pack_4/exp172_air_2026-10-21_11-28-53.csv |
| 250.0 | Pack_4 | A | air | Analyte_1 | Pack_4/exp171_Analyte_1_2026-10-21_08-48-10.csv |
| 250.0 | Pack_4 | A | analyte | Analyte_4 | Pack_4/exp171_Analyte_4_2026-10-20_18-02-04.csv |
| 221.0 | Pack_1 | B | air | Analyte_6 | Pack_1/exp151_Analyte_6_2026-10-08_08-44-22.csv |
| 220.0 | Pack_2 | A | purge | Analyte_1 | Pack_2/exp161_Analyte_1_2026-10-12_19-04-22.csv |
| 212.0 | Pack_1 | A | analyte | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_21-48-36.csv |
| 212.0 | Pack_1 | A | air | air | Pack_1/exp150_air_2026-10-06_20-23-16.csv |
| 212.0 | Pack_1 | A | analyte | Analyte_6 | Pack_1/exp150_Analyte_6_2026-10-06_12-04-57.csv |
| 212.0 | Pack_1 | A | purge | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-08_12-36-02.csv |
| 212.0 | Pack_1 | A | purge | Analyte_5 | Pack_1/exp150_Analyte_5_2026-10-08_14-09-55.csv |
| 212.0 | Pack_1 | A | analyte | Analyte_6 | Pack_1/exp150_Analyte_6_2026-10-06_16-23-29.csv |
| 212.0 | Pack_1 | A | analyte | Analyte_1 | Pack_1/exp150_Analyte_1_2026-10-06_20-06-32.csv |
| 212.0 | Pack_1 | A | purge | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-06_15-14-37.csv |
| 212.0 | Pack_1 | A | purge | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-08_13-34-57.csv |
| 211.0 | Pack_1 | A | air | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-06_20-14-39.csv |
| 211.0 | Pack_1 | A | analyte | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-07_23-19-57.csv |
| 211.0 | Pack_1 | A | analyte | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-08_05-13-33.csv |
| 211.0 | Pack_1 | A | analyte | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_17-43-52.csv |
| 211.0 | Pack_1 | A | purge | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-08_03-20-45.csv |
| 211.0 | Pack_1 | A | purge | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_14-36-32.csv |
| 211.0 | Pack_1 | A | purge | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-08_15-06-39.csv |
| 211.0 | Pack_1 | A | purge | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_21-48-36.csv |
| 211.0 | Pack_1 | A | air | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_19-40-30.csv |
| 211.0 | Pack_1 | A | analyte | Analyte_2 | Pack_1/exp150_Analyte_2_2026-10-08_05-24-55.csv |
| 211.0 | Pack_1 | A | purge | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_20-38-14.csv |
| 211.0 | Pack_1 | A | air | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_21-28-10.csv |
| 211.0 | Pack_1 | A | analyte | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_22-35-52.csv |
| 211.0 | Pack_1 | A | purge | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-08_10-31-43.csv |
| 211.0 | Pack_1 | A | air | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_22-35-52.csv |
| 211.0 | Pack_1 | A | purge | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_21-28-10.csv |
| 211.0 | Pack_1 | A | air | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-06_22-11-53.csv |
| 211.0 | Pack_1 | A | air | Analyte_3 | Pack_1/exp150_Analyte_3_2026-10-07_07-14-45.csv |

## Interpretation guardrails

- No production max_timestamp_gap_ms is selected by this audit.
- UNLABELED and AMBIGUOUS groups are hard boundaries; intervals are not computed across them.
- Phase and Cycle changes are hard boundaries.
- Candidate thresholds show how many same-phase intervals they would split.
- Review Pack × sensor differences and the largest-gap examples before deciding a versioned policy.
- This audit does not filter, interpolate, construct features, create a cache, or train a model.
