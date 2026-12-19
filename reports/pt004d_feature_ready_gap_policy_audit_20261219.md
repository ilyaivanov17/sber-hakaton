# PT-004 feature_ready gap-policy impact audit

- Created: 2026-12-19T01:07:20.922617+00:00
- Accepted files evaluated: 6021/6021
- Paired manifest rows: 2876/2876
- File errors: 0
- Normalization rejected rows: 0
- Runtime: 680.675 s

## Baseline without time cutoff

- Sensor files feature_ready: 6021 / 6021
- Sensor files not ready before time cutoff: 0
- Paired records feature_ready before time cutoff: 2876

## Overall policy impact

| Policy | File threshold Pack_1–3 / Pack_4 / unmapped (ms) | Files ready | Files newly lost | File retention | Paired records ready | Pairs newly lost | Pair retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| cadence_1_5x | 150.0 / 75.0 / 76.5 | 3428 | 2593 | 56.9341% | 1433 | 1443 | 49.8261% |
| cadence_2x | 200.0 / 100.0 / 102.0 | 5341 | 680 | 88.7062% | 2230 | 646 | 77.5382% |
| cadence_3x | 300.0 / 150.0 / 153.0 | 5997 | 24 | 99.6014% | 2853 | 23 | 99.2003% |
| cadence_4x | 400.0 / 200.0 / 204.0 | 6005 | 16 | 99.7343% | 2860 | 16 | 99.4437% |
| cadence_5x | 500.0 / 250.0 / 255.0 | 6008 | 13 | 99.7841% | 2863 | 13 | 99.548% |
| cadence_10x | 1000.0 / 500.0 / 510.0 | 6020 | 1 | 99.9834% | 2875 | 1 | 99.9652% |

## Newly ineligible paired records by Pack

| Policy | Pack | Baseline-ready pairs | Newly lost pairs | Retention |
|---|---|---:|---:|---:|
| cadence_1_5x | Pack_1 | 793 | 793 | 0.0% |
| cadence_1_5x | Pack_2 | 415 | 3 | 99.2771% |
| cadence_1_5x | Pack_3 | 1025 | 4 | 99.6098% |
| cadence_1_5x | Pack_4 | 643 | 643 | 0.0% |
| cadence_2x | Pack_1 | 793 | 438 | 44.7667% |
| cadence_2x | Pack_2 | 415 | 1 | 99.759% |
| cadence_2x | Pack_3 | 1025 | 0 | 100.0% |
| cadence_2x | Pack_4 | 643 | 207 | 67.8072% |
| cadence_3x | Pack_1 | 793 | 1 | 99.8739% |
| cadence_3x | Pack_2 | 415 | 0 | 100.0% |
| cadence_3x | Pack_3 | 1025 | 0 | 100.0% |
| cadence_3x | Pack_4 | 643 | 22 | 96.5785% |
| cadence_4x | Pack_1 | 793 | 0 | 100.0% |
| cadence_4x | Pack_2 | 415 | 0 | 100.0% |
| cadence_4x | Pack_3 | 1025 | 0 | 100.0% |
| cadence_4x | Pack_4 | 643 | 16 | 97.5117% |
| cadence_5x | Pack_1 | 793 | 0 | 100.0% |
| cadence_5x | Pack_2 | 415 | 0 | 100.0% |
| cadence_5x | Pack_3 | 1025 | 0 | 100.0% |
| cadence_5x | Pack_4 | 643 | 13 | 97.9782% |
| cadence_10x | Pack_1 | 793 | 0 | 100.0% |
| cadence_10x | Pack_2 | 415 | 0 | 100.0% |
| cadence_10x | Pack_3 | 1025 | 0 | 100.0% |
| cadence_10x | Pack_4 | 643 | 1 | 99.8445% |

## Newly ineligible sensor files (first 100 per policy)

| Policy | Pack | Sensor | Class | Added segments by phase | Relative file |
|---|---|---|---|---|---|
| cadence_1_5x | Pack_1 | A | air | {'air': 2, 'analyte': 8, 'purge': 18} | Pack_1/exp150_air_2026-10-06_13-52-33.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 12, 'analyte': 14} | Pack_1/exp150_air_2026-10-06_14-03-41.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-06_17-32-23.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-06_17-35-41.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 2, 'purge': 2} | Pack_1/exp150_air_2026-10-06_18-46-58.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 8, 'purge': 19} | Pack_1/exp150_air_2026-10-06_19-09-24.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 10, 'analyte': 10} | Pack_1/exp150_air_2026-10-06_20-23-16.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 9, 'analyte': 6} | Pack_1/exp150_air_2026-10-06_20-41-32.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 7, 'purge': 1} | Pack_1/exp150_air_2026-10-06_21-09-51.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 16, 'analyte': 13, 'purge': 14} | Pack_1/exp150_air_2026-10-06_21-56-58.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 1, 'analyte': 28, 'purge': 5} | Pack_1/exp150_air_2026-10-06_22-08-29.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 1} | Pack_1/exp150_air_2026-10-06_22-24-09.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 2, 'analyte': 14, 'purge': 5} | Pack_1/exp150_air_2026-10-06_22-32-28.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 1} | Pack_1/exp150_air_2026-10-06_23-07-29.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-07_01-58-19.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 1} | Pack_1/exp150_air_2026-10-07_03-05-33.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 21} | Pack_1/exp150_air_2026-10-07_03-32-01.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 13, 'analyte': 13} | Pack_1/exp150_air_2026-10-07_04-59-41.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3, 'analyte': 4, 'purge': 5} | Pack_1/exp150_air_2026-10-07_06-51-04.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 2} | Pack_1/exp150_air_2026-10-07_07-37-48.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 4, 'purge': 3} | Pack_1/exp150_air_2026-10-07_08-12-33.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 1, 'analyte': 4} | Pack_1/exp150_air_2026-10-07_10-02-50.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 13} | Pack_1/exp150_air_2026-10-07_10-09-17.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 2, 'analyte': 4, 'purge': 1} | Pack_1/exp150_air_2026-10-07_10-42-20.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 2, 'analyte': 9} | Pack_1/exp150_air_2026-10-07_10-45-35.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 8} | Pack_1/exp150_air_2026-10-07_11-17-23.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 13} | Pack_1/exp150_air_2026-10-07_11-25-38.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 3} | Pack_1/exp150_air_2026-10-07_12-04-07.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 3} | Pack_1/exp150_air_2026-10-07_13-37-52.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 6} | Pack_1/exp150_air_2026-10-07_15-43-17.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3, 'analyte': 3} | Pack_1/exp150_air_2026-10-07_15-48-33.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 2, 'purge': 26} | Pack_1/exp150_air_2026-10-07_16-23-12.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 1} | Pack_1/exp150_air_2026-10-07_17-10-38.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 3} | Pack_1/exp150_air_2026-10-07_17-26-21.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 14, 'analyte': 2} | Pack_1/exp150_air_2026-10-07_17-29-39.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3, 'analyte': 3} | Pack_1/exp150_air_2026-10-07_18-02-03.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 2, 'analyte': 24} | Pack_1/exp150_air_2026-10-07_19-04-03.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 20} | Pack_1/exp150_air_2026-10-07_19-40-11.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 28} | Pack_1/exp150_air_2026-10-07_21-06-23.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-07_21-12-56.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 2, 'analyte': 21} | Pack_1/exp150_air_2026-10-07_21-21-51.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 28} | Pack_1/exp150_air_2026-10-07_21-36-46.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 5} | Pack_1/exp150_air_2026-10-07_21-53-42.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 1, 'purge': 22} | Pack_1/exp150_air_2026-10-07_23-11-47.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3, 'analyte': 15} | Pack_1/exp150_air_2026-10-08_01-56-45.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 12, 'analyte': 9, 'purge': 8} | Pack_1/exp150_air_2026-10-08_08-07-48.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 2, 'purge': 9} | Pack_1/exp150_air_2026-10-08_09-26-17.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 23} | Pack_1/exp150_air_2026-10-08_09-40-42.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 3} | Pack_1/exp150_air_2026-10-08_10-25-04.csv |
| cadence_1_5x | Pack_1 | A | air | {'purge': 8} | Pack_1/exp150_air_2026-10-08_10-59-31.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-08_11-02-49.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 12, 'analyte': 10, 'purge': 11} | Pack_1/exp150_air_2026-10-08_12-09-48.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 5, 'purge': 2} | Pack_1/exp150_air_2026-10-08_13-31-42.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 17, 'analyte': 16, 'purge': 2} | Pack_1/exp150_air_2026-10-08_13-38-12.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 10, 'purge': 26} | Pack_1/exp150_air_2026-10-08_13-42-51.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 4} | Pack_1/exp150_air_2026-10-08_13-49-37.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 21} | Pack_1/exp150_air_2026-10-08_14-49-43.csv |
| cadence_1_5x | Pack_1 | A | air | {'analyte': 2, 'purge': 15} | Pack_1/exp150_air_2026-10-08_15-02-05.csv |
| cadence_1_5x | Pack_1 | A | air | {'air': 9, 'analyte': 16, 'purge': 7} | Pack_1/exp150_air_2026-10-08_16-44-26.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 3, 'purge': 2} | Pack_1/exp150_Analyte_1_2026-10-06_12-10-46.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 17, 'purge': 3} | Pack_1/exp150_Analyte_1_2026-10-06_12-28-35.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 25, 'analyte': 1} | Pack_1/exp150_Analyte_1_2026-10-06_12-59-22.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 15, 'analyte': 13, 'purge': 5} | Pack_1/exp150_Analyte_1_2026-10-06_14-26-40.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 16} | Pack_1/exp150_Analyte_1_2026-10-06_17-27-02.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 6, 'analyte': 5, 'purge': 8} | Pack_1/exp150_Analyte_1_2026-10-06_18-23-40.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 8, 'purge': 12} | Pack_1/exp150_Analyte_1_2026-10-06_18-40-21.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'purge': 1} | Pack_1/exp150_Analyte_1_2026-10-06_19-48-22.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 6} | Pack_1/exp150_Analyte_1_2026-10-06_19-51-43.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 10, 'purge': 2} | Pack_1/exp150_Analyte_1_2026-10-06_20-06-32.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 20} | Pack_1/exp150_Analyte_1_2026-10-06_22-03-40.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 15, 'analyte': 7} | Pack_1/exp150_Analyte_1_2026-10-07_01-22-58.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'purge': 3} | Pack_1/exp150_Analyte_1_2026-10-07_03-44-05.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 14} | Pack_1/exp150_Analyte_1_2026-10-07_04-36-09.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 25} | Pack_1/exp150_Analyte_1_2026-10-07_05-03-02.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 10, 'analyte': 20} | Pack_1/exp150_Analyte_1_2026-10-07_05-06-17.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 2} | Pack_1/exp150_Analyte_1_2026-10-07_08-09-18.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 11, 'purge': 6} | Pack_1/exp150_Analyte_1_2026-10-07_08-36-02.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 7, 'purge': 8} | Pack_1/exp150_Analyte_1_2026-10-07_09-10-53.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 22} | Pack_1/exp150_Analyte_1_2026-10-07_09-27-46.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 7, 'purge': 2} | Pack_1/exp150_Analyte_1_2026-10-07_09-31-02.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2} | Pack_1/exp150_Analyte_1_2026-10-07_09-46-00.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 13} | Pack_1/exp150_Analyte_1_2026-10-07_09-57-18.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 22} | Pack_1/exp150_Analyte_1_2026-10-07_10-57-24.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 5} | Pack_1/exp150_Analyte_1_2026-10-07_11-32-16.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 14} | Pack_1/exp150_Analyte_1_2026-10-07_11-37-04.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 25} | Pack_1/exp150_Analyte_1_2026-10-07_11-40-22.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'purge': 10} | Pack_1/exp150_Analyte_1_2026-10-07_12-15-35.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 2} | Pack_1/exp150_Analyte_1_2026-10-07_12-24-22.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 27} | Pack_1/exp150_Analyte_1_2026-10-07_12-42-32.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 1, 'purge': 15} | Pack_1/exp150_Analyte_1_2026-10-07_14-04-15.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 26} | Pack_1/exp150_Analyte_1_2026-10-07_14-56-48.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 6} | Pack_1/exp150_Analyte_1_2026-10-07_16-06-49.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 21} | Pack_1/exp150_Analyte_1_2026-10-07_16-15-53.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 3} | Pack_1/exp150_Analyte_1_2026-10-07_16-34-52.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'purge': 3} | Pack_1/exp150_Analyte_1_2026-10-07_17-41-28.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 7} | Pack_1/exp150_Analyte_1_2026-10-07_18-21-59.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 3} | Pack_1/exp150_Analyte_1_2026-10-07_18-52-34.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 4} | Pack_1/exp150_Analyte_1_2026-10-07_19-45-15.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'purge': 6} | Pack_1/exp150_Analyte_1_2026-10-07_20-26-48.csv |
| cadence_1_5x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 22} | Pack_1/exp150_Analyte_1_2026-10-07_21-25-06.csv |
| cadence_1_5x | … | … | … | … | 2493 more in JSON |
| cadence_2x | Pack_1 | A | air | {'air': 2, 'analyte': 7, 'purge': 15} | Pack_1/exp150_air_2026-10-06_13-52-33.csv |
| cadence_2x | Pack_1 | A | air | {'air': 8, 'analyte': 9} | Pack_1/exp150_air_2026-10-06_14-03-41.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2} | Pack_1/exp150_air_2026-10-06_17-35-41.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 1} | Pack_1/exp150_air_2026-10-06_18-46-58.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 6, 'purge': 15} | Pack_1/exp150_air_2026-10-06_19-09-24.csv |
| cadence_2x | Pack_1 | A | air | {'air': 9, 'analyte': 3} | Pack_1/exp150_air_2026-10-06_20-23-16.csv |
| cadence_2x | Pack_1 | A | air | {'air': 8, 'analyte': 3} | Pack_1/exp150_air_2026-10-06_20-41-32.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 5} | Pack_1/exp150_air_2026-10-06_21-09-51.csv |
| cadence_2x | Pack_1 | A | air | {'air': 13, 'analyte': 11, 'purge': 11} | Pack_1/exp150_air_2026-10-06_21-56-58.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1, 'analyte': 19, 'purge': 3} | Pack_1/exp150_air_2026-10-06_22-08-29.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2, 'analyte': 8, 'purge': 3} | Pack_1/exp150_air_2026-10-06_22-32-28.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2} | Pack_1/exp150_air_2026-10-07_01-58-19.csv |
| cadence_2x | Pack_1 | A | air | {'air': 14} | Pack_1/exp150_air_2026-10-07_03-32-01.csv |
| cadence_2x | Pack_1 | A | air | {'air': 12, 'analyte': 8} | Pack_1/exp150_air_2026-10-07_04-59-41.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1, 'analyte': 3, 'purge': 4} | Pack_1/exp150_air_2026-10-07_06-51-04.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 2, 'purge': 1} | Pack_1/exp150_air_2026-10-07_08-12-33.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 3} | Pack_1/exp150_air_2026-10-07_10-02-50.csv |
| cadence_2x | Pack_1 | A | air | {'air': 10} | Pack_1/exp150_air_2026-10-07_10-09-17.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2} | Pack_1/exp150_air_2026-10-07_10-42-20.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2, 'analyte': 4} | Pack_1/exp150_air_2026-10-07_10-45-35.csv |
| cadence_2x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-07_11-17-23.csv |
| cadence_2x | Pack_1 | A | air | {'air': 4} | Pack_1/exp150_air_2026-10-07_11-25-38.csv |
| cadence_2x | Pack_1 | A | air | {'purge': 2} | Pack_1/exp150_air_2026-10-07_12-04-07.csv |
| cadence_2x | Pack_1 | A | air | {'purge': 2} | Pack_1/exp150_air_2026-10-07_13-37-52.csv |
| cadence_2x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-07_15-43-17.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2, 'analyte': 1} | Pack_1/exp150_air_2026-10-07_15-48-33.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 1, 'purge': 20} | Pack_1/exp150_air_2026-10-07_16-23-12.csv |
| cadence_2x | Pack_1 | A | air | {'purge': 2} | Pack_1/exp150_air_2026-10-07_17-26-21.csv |
| cadence_2x | Pack_1 | A | air | {'air': 10, 'analyte': 1} | Pack_1/exp150_air_2026-10-07_17-29-39.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1, 'analyte': 2} | Pack_1/exp150_air_2026-10-07_18-02-03.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 21} | Pack_1/exp150_air_2026-10-07_19-04-03.csv |
| cadence_2x | Pack_1 | A | air | {'air': 18} | Pack_1/exp150_air_2026-10-07_19-40-11.csv |
| cadence_2x | Pack_1 | A | air | {'air': 24} | Pack_1/exp150_air_2026-10-07_21-06-23.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1} | Pack_1/exp150_air_2026-10-07_21-12-56.csv |
| cadence_2x | Pack_1 | A | air | {'air': 2, 'analyte': 16} | Pack_1/exp150_air_2026-10-07_21-21-51.csv |
| cadence_2x | Pack_1 | A | air | {'air': 23} | Pack_1/exp150_air_2026-10-07_21-36-46.csv |
| cadence_2x | Pack_1 | A | air | {'air': 3} | Pack_1/exp150_air_2026-10-07_21-53-42.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 1, 'purge': 19} | Pack_1/exp150_air_2026-10-07_23-11-47.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1, 'analyte': 10} | Pack_1/exp150_air_2026-10-08_01-56-45.csv |
| cadence_2x | Pack_1 | A | air | {'air': 8, 'analyte': 6, 'purge': 4} | Pack_1/exp150_air_2026-10-08_08-07-48.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 1, 'purge': 7} | Pack_1/exp150_air_2026-10-08_09-26-17.csv |
| cadence_2x | Pack_1 | A | air | {'air': 18} | Pack_1/exp150_air_2026-10-08_09-40-42.csv |
| cadence_2x | Pack_1 | A | air | {'purge': 7} | Pack_1/exp150_air_2026-10-08_10-59-31.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1} | Pack_1/exp150_air_2026-10-08_11-02-49.csv |
| cadence_2x | Pack_1 | A | air | {'air': 5, 'analyte': 7, 'purge': 8} | Pack_1/exp150_air_2026-10-08_12-09-48.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 2, 'purge': 1} | Pack_1/exp150_air_2026-10-08_13-31-42.csv |
| cadence_2x | Pack_1 | A | air | {'air': 13, 'analyte': 11, 'purge': 1} | Pack_1/exp150_air_2026-10-08_13-38-12.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 8, 'purge': 13} | Pack_1/exp150_air_2026-10-08_13-42-51.csv |
| cadence_2x | Pack_1 | A | air | {'air': 1} | Pack_1/exp150_air_2026-10-08_13-49-37.csv |
| cadence_2x | Pack_1 | A | air | {'air': 17} | Pack_1/exp150_air_2026-10-08_14-49-43.csv |
| cadence_2x | Pack_1 | A | air | {'analyte': 2, 'purge': 11} | Pack_1/exp150_air_2026-10-08_15-02-05.csv |
| cadence_2x | Pack_1 | A | air | {'air': 7, 'analyte': 12, 'purge': 5} | Pack_1/exp150_air_2026-10-08_16-44-26.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 3, 'purge': 2} | Pack_1/exp150_Analyte_1_2026-10-06_12-10-46.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 12, 'purge': 3} | Pack_1/exp150_Analyte_1_2026-10-06_12-28-35.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 20} | Pack_1/exp150_Analyte_1_2026-10-06_12-59-22.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 13, 'analyte': 9, 'purge': 4} | Pack_1/exp150_Analyte_1_2026-10-06_14-26-40.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 13} | Pack_1/exp150_Analyte_1_2026-10-06_17-27-02.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 6, 'analyte': 5, 'purge': 5} | Pack_1/exp150_Analyte_1_2026-10-06_18-23-40.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 6, 'purge': 9} | Pack_1/exp150_Analyte_1_2026-10-06_18-40-21.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 1} | Pack_1/exp150_Analyte_1_2026-10-06_19-51-43.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 6} | Pack_1/exp150_Analyte_1_2026-10-06_20-06-32.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 13} | Pack_1/exp150_Analyte_1_2026-10-06_22-03-40.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 12, 'analyte': 4} | Pack_1/exp150_Analyte_1_2026-10-07_01-22-58.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'purge': 2} | Pack_1/exp150_Analyte_1_2026-10-07_03-44-05.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 6} | Pack_1/exp150_Analyte_1_2026-10-07_04-36-09.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 18} | Pack_1/exp150_Analyte_1_2026-10-07_05-03-02.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 7, 'analyte': 14} | Pack_1/exp150_Analyte_1_2026-10-07_05-06-17.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 1} | Pack_1/exp150_Analyte_1_2026-10-07_08-09-18.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 9, 'purge': 4} | Pack_1/exp150_Analyte_1_2026-10-07_08-36-02.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 7, 'purge': 5} | Pack_1/exp150_Analyte_1_2026-10-07_09-10-53.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 19} | Pack_1/exp150_Analyte_1_2026-10-07_09-27-46.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 4, 'purge': 1} | Pack_1/exp150_Analyte_1_2026-10-07_09-31-02.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1} | Pack_1/exp150_Analyte_1_2026-10-07_09-46-00.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 6} | Pack_1/exp150_Analyte_1_2026-10-07_09-57-18.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 18} | Pack_1/exp150_Analyte_1_2026-10-07_10-57-24.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 4} | Pack_1/exp150_Analyte_1_2026-10-07_11-32-16.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 8} | Pack_1/exp150_Analyte_1_2026-10-07_11-37-04.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 18} | Pack_1/exp150_Analyte_1_2026-10-07_11-40-22.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'purge': 7} | Pack_1/exp150_Analyte_1_2026-10-07_12-15-35.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 1} | Pack_1/exp150_Analyte_1_2026-10-07_12-24-22.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 19} | Pack_1/exp150_Analyte_1_2026-10-07_12-42-32.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'purge': 12} | Pack_1/exp150_Analyte_1_2026-10-07_14-04-15.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 1, 'purge': 21} | Pack_1/exp150_Analyte_1_2026-10-07_14-56-48.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 2} | Pack_1/exp150_Analyte_1_2026-10-07_16-06-49.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 16} | Pack_1/exp150_Analyte_1_2026-10-07_16-15-53.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 2} | Pack_1/exp150_Analyte_1_2026-10-07_16-34-52.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'purge': 2} | Pack_1/exp150_Analyte_1_2026-10-07_17-41-28.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 4} | Pack_1/exp150_Analyte_1_2026-10-07_18-21-59.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1} | Pack_1/exp150_Analyte_1_2026-10-07_18-52-34.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 1, 'analyte': 1} | Pack_1/exp150_Analyte_1_2026-10-07_19-45-15.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'purge': 5} | Pack_1/exp150_Analyte_1_2026-10-07_20-26-48.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 19} | Pack_1/exp150_Analyte_1_2026-10-07_21-25-06.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 2, 'analyte': 15} | Pack_1/exp150_Analyte_1_2026-10-07_21-56-57.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 13} | Pack_1/exp150_Analyte_1_2026-10-07_22-23-11.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'air': 8} | Pack_1/exp150_Analyte_1_2026-10-08_00-22-03.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 3, 'purge': 19} | Pack_1/exp150_Analyte_1_2026-10-08_01-01-38.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 5, 'purge': 17} | Pack_1/exp150_Analyte_1_2026-10-08_01-10-30.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 1, 'purge': 6} | Pack_1/exp150_Analyte_1_2026-10-08_01-30-07.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 19, 'purge': 1} | Pack_1/exp150_Analyte_1_2026-10-08_01-42-20.csv |
| cadence_2x | Pack_1 | A | Analyte_1 | {'analyte': 2, 'purge': 17} | Pack_1/exp150_Analyte_1_2026-10-08_02-01-40.csv |
| cadence_2x | … | … | … | … | 580 more in JSON |
| cadence_3x | Pack_1 | B | air | {'purge': 1} | Pack_1/exp151_air_2026-10-07_19-40-11.csv |
| cadence_3x | UNMAPPED | UNMAPPED | UNMAPPED | {'analyte': 1} | Pack_1/exp151_Analyte_3_2026-10-09_09-45-09.csv |
| cadence_3x | Pack_4 | A | air | {'analyte': 1} | Pack_4/exp171_air_2026-10-20_07-08-25.csv |
| cadence_3x | Pack_4 | A | air | {'air': 2} | Pack_4/exp171_air_2026-10-21_10-14-26.csv |
| cadence_3x | Pack_4 | A | Analyte_1 | {'purge': 1} | Pack_4/exp171_Analyte_1_2026-10-19_19-30-10.csv |
| cadence_3x | Pack_4 | A | Analyte_1 | {'purge': 1} | Pack_4/exp171_Analyte_1_2026-10-19_21-11-11.csv |
| cadence_3x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-20_10-33-07.csv |
| cadence_3x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-21_08-48-10.csv |
| cadence_3x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-21_16-03-29.csv |
| cadence_3x | Pack_4 | A | Analyte_2 | {'purge': 1} | Pack_4/exp171_Analyte_2_2026-10-21_12-07-37.csv |
| cadence_3x | Pack_4 | A | Analyte_3 | {'air': 1} | Pack_4/exp171_Analyte_3_2026-10-21_19-47-35.csv |
| cadence_3x | Pack_4 | A | Analyte_3 | {'air': 1} | Pack_4/exp171_Analyte_3_2026-10-21_20-18-42.csv |
| cadence_3x | Pack_4 | A | Analyte_4 | {'analyte': 1} | Pack_4/exp171_Analyte_4_2026-10-20_18-02-04.csv |
| cadence_3x | Pack_4 | A | Analyte_5 | {'purge': 1} | Pack_4/exp171_Analyte_5_2026-10-20_06-20-11.csv |
| cadence_3x | Pack_4 | A | Analyte_5 | {'air': 1} | Pack_4/exp171_Analyte_5_2026-10-20_11-48-41.csv |
| cadence_3x | Pack_4 | A | Analyte_5 | {'purge': 1} | Pack_4/exp171_Analyte_5_2026-10-21_13-19-59.csv |
| cadence_3x | Pack_4 | A | Analyte_6 | {'purge': 1} | Pack_4/exp171_Analyte_6_2026-10-20_09-53-18.csv |
| cadence_3x | Pack_4 | A | Analyte_6 | {'analyte': 1} | Pack_4/exp171_Analyte_6_2026-10-20_22-55-44.csv |
| cadence_3x | Pack_4 | A | Analyte_6 | {'analyte': 1} | Pack_4/exp171_Analyte_6_2026-10-21_14-48-17.csv |
| cadence_3x | Pack_4 | A | Analyte_6 | {'air': 3, 'analyte': 3} | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| cadence_3x | Pack_4 | A | Analyte_6 | {'air': 1} | Pack_4/exp171_Analyte_6_2026-10-21_17-02-43.csv |
| cadence_3x | Pack_4 | B | air | {'purge': 1} | Pack_4/exp172_air_2026-10-21_11-28-53.csv |
| cadence_3x | Pack_4 | B | air | {'purge': 1} | Pack_4/exp172_air_2026-10-21_19-41-56.csv |
| cadence_3x | Pack_4 | B | Analyte_6 | {'purge': 1} | Pack_4/exp172_Analyte_6_2026-10-21_11-33-03.csv |
| cadence_4x | Pack_4 | A | air | {'analyte': 1} | Pack_4/exp171_air_2026-10-20_07-08-25.csv |
| cadence_4x | Pack_4 | A | air | {'air': 1} | Pack_4/exp171_air_2026-10-21_10-14-26.csv |
| cadence_4x | Pack_4 | A | Analyte_1 | {'purge': 1} | Pack_4/exp171_Analyte_1_2026-10-19_21-11-11.csv |
| cadence_4x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-20_10-33-07.csv |
| cadence_4x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-21_08-48-10.csv |
| cadence_4x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-21_16-03-29.csv |
| cadence_4x | Pack_4 | A | Analyte_2 | {'purge': 1} | Pack_4/exp171_Analyte_2_2026-10-21_12-07-37.csv |
| cadence_4x | Pack_4 | A | Analyte_3 | {'air': 1} | Pack_4/exp171_Analyte_3_2026-10-21_19-47-35.csv |
| cadence_4x | Pack_4 | A | Analyte_3 | {'air': 1} | Pack_4/exp171_Analyte_3_2026-10-21_20-18-42.csv |
| cadence_4x | Pack_4 | A | Analyte_4 | {'analyte': 1} | Pack_4/exp171_Analyte_4_2026-10-20_18-02-04.csv |
| cadence_4x | Pack_4 | A | Analyte_5 | {'purge': 1} | Pack_4/exp171_Analyte_5_2026-10-20_06-20-11.csv |
| cadence_4x | Pack_4 | A | Analyte_5 | {'air': 1} | Pack_4/exp171_Analyte_5_2026-10-20_11-48-41.csv |
| cadence_4x | Pack_4 | A | Analyte_5 | {'purge': 1} | Pack_4/exp171_Analyte_5_2026-10-21_13-19-59.csv |
| cadence_4x | Pack_4 | A | Analyte_6 | {'air': 2, 'analyte': 3} | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| cadence_4x | Pack_4 | B | air | {'purge': 1} | Pack_4/exp172_air_2026-10-21_11-28-53.csv |
| cadence_4x | Pack_4 | B | Analyte_6 | {'purge': 1} | Pack_4/exp172_Analyte_6_2026-10-21_11-33-03.csv |
| cadence_5x | Pack_4 | A | air | {'analyte': 1} | Pack_4/exp171_air_2026-10-20_07-08-25.csv |
| cadence_5x | Pack_4 | A | air | {'air': 1} | Pack_4/exp171_air_2026-10-21_10-14-26.csv |
| cadence_5x | Pack_4 | A | Analyte_1 | {'purge': 1} | Pack_4/exp171_Analyte_1_2026-10-19_21-11-11.csv |
| cadence_5x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-20_10-33-07.csv |
| cadence_5x | Pack_4 | A | Analyte_1 | {'air': 1} | Pack_4/exp171_Analyte_1_2026-10-21_16-03-29.csv |
| cadence_5x | Pack_4 | A | Analyte_2 | {'purge': 1} | Pack_4/exp171_Analyte_2_2026-10-21_12-07-37.csv |
| cadence_5x | Pack_4 | A | Analyte_3 | {'air': 1} | Pack_4/exp171_Analyte_3_2026-10-21_19-47-35.csv |
| cadence_5x | Pack_4 | A | Analyte_3 | {'air': 1} | Pack_4/exp171_Analyte_3_2026-10-21_20-18-42.csv |
| cadence_5x | Pack_4 | A | Analyte_5 | {'purge': 1} | Pack_4/exp171_Analyte_5_2026-10-20_06-20-11.csv |
| cadence_5x | Pack_4 | A | Analyte_5 | {'air': 1} | Pack_4/exp171_Analyte_5_2026-10-20_11-48-41.csv |
| cadence_5x | Pack_4 | A | Analyte_5 | {'purge': 1} | Pack_4/exp171_Analyte_5_2026-10-21_13-19-59.csv |
| cadence_5x | Pack_4 | A | Analyte_6 | {'air': 2, 'analyte': 3} | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |
| cadence_5x | Pack_4 | B | Analyte_6 | {'purge': 1} | Pack_4/exp172_Analyte_6_2026-10-21_11-33-03.csv |
| cadence_10x | Pack_4 | A | Analyte_6 | {'air': 2, 'analyte': 3} | Pack_4/exp171_Analyte_6_2026-10-21_15-52-39.csv |

## Interpretation guardrails

- A paired manifest record is ready only when both sensor A and sensor B files are feature_ready.
- Newly lost means baseline-ready before the cutoff and not feature_ready under the candidate policy.
- A file that was already not ready in the no-cutoff baseline is not counted as lost due to the policy.
- Policy thresholds are diagnostic candidates scaled from the observed Pack-specific median cadence; none is adopted by production code.
- The report contains paths and status counts, not raw sensor values; no feature cache or model is created.
