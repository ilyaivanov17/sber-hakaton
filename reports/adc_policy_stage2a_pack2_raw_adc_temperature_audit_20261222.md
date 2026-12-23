# Pack_2 raw ADC and temperature audit

- Created: 2026-12-22T18:41:12.971231+00:00
- Git branch / HEAD: exp014-domain-shift / 45a76d2712d475ab8249d7e0d8b1f876c7c4efe9
- ADC policy: `clip`
- ADC bounds: `1.0`–`10400000.0` ohm
- Eligible pairs: **415**
- Raw CSV files processed: **830**
- Cache preprocessing version: `pt004_adc_policy_controlled_v1:9c74e339a4f671c0`

## Temperature source

| Sensor | Temperature source counts | Numeric temperature values | Per-file mean temperature |
|---|---|---:|---:|
| A | `{"mean_chip_t0_t1": 415}` | 761391 | 278.5802 °C median |
| B | `{"mean_chip_t0_t1": 415}` | 761287 | 281.5806 °C median |

### A/B temperature comparison at matched timestamps

- Matched timestamp values: 22537
- Pairs with at least one matched timestamp: 117
- Signed mean A−B: -3.6665 °C
- Absolute mean A−B: 8.5309 °C
- Absolute p90 A−B: 22.7350 °C

## ADC status summary for all files

| Sensor | Channel | Numeric groups | Valid | Missing | Invalid | Below min | Above max | Above max rate | Valid R median (ohm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | R1 | 761391 | 576833 | 183585 | 0 | 0 | 973 | 0.128% | 1655567.00 |
| A | R2 | 761391 | 595515 | 155558 | 0 | 0 | 10318 | 1.355% | 1399621.00 |
| B | R1 | 761287 | 596285 | 95544 | 0 | 0 | 69458 | 9.124% | 1170806.00 |
| B | R2 | 761287 | 588085 | 89144 | 0 | 0 | 84058 | 11.042% | 1313949.00 |

## Other channels

All 17 channels are included in `raw_channel_summary.csv` and `audit_summary.json`. The detailed file-level report includes status counts and medians per channel.

## R1/R2 by class and phase

The full breakdown is in `raw_phase_channel_summary.csv`. Each row represents one sensor × class × phase × channel combination.

## Reproducibility and interpretation

- `raw_file_summary.csv`: one row per raw file.
- `raw_channel_summary.csv`: one row per raw file and channel.
- `raw_pair_summary.csv`: one row per synchronized A/B pair.
- `raw_phase_channel_summary.csv`: R1/R2 by class and internal phase.
- `audit_summary.json`: aggregate evidence and run metadata.

This report is descriptive. It does not establish the physical cause of domain shift, change ADC policy, refit a model, use target data for training, or alter production caches.
