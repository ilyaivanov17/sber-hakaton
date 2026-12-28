# W0083 — file-level error and reliability taxonomy

**Date:** 2026-12-28  
**Status:** implementation added; CI pending.

## Organizer Q&A provenance update

Two additional answers supplied on 28.12.2026 are from the cross-team 25.12.2026 Q&A table, not questions asked by our team. They are retained as shared calibration guidance only:

- For labeled Sensor-2 calibration, **air plus two analytes is the stated upper-bound option**.
- Calibration measurements are excluded from BA. A set of 14 examples dominated by air and containing a couple of examples from one or two analytes was described as acceptable; using two examples of every analyte was discouraged.

These statements do not change the project's own official evaluation contract in W0075. They are not authorization to use other Packs, to exceed the one-Pack evaluation input, or to assume a fixed calibration quota for our submission. Do not copy the other team's numerical score observations into our results.

## Diagnostic model

The raw CSV audit now attaches stable diagnostic codes, severity, and an advisory disposition to each readable or rejected file.

| Code | Severity | Disposition | Meaning |
|---|---|---|---|
| FILE_NOT_FOUND | error | reject_file | Input absent |
| EMPTY_OR_NO_HEADER | error | reject_file | No CSV header |
| ENCODING_ERROR | error | reject_file | Declared encoding cannot decode bytes |
| MALFORMED_CSV | error | reject_file | CSV quoting/record syntax failure |
| INVALID_HEADER | error | reject_file | Empty/duplicate/invalid header |
| MISSING_REQUIRED_COLUMNS | error | reject_file | Timestamp/UserLabel missing |
| TEMPERATURE_SOURCE_MISSING | error | reject_file | No complete supported temperature source |
| ROW_WIDTH_MISMATCH | warning | flag_file_unreliable | Malformed-width records exist |
| INVALID_TIMESTAMP | warning | flag_file_unreliable | Timestamp unavailable or invalid |
| NON_MONOTONIC_TIMESTAMP | warning | feature_stage_review | Timestamp order regresses |
| ADJACENT_DUPLICATE_TIMESTAMP | warning | feature_stage_review | Neighboring timestamps repeat |
| ADC_CENSORED_CHANNEL_VALUES | warning | mask_channel_values | Censored MOX readings invalid at channel level |

Unknown failures map to UNCLASSIFIED_READ_ERROR/manual_review. The classifier fails closed rather than inventing a repair.

## Important boundaries

- ADC censoring does not reject the entire file, temperature region, or independent BME channel.
- A reliability flag is not an instruction to silently drop a file.
- No row repair, timestamp sorting, interpolation, channel imputation, file filtering, or model-side behavior is performed.
- Incomplete V-cycle detection and minimum feature support remain feature-stage checks; the raw CSV audit does not claim to detect them.
- Service-zone and Q40 eligibility remain separate, guarded gates; this taxonomy does not validate or bypass W0036/W0045.

## Usage

```bash
python scripts/audit_raw_csv_quality.py --data-root <RAW_ROOT> --output <NEW_REPORT.json>
```

The JSON schema is now version 2 and includes per-file diagnostics plus aggregate diagnostic_counts.
