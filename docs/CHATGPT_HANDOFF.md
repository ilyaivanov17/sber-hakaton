## W0083 — file-level error and reliability taxonomy

- Added scripts/file_error_taxonomy.py; integrated into scripts/audit_raw_csv_quality.py.
- Report schema v2 includes per-file diagnostics and aggregate diagnostic_counts.
- Seven synthetic tests: missing file, encoding, temperature source, unknown error, ADC channel masking, timestamp flags, serialization.
- ADC censoring is channel-level; no automatic file/temperature-region rejection.
- Added docs/W0083_FILE_ERROR_RELIABILITY_TAXONOMY_2026-12-28.md.
- Added cross-team Q&A calibration answers to W0081 provenance: air + two analytes upper-bound; selected calibration examples excluded from BA. Not our own question/authorization; W0075 remains controlling.
- CI pending. No real data/cache/training/inference/evaluation. W0036/W0045 remain OPEN.
