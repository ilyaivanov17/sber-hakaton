# W0076 — read-only process quality automation

**Date:** 2026-12-28  
**Scope:** additive diagnostics only; no changes to production preprocessing, cache building, training, inference, or evaluation.

## Delivered in this increment

- `scripts/audit_raw_csv_quality.py`: streaming, standard-library-only CSV audit.
- `tests/test_readonly_csv_quality_audit.py`: synthetic regression tests.
- JSON report records file SHA-256, row counts, malformed records, invalid timestamps, non-monotonic transitions, adjacent duplicate timestamp transitions, numeric missing/invalid/finite counts and ranges, detected MOX R1–R17 channels, BME-prefixed channels, and ADC-censored counts.
- Source CSV is opened read-only. Report contains aggregate diagnostics and relative paths, not raw row payloads. Existing report paths are never overwritten.
- The ADC cap defaults to 10,400,000 ohm and is exposed as an explicit CLI parameter and recorded in the report.

## Run

```powershell
python scripts/audit_raw_csv_quality.py --data-root <CSV_ROOT> --output <REPORT_DIR>/raw_quality.json
```

The report destination must be outside the scanned data root and must not already exist. The tool scans the selected files fully, one file at a time; it does not retain complete rows in memory.

## Interpretation and boundaries

- Exit code 0: all discovered files were audited and no malformed row was found.
- Exit code 1: at least one file was rejected or a malformed row was found; inspect the JSON report.
- Exit code 2: invocation or top-level audit failure.
- Timestamp duplicate detection is adjacent-row only. Non-adjacent duplicates remain the responsibility of the existing dedicated global duplicate audit.
- ADC censoring is counted only for columns named R1–R17. Other channels are not reinterpreted.
- Temperature statistics are descriptive only. No V-sweep extrema, service-zone mask, Q40 eligibility, interpolation, repair, row deletion, or feature generation is performed.
- BME channels are discovered by a case-insensitive `BME` prefix; this is inventory, not semantic validation.
- A clean report does not certify Pack completeness, Q40, feature eligibility, official evaluation compliance, or training readiness.

## Safety and verification

- Synthetic tests only; no real Pack was read.
- No cache, model, experiment, prediction, or metric was generated.
- Existing preprocessing and training APIs are untouched.
- W0036/W0045 remain OPEN and unchanged.
- This tool is intentionally standalone; adoption into any production preprocessing path requires a separate reviewed change.
