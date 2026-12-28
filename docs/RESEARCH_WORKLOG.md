## W0083 — file-level error and reliability taxonomy (28.12.2026)

- Added scripts/file_error_taxonomy.py with stable diagnostic codes, severity, advisory disposition and fail-closed unknown-error handling.
- Integrated per-file diagnostic lists and aggregate diagnostic_counts into scripts/audit_raw_csv_quality.py; report schema advanced to v2.
- ADC-censored MOX values are explicitly channel-level invalids (mask_channel_values), not whole-file or temperature-region rejection. Independent channels remain independent.
- Added seven synthetic tests. No real Pack/cache/Target, model, training, inference, calibration, evaluation or metrics used. W0036/W0045 remain OPEN.
- Organizer Q&A provenance: added two answers from other teams (air + two analytes as upper-bound labeled calibration option; selected calibration examples excluded from BA). They are shared context only, not project-specific authorization or a fixed quota. W0075 remains controlling for our official one-Pack path.
