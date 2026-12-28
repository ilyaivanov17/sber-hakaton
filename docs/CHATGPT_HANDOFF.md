## W0085 — read-only synthetic feature diagnostics

- Added src/torch_native/feature_diagnostics.py with diagnose_feature_sample and feature_diagnostics_v1 JSON serialization.
- Reports structural issues, per-channel support and descriptive stats; no-support/low-support/constant are warnings, mask/sentinel/finiteness violations are invalid.
- Nine synthetic tests added; no input mutation.
- W0084 CI run 52294581677: Ubuntu PASS, Windows PASS, aggregation PASS; platform and unified artifacts uploaded.
- W0085 CI pending; do not mark complete until both platforms finish.
- No real data/cache/training/inference/calibration/evaluation. W0036/W0045 remain OPEN.
