## W0086 — static calibration and feature provenance audit (28.12.2026)

- Added scripts/audit_calibration_provenance.py: read-only AST/source audit across seven modules.
- Checks label-free TargetTestBatch, calibration/evaluation ID separation, no evaluation inputs to sparse few-shot fit, explicit uncalibrated probability status, ensemble roster/status alignment and checkpoint/calibration-roster/fit-provenance binding of few-shot release artifacts.
- Reports known governance gaps as WARNING: no Q40_POLICY_VALIDATED provenance object and cross-Pack research helpers must stay outside the official one-Pack evaluation adapter.
- Added eight synthetic regression tests, including fail-closed checks for label leakage, evaluation inputs, missing probability status, missing ensemble alignment, missing artifact provenance and missing source files.
- W0085 CI run 52295509577: Ubuntu PASS, Windows PASS, aggregate PASS.
- W0086 CI pending. No real data/cache/training/inference/calibration/evaluation. W0036/W0045 remain OPEN.
