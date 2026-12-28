## W0086 — static calibration and feature provenance audit (28.12.2026)

- Added scripts/audit_calibration_provenance.py: read-only AST/source audit across seven modules.
- Checks label-free TargetTestBatch, calibration/evaluation ID separation, no evaluation inputs to sparse few-shot fit, explicit uncalibrated probability status, ensemble roster/status alignment and checkpoint/calibration-roster/fit-provenance binding of few-shot release artifacts.
- Reports known governance gaps as WARNING: no Q40_POLICY_VALIDATED provenance object and cross-Pack research helpers must stay outside the official one-Pack evaluation adapter.
- Added eight synthetic regression tests, including fail-closed checks for label leakage, evaluation inputs, missing probability status, missing ensemble alignment, missing artifact provenance and missing source files.
- W0085 CI run 52295509577: Ubuntu PASS, Windows PASS, aggregate PASS.
- W0086 CI run 52296546808: Ubuntu, Windows and aggregate report PASS. No real data/cache/training/inference/calibration/evaluation. W0036/W0045 remain OPEN.

## W0087 — organizer answers and one-Pack contract (28.12.2026)

- Consolidated the full 25.12.2026 common organizer answers, including repeated/previously recorded clarifications.
- Recorded: same-Pack calibration files excluded from BA (14/100 means 86 scored in the example); calibration composition mostly air + 1–2 analytes; both directions; explicit mode key; no cross-Pack pair matrix in official Pack-k evaluation; separate small-pair cross-Pack bonus; optional R3–R12; environment columns allowed; no time-based drift correction; arbitrary preprocessing filtering allowed; temperature range is team choice with Pipeline 168–395 °C reference.
- Added `submission_contract.py` and ten synthetic tests for explicit mode key, Pack roster identity, both directions, calibration/evaluation partition and official cross-Pack rejection.
- Exact launch-key schema and numeric bonus pair cap remain unspecified. W0036/W0045 remain OPEN; no real-data execution.
