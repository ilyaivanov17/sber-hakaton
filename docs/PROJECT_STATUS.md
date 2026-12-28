## W0085 — read-only synthetic feature diagnostics

W0085 passed CI run 52295509577: Ubuntu tests PASS, Windows tests PASS, and cross-platform aggregation PASS. Ten synthetic test cases cover feature/mask shape and dtype, finite values, support statistics, shared/per-channel mask consistency, masked sentinels, serialization and input immutability.

## W0086 — static calibration and feature provenance audit

Added scripts/audit_calibration_provenance.py and eight synthetic regression tests. The audit checks label-free Target batches, calibration/evaluation roster separation, few-shot fit API separation, explicit probability calibration status, ensemble roster/status alignment and few-shot artifact provenance. It intentionally reports WARNING for unresolved Q40 policy provenance and the need to keep cross-Pack research helpers outside the official one-Pack path. CI pending. W0036/W0045 remain OPEN.
