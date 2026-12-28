## W0084 — unified cross-platform CI/test report

- Added scripts/summarize_test_results.py (stdlib-only JUnit XML to JSON + Markdown).
- CI now saves separate Ubuntu/Windows JUnit XML artifacts and runs an aggregation job to publish a unified report artifact.
- Seven synthetic tests cover aggregate counts, skipped/failing tests, missing/invalid/empty reports, duplicate platform names and Markdown inventory.
- W0082 and W0083 are confirmed PASS on Ubuntu and Windows in CI run 52293625401 (commit 525e8af).
- W0084 CI is pending; poll its workflow run before marking complete.
- W0081 provenance now includes cross-team answers: explicit run key, both directions in each Pack, and recommendation against cross-Pack synchronized-pair chip-difference matrices. This does not override W0075 one-Pack official evaluation boundary.
- No real data/cache/training/inference/calibration/evaluation. W0036/W0045 remain OPEN.
