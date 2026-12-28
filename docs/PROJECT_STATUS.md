## W0083 — file-level error and reliability taxonomy

Stable diagnostics are integrated into the read-only raw CSV audit. JSON report schema v2 includes per-file codes/severity/advisory disposition and aggregate counts. Seven synthetic tests added. ADC-censored readings are channel-level invalids, not automatic whole-file rejection. Unknown failures route to manual review. CI run 52293625401: Ubuntu PASS, Windows PASS. No real data/model operations; W0036/W0045 remain OPEN.

## W0084 — unified cross-platform CI/test report

Added a standard-library JUnit XML summarizer that produces JSON and Markdown with per-platform status, test/pass/failure/error/skip counts, duration, and artifact references. CI now uploads separate Ubuntu/Windows JUnit artifacts and creates a unified report artifact in an aggregation job. Seven synthetic tests added. Workflow validation pending. No real data/model operations; W0036/W0045 remain OPEN.
