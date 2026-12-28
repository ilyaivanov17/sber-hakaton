# W0084 — unified cross-platform CI/test report

**Date:** 2026-12-28  
**Status:** implementation added; CI validation pending.

## Objective

Produce a single machine-readable and human-readable test summary for the Ubuntu and Windows matrix. Preserve per-platform evidence rather than treating one platform's result as representative of both.

## Implementation

- scripts/summarize_test_results.py parses pytest JUnit XML using only the Python standard library.
- The report records platform status, test/pass/failure/error/skip counts, cumulative testcase duration, report filename, and artifact name.
- Missing and malformed reports are explicitly MISSING / INVALID; empty suites are EMPTY. None can be interpreted as a pass.
- The summary emits JSON (cross_platform_test_summary_v1) and Markdown.
- The CI workflow writes one JUnit XML file per matrix platform, uploads each as junit-<platform>, downloads both reports in an aggregation job, and uploads a unified summary artifact.
- The aggregator runs even when the matrix test job fails, so available failure evidence is retained.

## Validation

Seven synthetic tests cover two-platform aggregation, skipped tests, failure handling, missing reports, invalid XML, empty suites, duplicate platform names, and Markdown artifact inventory.

## Boundaries

- The summarizer does not run tests, call GitHub APIs, access secrets, or infer missing reports as success.
- JUnit reports are the source of test counts; the script does not estimate test totals from console output.
- The aggregate job's status is non-pass when any platform report is missing, invalid, empty, or contains failures/errors.
- No sensor data, model, cache, Target input, or experiment is accessed.
- W0036 and W0045 remain OPEN; no Q40/Phase-Residual work is authorized by this iteration.
