#!/usr/bin/env python
"""Run the smallest appropriate MOX test tier.

Examples (from repository root):
  py scripts/run_test_tiers.py --tier fast
  py scripts/run_test_tiers.py --tier preprocessing
  py scripts/run_test_tiers.py --tier full --json-report reports/test_runs/full.json

This runner executes tests only. It never starts data audits, training or inference.
"""
from __future__ import annotations

import argparse
import compileall
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests" / "torch_native"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAST_MODULES = (
    "test_exp026_pack_local_same_sensor_control",
    "test_exp025_pack_local_cross_sensor",
    "test_paired_vcycle",
    "test_pt005_source_cache",
    "test_pt005_cache_reader",
    "test_feature_pipeline",
    "test_phase_segmentation",
    "test_m22_pack_class_balanced_loss",
    "test_dependency_policy",
)

PREPROCESSING_MODULES = FAST_MODULES + (
    "test_csv_reader",
    "test_filtering",
    "test_normalization",
    "test_interpolation",
    "test_preprocessing",
    "test_mask_aware_pipeline",
    "test_row_normalization",
    "test_timestamp_group_normalization",
    "test_feature_eligibility_and_gap",
    "test_feature_ready_gap_policies",
    "test_phase_order_contract",
    "test_phase_timestamp_gap_audit",
    "test_duplicate_timestamp_conflict_audit",
    "test_sensor_level_eligibility",
)

def build_suite(tier: str) -> unittest.TestSuite:
    loader = unittest.defaultTestLoader
    if tier == "full":
        return loader.discover(
            start_dir=str(TESTS),
            pattern="test_*.py",
            top_level_dir=str(TESTS),
        )
    modules = FAST_MODULES if tier == "fast" else PREPROCESSING_MODULES
    suite = unittest.TestSuite()
    for module in modules:
        # tests/ is not an importable package in this repository. Discover
        # each focused file from the tests/torch_native top-level directory.
        focused = loader.discover(
            start_dir=str(TESTS),
            pattern=f"{module}.py",
            top_level_dir=str(TESTS),
        )
        suite.addTests(focused)
    return suite

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        choices=("fast", "preprocessing", "full"),
        default="fast",
        help="fast: directly affected modules; preprocessing: wider preprocessing regression; full: all torch_native tests",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="skip compileall of src/torch_native before unit tests",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        help="optional path for a small test-run summary JSON",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    if not args.no_compile:
        print("=== compileall: src/torch_native ===", flush=True)
        if not compileall.compile_dir(str(ROOT / "src" / "torch_native"), quiet=1):
            print("compileall failed", file=sys.stderr)
            return 2

    suite = build_suite(args.tier)
    expected = suite.countTestCases()
    print(f"=== tier={args.tier}; collected_tests={expected} ===", flush=True)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    elapsed = time.perf_counter() - started
    passed = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
    print(
        f"=== SUMMARY: tier={args.tier}; tests={result.testsRun}; passed={passed}; "
        f"failed={len(result.failures)}; errors={len(result.errors)}; "
        f"skipped={len(result.skipped)}; elapsed_s={elapsed:.3f} ===",
        flush=True,
    )

    if args.json_report is not None:
        report = {
            "tier": args.tier,
            "python": sys.version,
            "tests_collected": expected,
            "tests_run": result.testsRun,
            "passed": passed,
            "failed": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "elapsed_s": round(elapsed, 3),
            "success": result.wasSuccessful(),
        }
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if result.wasSuccessful() else 1

if __name__ == "__main__":
    raise SystemExit(main())
