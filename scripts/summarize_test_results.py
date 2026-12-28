#!/usr/bin/env python3
"""Summarize platform-specific pytest JUnit XML reports into JSON and Markdown."""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _junit_counts(root: ET.Element) -> dict[str, Any]:
    cases = list(root.iter("testcase"))
    failures = sum(len(case.findall("failure")) for case in cases)
    errors = sum(len(case.findall("error")) for case in cases)
    skipped = sum(len(case.findall("skipped")) for case in cases)
    duration = 0.0
    for case in cases:
        try:
            duration += float(case.attrib.get("time", "0") or 0)
        except ValueError:
            pass
    tests = len(cases)
    return {
        "tests": tests,
        "passed": max(0, tests - failures - errors - skipped),
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "duration_seconds": round(duration, 3),
    }


def summarize_reports(inputs: list[tuple[str, str]]) -> dict[str, Any]:
    platforms: list[dict[str, Any]] = []
    seen: set[str] = set()
    for platform, raw_path in inputs:
        if not platform or platform in seen:
            raise ValueError("Platform name is empty or duplicated: {!r}".format(platform))
        seen.add(platform)
        path = Path(raw_path)
        entry: dict[str, Any] = {
            "platform": platform,
            "report_file": path.name,
            "artifact_name": "junit-" + platform,
        }
        if not path.is_file():
            entry.update(status="MISSING", tests=0, passed=0, failures=0,
                         errors=0, skipped=0, duration_seconds=0.0)
        else:
            try:
                root = ET.parse(path).getroot()
            except (ET.ParseError, OSError) as exc:
                entry.update(status="INVALID", tests=0, passed=0, failures=0,
                             errors=0, skipped=0, duration_seconds=0.0,
                             diagnostic=str(exc))
            else:
                counts = _junit_counts(root)
                entry.update(counts)
                if counts["tests"] == 0:
                    entry["status"] = "EMPTY"
                elif counts["failures"] or counts["errors"]:
                    entry["status"] = "FAIL"
                else:
                    entry["status"] = "PASS"
        platforms.append(entry)

    total_keys = ("tests", "passed", "failures", "errors", "skipped")
    totals = {key: sum(item[key] for item in platforms) for key in total_keys}
    totals["duration_seconds"] = round(
        sum(item["duration_seconds"] for item in platforms), 3
    )
    statuses = {item["status"] for item in platforms}
    if platforms and statuses == {"PASS"}:
        overall = "PASS"
    elif statuses & {"FAIL", "INVALID", "EMPTY"}:
        overall = "FAIL"
    else:
        overall = "INCOMPLETE"
    return {
        "schema": "cross_platform_test_summary_v1",
        "status": overall,
        "platforms": platforms,
        "totals": totals,
        "scope": "JUnit XML aggregation only; no tests are executed by this summarizer",
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Cross-platform test summary",
        "",
        "**Overall status:** " + report["status"],
        "",
        "| Platform | Status | Tests | Passed | Failures | Errors | Skipped | Duration (s) | Artifact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["platforms"]:
        lines.append(
            "| {platform} | {status} | {tests} | {passed} | {failures} | {errors} | "
            "{skipped} | {duration:.3f} | {artifact} |".format(
                platform=item["platform"], status=item["status"], tests=item["tests"],
                passed=item["passed"], failures=item["failures"], errors=item["errors"],
                skipped=item["skipped"], duration=item["duration_seconds"],
                artifact=item["artifact_name"],
            )
        )
    totals = report["totals"]
    lines.extend([
        "",
        "**Total:** {tests} tests; {passed} passed; {failures} failures; {errors} errors; "
        "{skipped} skipped; {duration:.3f} s.".format(
            tests=totals["tests"], passed=totals["passed"], failures=totals["failures"],
            errors=totals["errors"], skipped=totals["skipped"],
            duration=totals["duration_seconds"],
        ),
        "",
        report["scope"],
        "",
    ])
    return "\n".join(lines)


def _write_new(path: str | None, content: str) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as stream:
        stream.write(content)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, metavar="PLATFORM=PATH")
    parser.add_argument("--json-out")
    parser.add_argument("--markdown-out")
    args = parser.parse_args()
    try:
        inputs: list[tuple[str, str]] = []
        for value in args.input:
            if "=" not in value:
                raise ValueError("Invalid --input {!r}; expected PLATFORM=PATH".format(value))
            inputs.append(tuple(value.split("=", 1)))  # type: ignore[arg-type]
        report = summarize_reports(inputs)
        _write_new(args.json_out, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        _write_new(args.markdown_out, render_markdown(report))
        print(render_markdown(report), end="")
        return 0 if report["status"] == "PASS" else 1
    except (OSError, ValueError) as exc:
        print("TEST RESULT SUMMARY FAILED: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
