from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.summarize_test_results import render_markdown, summarize_reports


class TestSummarizeTestResults(unittest.TestCase):
    def _write(self, root: Path, name: str, content: str) -> Path:
        path = root / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_aggregates_two_platforms_and_skips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ubuntu = self._write(root, "ubuntu.xml",
                '<testsuites><testsuite><testcase name="a" time="0.2"/>'
                '<testcase name="b"><skipped/></testcase></testsuite></testsuites>')
            windows = self._write(root, "windows.xml",
                '<testsuites><testsuite><testcase name="c" time="0.3"/>'
                '<testcase name="d"><skipped/></testcase></testsuite></testsuites>')
            report = summarize_reports([
                ("ubuntu-latest", str(ubuntu)), ("windows-latest", str(windows))])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["totals"]["tests"], 4)
        self.assertEqual(report["totals"]["passed"], 2)
        self.assertEqual(report["totals"]["skipped"], 2)
        self.assertEqual(report["totals"]["duration_seconds"], 0.5)

    def test_failure_is_not_reported_as_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(Path(directory), "failed.xml",
                '<testsuite><testcase name="bad"><failure message="no"/></testcase></testsuite>')
            report = summarize_reports([("ubuntu", str(path))])
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["platforms"][0]["failures"], 1)

    def test_missing_platform_report_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.xml"
            report = summarize_reports([("windows", str(path))])
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(report["platforms"][0]["status"], "MISSING")

    def test_invalid_xml_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(Path(directory), "invalid.xml", "<testsuite>")
            report = summarize_reports([("ubuntu", str(path))])
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(report["platforms"][0]["status"], "INVALID")

    def test_empty_suite_is_not_a_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(Path(directory), "empty.xml", "<testsuite/>")
            report = summarize_reports([("ubuntu", str(path))])
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["platforms"][0]["status"], "EMPTY")

    def test_duplicate_platform_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unused.xml"
            with self.assertRaises(ValueError):
                summarize_reports([("ubuntu", str(path)), ("ubuntu", str(path))])

    def test_markdown_contains_platform_and_artifact_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(Path(directory), "ubuntu.xml",
                '<testsuite><testcase name="ok"/></testsuite>')
            markdown = render_markdown(summarize_reports([("ubuntu", str(path))]))
        self.assertIn("junit-ubuntu", markdown)
        self.assertIn("| ubuntu | PASS |", markdown)


if __name__ == "__main__":
    unittest.main()
