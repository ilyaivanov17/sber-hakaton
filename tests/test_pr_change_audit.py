from __future__ import annotations
import unittest
from scripts.audit_pr_changes import classify_paths, coverage_gaps, matches_any, public_module_functions

class PullRequestChangeAuditTests(unittest.TestCase):
    def test_protected_modules_and_data_paths_are_detected(self):
        result = classify_paths(["src/torch_native/feature_pipeline.py", "data/Pack1/file.csv", "docs/notes.md"])
        self.assertEqual(result["protected_changes"], ["data/Pack1/file.csv", "src/torch_native/feature_pipeline.py"])

    def test_dependency_changes_are_separate_from_protected_changes(self):
        result = classify_paths(["requirements-ci.txt", "pyproject.toml"])
        self.assertEqual(result["protected_changes"], [])
        self.assertEqual(result["dependency_changes"], ["pyproject.toml", "requirements-ci.txt"])

    def test_public_functions_and_class_methods_are_detected(self):
        source = """
def public_api(x):
    def local_helper():
        pass
    return x
def _private():
    pass
class Model:
    def predict(self):
        pass
    def _internal(self):
        pass
"""
        self.assertEqual(public_module_functions(source), {"public_api", "predict"})

    def test_invalid_python_produces_no_inferred_api(self):
        self.assertEqual(public_module_functions("def broken("), set())

    def test_coverage_reports_missing_test_and_doc_references(self):
        result = coverage_gaps({"fit_head", "predict"}, "def test_fit_head(): pass", "API: fit_head")
        self.assertEqual(result["functions_without_test_reference"], ["predict"])
        self.assertEqual(result["functions_without_doc_reference"], ["predict"])

    def test_coverage_is_clean_when_names_are_referenced(self):
        result = coverage_gaps({"fit_head"}, "test_fit_head", "fit_head API")
        self.assertEqual(result["functions_without_test_reference"], [])
        self.assertEqual(result["functions_without_doc_reference"], [])

    def test_pattern_matching_is_path_based(self):
        self.assertTrue(matches_any("cache/run/file.json", ("cache/**",)))
        self.assertFalse(matches_any("docs/cache_policy.md", ("cache/**",)))

if __name__ == "__main__":
    unittest.main()
