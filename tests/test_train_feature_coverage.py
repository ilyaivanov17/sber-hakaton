import unittest

from scripts.mox_train_baseline import _missing_feature_ids


class FeatureCoverageTests(unittest.TestCase):
    def test_returns_only_required_ids_missing_from_manifest(self):
        required = ["sample-c", "sample-a", "sample-b", "sample-a"]
        feature_map = {"sample-a": "cache/a.npz", "sample-c": "cache/c.npz"}
        self.assertEqual(_missing_feature_ids(required, feature_map), ["sample-b"])

    def test_complete_manifest_has_no_missing_ids(self):
        required = ["sample-a", "sample-b"]
        feature_map = {"sample-a": "cache/a.npz", "sample-b": "cache/b.npz"}
        self.assertEqual(_missing_feature_ids(required, feature_map), [])

    def test_empty_manifest_reports_every_required_id(self):
        self.assertEqual(
            _missing_feature_ids(["sample-b", "sample-a"], {}),
            ["sample-a", "sample-b"],
        )


if __name__ == "__main__":
    unittest.main()
