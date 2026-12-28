from __future__ import annotations
import hashlib, json, tempfile, unittest
from pathlib import Path
from scripts.register_experiment import build_manifest, resolve_inputs, write_new_manifest

class ExperimentPassportTests(unittest.TestCase):
    def fixture(self, root):
        data = root / "data"
        (data / "nested").mkdir(parents=True)
        (data / "a.csv").write_text("t,v\n1,2\n", encoding="utf-8")
        (data / "nested" / "b.csv").write_text("t,v\n3,4\n", encoding="utf-8")
        config = root / "config.json"
        config.write_text(json.dumps({"lr": 0.01, "api_token": "do-not-leak",
                                      "nested": {"password": "hidden"}}), encoding="utf-8")
        return data, config

    def args(self, root, data, config, **kw):
        from argparse import Namespace
        values = dict(experiment_id="EXP-SYN-01", method="M0", pack="Pack1",
                      data_root=data, input=[Path(".")], config=config,
                      project_root=root, seed=7, split_id="fold-0")
        values.update(kw)
        return Namespace(**values)

    def test_hashes_files_and_redacts_secret_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data, config = self.fixture(root)
            m = build_manifest(self.args(root, data, config))
            self.assertEqual(m["status"], "REGISTERED_NOT_EXECUTED")
            self.assertEqual(m["input_file_count"], 2)
            self.assertEqual(m["configuration"]["sha256"], hashlib.sha256(config.read_bytes()).hexdigest())
            self.assertEqual(len(m["inputs"][0]["sha256"]), 64)
            self.assertEqual(m["configuration"]["sanitized_values"]["api_token"], "[REDACTED]")
            self.assertEqual(m["configuration"]["sanitized_values"]["nested"]["password"], "[REDACTED]")
            self.assertEqual(m["experiment"]["seed"], 7)

    def test_rejects_input_outside_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data, config = self.fixture(root)
            outside = root / "outside.csv"; outside.write_text("x\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside --data-root"):
                resolve_inputs(data, [outside])

    def test_rejects_non_object_config_and_invalid_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data, config = self.fixture(root)
            config.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "object"):
                build_manifest(self.args(root, data, config))
            with self.assertRaisesRegex(ValueError, "method"):
                build_manifest(self.args(root, data, config, method="M9"))

    def test_rejects_symlink_inputs_when_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data, config = self.fixture(root)
            link = data / "link.csv"
            try:
                link.symlink_to(data / "a.csv")
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            with self.assertRaisesRegex(ValueError, "symlink"):
                resolve_inputs(data, [Path("link.csv")])

    def test_output_is_create_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            from scripts.register_experiment import main
            root = Path(tmp); data, config = self.fixture(root)
            m = build_manifest(self.args(root, data, config))
            out = root / "passport.json"
            write_new_manifest(out, m)
            original = out.read_bytes()
            with self.assertRaises(FileExistsError):
                write_new_manifest(out, {"status": "REPLACED"})
            self.assertEqual(out.read_bytes(), original)

if __name__ == "__main__":
    unittest.main()
