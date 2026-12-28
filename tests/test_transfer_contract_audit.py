from __future__ import annotations

import unittest

from scripts.audit_transfer_contract import (
    audit_contract,
    extract_cli_options,
    extract_csv_columns,
    extract_dataclass_fields,
)


CLI_FIXTURE = '''
import argparse
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("both", "source-cv", "transfer"))
    parser.add_argument("--packs", nargs="+", choices=("Pack_1", "Pack_2"))
    parser.add_argument("--models", nargs="+", choices=("mlp", "cnn"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    _write_csv(out / "transfer_predictions.csv", rows, [
        "run_id", "pack", "direction", "variant", "model", "sample_id",
        "true_class", "predicted_class",
        *[f"probability_{name}" for name in CLASS_NAMES],
    ])
    _write_csv(out / "source_cv_predictions.csv", rows, [
        "run_id", "pack", "sensor", "fold_id", "test_date", "model",
        "sample_id", "true_class", "predicted_class",
    ])
'''

API_FIXTURE = '''
from dataclasses import dataclass
@dataclass(frozen=True)
class PairedTransferInferenceResult:
    sample_ids: tuple[str, ...]
    predicted_class_indices: object
    probabilities: object
'''


DOCS_FIXTURE = '''
Transfer contract
--cache-root --out --mode --packs --models --device
transfer_predictions.csv source_cv_predictions.csv
run_id pack direction variant model sample_id true_class predicted_class
probability_{class_name}; values are uncalibrated softmax probabilities.
'''


class TestTransferContractAudit(unittest.TestCase):
    def test_extracts_cli_flags_and_choices(self) -> None:
        options = extract_cli_options(CLI_FIXTURE)
        self.assertTrue(options["--cache-root"]["required"])
        self.assertEqual(options["--mode"]["choices"], ["both", "source-cv", "transfer"])

    def test_extracts_result_dataclass_fields(self) -> None:
        fields = extract_dataclass_fields(API_FIXTURE, "PairedTransferInferenceResult")
        self.assertEqual(
            fields,
            {"sample_ids", "predicted_class_indices", "probabilities"},
        )

    def test_extracts_dynamic_probability_columns(self) -> None:
        columns = extract_csv_columns(CLI_FIXTURE, "transfer_predictions.csv")
        self.assertIn("predicted_class", columns)
        self.assertIn("probability_{class_name}", columns)

    def test_complete_contract_passes(self) -> None:
        result = audit_contract(CLI_FIXTURE, API_FIXTURE, DOCS_FIXTURE)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["blockers"], [])
        self.assertEqual(result["warnings"], [])

    def test_missing_probability_column_blocks(self) -> None:
        cli = CLI_FIXTURE.replace(
            ',\n        *[f"probability_{name}" for name in CLASS_NAMES]', ""
        )
        result = audit_contract(cli, API_FIXTURE, DOCS_FIXTURE)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("probability columns" in item for item in result["blockers"]))

    def test_missing_api_field_blocks(self) -> None:
        api = API_FIXTURE.replace("    probabilities: object\n", "")
        result = audit_contract(CLI_FIXTURE, api, DOCS_FIXTURE)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("probabilities" in item for item in result["blockers"]))

    def test_stale_documentation_warns_without_blocking_runtime(self) -> None:
        result = audit_contract(CLI_FIXTURE, API_FIXTURE, "old contract docs")
        self.assertEqual(result["status"], "WARNING")
        self.assertEqual(result["blockers"], [])
        self.assertTrue(result["warnings"])


if __name__ == "__main__":
    unittest.main()
