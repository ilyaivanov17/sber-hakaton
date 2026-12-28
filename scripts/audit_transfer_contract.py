#!/usr/bin/env python3
"""Read-only static audit of the 7-class transfer CLI/API/CSV documentation contract.

The audit parses Python AST only. It does not import the project, open sensor data,
run a model, or execute the CLI being inspected.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLI = PROJECT_ROOT / "scripts" / "run_7class_transfer_eval.py"
DEFAULT_API = PROJECT_ROOT / "src" / "torch_native" / "paired_transfer.py"
DEFAULT_DOCS = PROJECT_ROOT / "docs" / "W0082_TRANSFER_INTERFACE_CONTRACT_2026-12-28.md"

REQUIRED_CLI_OPTIONS = {
    "--cache-root",
    "--out",
    "--mode",
    "--packs",
    "--models",
    "--device",
}
REQUIRED_RESULT_FIELDS = {
    "sample_ids",
    "predicted_class_indices",
    "probabilities",
}
REQUIRED_TRANSFER_COLUMNS = {
    "run_id",
    "pack",
    "direction",
    "variant",
    "model",
    "sample_id",
    "true_class",
    "predicted_class",
}


def _parse(source: str, label: str) -> ast.Module:
    try:
        return ast.parse(source, filename=label)
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse {label}: {exc}") from exc


def extract_cli_options(source: str) -> dict[str, dict[str, Any]]:
    tree = _parse(source, "transfer CLI")
    found: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        option = next(
            (
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("--")
            ),
            None,
        )
        if option is None:
            continue
        details: dict[str, Any] = {"required": False, "choices": []}
        for keyword in node.keywords:
            if keyword.arg == "required" and isinstance(keyword.value, ast.Constant):
                details["required"] = bool(keyword.value.value)
            elif keyword.arg == "choices" and isinstance(keyword.value, (ast.Tuple, ast.List)):
                details["choices"] = [
                    item.value
                    for item in keyword.value.elts
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                ]
        found[option] = details
    return found


def extract_dataclass_fields(source: str, class_name: str) -> set[str]:
    tree = _parse(source, "paired transfer API")
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign)
                and isinstance(item.target, ast.Name)
            }
    raise ValueError(f"Dataclass/class not found: {class_name}")


def _csv_call_columns(node: ast.Call, filename: str) -> list[str] | None:
    if len(node.args) < 3:
        return None
    target = node.args[0]
    if not (
        isinstance(target, ast.BinOp)
        and isinstance(target.op, ast.Div)
        and isinstance(target.right, ast.Constant)
        and target.right.value == filename
    ):
        return None
    fields = node.args[2]
    if not isinstance(fields, (ast.List, ast.Tuple)):
        return None
    columns: list[str] = []
    for item in fields.elts:
        # Starred list comprehensions (e.g. *[f"probability_{name}" ...])
        # are represented as ast.Starred, not ast.ListComp, by Python's AST.
        expression = item.value if isinstance(item, ast.Starred) else item
        if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
            columns.append(expression.value)
        elif isinstance(expression, (ast.ListComp, ast.GeneratorExp)) and isinstance(expression.elt, ast.JoinedStr):
            literal_parts = [
                part.value
                for part in expression.elt.values
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            ]
            if literal_parts:
                columns.append("".join(literal_parts) + "{class_name}")
    return columns


def extract_csv_columns(source: str, filename: str) -> list[str]:
    tree = _parse(source, "transfer CLI")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            columns = _csv_call_columns(node, filename)
            if columns is not None:
                return columns
    raise ValueError(f"CSV writer contract not found for {filename}")


def audit_contract(cli_source: str, api_source: str, docs_text: str) -> dict[str, Any]:
    cli_options = extract_cli_options(cli_source)
    result_fields = extract_dataclass_fields(
        api_source, "PairedTransferInferenceResult"
    )
    transfer_columns = extract_csv_columns(cli_source, "transfer_predictions.csv")
    source_columns = extract_csv_columns(cli_source, "source_cv_predictions.csv")

    blockers: list[str] = []
    warnings: list[str] = []

    missing_options = sorted(REQUIRED_CLI_OPTIONS - set(cli_options))
    if missing_options:
        blockers.append("Required CLI options missing: " + ", ".join(missing_options))

    missing_result_fields = sorted(REQUIRED_RESULT_FIELDS - result_fields)
    if missing_result_fields:
        blockers.append(
            "PairedTransferInferenceResult fields missing: "
            + ", ".join(missing_result_fields)
        )

    missing_columns = sorted(REQUIRED_TRANSFER_COLUMNS - set(transfer_columns))
    if missing_columns:
        blockers.append(
            "transfer_predictions.csv columns missing: " + ", ".join(missing_columns)
        )
    if not any(column.startswith("probability_{") for column in transfer_columns):
        blockers.append(
            "transfer_predictions.csv does not expose per-class probability columns"
        )

    if "predicted_class" not in source_columns:
        blockers.append("source_cv_predictions.csv is missing predicted_class")
    if any(column.startswith("probability_{") for column in source_columns):
        warnings.append(
            "Source-CV CSV unexpectedly includes probability columns; review whether this is intentional"
        )

    doc_required = set(REQUIRED_CLI_OPTIONS) | REQUIRED_TRANSFER_COLUMNS | {
        "transfer_predictions.csv",
        "source_cv_predictions.csv",
        "uncalibrated",
    }
    missing_doc_terms = sorted(
        term for term in doc_required if term.lower() not in docs_text.lower()
    )
    if missing_doc_terms:
        warnings.append(
            "Contract documentation is missing references: "
            + ", ".join(missing_doc_terms)
        )

    status = "BLOCKED" if blockers else ("WARNING" if warnings else "PASS")
    return {
        "schema": "transfer_contract_audit_v1",
        "status": status,
        "cli_options": cli_options,
        "result_fields": sorted(result_fields),
        "transfer_prediction_columns": transfer_columns,
        "source_cv_prediction_columns": source_columns,
        "blockers": blockers,
        "warnings": warnings,
        "scope": "static AST and documentation text only; no data or model execution",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default=str(DEFAULT_CLI))
    parser.add_argument("--api", default=str(DEFAULT_API))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    try:
        report = audit_contract(
            Path(args.cli).read_text(encoding="utf-8"),
            Path(args.api).read_text(encoding="utf-8"),
            Path(args.docs).read_text(encoding="utf-8"),
        )
        payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.json_out:
            output = Path(args.json_out)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8", newline="") as stream:
                stream.write(payload)
        print(payload, end="")
        return {"PASS": 0, "WARNING": 1, "BLOCKED": 2}[report["status"]]
    except (OSError, ValueError) as exc:
        print(f"TRANSFER CONTRACT AUDIT FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
