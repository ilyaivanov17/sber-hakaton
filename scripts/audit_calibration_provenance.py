"""Static, read-only audit of calibration and inference provenance contracts."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Mapping

AUDIT_FILES = (
    "src/torch_native/dataset.py",
    "src/torch_native/adaptation_protocol.py",
    "src/torch_native/m6_fewshot.py",
    "src/torch_native/checkpoint_inference.py",
    "src/torch_native/inference_pipeline.py",
    "src/torch_native/deployment.py",
    "src/torch_native/q40_protocol.py",
)

def _parse(source: str, name: str) -> ast.Module | None:
    try:
        return ast.parse(source, filename=name)
    except (SyntaxError, TypeError):
        return None

def _class_fields(tree: ast.Module | None, class_name: str) -> set[str] | None:
    if tree is None:
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            fields: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fields.add(item.target.id)
            return fields
    return None

def _function(tree: ast.Module | None, function_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if tree is None:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return node
    return None

def _args(node: ast.FunctionDef | ast.AsyncFunctionDef | None) -> set[str]:
    if node is None:
        return set()
    values = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    if node.args.vararg:
        values.append(node.args.vararg)
    if node.args.kwarg:
        values.append(node.args.kwarg)
    return {item.arg for item in values}

def _source(node: ast.AST | None) -> str:
    return ast.dump(node, include_attributes=False) if node is not None else ""

def audit_source_bundle(sources: Mapping[str, str]) -> dict:
    trees = {name: _parse(value, name) for name, value in sources.items()}
    checks: list[dict[str, str]] = []

    def add(code: str, status: str, detail: str) -> None:
        checks.append({"code": code, "status": status, "detail": detail})

    missing = [name for name in AUDIT_FILES if name not in sources]
    if missing:
        add("SOURCE_FILES_MISSING", "BLOCKED", "Missing audit inputs: " + ", ".join(missing))

    dataset = trees.get("src/torch_native/dataset.py")
    target_fields = _class_fields(dataset, "TargetTestBatch")
    if target_fields is None:
        add("TARGET_BATCH_CONTRACT_MISSING", "BLOCKED", "TargetTestBatch could not be located.")
    elif "labels" in target_fields or "class_labels" in target_fields:
        add("TARGET_BATCH_LABEL_LEAKAGE", "BLOCKED", "TargetTestBatch exposes label-bearing fields.")
    elif {"sample_ids", "features", "feature_masks"}.issubset(target_fields):
        add("TARGET_BATCH_LABEL_FREE", "PASS", "TargetTestBatch carries IDs/features/masks and no labels.")
    else:
        add("TARGET_BATCH_CONTRACT_INCOMPLETE", "BLOCKED", "TargetTestBatch is missing required identity/feature fields.")

    adaptation = trees.get("src/torch_native/adaptation_protocol.py")
    split_fields = _class_fields(adaptation, "CalibrationSplit")
    if split_fields is None or not {"calibration_pool_ids", "evaluation_ids"}.issubset(split_fields):
        add("CALIBRATION_SPLIT_ID_CONTRACT", "BLOCKED", "CalibrationSplit must carry separate calibration and evaluation ID rosters.")
    else:
        split_text = sources.get("src/torch_native/adaptation_protocol.py", "")
        if "intersection" in split_text and "evaluation" in split_text:
            add("CALIBRATION_EVALUATION_DISJOINTNESS", "PASS", "Calibration/evaluation roster overlap is explicitly checked.")
        else:
            add("CALIBRATION_EVALUATION_DISJOINTNESS", "WARNING", "Disjointness check was not recognized statically; inspect implementation.")

    fewshot = trees.get("src/torch_native/m6_fewshot.py")
    fit = _function(fewshot, "fit_sparse_fewshot_head")
    if fit is None:
        add("SPARSE_FEWSHOT_FIT_API", "WARNING", "Sparse few-shot fit helper was not found.")
    else:
        forbidden = {"evaluation_features", "evaluation_labels", "eval_features", "eval_labels", "target_test_features", "target_test_labels"}
        leaked = sorted(_args(fit) & forbidden)
        if leaked:
            add("FEWSHOT_EVALUATION_INPUT_LEAKAGE", "BLOCKED", "Few-shot fit API accepts evaluation inputs: " + ", ".join(leaked))
        else:
            add("FEWSHOT_EVALUATION_INPUT_SEPARATION", "PASS", "Sparse few-shot fit API does not accept evaluation features or labels.")

    prediction = trees.get("src/torch_native/checkpoint_inference.py")
    probability_fields = _class_fields(prediction, "ProbabilityPrediction")
    prediction_text = sources.get("src/torch_native/checkpoint_inference.py", "")
    if probability_fields is None or "probability_status" not in probability_fields or "softmax_uncalibrated" not in prediction_text:
        add("PROBABILITY_CALIBRATION_STATUS", "BLOCKED", "ProbabilityPrediction must explicitly preserve its uncalibrated/calibrated status.")
    else:
        add("PROBABILITY_CALIBRATION_STATUS", "PASS", "Probability outputs carry explicit softmax_uncalibrated status by default.")

    pipeline = trees.get("src/torch_native/inference_pipeline.py")
    fuse = _function(pipeline, "fuse_probability_predictions")
    fuse_text = _source(fuse)
    if fuse is None or "probability_status" not in fuse_text or "align_probability_roster" not in fuse_text:
        add("ENSEMBLE_PROVENANCE_ALIGNMENT", "BLOCKED", "Ensemble fusion must compare calibration status and align exact sample-ID rosters.")
    else:
        add("ENSEMBLE_PROVENANCE_ALIGNMENT", "PASS", "Ensemble fusion checks probability status and exact sample-ID alignment.")

    deployment_text = sources.get("src/torch_native/deployment.py", "")
    artifact_api = all(
        name in deployment_text
        for name in ("save_fewshot_head_artifact", "load_fewshot_head_artifact")
    )
    artifact_binding = all(
        token in deployment_text
        for token in ("fit_provenance", "calibration_roster_sha256", "checkpoint_sha256")
    )
    if artifact_api and artifact_binding:
        add("FEWSHOT_RELEASE_PROVENANCE", "PASS", "Few-shot artifact API binds fit provenance, calibration roster and base checkpoint.")
    else:
        add("FEWSHOT_RELEASE_PROVENANCE", "BLOCKED", "Few-shot release artifact is missing required provenance bindings.")

    q40_text = sources.get("src/torch_native/q40_protocol.py", "")
    if "Q40_POLICY_VALIDATED" in q40_text and "Q40_UNVERIFIED" in q40_text:
        add("Q40_ELIGIBILITY_PROVENANCE", "PASS", "Q40 provenance states are represented in the inspected protocol.")
    else:
        add("Q40_ELIGIBILITY_PROVENANCE", "WARNING", "No executable Q40_POLICY_VALIDATED provenance object was found; Q40 remains an open project gate.")

    if "select_other_packs" in sources.get("src/torch_native/adaptation_protocol.py", ""):
        add("OFFICIAL_ONE_PACK_BOUNDARY", "WARNING", "Cross-Pack research helper exists; keep it outside the official one-Pack submission path.")
    else:
        add("OFFICIAL_ONE_PACK_BOUNDARY", "WARNING", "A dedicated official one-Pack adapter was not established by this static audit.")

    if any(item["status"] == "BLOCKED" for item in checks):
        status = "BLOCKED"
    elif any(item["status"] == "WARNING" for item in checks):
        status = "WARNING"
    else:
        status = "PASS"
    return {
        "schema": "calibration_provenance_audit_v1",
        "status": status,
        "checks": checks,
        "summary": {
            state.lower(): sum(item["status"] == state for item in checks)
            for state in ("PASS", "WARNING", "BLOCKED")
        },
        "scope": "static source inspection only; no data, training, calibration, inference or evaluation",
    }

def audit_repository(root: Path) -> dict:
    sources: dict[str, str] = {}
    for relative in AUDIT_FILES:
        path = root / relative
        if path.is_file():
            sources[relative] = path.read_text(encoding="utf-8")
    return audit_source_bundle(sources)

def render_markdown(report: dict) -> str:
    lines = [
        "# Calibration and feature provenance audit",
        "",
        f"**Status:** {report['status']}",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for item in report["checks"]:
        detail = item["detail"].replace("|", "\\|")
        lines.append(f"| {item['code']} | {item['status']} | {detail} |")
    lines.extend(["", report["scope"], ""])
    return "\n".join(lines)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    report = audit_repository(args.repo_root.resolve())
    rendered_json = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    rendered_markdown = render_markdown(report)
    for destination, content in (
        (args.json_out, rendered_json),
        (args.markdown_out, rendered_markdown),
    ):
        if destination is not None:
            if destination.exists():
                raise FileExistsError(f"Refusing to overwrite existing report: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
    print(rendered_json, end="")
    return 0 if report["status"] != "BLOCKED" else 2

if __name__ == "__main__":
    raise SystemExit(main())
