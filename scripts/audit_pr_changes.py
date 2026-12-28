#!/usr/bin/env python3
"""Read-only audit of a Git change range; emits PASS/WARNING/BLOCKED JSON."""
from __future__ import annotations
import argparse, ast, fnmatch, json, subprocess, sys

PROTECTED_PATTERNS = (
    "data/**", "cache/**", "artifacts/**",
    "src/torch_native/phase_residual*.py", "src/torch_native/q40*.py",
    "src/torch_native/feature_pipeline.py", "src/torch_native/training.py",
    "src/torch_native/inference.py",
)
DEPENDENCY_PATTERNS = (
    "requirements*.txt", "pyproject.toml", "setup.py", "setup.cfg",
    "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock", "conda*.yml",
    "environment*.yml",
)

def matches_any(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)

def public_module_functions(source: str) -> set[str]:
    """Return public module-level functions and class methods, excluding locals."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    found: set[str] = set()
    def visit_body(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    found.add(node.name)
            elif isinstance(node, ast.ClassDef):
                visit_body(node.body)
    visit_body(tree.body)
    return found

def classify_paths(paths: list[str]) -> dict:
    return {
        "protected_changes": sorted(p for p in paths if matches_any(p, PROTECTED_PATTERNS)),
        "dependency_changes": sorted(p for p in paths if matches_any(p, DEPENDENCY_PATTERNS)),
    }

def coverage_gaps(functions: set[str], tests_text: str, docs_text: str) -> dict:
    return {
        "functions_without_test_reference": sorted(n for n in functions if n not in tests_text),
        "functions_without_doc_reference": sorted(n for n in functions if n not in docs_text),
    }

def _git(root: str, *args: str, check: bool = True) -> bytes:
    result = subprocess.run(
        ["git", *args], cwd=root, check=False, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=30,
    )
    if check and result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {message}")
    return result.stdout

def _tree_files(root: str, revision: str, directory: str) -> list[str]:
    raw = _git(root, "ls-tree", "-r", "--name-only", "-z", revision, "--", directory)
    return [p.decode("utf-8", errors="surrogateescape") for p in raw.split(b"\0") if p]

def _show(root: str, revision: str, path: str) -> str:
    raw = _git(root, "show", f"{revision}:{path}", check=False)
    return raw.decode("utf-8", errors="replace")

def build_audit(root: str, base: str, head: str) -> dict:
    raw = _git(root, "diff", "--name-only", "-z", f"{base}...{head}")
    changed = sorted({p.decode("utf-8", errors="surrogateescape") for p in raw.split(b"\0") if p})
    path_checks = classify_paths(changed)
    source_paths = [p for p in changed if p.startswith("src/") and p.endswith(".py")]
    new_functions: set[str] = set()
    for path in source_paths:
        new_functions.update(
            public_module_functions(_show(root, head, path))
            - public_module_functions(_show(root, base, path))
        )
    test_files = _tree_files(root, head, "tests")
    doc_files = _tree_files(root, head, "docs")
    tests_text = "\n".join(_show(root, head, p) for p in test_files if p.endswith(".py"))
    docs_text = "\n".join(_show(root, head, p) for p in doc_files if p.endswith(".md"))
    coverage = coverage_gaps(new_functions, tests_text, docs_text)
    warnings = []
    if path_checks["dependency_changes"]:
        warnings.append("Dependency files changed; require explicit rationale and compatibility review.")
    if coverage["functions_without_test_reference"]:
        warnings.append("New public source functions lack a textual reference in the test tree.")
    if coverage["functions_without_doc_reference"]:
        warnings.append("New public source functions lack a textual reference in the documentation tree.")
    status = "BLOCKED" if path_checks["protected_changes"] else ("WARNING" if warnings else "PASS")
    return {
        "schema_version": 1, "audit": "read_only_git_change_audit",
        "base": base, "head": head, "status": status,
        "changed_file_count": len(changed), "changed_files": changed,
        "protected_changes": path_checks["protected_changes"],
        "dependency_changes": path_checks["dependency_changes"],
        "new_public_source_functions": sorted(new_functions),
        **coverage, "warnings": warnings,
        "policy": {
            "protected_patterns": list(PROTECTED_PATTERNS),
            "dependency_patterns": list(DEPENDENCY_PATTERNS),
            "coverage_scope": "new public module-level functions and class methods in changed src/*.py files",
            "coverage_method": "textual name reference in repository tests/docs; human review is still required",
        },
        "limitations": [
            "Read-only: does not modify the worktree, files, branches, or pull requests.",
            "Protected-path matches are BLOCKED; this is a conservative review gate, not a merge action.",
            "Textual test/documentation references do not prove behavioral coverage or semantic accuracy.",
            "No data files are opened and no preprocessing, training, inference, evaluation, or metrics are run.",
            "W0036/W0045 remain independent project gates and are not changed by this audit.",
        ],
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="Git repository root")
    parser.add_argument("--base", required=True, help="Base branch, tag, or commit")
    parser.add_argument("--head", default="HEAD", help="Head branch, tag, or commit")
    parser.add_argument("--output", help="Optional JSON path; must not already exist")
    args = parser.parse_args()
    try:
        report = build_audit(args.repo, args.base, args.head)
        payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            from pathlib import Path
            output = Path(args.output)
            if output.exists():
                raise FileExistsError(f"refusing to overwrite: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
        else:
            sys.stdout.write(payload)
    except Exception as exc:
        print(f"PR AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"PR audit status: {report['status']}", file=sys.stderr)
    return {"PASS": 0, "WARNING": 1, "BLOCKED": 2}[report["status"]]

if __name__ == "__main__":
    raise SystemExit(main())
