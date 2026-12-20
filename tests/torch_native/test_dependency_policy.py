from __future__ import annotations

import ast
import unittest
from pathlib import Path


BANNED_ROOT_MODULES = {"numpy", "pandas", "scipy", "sklearn"}
FORBIDDEN_TENSOR_CALLS = {"numpy", "from_numpy", "bincount"}


class TestTorchNativeDependencyPolicy(unittest.TestCase):
    def test_runtime_package_has_no_banned_imports_or_numpy_bridges(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        runtime_roots = (
            repo_root / "src" / "torch_native",
            repo_root / "tests" / "torch_native",
        )
        for root in runtime_roots:
            self.assertTrue(root.is_dir(), f"Required package not found: {root}")

        violations: list[str] = []
        source_paths = sorted(
            source_path
            for root in runtime_roots
            for source_path in root.rglob("*.py")
        )
        for source_path in source_paths:
            tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_name = alias.name.split(".", 1)[0]
                        if root_name in BANNED_ROOT_MODULES:
                            violations.append(f"{source_path}: banned import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_name = node.module.split(".", 1)[0]
                    if root_name in BANNED_ROOT_MODULES:
                        violations.append(f"{source_path}: banned import from {node.module}")
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in FORBIDDEN_TENSOR_CALLS:
                        violations.append(
                            f"{source_path}: forbidden tensor call .{node.func.attr}()"
                        )

        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
