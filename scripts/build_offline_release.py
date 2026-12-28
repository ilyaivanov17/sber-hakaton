"""Build a SHA-256 release manifest for one baseline inference checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.torch_native.contracts import CLASS_NAMES
from src.torch_native.deployment import build_release_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--sensor", required=True, choices=("A", "B"))
    parser.add_argument("--preprocessing-version", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    class_order = [f"{args.pack}::{name}" for name in CLASS_NAMES]
    manifest = build_release_manifest(
        args.manifest,
        task_identity={
            "pack": args.pack,
            "class_order": class_order,
            "sensor": args.sensor,
            "preprocessing_version": args.preprocessing_version,
        },
        artifacts={"checkpoint": args.checkpoint},
        overwrite=args.overwrite,
    )
    print(f"Release manifest written: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
