#!/usr/bin/env python
"""Build a resumable local PT-005 cache from the M13 SourceTrainPlan only.

No Target raw files or Target class labels are read. The output defaults to
LOCALAPPDATA and never writes cache tensors into the Git repository.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.pt005_source_cache import (  # noqa: E402
    PT005SourceCacheError,
    benchmark_worker_counts,
    build_resumable_source_cache,
    build_source_file_tasks,
    discover_data_root,
    select_balanced_benchmark_tasks,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/competition_transfer_protocol.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pt005_paired_vcycle_pipeline.json")
    parser.add_argument("--out-root", type=Path, default=None, help="Cache base directory; default is LOCALAPPDATA/mox_pt005_source_cache_v2.")
    parser.add_argument("--workers", type=int, default=1, help="CPU worker processes, 1..8; set from exact-parity benchmark.")
    parser.add_argument("--max-files", type=int, default=0, help="Bounded smoke build; 0 means the complete Source cohort.")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--benchmark-workers", type=int, nargs="+", default=None, help="Run deterministic Source parity/performance benchmark, e.g. 1 2 4 8; does not write cache tensors.")
    parser.add_argument("--benchmark-files-per-class", type=int, default=1)
    parser.add_argument("--benchmark-report", type=Path, default=ROOT / "reports/pt005_source_pilot_20261225/pt005_worker_benchmark.json")
    args = parser.parse_args()

    try:
        data_root = args.data_root.expanduser().resolve() if args.data_root else discover_data_root()
        manifest = args.manifest.expanduser().resolve()
        protocol = args.protocol.expanduser().resolve()
        config = args.config.expanduser().resolve()

        tasks = build_source_file_tasks(
            repo_root=ROOT,
            data_root=data_root,
            manifest_path=manifest,
            protocol_path=protocol,
        )
        if args.max_files:
            if args.max_files < 1:
                raise ValueError("--max-files must be >= 1 when supplied.")
            tasks = tasks[:args.max_files]

        if args.benchmark_workers is not None:
            selected = select_balanced_benchmark_tasks(
                tasks,
                files_per_class_per_pack=args.benchmark_files_per_class,
            )
            report = benchmark_worker_counts(
                selected,
                config_path=config,
                worker_counts=args.benchmark_workers,
            )
            report.update({
                "data_root": str(data_root),
                "source_manifest": str(manifest),
                "source_file_tasks_available": len(tasks),
            })
            args.benchmark_report.parent.mkdir(parents=True, exist_ok=True)
            args.benchmark_report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            print(f"benchmark_report: {args.benchmark_report}", flush=True)
            return 0

        if args.out_root is not None:
            output_root = args.out_root.expanduser().resolve()
        else:
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                output_root = Path(local_app_data) / "mox_pt005_source_cache_v2"
            else:
                output_root = Path.home() / "AppData" / "Local" / "mox_pt005_source_cache_v2"

        summary = build_resumable_source_cache(
            repo_root=ROOT,
            data_root=data_root,
            tasks=tasks,
            config_path=config,
            manifest_path=manifest,
            protocol_path=protocol,
            output_root=output_root,
            workers=args.workers,
            progress_every=args.progress_every,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    except (PT005SourceCacheError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
