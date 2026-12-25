#!/usr/bin/env python
"""Exercise the audited PT-005 cache reader for every Pack and sensor; no training."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.pt005_source_cache import (  # noqa: E402
    build_source_file_tasks,
    discover_data_root,
)
from src.torch_native.preprocessing.pt005_cache_reader import (  # noqa: E402
    load_pt005_source_train_batch,
)
from src.torch_native.source_plan import SourceTrainPlan  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/competition_transfer_protocol.json")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/pt005_source_pilot_20261225/pt005_source_cache_batch_audit.json")
    args = parser.parse_args()
    started = time.perf_counter()

    try:
        data_root = args.data_root.expanduser().resolve() if args.data_root else discover_data_root()
        cache_dir = args.cache_dir.expanduser().resolve()
        run_manifest = json.loads((cache_dir / "run_manifest.json").read_text(encoding="utf-8"))
        fingerprint = str(run_manifest.get("run_fingerprint", ""))
        if not fingerprint:
            raise RuntimeError("Cache run manifest has no fingerprint.")

        tasks = build_source_file_tasks(
            repo_root=ROOT,
            data_root=data_root,
            manifest_path=args.manifest.expanduser().resolve(),
            protocol_path=args.protocol.expanduser().resolve(),
        )
        result: dict[str, object] = {
            "schema_version": 1,
            "run_fingerprint": fingerprint,
            "scope": "SourceTrainPlan only; each Pack loaded independently; both sensors; no Target",
            "packs": {},
            "target_access": "none",
            "training_performed": False,
        }
        total_batches = 0

        for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
            pack_tasks = [task for task in tasks if task["pack"] == pack and task["sensor"] == "A"]
            sample_ids = tuple(task["sample_id"] for task in pack_tasks)
            class_labels = tuple(task["class_label"] for task in pack_tasks)
            source_plan = SourceTrainPlan(
                pack=pack,
                plan_id=f"{pack}_pt005_source_cache_full",
                train_sample_ids=sample_ids,
                train_class_labels=class_labels,
                source="pt005_source_cache_batch_audit",
            )
            pack_result: dict[str, object] = {
                "source_plan_ids": len(sample_ids),
                "class_order": list(source_plan.class_order),
                "sensors": {},
            }
            loaded_ids_by_sensor: dict[str, set[str]] = {}

            for sensor in ("A", "B"):
                loaded = load_pt005_source_train_batch(
                    cache_dir,
                    source_plan,
                    sensor=sensor,
                    expected_run_fingerprint=fingerprint,
                )
                batch = loaded.batch
                counts = Counter(batch.class_labels)
                sensor_result = {
                    "loaded_ids": len(batch.sample_ids),
                    "excluded_ids": len(loaded.excluded_sample_ids),
                    "excluded_sample_ids": list(loaded.excluded_sample_ids),
                    "excluded_status_counts": dict(loaded.excluded_status_counts),
                    "feature_shape": list(batch.features.shape),
                    "feature_mask_shape": list(batch.feature_masks.shape),
                    "labels_shape": list(batch.labels.shape),
                    "class_counts": dict(sorted(counts.items())),
                    "all_seven_classes_present": set(counts) == set(source_plan.class_order),
                }
                if not sensor_result["all_seven_classes_present"]:
                    raise RuntimeError(f"{pack}/{sensor} Source batch lost a supervised class.")
                pack_result["sensors"][sensor] = sensor_result
                loaded_ids_by_sensor[sensor] = set(batch.sample_ids)
                total_batches += 1

                # Release this sensor's tensors before loading the next one.
                del loaded
                del batch

            pack_result["loaded_in_both_sensors"] = len(
                loaded_ids_by_sensor["A"] & loaded_ids_by_sensor["B"]
            )
            pack_result["only_A_loaded"] = sorted(
                loaded_ids_by_sensor["A"] - loaded_ids_by_sensor["B"]
            )
            pack_result["only_B_loaded"] = sorted(
                loaded_ids_by_sensor["B"] - loaded_ids_by_sensor["A"]
            )
            result["packs"][pack] = pack_result

        result["batches_validated"] = total_batches
        result["elapsed_s"] = round(time.perf_counter() - started, 3)
        result["success"] = total_batches == 8
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        print(f"batch_audit_report: {report_path}", flush=True)
        return 0 if result["success"] else 1

    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
