#!/usr/bin/env python
"""No-training preflight for EXP-025 PT-005 pack-local paired Source CV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.torch_native.preprocessing.pt005_source_cache import (  # noqa: E402
    PACKS,
    build_source_file_tasks,
    discover_data_root,
    sha256_file,
)
from src.torch_native.preprocessing.pt005_cache_reader import (  # noqa: E402
    load_pt005_source_train_batch,
)
from src.torch_native.source_plan import SourceTrainPlan  # noqa: E402
from src.torch_native.target_eval import read_measurement_metadata_without_labels  # noqa: E402


DISPUTED_IDS = {"Pack_3__Analyte_4__20261019_184001"}
EXPECTED_DATE_COUNTS = {"Pack_1": 3, "Pack_2": 2, "Pack_3": 4, "Pack_4": 3}
EXPECTED_SOURCE_IDS = {"Pack_1": 793, "Pack_2": 415, "Pack_3": 1024, "Pack_4": 635}
SENSORS = ("A", "B")


def canonical_digest(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_pair_roster(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    result: dict[tuple[str, str], dict[str, str]] = {}
    duplicates: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (str(row.get("pack", "")).strip(), str(row.get("pair_id", "")).strip())
            sample_id = str(row.get("pair_id", "")).strip()
            if key in result:
                duplicates.append(key)
            result[key] = {
                "sample_id": sample_id,
                "file_A": str(row.get("file_A", "")).strip().replace("\\", "/"),
                "file_B": str(row.get("file_B", "")).strip().replace("\\", "/"),
            }
    if duplicates:
        raise ValueError(f"strict-sync roster has duplicate (Pack,pair_id) keys: {duplicates[:10]}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/competition_transfer_protocol.json")
    parser.add_argument("--pair-roster", type=Path, default=ROOT / "reports/strict_sync/row_alignment_1to1.csv")
    parser.add_argument("--preregistration", type=Path, default=ROOT / "docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/exp025_pt005_pack_local_source_cv_20261225/preflight.json")
    args = parser.parse_args()
    started = time.perf_counter()

    try:
        data_root = args.data_root.expanduser().resolve() if args.data_root else discover_data_root()
        cache_dir = args.cache_dir.expanduser().resolve()
        manifest_path = args.manifest.expanduser().resolve()
        protocol_path = args.protocol.expanduser().resolve()
        pair_roster_path = args.pair_roster.expanduser().resolve()
        preregistration_path = args.preregistration.expanduser().resolve()
        if not preregistration_path.is_file():
            raise ValueError("Frozen EXP-025 preregistration is missing.")

        preregistration_sha = sha256_file(preregistration_path)
        run_manifest = json.loads((cache_dir / "run_manifest.json").read_text(encoding="utf-8"))
        final_summary = json.loads((cache_dir / "final_summary.json").read_text(encoding="utf-8"))
        progress = json.loads((cache_dir / "progress.json").read_text(encoding="utf-8"))
        if (cache_dir / ".build.lock").exists():
            raise ValueError("PT-005 cache has an active build lock.")
        fingerprint = str(run_manifest.get("run_fingerprint", ""))
        if not fingerprint or final_summary.get("run_fingerprint") != fingerprint:
            raise ValueError("PT-005 cache manifest/final-summary fingerprints disagree.")
        if progress.get("phase") != "complete":
            raise ValueError("PT-005 cache is not complete.")
        if final_summary.get("planned_files") != final_summary.get("completed_records"):
            raise ValueError("PT-005 cache does not have a final ledger row for every task.")
        if final_summary.get("target_access") != "none" or final_summary.get("training_performed") is not False:
            raise ValueError("PT-005 cache violates the Source-only contract.")

        audit_path = ROOT / "reports/pt005_source_pilot_20261225/pt005_source_cache_integrity_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("success") is not True or audit.get("run_fingerprint") != fingerprint:
            raise ValueError("Matching successful PT-005 integrity audit is required.")
        if audit.get("reference_exact_parity") is not True:
            raise ValueError("PT-005 cache audit has no exact parity with the previous Source audit.")

        tasks = build_source_file_tasks(
            repo_root=ROOT,
            data_root=data_root,
            manifest_path=manifest_path,
            protocol_path=protocol_path,
        )
        task_ids_by_pack: dict[str, dict[str, str]] = {pack: {} for pack in PACKS}
        task_paths_by_id: dict[tuple[str, str], dict[str, str]] = {}
        for task in tasks:
            if task["sample_id"] in DISPUTED_IDS:
                continue
            if task["sensor"] == "A":
                if task["sample_id"] in task_ids_by_pack[task["pack"]]:
                    raise ValueError(f"Duplicate Source ID in task cohort: {task['sample_id']}")
                task_ids_by_pack[task["pack"]][task["sample_id"]] = task["class_label"]
            task_paths_by_id.setdefault((task["pack"], task["sample_id"]), {})[task["sensor"]] = task["relative_path"].replace("\\", "/")

        metadata_rows = read_measurement_metadata_without_labels(manifest_path)
        metadata_by_id = {
            str(row["sample_id"]): row
            for row in metadata_rows
            if str(row.get("sample_id", "")).strip()
        }
        pair_roster = read_pair_roster(pair_roster_path)

        results: dict[str, object] = {
            "schema_version": 1,
            "experiment": "EXP-025",
            "preflight_only": True,
            "training_performed": False,
            "target_access": "none",
            "run_fingerprint": fingerprint,
            "pt005_config_fingerprint": run_manifest["fingerprint_components"]["pt005_config_fingerprint"],
            "preregistration_path": str(preregistration_path),
            "preregistration_sha256": preregistration_sha,
            "source_manifest_sha256": sha256_file(manifest_path),
            "protocol_sha256": sha256_file(protocol_path),
            "pair_roster_sha256": sha256_file(pair_roster_path),
            "disputed_ids_excluded": sorted(DISPUTED_IDS),
            "packs": {},
            "folds": [],
        }

        for pack in PACKS:
            labels_by_id = task_ids_by_pack[pack]
            sample_ids = tuple(sorted(labels_by_id))
            if len(sample_ids) != EXPECTED_SOURCE_IDS[pack]:
                raise ValueError(
                    f"{pack}: Source cohort size {len(sample_ids)} != preregistered {EXPECTED_SOURCE_IDS[pack]}."
                )
            source_plan = SourceTrainPlan(
                pack=pack,
                plan_id=f"EXP025_{pack}_full_source_plan",
                train_sample_ids=sample_ids,
                train_class_labels=tuple(labels_by_id[sample_id] for sample_id in sample_ids),
                source="exp025_pt005_source_manifest",
            )

            missing_pairs = []
            path_mismatches = []
            for sample_id in sample_ids:
                pair = pair_roster.get((pack, sample_id))
                if pair is None or not pair["file_A"] or not pair["file_B"]:
                    missing_pairs.append(sample_id)
                    continue
                expected_paths = task_paths_by_id.get((pack, sample_id), {})
                if pair["file_A"] != expected_paths.get("A") or pair["file_B"] != expected_paths.get("B"):
                    path_mismatches.append(sample_id)
            if missing_pairs or path_mismatches:
                raise ValueError(
                    f"{pack}: pair roster mismatch; missing={missing_pairs[:10]}, path_mismatch={path_mismatches[:10]}."
                )

            loaded_by_sensor = {}
            lookup_by_sensor = {}
            for sensor in SENSORS:
                loaded = load_pt005_source_train_batch(
                    cache_dir,
                    source_plan,
                    sensor=sensor,
                    expected_run_fingerprint=fingerprint,
                    audit_report_path=audit_path,
                )
                batch = loaded.batch
                lookup_by_sensor[sensor] = {
                    sample_id: index for index, sample_id in enumerate(batch.sample_ids)
                }
                loaded_by_sensor[sensor] = {
                    "ready_ids": set(batch.sample_ids),
                    "class_labels": dict(zip(batch.sample_ids, batch.class_labels, strict=True)),
                    "excluded_ids": list(loaded.excluded_sample_ids),
                    "excluded_status_counts": dict(loaded.excluded_status_counts),
                    "loaded_count": len(batch.sample_ids),
                }

            dates_by_id: dict[str, str] = {}
            for sample_id in sample_ids:
                metadata = metadata_by_id.get(sample_id)
                if metadata is None or metadata.get("pack") != pack:
                    raise ValueError(f"{pack}: Source metadata missing or Pack mismatch for {sample_id}.")
                date = str(metadata.get("measurement_date", "")).strip()
                if not date:
                    raise ValueError(f"{pack}: measurement_date missing for {sample_id}.")
                dates_by_id[sample_id] = date
            dates = sorted(set(dates_by_id.values()))
            if len(dates) != EXPECTED_DATE_COUNTS[pack]:
                raise ValueError(
                    f"{pack}: found dates {dates}, expected {EXPECTED_DATE_COUNTS[pack]} date groups."
                )

            pack_fold_rows = []
            for test_date in dates:
                test_ids_all = sorted(
                    sample_id for sample_id in sample_ids
                    if dates_by_id[sample_id] == test_date
                )
                train_ids_all = sorted(set(sample_ids) - set(test_ids_all))
                train_ids_by_sensor: dict[str, list[str]] = {}
                train_class_counts: dict[str, dict[str, int]] = {}
                for sensor in SENSORS:
                    ready_ids = loaded_by_sensor[sensor]["ready_ids"]
                    train_ids = [sample_id for sample_id in train_ids_all if sample_id in ready_ids]
                    counts = Counter(labels_by_id[sample_id] for sample_id in train_ids)
                    if set(counts) != set(source_plan.class_order):
                        raise ValueError(
                            f"{pack}/{test_date}/{sensor}: outer TRAIN does not contain all seven classes: {dict(counts)}."
                        )
                    train_ids_by_sensor[sensor] = train_ids
                    train_class_counts[sensor] = dict(sorted(counts.items()))

                paired_test_ids = sorted(
                    sample_id for sample_id in test_ids_all
                    if sample_id in loaded_by_sensor["A"]["ready_ids"]
                    and sample_id in loaded_by_sensor["B"]["ready_ids"]
                    and (pack, sample_id) in pair_roster
                )
                if not paired_test_ids:
                    raise ValueError(f"{pack}/{test_date}: no paired feature-ready TEST samples.")
                test_class_counts = Counter(labels_by_id[sample_id] for sample_id in paired_test_ids)
                if set(test_class_counts) != set(source_plan.class_order):
                    raise ValueError(
                        f"{pack}/{test_date}: paired outer TEST does not contain all seven classes: {dict(test_class_counts)}."
                    )
                if set(train_ids_by_sensor["A"]) & set(paired_test_ids):
                    raise ValueError(f"{pack}/{test_date}: A train/test ID overlap.")
                if set(train_ids_by_sensor["B"]) & set(paired_test_ids):
                    raise ValueError(f"{pack}/{test_date}: B train/test ID overlap.")
                if set(train_ids_by_sensor["A"]) != set(train_ids_by_sensor["B"]):
                    # Training source rows are sensor-specific; record the difference, do not force equality.
                    train_sensor_delta = {
                        "only_A": sorted(set(train_ids_by_sensor["A"]) - set(train_ids_by_sensor["B"])),
                        "only_B": sorted(set(train_ids_by_sensor["B"]) - set(train_ids_by_sensor["A"])),
                    }
                else:
                    train_sensor_delta = {"only_A": [], "only_B": []}

                scored_set = set(paired_test_ids)
                excluded_test = sorted(set(test_ids_all) - scored_set)
                fold_payload = {
                    "fold_id": f"{pack}_leave_date_{test_date}",
                    "pack": pack,
                    "test_date": test_date,
                    "outer_train_ids_by_sensor": train_ids_by_sensor,
                    "outer_train_class_counts_by_sensor": train_class_counts,
                    "outer_test_all_source_ids": test_ids_all,
                    "outer_test_paired_ready_ids": paired_test_ids,
                    "outer_test_class_counts": dict(sorted(test_class_counts.items())),
                    "outer_test_excluded_ids": excluded_test,
                    "outer_test_count": len(paired_test_ids),
                    "train_sensor_eligibility_delta": train_sensor_delta,
                    "train_test_disjoint": True,
                    "same_test_ids_for_A_and_B": True,
                    "all_seven_classes_train_and_test": True,
                }
                pack_fold_rows.append(fold_payload)
                results["folds"].append(fold_payload)

            results["packs"][pack] = {
                "source_ids_after_fixed_exclusions": len(sample_ids),
                "date_groups": dates,
                "date_group_count": len(dates),
                "strict_sync_roster_ids": len(sample_ids),
                "missing_pair_ids": 0,
                "path_mismatches": 0,
                "sensor_A_ready": loaded_by_sensor["A"]["loaded_count"],
                "sensor_A_exclusions": loaded_by_sensor["A"]["excluded_ids"],
                "sensor_A_exclusion_status_counts": loaded_by_sensor["A"]["excluded_status_counts"],
                "sensor_B_ready": loaded_by_sensor["B"]["loaded_count"],
                "sensor_B_exclusions": loaded_by_sensor["B"]["excluded_ids"],
                "sensor_B_exclusion_status_counts": loaded_by_sensor["B"]["excluded_status_counts"],
                "outer_fold_count": len(pack_fold_rows),
                "outer_test_total": sum(row["outer_test_count"] for row in pack_fold_rows),
                "all_folds_have_seven_classes": True,
            }

        if len(results["folds"]) != 12:
            raise ValueError(f"Expected 12 outer folds, got {len(results['folds'])}.")
        results["planned_model_fits"] = 12 * 2 * 3
        results["planned_oof_prediction_sets"] = 12 * 2 * 3 * 2
        results["success"] = True
        results["elapsed_s"] = round(time.perf_counter() - started, 3)
        results["fold_definition_sha256"] = canonical_digest(results["folds"])
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
        print(f"preflight_report: {report_path}", flush=True)
        return 0

    except Exception as exc:
        print(f"PRE-FLIGHT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
