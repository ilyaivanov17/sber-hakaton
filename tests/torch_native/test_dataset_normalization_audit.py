from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.inspect_torch_normalized_csv import (
    audit_full_dataset,
    render_full_audit_markdown,
)


class TestFullDatasetNormalizationAudit(unittest.TestCase):
    def _write_inputs(self, root: Path, *, include_bad_file: bool = False):
        data_root = root / "dataset"
        pack_dir = data_root / "Pack_1"
        pack_dir.mkdir(parents=True)
        good_relative = "Pack_1/exp150_Analyte_1_2026-10-06_12-00-00.csv"
        good_path = data_root / Path(*good_relative.split("/"))
        good_content = (
            "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C,R1,R2\n"
            '1000,"воздух,1",1,200,202,987654.321,\n'
            '1001,"аналит,1",1,201,203,bad,\n'
            '1002,"продувка,1",1,202,204,12,\n'
            '1002,"air,1",1,203,205,15,\n'
            'bad,"air,1",1,204,206,,\n'
        )
        good_path.write_text(good_content, encoding="utf-8")
        columns = [
            "Timestamp", "UserLabel", "Cycle", "Chip_T0_C", "Chip_T1_C", "R1", "R2"
        ]
        entries = [{
            "relative_path": good_relative,
            "status": "header_and_sample_valid",
            "file_size_bytes": good_path.stat().st_size,
            "column_count": len(columns),
            "columns": columns,
            "sample_records_limit": 25,
            "sample_records_scanned": 5,
            "sample_data_rows": 5,
            "sample_blank_rows": 0,
            "sample_reached_eof": True,
        }]

        if include_bad_file:
            bad_relative = "Pack_1/exp150_Analyte_1_2026-10-06_12-01-00.csv"
            bad_path = data_root / Path(*bad_relative.split("/"))
            bad_path.write_text(
                "Timestamp,UserLabel,Chip_T0_C,Chip_T1_C\n"
                "1000,air,200\n",
                encoding="utf-8",
            )
            entries.append({
                "relative_path": bad_relative,
                "status": "header_and_sample_valid",
                "file_size_bytes": bad_path.stat().st_size,
                "column_count": 4,
                "columns": ["Timestamp", "UserLabel", "Chip_T0_C", "Chip_T1_C"],
                "sample_records_limit": 25,
                "sample_records_scanned": 1,
                "sample_data_rows": 1,
                "sample_blank_rows": 0,
                "sample_reached_eof": True,
            })

        inventory_path = root / "inventory.json"
        inventory_path.write_text(
            json.dumps({
                "schema_version": 2,
                "inspection_mode": "header_plus_bounded_sample",
                "encoding": "utf-8",
                "pattern": "*.csv",
                "sample_records_per_file": 25,
                "full_file_validation": False,
                "files_found": len(entries),
                "files_accepted": len(entries),
                "files_rejected": 0,
                "total_file_size_bytes": sum(x["file_size_bytes"] for x in entries),
                "files": entries,
            }),
            encoding="utf-8",
        )

        manifest_path = root / "measurement_manifest.csv"
        with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "sample_id", "pack", "exp_A", "exp_B", "run_type",
                    "class_label", "file_A", "file_B",
                ],
            )
            writer.writeheader()
            writer.writerow({
                "sample_id": "Pack_1__Analyte_1__20261006_120000",
                "pack": "Pack_1",
                "exp_A": "exp150",
                "exp_B": "exp151",
                "run_type": "Analyte_1",
                "class_label": "Pack_1::Analyte_1",
                "file_A": good_relative.replace("/", "\\"),
                "file_B": "",
            })

        protocol_path = root / "competition_transfer_protocol.json"
        protocol_path.write_text(
            json.dumps({
                "classes": [
                    "air", "Analyte_1", "Analyte_2", "Analyte_3",
                    "Analyte_4", "Analyte_5", "Analyte_6",
                ]
            }),
            encoding="utf-8",
        )
        return data_root, inventory_path, manifest_path, protocol_path, good_relative

    def _audit(self, data_root, inventory_path, manifest_path, protocol_path, expected):
        return audit_full_dataset(
            data_root,
            inventory_path,
            manifest_path=manifest_path,
            protocol_path=protocol_path,
            expected_accepted_files=expected,
            expected_inventory_files=expected,
            progress_every=0,
        )

    def test_audits_row_denominators_channels_phases_and_manifest_separately(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root, inventory, manifest, protocol, relative = self._write_inputs(
                Path(directory)
            )
            report = self._audit(data_root, inventory, manifest, protocol, 1)
            item = report["files"][0]

            self.assertEqual(item["relative_path"], relative)
            self.assertEqual(item["status"], "normalized_with_rejected_rows")
            self.assertEqual(item["pack"], "Pack_1")
            self.assertEqual(item["experiment_class"], "Analyte_1")
            self.assertEqual(item["manifest_class_label"], "Pack_1::Analyte_1")
            self.assertEqual(item["sensor_experiment_id"], "exp150")

            self.assertEqual(item["physical_file_lines_including_header"], 6)
            self.assertEqual(item["logical_data_records"], 5)
            self.assertEqual(
                report["overall"]["physical_file_lines_including_headers"],
                6,
            )
            self.assertEqual(item["valid_timestamp_rows"], 4)
            self.assertEqual(item["invalid_timestamp_rows"], 1)
            self.assertEqual(item["duplicate_timestamp_rows"], 1)
            self.assertEqual(
                report["overall"]["unique_valid_timestamp_rows"],
                3,
            )
            self.assertEqual(item["accepted_rows"], 3)
            self.assertEqual(item["rejected_rows"], 1)
            self.assertTrue(item["row_accounting"]["row_partition_ok"])
            self.assertTrue(item["row_accounting"]["timestamp_partition_ok"])
            self.assertEqual(item["rejected_by_reason"], {"invalid_timestamp": 1})
            self.assertEqual(
                item["rejected_row_details"][0]["message"],
                "Timestamp is missing or is not a finite number of Unix milliseconds.",
            )

            phases = item["phase_cycle"]
            self.assertEqual(phases["phase_distribution"]["air"], 1)
            self.assertEqual(phases["phase_distribution"]["analyte"], 1)
            self.assertEqual(phases["phase_distribution"]["purge"], 1)
            self.assertEqual(phases["cycle_distribution"], {"1": 3})
            self.assertEqual(phases["phase_cycle_group_count"], 3)
            self.assertEqual(
                [x["phase_label"] for x in phases["phase_cycle_group_order"]],
                ["air", "analyte", "purge"],
            )
            # phase air remains an internal phase; experiment_class comes from manifest.
            self.assertEqual(item["experiment_class"], "Analyte_1")
            self.assertNotEqual(item["experiment_class"], "air")

            r1 = item["channels"]["R1"]
            self.assertEqual(r1["raw"]["denominator_data_records"], 5)
            self.assertEqual(r1["raw"]["valid_numeric"], 3)
            self.assertEqual(r1["raw"]["missing"], 1)
            self.assertEqual(r1["raw"]["invalid"], 1)
            self.assertAlmostEqual(r1["raw"]["coverage_pct"], 60.0)
            self.assertEqual(r1["accepted"]["denominator_accepted_records"], 3)
            self.assertEqual(r1["accepted"]["valid_numeric"], 2)
            self.assertEqual(r1["accepted"]["invalid"], 1)
            self.assertAlmostEqual(r1["accepted"]["coverage_pct"], 66.666667)

            r2 = item["channels"]["R2"]
            self.assertEqual(r2["availability"], "all_missing")
            self.assertEqual(r2["raw"]["denominator_data_records"], 5)
            self.assertEqual(r2["raw"]["missing"], 5)
            self.assertEqual(item["channels"]["R3"]["header_column_present"], False)

            self.assertTrue(report["completion"]["accepted_files_attempted_exactly_once"])
            self.assertTrue(report["completion"]["all_inventory_entries_accounted"])
            self.assertTrue(report["readiness"]["audit_coverage_complete"])
            self.assertTrue(report["readiness"]["all_accepted_files_normalized"])
            self.assertTrue(report["readiness"]["all_row_accounting_checks_pass"])
            self.assertEqual(report["manifest"]["accepted_inventory_files_matched_to_manifest"], 1)

            self.assertEqual(
                phases["phase_cycle_group_order"][0]["group_label"],
                "воздух",
            )
            markdown = render_full_audit_markdown(report)
            self.assertIn("## 1. Общая статистика", markdown)
            self.assertIn("## 5. Покрытие каналов R1–R17", markdown)
            self.assertIn("Accepted coverage", markdown)
            self.assertIn(
                "All read files match inventory file size and header: **True**",
                markdown,
            )

            serialized = json.dumps(report, ensure_ascii=False)
            self.assertNotIn("987654.321", serialized)
            self.assertFalse(report["raw_measurement_values_included"])

        # More than one cycle creates more than three (phase, cycle) groups.
        # This is expected, and must not be flagged as an abnormal group count.
        with tempfile.TemporaryDirectory() as directory:
            data_root, inventory, manifest, protocol, relative = self._write_inputs(
                Path(directory)
            )
            data_file = data_root / Path(*relative.split("/"))
            data_file.write_text(
                "Timestamp,UserLabel,Cycle,Chip_T0_C,Chip_T1_C,R1,R2\\n"
                '1000,"воздух,1",1,200,202,10,20\\n'
                '1001,"аналит,1",1,201,203,11,21\\n'
                '1002,"продувка,1",1,202,204,12,22\\n'
                '1003,"воздух,2",2,203,205,13,23\\n'
                '1004,"аналит,2",2,204,206,14,24\\n'
                '1005,"продувка,2",2,205,207,15,25\\n',
                encoding="utf-8",
            )
            inventory_data = json.loads(inventory.read_text(encoding="utf-8"))
            inventory_data["files"][0]["file_size_bytes"] = data_file.stat().st_size
            inventory_data["files"][0]["sample_records_scanned"] = 6
            inventory_data["files"][0]["sample_data_rows"] = 6
            inventory.write_text(json.dumps(inventory_data), encoding="utf-8")
            report = self._audit(data_root, inventory, manifest, protocol, 1)
            item = report["files"][0]
            self.assertEqual(item["phase_cycle"]["phase_cycle_group_count"], 6)
            self.assertEqual(item["phase_cycle"]["cycle_distribution"], {"1": 3, "2": 3})
            self.assertEqual(item["phase_cycle"]["incomplete_cycles"], [])
            self.assertNotIn("fewer_phase_cycle_groups_than_expected_phases", item["flags"])
            self.assertNotIn("more_phase_cycle_groups_than_expected_phases", item["flags"])
            self.assertEqual(report["problem_files"], [])

    def test_file_level_error_is_reported_and_not_hidden_by_success_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root, inventory, manifest, protocol, _ = self._write_inputs(
                Path(directory), include_bad_file=True
            )
            report = self._audit(data_root, inventory, manifest, protocol, 2)
            self.assertEqual(report["completion"]["accepted_files_attempted"], 2)
            self.assertEqual(report["completion"]["accepted_files_with_file_errors"], 1)
            self.assertEqual(report["completion"]["accepted_files_successfully_normalized"], 1)
            self.assertTrue(report["readiness"]["audit_coverage_complete"])
            self.assertFalse(report["readiness"]["all_accepted_files_normalized"])
            self.assertEqual(report["file_errors"][0]["status"], "normalization_error")


    def test_detects_header_changed_since_bounded_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root, inventory, manifest, protocol, _ = self._write_inputs(
                Path(directory)
            )
            payload = json.loads(inventory.read_text(encoding="utf-8"))
            payload["files"][0]["columns"][-1] = "R2_stale_inventory_name"
            inventory.write_text(json.dumps(payload), encoding="utf-8")
            report = self._audit(data_root, inventory, manifest, protocol, 1)
            item = report["files"][0]
            self.assertFalse(item["header_matches_inventory"])
            self.assertIn("header_changed_since_inventory", item["flags"])
            self.assertEqual(
                report["inventory"]["files_with_header_changed_since_inventory"],
                1,
            )
            self.assertEqual(
                report["inventory"]["actual_header_schema_variant_count_from_full_pass"],
                1,
            )
            self.assertFalse(
                report["readiness"][
                    "all_successfully_read_files_match_inventory_size_and_header"
                ]
            )
            markdown = render_full_audit_markdown(report)
            self.assertIn(
                "Files with inventory snapshot mismatch: **1**",
                markdown,
            )

    def test_duplicate_inventory_paths_are_rejected_before_processing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root, inventory, manifest, protocol, _ = self._write_inputs(
                Path(directory)
            )
            payload = json.loads(inventory.read_text(encoding="utf-8"))
            payload["files"].append(dict(payload["files"][0]))
            payload["files_found"] += 1
            payload["files_accepted"] += 1
            inventory.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate relative paths"):
                self._audit(data_root, inventory, manifest, protocol, 2)


if __name__ == "__main__":
    unittest.main()
