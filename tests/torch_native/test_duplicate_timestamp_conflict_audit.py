from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_duplicate_timestamp_conflicts import (
    audit_duplicate_timestamp_conflicts,
    render_markdown,
)


def _synthetic_columns() -> list[str]:
    required = [
        "Timestamp",
        "UserLabel",
        "Chip_T(R1)",
        "Chip_T(R2)",
        "Chip_T0_C",
        "Chip_T1_C",
        *(f"R{index}" for index in range(1, 18)),
    ]
    bme = ["BME688_T", "BME688_P", "BME688_H", "BME688_timestamp"]
    control = ["Pump", "MFC_set", "Valve 0"]
    remaining = 59 - len(required) - len(bme) - len(control)
    if remaining < 0:
        raise AssertionError("Synthetic schema exceeds 59 columns.")
    fillers = [f"Aux_{index}" for index in range(1, remaining + 1)]
    columns = required + bme + control + fillers
    if len(columns) != 59:
        raise AssertionError(f"Expected 59 synthetic columns, got {len(columns)}.")
    return columns


class TestDuplicateTimestampConflictAudit(unittest.TestCase):
    def test_duplicate_group_conflicts_are_aggregated_without_raw_values(self) -> None:
        columns = _synthetic_columns()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack_dir = root / "Pack_2"
            pack_dir.mkdir()
            relative = "Pack_2/synthetic_duplicate_audit.csv"
            data_path = pack_dir / "synthetic_duplicate_audit.csv"

            def make_row(
                timestamp: str,
                user_label: str,
                *,
                r1: str = "10",
                chip_t0: str = "200",
                bme: str = "30",
                pump: str = "1",
            ) -> list[str]:
                row = {column: "0" for column in columns}
                row["Timestamp"] = timestamp
                row["UserLabel"] = user_label
                row["R1"] = r1
                row["R17"] = "1"
                row["Chip_T(R1)"] = "200"
                row["Chip_T(R2)"] = "201"
                row["Chip_T0_C"] = chip_t0
                row["Chip_T1_C"] = "202"
                row["BME688_T"] = bme
                row["Pump"] = pump
                return [row[column] for column in columns]

            rows = [
                make_row("1000", "воздух, цикл 1"),
                make_row("1000", "воздух, цикл 1"),
                make_row("1001", ""),
                make_row("1001", "аналит, цикл 1", bme="32"),
                make_row("1002", "продувка, цикл 1", r1="12"),
                make_row(
                    "1002",
                    "продувка, цикл 1",
                    r1="13",
                    chip_t0="221",
                    pump="2",
                ),
                make_row("1003", "воздух, цикл 1", bme="34"),
                make_row("1003", "воздух, цикл 1", bme="35", pump="2"),
                make_row("1004", "аналит, цикл 1", r1="15"),
                make_row("1005", "аналит, цикл 1", bme="36"),
                make_row("1005", "продувка, цикл 1", bme="36"),
                make_row("1005", "воздух, цикл 1", bme="36"),
                make_row("bad", "воздух, цикл 1", r1="17"),
            ]
            with data_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerows(rows)

            inventory = {
                "schema_version": 2,
                "inspection_mode": "header_plus_bounded_sample",
                "encoding": "utf-8",
                "files_found": 1,
                "files_accepted": 1,
                "files_rejected": 0,
                "files": [
                    {
                        "relative_path": relative,
                        "status": "header_and_sample_valid",
                        "file_size_bytes": data_path.stat().st_size,
                        "columns": columns,
                    }
                ],
            }
            inventory_path = root / "inventory.json"
            inventory_path.write_text(
                json.dumps(inventory, ensure_ascii=False),
                encoding="utf-8",
            )
            manifest_path = root / "measurement_manifest.csv"
            with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["pack", "run_type", "file_A", "file_B"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "pack": "Pack_2",
                        "run_type": "Analyte_1",
                        "file_A": relative,
                        "file_B": "",
                    }
                )

            report = audit_duplicate_timestamp_conflicts(
                root,
                inventory_path,
                manifest_path=manifest_path,
                expected_accepted_files=1,
                expected_inventory_files=1,
                progress_every=0,
            )
            overall = report["overall"]

            self.assertTrue(report["coverage"]["all_accepted_files_processed"])
            self.assertEqual(report["coverage"]["file_errors"], 0)
            self.assertEqual(report["coverage"]["rows_total"], 13)
            self.assertEqual(report["coverage"]["rows_valid_timestamp"], 12)
            self.assertEqual(report["coverage"]["rows_invalid_timestamp"], 1)
            self.assertEqual(report["coverage"]["unique_timestamps"], 6)
            self.assertEqual(overall["duplicate_groups_total"], 5)
            self.assertEqual(overall["rows_in_duplicate_groups"], 11)
            self.assertEqual(overall["duplicate_rows_removed_by_keep_first"], 6)
            self.assertEqual(overall["identical_userlabel_groups"], 3)
            self.assertEqual(overall["conflicting_userlabel_groups"], 2)
            self.assertEqual(overall["identical_nonblank_userlabel_groups"], 3)
            self.assertEqual(overall["identical_blank_userlabel_groups"], 0)
            self.assertEqual(overall["groups_with_blank_and_nonblank_userlabel"], 1)
            self.assertEqual(overall["groups_with_multiple_distinct_nonblank_userlabels"], 1)
            self.assertEqual(overall["groups_first_row_userlabel_blank"], 1)
            self.assertEqual(overall["groups_first_row_userlabel_nonblank"], 4)
            self.assertEqual(
                overall["groups_keep_first_retains_blank_discards_nonblank"], 1
            )
            self.assertEqual(overall["groups_r1_r17_differ"], 1)
            self.assertEqual(overall["groups_chip_temperature_differ"], 1)
            self.assertEqual(overall["groups_bme688_fields_differ"], 2)
            self.assertEqual(overall["groups_control_fields_differ"], 2)
            self.assertEqual(overall["groups_only_auxiliary_fields_differ"], 1)
            self.assertEqual(overall["groups_only_userlabel_differs"], 1)
            self.assertEqual(
                overall["groups_sensing_fields_identical_any_metadata_differ"], 3
            )
            self.assertEqual(overall["parsed_phase_key_conflict_groups"], 2)
            self.assertEqual(
                overall["group_size_distribution"],
                {"3": 1, "2": 4},
            )
            self.assertEqual(
                overall["pattern_counts"],
                {
                    "r0_chip_temp0_label0_aux0": 1,
                    "r0_chip_temp0_label0_aux1": 1,
                    "r0_chip_temp0_label1_aux0": 1,
                    "r0_chip_temp0_label1_aux1": 1,
                    "r1_chip_temp1_label0_aux1": 1,
                },
            )
            self.assertEqual(report["by_sensor"]["A"]["duplicate_groups_total"], 5)
            self.assertEqual(
                report["by_experiment_class"]["Analyte_1"]["duplicate_groups_total"],
                5,
            )
            self.assertEqual(report["by_pack"]["Pack_2"]["duplicate_groups_total"], 5)
            self.assertEqual(report["timestamp_interval_distribution"]["overall"]["intervals_total"], 5)

            serialized = json.dumps(report, ensure_ascii=False)
            self.assertNotIn("987654.321", serialized)
            self.assertFalse(report["raw_measurement_values_included"])
            markdown = render_markdown(report)
            self.assertIn("duplicate groups", markdown)
            self.assertIn("conflicting UserLabel groups", markdown)


if __name__ == "__main__":
    unittest.main()
