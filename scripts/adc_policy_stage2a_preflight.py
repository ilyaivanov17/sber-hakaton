#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fail-closed Stage 2A ADC-policy preflight and raw boundary audit.

Run from the repository root with the project's clean Python environment.
This script only creates new artifacts/adc_policy_audit outputs. It does not
modify tracked source/configuration files, raw data, existing caches, or models.
It does NOT build feature caches or train models.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import os
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

EXPECTED_BRANCH = "exp014-domain-shift"
EXPECTED_HEAD = "45a76d2712d475ab8249d7e0d8b1f876c7c4efe9"
EXPECTED_SOURCE_HASHES = {
    "configs/pt004_provisional_pipeline.json": "a1d1a51aa822382a2e418e267f92a2a801d4c7816147b6e258a7b75f468ac320",
    "configs/p7_adc_exclude.json": "03d8ef31a3f03988830670ffcd993a75650ecabe67b1fbaba44d880736cf2cf1",
}
EXPECTED_FINGERPRINTS = {
    "pt004_adc_policy_clip.json": "91bd6c98d9d1a57fe4b8286c31670f1e5c70d22c1502c4df50b6848fa4eef63c",
    "pt004_adc_policy_exclude_points.json": "956cc6acfe83ad01527ce00b4ca935bb5df16e959e75e498cf70d0ef990c71f8",
}
EXPECTED_PACK_ROWS = {"Pack_2": 415, "Pack_4": 635}
CHANNELS = ("R1", "R2", "R11", "R12")
STATUS_NAMES = ("valid", "missing", "invalid", "below_adc_min", "above_adc_max")


def run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_relative_file(data_root: Path, relative: str, label: str) -> Path:
    raw = str(relative or "").strip()
    if not raw:
        raise RuntimeError(f"Empty {label} path in paired manifest.")
    rel = PurePosixPath(raw.replace("\\", "/"))
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise RuntimeError(f"Unsafe/non-relative {label} path: {raw!r}")
    candidate = (data_root / Path(*rel.parts)).resolve()
    try:
        candidate.relative_to(data_root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"{label} resolves outside data root: {raw!r}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Missing {label} file: {candidate}")
    return candidate


def parse_bool(value: str) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def recursive_differences(a: Any, b: Any, prefix: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        keys = sorted(set(a) | set(b))
        for key in keys:
            path = f"{prefix}.{key}" if prefix else key
            if key not in a:
                out.append({"path": path, "policy_a": "<MISSING>", "policy_b": b[key]})
            elif key not in b:
                out.append({"path": path, "policy_a": a[key], "policy_b": "<MISSING>"})
            else:
                out.extend(recursive_differences(a[key], b[key], path))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": prefix, "policy_a": a, "policy_b": b})
        else:
            for i, (left, right) in enumerate(zip(a, b)):
                out.extend(recursive_differences(left, right, f"{prefix}[{i}]"))
    elif a != b:
        out.append({"path": prefix, "policy_a": a, "policy_b": b})
    return out


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=r"C:\Users\User\Desktop\Датасеты для хакатона")
    parser.add_argument("--manifest", default="reports/competition_transfer_7class/measurement_manifest.csv")
    parser.add_argument("--out-root", default="artifacts/adc_policy_audit")
    parser.add_argument(
        "--skip-raw-adc-diagnostics",
        action="store_true",
        help="Skip the expensive raw ADC diagnostics pass (raw CSV normalization, adc_rows, ADC CSV outputs); all other preflight checks remain enabled.",
    )
    args = parser.parse_args()

    repo = Path.cwd().resolve()
    if not (repo / ".git").exists():
        raise RuntimeError("Run this script from the repository root ('.git' not found).")

    out_root = (repo / args.out_root).resolve()
    if out_root.exists():
        raise RuntimeError(f"Refusing to overwrite existing experiment directory: {out_root}")

    data_root = Path(args.data_root).expanduser().resolve()
    manifest_path = (repo / args.manifest).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Raw data root not found: {data_root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Paired manifest not found: {manifest_path}")

    # 0. Git identity and scoped cleanliness.
    branch = run_git(["branch", "--show-current"], repo).stdout.strip()
    head = run_git(["rev-parse", "HEAD"], repo).stdout.strip()
    status_proc = run_git(["status", "--short", "--untracked-files=normal"], repo)
    if status_proc.returncode != 0:
        raise RuntimeError(f"git status failed: {status_proc.stderr}")
    status = status_proc.stdout
    print("=== GIT PREFLIGHT ===")
    print("branch:", branch)
    print("HEAD:", head)
    print("status --short:")
    print(status if status else "<clean>")
    if branch != EXPECTED_BRANCH:
        raise RuntimeError(f"Unexpected branch {branch!r}; expected {EXPECTED_BRANCH!r}.")
    if head != EXPECTED_HEAD:
        raise RuntimeError(f"Unexpected HEAD {head!r}; expected {EXPECTED_HEAD!r}.")

    scoped_paths = [
        "configs/pt004_provisional_pipeline.json",
        "configs/p7_adc_exclude.json",
        "scripts/build_torch_cache.py",
        "src/torch_native/preprocessing",
    ]
    changed_scoped: list[str] = []
    for diff_args in (["diff", "--name-only", "HEAD", "--", *scoped_paths],
                      ["diff", "--cached", "--name-only", "HEAD", "--", *scoped_paths]):
        proc = run_git(diff_args, repo)
        if proc.returncode != 0:
            raise RuntimeError(f"Scoped git diff failed: {proc.stderr}")
        changed_scoped.extend(line.strip() for line in proc.stdout.splitlines() if line.strip())
    changed_scoped = sorted(set(changed_scoped))
    untracked_proc = run_git(["ls-files", "--others", "--exclude-standard", "--", *scoped_paths], repo)
    if untracked_proc.returncode != 0:
        raise RuntimeError(f"Scoped untracked-file check failed: {untracked_proc.stderr}")
    untracked_scoped = [line.strip() for line in untracked_proc.stdout.splitlines() if line.strip()]
    print("scoped tracked changes:", changed_scoped if changed_scoped else "<none>")
    print("scoped untracked files:", untracked_scoped if untracked_scoped else "<none>")
    if changed_scoped or untracked_scoped:
        raise RuntimeError("Preprocessing/config/CLI source differs from expected commit; stop before experiment.")

    # 1. Verify original configuration bytes and JSON semantics.
    source_paths = {
        "A": repo / "configs/pt004_provisional_pipeline.json",
        "B": repo / "configs/p7_adc_exclude.json",
    }
    source_bytes = {key: path.read_bytes() for key, path in source_paths.items()}
    source_objects = {key: json.loads(value.decode("utf-8-sig")) for key, value in source_bytes.items()}
    source_hashes = {key: sha256_bytes(value) for key, value in source_bytes.items()}
    print("=== SOURCE CONFIG SHA-256 (working files) ===")
    print("Policy A:", source_hashes["A"])
    print("Policy B:", source_hashes["B"])

    # Check committed blob bytes independently; Windows checkout line endings may differ.
    committed_hashes = {}
    for key, rel in (("A", "configs/pt004_provisional_pipeline.json"), ("B", "configs/p7_adc_exclude.json")):
        blob = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=repo, capture_output=True)
        if blob.returncode != 0:
            raise RuntimeError(f"Cannot read committed config {rel}: {blob.stderr.decode('utf-8', errors='replace')}")
        committed_hashes[key] = sha256_bytes(blob.stdout)
        committed_obj = json.loads(blob.stdout.decode("utf-8"))
        if committed_obj != source_objects[key]:
            raise RuntimeError(f"Working config JSON differs semantically from HEAD: {rel}")
        if committed_hashes[key] != EXPECTED_SOURCE_HASHES[rel]:
            raise RuntimeError(
                f"Committed config blob hash differs from audited source for {rel}: "
                f"{committed_hashes[key]} != {EXPECTED_SOURCE_HASHES[rel]}"
            )
    print("committed config SHA-256:", committed_hashes)

    if source_objects["A"].get("out_of_range_policy") != "clip":
        raise RuntimeError("Policy A source is not out_of_range_policy=clip.")
    if source_objects["B"].get("out_of_range_policy") != "exclude_points":
        raise RuntimeError("Policy B source is not out_of_range_policy=exclude_points.")

    # Normalize only the approved identifier, then assert that policy is the only difference.
    normalized_a = json.loads(json.dumps(source_objects["A"]))
    normalized_b = json.loads(json.dumps(source_objects["B"]))
    normalized_a["identifier"] = "pt004_adc_policy_controlled_v1"
    normalized_b["identifier"] = "pt004_adc_policy_controlled_v1"
    normalized_diffs = recursive_differences(normalized_a, normalized_b)
    if normalized_diffs != [{"path": "out_of_range_policy", "policy_a": "clip", "policy_b": "exclude_points"}]:
        raise RuntimeError(f"Normalized source configs differ beyond the approved field: {normalized_diffs}")

    # 2. Versions and exact CLI help.
    print("=== RUNTIME ===")
    print("Python:", sys.version.replace("\n", " "))
    try:
        import torch
        print("PyTorch:", torch.__version__)
    except Exception as exc:
        raise RuntimeError(f"Cannot import PyTorch in selected environment: {exc}") from exc

    cli = subprocess.run([sys.executable, "scripts/build_torch_cache.py", "--help"], cwd=repo,
                         text=True, capture_output=True)
    if cli.returncode != 0:
        raise RuntimeError("build_torch_cache.py --help failed:\n" + cli.stderr)
    print("=== BUILD CLI HELP ===")
    print(cli.stdout)

    # 3. Validate paired manifest and raw file inventory before writing outputs.
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise RuntimeError("Paired manifest has no header.")
        required = {"sample_id", "pack", "run_type", "class_label", "measurement_date", "file_A", "file_B"}
        missing_cols = required - set(reader.fieldnames)
        if missing_cols:
            raise RuntimeError(f"Paired manifest missing required columns: {sorted(missing_cols)}")
        fieldnames = list(reader.fieldnames)
        all_rows = list(reader)
    if not all_rows:
        raise RuntimeError("Paired manifest contains no rows.")
    ids = [str(row.get("sample_id", "")).strip() for row in all_rows]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise RuntimeError("Paired manifest contains empty or duplicate sample_id values.")

    pack_rows: dict[str, list[dict[str, str]]] = {}
    for pack in ("Pack_2", "Pack_4"):
        rows = [row for row in all_rows if str(row.get("pack", "")).strip() == pack]
        if "primary_cv_eligible" in fieldnames:
            eligible_rows = [row for row in rows if parse_bool(row.get("primary_cv_eligible", ""))]
        else:
            eligible_rows = rows
        pack_rows[pack] = eligible_rows
        print(f"{pack}: manifest_rows={len(rows)}, selected_primary_cv_rows={len(eligible_rows)}")
        if len(eligible_rows) != EXPECTED_PACK_ROWS[pack]:
            raise RuntimeError(
                f"Unexpected {pack} selected cohort size {len(eligible_rows)}; "
                f"expected {EXPECTED_PACK_ROWS[pack]} from verified paired cohort. Stop and reconcile manifest." 
            )

    # Resolve and hash all A/B files; keep exact source-to-sample mapping.
    raw_inventory: list[dict[str, str]] = []
    resolved_cache: dict[str, tuple[Path, str]] = {}
    for pack, rows in pack_rows.items():
        for row in rows:
            sample_id = row["sample_id"].strip()
            for sensor, field in (("A", "file_A"), ("B", "file_B")):
                relative = row[field].strip()
                path = ensure_relative_file(data_root, relative, f"{pack} {sensor}")
                key = str(path)
                if key not in resolved_cache:
                    resolved_cache[key] = (path, sha256_file(path))
                digest = resolved_cache[key][1]
                raw_inventory.append({
                    "sample_id": sample_id,
                    "pack": pack,
                    "sensor": sensor,
                    "relative_path": relative,
                    "absolute_path": str(path),
                    "size_bytes": str(path.stat().st_size),
                    "sha256": digest,
                })
    unique_source_paths = len(resolved_cache)
    if unique_source_paths != sum(len(rows) * 2 for rows in pack_rows.values()):
        raise RuntimeError("Raw file path reuse detected across sample/sensor rows; investigate paired manifest.")
    print("raw source files found and hashed:", unique_source_paths)

    # 4. Create only the explicitly approved temporary config copies.
    config_dir = out_root / "configs"
    manifests_dir = out_root / "manifests"
    inventory_dir = out_root / "inventory"
    diagnostics_dir = out_root / "diagnostics"
    for folder in (config_dir, manifests_dir, inventory_dir, diagnostics_dir):
        folder.mkdir(parents=True, exist_ok=False)
    (out_root / "build_torch_cache_help.txt").write_text(cli.stdout, encoding="utf-8")

    temp_objects = {
        "pt004_adc_policy_clip.json": normalized_a,
        "pt004_adc_policy_exclude_points.json": normalized_b,
    }
    temp_hashes: dict[str, str] = {}
    for filename, obj in temp_objects.items():
        path = config_dir / filename
        payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
        path.write_bytes(payload)
        temp_hashes[filename] = sha256_bytes(payload)

    # The full structured diff after identifier normalization must contain exactly one path.
    diff_payload = {
        "identifier_normalized_to": "pt004_adc_policy_controlled_v1",
        "differences": normalized_diffs,
        "assertion": "only out_of_range_policy differs",
    }
    write_json(config_dir / "config_diff.json", diff_payload)
    unified = list(difflib.unified_diff(
        json.dumps(normalized_a, ensure_ascii=False, indent=2).splitlines(True),
        json.dumps(normalized_b, ensure_ascii=False, indent=2).splitlines(True),
        fromfile="pt004_adc_policy_clip.json",
        tofile="pt004_adc_policy_exclude_points.json",
    ))
    (config_dir / "config_diff.unified.diff").write_text("".join(unified), encoding="utf-8")

    # Calculate fingerprints using the project's native config loader.
    from src.torch_native.preprocessing.pipeline import load_feature_pipeline_config
    fingerprints: dict[str, str] = {}
    cache_identities: dict[str, str] = {}
    for filename in temp_objects:
        loaded = load_feature_pipeline_config(config_dir / filename)
        fingerprints[filename] = loaded.fingerprint
        cache_identities[filename] = loaded.cache_identity
        if loaded.identifier != "pt004_adc_policy_controlled_v1":
            raise RuntimeError(f"Native loader returned unexpected config identifier for {filename}.")
        if fingerprints[filename] != EXPECTED_FINGERPRINTS[filename]:
            raise RuntimeError(
                f"Native preprocessing fingerprint mismatch for {filename}: "
                f"{fingerprints[filename]} != expected {EXPECTED_FINGERPRINTS[filename]}"
            )
    if fingerprints["pt004_adc_policy_clip.json"] == fingerprints["pt004_adc_policy_exclude_points.json"]:
        raise RuntimeError("Native preprocessing fingerprints unexpectedly match.")

    # 5. Persist pack-specific paired manifests, raw hash inventory and ADC status diagnostics.
    for pack, rows in pack_rows.items():
        manifest_out = manifests_dir / f"{pack.lower()}_paired_manifest.csv"
        with manifest_out.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    inventory_path = inventory_dir / "raw_file_inventory_sha256.csv"
    with inventory_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_inventory[0]))
        writer.writeheader()
        writer.writerows(raw_inventory)

    from src.torch_native.preprocessing.normalization import (
        CHANNEL_NAMES,
        ResistanceStatus,
        normalize_timestamp_groups_csv,
    )
    from src.torch_native.preprocessing.spec import DEFAULT_PREPROCESSING_SPEC

    adc_min = float(DEFAULT_PREPROCESSING_SPEC.adc_min_ohm)
    adc_max = float(DEFAULT_PREPROCESSING_SPEC.adc_max_ohm)
    for config_name in (
        "pt004_adc_policy_clip.json",
        "pt004_adc_policy_exclude_points.json",
    ):
        preprocessing_spec = temp_objects[config_name]["preprocessing_spec"]

        if adc_min != float(preprocessing_spec["adc_min_ohm"]):
            raise RuntimeError(
                f"Raw normalizer ADC min differs from {config_name}."
            )

        if adc_max != float(preprocessing_spec["adc_max_ohm"]):
            raise RuntimeError(
                f"Raw normalizer ADC max differs from {config_name}."
            )
    adc_by_sample_path: Path | None = None
    adc_aggregate_path: Path | None = None
    raw_adc_diagnostics_performed = False
    adc_diagnostics_skip_reason: str | None = None
    if args.skip_raw_adc_diagnostics:
        adc_diagnostics_skip_reason = (
            "--skip-raw-adc-diagnostics requested: skipped normalize_timestamp_groups_csv over all raw CSV files, "
            "adc_rows calculation, and creation of raw_adc_status_by_sample_sensor_channel.csv and "
            "raw_adc_status_aggregate.csv. ADC min/max checks against DEFAULT_PREPROCESSING_SPEC and both controlled "
            "configs were still performed."
        )
        print("Raw ADC diagnostics skipped (--skip-raw-adc-diagnostics); ADC min/max checks still performed.", flush=True)
    else:
        raw_adc_diagnostics_performed = True
        channel_indices = {name: CHANNEL_NAMES.index(name) for name in CHANNELS}
        inventory_map = {(item["sample_id"], item["sensor"]): item for item in raw_inventory}
        adc_rows: list[dict[str, Any]] = []
        parsed_cache: dict[str, Any] = {}
        total_items = len(raw_inventory)
        for position, item in enumerate(raw_inventory, start=1):
            path = Path(item["absolute_path"])
            cache_key = str(path)
            if cache_key not in parsed_cache:
                parsed_cache[cache_key] = normalize_timestamp_groups_csv(
                    path, encoding="utf-8-sig", repair_policy="reject_malformed"
                )
            normalized = parsed_cache[cache_key]
            summary = normalized.summary
            groups = normalized.groups
            for channel in CHANNELS:
                index = channel_indices[channel]
                counts = Counter(group.numeric.resistance_status[index].value for group in groups)
                exact_max = sum(
                    1 for group in groups
                    if group.numeric.resistance_status[index] is ResistanceStatus.VALID
                    and group.numeric.resistance_ohm[index] == adc_max
                )
                valid = counts[ResistanceStatus.VALID.value]
                denominator = len(groups)
                adc_rows.append({
                    "sample_id": item["sample_id"],
                    "pack": item["pack"],
                    "sensor": item["sensor"],
                    "source_file": item["relative_path"],
                    "source_sha256": item["sha256"],
                    "input_rows": summary.input_rows,
                    "valid_timestamp_rows": summary.valid_timestamp_rows,
                    "duplicate_timestamp_rows": summary.duplicate_timestamp_rows,
                    "numeric_timestamp_groups": denominator,
                    "rejected_rows": summary.rejected_rows,
                    "channel": channel,
                    "valid_including_exact_adc_max": valid,
                    "exact_adc_max_subset_of_valid": exact_max,
                    "valid_below_adc_max": valid - exact_max,
                    "missing": counts[ResistanceStatus.MISSING.value],
                    "invalid": counts[ResistanceStatus.INVALID.value],
                    "below_adc_min": counts[ResistanceStatus.BELOW_ADC_MIN.value],
                    "above_adc_max": counts[ResistanceStatus.ABOVE_ADC_MAX.value],
                    "status_denominator_numeric_groups": denominator,
                    "exact_adc_max_fraction": (exact_max / denominator) if denominator else 0.0,
                    "below_adc_min_fraction": (counts[ResistanceStatus.BELOW_ADC_MIN.value] / denominator) if denominator else 0.0,
                    "above_adc_max_fraction": (counts[ResistanceStatus.ABOVE_ADC_MAX.value] / denominator) if denominator else 0.0,
                })
            if position % 50 == 0 or position == total_items:
                print(f"ADC raw diagnostics: {position}/{total_items} files", flush=True)

        adc_path = diagnostics_dir / "raw_adc_status_by_sample_sensor_channel.csv"
        with adc_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(adc_rows[0]))
            writer.writeheader()
            writer.writerows(adc_rows)

        # Compact aggregate table: pipeline numeric timestamp groups (after keep_first).
        aggregate: dict[tuple[str, str, str], Counter] = {}
        for row in adc_rows:
            key = (row["pack"], row["sensor"], row["channel"])
            c = aggregate.setdefault(key, Counter())
            for field in ("valid_including_exact_adc_max", "exact_adc_max_subset_of_valid", "valid_below_adc_max",
                          "missing", "invalid", "below_adc_min", "above_adc_max", "status_denominator_numeric_groups"):
                c[field] += int(row[field])
        aggregate_rows = []
        for (pack, sensor, channel), counts in sorted(aggregate.items()):
            den = counts["status_denominator_numeric_groups"]
            item = {"pack": pack, "sensor": sensor, "channel": channel, **dict(counts)}
            for field in ("exact_adc_max_subset_of_valid", "below_adc_min", "above_adc_max", "missing", "invalid"):
                item[field + "_fraction"] = (counts[field] / den) if den else 0.0
            aggregate_rows.append(item)
        aggregate_path = diagnostics_dir / "raw_adc_status_aggregate.csv"
        with aggregate_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0]))
            writer.writeheader()
            writer.writerows(aggregate_rows)

        adc_by_sample_path = adc_path
        adc_aggregate_path = aggregate_path

    report = {
        "expected_branch": EXPECTED_BRANCH,
        "branch": branch,
        "expected_head": EXPECTED_HEAD,
        "head": head,
        "git_status_before_outputs": status.splitlines(),
        "raw_adc_diagnostics_performed": raw_adc_diagnostics_performed,
        "raw_adc_diagnostics_skip_reason": adc_diagnostics_skip_reason,
        "preflight_result": "PASS" if raw_adc_diagnostics_performed else "PASS_WITH_ADC_DIAGNOSTICS_SKIPPED",
        "scoped_tracked_changes": changed_scoped,
        "scoped_untracked_files": untracked_scoped,
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "raw_data_root": str(data_root),
        "paired_manifest": str(manifest_path),
        "paired_manifest_sha256": sha256_file(manifest_path),
        "manifest_rows_total": len(all_rows),
        "pack_selected_rows": {pack: len(rows) for pack, rows in pack_rows.items()},
        "source_config_working_sha256": source_hashes,
        "source_config_committed_blob_sha256": committed_hashes,
        "temporary_config_sha256": temp_hashes,
        "native_preprocessing_fingerprints": fingerprints,
        "native_cache_identities": cache_identities,
        "normalized_config_differences": normalized_diffs,
        "config_identifier": "pt004_adc_policy_controlled_v1",
        "out_of_range_policies": {"pt004_adc_policy_clip.json": "clip", "pt004_adc_policy_exclude_points.json": "exclude_points"},
        "adc_min_ohm": adc_min,
        "adc_max_ohm": adc_max,
        "unique_raw_files_hashed": unique_source_paths,
        "artifacts": {
            "config_dir": str(config_dir),
            "config_diff_json": str(config_dir / "config_diff.json"),
            "config_diff_unified": str(config_dir / "config_diff.unified.diff"),
            "manifest_dir": str(manifests_dir),
            "raw_inventory": str(inventory_path),
            "adc_status_by_sample": str(adc_by_sample_path) if adc_by_sample_path is not None else None,
            "adc_status_aggregate": str(adc_aggregate_path) if adc_aggregate_path is not None else None,
        },
        "cache_builds_run": False,
        "training_run": False,
    }
    write_json(out_root / "stage2a_preflight_report.json", report)

    # Generate exact four CLI commands. Do not execute them in this preflight script.
    commands = []
    data_root_arg = str(data_root)
    for pack in ("Pack_2", "Pack_4"):
        pack_slug = pack.lower()
        manifest_arg = str(manifests_dir / f"{pack_slug}_paired_manifest.csv")
        for policy, config_file in (("clip", "pt004_adc_policy_clip.json"), ("exclude_points", "pt004_adc_policy_exclude_points.json")):
            out = out_root / "cache" / pack_slug / policy
            commands.append(
                f'"{sys.executable}" scripts\\build_torch_cache.py '
                f'--data-root "{data_root_arg}" --manifest "{manifest_arg}" '
                f'--config "{config_dir / config_file}" --out "{out}" --progress-every 50'
            )
    commands_text = "\n\n".join(commands) + "\n"
    (out_root / "cache_build_commands.cmd.txt").write_text(commands_text, encoding="utf-8")
    status_after = run_git(["status", "--short", "--untracked-files=normal"], repo)
    if status_after.returncode != 0:
        raise RuntimeError(f"Final git status failed: {status_after.stderr}")
    report["git_status_after_outputs"] = status_after.stdout.splitlines()
    write_json(out_root / "stage2a_preflight_report.json", report)

    print("=== CONFIG VALIDATION ===")
    print("Normalized diff:", json.dumps(normalized_diffs, ensure_ascii=False))
    print("Temporary SHA-256:", json.dumps(temp_hashes, ensure_ascii=False, indent=2))
    print("Native fingerprints:", json.dumps(fingerprints, ensure_ascii=False, indent=2))
    print("Cache identities:", json.dumps(cache_identities, ensure_ascii=False, indent=2))
    print("=== OUTPUTS ===")
    print("Experiment root:", out_root)
    print("Preflight report:", out_root / "stage2a_preflight_report.json")
    if adc_by_sample_path is not None and adc_aggregate_path is not None:
        print("ADC aggregate:", adc_aggregate_path)
        print("ADC sample-level:", adc_by_sample_path)
    else:
        print("ADC aggregate: skipped (not created; raw_adc_diagnostics_performed=false)")
        print("ADC sample-level: skipped (not created; raw_adc_diagnostics_performed=false)")
    print("Raw inventory:", inventory_path)
    print("Build commands (NOT executed):", out_root / "cache_build_commands.cmd.txt")
    print("=== FOUR CACHE COMMANDS (NOT EXECUTED) ===")
    print(commands_text)
    if raw_adc_diagnostics_performed:
        print("PREFLIGHT_RESULT=PASS; cache builds and model training were not run.")
    else:
        print("PREFLIGHT_RESULT=PASS_WITH_ADC_DIAGNOSTICS_SKIPPED; cache builds and model training were not run.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PREFLIGHT_RESULT=STOP: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(2)
