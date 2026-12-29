"""Non-invasive reproducibility guard for real Source-only run directories.

This helper does not train, does not import torch, and does not modify runners.
It closes three gaps observed in M23/M24:

1. a run directory is claimed before launch and an existing non-empty directory
   is refused (no silent overwrite of a previous run);
2. the run manifest records environment, git state, runner/config/input SHA-256
   and explicit ``target_data_used: false``;
3. artifact SHA-256 values (including checkpoints) are sealed and verified.

Usage (Python 3.12.1, from repo root):
  python scripts/team_engineering_run_guard.py prepare --out <new_dir> --runner <runner.py> --input <manifest.csv>
  # ... run the experiment writing only into <new_dir> ...
  python scripts/team_engineering_run_guard.py seal --out <new_dir>
  python scripts/team_engineering_run_guard.py verify --out <new_dir>
  python scripts/team_engineering_run_guard.py selftest
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
MANIFEST_NAME = 'run_manifest.json'
SEAL_NAME = 'artifact_hashes.json'
SUMS_NAME = 'SHA256SUMS.txt'
SEAL_FILES = {SEAL_NAME, SUMS_NAME}
PACKAGES = ('torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'pytest')
ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def run_git(*args: str) -> str | None:
    try:
        proc = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment_payload() -> dict:
    git_head = run_git('rev-parse', 'HEAD')
    git_branch = run_git('rev-parse', '--abbrev-ref', 'HEAD')
    status = run_git('status', '--short')
    dirty_lines = [line for line in (status or '').splitlines() if line.strip()]
    return {
        'python_version': platform.python_version(),
        'python_implementation': platform.python_implementation(),
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'packages': package_versions(),
        'git_head': None if git_head is None else git_head.strip(),
        'git_branch': None if git_branch is None else git_branch.strip(),
        'git_dirty_entry_count': len(dirty_lines),
        'git_dirty_entries_sha256': sha256_json(dirty_lines),
        'git_dirty_entries': dirty_lines[:50],
        'git_status_note': 'working tree may include concurrent agents; dirty list is informational only',
    }


def display_path(path: Path, *, root: Path | None = None) -> str:
    resolved = path.resolve()
    display = str(resolved)
    if root is not None:
        try:
            display = str(resolved.relative_to(root.resolve())).replace('\\', '/')
        except ValueError:
            pass
    return display


def file_record(path: Path, *, root: Path | None = None) -> dict:
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        'kind': 'file',
        'path': display_path(resolved, root=root),
        'size': stat.st_size,
        'sha256': sha256_file(resolved),
    }


def directory_record(path: Path, *, root: Path | None = None) -> dict:
    """Bind a reference directory (e.g. M24 predictions) by a tree digest."""
    resolved = path.resolve()
    records = []
    for entry in sorted(resolved.rglob('*')):
        if entry.is_file():
            records.append({
                'path': str(entry.relative_to(resolved)).replace('\\', '/'),
                'size': entry.stat().st_size,
                'sha256': sha256_file(entry),
            })
    return {
        'kind': 'directory',
        'path': display_path(resolved, root=root),
        'file_count': len(records),
        'size': sum(entry['size'] for entry in records),
        'sha256': sha256_json(records),
    }


def bind_record(path: Path, *, root: Path | None = None) -> dict | None:
    """Return a file or directory binding record; None if the path is missing."""
    if path.is_file():
        return file_record(path, root=root)
    if path.is_dir():
        return directory_record(path, root=root)
    return None


def refuse_overwrite(out: Path, *, allow_empty_existing: bool) -> None:
    if out.exists():
        if not out.is_dir():
            raise SystemExit(f'REFUSE: output path exists and is not a directory: {out}')
        entries = list(out.iterdir())
        if entries:
            raise SystemExit(
                f'REFUSE: output directory already contains {len(entries)} entries; '
                f'use a fresh --out directory (no overwrite): {out}'
            )
        if not allow_empty_existing:
            raise SystemExit(f'REFUSE: output directory already exists (empty): {out}; use a fresh path')


def cmd_prepare(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    refuse_overwrite(out, allow_empty_existing=args.allow_empty_existing)
    runners = [Path(p) for p in (args.runner or [])]
    inputs = [Path(p) for p in (args.input or [])]
    for path in runners:
        if not path.is_file():
            raise SystemExit(f'REFUSE: runner file not found: {path}')
    for path in inputs:
        if not (path.is_file() or path.is_dir()):
            raise SystemExit(f'REFUSE: input file/directory not found: {path}')
    if not runners:
        raise SystemExit('REFUSE: at least one --runner is required so the exact code is bound.')
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema_version': SCHEMA_VERSION,
        'created_utc': utc_now(),
        'label': args.label,
        'note': args.note,
        'out_dir': str(out),
        'out_dir_name': out.name,
        'target_data_used': False,
        'target_access_policy': 'NO Target raw files, feature caches, labels, predictions, calibration or adaptation',
        'overwrite_policy': 'fresh directory required; runner must not overwrite existing artifacts',
        'environment': environment_payload(),
        'runners': [file_record(path, root=ROOT) for path in runners],
        'inputs': [bind_record(path, root=ROOT) for path in inputs],
        'artifacts_sealed': False,
    }
    manifest['manifest_created_digest'] = sha256_json(manifest)
    target = out / MANIFEST_NAME
    if target.exists():
        raise SystemExit(f'REFUSE: manifest already exists: {target}')
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({
        'stage': 'prepared',
        'out': str(out),
        'manifest': str(target),
        'target_data_used': False,
        'runners': [r['path'] for r in manifest['runners']],
        'inputs': [i['path'] for i in manifest['inputs']],
    }, ensure_ascii=False))
    return 0


def cmd_seal(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    manifest_path = out / MANIFEST_NAME
    if not manifest_path.is_file():
        raise SystemExit(f'REFUSE: run manifest missing: {manifest_path}')
    seal_path = out / SEAL_NAME
    sums_path = out / SUMS_NAME
    if seal_path.exists() or sums_path.exists():
        raise SystemExit(f'REFUSE: seal already exists; no overwrite: {seal_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = []
    for path in sorted(out.rglob('*')):
        if not path.is_file():
            continue
        relative = str(path.relative_to(out)).replace('\\', '/')
        if relative in {MANIFEST_NAME, *SEAL_FILES}:
            continue
        files.append(file_record(path, root=out))
    if not files:
        raise SystemExit('REFUSE: no artifact files to seal (only run_manifest.json exists).')
    tree_digest = sha256_json([{'path': f['path'], 'size': f['size'], 'sha256': f['sha256']} for f in files])
    seal = {
        'schema_version': SCHEMA_VERSION,
        'created_utc': utc_now(),
        'run_manifest_sha256': sha256_file(manifest_path),
        'artifact_tree_digest': tree_digest,
        'artifact_count': len(files),
        'total_bytes': sum(f['size'] for f in files),
        'checkpoints': [f['path'] for f in files if f['path'].lower().endswith(('.pt', '.pth', '.ckpt'))],
        'files': files,
    }
    seal_path.write_text(json.dumps(seal, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    sums_path.write_text(''.join(f"{f['sha256']}  {f['path']}\n" for f in files), encoding='utf-8')
    print(json.dumps({
        'stage': 'sealed',
        'out': str(out),
        'artifact_count': len(files),
        'total_bytes': seal['total_bytes'],
        'artifact_tree_digest': tree_digest,
        'checkpoints': seal['checkpoints'],
        'seal': str(seal_path),
    }, ensure_ascii=False))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    manifest_path = out / MANIFEST_NAME
    seal_path = out / SEAL_NAME
    problems: list[str] = []
    warnings: list[str] = []
    if not manifest_path.is_file():
        raise SystemExit(f'FAIL: run manifest missing: {manifest_path}')
    if not seal_path.is_file():
        raise SystemExit(f'FAIL: seal missing: {seal_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    seal = json.loads(seal_path.read_text(encoding='utf-8'))
    if sha256_file(manifest_path) != seal.get('run_manifest_sha256'):
        problems.append('RUN_MANIFEST_CHANGED_AFTER_SEAL')
    if manifest.get('target_data_used') is not False:
        problems.append('TARGET_DATA_USED_FLAG_NOT_FALSE')
    listed = {f['path']: f for f in seal.get('files', [])}
    actual_paths = set()
    for path in out.rglob('*'):
        if not path.is_file():
            continue
        relative = str(path.relative_to(out)).replace('\\', '/')
        if relative in {MANIFEST_NAME, *SEAL_FILES}:
            continue
        actual_paths.add(relative)
        record = listed.get(relative)
        if record is None:
            problems.append(f'UNSEALED_EXTRA_FILE:{relative}')
            continue
        if path.stat().st_size != record['size']:
            problems.append(f'SIZE_MISMATCH:{relative}')
        if sha256_file(path) != record['sha256']:
            problems.append(f'SHA256_MISMATCH:{relative}')
    for relative in sorted(set(listed) - actual_paths):
        problems.append(f'MISSING_ARTIFACT:{relative}')
    # Recompute aggregate digest.
    recomputed = sha256_json([{'path': f['path'], 'size': f['size'], 'sha256': f['sha256']}
                              for f in seal.get('files', [])])
    if recomputed != seal.get('artifact_tree_digest'):
        problems.append('ARTIFACT_TREE_DIGEST_MISMATCH')
    # Recorded runner/input hashes vs current repo state (drift is a warning).
    for kind in ('runners', 'inputs'):
        for record in manifest.get(kind, []):
            path = (ROOT / record['path']).resolve() if not Path(record['path']).is_absolute() else Path(record['path'])
            current = bind_record(path)
            if current is None:
                warnings.append(f'RECORDED_{kind.upper()}_MISSING_NOW:{record["path"]}')
            elif (
                current['sha256'] != record['sha256']
                or current.get('kind') != record.get('kind')
                or current.get('size') != record.get('size')
            ):
                warnings.append(f'RECORDED_{kind.upper()}_HASH_DRIFT_NOW:{record["path"]}')
    report = {
        'stage': 'verified',
        'out': str(out),
        'ok': not problems,
        'artifact_count': len(actual_paths),
        'checkpoints': seal.get('checkpoints', []),
        'problems': problems,
        'warnings': warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


def cmd_selftest(args: argparse.Namespace) -> int:
    """Exercise prepare/seal/verify/no-overwrite/tamper detection on throwaway data."""
    workdir = Path(args.workdir).resolve() if args.workdir else Path(tempfile.mkdtemp(prefix='team_eng_guard_'))
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    run_out = workdir / 'run_001'
    runner = ROOT / 'scripts/run_m24_packlocal_m22_source_cv.py'
    manifest_input = ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_3.csv' if (ROOT / 'data/processed/pt004_7class_pack_manifests/Pack_3.csv').is_file() else ROOT / 'README.md'
    ref_dir = workdir / 'reference_dir'
    ref_dir.mkdir(parents=True)
    (ref_dir / 'reference.csv').write_text('id,value\n1,0.5\n', encoding='utf-8')
    checks: dict[str, bool] = {}

    def call(*argv: str) -> int:
        proc = subprocess.run([sys.executable, str(Path(__file__)), *argv], capture_output=True, text=True, cwd=ROOT)
        return proc.returncode

    checks['prepare_ok'] = call('prepare', '--out', str(run_out), '--label', 'selftest', '--runner', str(runner), '--input', str(manifest_input), '--input', str(ref_dir)) == 0
    # A second run must refuse to reuse the prepared directory.
    checks['prepare_refuses_existing_dir'] = call('prepare', '--out', str(run_out), '--label', 'selftest2', '--runner', str(runner), '--input', str(manifest_input)) != 0
    (run_out / 'metrics.csv').write_text('variant,balanced_accuracy\nM22,0.5\n', encoding='utf-8')
    (run_out / 'predictions').mkdir()
    (run_out / 'predictions' / 'run.csv').write_text('sample_id,true_label,predicted_label\nS1,Pack_3::air,Pack_3::air\n', encoding='utf-8')
    (run_out / 'weights').mkdir()
    (run_out / 'weights' / 'model.pt').write_bytes(b'selftest-not-a-real-checkpoint:' + secrets.token_bytes(16))
    checks['seal_ok'] = call('seal', '--out', str(run_out)) == 0
    checks['seal_refuses_overwrite'] = call('seal', '--out', str(run_out)) != 0
    checks['verify_ok'] = call('verify', '--out', str(run_out)) == 0
    # Tamper detection.
    (run_out / 'metrics.csv').write_text('variant,balanced_accuracy\nM22,0.9\n', encoding='utf-8')
    checks['verify_detects_tamper'] = call('verify', '--out', str(run_out)) != 0
    # Extra unsealed file detection.
    (run_out / 'extra.txt').write_text('x', encoding='utf-8')
    checks['verify_detects_extra_file'] = call('verify', '--out', str(run_out)) != 0
    # Missing artifact detection.
    (run_out / 'weights' / 'model.pt').unlink()
    checks['verify_detects_missing_file'] = call('verify', '--out', str(run_out)) != 0

    ok = all(checks.values())
    print(json.dumps({'selftest': 'PASS' if ok else 'FAIL', 'workdir': str(workdir), 'checks': checks}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description='No-overwrite/manifest/seal/verify guard for real Source-only runs.')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('prepare', help='claim a fresh run directory and write run_manifest.json')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--runner', action='append', default=[], help='runner script to bind by SHA-256 (repeatable)')
    p.add_argument('--input', action='append', default=[], help='input manifest/config to bind by SHA-256 (repeatable)')
    p.add_argument('--label', default='')
    p.add_argument('--note', default='')
    p.add_argument('--allow-empty-existing', action='store_true')
    p.set_defaults(func=cmd_prepare)

    s = sub.add_parser('seal', help='hash all artifacts and write artifact_hashes.json + SHA256SUMS.txt')
    s.add_argument('--out', required=True, type=Path)
    s.set_defaults(func=cmd_seal)

    v = sub.add_parser('verify', help='verify artifact hashes and manifest seal')
    v.add_argument('--out', required=True, type=Path)
    v.set_defaults(func=cmd_verify)

    t = sub.add_parser('selftest', help='throwaway self-test of prepare/seal/verify/tamper detection')
    t.add_argument('--workdir', type=Path, default=None)
    t.set_defaults(func=cmd_selftest)

    args = parser.parse_args()
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
