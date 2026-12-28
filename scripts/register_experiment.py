#!/usr/bin/env python3
"""Create a reproducibility passport; never execute an experiment."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, re, subprocess, sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

SECRET = ("password", "passwd", "secret", "token", "api_key", "apikey", "credential", "private_key")
METHODS = {f"M{i}" for i in range(6)}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def sanitize(value, key=""):
    if any(s in key.casefold() for s in SECRET):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): sanitize(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value

def git_state(root):
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                                  text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain")
    return {"commit_sha": run("rev-parse", "HEAD"),
            "working_tree_dirty": None if status is None else bool(status)}

def resolve_inputs(root, selections):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    found = set()
    for selection in selections:
        p = selection if selection.is_absolute() else root / selection
        if p.is_symlink():
            raise ValueError(f"symlink input rejected: {p}")
        p = p.resolve(strict=True)
        try:
            p.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"input outside --data-root: {selection}") from exc
        if p.is_file():
            found.add(p)
        elif p.is_dir():
            for child in p.rglob("*"):
                if child.is_symlink():
                    raise ValueError(f"symlink inside input directory: {child}")
                if child.is_file():
                    found.add(child.resolve(strict=True))
        else:
            raise ValueError(f"not a regular file or directory: {p}")
    if not found:
        raise ValueError("no input files selected")
    return sorted(found, key=lambda p: p.relative_to(root).as_posix().casefold())

def build_manifest(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.experiment_id):
        raise ValueError("invalid experiment ID")
    if args.method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    if not args.pack.strip():
        raise ValueError("pack must be non-empty")
    root = args.data_root.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    config_bytes = config_path.read_bytes()
    raw = config_bytes.decode("utf-8")
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError("config JSON must contain an object")
    files = resolve_inputs(root, args.input)
    inputs = [{"relative_path": p.relative_to(root).as_posix(),
               "size_bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]
    try:
        config_display = config_path.relative_to(args.project_root.resolve()).as_posix()
    except ValueError:
        config_display = config_path.name
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "pytest"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": 1, "record_type": "experiment_registration",
        "status": "REGISTERED_NOT_EXECUTED", "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": {"id": args.experiment_id, "method": args.method, "pack": args.pack,
                       "seed": args.seed, "split_id": args.split_id},
        "configuration": {"relative_path": config_display,
                          "sha256": hashlib.sha256(config_bytes).hexdigest(),
                          "sanitized_values": sanitize(config)},
        "inputs": inputs, "input_file_count": len(inputs),
        "code": git_state(args.project_root.resolve()),
        "environment": {"python": sys.version.split()[0],
                        "implementation": platform.python_implementation(),
                        "platform": platform.platform(), "distributions": packages},
        "limitations": [
            "Registration only: no preprocessing, training, inference, evaluation or metric calculation.",
            "Input files are hashed byte-for-byte; raw sensor values are not embedded.",
            "Secret-like config keys are redacted; config hash covers the original file.",
            "Dirty state is recorded but uncommitted changes are not snapshotted.",
            "This manifest does not authorize Target access or bypass W0036/W0045."
        ]
    }

def write_new_manifest(path, manifest):
    path = path.expanduser().absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--method", choices=sorted(METHODS), required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--input", type=Path, action="append", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--seed", type=int)
    p.add_argument("--split-id")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    output, root = a.output.expanduser().resolve(), a.data_root.expanduser().resolve()
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        p.error("--output must be outside --data-root")
    try:
        manifest = build_manifest(a)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception as exc:
        print(f"REGISTRATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"Registered {a.experiment_id}: {manifest['input_file_count']} inputs; {manifest['status']}")
    print(f"Manifest: {output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
