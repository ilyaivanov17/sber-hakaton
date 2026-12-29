# Install guide — Python 3.12.1 x64 CPU (future release)

> Prepared for a future authorized release. Do not install into the user's global environment; use an isolated venv. Do not run real Source training or Target inference from this guide until owner authorization exists.

## 1. Verify interpreter

```powershell
py -3.12 --version
py -3.12 -c "import sys, platform; print(sys.executable); print(platform.machine())"
```

Expected: Python **3.12.1**, x64/AMD64. Do not use `py -3` because it may select another version.

## 2. Create isolated venv

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install --upgrade pip
.\.venv312\Scripts\python.exe -m pip install -r requirements-ci.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Current canonical pins are in `requirements.txt` / `requirements-ci.txt`; W0085 documents the NumPy 2.5.4 (CI lock) vs 2.5.5 (P5 inference venv) decision. Do not silently mix environments.

## 3. Verify

```powershell
.\.venv312\Scripts\python.exe -m pip check
.\.venv312\Scripts\python.exe -m compileall -q src scripts
.\.venv312\Scripts\python.exe -m pytest -q tests
```

Report exact Python, torch, NumPy, pytest versions and test counts. A clean install PASS is not a CI PASS unless CI actually ran.

## 4. Environment status

- W0080: P5 clean venv Python 3.12.1 x64, torch 2.16.0+cpu, NumPy 2.5.5; 128 focused tests PASS.
- W0085: clean-install attempt/result is recorded in `docs/W0082_W0090_TECHNICAL_COMPLETION_2026-12-28.md`; only claim what was executed.
- Base `py -3.12` has no torch; the documented clean venv is required for runtime.
