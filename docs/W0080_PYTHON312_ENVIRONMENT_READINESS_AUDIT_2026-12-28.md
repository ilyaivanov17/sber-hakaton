# W0080 — аудит готовности Python 3.12 environment

**Дата:** 28.12.2026  
**Статус:** ENVIRONMENT BLOCKED; dependency installation NOT AUTHORIZED / NOT PERFORMED.  
**Область:** только проверка локального интерпретатора, package metadata, файлов окружения и доступного места. Реальные данные проекта не открывались.

## 1. Фактическое состояние Python 3.12

Проверено через явный launcher `py -3.12`:

| Параметр | Фактическое значение |
|---|---|
| Python | 3.12.1 |
| Executable | `C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe` |
| Architecture | 64-bit |
| NumPy | 2.3.4 |
| PyTorch | не установлен |
| pytest | не установлен |

В корне текущего проекта отдельный `.venv` / `venv` / `env` не обнаружен. В pip cache Python 3.12 не обнаружено локального wheel PyTorch; соседние worktree не сканировались рекурсивно. Свободное место на C: — около 96.6 GB.

## 2. Сверка с repository requirements

- `requirements-competition.txt`: Python >=3.11 x64; reference clean environment — Python 3.12.1, torch 2.16.0+cpu, numpy 2.5.5. Документ прямо отмечает, что это не полный pinned lock.
- `requirements-ci.txt`: включает `requirements.txt`, pytest 9.2.0 и torch 2.16.0+cpu.
- Текущий Python 3.12.1 соответствует выбранной версии интерпретатора, но NumPy 2.3.4 отличается от указанного reference 2.5.5; PyTorch и pytest отсутствуют.

## 3. Проверки

- `py -3.12 --version` — PASS (3.12.1).
- `py -3.12 -c "import sys, importlib.util; ..."` — подтвердил, что `torch` отсутствует.
- `py -3.12 -m py_compile` для:
  - `q40_attestation.py`;
  - `q40_annotation_review.py`;
  - `phase_residual_builder.py`;
  - `phase_residual.py`;
  - `test_q40_attestation.py`;
  - `test_phase_residual_builder.py`;
  завершился с exit code 0.
- Unit tests, pytest suite, imports, CUDA/CPU runtime и model/checkpoint loading **не проверены**: нет PyTorch и pytest.

## 4. Решение

Не устанавливать зависимости автоматически: это изменит рабочее окружение и может создать несовместимую комбинацию. До установки нужно определить точный источник PyTorch wheel/index и восстановить reference versions из репозитория/известного успешного run_config. Затем создать отдельное изолированное окружение Python 3.12, не меняя глобальный Python и не затрагивая остальные worktree.

**W0080 result:** Python 3.12 interpreter is present; project runtime environment is NOT READY. Компиляция Python-файлов подтверждена, но она не заменяет runtime tests.

## 5. Ограничения

Никаких пакетов не устанавливалось, файлы окружения не удалялись, другие интерпретаторы не использовались для обхода отсутствующего PyTorch. Source-only training и любые эксперименты не запускались.
