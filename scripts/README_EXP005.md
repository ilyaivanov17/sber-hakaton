# EXP-005 session integrity audit

Run from the repository root in Windows CMD:

```cmd
py -m py_compile scripts\mox_exp005_session_integrity.py
py -m unittest tests.test_exp005_session_integrity -v
py scripts\mox_exp005_session_integrity.py --data-root "C:\Users\User\Desktop\Датасеты для хакатона" --out reports\exp005_session_integrity
```

The script reads only the Timestamp column from each raw CSV. It writes metadata-only intervals, chronology gaps, time-gap candidate sessions, fold/session overlap, and embargo class-coverage summaries. Candidate sessions are not confirmed physical sessions. See experiments/exp005_session_integrity_audit.md.
