# Baseline results

Сюда сохраняются результаты первого воспроизводимого cross-sensor baseline:

- measurement_manifest.csv — один ряд на кандидата-пару файлов, без сырых сенсорных показаний;
- fold_assignments.csv — принадлежность sample_id к TRAIN/TEST в каждом date-blocked fold;
- fold_summary.csv — количество примеров и классов в каждом fold;
- manifest_report.md — сводка подготовленного split;
- далее: feature cache, метрики, confusion matrices и сводный отчёт.

Не коммитить исходные CSV и большие массивы признаков. Сохранять локальные артефакты и добавлять в Git только небольшие агрегированные таблицы/графики.
