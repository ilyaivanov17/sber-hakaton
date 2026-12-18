# ChatGPT handoff — Sber hackathon MOX

Этот файл — точка входа для продолжения проекта в новом чате. Перед изменениями прочитать этот файл, `AGENTS.md`, `docs/PROJECT_CONTEXT.md`, `docs/PROJECT_STATUS.md` и документ текущего эксперимента.

## Проект и рабочая среда
- Репозиторий: `ilyaivanov17/sber-hakaton`.
- Рабочая ветка: `exp011-model-development`. Не менять `main`.
- Задача: улучшить классификацию MOX при переносе между сенсорами A/B.
- Общаться по-русски, кратко. Пользователь работает в Windows CMD.
- Давать связанные безопасные read-only команды пакетами по 3–6 штук, чтобы пользователь запускал их подряд и присылал общий вывод. Изменяющие/разрушающие действия (удаление, перезапись, git add/commit/push) проверять отдельно до выполнения. Не просить повторно присылать файлы, уже доступные в GitHub.

## Обязательный протокол
- Не смешивать Pack-scoped классы Analyte_1…Analyte_6.
- Единица наблюдения — отдельное измерение/sample.
- Outer CV — leave-one-acquisition-date-out внутри Pack; парные A/B измерения остаются в одном временном fold.
- Все preprocessing, scaler, selector, гиперпараметры и classifier fit только на соответствующем TRAIN.
- Outer TEST labels не использовать для выбора модели, признаков, preprocessing, threshold или правил.
- A→B и B→A анализировать отдельно; A→A/B→B — диагностические controls.
- Target unlabeled adaptation — только после подтверждения правил организаторов.
- Не утверждать, что реконструированный preprocessing совпадает с официальным notebook, пока это не сверено.
- Не загружать raw CSV, NPZ/cache или sample-level predictions. В GitHub хранить код, протокол и проверенные агрегаты.

## Текущее состояние
### EXP-010
Аудит ошибок завершён. Top-2 channel selection остаётся исследовательским вариантом, не production baseline.

### EXP-011 — полный run проверен и опубликован
- Commit: `70a1f66` на `exp011-model-development`.
- Артефакты: `reports/exp011_model_development_v2/`; опубликованы агрегаты, `predictions.csv` оставлен локально.
- Полный run: 12/12 folds; 384 metric rows; 78,048 predictions; 144 tuning rows; 0 fold errors.
- Smoke: 32 metric rows; 4,640 predictions; 12 tuning rows; 0 errors.
- Все 74 unit tests прошли; focused EXP-011 — 8/8; py_compile прошёл.
- Baseline parity: 48 строк SVC_RBF, max |ΔBA| = 0.
- Confusion matrix: 13,824 cells / 384 groups; каждый fold/direction/variant/model включает шесть true classes.
- Date audit: 0 inner/outer TEST date overlaps. 12 fallback records: 8 ожидаемых Pack_2 (в outer TRAIN только одна дата) и 4 Pack_4 train_top2 (inner top-2 selection failed, recorded fallback).
- 96 channel-selection rows; selection scope = source_sensor_labeled_TRAIN_only; выбранные каналы R1/R2.
- LinearSVC: фиксированный C=1, max_iter=20,000, tol=1e-3, dual=True; ConvergenceWarning оставались в smoke/full run. Не считать его надёжным победителем без отдельной проверки сходимости.

### EXP-011 — краткий результат
- ExtraTrees с `baseline_full` улучшил A→B относительно EXP-001 SVC_RBF на всех 12 outer folds. Средняя BA по Pack: P1 0.2606, P2 0.2070, P3 0.2659, P4 0.1822.
- Для B→A ExtraTrees неоднороден: P1 0.2360, P2 0.1457, P3 0.2473, P4 0.1781; 6 улучшений и 6 ухудшений по outer folds.
- LinearSVC показывает высокие средние BA в B→A, но из-за ConvergenceWarning остаётся только вспомогательным результатом.
- Top-2 не даёт универсального выигрыша; tuned RBF также не даёт устойчивого общего улучшения.
- Ни preprocessing, ни production baseline не менялись. Перенос всё ещё слабый и результаты exploratory.

## Проверка соответствия требованиям организаторов — аудит 18.12.2026

Текстовые извлечения всех трёх официальных документов прочитаны. Подробная матрица требований, текущей реализации, пробелов и вопросов организаторам находится в docs/official/COMPLIANCE_AUDIT_2026-12-18.md.

Ключевые выводы:
- Подробный baseline из конкурсного задания задаёт 168–395 °C, 100 точек, conductance G=1/R, маски и знак компенсации air − p2. Технический слайд показывает противоположный знак p2 − p2_air; сверить с оригинальным example notebook.
- Оригинальный notebooks/example_run.ipynb отсутствует в дереве GitHub. src/preprocessing.py — независимая реконструкция, а не проверенная копия.
- Текущие 12 leave-one-acquisition-date-out folds — внутренний исследовательский протокол; официальные split, BA₁/BA₂, направления и агрегация должны быть подтверждены организаторами.
- Не подтверждены разрешения на unlabeled target data, paired target calibration и target labels.
- Формулировка техтребований называет PyTorch/TensorFlow, тогда как текущие SVC/ExtraTrees реализованы на scikit-learn. Нужно запросить прямое подтверждение допустимости.
- По EXP-011: 12/12 outer folds; 384 metric rows; 78,048 predictions локально; 144 tuning rows; 0 fold errors; SVC parity 48/48, max |ΔBA| = 0. ExtraTrees улучшил A→B на 12/12 внутренних folds, но transfer BA остаётся низкой; B→A неоднороден. Все результаты exploratory.
- По положению до submission все правообладатели должны надлежащим образом подтвердить предоставление лицензии. Условия лицензии широкие: безвозмездная, неисключительная, всемирная, включает коммерческое использование/адаптацию; исключительные права остаются у правообладателей. Сторонние компоненты нужно перечислить.
- GitHub repository проверен как private. Не делать его public и не загружать raw CSV, NPZ/cache или sample-level predictions.

Визуальная постраничная проверка оригинальных PDF в этом проходе не выполнена; аудит основан на текстовых извлечениях. Это не влияет на извлечённые текстовые требования, но схемы и таблицы при необходимости нужно проверить по PDF.

## План до сдачи

Полный план, этапы, критерии завершения и блокеры: docs/official/ROADMAP_TO_SUBMISSION_2026-12-18.md. Текущий этап — найти оригинальный example_run.ipynb/transform classes и проверить содержимое Pack-папок. Пользователь проверил корень папки датасетов и пять ZIP-архивов: в архивах только диагностические отчёты, notebook/preprocessing/transform не найдено.

Пока не запускать EXP-012/CORAL/pseudo-labeling/DANN. После получения оригинального preprocessing провести локальную parity-проверку; параллельно запросить официальные ответы по split/агрегации, target data и scikit-learn. Не передавать закрытые материалы во внешние сервисы/репозитории без подтверждённого разрешения.

## Git workflow (Windows CMD)
Проверить:
```bat
git branch --show-current
git status --short
git log -5 --oneline
```

Обновить:
```bat
git switch exp011-model-development
git pull
```

После локальных изменений:
```bat
git diff --check
git status --short
git diff --cached --name-only
```

Добавлять файлы явно, никогда не использовать `git add .`. Не удалять старые untracked report artifacts автоматически. Не добавлять `predictions.csv`, raw data, NPZ или cache.

## Локальная инвентаризация официального preprocessing — 18.12.2026

Пользователь проверил локальную папку материалов:
- Pack_1: 1 855 CSV; Pack_2: 830 CSV; Pack_3: 2 050 CSV; Pack_4: 1 286 CSV; всего 6 021 файлов, все CSV, не-CSV материалов внутри Pack-папок нет.
- Пять диагностических ZIP из корня папки датасетов содержат CSV/Markdown/JSON отчёты, без notebook и preprocessing/transform кода.
- Точный поиск `example_run.ipynb` и шаблонов preprocessing/transform в Desktop, Downloads и Documents не нашёл оригинальный notebook. Найденная проектная логика — текущая реконструкция, тесты и старая копия проекта; остальные матчи в основном из site-packages/venv.
- Поиск не исчерпывает содержимое всех 704 архивов из Downloads; следующий шаг — проверить только архивы с тематическими именами MOX/hackathon/Skoltech/Sber/dataset. При отсутствии результата прекратить локальный поиск и запросить исходники у организаторов.
- Не открывать и не коммитить raw CSV; не распаковывать архивы массово. До получения official transform-кода не делать parity claim и не менять production preprocessing. EXP-012 и target adaptation остаются отложенными.

План и результаты подробнее: `docs/official/ROADMAP_TO_SUBMISSION_2026-12-18.md`.

## Поиск исходников организаторов — локальная проверка завершена (18.12.2026)

- Pack_1…Pack_4: всего 6 021 файл, все CSV; дополнительных файлов нет.
- Пять диагностических ZIP из корня папки датасетов содержат только CSV/Markdown/JSON отчёты.
- Три тематических архива Downloads `sber-hakaton-main*.zip` — это копии нашего проекта; в них нет оригинального `example_run.ipynb` или transform classes. Четвёртый найденный архив был ложным совпадением по подстроке имени.
- Поиск точного имени notebook и шаблонов preprocess/transform в Desktop/Downloads/Documents нашёл нашу реконструкцию/тесты и сторонние модули из virtualenv, не исходник организаторов.
- Локальный поиск остановлен. Следующее действие пользователя — направить организаторам запрос из `docs/official/ORGANIZER_QUESTIONS_2026-12-18.md`; затем передать ответ в чат. Не загружать выданный оригинальный код в репозиторий без разрешения.
- Не менять `src/preprocessing.py` и не запускать EXP-012/target adaptation до получения исходника/официальных правил.
