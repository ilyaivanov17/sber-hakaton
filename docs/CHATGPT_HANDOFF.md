# ChatGPT handoff — Sber hackathon MOX

Этот файл — короткая точка входа для продолжения работы в новом чате. Перед любыми изменениями сначала прочитать этот файл, `AGENTS.md`, `docs/PROJECT_STATUS.md` и документ текущего эксперимента.

## Проект
- Репозиторий: `ilyaivanov17/sber-hakaton`.
- Основная рабочая ветка экспериментов: `exp011-model-development`.
- Основная задача: улучшить классификацию MOX-переноса между сенсорами A/B.
- Общаться с пользователем по-русски, кратко. Пользователь работает в Windows CMD.
- Команды давать по одной, в отдельных блоках. Не просить длинные описания и повторную отправку файлов, если они уже есть в GitHub.

## Обязательные правила экспериментов
- Сначала изучить `AGENTS.md`; его правила приоритетны.
- Не менять `main` и не смешивать экспериментальные ветки без необходимости.
- Не смешивать классы/метки разных Pack: метки Pack-scoped.
- Единица наблюдения — отдельное измерение/sample.
- Основной outer CV: leave-one-acquisition-date-out внутри Pack; пары A/B остаются в одном временном блоке.
- Все scaler, selector, classifier и параметры fit только на TRAIN.
- TEST labels нельзя использовать для подбора параметров, отбора признаков, preprocessing, threshold или правил.
- A→B и B→A — отдельные задачи; A→A и B→B — диагностические контроли.
- Target unlabeled adaptation разрешена только если это соответствует правилам организатора.
- Не утверждать, что preprocessing совпадает с официальным notebook, пока это не проверено.
- Не загружать raw CSV, NPZ, cache и sample-level predictions в GitHub. Публиковать только проверенные компактные агрегаты.

## Текущее состояние
### EXP-010
Аудит ошибок завершён; результаты и ограничения описаны в `experiments` и `docs/PROJECT_STATUS.md`. Top-2 channel selection — исследовательский кандидат, не production baseline.

### EXP-011 — полный запуск завершён
Локальный output: `reports/exp011_model_development_v2/`.
- 12/12 outer folds.
- 384 metric rows.
- 78,048 prediction rows.
- 144 tuning rows.
- 0 fold errors.
- Baseline parity: 48 строк SVC_RBF, max |delta| = 0.0.
- Smoke: 32 metric rows, 4,640 predictions, 12 tuning rows, 0 fold errors, 4 baseline parity rows, max |delta| = 0.0.
- Все 74 unit tests прошли; focused EXP-011 tests — 8/8.
- Компиляция скрипта и теста прошла.
- LinearSVC продолжает выдавать ConvergenceWarning. Рассматривать его как вспомогательный/неустойчивый кандидат; не делать на нём основной вывод без отдельного решения. Не скрывать предупреждения.
- Полный результат пока локальный; агрегированные отчёты ещё нужно проверить и опубликовать в GitHub.

## Следующий шаг
1. Получить из GitHub актуальные `AGENTS.md`, `docs/PROJECT_STATUS.md`, этот файл и `experiments/exp011_model_development.md`.
2. Проверить локальные артефакты EXP-011: `metrics_summary.csv`, `metrics_by_fold.csv`, `tuning_by_fold.csv`, `confusion_matrix.csv`, `selected_channels_by_fold.csv`, `fold_errors.csv`, `report.md`.
3. Проверить counts, baseline parity, отсутствие fold errors, корректность дат inner/outer folds и отсутствие утечек.
4. Сформулировать сравнение моделей по Pack, направлению A→B/B→A и feature variant. Не выбирать победителя только по общей средней метрике.
5. Обновить `docs/PROJECT_STATUS.md` и `experiments/exp011_model_development.md`; добавить только проверенные агрегированные результаты в ветку `exp011-model-development`.
6. Затем предложить следующий конкретный эксперимент по результатам, не возвращаясь к широким диагностикам без причины.

## Рабочий Git workflow (Windows CMD)
Проверить ветку и изменения:
```bat
git branch --show-current
git status --short
git log -5 --oneline
```

Обновить рабочую ветку:
```bat
git switch exp011-model-development
git pull
```

После изменения файлов:
```bat
git diff --check
git status --short
```

Добавлять файлы явно, не использовать `git add .`:
```bat
git add docs/PROJECT_STATUS.md experiments/exp011_model_development.md
git commit -m "Document EXP-011 results"
git push
```

Перед commit проверить список staged:
```bat
git diff --cached --name-only
```

Не удалять и не добавлять старые untracked report artifacts автоматически. Не загружать `predictions.csv`, raw data, NPZ или cache.

## Как работать с пользователем
- Давать только ближайшие необходимые команды, не длинные инструкции.
- Для проверки просить короткий вывод команд или commit/push в GitHub; если отчёты доступны в репозитории — читать их напрямую.
- Не просить присылать большие CSV/логи в чат.
- Не заявлять, что команда/тест/эксперимент прошёл, пока пользователь не показал результат или инструмент не подтвердил его.
- При изменениях сначала делать отдельную экспериментальную ветку/коммит, не менять `main`.
