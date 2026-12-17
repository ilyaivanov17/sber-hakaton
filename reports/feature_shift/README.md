# Межсенсорное различие признаков

Сюда загружаются только агрегированные результаты запуска `scripts/mox_feature_shift_diagnostics.py`:

- `report.md`
- `feature_shift_by_channel.csv`
- `feature_shift_by_temperature.csv`
- `feature_shift_masks.csv`
- `feature_shift_errors.csv`

Не загружать сюда сырые CSV и NPZ-кэш из `data/processed/baseline_features/cache/`.

Диагностика описательная: она сравнивает A и B попарно на одних измерениях, использует только общие валидные температурные точки, не обучает модель и не вычисляет калибровку. Не использовать агрегаты по TEST для настройки модели или адаптации.
