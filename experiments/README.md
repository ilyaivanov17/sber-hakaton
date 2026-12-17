# Журнал экспериментов

Для каждого эксперимента создавать короткий Markdown-файл, например `EXP-001_baseline.md`.

Фиксировать:
- гипотезу;
- данные и направление переноса;
- preprocessing и признаки;
- модель и гиперпараметры;
- способ разбиения;
- seed;
- метрики (balanced accuracy, precision, recall);
- confusion matrix;
- вывод и следующий шаг.

Отрицательные результаты тоже сохранять: они помогают не повторять неудачные варианты.


## Текущие протоколы

- `exp001_baseline_protocol.md` — baseline cross-sensor SVC и same-sensor controls.
- `exp002_temperature_calibrated_classification.md` — проверка влияния train-only температурной калибровки на cross-sensor классификацию.
