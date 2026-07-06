# Планирование в world model с VLM-оценкой в MiniGrid

Демо-проект объединяет компактную RSSM-модель мира, MPC с random shooting и frozen CLIP-скорер текстовой цели. Агент действует в `MiniGrid-Empty-Random-8x8-v0`.

## Что реализовано

- сбор траекторий в MiniGrid;
- обучение Gaussian RSSM на символьных состояниях;
- imagined rollouts в learned world model;
- MPC с 128 кандидатными последовательностями и горизонтом `H = 4`;
- CLIP-оценка будущих RGB-кадров rollout-а;
- три режима: `random`, `wm`, `wm_vlm`;
- сохранение CSV, калибровки VLM и GIF траекторий.

## Запуск в Google Colab

Включите GPU, загрузите архив проекта, распакуйте его и перейдите в папку:

```python
%cd /content/world_model_vlm_minigrid_clean
```

Установите зависимости:

```bash
bash scripts/setup_colab.sh
```

Запустите полный эксперимент:

```bash
bash scripts/run_all.sh configs/default.yaml
```

Последовательно выполняются:

1. сбор 800 эпизодов;
2. обучение RSSM;
3. оценивание `random`, `wm` и `wm_vlm` на 50 одинаковых seed.

## Выходные файлы

После запуска появятся:

```text
artifacts/dataset/                 # собранные траектории
artifacts/checkpoints/rssm.pt      # checkpoint модели
artifacts/eval/results.csv         # результаты по каждому эпизоду
artifacts/eval/summary.csv         # агрегированные метрики
artifacts/eval/vlm_calibration.json
artifacts/eval/actual_*.gif        # реальные траектории
artifacts/eval/imagined_*.gif      # imagined rollout
```

Датасет и checkpoint не включены в репозиторий: они автоматически воспроизводятся командой запуска.

## Итоговые результаты

Использована конфигурация `configs/default.yaml`, включая `vlm_weight: 0.05`.

| Метод | Эпизоды | Success rate | Средняя награда | Средняя длина |
|---|---:|---:|---:|---:|
| Random | 50 | 0.10 | 0.075 | 59.4 |
| WM | 50 | 0.96 | 0.844 | 10.8 |
| WM + VLM | 50 | 0.86 | 0.764 | 15.8 |

Frozen CLIP даёт осмысленный, но слабый сигнал: корреляция VLM-score с близостью к цели равна `0.566`, а разделимость положительных и отрицательных кадров — `0.0074`. Поэтому добавление VLM иногда ухудшает хороший план world model. Это основной failure mode эксперимента.

Финальные материалы находятся в `results/`, краткий отчёт — в `report.pdf`.

## Структура

```text
configs/default.yaml
scripts/
  collect_data.py
  train_world_model.py
  evaluate.py
  run_all.sh
  setup_colab.sh
wm_vlm/
  models/rssm.py
  dataset.py
  envs.py
  planner.py
  vlm.py
results/
report.pdf
requirements.txt
```
