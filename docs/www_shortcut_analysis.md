# Shortcut `www.`: https://shool vs https://www.shool

Дата: 2026-11-29. Модель: `models/phishguard_gpu_03`. Данные: только **train** (обучение) и **val** (сравнение); calib — только для распределения признака; **test не читался**.

## Симптом

| URL | p(phishing), калибр. | решение | SHAP `host_has_www` |
|---|---|---|---|
| `https://shool` | 0.9983 | phishing | значение 0, **+8.03** |
| `https://www.shool` | 0.0176 | legitimate | значение 1, −1.96 |

На экране было `host_has_www = ні` (укр. «нет»), что читалось как `hi`.

## Что проверено: SHAP/API не врут

- `model.feature_names_` == `metadata.feature_names` == `FEATURE_NAMES` (53, тот же порядок); `cat_features` == `['tld']` (индекс 38) в metadata, модели и экстракторе; классы `[0, 1]`.
- `ModelBundle.make_pool()` выбирает колонки по именам `feature_names` → порядок не зависит от DataFrame.
- `predictor.analyze()` подаёт **один и тот же** DataFrame в `predict_scores` и `explain_local`; значения в объяснении берутся из него по имени.
- Аддитивность: `base + ΣSHAP` = `logit(p_raw)` с точностью 1e-12 для обоих URL.
- Пересчёт признаков из сырых URL для 3000 случайных строк parquet (train/val/calib) — 0 расхождений с тем, на чём училась модель.
- Значения: `https://shool` → `host_has_www=0, tld='none', host_length=5`; `https://www.shool` → `1, 'none', 9`.

**Вывод: значения на экране верны; модель действительно так считает.**

## Причина — label leak в PhiUSIIL

| split | legit с www | legit без www | phish с www | phish без www | P(phish \| без www) |
|---|---|---|---|---|---|
| train | 94 368 | **0** | 27 819 | 39 863 | **1.0000** |
| calib | 13 480 | **0** | 4 045 | 5 623 | **1.0000** |
| val | 13 480 | **0** | 4 060 | 5 609 | **1.0000** |

100 % легитимных URL набора имеют `www.`. Отсутствие `www.` — детерминированный признак фишинга в данных, но не в реальности (`github.com`, `kpi.ua`, `en.wikipedia.org`…).

## Ablation (train → обучение; ES — 10 % доменов train; val → сравнение)

Параметры = `best_params` продакшн-модели, CPU, seed 42, порог 0.5. Скрипт: `experiments/www_ablation.py`; результаты: `results/www_ablation/`.

| вариант | признаков | ROC-AUC | PR-AUC | F1 | FPR | Brier | FP / FN | www-flip (legit val) | FP на 50 известных легит. |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 53 | 0.99955 | 0.99962 | 0.99881 | 0.00000 | 0.00084 | 0 / 23 | **99.8 %** | 36 / 50 |
| без `host_has_www` | 52 | 0.99957 | 0.99962 | 0.99813 | 0.00000 | 0.00122 | 0 / 36 | **83.5 %** | 33 / 50 |
| www-инвариант (`strip_www`) | 52 | 0.99903 | 0.99913 | 0.99715 | 0.00045 | 0.00207 | 6 / 49 | **0 %** | 19 / 50 |

*www-flip*: доля val-URL, у которых решение меняется, если добавить/убрать `www.`.

Наблюдения:
1. **Удаление одной колонки не лечит**: `www.` протекает через `host_length`, `url_length`, `url_num_dots`, `host_num_labels/subdomains`, энтропии. В этом варианте уже `https://www.shool` → 0.96.
2. **www-инвариантный пайплайн** (ведущий `www.` удаляется до вычисления всех признаков) устраняет зависимость по построению. Легитимные без www (`google.com`, `github.com`, `kpi.ua`, `diia.gov.ua`, …) перестают быть фишингом (≈0.003 вместо ≈0.99).
3. Падение на val ожидаемо и не показывает регресс: val содержит тот же shortcut, поэтому baseline на нём «выигрывает». Val не может измерить реальную пользу — её показывают www-flip и известные домены.
4. Оставшиеся 19 FP на известных доменах — URL **с путём/query** или **http** (`github.com/catboost/catboost`, `http://example.com`). Это другой shortcut (`is_https`, `path_length`, `url_num_slashes`; см. `shortcut_bias_analysis.md`), `strip_www` его не затрагивает.

Ограничения: один seed, без ДИ; список «известных легитимных» составлен вручную (50 URL), это не выборка.

## Изменения

- `features.strip_www: true` + `exclude_features: [host_has_www]` в `configs/default.yaml` (валидатор не даёт включить одно без другого).
- Опция записывается в `prepare_meta.json` и `metadata.json` бандла; train отказывается учиться на данных с другой опцией, evaluate/explain — оценивать на них модель.
- `ModelBundle.features_frame()` — единая точка построения входа модели для API, SHAP и скриптов; старые бандлы без записи работают со `strip_www=false`, т.е. как раньше.
- `load_bundle` проверяет, что `feature_names`/`cat_features` в metadata совпадают с моделью.

**Нужна новая модель**: текущая `phishguard_gpu_03` выучила shortcut, исправить её без переобучения нельзя.

```
make prepare
make train RUN_ID=<new> CONFIG=configs/remote_gpu.yaml
```
