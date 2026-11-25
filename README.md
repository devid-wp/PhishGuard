# PhishGuard

Система оцінки ризику фішингових URL: **CatBoost** + **SHAP** + **FastAPI**.
Аналізується **лише рядок URL**: сторінка не завантажується, мережеві запити не виконуються.

> **Статус:** програмна основа готова й протестована на *синтетичних* даних (лише перевірка коду).
> **Модель на PhiUSIIL ще не навчена**, жодних метрик якості поки немає.
> PhishGuard — допоміжний інструмент оцінки ризику, а не антивірус і не засіб захисту.

## Структура

```
configs/        конфігурація (default.yaml, remote_gpu.yaml)
data/raw/       СЮДИ кладемо CSV PhiUSIIL (не в Git)
data/processed/ ознаки + розбиття (генерується, не в Git)
src/phishguard/
  features/       нормалізація URL та вилучення ознак (єдиний код для навчання й API)
  data/           реєстр 56 стовпців, аудит, підготовка, групове розбиття
  training/       навчання CatBoost, пошук гіперпараметрів
  risk/           калібрування, пороги невизначеності, рівні ризику
  evaluation/     метрики, аналіз помилок, графіки
  explainability/ Global/Local SHAP
  prediction/     інференс для одного URL
  api/            FastAPI
tests/          pytest (синтетичні дані)
experiments/    конфігурації абляцій (extends: configs/default.yaml)
models/         навчені артефакти (не в Git)
results/        звіти, метрики, графіки (не в Git)
docs/           algorithms.md, architecture.md, feature_table.md, column_audit.md
```

Документація: [docs/algorithms.md](docs/algorithms.md) · [docs/architecture.md](docs/architecture.md) ·
[docs/feature_table.md](docs/feature_table.md) · [docs/column_audit.md](docs/column_audit.md)

## Локальний запуск (Linux)

```bash
make setup                    # venv + залежності
make test                     # ~70 тестів, ~5 с, без датасету й без навчання (e2e з синтетикою вимкнено; `pytest -m e2e`)
```

Датасет PhiUSIIL завантажте з офіційного джерела (UCI / автори набору, перевірте ліцензію)
і покладіть як `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`.

```bash
make audit-columns            # перевірка структури CSV + збіг стовпців з власними ознаками
make prepare                  # ознаки, дедуплікація, групове розбиття, аудит -> results/data_audit/audit.json
make check                    # перевірки перед навчанням (дані, розбиття, GPU, конфіг); нічого не навчає
make train RUN_ID=run1        # навчання; test НЕ використовується
make evaluate RUN_ID=run1     # фінальна оцінка на test (робити один раз!)
make explain RUN_ID=run1      # Global/Local SHAP
make serve RUN_ID=run1        # API на http://127.0.0.1:8000/docs
```

Приклад запиту:

```bash
curl -s localhost:8000/v1/analyze -H 'content-type: application/json' \
     -d '{"url":"https://example.com/login","explain":true}'
```

## Віддалене навчання (RTX 3060 12 GB, 32 GB RAM)

Покрокова інструкція (rsync/SSH, перевірка GPU, tmux, повернення артефактів): **[docs/remote_training.md](docs/remote_training.md)**.
Коротко: `make audit-columns` → `make prepare` → огляд `audit.json` → `make check` → `make train RUN_ID=…` → `make evaluate` → `make explain`.

* `task_type: GPU` у CatBoost прискорює, але **не гарантує побітової відтворюваності**: зробіть також CPU-прогін із тим самим seed.
* Набір табличний і невеликий: CPU теж може бути прийнятним. Час навчання не заявляється, його треба виміряти.
* `RUN_ID` не перезаписується; `evaluate` на test блокує повторний запуск без `--allow-repeat`.

## Дисципліна експерименту

| Вибірка | Для чого | Чого НЕ робити |
|---|---|---|
| train | навчання | |
| val | early stopping, вибір гіперпараметрів | калібрувати пороги |
| calib | калібрування + пороги невизначеності | навчати |
| test | один фінальний звіт | підбирати будь-що; `train.py` її навіть не читає |

Розбиття **групове за зареєстрованим доменом**: усі URL одного домену в одній частині.

## Що потрібно вирішити авторові до навчання

1. `risk.max_error_legitimate` / `max_error_phishing` у конфігурації: це *політика*, а не результат. Після
   навчання дивіться `results/<run>/risk_sensitivity_calib.csv`, обирайте й обґрунтовуйте цілі.
2. Висновки `results/data_audit/audit.json` (прапорці `flag_review`, відмінності розподілів класів) і рішення про абляції
   (`experiments/*.yaml`).
3. Чи потрібна перевірка на незалежних даних (рекомендовано; код `evaluate` приймає лише розбиття PhiUSIIL,
   для зовнішніх даних потрібно додати окремий CSV: див. docs/algorithms.md, розд. «Відомі обмеження»).
# PhishGuard
