# Перенесення на віддалений Linux-ПК (SSH) і перше реальне навчання

Позначення: `LOCAL$` — локальна машина, `REMOTE$` — віддалена (RTX 3060 12 GB, 32 GB RAM).
Замініть `user@gpu-box` на реальну адресу. Репозиторій поки **не** Git-репозиторій, тому основний шлях — `rsync`.

## 0. Рішення, які треба ухвалити ДО навчання

1. **Цілі політики** `risk.max_error_legitimate` / `risk.max_error_phishing` у `configs/default.yaml`.
   Пороги невизначеності обчислюються наприкінці навчання з цих цілей і записуються в `risk_policy.json`;
   змінювати їх після перегляду test не можна. Значення 0.01 — лише стартова точка.
2. Датасет: завантажте PhiUSIIL з офіційного джерела (UCI ML Repository, «PhiUSIIL Phishing URL (Website)»; перевірте ліцензію
   і умови використання) та запишіть **SHA-256** файлу: він потрапить у метадані кожного запуску.

## 1. Перенесення репозиторію

```bash
LOCAL$  cd ~/Projects/PhishGuard
LOCAL$  .venv/bin/python -m pytest -q                      # має бути 0 failed (навчання не запускається)
LOCAL$  ssh user@gpu-box 'mkdir -p ~/PhishGuard/{data/raw,data/processed,models,results}'
LOCAL$  rsync -avz --progress \
          --exclude '.venv/' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '*.egg-info/' \
          --exclude 'data/raw/*' --exclude 'data/processed/*' --exclude 'models/*' --exclude 'results/*' \
          ./ user@gpu-box:~/PhishGuard/
```

Датасет передається окремо й перевіряється за хешем:

```bash
LOCAL$  sha256sum data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
LOCAL$  rsync -avz --progress data/raw/PhiUSIIL_Phishing_URL_Dataset.csv user@gpu-box:~/PhishGuard/data/raw/
REMOTE$ sha256sum ~/PhishGuard/data/raw/PhiUSIIL_Phishing_URL_Dataset.csv      # має збігатися
```

(Альтернатива: `git init`, приватний віддалений репозиторій і `git clone` на віддаленій машині; `.gitignore` уже виключає дані, моделі й результати.)

## 2. Підготовка середовища на віддаленій машині

```bash
LOCAL$  ssh user@gpu-box
REMOTE$ cd ~/PhishGuard
REMOTE$ nvidia-smi                                   # драйвер NVIDIA має бути встановлений; бачите RTX 3060
REMOTE$ python3 --version                            # потрібен Python >= 3.10
REMOTE$ python3 -m venv .venv                        # на Debian/Ubuntu може знадобитися: sudo apt install python3-venv
REMOTE$ .venv/bin/python -m pip install -U pip
REMOTE$ .venv/bin/python -m pip install -e ".[dev]"
REMOTE$ .venv/bin/python -m pytest -q                # 0 failed (без навчання)
REMOTE$ .venv/bin/python -c "from catboost.utils import get_gpu_device_count as g; print('GPU devices:', g())"   # очікується >= 1
```

`requirements-tested.txt` — версії, з якими код перевірено локально (Python 3.14). Це довідка, а не жорстка вимога:
на іншій версії Python можуть знадобитися інші збірки. Фактичні версії записуються у `models/<RUN_ID>/metadata.json`.
Якщо GPU не видно (0 пристроїв), навчання з `remote_gpu.yaml` зупиниться з поясненням; можна перейти на `configs/default.yaml` (CPU).

## 3. Від CSV до першої навченої моделі

Усі команди з `~/PhishGuard` на віддаленій машині. `CFG=configs/remote_gpu.yaml`.

```bash
REMOTE$ export CFG=configs/remote_gpu.yaml

# 1) Структура CSV і збіг власних ознак зі стовпцями набору (читає вибірку; швидко)
REMOTE$ make audit-columns CONFIG=$CFG
#    -> перегляньте: «Not in registry» / «Registry but not in CSV» (мають бути порожніми),
#       results/column_audit/agreement.csv (де exact_match_share < 1: визначення відрізняється; це інформація, не помилка)

# 2) Підготовка: ознаки з сирого URL, дедуплікація, групове розбиття, аудит
REMOTE$ make prepare CONFIG=$CFG
#    -> data/processed/dataset.parquet, data/processed/prepare_meta.json, results/data_audit/audit.json

# 3) ОБОВ'ЯЗКОВИЙ огляд аудиту перед навчанням
REMOTE$ .venv/bin/python - <<'PY'
import json; a = json.load(open("results/data_audit/audit.json"))
print("raw rows:", a["raw_rows"], "| after dedup:", a["deduplication"]["rows_after"])
print("dedup:", a["deduplication"])
print("extraction:", a["extraction"])                       # відкинуті рядки по причинах і ПО КЛАСАХ; scheme_assumed ~ 0
print("split sizes/balance:", {k: (v["rows"], round(v["phishing_share"], 3)) for k, v in a["class_balance"].items()})
print("domains:", {k: v for k, v in a["domains"].items() if k != "top_groups"})
print("class distributions (train):", json.dumps(a["distribution_by_class_train_only"], indent=1, ensure_ascii=False)[:1800])
print("FLAGGED own features:", [r["feature"] for r in a["single_feature_auc_own_features_train_only"] if r["flag_review"]])
print("disputed ref columns AUC:", [(r["feature"], r.get("separation")) for r in a["single_feature_auc_disputed_reference_columns_train_only"]])
PY

# 4) Перевірка перед навчанням: дані, розбиття, GPU, конфіг. Нічого не навчає й не пише
REMOTE$ make check CONFIG=$CFG
#    -> «CHECK OK ...»; помилки (застарілі дані, перетин груп, відсутній GPU) зупиняють процес тут

# 5) Навчання (у tmux, щоб пережити розрив SSH). Test не використовується.
REMOTE$ tmux new -s train
REMOTE$ make train CONFIG=$CFG RUN_ID=gpu_run1
#    відчепитися: Ctrl+b, d; повернутися: tmux attach -t train
#    стежити з іншого терміналу: tail -f results/gpu_run1/train.log
#    -> models/gpu_run1/{model.cbm, metadata.json, calibrator.json, risk_policy.json, config_used.yaml}
#       results/gpu_run1/{train.log, trials.csv, train_summary.json, risk_sensitivity_calib.csv}

# 6) Перегляд результатів навчання (на val, не на test)
REMOTE$ cat results/gpu_run1/trials.csv
REMOTE$ cat results/gpu_run1/risk_sensitivity_calib.csv      # які пороги й покриття дають різні цілі помилок
REMOTE$ .venv/bin/python -c "import json;print(json.dumps(json.load(open('models/gpu_run1/risk_policy.json')),indent=1))"
```

Лише після того, як усі рішення (ознаки, гіперпараметри, цілі політики) зафіксовано:

```bash
# 7) Фінальна оцінка на test: ОДИН раз (повтор блокується без --allow-repeat)
REMOTE$ make evaluate CONFIG=$CFG RUN_ID=gpu_run1
# 8) SHAP
REMOTE$ make explain CONFIG=$CFG RUN_ID=gpu_run1
```

Для абляцій використовуйте **ті самі підготовлені дані** (ознаки виключаються на етапі навчання) і новий `RUN_ID`:

```bash
REMOTE$ make train CONFIG=experiments/ablation_no_keywords.yaml RUN_ID=abl_no_keywords
REMOTE$ make train CONFIG=experiments/ablation_no_scheme.yaml   RUN_ID=abl_no_scheme
```

> Абляційні конфіги успадковують `default.yaml` (CPU). Для GPU додайте в них `training: {task_type: GPU}` або зробіть окремий файл з `extends: configs/remote_gpu.yaml`.

Відтворюваність: після GPU-прогону зробіть CPU-прогін із тим самим seed (`CONFIG=configs/default.yaml RUN_ID=cpu_run1`) і порівняйте `trials.csv`.
Побітового збігу GPU/CPU очікувати не слід; суттєві розбіжності варто описати.

## 4. Повернення артефактів

```bash
LOCAL$  rsync -avz --progress user@gpu-box:~/PhishGuard/models/gpu_run1  ~/Projects/PhishGuard/models/
LOCAL$  rsync -avz --progress user@gpu-box:~/PhishGuard/results/gpu_run1 ~/Projects/PhishGuard/results/
LOCAL$  rsync -avz user@gpu-box:~/PhishGuard/results/data_audit ~/Projects/PhishGuard/results/
LOCAL$  rsync -avz user@gpu-box:~/PhishGuard/data/processed/prepare_meta.json ~/Projects/PhishGuard/data/processed/
LOCAL$  cd ~/Projects/PhishGuard && make serve RUN_ID=gpu_run1       # перевірка API локально на CPU
```

Модель, навчена на GPU, завантажується й працює на CPU без змін.

## Типові збої

| Повідомлення | Причина / дія |
|---|---|
| `Dataset not found` | CSV не в `data/raw/` або інша назва; змініть `paths.raw_csv` |
| `Prepared data is stale` | змінено seed/розбиття/код ознак після `prepare`: виконайте `make prepare` знову |
| `CatBoost sees 0 CUDA devices` | драйвер/CUDA недоступні: `nvidia-smi`; або CPU-конфіг |
| `RUN_ID ... already used` | директорії запусків не перезаписуються: новий `RUN_ID` |
| `already contains a test evaluation` | захист від повторної оцінки test (див. розділ 3, п. 7) |
