#!/usr/bin/env bash
# PhishGuard: запуск API та веб-інтерфейсу однією командою.
#
#   ./start.sh            перевірки + запуск (Ctrl+C — зупинка)
#   ./start.sh --check    лише перевірки оточення й моделі, без запуску сервера
#
# Веб-інтерфейс — статичні файли (src/phishguard/api/static), які віддає той самий
# процес FastAPI/uvicorn, тому окремого frontend-сервера й npm-залежностей немає.
#
# Змінні оточення:
#   PHISHGUARD_MODEL_DIR  директорія model bundle (типово models/phishguard_wwwfix_cpu_01)
#   PHISHGUARD_HOST       адреса (типово 127.0.0.1)
#   PHISHGUARD_PORT       порт (типово 8000)
#   PHISHGUARD_VENV       віртуальне оточення Python (типово .venv)
#
# Скрипт НЕ навчає модель, НЕ готує й не завантажує датасет, НЕ запускає оцінювання
# і НЕ змінює файли моделі.

set -Eeuo pipefail

DEFAULT_MODEL_DIR="models/phishguard_wwwfix_cpu_01"
HEALTH_TIMEOUT_S=90

# ---------- оформлення виводу ----------
if [[ -t 1 ]]; then
  C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YLW=$'\033[33m'; C_DIM=$'\033[2m'; C_B=$'\033[1m'; C_0=$'\033[0m'
else
  C_RED=""; C_GRN=""; C_YLW=""; C_DIM=""; C_B=""; C_0=""
fi
info() { printf '%s[phishguard]%s %s\n' "$C_DIM" "$C_0" "$*"; }
ok()   { printf '%s[phishguard]%s %s✓%s %s\n' "$C_DIM" "$C_0" "$C_GRN" "$C_0" "$*"; }
warn() { printf '%s[phishguard]%s %s!%s %s\n' "$C_DIM" "$C_0" "$C_YLW" "$C_0" "$*" >&2; }
die() {
  printf '\n%sПомилка:%s %s\n' "$C_RED$C_B" "$C_0" "$1" >&2
  shift
  if (($#)); then
    printf '\n' >&2
    printf '  %s\n' "$@" >&2
  fi
  printf '\n' >&2
  exit 1
}

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; }

CHECK_ONLY=0
case "${1:-}" in
  "") ;;
  --check) CHECK_ONLY=1 ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; die "невідомий аргумент: $1" ;;
esac

# ---------- корінь проєкту (незалежно від поточної директорії й символьних посилань) ----------
SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1 && readlink -f / >/dev/null 2>&1; then
  SCRIPT_PATH="$(readlink -f "$SCRIPT_PATH")"
fi
ROOT="$(cd "$(dirname "$SCRIPT_PATH")" && pwd -P)"
cd "$ROOT"   # конфігурація (configs/default.yaml) задається відносно кореня

[[ -f "$ROOT/pyproject.toml" && -d "$ROOT/src/phishguard" ]] \
  || die "не знайдено код PhishGuard у $ROOT (очікувались pyproject.toml і src/phishguard)."
[[ -f "$ROOT/configs/default.yaml" ]] || die "не знайдено конфігурацію $ROOT/configs/default.yaml."

# ---------- віртуальне оточення Python ----------
VENV="${PHISHGUARD_VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"
if [[ ! -x "$PY" ]]; then
  die "віртуальне оточення Python не знайдено: $VENV" \
      "Створіть його й установіть залежності з кореня проєкту:" \
      "  python3 -m venv .venv" \
      "  .venv/bin/python -m pip install -e \".[dev]\"" \
      "або: make setup"
fi
ok "Python: $("$PY" -c 'import sys; print(sys.version.split()[0])') ($VENV)"

# Код береться саме з цього checkout, навіть якщо пакет у venv установлено з іншого місця.
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# ---------- залежності backend ----------
missing="$("$PY" - <<'PYEOF'
import importlib
mods = {
    "fastapi": "fastapi", "uvicorn": "uvicorn", "pydantic": "pydantic", "catboost": "catboost",
    "shap": "shap", "numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn",
    "tldextract": "tldextract", "yaml": "pyyaml", "pyarrow": "pyarrow", "matplotlib": "matplotlib",
}
missing = []
for mod, pkg in mods.items():
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pkg)
print(" ".join(missing))
PYEOF
)" || die "не вдалося запустити інтерпретатор $PY."
if [[ -n "$missing" ]]; then
  die "у віртуальному оточенні бракує пакетів: $missing" \
      "Установіть залежності проєкту:" \
      "  $PY -m pip install -e \".[dev]\"" \
      "Перевірені версії: requirements-tested.txt"
fi
"$PY" -c 'import phishguard.api.app' >/dev/null 2>&1 \
  || die "пакет phishguard не імпортується з $ROOT/src." \
         "Деталі: $PY -c 'import phishguard.api.app'"
ok "Залежності backend установлено"

# ---------- frontend ----------
# Окремої збірки немає: перевіряємо наявність статичних файлів, які віддає FastAPI.
STATIC_DIR="$ROOT/src/phishguard/api/static"
for f in index.html app.js styles.css; do
  [[ -s "$STATIC_DIR/$f" ]] || die "файл веб-інтерфейсу відсутній або порожній: $STATIC_DIR/$f"
done
ok "Веб-інтерфейс: $STATIC_DIR"

# ---------- model bundle ----------
MODEL_DIR="${PHISHGUARD_MODEL_DIR:-$DEFAULT_MODEL_DIR}"
[[ "$MODEL_DIR" = /* ]] || MODEL_DIR="$ROOT/$MODEL_DIR"
if [[ ! -d "$MODEL_DIR" ]]; then
  die "директорію моделі не знайдено: $MODEL_DIR" \
      "Модель не зберігається в Git. Покладіть артефакти навченої моделі в" \
      "  $ROOT/$DEFAULT_MODEL_DIR/" \
      "(model.cbm, metadata.json, calibrator.json, risk_policy.json)" \
      "або вкажіть іншу директорію: PHISHGUARD_MODEL_DIR=/шлях/до/моделі ./start.sh" \
      "Автоматичного переходу на іншу (стару) модель немає."
fi
bundle_missing=()
for f in model.cbm metadata.json calibrator.json risk_policy.json; do
  [[ -s "$MODEL_DIR/$f" ]] || bundle_missing+=("$f")
done
if ((${#bundle_missing[@]})); then
  die "model bundle неповний: $MODEL_DIR" "Бракує файлів: ${bundle_missing[*]}"
fi
RUN_ID="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("run_id") or "?")' \
  "$MODEL_DIR/metadata.json" 2>/dev/null)" || die "не вдалося прочитати $MODEL_DIR/metadata.json"
ok "Модель: $RUN_ID ($MODEL_DIR)"
export PHISHGUARD_MODEL_DIR="$MODEL_DIR"

# ---------- адреса ----------
HOST="${PHISHGUARD_HOST:-127.0.0.1}"
PORT="${PHISHGUARD_PORT:-8000}"
[[ "$PORT" =~ ^[0-9]+$ ]] && ((PORT >= 1 && PORT <= 65535)) || die "некоректний PHISHGUARD_PORT: $PORT"
if ! "$PY" - "$HOST" "$PORT" <<'PYEOF'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
fam = socket.AF_INET6 if ":" in host else socket.AF_INET
s = socket.socket(fam, socket.SOCK_STREAM)
# Як і uvicorn: сокет у TIME_WAIT після щойно зупиненого сервера не вважається зайнятим.
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind((host, port))
except OSError:
    sys.exit(1)
finally:
    s.close()
PYEOF
then
  die "порт $PORT на $HOST зайнятий або недоступний." \
      "Можливо, PhishGuard уже запущено. Інший порт: PHISHGUARD_PORT=8001 ./start.sh"
fi
ok "Порт $HOST:$PORT вільний"

if ((CHECK_ONLY)); then
  ok "Перевірки пройдено (--check: сервер не запускався)"
  exit 0
fi

# ---------- запуск і коректна зупинка ----------
SERVER_PID=""
cleanup() {
  local code=$?
  trap - EXIT INT TERM HUP
  if [[ -n "$SERVER_PID" ]]; then
    # Після Ctrl+C uvicorn отримує SIGINT разом зі скриптом і може вже завершуватись.
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      info "Зупинка сервера (PID $SERVER_PID)…"
      kill -TERM "$SERVER_PID" 2>/dev/null || true
      for _ in $(seq 1 100); do              # до 10 с на коректне завершення
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.1
      done
      if kill -0 "$SERVER_PID" 2>/dev/null; then
        warn "сервер не завершився за 10 с — примусова зупинка"
        kill -KILL "$SERVER_PID" 2>/dev/null || true
      fi
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    ok "PhishGuard зупинено"
  fi
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

info "Запуск PhishGuard API + веб-інтерфейсу…"
"$PY" -m uvicorn phishguard.api.app:app --host "$HOST" --port "$PORT" &
SERVER_PID=$!

URL_HOST="$HOST"
[[ "$HOST" == "0.0.0.0" ]] && URL_HOST="127.0.0.1"
[[ "$URL_HOST" == *:* ]] && URL_HOST="[$URL_HOST]"
BASE="http://$URL_HOST:$PORT"

# Чекаємо, доки сервер відповість і модель буде завантажена. API стартує й без моделі
# (тоді /v1/analyze повертає 503), тому model_loaded=false тут — помилка, а не попередження.
state=""
for _ in $(seq 1 $((HEALTH_TIMEOUT_S * 2))); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    die "сервер завершився під час запуску. Див. повідомлення uvicorn вище."
  fi
  state="$("$PY" - "$BASE/health" <<'PYEOF' 2>/dev/null || true
import json, sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
        h = json.load(r)
    print("loaded" if h.get("model_loaded") else "no-model")
except Exception:
    pass
PYEOF
)"
  [[ -n "$state" ]] && break
  sleep 0.5
done
case "$state" in
  loaded) ;;
  no-model) die "сервер запустився, але модель не завантажилась з $MODEL_DIR." \
                "Причина — у повідомленні 'Model not loaded' вище (пошкоджений або несумісний bundle)." ;;
  *) die "сервер не відповів на $BASE/health за ${HEALTH_TIMEOUT_S} с." ;;
esac

printf '\n'
printf '  %sPhishGuard запущено%s  (модель %s)\n\n' "$C_GRN$C_B" "$C_0" "$RUN_ID"
printf '  Веб-інтерфейс   %s%s/%s\n' "$C_B" "$BASE" "$C_0"
printf '  API (Swagger)   %s/docs\n' "$BASE"
printf '  Стан сервісу    %s/health\n' "$BASE"
printf '\n  %sCtrl+C — зупинити%s\n\n' "$C_DIM" "$C_0"

# Чекаємо на сервер; Ctrl+C перериває wait, і trap коректно зупиняє uvicorn.
# Після Ctrl+C uvicorn сам коректно завершується з кодом 0; cleanup (trap EXIT) дочекається його.
set +e
wait "$SERVER_PID"
rc=$?
set -e
if ((rc != 0 && rc <= 128)); then
  die "сервер несподівано завершився (код $rc)."
fi
