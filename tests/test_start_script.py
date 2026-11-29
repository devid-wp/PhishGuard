"""start.sh: синтаксис, довідка й відмова стартувати без моделі (без переходу на іншу модель).

Сервер у цих тестах не запускається.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "start.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")


def run(*args, cwd, **env):
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, **env}, timeout=120)


def test_script_is_executable_and_valid_bash():
    assert os.access(SCRIPT, os.X_OK)
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_help(tmp_path):
    r = run("--help", cwd=tmp_path)
    assert r.returncode == 0 and "PHISHGUARD_MODEL_DIR" in r.stdout


def test_unknown_argument_fails(tmp_path):
    assert run("--bogus", cwd=tmp_path).returncode != 0


def test_missing_venv_is_reported(tmp_path):
    r = run("--check", cwd=tmp_path, PHISHGUARD_VENV=str(tmp_path / "no-venv"))
    assert r.returncode == 1 and "віртуальне оточення" in r.stderr


@pytest.mark.skipif(not (ROOT / ".venv" / "bin" / "python").exists() and "PHISHGUARD_VENV" not in os.environ,
                    reason="project venv is not set up")
def test_missing_model_is_an_error_without_fallback(tmp_path):
    # Запуск з іншої директорії: корінь проєкту визначається за розташуванням скрипта.
    env = {} if "PHISHGUARD_VENV" in os.environ else {"PHISHGUARD_VENV": str(Path(sys.prefix))}
    r = run("--check", cwd=tmp_path, PHISHGUARD_MODEL_DIR=str(tmp_path / "absent_model"), **env)
    assert r.returncode == 1
    assert "директорію моделі не знайдено" in r.stderr
    assert "absent_model" in r.stderr
