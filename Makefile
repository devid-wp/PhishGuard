PY ?= .venv/bin/python
CONFIG ?= configs/default.yaml
RUN_ID ?=

.PHONY: setup test audit-columns prepare check train evaluate explain serve docs

need_run_id = $(if $(RUN_ID),,$(error RUN_ID is required, e.g. make $@ RUN_ID=run1))

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q   # e2e (навчання на синтетиці) за замовчуванням вимкнено: pytest -m e2e

audit-columns:
	$(PY) -m phishguard.data.audit_columns --config $(CONFIG)

prepare:
	$(PY) -m phishguard.data.prepare --config $(CONFIG)

check:
	$(PY) -m phishguard.training.train --config $(CONFIG) --check

train:
	$(need_run_id)
	$(PY) -m phishguard.training.train --config $(CONFIG) --run-id $(RUN_ID)

evaluate:
	$(need_run_id)
	$(PY) -m phishguard.evaluation.evaluate --config $(CONFIG) --run-id $(RUN_ID)

explain:
	$(need_run_id)
	$(PY) -m phishguard.explainability.run_explain --config $(CONFIG) --run-id $(RUN_ID)

serve:
	$(need_run_id)
	PHISHGUARD_MODEL_DIR=models/$(RUN_ID) $(PY) -m uvicorn phishguard.api.app:app --host 127.0.0.1 --port 8000

docs:
	$(PY) -m phishguard.features.describe
