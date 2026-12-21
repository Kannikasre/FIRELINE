PY ?= python
export PYTHONPATH := src

.PHONY: setup test lint offline-check eval report ui-qa audit data train all
setup:
	$(PY) -m pip install -e ".[dev]"
	cd web && npm install
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check src tests scripts
data:
	$(PY) scripts/build_fpa_dataset.py
	$(PY) scripts/prep_images.py
train:
	$(PY) scripts/train_fpa_models.py
	$(PY) scripts/train_image_model.py 8
offline-check:
	$(PY) scripts/offline_check.py
eval:
	$(PY) scripts/run_evaluation.py
report:
	$(PY) scripts/make_eval_report.py
ui-qa:
	cd web && npm run build
	$(PY) scripts/ui_qa.py
audit:
	$(PY) scripts/audit.py
all: test offline-check audit
