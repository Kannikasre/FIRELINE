PY ?= python
export PYTHONPATH := src

.PHONY: app ui-qa-core simulate-eval blackout-ops blackout blackout-study calibrate train-legacy extract inventory setup test lint offline-check eval report ui-qa audit data train all
extract:
	$(PY) tasks.py extract
inventory:
	$(PY) -I scripts/inventory_blackout.py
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
	$(PY) -m fireline.ml.train_core
blackout-study:
	$(PY) -m blackout.study
blackout:
	$(PY) -m blackout.run
app:
	cd web && npm run build
	PYTHONPATH=src $(PY) -m uvicorn fireline.api.app:app --port 8000
ui-qa-core:
	$(PY) scripts/ui_qa_core.py
simulate-eval:
	$(PY) -m fireline.eval.core_suite
	$(PY) -m fireline.eval.core_report
blackout-ops:
	$(PY) -m fireline.eval.blackout_ops
	$(PY) -m fireline.eval.blackout_ops report
calibrate:
	$(PY) -m fireline.sim.calibrate
train-legacy:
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
