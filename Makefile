UV_LINK_MODE ?= copy
PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
STREAMLIT ?= .venv/bin/streamlit

.PHONY: setup test models demo eval sweep report review ui

setup:
	UV_LINK_MODE=$(UV_LINK_MODE) uv venv --clear --python 3.12
	UV_LINK_MODE=$(UV_LINK_MODE) uv pip install -e ".[dev]"

test:
	$(PYTEST) -q

models:
	$(PYTHON) -m groundcheck.cli models

demo:
	$(PYTHON) -m groundcheck.cli demo

eval:
	$(PYTHON) -m eval.run_eval

sweep:
	$(PYTHON) -m eval.sweep

report:
	$(PYTHON) -m eval.report

review:
	PYTHONPATH=. $(STREAMLIT) run eval/review_ui.py

ui:
	PYTHONPATH=. $(STREAMLIT) run app/streamlit_app.py
