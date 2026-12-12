.PHONY: add_all, download_onto_volume, deploy_server, stop, trigger_start, check_logs, test

location := PYTHONPATH=$$HOME/.pythoncustomize uv

add_all:
	uv run ruff check --fix .
	uv run ruff format .
	git add .

deploy_server:
	$(location) run modal deploy src/modal_server.py

trigger_start:
	$(location) run pytest tests/test_llm.py -s

stop:
	$(location) run modal app stop optimized-learning --yes

check_logs:
	$(location) run modal app logs optimized-learning

test:
	$(location) run pytest -s

FUNC ?= train_on_gpu

run_modal_function:
	$(location) run modal run src/modal_server.py::$(FUNC)
.PHONY: docs
docs:
	$(location) run sphinx-build -M html docs docs/_build
