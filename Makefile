.PHONY: all sync lint format test smoke benchmark plot deploy deploy-warm smoke-api demo clean

all: lint test

sync:
	uv sync --group dev

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

smoke:
	modal run --detach scripts/modal_benchmark.py --smoke --k 1,2,3,4 --max-new-tokens 128 --repeats 2 --out-prefix qwen3_smoke

benchmark:
	modal run --detach scripts/modal_benchmark.py --k 1,2,3,4 --max-new-tokens 180 --repeats 3 --out-prefix benchmark

plot:
	uv run --with matplotlib --with pandas scripts/plot_results.py --prefix benchmark --model-label "Qwen3-0.6B → 8B (L4, bf16)" --tokenizer-label "Qwen3"

deploy:
	modal deploy scripts/modal_api.py

deploy-warm:
	MODAL_MIN_CONTAINERS=1 modal deploy scripts/modal_api.py

smoke-api:
	uv run python scripts/smoke_api.py

demo:
	NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost uv run python -m src.frontend

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
