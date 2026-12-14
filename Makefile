.PHONY: all sync lint format test smoke benchmark plot eagle3-mtbench eagle3-en-ur plot-eagle3 audit-vocabs deploy deploy-warm deploy-hf smoke-api demo clean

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

eagle3-mtbench:
	modal run --detach scripts/modal_sglang_eagle3.py --task mtbench --num-questions 80 --max-new-tokens 1024 --repeats 1 --configs 3:1:4,5:4:8 --out-prefix eagle3_mtbench

eagle3-en-ur:
	modal run --detach scripts/modal_sglang_eagle3.py --task en_ur --max-new-tokens 180 --repeats 3 --configs 1:1:2,2:1:3,3:1:4,5:4:8 --out-prefix eagle3_en_ur

plot-eagle3:
	uv run --with matplotlib --with pandas scripts/plot_eagle3.py

audit-vocabs:
	uv run --with httpx --with tokenizers --with matplotlib --with pandas scripts/audit_eagle3_vocabs.py

deploy:
	modal deploy scripts/modal_sglang_api.py

deploy-warm:
	MODAL_MIN_CONTAINERS=1 modal deploy scripts/modal_sglang_api.py

deploy-hf:
	modal deploy scripts/modal_api.py

smoke-api:
	uv run python scripts/smoke_api.py

demo:
	NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost uv run python -m src.frontend

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
