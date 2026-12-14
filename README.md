# USU LLM Class — Fall 2026

Homework-submission repository for USU LLM Class DSAI-5810/6810.

> Assignments and course materials will be added throughout the Fall 2026 semester.

## Contributing

### Set up your environment

Install `uv` using the instructions found here: <https://docs.astral.sh/uv/getting-started/installation/>

Then sync the project:

```bash
uv sync
```

### Start experimenting

Run the entrypoint script:

```bash
uv run src/main.py
```

If you prefer a Jupyter notebook:

```bash
uv run --with jupyter jupyter lab
```

### Set up pre-commit (optional)

CI runs the project checks for every push and pull request. To run those checks before committing, install the hooks:

```bash
uvx prek install
```

### Run checks locally

```bash
uv run ruff check
uv run ruff format --check .
uv run pytest
```

### AI assistance

The course supports Claude Code and Codex. Both assistants follow the same student-learning and academic-integrity expectations in [AGENTS.md](AGENTS.md).

## Assignments

- Assignment 0 — basic tokenizer (`src/tokenizer.py`)
- Assignment 1 — byte-level BPE tokenizer (`src/bpe_tokenizer.py`)
- Assignment 2 — PyTorch data loader (`src/dataloader.py`)
- Assignment 3 — model evaluator (`src/evaluator.py`)
- Assignment 4 — GPU inference and a ZenML pipeline (`gpu/`, `pipelines/`)
- Assignment 5 — fine-tuning Llama 3.2 1B (`src/lm_trainer.py`, `gpu/train_app.py`)
- Assignment 6 — fine-tuning Llama 3.2 1B to answer trick questions (`src/dataset.py`, `src/trainer.py`, `answers.ipynb`)
- Assignment 7 — serving the fine-tuned model behind an API (`src/inference.py`, `gpu/serve_app.py`)
- Assignment 8 — vector database and retrieval (`src/vectordb.py`, `src/rag.py`)
- Assignment 9 — structured HTML output from a model (`src/html_output.py`)
- Assignment 10 — prompt optimization with DSPy (`src/prompt_optimization.py`)
- Assignment 11 — a frontend for the HTML service (`src/frontend.py`, `gpu/frontend_app.py`)
- Final project — Verbatim, citations enforced by the sampler ([`final_project/`](final_project/), [separate repo](https://github.com/FroostySnoowman/DSAI6810-Verbatim))
