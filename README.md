# USU LLM Class — Fall 2026

Homework-submission repository for USU LLM Class DSAI-5810/6810.

## Optimized Learning

This project picks the next question to show a learner. A fine-tuned language model reads the learner's answer history and predicts, for each candidate question, whether they would answer it correctly. An MCP server on [Modal](https://modal.com) returns the candidate with the lowest predicted chance, through one tool, `select_hardest_question`.

The full documentation covers usage, the MCP server, retraining and the API reference. Build it with `make docs`, then open `docs/_build/html/index.html`.

### Data and keys

- `data/` holds the answer history. Git ignores it, except `data/fake_data.jsonl`, which the tests read.
- The client needs `MODAL_ID` and `MODAL_SECRET` in `.env`. Downloading the base model needs `HF_TOKEN`. See the Usage page of the documentation.

## Contributing

### Set up your environment

Install `uv` using the instructions found here: <https://docs.astral.sh/uv/getting-started/installation/>

Then sync the project:

```bash
uv sync
```

### Common commands

```bash
make deploy_server   # deploy the vLLM server and the MCP server to Modal
make check_logs      # stream the logs of the deployed app
make stop            # stop the deployed app
make test            # run every test, including the ones that call the live server
make docs            # build the documentation
```

To work in a Jupyter notebook:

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
