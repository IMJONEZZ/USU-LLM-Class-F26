# English-to-Spanish Translator

A neuro-symbolic translator developed for USU LLM Class DSAI-5810/6810. It combines English structural analysis and dictionary sense selection with a bilingual dictionary and Grammatical Framework Spanish realization.

## Local translator app

See the [translator documentation index](docs/README.md) for setup, both models, the inference pipeline, API, deployment, training, and evaluation. Start with the [deployment guide](docs/deployment.md).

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
