# American Football Score Prediction Chat

A browser-based Gradio app for updating upcoming American football score predictions with matchup context. The hosted server embeds the accumulated user messages for the selected game, applies the linear and XGBoost score models, then asks a fine-tuned Qwen model to format a response with those scores.

**End users only need the deployed web URL.** They do not install Python, run Modal, or start a local server. A project maintainer deploys the two Modal apps once; users open the frontend URL in a browser.

## Deploy the application

These steps are for the maintainer who deploys the server. Run commands from the repository root.

### 1. Install tools and authenticate Modal

The deployer needs Python 3.14 or later, [`uv`](https://docs.astral.sh/uv/), and access to a Modal volume named `qwen-lora-models` containing the trained adapter at `/models/qwen2.5-14b-lora`:

```bash
uv sync
uv run modal setup
```

`modal setup` opens a browser to authenticate the CLI with a [Modal account](https://modal.com/).

### 2. Make sure the model files are present

The deployed frontend image includes these local artifacts and `data/upcoming_games.json`:

```text
models/linear/team_1_model.joblib
models/linear/team_2_model.joblib
models/xgboost/score_model.json
data/upcoming_games.json
```

The score server also downloads `nomic-ai/nomic-embed-text-v1.5` when its embedding model first loads.

### 3. Deploy the Qwen inference service

```bash
uv run modal deploy src/qwen_inference.py
```

This app runs the fine-tuned Qwen model on a warm A10 container. The A10 remains allocated while the deployment is running.

### 4. Deploy the hosted frontend and score server

```bash
uv run modal deploy src/frontend.py
```

Modal prints the public Gradio URL after deployment. Share that URL with users. The hosted frontend runs the embedding, linear, and XGBoost prediction steps on Modal; it calls the separately deployed Qwen service for routing and response generation. The frontend deployment keeps one 2-CPU, 4-GB container so Gradio's in-memory session state stays with the same server.

If `upcoming_games.json` or any saved score model changes, redeploy the frontend so the hosted image receives the updated files. If the Qwen adapter or inference code changes, redeploy `src/qwen_inference.py` as well.

## Use the application

Open the deployed Gradio URL in a browser. Select a game, then send matchup context in the chat. User messages accumulate separately for each game. Switching games restores that game's conversation, while **Test New Hypothesis** clears only the selected game's chat and context.

No local Python setup or Modal account is required for browser users.

## Stop or redeploy the servers

To release the warm A10 and stop serving the website, run:

```bash
uv run modal app stop football-score-prediction-frontend
uv run modal app stop qwen-14b-lora-inference
```

Both deployments must be running for predictions to work. Deploy them again with the commands above to make the site available again. The frontend keeps a CPU container running, and the Qwen app keeps an A10 warm; both incur charges while deployed.

## Troubleshooting

- **Adapter missing:** confirm the `qwen-lora-models` volume is available in the active Modal environment and contains the trained adapter and tokenizer.
- **Missing model artifact during frontend deployment:** confirm the three files under step 2 exist in the repository.
- **XGBoost feature-shape mismatch:** retrain and save the model with `training_scripts/xgboost_training.ipynb` so its feature count matches `src/pipeline.py`.
- **Frontend says Qwen is unavailable:** confirm both Modal apps are deployed in the same Modal environment and that `qwen-14b-lora-inference` is running.
- **Slow first load:** inspect the Modal app logs. The Qwen container loads the base weights and adapter during startup; this can take several minutes.

## Development

To preview the UI locally while developing, run `uv run python src/frontend.py`. This is for the maintainer only; end users should use the deployed URL. For local code checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```
