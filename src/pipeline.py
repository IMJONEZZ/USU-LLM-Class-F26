"""Run the local score-prediction models and the deployed Qwen response model.

The pipeline reads an upcoming game's team names and baseline sportsbook scores,
embeds the user's accumulated context, and passes that embedding through two
team-specific linear regressors. XGBoost then combines each linear prediction
with its corresponding baseline score. The resulting rounded scores are sent to
the deployed Modal Qwen service for a constrained, natural-language response.

The embedding and score models run in the process that calls this module. Qwen
runs remotely in the Modal app defined in :mod:`qwen_inference`.
"""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import modal
import numpy as np
import xgboost as xgb

from qwen_inference import SYS_PROMPT, QwenInference, app

# Keep the feature width consistent with the vectors used to train the linear
# models. The encoder produces a larger vector; inference uses its first 256
# components, just as the training notebook does.
VECTOR_LEN = 256

ROOT_DIR = Path(__file__).resolve().parent.parent
GAMES_PATH = ROOT_DIR / "data" / "upcoming_games.json"
LINEAR_DIR = ROOT_DIR / "models" / "linear"
XGBOOST_PATH = ROOT_DIR / "models" / "xgboost" / "score_model.json"
EMBEDDING_MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
QWEN_APP_NAME = "qwen-14b-lora-inference"


def load_upcoming_games() -> list[dict[str, object]]:
    """Load upcoming games and validate fields required by prediction.

    Each record must have exactly two team names and two baseline scores, with
    both stored as lists. Other game metadata is retained for callers.

    Returns:
        The validated game records from ``data/upcoming_games.json``.

    Raises:
        ValueError: If the file is empty or a record has invalid teams/scores.
    """
    with GAMES_PATH.open(encoding="utf-8") as games_file:
        games = json.load(games_file)
    if not isinstance(games, list) or not games:
        raise ValueError(f"No upcoming games found in {GAMES_PATH}")

    for index, game in enumerate(games):
        teams = game.get("teams")
        prediction = game.get("prediction")
        if (
            not isinstance(teams, list)
            or len(teams) != 2
            or not isinstance(prediction, list)
            or len(prediction) != 2
        ):
            raise ValueError(f"Invalid teams/prediction in upcoming game {index + 1}")
    return games


@lru_cache(maxsize=1)
def _load_inference_models():
    """Load local embedding and score models once per Python process.

    Caching avoids reloading the sentence-transformer and serialized regressors
    for every chat turn. This cache is local to the machine running the Gradio
    frontend; it does not cache predictions or the remote Qwen model.
    """
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(EMBEDDING_MODEL_ID, device="cpu")
    team_1_model = joblib.load(LINEAR_DIR / "team_1_model.joblib")
    team_2_model = joblib.load(LINEAR_DIR / "team_2_model.joblib")
    score_model = xgb.XGBRegressor()
    score_model.load_model(str(XGBOOST_PATH))
    return encoder, team_1_model, team_2_model, score_model


def _predict_scores(context: str, game: dict[str, object]) -> tuple[float, float]:
    """Predict both teams' scores from context and the game's baseline scores.

    The same context embedding is passed to the two independently trained
    linear models. For each team, XGBoost receives three features: that team's
    linear prediction, its baseline score, and baseline minus linear score.

    Args:
        context: User-provided context accumulated for the current game.
        game: Upcoming-game record containing a two-score ``prediction`` list.

    Returns:
        A pair of floating-point XGBoost predictions in the order of
        ``game["teams"]``.
    """
    encoder, team_1_model, team_2_model, score_model = _load_inference_models()
    embedding = np.asarray(encoder.encode(context)[:VECTOR_LEN], dtype=float).reshape(
        1, -1
    )
    model_scores = np.asarray(
        [team_1_model.predict(embedding)[0], team_2_model.predict(embedding)[0]],
        dtype=float,
    )
    line_scores = np.asarray(game["prediction"], dtype=float)

    team_1_features = [
        model_scores[0],
        line_scores[0],
        line_scores[0] - model_scores[0],
    ]
    team_2_features = [
        model_scores[1],
        line_scores[1],
        line_scores[1] - model_scores[1],
    ]

    predictions = score_model.predict(
        np.asarray([team_1_features, team_2_features], dtype=float)
    )
    return float(predictions[0]), float(predictions[1])


def _build_qwen_prompt(context: str) -> str:
    """Return the user text in the same form used by Qwen fine-tuning.

    Training formats each example's ``input`` as the user message and uses
    ``SYS_PROMPT`` as the system message. Preserve that format here by passing
    the accumulated user context without adding matchup metadata or extra
    instructions; constrained generation supplies the score fields separately.
    """
    return context


@lru_cache(maxsize=1)
def _get_deployed_qwen_inference():
    """Create and cache a handle to the deployed Modal Qwen class."""
    inference_class = modal.Cls.from_name(QWEN_APP_NAME, "QwenInference")
    return inference_class()


def run_pipeline(
    context: str,
    game: dict[str, object],
    inference: object | None = None,
    route_query: str | None = None,
) -> tuple[str, tuple[float, float], tuple[int, int]]:
    """Run score prediction locally, then request a constrained Qwen response.

    ``context`` is embedded and used by the linear and XGBoost models.
    ``route_query`` is passed separately to Qwen for its latest-message topic
    classification; when omitted, the full context is used for routing. The
    Qwen call receives the rounded scores so its constrained output uses those
    exact values.

    Args:
        context: Current game's accumulated user context.
        game: Upcoming-game record containing team names and baseline scores.
        inference: Optional Modal class instance, useful for local orchestration.
            If omitted, a handle to the deployed Qwen class is used.
        route_query: Latest message to classify as on-topic or off-topic.

    Returns:
        A tuple of Qwen's response, raw floating-point scores, and rounded scores.
    """
    raw_scores = _predict_scores(context, game)
    # The fine-tuning examples use whole-number scores in their output format.
    updated_scores = tuple(round(score) for score in raw_scores)
    qwen_prompt = _build_qwen_prompt(context)

    if inference is None:
        inference = _get_deployed_qwen_inference()
    response = inference.generate_with_scores.remote(
        qwen_prompt,
        updated_scores[0],
        updated_scores[1],
        team_1_name=game["teams"][0],
        team_2_name=game["teams"][1],
        system_prompt=SYS_PROMPT,
        route_query=route_query or context,
    )
    return response, raw_scores, updated_scores


def main() -> None:
    """Run a one-shot terminal prediction through the complete pipeline.

    This local entry point lists available games, asks for one matchup and its
    context, runs the score models locally, and calls Qwen on Modal.
    """
    games = load_upcoming_games()
    print("Upcoming games:")
    for index, upcoming_game in enumerate(games, start=1):
        teams = upcoming_game["teams"]
        lines = upcoming_game["prediction"]
        print(
            f"  {index}. {teams[0]} vs {teams[1]} ({upcoming_game['year']}) "
            f"[current scores: {lines[0]}–{lines[1]}]"
        )

    while True:
        try:
            game_number = int(input("\nChoose a game number: ").strip())
        except ValueError:
            game_number = 0
        if 1 <= game_number <= len(games):
            break
        print(f"Enter a number from 1 to {len(games)}.")

    game = games[game_number - 1]
    query = input(
        f"\nWhat new information should update {game['teams'][0]} vs "
        f"{game['teams'][1]}?\nContext: "
    ).strip()
    if not query:
        raise ValueError("Please provide context to update the prediction.")

    print("Running the prediction pipeline...", flush=True)
    with modal.enable_output(), app.run():
        response, raw_scores, updated_scores = run_pipeline(
            query,
            game,
            inference=QwenInference(),
        )
    print(
        f"XGBoost scores: {game['teams'][0]} {raw_scores[0]:.2f}, "
        f"{game['teams'][1]} {raw_scores[1]:.2f}; "
        f"formatted as {updated_scores[0]}–{updated_scores[1]}.",
        flush=True,
    )
    print(f"\n{response}", flush=True)


if __name__ == "__main__":
    main()
