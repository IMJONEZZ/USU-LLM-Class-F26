"""Tests for local score inference and orchestration with the Qwen service."""

import json

import numpy as np
import pytest

import pipeline


def test_load_upcoming_games_validates_records(test_workspace, monkeypatch):
    games_path = test_workspace / ".pipeline_games.json"
    monkeypatch.setattr(pipeline, "GAMES_PATH", games_path)
    games_path.write_text(json.dumps([{"teams": ["A", "B"], "prediction": [1, 2]}]))
    assert pipeline.load_upcoming_games()[0]["teams"] == ["A", "B"]

    games_path.write_text("[]")
    with pytest.raises(ValueError, match="No upcoming games"):
        pipeline.load_upcoming_games()

    games_path.write_text(json.dumps([{"teams": ["A"], "prediction": [1, 2]}]))
    with pytest.raises(ValueError, match="Invalid teams/prediction"):
        pipeline.load_upcoming_games()


def test_load_inference_models_loads_all_assets(monkeypatch):
    loaded = []

    class Encoder:
        def __init__(self, model_id, device):
            loaded.append((model_id, device))

    class ScoreModel:
        def load_model(self, path):
            loaded.append(path)

    monkeypatch.setattr(
        pipeline,
        "joblib",
        type("Joblib", (), {"load": lambda p: loaded.append(p) or p}),
    )
    monkeypatch.setattr(pipeline.xgb, "XGBRegressor", ScoreModel)
    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Encoder)
    pipeline._load_inference_models.cache_clear()
    try:
        assets = pipeline._load_inference_models()
        assert len(assets) == 4
        assert loaded[0] == (pipeline.EMBEDDING_MODEL_ID, "cpu")
        assert loaded[-1] == str(pipeline.XGBOOST_PATH)
    finally:
        pipeline._load_inference_models.cache_clear()


def test_predict_scores_builds_expected_three_features(monkeypatch):
    calls = []

    class Encoder:
        def encode(self, context):
            assert context == "weather context"
            return np.arange(pipeline.VECTOR_LEN + 2)

    class LinearModel:
        def __init__(self, value):
            self.value = value

        def predict(self, values):
            assert values.shape == (1, pipeline.VECTOR_LEN)
            return [self.value]

    class XgbModel:
        def predict(self, features):
            calls.append(features.tolist())
            return [27.4, 19.6]

    monkeypatch.setattr(
        pipeline,
        "_load_inference_models",
        lambda: (Encoder(), LinearModel(20), LinearModel(22), XgbModel()),
    )
    scores = pipeline._predict_scores("weather context", {"prediction": [24, 21]})
    assert scores == (27.4, 19.6)
    assert calls[0] == [[20.0, 24.0, 4.0], [22.0, 21.0, -1.0]]


def test_prompt_is_accumulated_user_context():
    assert pipeline._build_qwen_prompt("Context one\n\nContext two") == (
        "Context one\n\nContext two"
    )


def test_deployed_inference_handle_is_cached(monkeypatch):
    calls = []
    expected = object()

    class FakeCls:
        @staticmethod
        def from_name(app_name, class_name):
            calls.append((app_name, class_name))
            return lambda: expected

    monkeypatch.setattr(pipeline.modal, "Cls", FakeCls)
    pipeline._get_deployed_qwen_inference.cache_clear()
    try:
        assert pipeline._get_deployed_qwen_inference() is expected
        assert pipeline._get_deployed_qwen_inference() is expected
        assert calls == [(pipeline.QWEN_APP_NAME, "QwenInference")]
    finally:
        pipeline._get_deployed_qwen_inference.cache_clear()


def test_run_pipeline_sends_rounded_scores_team_names_and_route(monkeypatch):
    calls = []

    class Inference:
        class Method:
            @staticmethod
            def remote(*args, **kwargs):
                calls.append((args, kwargs))
                return "formatted response"

        generate_with_scores = Method()

    monkeypatch.setattr(pipeline, "_predict_scores", lambda *_: (24.5, 18.2))
    game = {"teams": ["BYU", "Kansas"], "prediction": [24, 20]}
    result = pipeline.run_pipeline("combined context", game, Inference(), "latest")
    assert result == ("formatted response", (24.5, 18.2), (24, 18))
    args, kwargs = calls[0]
    assert args == ("combined context", 24, 18)
    assert kwargs["team_1_name"] == "BYU"
    assert kwargs["team_2_name"] == "Kansas"
    assert kwargs["route_query"] == "latest"


def test_main_runs_terminal_pipeline(monkeypatch):
    game = {"teams": ["BYU", "Kansas"], "year": 2026, "prediction": [24, 20]}
    monkeypatch.setattr(pipeline, "load_upcoming_games", lambda: [game])
    monkeypatch.setattr(
        "builtins.input", lambda _prompt="": "1" if "Choose" in _prompt else "snow"
    )
    monkeypatch.setattr(
        pipeline,
        "run_pipeline",
        lambda *args, **kwargs: ("response", (22.3, 20.8), (22, 21)),
    )

    class Context:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(pipeline.modal, "enable_output", Context)
    monkeypatch.setattr(pipeline.app, "run", Context)
    monkeypatch.setattr(pipeline, "QwenInference", lambda: object())
    pipeline.main()
