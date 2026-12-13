"""Tests for per-game Gradio conversation state and callbacks."""

import importlib

import pytest

import pipeline

# ``data/`` is gitignored, so a clean CI checkout has no upcoming_games.json.
# Supply fixture games while importing frontend, which loads its choices then.
original_game_loader = pipeline.load_upcoming_games
pipeline.load_upcoming_games = lambda: [
    {"teams": ["Test Away", "Test Home"], "prediction": [21, 17]}
]
try:
    frontend = importlib.import_module("frontend")
finally:
    pipeline.load_upcoming_games = original_game_loader


def test_chat_turn_accumulates_context_and_keeps_game_histories(monkeypatch):
    calls = []
    monkeypatch.setattr(
        frontend,
        "run_pipeline",
        lambda context, game, route_query=None: (
            calls.append((context, game, route_query)) or ("answer", None, None)
        ),
    )
    game_1 = {"teams": ["A", "B"]}
    game_2 = {"teams": ["C", "D"]}
    monkeypatch.setattr(frontend, "GAMES", [game_1, game_2])

    history, textbox, state = frontend._chat_turn(" first ", 0, {})
    assert textbox == ""
    assert history == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
    ]
    history, _, state = frontend._chat_turn("second", 0, state)
    assert state[0]["context"] == "first\n\nsecond"
    assert calls[-1] == ("first\n\nsecond", game_1, "second")

    _, _, state = frontend._chat_turn("other game", 1, state)
    assert state[1]["context"] == "other game"
    assert state[0]["history"] == history


def test_chat_turn_empty_or_missing_game(monkeypatch):
    assert frontend._chat_turn("  ", 0, {0: {"history": ["old"]}}) == (
        ["old"],
        "",
        {0: {"history": ["old"]}},
    )
    with pytest.raises(frontend.gr.Error, match="Select a game"):
        frontend._chat_turn("hello", None, {})


def test_chat_turn_wraps_pipeline_errors(monkeypatch):
    monkeypatch.setattr(frontend, "GAMES", [{"teams": ["A", "B"]}])

    def fail(*_args, **_kwargs):
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(frontend, "run_pipeline", fail)
    with pytest.raises(frontend.gr.Error, match="backend unavailable"):
        frontend._chat_turn("hello", 0, {})


def test_show_and_clear_game_conversation():
    state = {
        0: {"history": [{"role": "user", "content": "one"}], "context": "one"},
        1: {"history": [{"role": "user", "content": "two"}], "context": "two"},
    }
    assert frontend._show_game_conversation(1, state) == (
        state[1]["history"],
        "",
    )
    assert frontend._show_game_conversation(None, state) == ([], "")
    history, textbox, updated = frontend._clear_hypothesis(0, state)
    assert (history, textbox) == ([], "")
    assert 0 not in updated and 1 in updated
    assert frontend._clear_hypothesis(None, state)[2] == state


def test_build_demo_wires_interactive_components():
    demo = frontend.build_demo()
    assert demo.title == "Football Score Prediction Chat"
    assert len(demo.blocks) > 0
