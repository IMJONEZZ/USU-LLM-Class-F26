"""Tests for data preparation and batched summary orchestration."""

import json

import numpy as np
import pytest

import stats_to_summary as summary


def test_spread_magnitude_handles_valid_and_malformed_inputs():
    assert summary._spread_magnitude("Team A -3.5") == 3.5
    assert summary._spread_magnitude("Team A +2") == 2.0
    assert summary._spread_magnitude(None) is None
    assert summary._spread_magnitude("invalid") is None


def test_filter_game_stats_removes_noise_and_normalizes_values():
    stats = {
        "A": [
            {"category": "totalFumbles", "stat": "2"},
            {"category": "puntReturnYards", "stat": "29"},
            {"category": "puntReturnYards", "stat": "30"},
            {"category": "puntReturnTDs", "stat": "0"},
            {"category": "puntReturnTDs", "stat": "1"},
            {"category": "totalPenaltiesYards", "stat": "5-47"},
            {"category": "totalPenaltiesYards", "stat": "bad-yards"},
            {"category": "interceptionTDs", "stat": "1"},
            {"category": "kickReturnTDs", "stat": "1"},
            {"category": "defensiveTDs", "stat": "3"},
            {"category": "defensiveTDs", "stat": "2"},
            {"category": "passingTDs", "stat": "not a number"},
        ]
    }
    filtered = summary.filter_game_stats(stats)["A"]
    assert filtered == [
        {"category": "puntReturnYards", "stat": "30"},
        {"category": "puntReturnTDs", "stat": "1"},
        {"category": "totalPenaltiesYards", "stat": 47},
        {"category": "totalPenaltiesYards", "stat": "bad-yards"},
        {"category": "interceptionTDs", "stat": "1"},
        {"category": "kickReturnTDs", "stat": "1"},
        {"category": "defensiveTDs", "stat": 1},
        {"category": "passingTDs", "stat": "not a number"},
    ]
    assert stats["A"][5]["stat"] == "5-47"


def test_team_season_stats_loads_lazily_and_reports_missing_record(
    test_workspace, monkeypatch
):
    source = test_workspace / ".team_stats.json"
    source.write_text(
        json.dumps([{"teamName": "BYU", "stats": {"2026": {"points": 30}}}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(summary, "TEAM_STATS_PATH", source)
    monkeypatch.setattr(summary, "TEAM_STATS_LOOKUP", None)
    assert summary.get_team_season_stats("BYU", 2026) == {"points": 30}
    with pytest.raises(KeyError, match="No season stats found for 'BYU' in 2025"):
        summary.get_team_season_stats("BYU", 2025)


def test_season_stat_ratio_and_rounding():
    values = {"yards": 250, "plays": 50, "score": 12.345, "name": "team", "flag": True}
    assert summary._season_stat_ratio(values, "yards", "plays") == 5
    assert summary._season_stat_ratio(values, "yards", 25) == 10
    assert summary._round_season_value(values["score"]) == 12.35
    assert summary._round_season_value(values["name"]) == "team"
    assert summary._round_season_value(values["flag"]) is True


def test_game_season_stat_comp_formats_direct_ratio_pairs_and_skips_unmapped():
    game_stats = {
        "A": [
            {"category": "passingTDs", "stat": 2},
            {"category": "yardsPerRushAttempt", "stat": 4.5},
            {"category": "fourthDownEff", "stat": "2-3"},
            {"category": "puntReturnYards", "stat": 22},
            {"category": "unknownExcluded", "stat": 1},
        ],
        "B": [
            {"category": "passingTDs", "stat": 1},
            {"category": "yardsPerRushAttempt", "stat": 3.2},
            {"category": "fourthDownEff", "stat": "1-2"},
            {"category": "puntReturnYards", "stat": 12},
            {"category": "unknownExcluded", "stat": 1},
        ],
    }
    table = {
        "passingTDs": "passingTDs",
        "yardsPerRushAttempt": ["yards", "attempts", "div"],
        "fourthDownEff": ["conversions", "downs", "stat"],
        "puntReturnYards": "kickReturnYards",
        "unknownExcluded": None,
    }
    season_1 = {
        "passingTDs": 2.456,
        "passingTDsOpponent": 1.2,
        "yards": 240,
        "attempts": 60,
        "yardsOpponent": 210,
        "attemptsOpponent": 50,
        "conversions": 2,
        "downs": 3,
        "conversionsOpponent": 1,
        "downsOpponent": 4,
    }
    season_2 = {
        "passingTDs": 1,
        "passingTDsOpponent": 2,
        "yards": 180,
        "attempts": 60,
        "yardsOpponent": 240,
        "attemptsOpponent": 60,
        "conversions": 1,
        "downs": 2,
        "conversionsOpponent": 2,
        "downsOpponent": 3,
    }
    result = summary.game_season_stat_comp(game_stats, season_1, season_2, table)
    assert [stat["category"] for stat in result["Team 1"]] == [
        "passingTDs",
        "yardsPerRushAttempt",
        "fourthDownEff",
    ]
    assert result["Team 1"][0] == {
        "category": "passingTDs",
        "game_stat": 2,
        "season_avg": 2.46,
        "team 2 season_avg_allowed": 2,
    }
    assert result["Team 1"][1]["season_avg"] == 4.0
    assert result["Team 1"][1]["team 2 season_avg_allowed"] == 4.0
    assert result["Team 2"][2]["team 1 season_avg_allowed"] == "1-4"


def test_generate_batch_validates_lengths_and_decodes_new_tokens(monkeypatch):
    import sys
    import types

    class Batch(dict):
        def to(self, _device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return Batch(input_ids=np.array([[1, 2], [1, 2]]))

        def batch_decode(self, tokens, **kwargs):
            assert tokens.tolist() == [[3], [4]]
            return ["one", "two"]

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            return np.array([[1, 2, 3], [1, 2, 4]])

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            inference_mode=lambda: __import__("contextlib").nullcontext()
        ),
    )
    service_class = summary.QwenInference._get_user_cls()
    service = object.__new__(service_class)
    service.tokenizer = Tokenizer()
    service.model = Model()
    assert service.generate_batch(["q1", "q2"], ["s1", "s2"]) == ["one", "two"]
    assert service.tokenizer.messages[0][0] == {"role": "system", "content": "s1"}
    with pytest.raises(ValueError, match="matching lengths"):
        service.generate_batch(["q"], [])


def test_main_filters_batches_and_writes_results(test_workspace, monkeypatch):
    games_path = test_workspace / ".summary_games.json"
    prompts_dir = test_workspace
    output_dir = test_workspace
    prompt_files = ((".test_game_prompt", ".test_season_prompt"),)
    for prompt_name in prompt_files[0]:
        (prompts_dir / f"{prompt_name}.txt").write_text(prompt_name)

    base_game = {
        "game_id": 123,
        "teams": ["A", "B"],
        "year": 2026,
        "prediction": [
            {"formattedGameSpread": "A -3.5", "gameTotal": 42, "provider": "P"}
        ],
        "gameStats": {"A": [{"category": "passingTDs", "stat": 2}], "B": []},
    }
    invalid_games = [
        {**base_game, "year": 2015},
        {**base_game, "prediction": [{}]},
        {**base_game, "prediction": [{"formattedGameSpread": "bad", "gameTotal": 42}]},
        {**base_game, "prediction": [{"formattedGameSpread": "A -9", "gameTotal": 42}]},
        {
            **base_game,
            "prediction": [{"formattedGameSpread": "A -3", "gameTotal": None}],
        },
    ]
    valid_games = [base_game.copy() for _ in range(2165)]
    valid_games[-1] = {
        **base_game,
        "game_id": 456,
        "teams": ["C", "D"],
        "gameStats": {"C": [], "D": []},
    }
    games = invalid_games + valid_games
    games_path.write_text(json.dumps(games), encoding="utf-8")
    monkeypatch.setattr(summary, "GAMES_PATH", games_path)
    monkeypatch.setattr(summary, "PROMPTS_DIR", prompts_dir)
    monkeypatch.setattr(summary, "OUTPUT_PATH", output_dir)
    monkeypatch.setattr(summary, "PROMPT_FILES", prompt_files)
    monkeypatch.setattr(summary, "filter_game_stats", lambda stats: stats)
    monkeypatch.setattr(
        summary,
        "get_team_season_stats",
        lambda team, _year: (
            (_ for _ in ()).throw(KeyError("missing"))
            if team == "A"
            else {"passingTDs": 1}
        ),
    )
    monkeypatch.setattr(
        summary,
        "game_season_stat_comp",
        lambda *_args: {"Team 1": [], "Team 2": []},
    )

    class Method:
        @staticmethod
        def remote(queries, systems):
            assert len(queries) == len(systems)
            return [f"summary {index}" for index in range(len(queries))]

    class FakeInference:
        generate_batch = Method()

    monkeypatch.setattr(summary, "QwenInference", lambda: FakeInference())
    summary.main()

    output = json.loads((output_dir / "inference_summary_41.json").read_text())
    assert len(output) == 2
    assert output[0]["summaries"] == [
        {"name": ".test_game_prompt", "summary": "summary 0"}
    ]
    assert [entry["name"] for entry in output[1]["summaries"]] == [
        ".test_game_prompt",
        ".test_season_prompt",
    ]
    assert output[0]["formattedGameSpread"] == "A -3.5"
    assert output[0]["gameTotal"] == 42.0
