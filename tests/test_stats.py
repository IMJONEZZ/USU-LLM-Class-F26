import pytest

from src.stats import calculate_scores, pick_idx, select_best, sigmoid


def test_sigmoid_of_zero_is_half():
    assert sigmoid(0) == 0.5


def test_calculate_scores_one_score_per_response():
    responses = [{"Yes": -0.5, "No": -1.5}, {"Yes": -1.5, "No": -0.5}]
    scores = calculate_scores(responses)
    assert scores == [pytest.approx(0.731, abs=1e-3), pytest.approx(0.269, abs=1e-3)]


def test_pick_idx_returns_lowest_value_and_index():
    assert pick_idx([0.7, 0.2, 0.9]) == (0.2, 1)


def test_select_best_picks_lowest_score():
    responses = [
        {"Yes": -0.2, "No": -2.0},  # high chance of Yes
        {"Yes": -2.0, "No": -0.2},  # low chance of Yes
        {"Yes": -1.0, "No": -1.0},  # even
    ]
    value, idx = select_best(responses)
    assert idx == 1
    assert value < 0.5
