"""Turn the model's Yes and No log probabilities into a score and pick a question."""

import math


def sigmoid(x):
    """Logistic function: map any number to a value between 0 and 1."""
    return 1 / (1 + math.exp(-x))


def calculate_scores(response_probs: dict) -> list:
    """Score each candidate as ``sigmoid(Yes - No)``.

    Args:
        response_probs: One dict per candidate, with the log probabilities
            under the keys ``"Yes"`` and ``"No"``.

    Returns:
        One score per candidate: the model's chance of a Yes, meaning that
        the user answers correctly.
    """
    scores = []
    for response in response_probs:
        scores.append(sigmoid(response["Yes"] - response["No"]))
    return scores


# TODO: some kind of exploratory bandit
def pick_idx(scores: list):
    """Return the lowest score and its position (the first one on a tie)."""
    min_val = min(scores)
    min_idx = scores.index(min_val)
    return min_val, min_idx


def select_best(response_probs: dict):
    """Pick the candidate with the lowest score.

    Args:
        response_probs: One Yes/No log probability dict per candidate.

    Returns:
        A tuple ``(lowest_score, index_of_that_candidate)``.
    """
    scores = calculate_scores(response_probs)
    return pick_idx(scores)
