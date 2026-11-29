import math


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def calculate_scores(response_probs: dict) -> list:
    scores = []
    for response in response_probs:
        scores.append(sigmoid(response["Yes"] - response["No"]))
    return scores


# TODO: some kind of exploratory bandit
def pick_idx(scores: list):
    min_val = min(scores)
    min_idx = scores.index(min_val)
    return min_val, min_idx


def select_best(response_probs: dict):
    scores = calculate_scores(response_probs)
    return pick_idx(scores)
