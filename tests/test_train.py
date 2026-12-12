import json
import math
import random
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import torch

from src.config import BATCH_SIZE, NO_TOKEN_ID, YES_TOKEN_ID
from src.schemas import MCQ, HistoryRecord
from src.train import (
    StepTimer,
    build_examples,
    compute_max_length,
    create_train_test_split,
    evaluate_dataset,
    score_predictions,
)

N_RECORDS = 60
SKIP_EVERY = 10


@pytest.fixture
def big_history_path(tmp_path):
    rng = random.Random(0)
    path = tmp_path / "history.jsonl"
    with open(path, "w") as f:
        for i in range(N_RECORDS):
            skipped = i % SKIP_EVERY == SKIP_EVERY - 1
            key = rng.choice("abcd")
            answer = "a" if skipped else rng.choice("abcd")
            record = {
                "id": f"c{i}",
                "ts": f"2026-11-{1 + i // 24:02d}T{i % 24:02d}:00:00Z",
                "participant": "p01",
                "concept": f"concept-{i % 5}",
                "question": f"Question number {i}?",
                "options": {
                    letter: f"option {letter} for question {i}" for letter in "abcd"
                },
                "key": key,
                "status": "skipped" if skipped else "answered",
                "answer": answer,
                "confidence": None if skipped else rng.randint(1, 5),
                "correct": False if skipped else answer == key,
            }
            f.write(json.dumps(record) + "\n")
    return path


def test_split_has_three_nonempty_parts(big_history_path):
    splits = create_train_test_split(big_history_path)
    assert set(splits) == {"train", "validation", "test"}
    assert all(len(part) > 0 for part in splits.values())


def test_rows_are_prompt_completion_pairs(big_history_path):
    train = create_train_test_split(big_history_path)["train"]
    assert train.column_names == ["prompt", "completion"]
    assert set(train["completion"]) <= {" Yes", " No"}
    assert all(prompt.endswith("<cr>") for prompt in train["prompt"])


def test_time_folds_train_on_the_past_and_validate_on_the_next_chunk(big_history_path):
    from src.config import TEST_FRAC
    from src.train import build_examples, time_folds

    examples = build_examples(big_history_path)
    folds = time_folds(big_history_path, n_folds=5)
    assert len(folds) == 5
    for train, val in folds:
        i = len(train)
        assert train["prompt"] == [e["prompt"] for e in examples[:i]]
        assert val["prompt"] == [e["prompt"] for e in examples[i : i + len(val)]]
    # the last fold ends where the test set begins; test examples are never used
    last_train, last_val = folds[-1]
    n_test = math.ceil(TEST_FRAC * len(examples))
    assert len(last_train) + len(last_val) == len(examples) - n_test


def make_record(stem, correct, skipped):
    return HistoryRecord(
        question=MCQ(stem=stem, key="k", distractors=["a", "b"]),
        topic="t",
        response="k",
        confidence=3,
        correct=correct,
        skipped=skipped,
        date=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_build_examples_leaves_out_skipped_records():
    records = [
        make_record("stem-zero", True, False),
        make_record("stem-skipped", True, True),
        make_record("stem-two", False, False),
    ]
    with patch("src.train.transform_for_api", return_value=records):
        examples = build_examples("ignored.jsonl")

    assert [e["completion"] for e in examples] == [" Yes", " No"]
    assert all("stem-skipped" not in e["prompt"] for e in examples)
    assert "stem-zero" in examples[1]["prompt"]  # earlier answers form the history


class FakeBatch(dict):
    def to(self, device):
        return self


def fake_tokenizer(prompts, padding, return_tensors):
    return FakeBatch(row_ids=[int(p[1:]) for p in prompts])


def fake_model_logits(row_ids):
    # even rows score Yes above No, odd rows the reverse
    logits = torch.zeros(len(row_ids), 3, max(YES_TOKEN_ID, NO_TOKEN_ID) + 1)
    for row, i in enumerate(row_ids):
        logits[row, -1, YES_TOKEN_ID] = 2.0 if i % 2 == 0 else -1.0
    return SimpleNamespace(logits=logits)


def test_evaluate_dataset_predicts_yes_when_the_yes_logit_is_higher():
    n = BATCH_SIZE + 2  # forces a second, shorter batch
    dataset = {
        "prompt": [f"p{i}" for i in range(n)],
        "completion": [" Yes" if i < 3 else " No" for i in range(n)],
    }
    model = MagicMock(side_effect=fake_model_logits)
    model.device = "cpu"

    results = evaluate_dataset(dataset, fake_tokenizer, model)

    assert model.call_count == 2
    assert list(results.columns) == ["true_yes", "pred_yes", "yes_logit", "no_logit"]
    assert results.true_yes.tolist() == [i < 3 for i in range(n)]
    assert results.pred_yes.tolist() == [i % 2 == 0 for i in range(n)]
    assert results.yes_logit.tolist() == [2.0 if i % 2 == 0 else -1.0 for i in range(n)]
    assert results.no_logit.tolist() == [0.0] * n


def test_score_predictions_counts_hits_and_misses():
    results = pd.DataFrame(
        {
            "true_yes": [True, True, True, False, False, False],
            "pred_yes": [True, True, False, True, False, False],
        }
    )
    scores = score_predictions(results)
    assert scores["n"] == 6
    assert scores["true_yes"] == 3
    assert scores["pred_yes"] == 3
    assert scores["accuracy"] == pytest.approx(4 / 6)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)


def test_score_predictions_gives_zero_when_nothing_is_predicted_yes():
    results = pd.DataFrame({"true_yes": [True, False], "pred_yes": [False, False]})
    scores = score_predictions(results)
    assert scores["precision"] == 0.0
    assert scores["recall"] == 0.0
    assert scores["accuracy"] == 0.5


def test_step_timer_keeps_each_step_time_and_the_peak_memory():
    timer = StepTimer()
    with patch("src.train.torch.cuda") as cuda:
        cuda.max_memory_allocated.side_effect = [100, 300, 200]
        cuda.max_memory_reserved.side_effect = [10, 20, 15]
        for _ in range(3):
            timer.on_step_begin(None, None, None)
            timer.on_step_end(None, None, None)

    assert len(timer.times) == 3
    assert all(t >= 0 for t in timer.times)
    assert timer.peak_allocated == 300
    assert timer.peak_reserved == 20
    assert cuda.reset_peak_memory_stats.call_count == 3


def test_compute_max_length_is_the_longest_prompt_plus_completion_plus_one():
    examples = [
        {"prompt": "a b", "completion": " c"},
        {"prompt": "a b c d", "completion": " e"},
    ]

    def tokenize(text):
        return SimpleNamespace(input_ids=text.split())

    tokenizer = MagicMock(side_effect=tokenize)
    with (
        patch(
            "src.train.AutoTokenizer.from_pretrained", return_value=tokenizer
        ) as load,
        patch("src.train.build_examples", return_value=examples),
    ):
        length = compute_max_length("some/model", "history.jsonl")

    load.assert_called_once_with("some/model")
    assert length == 6  # 5 tokens in the longest example, plus the end token
