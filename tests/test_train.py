import json
import random

import pytest

from src.train import create_train_test_split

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
