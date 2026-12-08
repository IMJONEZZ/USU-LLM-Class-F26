from datetime import UTC, datetime

from src.prompts import prompt_to_user_message
from src.schemas import MCQ, HistoryRecord, Inputs, Question


def make_mcq(n):
    return MCQ(stem=f"Question {n}?", key="right", distractors=["x", "y", "z"])


def test_q_count_matches_questions():
    history = [
        HistoryRecord(
            question=make_mcq(i),
            topic="t",
            response="right",
            confidence=4,
            correct=True,
            skipped=(i == 2),
            date=datetime(2026, 1, 1, tzinfo=UTC),
        )
        for i in range(4)
    ]
    candidates = [Question(question=make_mcq(10 + i), topic="t") for i in range(3)]
    inputs = Inputs(candidate_questions=candidates, history=history)

    prompts = prompt_to_user_message(inputs)

    answered = sum(1 for h in history if not h.skipped)
    assert len(prompts) == len(candidates)
    for prompt in prompts:
        assert prompt.count("<Q>") == answered + 1
