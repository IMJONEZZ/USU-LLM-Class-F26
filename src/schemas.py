"""Data models for questions, answer history and the tool input."""

from datetime import datetime

from pydantic import BaseModel, Field


class MCQ(BaseModel):
    """A multiple-choice question: the stem, the correct key and the wrong options."""

    stem: str
    key: str
    distractors: list[str]


class Question(BaseModel):
    """A multiple-choice question with the topic it belongs to."""

    question: MCQ
    topic: str


class HistoryRecord(Question):
    """A question the user has seen, with their response, confidence (1 to 5),
    whether it was correct, whether it was skipped, and when."""

    response: str = None
    confidence: int | None = Field(None, ge=1, le=5)
    correct: bool = None
    skipped: bool
    date: datetime


class Inputs(BaseModel):
    """Input of the MCP tool: the questions to choose from and the user's history."""

    candidate_questions: list[Question]
    history: list[HistoryRecord]
