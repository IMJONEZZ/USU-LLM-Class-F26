"""Client of the MCP server: build the tool input from a history file and call the tool."""

from dotenv import load_dotenv

load_dotenv()

import asyncio
import json
import os

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from src.schemas import MCQ, HistoryRecord, Inputs, Question

MCP_URL = "https://madisonbsperry--optimized-learning-web.us-east.modal.run/mcp"
TOOL_NAME = "select_hardest_question"


def transform_for_api(history_path: str) -> list[HistoryRecord]:
    """Read a history file (one JSON object per line) into history records.

    Rows whose status is not ``"answered"`` are dropped. The options other
    than the key become the distractors.

    Args:
        history_path: Path of the JSONL history file.

    Returns:
        One ``HistoryRecord`` per answered row.
    """
    with open(history_path, "r") as h:
        history = []
        for line in h:
            record = json.loads(line)
            if record["status"] != "answered":
                continue  # skipped rows have no answer

            key = record["key"]
            answer = record["answer"]
            distractors = [
                record["options"][option]
                for option in record["options"]
                if option != key
            ]

            line_history = HistoryRecord(
                question=MCQ(
                    stem=record["question"],
                    key=record["options"][key],
                    distractors=distractors,
                ),
                topic=record["concept"],
                response=record["options"][answer],
                confidence=record["confidence"],
                correct=record["correct"],
                skipped=False,
                date=record["ts"],
            )
            history.append(line_history)

    return history


def call_api(questions: list[Question], history_path: str) -> int:
    """Ask the MCP server which candidate question to show next.

    The ``MODAL_ID`` and ``MODAL_SECRET`` environment variables are sent as
    the proxy auth headers.

    Args:
        questions: The candidate questions.
        history_path: Path of the user's history file.

    Returns:
        The position of the chosen question in ``questions``.
    """

    history = transform_for_api(history_path)

    question_input = Inputs(candidate_questions=questions, history=history)

    headers = {
        "Modal-Key": os.environ["MODAL_ID"],
        "Modal-Secret": os.environ["MODAL_SECRET"],
    }

    async def call_tool():
        transport = StreamableHttpTransport(url=MCP_URL, headers=headers)
        async with Client(transport, timeout=300) as client:
            return await client.call_tool(
                TOOL_NAME, {"inputs": question_input.model_dump(mode="json")}
            )

    result = asyncio.run(call_tool())
    return result.data["index"]
