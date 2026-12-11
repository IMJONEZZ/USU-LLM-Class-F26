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
