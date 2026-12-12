from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.client_script import MCP_URL, TOOL_NAME, call_api, transform_for_api
from src.schemas import MCQ, Question

GOOD_QUESTION = Question(
    question=MCQ(
        stem="What does HTTP stand for?",
        key="HyperText Transfer Protocol",
        distractors=[
            "High Transfer Text Protocol",
            "Hyper Tool Transfer Process",
            "Host Text Transfer Protocol",
        ],
    ),
    topic="web apis",
)
FAKE_DATA_PATH = "data/fake_data.jsonl"


def test_transform_reads_correctly():
    history = transform_for_api(FAKE_DATA_PATH)
    assert (
        history[0].response
        == "Path segments are plain strings in the URL, so only scalar types can be parsed from them"
    )


def test_call_api_returns_int():
    several_questions = [GOOD_QUESTION for _ in range(3)]
    answer = call_api(questions=several_questions, history_path=FAKE_DATA_PATH)
    assert isinstance(answer, int)


def fake_mcp_client(index):
    client = MagicMock()
    client.call_tool = AsyncMock(return_value=MagicMock(data={"index": index}))
    client_cls = MagicMock()
    client_cls.return_value.__aenter__.return_value = client
    return client_cls, client


def test_call_api_sends_the_inputs_to_the_tool_and_returns_its_index(monkeypatch):
    monkeypatch.setenv("MODAL_ID", "key-id")
    monkeypatch.setenv("MODAL_SECRET", "key-secret")
    client_cls, client = fake_mcp_client(index=2)
    with (
        patch("src.client_script.Client", client_cls),
        patch("src.client_script.StreamableHttpTransport") as transport_cls,
    ):
        index = call_api(questions=[GOOD_QUESTION] * 3, history_path=FAKE_DATA_PATH)

    assert index == 2
    transport_cls.assert_called_once_with(
        url=MCP_URL, headers={"Modal-Key": "key-id", "Modal-Secret": "key-secret"}
    )
    client_cls.assert_called_once_with(transport_cls.return_value, timeout=300)
    tool_name, arguments = client.call_tool.call_args.args
    assert tool_name == TOOL_NAME
    assert len(arguments["inputs"]["candidate_questions"]) == 3
    assert len(arguments["inputs"]["history"]) > 0


def test_call_api_needs_the_modal_keys(monkeypatch):
    monkeypatch.delenv("MODAL_ID", raising=False)
    monkeypatch.setenv("MODAL_SECRET", "key-secret")
    with pytest.raises(KeyError):
        call_api(questions=[GOOD_QUESTION], history_path=FAKE_DATA_PATH)


def test_call_api_lets_a_tool_error_through(monkeypatch):
    monkeypatch.setenv("MODAL_ID", "key-id")
    monkeypatch.setenv("MODAL_SECRET", "key-secret")
    client_cls, client = fake_mcp_client(index=0)
    client.call_tool.side_effect = RuntimeError("tool failed")
    with (
        patch("src.client_script.Client", client_cls),
        patch("src.client_script.StreamableHttpTransport"),
        pytest.raises(RuntimeError, match="tool failed"),
    ):
        call_api(questions=[GOOD_QUESTION], history_path=FAKE_DATA_PATH)
