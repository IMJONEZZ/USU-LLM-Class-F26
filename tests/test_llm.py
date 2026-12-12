from unittest.mock import Mock, patch

import pytest
import requests
from dotenv import load_dotenv

from src.config import MODAL_URL, NO_TOKEN_ID, VLLM_URL, YES_TOKEN_ID
from src.llm import extract_logprobs, send_request

load_dotenv(".env.vllm")

URL = MODAL_URL + VLLM_URL
BODY = {"model": "llm", "prompt": "The capital of France is", "max_tokens": 1}


def test_send_request_returns():
    response = send_request("who is the current president of the united states?")
    assert isinstance(response.json()["choices"][0]["text"], str)


def fake_response(top_logprobs):
    response = Mock()
    response.json.return_value = {
        "choices": [
            {"logprobs": {"top_logprobs": [top_logprobs]}}
        ]  # when .json is called, return this
    }
    return response


def test_raises_when_no_yes_or_no():
    with pytest.raises(ValueError, match="Yes"):
        extract_logprobs(fake_response({" maybe": -0.5, " the": -1.0}))


def test_returns_probs_when_yes_present():
    probs = extract_logprobs(fake_response({" Yes": -0.5, " the": -1.0}))
    assert set(probs) == {"Yes"}


def test_returns_yes_and_no():
    probs = extract_logprobs(fake_response({"yes": -0.5, "no": -1.0}))
    keys = list(probs.keys())
    assert "No" in keys
    assert "Yes" in keys


@pytest.fixture(scope="module")
def warm_server():
    send_request("warm up")


def test_no_key_is_rejected(warm_server):
    response = requests.post(URL, json=BODY, timeout=60)
    assert response.status_code == 401


def test_right_key_returns_text(warm_server):
    response = send_request("The capital of France is")
    assert len(response.json()["choices"][0]["text"]) > 0


def test_send_request_asks_for_one_yes_no_token_with_the_api_key(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "test-key")
    with patch("src.llm.requests.Session") as session_cls:
        session = session_cls.return_value
        response = send_request("hello")

    assert session.post.call_args.args == (URL,)
    kwargs = session.post.call_args.kwargs
    assert kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert kwargs["json"] == {
        "model": "llm",
        "prompt": "hello",
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": 5,
        "allowed_token_ids": [YES_TOKEN_ID, NO_TOKEN_ID],
    }
    session.post.return_value.raise_for_status.assert_called_once()
    assert response is session.post.return_value


def test_send_request_retries_503_while_the_server_starts(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "test-key")
    with patch("src.llm.requests.Session") as session_cls:
        send_request("hello")

    prefix, adapter = session_cls.return_value.mount.call_args.args
    assert prefix == "https://"
    assert adapter.max_retries.total == 20
    assert 503 in adapter.max_retries.status_forcelist


def test_send_request_raises_on_an_error_status(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "test-key")
    with patch("src.llm.requests.Session") as session_cls:
        post = session_cls.return_value.post
        post.return_value.raise_for_status.side_effect = requests.HTTPError("401")
        with pytest.raises(requests.HTTPError):
            send_request("hello")
