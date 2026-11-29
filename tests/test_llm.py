from unittest.mock import Mock

import pytest

from src.llm import extract_logprobs, return_text, send_request


def test_send_request_returns():
    response = send_request("who is the current president of the united states?")
    text = return_text(response)
    assert isinstance(text, str)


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
