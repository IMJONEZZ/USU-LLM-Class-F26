from unittest.mock import Mock

import pytest
import requests
from dotenv import load_dotenv

from src.config import MODAL_URL, VLLM_URL
from src.llm import extract_logprobs, return_text, send_request

load_dotenv(".env.vllm")

URL = MODAL_URL + VLLM_URL
BODY = {"model": "llm", "prompt": "The capital of France is", "max_tokens": 1}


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


@pytest.fixture(scope="module")
def warm_server():
    send_request("warm up")


def test_no_key_is_rejected(warm_server):
    response = requests.post(URL, json=BODY, timeout=60)
    assert response.status_code == 401


def test_right_key_returns_text(warm_server):
    text = return_text(send_request("The capital of France is"))
    assert len(text) > 0
