import os
import time
from unittest.mock import patch

import pytest
import requests
from dotenv import load_dotenv

from src.config import MODEL_NAME
from src.modal_server import (
    app,
    download_original_model,
    models_volume,
    select_hardest_question,
)
from src.schemas import MCQ, Inputs, Question

MIN_WEIGHTS_BYTES = (
    1_000_000  # a git-lfs pointer file is ~100 bytes; real weights are GBs
)
from src.config import MODAL_URL, STARTUP_TIMEOUT, VLLM_URL

load_dotenv(".env.vllm")

URL = MODAL_URL + VLLM_URL
BODY = {"model": "llm", "prompt": "The capital of France is", "max_tokens": 1}
POLL_SECONDS = 10
GRACE_SECONDS = 120  # extra wait so a slow start fails in the test, not in the loop


@pytest.fixture(scope="module")
def startup_seconds():
    # poll the unauthenticated /health route until the server answers 200
    start = time.monotonic()
    while time.monotonic() - start < STARTUP_TIMEOUT + GRACE_SECONDS:
        try:
            if requests.get(MODAL_URL + "/health", timeout=10).status_code == 200:
                return time.monotonic() - start
        except requests.RequestException:
            pass  # 503s and connection errors are expected while it starts
        time.sleep(POLL_SECONDS)
    pytest.fail("server never became healthy")


@pytest.mark.integration
def test_starts_within_startup_timeout(startup_seconds):
    print(f"ready after {startup_seconds:.0f}s")
    assert startup_seconds < STARTUP_TIMEOUT


@pytest.mark.integration
def test_missing_key_rejected(startup_seconds):
    response = requests.post(URL, json=BODY, timeout=60)
    assert response.status_code == 401


@pytest.mark.integration
def test_wrong_key_rejected(startup_seconds):
    headers = {"Authorization": "Bearer not-the-key"}
    response = requests.post(URL, json=BODY, headers=headers, timeout=60)
    assert response.status_code == 401


@pytest.mark.integration
def test_right_key_accepted(startup_seconds):
    # control: proves the 401s above come from the key, not a broken server
    headers = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"}
    response = requests.post(URL, json=BODY, headers=headers, timeout=60)
    assert response.status_code == 200


@pytest.mark.integration
def test_download_leaves_model_on_volume():
    with app.run():
        download_original_model.remote()

    # listdir from outside a container reads the last committed state of the volume
    entries = models_volume.listdir(MODEL_NAME, recursive=True)
    sizes = {entry.path.split("/")[-1]: entry.size for entry in entries}
    assert "config.json" in sizes
    assert sizes.get("model.safetensors", 0) > MIN_WEIGHTS_BYTES


def make_question(stem):
    return Question(question=MCQ(stem=stem, key="k", distractors=["a", "b"]), topic="t")


def run_select_hardest_question(n_candidates, fake_probs):
    inputs = Inputs(
        candidate_questions=[make_question(f"q{i}") for i in range(n_candidates)],
        history=[],
    )
    with (
        patch("src.llm.send_request") as send,
        patch("src.llm.extract_logprobs", side_effect=fake_probs),
    ):
        return select_hardest_question(inputs), send


def test_picks_candidate_least_likely_correct():
    probs = [
        {"Yes": -0.1, "No": -2.3},  # likely correct
        {"Yes": -2.0, "No": -0.2},  # least likely correct
        {"Yes": -1.0, "No": -1.0},
    ]
    result, _ = run_select_hardest_question(3, probs)
    assert result["index"] == 1


def test_one_request_per_candidate():
    probs = [{"Yes": -1.0, "No": -1.0}] * 4
    _, send = run_select_hardest_question(4, probs)
    assert send.call_count == 4


def test_result_shape():
    result, _ = run_select_hardest_question(
        2, [{"Yes": -1.0, "No": -0.5}, {"Yes": -0.5, "No": -1.0}]
    )
    assert set(result) == {"index", "selected_by", "p_selected"}
    assert result["selected_by"] == "lowest"
    assert 0.0 <= result["p_selected"] <= 1.0


def test_missing_yes_no_raises():
    with pytest.raises(ValueError):
        run_select_hardest_question(
            1, ValueError("LLM did not return tokens 'Yes' or 'No'")
        )


def test_no_candidates_raises():
    with pytest.raises(ValueError):
        run_select_hardest_question(0, [])
