"""Opt-in output checks against the deployed, fine-tuned Qwen model.

Set ``RUN_QWEN_OUTPUT_TESTS=1`` to run these tests. They call the deployed
Modal A10 service and require an authenticated Modal CLI, a running Qwen app,
and the trained adapter. They are skipped during ordinary local test runs.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_QWEN_OUTPUT_TESTS") != "1",
    reason="Set RUN_QWEN_OUTPUT_TESTS=1 to call the deployed Qwen model.",
)


def _predict(prompt: str) -> str:
    """Send a prompt through the same constrained method used by the web app."""
    import modal

    inference_class = modal.Cls.from_name("qwen-14b-lora-inference", "QwenInference")
    inference = inference_class()
    return inference.generate_with_scores.remote(
        prompt,
        24,
        21,
        route_query=prompt,
    )


def test_deployed_model_redirects_non_football_context():
    response = _predict("How do I bake sourdough bread?")
    assert response == (
        "That's outside the purpose of this chat. I'm here to help predict "
        "American football matchups using teams' offenses and defenses. "
        "Share a football game and any matchup context, and I can help "
        "estimate the score."
    )


def test_deployed_model_requests_missing_team_defense_context():
    prompt = (
        "Team 1 has a strong passing offense with an accurate quarterback and "
        "fast receivers. Team 2 also has a productive offense, with a mobile "
        "quarterback and an effective running game."
    )
    response = _predict(prompt)
    lowered = response.lower()
    assert "**new prediction**" in lowered
    assert "**team 1** (team1): 24" in lowered
    assert "**team 2** (team2): 21" in lowered
    assert "more context is needed" in lowered
    assert "team 1's defense" in lowered
    assert "team 2's defense" in lowered
