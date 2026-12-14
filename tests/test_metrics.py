"""Tests for script detection, throughput metrics, and greedy acceptance replay."""

import pytest

from src.metrics import (
    arabic_script_ratio,
    compute_generation_metrics,
    detect_script_language,
    is_arabic_script_char,
    replay_greedy_speculation,
)


def test_script_detection():
    assert is_arabic_script_char("ا")
    assert is_arabic_script_char("ٹ")
    assert not is_arabic_script_char("A")

    assert arabic_script_ratio("") == 0.0
    assert arabic_script_ratio("12345 !!!") == 0.0
    assert arabic_script_ratio("Hello world") == 0.0
    assert arabic_script_ratio("سلام دنیا") == 1.0
    assert 0.4 < arabic_script_ratio("Hello سلام") < 0.6

    assert detect_script_language("Explain solar panels.") == "en"
    assert detect_script_language("سولر پینل کیسے کام کرتے ہیں؟") == "ur"


def test_compute_generation_metrics():
    m = compute_generation_metrics("abcd", generated_tokens=2, elapsed_seconds=0.5)
    assert m.generated_tokens == 2
    assert m.output_chars == 4
    assert m.tokens_per_char == pytest.approx(0.5)
    assert m.tokens_per_sec == pytest.approx(4.0)
    assert m.chars_per_sec == pytest.approx(8.0)

    empty = compute_generation_metrics("", generated_tokens=0, elapsed_seconds=1.0)
    assert empty.tokens_per_char == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        compute_generation_metrics("hi", generated_tokens=-1, elapsed_seconds=1.0)
    with pytest.raises(ValueError, match="positive"):
        compute_generation_metrics("hi", generated_tokens=1, elapsed_seconds=0.0)


def test_replay_greedy_speculation_all_accepted():
    # 10 tokens, k=4:
    # step 1: pos=0, draft 4, accept 4 + 1 bonus -> pos=5
    # step 2: pos=5, draft 4, accept 4 + 1 bonus -> pos=10
    target = list(range(10))
    draft = list(range(10))
    stats = replay_greedy_speculation(target, draft, k=4)

    assert stats.k == 4
    assert stats.total_target_tokens == 10
    assert stats.verification_steps == 2
    assert stats.total_drafted == 8
    assert stats.total_accepted == 8
    assert stats.acceptance_rate == pytest.approx(1.0)
    assert stats.mean_accepted_per_step == pytest.approx(4.0)
    assert stats.mean_tokens_per_step == pytest.approx(5.0)
    assert stats.position_match_rate == pytest.approx(1.0)


def test_replay_greedy_speculation_with_rejections():
    # 6 tokens, k=3:
    # step 1 (pos=0): d[0]==t[0], d[1]!=t[1] -> draft=3, acc=1, target corrects t[1] -> pos=2
    # step 2 (pos=2): d[2]!=t[2] -> draft=3, acc=0, target corrects t[2] -> pos=3
    # step 3 (pos=3): d[3]==t[3], d[4]==t[4], d[5]==t[5] -> draft=3, acc=3 -> pos=6
    target = [10, 20, 30, 40, 50, 60]
    draft = [10, 99, 99, 40, 50, 60]
    stats = replay_greedy_speculation(target, draft, k=3)

    assert stats.verification_steps == 3
    assert stats.total_drafted == 9
    assert stats.total_accepted == 4
    assert stats.acceptance_rate == pytest.approx(4 / 9)
    assert stats.mean_accepted_per_step == pytest.approx(4 / 3)
    assert stats.mean_tokens_per_step == pytest.approx(6 / 3)
    assert stats.position_match_rate == pytest.approx(4 / 6)


def test_replay_greedy_speculation_edge_cases():
    empty = replay_greedy_speculation([], [], k=4)
    assert empty.verification_steps == 0
    assert empty.acceptance_rate == 0.0

    with pytest.raises(ValueError, match="k must be >= 1"):
        replay_greedy_speculation([1], [1], k=0)
    with pytest.raises(ValueError, match="equal length"):
        replay_greedy_speculation([1, 2], [1], k=2)
