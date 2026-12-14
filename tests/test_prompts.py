"""Tests for the matched English/Urdu benchmark prompt dataset."""

from src.metrics import arabic_script_ratio
from src.prompts import BENCHMARK_PROMPTS, SYSTEM_PROMPTS, get_prompts


def test_prompt_dataset_structure():
    all_prompts = get_prompts(smoke=False)
    smoke_prompts = get_prompts(smoke=True)

    assert len(all_prompts) == 12
    assert len(smoke_prompts) == 2
    assert smoke_prompts == BENCHMARK_PROMPTS[:2]
    assert len({p.pair_id for p in all_prompts}) == len(all_prompts)
    assert set(SYSTEM_PROMPTS) == {"en", "ur"}


def test_prompts_are_properly_script_separated():
    for pair in get_prompts(smoke=False):
        assert pair.text_for("en") == pair.en
        assert pair.text_for("ur") == pair.ur
        assert arabic_script_ratio(pair.en) == 0.0
        assert arabic_script_ratio(pair.ur) > 0.9
