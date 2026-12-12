from copy import deepcopy

from src.augment_structure import augment_row, make_split


def test_preverbal_augmentation_preserves_structure_and_source():
    row = {
        "sentence": "She reads the letter.",
        "analysis": {
            "tense": "present",
            "polarity": "positive",
            "subject": {"text": "She"},
            "predicate": {
                "head": {"lemma": "read", "pos": "verb"},
                "object": {"text": "the letter"},
            },
        },
        "group": "family",
    }
    original = deepcopy(row)
    result = augment_row(row, "quietly")
    assert result["sentence"] == "She quietly reads the letter."
    assert result["analysis"]["predicate"]["adverbs"] == [
        {"lemma": "quietly", "pos": "adverb"}
    ]
    assert result["group"] == "family"
    assert row == original


def test_skips_negative_and_existing_adverbs():
    row = {
        "sentence": "She does not read the letter.",
        "analysis": {
            "tense": "present",
            "polarity": "negative",
            "subject": {"text": "She"},
            "predicate": {
                "head": {"lemma": "read", "pos": "verb"},
                "object": {"text": "the letter"},
            },
        },
    }
    combined, added = make_split([row])
    assert combined == [row]
    assert added == []
