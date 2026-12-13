import json

from src.evaluate_structure import evaluate
from src.translator.semantic_analysis import FixtureDecoder


def test_evaluation_scores_correct_structure_and_generation_error():
    analysis = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "She",
            "pronoun": {"lemma": "she", "person": 3},
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {"head": {"lemma": "read", "pos": "verb"}},
    }
    rows = [
        {"sentence": "She reads.", "analysis": analysis},
        {"sentence": "She reads again.", "analysis": analysis},
    ]
    report = evaluate(rows, FixtureDecoder([json.dumps(analysis), "not json"]))
    assert report["total"] == 2
    assert report["exact"] == 1
    assert report["errors"] == 1
    assert report["field_correct"]["subject"] == 1
