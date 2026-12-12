import sqlite3

from src.evaluate_structure_comparison import add_coverage
from src.translator.structural_constraints import assign_occurrence_ids


def test_source_coverage_in_comparison_records_success_and_error():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    prediction = {
        "text": "The cat eats the fish.",
        "tense": "present",
        "polarity": "positive",
        "subject": {
            "text": "The cat",
            "head": {"lemma": "cat", "pos": "noun"},
            "number": "singular",
            "determiner": "definite",
        },
        "predicate": {
            "head": {"lemma": "eat", "pos": "verb"},
            "object": {
                "text": "the fish",
                "head": {"lemma": "fish", "pos": "noun"},
                "number": "singular",
                "determiner": "definite",
            },
        },
    }
    assign_occurrence_ids(prediction)
    missing = {**prediction, "text": "The cat eats the fish quickly."}
    report = add_coverage(
        {
            "results": [
                {"prediction": prediction},
                {"prediction": missing},
                {"prediction": None},
            ]
        },
        db,
    )
    assert report["source_coverage_passed"] == 1
    assert "quickly" in report["results"][1]["source_coverage"]["reason"]
    assert report["results"][2]["source_coverage"]["passed"] is False
