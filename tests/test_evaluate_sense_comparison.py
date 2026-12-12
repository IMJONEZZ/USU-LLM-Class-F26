import json
import sqlite3

from src.evaluate_sense_comparison import evaluate


class Selector:
    def select(self, sentence, occurrence, glosses, candidates):
        return "An aquatic animal."


def test_evaluates_gold_target_sense_with_fixed_structure():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    db.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        (
            "fish",
            "en",
            "noun",
            json.dumps(
                {
                    "senses": [
                        {"glosses": ["An aquatic animal."]},
                        {"glosses": ["Food made from fish."]},
                    ]
                }
            ),
        ),
    )
    sentence = "The cat eats the fish."
    structure = {
        "sentence": sentence,
        "analysis": {
            "tense": "present",
            "polarity": "positive",
            "subject": {
                "text": "The cat",
                "head": {"lemma": "cat", "pos": "noun"},
                "determiner": "definite",
                "number": "singular",
            },
            "predicate": {
                "head": {"lemma": "eat", "pos": "verb"},
                "object": {
                    "text": "the fish",
                    "head": {"lemma": "fish", "pos": "noun"},
                    "determiner": "definite",
                    "number": "singular",
                },
            },
        },
    }
    case = {
        "id": "one",
        "sentence": sentence,
        "sense_targets": [
            {
                "lemma": "fish",
                "pos": "noun",
                "intended_meaning": "animal",
                "acceptable_glosses": ["An aquatic animal."],
            }
        ],
    }
    result = evaluate([case], [structure], db, Selector())
    assert result["total"] == 1
    assert result["exact_gloss_matches"] == 1
    assert result["resolved_matches"] == 1
