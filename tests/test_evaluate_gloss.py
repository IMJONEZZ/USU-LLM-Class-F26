import json
import sqlite3

from src.evaluate_gloss import evaluate


def test_gloss_evaluation_scores_resolved_and_errors():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    db.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        (
            "bank",
            "en",
            "noun",
            json.dumps({"senses": [{"glosses": ["A river edge."]}]}),
        ),
    )

    class Selector:
        def select(self, sentence, occurrence, glosses, candidates):
            if sentence == "failure":
                raise ValueError("decoder failed")
            return "A river edge."

    common = {
        "target": {"occurrence_id": "head", "lemma": "bank", "pos": "noun"},
        "gloss": "A river edge.",
    }
    rows = [
        dict(common, sentence="The bank."),
        dict(common, sentence="failure"),
        {"redirect": "other"},
    ]
    report = evaluate(rows, db, Selector())
    assert (
        report["total"],
        report["correct"],
        report["errors"],
        report["skipped"],
    ) == (2, 1, 1, 1)


def test_gloss_evaluation_counts_correct_abstention():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    db.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        (
            "bank",
            "en",
            "noun",
            json.dumps(
                {
                    "senses": [
                        {"glosses": ["A river edge."]},
                        {"glosses": ["A financial institution."]},
                    ]
                }
            ),
        ),
    )

    class Selector:
        def select(self, *args):
            return None

    row = {
        "sentence": "She saw the bank.",
        "target": {"occurrence_id": "object", "lemma": "bank", "pos": "noun"},
        "status": "uncertain",
    }
    answerable = dict(row, sentence="She deposited money at the bank.")
    answerable.pop("status")
    answerable["gloss"] = "A financial institution."
    report = evaluate([row, answerable], db, Selector())
    assert report["correct"] == 1
    assert report["abstentions"] == 2
    assert report["correct_abstentions"] == 1
    assert report["unnecessary_abstentions"] == 1
    assert report["results"][0]["prediction"] == "__uncertain__"
