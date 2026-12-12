import sqlite3

import pytest

from src.augment_gloss import build_examples
from src.evaluate_translations import DEFAULT_SET, read_jsonl, tokens


def test_contrastive_examples_use_exact_dictionary_glosses_without_heldout_words():
    database = DEFAULT_SET.parents[2] / "data" / "dictionary.db"
    if not database.exists():
        pytest.skip("local dictionary is unavailable")
    heldout = read_jsonl(DEFAULT_SET)
    with sqlite3.connect(database) as connection:
        rows = build_examples(connection, heldout)
    assert len(rows) == 80
    assert len({row["target"]["lemma"] for row in rows}) == 5
    assert all(row["target"]["occurrence_id"] == "target" for row in rows)
    assert all(row["sense_candidates"] for row in rows)
    forbidden = {
        word[key]
        for case in heldout
        for word in case["content_words"]
        for key in ("lemma", "surface")
    }
    assert not any(forbidden.intersection(tokens(row["sentence"])) for row in rows)
