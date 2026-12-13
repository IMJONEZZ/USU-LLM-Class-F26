"""Read-only check against the locally supplied dictionary, when present."""

import sqlite3
from pathlib import Path

import pytest

from src.translator.sense_candidates import get_sense_candidates


def test_real_dictionary_girl_gloss():
    path = Path(__file__).resolve().parents[1] / "data" / "dictionary.db"
    if not path.exists():
        pytest.skip("local Wiktionary database not available")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        candidates = get_sense_candidates(connection, "girl", "noun")
    assert candidates
    assert all(c.lemma == "girl" and c.pos == "noun" and c.gloss for c in candidates)


def test_real_dictionary_yesterday_adverb_translation():
    from src.translator.dictionary import WiktionaryDictionary

    path = Path(__file__).resolve().parents[1] / "data" / "dictionary.db"
    if not path.exists():
        pytest.skip("local Wiktionary database not available")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        candidates = get_sense_candidates(connection, "yesterday", "adverb")
    candidate = next(c for c in candidates if c.gloss == "On the day before today.")
    dictionary = WiktionaryDictionary(path)
    try:
        result = dictionary.resolve_spanish(
            "yesterday", "adverb", candidate.sense_index, entry_id=candidate.entry_id
        )
        assert result.lemma == "ayer"
        assert result.category == "Adv"
    finally:
        dictionary.connection.close()


def test_real_dictionary_adjective_forms():
    from src.translator.dictionary import WiktionaryDictionary

    path = Path(__file__).resolve().parents[1] / "data" / "dictionary.db"
    if not path.exists():
        pytest.skip("local Wiktionary database not available")
    dictionary = WiktionaryDictionary(path)
    try:
        assert dictionary.spanish_adjective_morphology("antiguo") == (
            "antigua",
            "antiguos",
            "antiguas",
        )
    finally:
        dictionary.connection.close()


def test_real_dictionary_regional_bridge_does_not_beat_regionless_candidate():
    from src.translator.dictionary import WiktionaryDictionary

    path = Path(__file__).resolve().parents[1] / "data" / "dictionary.db"
    if not path.exists():
        pytest.skip("local Wiktionary database not available")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        candidates = get_sense_candidates(connection, "bridge", "noun")
    candidate = next(c for c in candidates if "construction spanning" in c.gloss)
    dictionary = WiktionaryDictionary(path)
    try:
        result = dictionary.resolve_spanish(
            "bridge", "noun", candidate.sense_index, entry_id=candidate.entry_id
        )
        assert result.lemma == "puente"
    finally:
        dictionary.connection.close()
