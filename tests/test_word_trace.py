import json
import sqlite3

from src.translator.dictionary import SpanishLexeme
from src.translator.lexicon import LexicalRequest
from src.translator.sense_resolution import SenseResolution
from src.translator.structural_schema import StructuralSentence
from src.translator.word_trace import build_word_trace


def connection():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    rows = [
        ("rinse", "en", "verb", {"forms": [{"form": "rinses"}]}),
        (
            "enjuagar",
            "es",
            "verb",
            {"forms": [{"form": "enjuaga", "tags": ["present"]}]},
        ),
        ("carrot", "en", "noun", {"forms": [{"form": "carrots"}]}),
        (
            "zanahoria",
            "es",
            "noun",
            {"forms": [{"form": "zanahorias", "tags": ["plural"]}]},
        ),
    ]
    db.executemany(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        [(w, l, p, json.dumps(d)) for w, l, p, d in rows],
    )
    return db


def structure():
    return StructuralSentence.model_validate(
        {
            "text": "Sofia rinses the carrot.",
            "tense": "present",
            "past_aspect": "not_applicable",
            "polarity": "positive",
            "subject": {
                "text": "Sofia",
                "proper_name": "Sofia",
                "determiner": "none",
                "number": "singular",
                "referent_type": "person",
            },
            "predicate": {
                "head": {
                    "occurrence_id": "sentence.predicate.head",
                    "lemma": "rinse",
                    "pos": "verb",
                },
                "object": {
                    "text": "the carrot",
                    "head": {
                        "occurrence_id": "sentence.predicate.object.head",
                        "lemma": "carrot",
                        "pos": "noun",
                    },
                    "determiner": "definite",
                    "number": "singular",
                    "referent_type": "nonperson",
                },
            },
        }
    )


def test_trace_matches_source_and_spanish_inflections_without_guessing_article():
    db = connection()
    sentence = structure()
    chosen = {
        "subject": LexicalRequest(
            "Sofia", "proper_name", 0, SpanishLexeme("Sofia", "PN")
        ),
        "verb": LexicalRequest("rinse", "verb", 0, SpanishLexeme("enjuagar", "V2")),
        "object": LexicalRequest(
            "carrot",
            "noun",
            0,
            SpanishLexeme("zanahoria", "N", "feminine", "zanahorias"),
        ),
    }
    senses = (
        SenseResolution("sentence.predicate.head", "resolved", "To wash.", ()),
        SenseResolution(
            "sentence.predicate.object.head", "resolved", "A vegetable.", ()
        ),
    )
    result = build_word_trace(
        sentence.text, sentence, senses, chosen, "Sofia enjuaga la zanahoria", db
    )
    words = {item["text"]: item for item in result}
    assert words["Sofia"]["target_text"] == "Sofia"
    assert words["rinses"]["target_text"] == "enjuaga"
    assert words["rinses"]["sense"]["gloss"] == "To wash."
    assert words["carrot"]["target_text"] == "zanahoria"
    assert words["carrot"]["features"]["spanish_gender"] == "feminine"
    assert (
        words["the"]["role"] == "object.determiner" and words["the"]["target"] is None
    )
    assert words["rinses"]["alignment"] == "inferred"


def test_repeated_source_phrase_does_not_invent_alignment():
    db = connection()
    data = structure().model_dump()
    data["text"] = "The carrot rinses the carrot."
    data["subject"] = data["predicate"]["object"].copy()
    data["subject"]["text"] = "The carrot"
    data["subject"]["head"] = {
        "occurrence_id": "sentence.subject.head",
        "lemma": "carrot",
        "pos": "noun",
    }
    s = StructuralSentence.model_validate(data)
    chosen = {
        "subject": LexicalRequest(
            "carrot", "noun", 0, SpanishLexeme("zanahoria", "N", "feminine")
        ),
        "object": LexicalRequest(
            "carrot", "noun", 0, SpanishLexeme("zanahoria", "N", "feminine")
        ),
        "verb": LexicalRequest("rinse", "verb", 0, SpanishLexeme("enjuagar", "V2")),
    }
    result = build_word_trace(
        s.text, s, (), chosen, "la zanahoria enjuaga la zanahoria", db
    )
    assert all(
        item["target"] is None for item in result if item["text"].casefold() == "carrot"
    )


def test_repeated_spanish_surface_is_marked_ambiguous():
    s = structure()
    chosen = {
        "object": LexicalRequest(
            "carrot", "noun", 0, SpanishLexeme("zanahoria", "N", "feminine")
        )
    }
    result = build_word_trace(
        s.text, s, (), chosen, "Sofia enjuaga la zanahoria y la zanahoria", connection()
    )
    carrot = next(word for word in result if word["text"] == "carrot")
    assert carrot["target"] is None
    assert carrot["alignment"] == "ambiguous"
