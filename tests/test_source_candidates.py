import json
import sqlite3

import pytest
from jsonschema import Draft202012Validator, ValidationError
from lmformatenforcer import JsonSchemaParser

from src.translator.source_candidates import source_candidates
from src.translator.structural_constraints import generation_schema


@pytest.fixture
def dictionary():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    entries = [
        ("girl", "noun", {"senses": [{"glosses": ["female child"]}]}),
        (
            "reads",
            "verb",
            {"senses": [{"tags": ["form-of"], "form_of": [{"word": "read"}]}]},
        ),
        ("letter", "noun", {"senses": [{"glosses": ["a written message"]}]}),
        ("silently", "adv", {"senses": [{"glosses": ["without noise"]}]}),
        (
            "went",
            "verb",
            {"senses": [{"tags": ["form-of"], "form_of": [{"word": "go"}]}]},
        ),
    ]
    db.executemany(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        [(w, "en", p, json.dumps(d)) for w, p, d in entries],
    )
    yield db
    db.close()


def test_candidates_use_dictionary_pos_and_irregular_form_links(dictionary):
    result = source_candidates("The girl silently reads the letter.", dictionary)
    assert "read" in result.by_pos["verb"]
    assert "silently" not in result.by_pos["verb"]
    assert "silently" in result.by_pos["adverb"]
    assert "biting" not in result.by_pos["adverb"]
    assert "the" not in result.unknown_words
    assert "go" in source_candidates("She went.", dictionary).by_pos["verb"]


def test_unknown_word_has_bounded_fallback(dictionary):
    result = source_candidates("She zorbled.", dictionary)
    assert result.unknown_words == ("zorbled",)
    assert "zorble" in result.by_pos["verb"]
    assert "unrelated" not in result.by_pos["verb"]


def test_generated_schema_blocks_invented_and_wrong_pos_words(dictionary):
    sentence = "The girl silently reads the letter."
    candidates = source_candidates(sentence, dictionary)
    schema = generation_schema(sentence, candidates.by_pos)
    verb_schema = schema["$defs"]["VerbOccurrence"]["properties"]["lemma"]
    Draft202012Validator(verb_schema).validate("read")
    with pytest.raises(ValidationError):
        Draft202012Validator(verb_schema).validate("silently")
    parser = JsonSchemaParser(verb_schema)
    for char in '"read"':
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert parser.can_end()
    parser = JsonSchemaParser(verb_schema)
    parser = parser.add_character('"')
    assert "s" not in parser.get_allowed_characters()


def test_full_source_constrained_schema_accepts_valid_analysis(dictionary):
    sentence = "The girl silently reads the letter."
    schema = generation_schema(sentence, source_candidates(sentence, dictionary).by_pos)
    data = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "The girl",
            "head": {"lemma": "girl", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {
            "head": {"lemma": "read", "pos": "verb"},
            "object": {
                "text": "the letter",
                "head": {"lemma": "letter", "pos": "noun"},
                "determiner": "definite",
                "number": "singular",
            },
            "adverbs": [{"lemma": "silently", "pos": "adverb"}],
        },
    }
    Draft202012Validator(schema).validate(data)
    parser = JsonSchemaParser(schema)
    for char in json.dumps(data, separators=(",", ":")):
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert parser.can_end()


def test_schema_omits_modifier_fields_when_no_candidates_exist(dictionary):
    sentence = "The girl reads the letter."
    schema = generation_schema(sentence, source_candidates(sentence, dictionary).by_pos)
    assert all(
        "adjectives" not in phrase["properties"]
        for phrase in schema["$defs"]["NounPhrase"]["anyOf"]
    )
    assert "adverbs" not in schema["$defs"]["Predicate"]["properties"]
    parser = JsonSchemaParser(schema)
    invalid = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "The girl",
            "head": {"lemma": "girl", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
            "adjectives": [{"lemma": "girl", "pos": "adjective"}],
        },
        "predicate": {"head": {"lemma": "read", "pos": "verb"}},
    }
    for char in json.dumps(invalid, separators=(",", ":")):
        if char not in parser.get_allowed_characters():
            break
        parser = parser.add_character(char)
    else:
        pytest.fail("decoder accepted an adjective when no adjective candidate exists")


def test_omission_is_rejected_before_sense_selection(dictionary):
    from src.translator.semantic_analysis import FixtureDecoder, SemanticAnalyzer
    from src.translator.source_grounding import SourceCoverageError

    sentence = "The girl silently reads the letter."
    output = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "The girl",
            "head": {"lemma": "girl", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {
            "head": {"lemma": "read", "pos": "verb"},
            "object": {
                "text": "the letter",
                "head": {"lemma": "letter", "pos": "noun"},
                "determiner": "definite",
                "number": "singular",
            },
        },
    }
    with pytest.raises(SourceCoverageError, match="silently"):
        SemanticAnalyzer(
            dictionary, FixtureDecoder([json.dumps(output), json.dumps(output)])
        ).analyze(sentence)


def test_coverage_retry_receives_error_and_can_repair_omission(dictionary, monkeypatch):
    from src.translator import semantic_analysis

    sentence = "The girl silently reads the letter."
    output = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "The girl",
            "head": {"lemma": "girl", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {
            "head": {"lemma": "read", "pos": "verb"},
            "object": {
                "text": "the letter",
                "head": {"lemma": "letter", "pos": "noun"},
                "determiner": "definite",
                "number": "singular",
            },
        },
    }
    repaired = json.loads(json.dumps(output))
    repaired["predicate"]["adverbs"] = [{"lemma": "silently", "pos": "adverb"}]

    class Decoder:
        def __init__(self):
            self.prompts = []
            self.schemas = []

        def generate(self, prompt, schema):
            self.prompts.append(prompt)
            self.schemas.append(schema)
            return json.dumps(output if len(self.prompts) == 1 else repaired)

    monkeypatch.setattr(semantic_analysis, "get_sense_candidates", lambda *args: [])
    decoder = Decoder()
    result = semantic_analysis.SemanticAnalyzer(dictionary, decoder).analyze(sentence)
    assert len(decoder.prompts) == 2
    assert "unrepresented: silently" in decoder.prompts[1]
    retry = decoder.schemas[1]
    assert retry["$defs"]["RequiredSourceAdverb"]["properties"]["lemma"]["enum"] == [
        "silently"
    ]
    Draft202012Validator(retry).validate(repaired)
    with pytest.raises(ValidationError):
        Draft202012Validator(retry).validate(output)
    parser = JsonSchemaParser(retry)
    prefix = (
        json.dumps(repaired, separators=(",", ":")).split('"adverbs":[')[0]
        + '"adverbs":['
    )
    for char in prefix:
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert "]" not in parser.get_allowed_characters()
    assert result.structure.predicate.adverbs[0].lemma == "silently"
