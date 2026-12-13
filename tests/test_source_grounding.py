import json
import sqlite3

import pytest

from src.translator.source_grounding import SourceCoverageError, check_source_coverage
from src.translator.structural_constraints import assign_occurrence_ids
from src.translator.structural_schema import StructuralSentence


@pytest.fixture
def dictionary():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)"
    )
    connection.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        (
            "eat",
            "en",
            "verb",
            json.dumps({"forms": [{"form": "ate", "tags": ["past"]}]}),
        ),
    )
    yield connection
    connection.close()


def analyze(
    sentence,
    subject,
    verb,
    obj=None,
    *,
    adverbs=None,
    tense="present",
    aspect="not_applicable",
    polarity="positive",
):
    data = {
        "text": sentence,
        "tense": tense,
        "past_aspect": aspect,
        "polarity": polarity,
        "subject": subject,
        "predicate": {
            "head": {"lemma": verb, "pos": "verb"},
            "object": obj,
            "adverbs": adverbs or [],
        },
    }
    assign_occurrence_ids(data)
    return StructuralSentence.model_validate(data)


def common(text, lemma, number="singular", adjectives=()):
    return {
        "text": text,
        "head": {"lemma": lemma, "pos": "noun"},
        "determiner": "definite",
        "number": number,
        "adjectives": [
            {"lemma": adjective, "pos": "adjective"} for adjective in adjectives
        ],
    }


def pronoun(text, lemma):
    return {
        "text": text,
        "pronoun": {"lemma": lemma, "person": 3},
        "determiner": "none",
        "number": "singular",
    }


def test_rejects_invented_adverb_and_omitted_adjective(dictionary):
    structure = analyze(
        "The hungry mole bites the snail.",
        common("The hungry mole", "mole", adjectives=["hungry"]),
        "bite",
        common("the snail", "snail"),
        adverbs=[{"lemma": "biting", "pos": "adverb"}],
    )
    with pytest.raises(SourceCoverageError, match="added or misplaced adverb 'biting'"):
        check_source_coverage(structure, dictionary)
    omitted = analyze(
        "She conceals the purple mole.",
        pronoun("She", "she"),
        "conceal",
        common("the purple mole", "mole"),
    )
    with pytest.raises(SourceCoverageError, match="unrepresented: purple"):
        check_source_coverage(omitted, dictionary)


def test_does_not_treat_bit_as_the_lemma_of_bites(dictionary):
    structure = analyze(
        "The mole bites the snail.",
        common("The mole", "mole"),
        "bit",
        common("the snail", "snail"),
    )
    with pytest.raises(SourceCoverageError, match="added or misplaced verb 'bit'"):
        check_source_coverage(structure, dictionary)


def test_rejects_missed_verb_and_not_an_unsupported_past_tense(dictionary):
    structure = analyze("He ducks the jab.", pronoun("He", "he"), "jab")
    with pytest.raises(SourceCoverageError, match="unrepresented: ducks"):
        check_source_coverage(structure, dictionary)


def test_repeated_source_word_cannot_be_covered_by_one_occurrence(dictionary):
    structure = analyze(
        "The mole bites the snail snail.",
        common("The mole", "mole"),
        "bite",
        common("the snail snail", "snail"),
    )
    with pytest.raises(SourceCoverageError, match="unrepresented: snail"):
        check_source_coverage(structure, dictionary)


def test_accepts_regular_unknown_words_and_irregular_dictionary_forms(dictionary):
    present = analyze(
        "The hungry ducks do not bite the snails.",
        common("The hungry ducks", "duck", "plural", ["hungry"]),
        "bite",
        common("the snails", "snail", "plural"),
        polarity="negative",
    )
    check_source_coverage(present, dictionary)
    unknown = analyze(
        "He florps the glorb.",
        pronoun("He", "he"),
        "florp",
        common("the glorb", "glorb"),
    )
    check_source_coverage(unknown, dictionary)
    past = analyze(
        "He ate the glorb.",
        pronoun("He", "he"),
        "eat",
        common("the glorb", "glorb"),
        tense="past",
        aspect="completed",
    )
    check_source_coverage(past, dictionary)


def test_coverage_accepts_irregular_form_of_without_lemma_forms(dictionary):
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("went", "en", "verb", json.dumps({"senses": [{"form_of": [{"word": "go"}]}]})),
    )
    structure = analyze(
        "He went.", pronoun("He", "he"), "go", tense="past", aspect="completed"
    )
    check_source_coverage(structure, dictionary)


def test_known_multiword_and_habitual_forms(dictionary):
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        (
            "police officer",
            "en",
            "noun",
            json.dumps({"forms": [{"form": "police officers", "tags": ["plural"]}]}),
        ),
    )
    structure = analyze(
        "The police officers used to visit the bank.",
        common("The police officers", "police officer", "plural"),
        "visit",
        common("the bank", "bank"),
        tense="past",
        aspect="habitual_or_ongoing",
    )
    check_source_coverage(structure, dictionary)


def test_detects_added_negation_and_accepts_supported_contraction(dictionary):
    hallucinated = analyze(
        "He eats the glorb.",
        pronoun("He", "he"),
        "eat",
        common("the glorb", "glorb"),
        polarity="negative",
    )
    with pytest.raises(SourceCoverageError, match="no explicit English negation"):
        check_source_coverage(hallucinated, dictionary)
    contracted = analyze(
        "He doesn't bite the glorb.",
        pronoun("He", "he"),
        "bite",
        common("the glorb", "glorb"),
        polarity="negative",
    )
    check_source_coverage(contracted, dictionary)
