import json
import sqlite3

import pytest
from pydantic import ValidationError

from src.translator.sense_candidates import get_sense_candidates
from src.translator.sense_resolution import resolve_occurrence
from src.translator.structural_schema import LexicalOccurrence, StructuralSentence


class Select:
    def __init__(self, gloss):
        self.gloss = gloss

    def select(self, sentence, occurrence, glosses, candidates):
        return self.gloss


@pytest.fixture
def dictionary():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    entry = {
        "senses": [
            {"glosses": ["A river's edge."]},
            {"glosses": ["A river's edge."]},
            {"glosses": ["A financial institution."]},
            {"glosses": ["A slope."]},
        ]
    }
    db.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("bank", "en", "noun", json.dumps(entry)),
    )
    yield db
    db.close()


def test_exact_gloss_and_duplicate_senses(dictionary):
    candidates = get_sense_candidates(dictionary, "bank", "noun")
    occurrence = LexicalOccurrence(occurrence_id="one", lemma="bank", pos="noun")
    result = resolve_occurrence(
        "A bank.", occurrence, candidates, Select("A river's edge.")
    )
    assert result.status == "ambiguous"
    assert {c.sense_index for c in result.candidates} == {0, 1}
    assert (
        resolve_occurrence("A bank.", occurrence, candidates, Select("A slope.")).status
        == "resolved"
    )
    with pytest.raises(ValueError, match="exact dictionary"):
        resolve_occurrence("A bank.", occurrence, candidates, Select("a slope"))


def test_repeated_words_and_missing(dictionary):
    candidates = get_sense_candidates(dictionary, "bank", "noun")
    one = LexicalOccurrence(occurrence_id="one", lemma="bank", pos="noun")
    two = LexicalOccurrence(occurrence_id="two", lemma="bank", pos="noun")
    assert (
        resolve_occurrence("bank bank", one, candidates, Select("A slope.")).gloss
        != resolve_occurrence(
            "bank bank", two, candidates, Select("A financial institution.")
        ).gloss
    )
    assert resolve_occurrence("", one, [], Select("unused")).status == "missing_entry"


def test_structural_validation():
    data = {
        "text": "The girl reads.",
        "tense": "present",
        "polarity": "positive",
        "subject": {
            "text": "the girl",
            "head": {"occurrence_id": "1", "lemma": "girl", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {"head": {"occurrence_id": "2", "lemma": "read", "pos": "verb"}},
    }
    assert len(StructuralSentence.model_validate(data).occurrences()) == 2
    data["predicate"]["head"]["occurrence_id"] = "1"
    with pytest.raises(ValidationError, match="unique"):
        StructuralSentence.model_validate(data)


def test_lexical_lemma_whitespace_is_normalized_and_empty_is_rejected():
    word = LexicalOccurrence(occurrence_id="one", lemma=" hug ", pos="verb")
    assert word.lemma == "hug"
    with pytest.raises(ValidationError):
        LexicalOccurrence(occurrence_id="one", lemma="  ", pos="verb")


def test_selected_sense_metadata_exposes_usage_without_claiming_confidence():
    from src.translator.semantic_analysis import selected_sense_metadata
    from src.translator.sense_candidates import SenseCandidate
    from src.translator.sense_resolution import SenseResolution

    candidate = SenseCandidate(
        "entry",
        0,
        "duck",
        "noun",
        "A medical urinal.",
        json.dumps({"tags": ["informal"], "topics": ["medicine"]}),
    )
    selected = SenseResolution("word", "resolved", candidate.gloss, (candidate,))
    unresolved = SenseResolution("other", "uncertain", None, (candidate,))
    assert selected_sense_metadata((selected, unresolved)) == [
        {"occurrence_id": "word", "tags": ["informal"], "topics": ["medicine"]}
    ]


def test_two_stage_fixture_and_per_occurrence_constraints(dictionary):
    from src.translator.semantic_analysis import (
        AnalysisError,
        FixtureDecoder,
        SemanticAnalyzer,
    )

    structure = {
        "text": "The bank banked.",
        "tense": "past",
        "past_aspect": "unknown",
        "polarity": "positive",
        "subject": {
            "text": "the bank",
            "head": {"occurrence_id": "noun", "lemma": "bank", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {
            "head": {"occurrence_id": "verb", "lemma": "bank", "pos": "verb"}
        },
    }
    decoder = FixtureDecoder([json.dumps(structure), json.dumps({"gloss": "A slope."})])
    result = SemanticAnalyzer(dictionary, decoder).analyze(structure["text"])
    assert {s.occurrence_id: s.status for s in result.senses} == {
        "sentence.subject.head": "resolved",
        "sentence.predicate.head": "missing_entry",
    }
    decoder = FixtureDecoder(
        [json.dumps(structure), json.dumps({"gloss": "Invented."})]
    )
    with pytest.raises(AnalysisError, match="candidate set"):
        SemanticAnalyzer(dictionary, decoder).analyze(structure["text"])


def test_entry_without_gloss(dictionary):
    from src.translator.semantic_analysis import FixtureDecoder, SemanticAnalyzer

    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("bank", "en", "verb", json.dumps({"senses": [{}]})),
    )
    structure = {
        "text": "Bank.",
        "tense": "present",
        "polarity": "positive",
        "subject": {
            "text": "Bank",
            "proper_name": "Bank",
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {
            "head": {"occurrence_id": "verb", "lemma": "bank", "pos": "verb"}
        },
    }
    result = SemanticAnalyzer(
        dictionary, FixtureDecoder([json.dumps(structure)])
    ).analyze("Bank.")
    assert result.senses[0].status == "no_usable_gloss"


def test_sense_selector_includes_usage_tags():
    from src.translator.semantic_analysis import _Selector
    from src.translator.sense_candidates import SenseCandidate

    class Decoder:
        def generate(self, prompt, schema):
            assert '"obsolete"' in prompt
            assert schema["properties"]["gloss"]["enum"] == [
                "Old sense",
                "__uncertain__",
            ]
            return json.dumps({"gloss": "Old sense"})

    candidate = SenseCandidate(
        "entry", 0, "girl", "noun", "Old sense", '{"tags": ["obsolete"]}'
    )
    word = LexicalOccurrence(occurrence_id="one", lemma="girl", pos="noun")
    assert (
        _Selector(Decoder()).select("A girl.", word, ["Old sense"], [candidate])
        == "Old sense"
    )


def test_wiktionary_short_pos_labels(dictionary):
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("quickly", "en", "adv", json.dumps({"senses": [{"glosses": ["At speed."]}]})),
    )
    candidates = get_sense_candidates(dictionary, "quickly", "adverb")
    assert len(candidates) == 1
    assert candidates[0].pos == "adverb"
    assert candidates[0].gloss == "At speed."


def test_pronouns_allow_unknown_referent_number():
    from jsonschema import Draft202012Validator

    from src.translator.structural_constraints import (
        assign_occurrence_ids,
        generation_schema,
    )

    data = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "They",
            "pronoun": {"lemma": "they", "person": 3, "referent_number": "unknown"},
            "determiner": "none",
            "number": "plural",
        },
        "predicate": {"head": {"lemma": "read", "pos": "verb"}},
    }
    Draft202012Validator(generation_schema()).validate(data)
    data["text"] = "They read."
    assign_occurrence_ids(data)
    sentence = StructuralSentence.model_validate(data)
    assert sentence.subject.pronoun.lemma == "they"
    assert sentence.subject.pronoun.referent_number == "unknown"
    assert sentence.subject.number == "plural"
    assert len(sentence.occurrences()) == 1


def test_pronoun_person_is_constrained_and_validated():
    from jsonschema import Draft202012Validator
    from pydantic import ValidationError

    from src.translator.structural_constraints import generation_schema
    from src.translator.structural_schema import Pronoun

    with pytest.raises(ValidationError, match="person does not match"):
        Pronoun(lemma="he", person=2)
    with pytest.raises(ValidationError, match="referent number"):
        Pronoun(lemma="he", person=3, referent_number="plural")
    schema = generation_schema()
    validator = Draft202012Validator(schema["$defs"]["Pronoun"])
    assert validator.is_valid({"lemma": "he", "person": 3})
    assert not validator.is_valid({"lemma": "he", "person": 2})
    assert not validator.is_valid(
        {"lemma": "he", "person": 3, "referent_number": "plural"}
    )


def test_pronoun_surface_must_match_the_input():
    from pydantic import ValidationError

    data = {
        "text": "I help Laura.",
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "I",
            "pronoun": {"lemma": "I", "person": 1},
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {
            "head": {"occurrence_id": "verb", "lemma": "help", "pos": "verb"},
            "object": {
                "text": "Laura",
                "pronoun": {"lemma": "he", "person": 3},
                "determiner": "none",
                "number": "singular",
            },
        },
    }
    with pytest.raises(ValidationError, match="pronoun lemma does not match"):
        StructuralSentence.model_validate(data)
    data["predicate"]["object"]["text"] = "him"
    with pytest.raises(ValidationError, match="not present in the input"):
        StructuralSentence.model_validate(data)


def test_sentence_schema_only_allows_present_pronoun_surfaces():
    from jsonschema import Draft202012Validator

    from src.translator.structural_constraints import generation_schema

    schema = generation_schema("I help Laura.")
    data = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "I",
            "pronoun": {"lemma": "I", "person": 1},
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {
            "head": {"lemma": "help", "pos": "verb"},
            "object": {
                "text": "Laura",
                "proper_name": "Laura",
                "determiner": "none",
                "number": "singular",
            },
        },
    }
    validator = Draft202012Validator(schema)
    assert validator.is_valid(data)
    data["predicate"]["object"] = {
        "text": "Laura",
        "pronoun": {"lemma": "he", "person": 3},
        "determiner": "none",
        "number": "singular",
    }
    assert not validator.is_valid(data)


def test_large_gloss_sets_are_partitioned_and_selected_in_rounds():
    from types import SimpleNamespace

    from src.translator.semantic_analysis import _Selector, partition_gloss_candidates
    from src.translator.sense_candidates import SenseCandidate
    from src.translator.structural_schema import LexicalOccurrence

    class Tokenizer:
        def encode(self, value, add_special_tokens=False):
            return list(value)

    class Decoder:
        tokenizer = Tokenizer()
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=500))
        calls = 0

        def generate(self, prompt, schema):
            self.calls += 1
            choices = schema["properties"]["gloss"]["enum"]
            return json.dumps(
                {"gloss": "definition 5" if "definition 5" in choices else choices[0]}
            )

    occurrence = LexicalOccurrence(occurrence_id="verb", lemma="draw", pos="verb")
    candidates = [
        SenseCandidate("entry", i, "draw", "verb", f"definition {i}", "{}")
        for i in range(8)
    ]
    chunks = partition_gloss_candidates(
        "She draws.", occurrence, candidates, Tokenizer(), 500
    )
    assert len(chunks) > 1
    assert {candidate.gloss for chunk in chunks for candidate in chunk} == {
        candidate.gloss for candidate in candidates
    }
    decoder = Decoder()
    selected = _Selector(decoder).select(
        "She draws.",
        occurrence,
        [candidate.gloss for candidate in candidates],
        candidates,
    )
    assert selected == "definition 5"
    assert decoder.calls > 1


def test_gloss_selector_can_abstain_without_creating_a_fake_gloss():
    from src.translator.semantic_analysis import FixtureDecoder, _Selector
    from src.translator.sense_candidates import SenseCandidate
    from src.translator.sense_resolution import resolve_occurrence
    from src.translator.structural_schema import LexicalOccurrence

    occurrence = LexicalOccurrence(occurrence_id="object", lemma="bank", pos="noun")
    candidates = [
        SenseCandidate("one", 0, "bank", "noun", "A financial institution.", "{}"),
        SenseCandidate("two", 0, "bank", "noun", "A river edge.", "{}"),
    ]
    selector = _Selector(FixtureDecoder([json.dumps({"gloss": "__uncertain__"})]))
    result = resolve_occurrence("She saw the bank.", occurrence, candidates, selector)
    assert result.status == "uncertain"
    assert result.gloss is None
    assert set(result.candidates) == set(candidates)


def test_proper_name_cannot_be_only_part_of_a_word():
    from pydantic import ValidationError

    data = {
        "text": "Alice reads.",
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "Alice",
            "proper_name": "Al",
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {
            "head": {"occurrence_id": "verb", "lemma": "read", "pos": "verb"}
        },
    }
    with pytest.raises(ValidationError, match="proper name does not match"):
        StructuralSentence.model_validate(data)


def test_obsolete_senses_are_excluded_before_selection(dictionary):
    entry = {
        "senses": [
            {"glosses": ["Old meaning."], "tags": ["obsolete"]},
            {"glosses": ["Modern meaning."]},
            {"glosses": ["Archaic meaning."], "tags": ["archaic"]},
            {"glosses": ["Shared meaning."], "tags": ["obsolete"]},
            {"glosses": ["Shared meaning."]},
        ]
    }
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("testword", "en", "noun", json.dumps(entry)),
    )
    candidates = get_sense_candidates(dictionary, "testword", "noun")
    occurrence = LexicalOccurrence(occurrence_id="one", lemma="testword", pos="noun")

    class CheckSelector:
        def select(self, sentence, occurrence, glosses, candidates):
            assert "Old meaning." not in glosses
            assert "Archaic meaning." not in glosses
            assert all(
                "obsolete" not in json.loads(c.sense_json).get("tags", [])
                for c in candidates
            )
            return "Shared meaning."

    result = resolve_occurrence("test", occurrence, candidates, CheckSelector())
    assert result.status == "resolved"
    assert [c.sense_index for c in result.candidates] == [4]


def test_only_obsolete_senses_are_unresolved(dictionary):
    entry = {"senses": [{"glosses": ["Old meaning."], "tags": ["obsolete"]}]}
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("oldword", "en", "noun", json.dumps(entry)),
    )
    candidates = get_sense_candidates(dictionary, "oldword", "noun")
    occurrence = LexicalOccurrence(occurrence_id="one", lemma="oldword", pos="noun")
    result = resolve_occurrence(
        "oldword", occurrence, candidates, Select("Old meaning.")
    )
    assert result.status == "only_excluded_senses"
    assert result.gloss is None


def test_separate_decoders_are_used_for_each_stage(dictionary):
    from src.translator.semantic_analysis import SemanticAnalyzer

    structure = {
        "tense": "past",
        "past_aspect": "unknown",
        "polarity": "positive",
        "subject": {
            "text": "The bank",
            "head": {"lemma": "bank", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {"head": {"lemma": "bank", "pos": "verb"}},
    }

    class StructuralDecoder:
        def generate(self, prompt, schema):
            assert "Analyze the English sentence" in prompt
            return json.dumps(structure)

    class GlossDecoder:
        def generate(self, prompt, schema):
            assert "Select the dictionary gloss" in prompt
            assert "A slope." in schema["properties"]["gloss"]["enum"]
            return json.dumps({"gloss": "A slope."})

    result = SemanticAnalyzer(dictionary, StructuralDecoder(), GlossDecoder()).analyze(
        "The bank banked."
    )
    assert (
        next(
            x for x in result.senses if x.occurrence_id == "sentence.subject.head"
        ).gloss
        == "A slope."
    )


def test_selected_final_gloss_identifies_parent_sense(dictionary):
    entry = {
        "senses": [
            {"glosses": ["Interpret written text."]},
            {
                "glosses": [
                    "Interpret written text.",
                    "Interpret text in a particular way.",
                ]
            },
            {"glosses": ["Interpret written text.", "Read works by an author."]},
        ]
    }
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("read", "en", "verb", json.dumps(entry)),
    )
    candidates = get_sense_candidates(dictionary, "read", "verb")
    occurrence = LexicalOccurrence(occurrence_id="v", lemma="read", pos="verb")
    result = resolve_occurrence(
        "She reads a letter.", occurrence, candidates, Select("Interpret written text.")
    )
    assert result.status == "resolved"
    assert [candidate.sense_index for candidate in result.candidates] == [0]


@pytest.mark.parametrize(
    ("child_choice", "status", "expected_gloss", "expected_indices"),
    [
        ("Softly, lightly.", "resolved", "Softly, lightly.", {0}),
        ("Quietly.", "resolved", "Quietly.", {1}),
        (None, "uncertain", None, {0, 1}),
    ],
)
def test_shared_parent_gloss_is_refined_by_model(
    dictionary, child_choice, status, expected_gloss, expected_indices
):
    entry = {
        "senses": [
            {"glosses": ["With gentleness.", "Softly, lightly."]},
            {"glosses": ["With gentleness.", "Quietly."]},
            {"glosses": ["Unrelated meaning."]},
        ]
    }
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("gently", "en", "adv", json.dumps(entry)),
    )
    candidates = get_sense_candidates(dictionary, "gently", "adverb")
    occurrence = LexicalOccurrence(occurrence_id="a", lemma="gently", pos="adverb")

    class ParentThenChild:
        def __init__(self):
            self.calls = 0

        def select(self, sentence, occurrence, glosses, candidates):
            self.calls += 1
            if self.calls == 1:
                return "With gentleness."
            assert set(glosses) == {"Softly, lightly.", "Quietly."}
            assert {candidate.sense_index for candidate in candidates} == {0, 1}
            return child_choice

    selector = ParentThenChild()
    result = resolve_occurrence(
        "He gently hugs the dolphin.", occurrence, candidates, selector
    )
    assert selector.calls == 2
    assert result.status == status
    assert result.gloss == expected_gloss
    assert {
        candidate.sense_index for candidate in result.candidates
    } == expected_indices


def test_duplicate_child_gloss_remains_ambiguous(dictionary):
    entry = {"senses": [{"glosses": ["Parent.", "Child."]}] * 2}
    dictionary.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("gently", "en", "adv", json.dumps(entry)),
    )

    class ParentThenChild:
        def __init__(self):
            self.calls = 0

        def select(self, sentence, occurrence, glosses, candidates):
            self.calls += 1
            return "Parent." if self.calls == 1 else "Child."

    occurrence = LexicalOccurrence(occurrence_id="a", lemma="gently", pos="adverb")
    result = resolve_occurrence(
        "He gently hugs the dolphin.",
        occurrence,
        get_sense_candidates(dictionary, "gently", "adverb"),
        ParentThenChild(),
    )
    assert result.status == "ambiguous"
    assert len(result.candidates) == 2
