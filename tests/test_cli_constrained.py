from types import SimpleNamespace

import pytest

from src.translator.cli import to_legacy_sentence
from src.translator.sense_candidates import SenseCandidate
from src.translator.sense_resolution import SenseResolution
from src.translator.structural_schema import StructuralSentence


def analysis():
    structure = StructuralSentence.model_validate(
        {
            "text": "The girl reads the letter.",
            "tense": "present",
            "polarity": "positive",
            "subject": {
                "text": "the girl",
                "head": {"occurrence_id": "s", "lemma": "girl", "pos": "noun"},
                "determiner": "definite",
                "number": "singular",
            },
            "predicate": {
                "head": {"occurrence_id": "v", "lemma": "read", "pos": "verb"},
                "object": {
                    "text": "the letter",
                    "head": {"occurrence_id": "o", "lemma": "letter", "pos": "noun"},
                    "determiner": "definite",
                    "number": "singular",
                },
            },
        }
    )
    senses = tuple(
        SenseResolution(
            w.occurrence_id,
            "resolved",
            "gloss",
            (SenseCandidate("entry", 2, w.lemma, w.pos, "gloss", "{}"),),
        )
        for w in structure.occurrences()
    )
    return SimpleNamespace(structure=structure, senses=senses)


def test_adapts_resolved_svo():
    result = to_legacy_sentence(analysis())
    assert result.subject.head.sense_id == 2
    assert result.verb.head.lemma == "read"
    assert result.object.head.lemma == "letter"


def test_cli_reports_dictionary_uncertainty_without_traceback(monkeypatch, capsys):
    from src.translator import cli
    from src.translator.dictionary import DictionaryError, SpanishCandidate

    def fail(**kwargs):
        raise DictionaryError(
            "No clear Spanish gloss match",
            reason="ambiguous_candidates",
            alternatives=[SpanishCandidate("viejo", 0.9, True, (), (), ())],
        )

    monkeypatch.setattr(cli, "translate", fail)
    monkeypatch.setattr("sys.argv", ["translator.cli", "An old book."])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "dictionary evidence" in error
    assert "viejo" in error
    assert "Traceback" not in error


def test_proper_name_subject_survives_adapter_and_gf_tree():
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.subject.head = None
    item.structure.subject.proper_name = "María"
    item.structure.subject.text = "María"
    item.structure.subject.determiner = "none"
    sentence = to_legacy_sentence(item)
    assert sentence.subject.proper_name == "María"
    assert "UsePN maria_PN" in str(
        build_tree(sentence, "maria_PN", "read_V2", "letter_N")
    )


def test_person_name_object_requires_explicit_referent_type():
    from src.translator.tree_builder import build_tree

    item = analysis()
    obj = item.structure.predicate.object
    obj.head = None
    obj.proper_name = "María"
    obj.text = "María"
    obj.determiner = "none"
    with pytest.raises(ValueError, match="personal-a handling is unresolved"):
        to_legacy_sentence(item)
    obj.referent_type = "person"
    semantic = to_legacy_sentence(item)
    assert semantic.object.referent_type == "person"
    assert "UsePN maria_PN" in str(
        build_tree(semantic, "girl_N", "verb_V2", "maria_PN")
    )


def test_definite_person_object_survives_adapter_and_indefinite_is_unresolved():
    item = analysis()
    item.structure.predicate.object.referent_type = "person"
    semantic = to_legacy_sentence(item)
    assert semantic.object.referent_type == "person"
    item.structure.predicate.object.determiner = "indefinite"
    with pytest.raises(ValueError, match="non-definite person objects"):
        to_legacy_sentence(item)


@pytest.mark.parametrize(
    "polarity,constructor", [("positive", "PPos"), ("negative", "PNeg")]
)
def test_future_tense_and_polarity_reach_gf_tree(polarity, constructor):
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.tense = "future"
    item.structure.polarity = polarity
    result = to_legacy_sentence(item)
    tree = str(build_tree(result, "girl_N", "read_V2", "letter_N"))
    assert "TFut" in tree
    assert constructor in tree


def test_past_is_rejected_until_aspect_is_represented():
    item = analysis()
    item.structure.tense = "past"
    item.structure.past_aspect = "unknown"
    with pytest.raises(ValueError, match="past-aspect"):
        to_legacy_sentence(item)


def test_aspect_validation_distinguishes_unknown_and_inapplicable():
    from pydantic import ValidationError

    data = analysis().structure.model_dump()
    data["past_aspect"] = "unknown"
    with pytest.raises(ValidationError, match="not_applicable"):
        StructuralSentence.model_validate(data)
    data["tense"] = "past"
    assert StructuralSentence.model_validate(data).past_aspect == "unknown"
    data["past_aspect"] = "not_applicable"
    with pytest.raises(ValidationError, match="past tense"):
        StructuralSentence.model_validate(data)


@pytest.mark.parametrize(
    ("aspect", "constructor"),
    [("preterite", "TPastSimple"), ("imperfect", "TPast")],
)
def test_explicit_past_aspect_reaches_gf_tree(aspect, constructor):
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.tense = "past"
    result = to_legacy_sentence(item, past_aspect=aspect)
    assert constructor in str(build_tree(result, "girl_N", "read_V2", "letter_N"))


def test_model_aspect_is_used_and_override_takes_precedence():
    item = analysis()
    item.structure.tense = "past"
    item.structure.past_aspect = "habitual_or_ongoing"
    assert to_legacy_sentence(item).verb.past_aspect == "imperfect"
    assert (
        to_legacy_sentence(item, past_aspect="preterite").verb.past_aspect
        == "preterite"
    )


def test_adverb_is_grounded_and_attached_to_verb_phrase():
    from src.translator.structural_schema import AdverbOccurrence
    from src.translator.tree_builder import UnsupportedConstruction, build_tree

    item = analysis()
    adverb = AdverbOccurrence(occurrence_id="adv", lemma="yesterday", pos="adverb")
    item.structure.predicate.adverbs = [adverb]
    item.senses += (
        SenseResolution(
            "adv",
            "resolved",
            "On the day before today.",
            (SenseCandidate("entry", 0, "yesterday", "adverb", "gloss", "{}"),),
        ),
    )
    sentence = to_legacy_sentence(item)
    assert sentence.verb.adverbs[0].lemma == "yesterday"
    tree = str(build_tree(sentence, "girl_N", "read_V2", "letter_N", ["yesterday_Adv"]))
    assert "AdvVP" in tree and "yesterday_Adv" in tree
    with pytest.raises(UnsupportedConstruction, match="Every adverb requires"):
        build_tree(sentence, "girl_N", "read_V2", "letter_N")


def test_adjective_grounding_and_object_attachment():
    from src.translator.structural_schema import AdjectiveOccurrence
    from src.translator.tree_builder import UnsupportedConstruction, build_tree

    item = analysis()
    adjective = AdjectiveOccurrence(occurrence_id="adj", lemma="old", pos="adjective")
    item.structure.predicate.object.adjectives = [adjective]
    item.senses += (
        SenseResolution(
            "adj",
            "resolved",
            "old",
            (SenseCandidate("entry", 0, "old", "adjective", "old", "{}"),),
        ),
    )
    sentence = to_legacy_sentence(item)
    assert sentence.object.adjectives[0].lemma == "old"
    tree = str(
        build_tree(
            sentence, "girl_N", "read_V2", "letter_N", object_adjective_names=["old_A"]
        )
    )
    assert "AdjCN" in tree and "old_A" in tree
    with pytest.raises(UnsupportedConstruction, match="Every adjective requires"):
        build_tree(sentence, "girl_N", "read_V2", "letter_N")


def test_adjective_placement_is_not_allowed_on_nouns():
    from pydantic import ValidationError

    from src.translator.schema import Word

    with pytest.raises(ValidationError, match="only to adjectives"):
        Word(lemma="girl", pos="noun", sense_id=0, adjective_placement="before")


def test_rejects_ambiguous_sense():
    item = analysis()
    first, *others = item.senses
    item.senses = (
        SenseResolution(
            first.occurrence_id, "ambiguous", first.gloss, first.candidates
        ),
        *others,
    )
    with pytest.raises(ValueError, match="ambiguous"):
        to_legacy_sentence(item)


def test_she_subject_maps_to_rgl_pronoun():
    from src.translator.structural_schema import Pronoun
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.subject.head = None
    item.structure.subject.pronoun = Pronoun(
        lemma="she", person=3, referent_number="singular"
    )
    item.structure.subject.text = "She"
    item.structure.subject.determiner = "none"
    sentence = to_legacy_sentence(item)
    assert sentence.subject.pronoun == "she"
    tree = build_tree(sentence, None, "test_verb_V2", "test_object_N")
    assert "UsePron she_Pron" in str(tree)


@pytest.mark.parametrize(
    ("lemma", "person", "agreement", "referent", "constructor"),
    [
        ("I", 1, "singular", "singular", "i_Pron"),
        ("you", 2, "plural", "unknown", "youSg_Pron"),
        ("he", 3, "singular", "singular", "he_Pron"),
        ("she", 3, "singular", "singular", "she_Pron"),
        ("we", 1, "plural", "plural", "we_Pron"),
        ("they", 3, "plural", "unknown", "they_Pron"),
    ],
)
def test_subject_pronouns(lemma, person, agreement, referent, constructor):
    from src.translator.structural_schema import Pronoun
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.subject.head = None
    item.structure.subject.pronoun = Pronoun(
        lemma=lemma, person=person, referent_number=referent
    )
    item.structure.subject.number = agreement
    item.structure.subject.determiner = "none"
    result = to_legacy_sentence(item)
    assert f"UsePron {constructor}" in str(
        build_tree(result, None, "test_V2", "test_N")
    )


def test_singular_they_uses_requested_masculine_default():
    from src.translator.structural_schema import Pronoun

    item = analysis()
    item.structure.subject.head = None
    item.structure.subject.pronoun = Pronoun(
        lemma="they", person=3, referent_number="singular"
    )
    item.structure.subject.number = "plural"
    from src.translator.tree_builder import build_tree

    result = to_legacy_sentence(item)
    assert "UsePron he_Pron" in str(build_tree(result, None, "test_V2", "test_N"))


def test_object_pronoun_uses_rgl_pronoun():
    from src.translator.structural_schema import Pronoun
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.predicate.object.head = None
    item.structure.predicate.object.pronoun = Pronoun(
        lemma="I", person=1, referent_number="singular"
    )
    item.structure.predicate.object.determiner = "none"
    result = to_legacy_sentence(item)
    assert "UsePron i_Pron" in str(build_tree(result, "test_N", "test_V2", None))


def test_plural_you_uses_ustedes():
    from src.translator.structural_schema import Pronoun
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.subject.head = None
    item.structure.subject.pronoun = Pronoun(
        lemma="you", person=2, referent_number="plural"
    )
    item.structure.subject.number = "plural"
    result = to_legacy_sentence(item)
    assert "UsePron youPolPl_Pron" in str(build_tree(result, None, "test_V2", "test_N"))


def test_it_uses_neuter_pronoun():
    from src.translator.structural_schema import Pronoun
    from src.translator.tree_builder import build_tree

    item = analysis()
    item.structure.subject.head = None
    item.structure.subject.pronoun = Pronoun(
        lemma="it", person=3, referent_number="singular"
    )
    item.structure.subject.number = "singular"
    result = to_legacy_sentence(item)
    assert "UsePron it_Pron" in str(build_tree(result, None, "test_V2", "test_N"))
