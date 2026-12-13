from pathlib import Path
from types import SimpleNamespace

import pytest

from src.translator import cli
from src.translator.dictionary import DictionaryError, SpanishCandidate, SpanishLexeme


def fake_compile(requests, *args):
    names = {request: request.spanish.lemma for request in requests}
    grammar = SimpleNamespace(
        languages={"DynamicTranslatorSpa": SimpleNamespace(linearize=lambda tree: tree)}
    )
    return grammar, names, True


def test_lexical_tie_lists_translations_and_default(monkeypatch, capsys):
    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "girl":
                raise DictionaryError(
                    "tie",
                    reason="ambiguous_candidates",
                    alternatives=[
                        SpanishCandidate("niña", 0.8, True, (), (), ()),
                        SpanishCandidate("chica", 0.8, True, (), (), ()),
                    ],
                )
            return SpanishLexeme(
                {"eat": "comer", "apple": "manzana"}[lemma],
                "V2" if pos == "verb" else "N",
                "feminine",
            )

        def spanish_lexeme(self, word, pos):
            return SpanishLexeme(word, "N", "feminine")

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(cli, "load_or_compile", fake_compile)
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    root = Path(__file__).resolve().parents[1]
    result = cli.translate(
        "The girl reads the letter.",
        "unused",
        semantic_json=root / "tests/example.json",
    )
    output = capsys.readouterr().out
    assert result == "chica"
    assert '"niña"' in output and '"chica"' in output
    assert '"ambiguous_candidates"' in output
    assert '"total_combinations": 2' in output


def test_no_evidence_does_not_select_an_arbitrary_spanish_word(monkeypatch):
    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            raise DictionaryError(
                "No match",
                reason="no_plausible_candidate",
                alternatives=[SpanishCandidate("cero", 0.0, True, (), (), ())],
            )

        def lookup(self, lemma, pos, sense_id, **kwargs):
            return {}, {"glosses": ["A meaning selected by the English model."]}

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(DictionaryError, match="Selected English sense: A meaning"):
        cli.translate("example", "unused", semantic_json=root / "tests/example.json")


def test_common_gender_noun_offers_both_realizations(monkeypatch, capsys):
    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "girl":
                raise DictionaryError(
                    "common gender",
                    reason="common_gender",
                    alternatives=[
                        SpanishLexeme("violinista", "N", "masculine"),
                        SpanishLexeme("violinista", "N", "feminine"),
                    ],
                )
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(
        cli,
        "load_or_compile",
        lambda requests, *args: (
            SimpleNamespace(
                languages={
                    "DynamicTranslatorSpa": SimpleNamespace(linearize=lambda tree: tree)
                }
            ),
            {request: request.spanish.gender for request in requests},
            True,
        ),
    )
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    root = Path(__file__).resolve().parents[1]
    assert (
        cli.translate("example", "unused", semantic_json=root / "tests/example.json")
        == "masculine"
    )
    output = capsys.readouterr().out
    assert '"noun_gender"' in output
    assert '"feminine"' in output


def test_missing_grammatical_gender_uses_gf_default_and_reports_both(
    monkeypatch, capsys
):
    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "girl":
                return SpanishLexeme("dara", "N", None, "daras")
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(
        cli,
        "load_or_compile",
        lambda requests, *args: (
            SimpleNamespace(
                languages={
                    "DynamicTranslatorSpa": SimpleNamespace(linearize=lambda tree: tree)
                }
            ),
            {request: request.spanish.gender for request in requests},
            True,
        ),
    )
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    root = Path(__file__).resolve().parents[1]
    assert (
        cli.translate("example", "unused", semantic_json=root / "tests/example.json")
        == "feminine"
    )
    output = capsys.readouterr().out
    assert '"gf_spelling_fallback"' in output
    assert '"masculine"' in output


def test_conflicting_sense_gender_keeps_provisional_alternatives(monkeypatch, capsys):
    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "girl":
                raise DictionaryError(
                    "conflict",
                    reason="gender_sense_conflict",
                    alternatives=(
                        SpanishLexeme("cometa", "N", "feminine", "cometas"),
                        SpanishLexeme("cometa", "N", "masculine", "cometas"),
                    ),
                )
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(
        cli,
        "load_or_compile",
        lambda requests, *args: (
            SimpleNamespace(
                languages={
                    "DynamicTranslatorSpa": SimpleNamespace(linearize=lambda tree: tree)
                }
            ),
            {request: request.spanish.gender for request in requests},
            True,
        ),
    )
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    root = Path(__file__).resolve().parents[1]
    assert (
        cli.translate("example", "unused", semantic_json=root / "tests/example.json")
        == "feminine"
    )
    output = capsys.readouterr().out
    assert '"gender_sense_conflict"' in output
    assert "different meanings" in output


@pytest.mark.parametrize("gendered", [False, True])
def test_neutral_person_offers_explicit_feminine_form(
    monkeypatch, capsys, tmp_path, gendered
):
    import json

    class Dictionary:
        def __init__(self, path):
            pass

        def lookup(self, lemma, pos, sense_id, **kwargs):
            return {}, {
                "glosses": ["A male physician." if gendered else "A physician."]
            }

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "physician":
                return SpanishLexeme("facultativo", "N", "masculine", "facultativos")
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

        def spanish_feminine_person_forms(self, lemma, **kwargs):
            return (SpanishLexeme("facultativa", "N", "feminine", "facultativas"),)

    root = Path(__file__).resolve().parents[1]
    semantic = json.loads((root / "tests/example.json").read_text())
    semantic["subject"]["head"]["lemma"] = "physician"
    semantic["subject"]["referent_type"] = "person"
    path = tmp_path / "person.json"
    path.write_text(json.dumps(semantic))
    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(cli, "load_or_compile", fake_compile)
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    assert cli.translate("example", "unused", semantic_json=path) == "facultativo"
    output = capsys.readouterr().out
    assert ('"dictionary_person_forms"' in output) is not gendered
    assert ('"facultativa"' in output) is not gendered


@pytest.mark.parametrize("common", [False, True])
def test_explicit_person_gender_does_not_override_inherent_noun_gender(
    monkeypatch, tmp_path, common
):
    import json

    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "man":
                if common:
                    raise DictionaryError(
                        "person forms",
                        reason="common_gender",
                        alternatives=(
                            SpanishLexeme("artista", "N", "masculine"),
                            SpanishLexeme("artista", "N", "feminine"),
                        ),
                    )
                return SpanishLexeme("persona", "N", "feminine")
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

    root = Path(__file__).resolve().parents[1]
    semantic = json.loads((root / "tests/example.json").read_text())
    semantic["subject"]["head"]["lemma"] = "man"
    semantic["subject"]["referent_type"] = "person"
    path = tmp_path / "person.json"
    path.write_text(json.dumps(semantic))
    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(
        cli,
        "load_or_compile",
        lambda requests, *args: (
            SimpleNamespace(
                languages={
                    "DynamicTranslatorSpa": SimpleNamespace(linearize=lambda tree: tree)
                }
            ),
            {request: request.spanish.gender for request in requests},
            True,
        ),
    )
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    assert cli.translate("example", "unused", semantic_json=path) == (
        "masculine" if common else "feminine"
    )


def test_gendered_english_sense_narrows_person_forms(monkeypatch, tmp_path):
    import json

    class Dictionary:
        def __init__(self, path):
            pass

        def lookup(self, *args, **kwargs):
            return {}, {"glosses": ["A female physician."]}

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "physician":
                raise DictionaryError(
                    "person forms",
                    reason="common_gender",
                    alternatives=(
                        SpanishLexeme("médico", "N", "masculine"),
                        SpanishLexeme("médica", "N", "feminine"),
                    ),
                )
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

    root = Path(__file__).resolve().parents[1]
    semantic = json.loads((root / "tests/example.json").read_text())
    semantic["subject"]["head"]["lemma"] = "physician"
    semantic["subject"]["referent_type"] = "person"
    path = tmp_path / "person.json"
    path.write_text(json.dumps(semantic))
    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(cli, "load_or_compile", fake_compile)
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, *args: subject)
    assert cli.translate("example", "unused", semantic_json=path) == "médica"


def test_unknown_past_aspect_offers_two_forms(monkeypatch, capsys, tmp_path):
    import json

    root = Path(__file__).resolve().parents[1]
    semantic = json.loads((root / "tests/example.json").read_text())
    semantic["verb"]["tense"] = "past"
    path = tmp_path / "past.json"
    path.write_text(json.dumps(semantic))

    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            return SpanishLexeme(lemma, "V2" if pos == "verb" else "N", "feminine")

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(cli, "load_or_compile", fake_compile)
    monkeypatch.setattr(
        cli, "build_tree", lambda semantic, *args: semantic.verb.past_aspect
    )
    assert cli.translate("example", "unused", semantic_json=path) == "preterite"
    output = capsys.readouterr().out
    assert '"imperfect"' in output
    assert '"total_combinations": 2' in output


def test_reciprocal_synonym_fallback_records_provenance(monkeypatch, capsys):
    from src.translator.dictionary import SynonymTranslationEvidence

    class Dictionary:
        def __init__(self, path):
            pass

        def resolve_spanish(self, lemma, pos, sense_id, **kwargs):
            if lemma == "eat":
                raise DictionaryError("missing", reason="missing_spanish_translation")
            return SpanishLexeme(lemma, "N", "feminine")

        def reciprocal_synonym_translations(self, lemma, pos, sense_id, **kwargs):
            supported = SpanishCandidate("comer", 0.8, True, (), (), ("to eat",))
            unsupported = SpanishCandidate(
                "other", 0.8, True, (), (), ("unrelated meaning",)
            )
            return [
                SynonymTranslationEvidence(
                    "consume", "to eat", "entry", 0, (supported, unsupported)
                )
            ]

        def spanish_lexeme(self, word, pos):
            return SpanishLexeme(word, "V2")

    monkeypatch.setattr(cli, "WiktionaryDictionary", Dictionary)
    monkeypatch.setattr(cli, "load_or_compile", fake_compile)
    monkeypatch.setattr(cli, "build_tree", lambda semantic, subject, verb, *args: verb)
    root = Path(__file__).resolve().parents[1]
    assert (
        cli.translate("example", "unused", semantic_json=root / "tests/example.json")
        == "comer"
    )
    output = capsys.readouterr().out
    assert '"english_synonym_fallback"' in output
    assert '"synonym": "consume"' in output
    assert '"choice": "other"' in output
