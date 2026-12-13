import json
import sqlite3

import pytest

from src.translator.dictionary import (
    DictionaryError,
    SpanishCandidate,
    WiktionaryDictionary,
    eligible_candidates,
    noun_gender_fallback,
)


def dictionary(tmp_path, spanish_glosses):
    path = tmp_path / "dictionary.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)"
        )
        entry = {
            "pos": "noun",
            "senses": [{"glosses": ["A financial institution accepting deposits"]}],
            "translations": [
                {"lang_code": "es", "word": word} for word in spanish_glosses
            ],
        }
        connection.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?)",
            ("bank", "en", "noun", json.dumps(entry)),
        )
        for word, gloss in spanish_glosses.items():
            connection.execute(
                "INSERT INTO entries VALUES (?, ?, ?, ?)",
                (
                    word,
                    "es",
                    "noun",
                    json.dumps({"pos": "noun", "senses": [{"glosses": [gloss]}]}),
                ),
            )
    return WiktionaryDictionary(path)


def test_selects_matching_spanish_gloss(tmp_path):
    db = dictionary(
        tmp_path,
        {
            "banco": "financial institution accepting deposits",
            "orilla": "land beside a river",
        },
    )
    assert db.resolve_spanish("bank", "noun", 0).lemma == "banco"


def test_equal_scores_remain_ambiguous(tmp_path):
    db = dictionary(
        tmp_path,
        {
            "banco": "financial institution accepting deposits",
            "caja": "financial institution accepting deposits",
        },
    )
    with pytest.raises(DictionaryError, match="No clear Spanish gloss match") as error:
        db.resolve_spanish("bank", "noun", 0)
    assert error.value.reason == "ambiguous_candidates"
    assert {candidate.lemma for candidate in error.value.alternatives} == {
        "banco",
        "caja",
    }


def test_tied_candidates_prefer_matching_definition_head_but_keep_unlabeled():
    candidates = [
        SpanishCandidate("fruit", 0.5, True, (), (), (), 101),
        SpanishCandidate("color", 0.5, True, (), (), (), 1),
        SpanishCandidate("unlabeled", 0.5, True, (), (), (), 0),
    ]
    assert [candidate.lemma for candidate in eligible_candidates(candidates)] == [
        "fruit",
        "unlabeled",
    ]


@pytest.mark.parametrize(
    ("word", "default"),
    [
        ("casa", "feminine"),
        ("luz", "feminine"),
        ("canción", "feminine"),
        ("ciudad", "feminine"),
        ("virtud", "feminine"),
        ("árbol", "masculine"),
        ("papá", "masculine"),
    ],
)
def test_missing_gender_uses_gf_default_but_keeps_alternative(word, default):
    options = noun_gender_fallback(word)
    assert options[0].gender == default
    assert {option.gender for option in options} == {"masculine", "feminine"}
    assert noun_gender_fallback("agua de mesa") == ()


def test_real_dictionary_orange_sense_gender():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "dictionary.db"
    if not path.exists():
        pytest.skip("local dictionary unavailable")
    db = WiktionaryDictionary(path)
    entry = "ae573a61ec8a3fef823e178658b7b3245223b58b51709889728ed9a65aebe7f1"
    fruit = db.resolve_spanish("orange", "noun", 1, entry_id=entry)
    assert (fruit.lemma, fruit.gender, fruit.plural) == (
        "naranja",
        "feminine",
        "naranjas",
    )
    _, color = db.lookup("orange", "noun", 3, entry_id=entry)
    color_lexeme = db.spanish_lexeme(
        "naranja",
        "noun",
        english_lemma="orange",
        english_glosses=tuple(color["glosses"]),
    )
    assert (color_lexeme.gender, color_lexeme.plural) == ("masculine", "naranjas")
    assert {
        candidate.lemma
        for candidate in db.eligible_spanish_candidates(
            "orange", "noun", 3, entry_id=entry
        )
    } == {"naranja", "anaranjado"}


def test_unrelated_or_missing_glosses_are_unresolved(tmp_path):
    db = dictionary(tmp_path, {"orilla": "land beside a river"})
    with pytest.raises(DictionaryError, match="No clear Spanish gloss match"):
        db.resolve_spanish("bank", "noun", 0)


def test_prefer_unrestricted_candidate(tmp_path):
    db = dictionary(
        tmp_path,
        {
            "banco": "financial institution accepting deposits",
            "regional": "financial institution accepting deposits",
        },
    )
    row = db.connection.execute(
        "SELECT data FROM entries WHERE word = 'bank'"
    ).fetchone()
    entry = json.loads(row[0])
    entry["translations"][1]["tags"] = ["Peru"]
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word = 'bank'", (json.dumps(entry),)
    )
    assert db.resolve_spanish("bank", "noun", 0).lemma == "banco"


def test_region_tags_with_hyphens_are_recognized(tmp_path):
    db = dictionary(
        tmp_path,
        {
            "banco": "financial institution accepting deposits",
            "regional": "financial institution accepting deposits",
        },
    )
    entry = json.loads(
        db.connection.execute("SELECT data FROM entries WHERE word='bank'").fetchone()[
            0
        ]
    )
    entry["translations"][1]["tags"] = ["El-Salvador"]
    db.connection.execute(
        "UPDATE entries SET data=? WHERE word='bank'", (json.dumps(entry),)
    )
    candidates = db.spanish_candidates("bank", "noun", 0)
    assert (
        next(
            candidate for candidate in candidates if candidate.lemma == "regional"
        ).regionless
        is False
    )
    assert db.resolve_spanish("bank", "noun", 0).lemma == "banco"


def test_spanish_sense_region_and_obsolete_tags_are_respected(tmp_path):
    db = dictionary(
        tmp_path,
        {
            "banco": "financial institution accepting deposits",
            "regional": "financial institution accepting deposits",
            "obsolete": "financial institution accepting deposits",
        },
    )
    for word, tag in (("regional", "Chile"), ("obsolete", "obsolete")):
        raw = db.connection.execute(
            "SELECT data FROM entries WHERE word=? AND lang_code='es'", (word,)
        ).fetchone()[0]
        entry = json.loads(raw)
        entry["senses"][0]["tags"] = [tag]
        db.connection.execute(
            "UPDATE entries SET data=? WHERE word=? AND lang_code='es'",
            (json.dumps(entry), word),
        )
    candidates = db.spanish_candidates("bank", "noun", 0)
    assert {candidate.lemma for candidate in candidates} == {"banco", "regional"}
    assert next(c for c in candidates if c.lemma == "regional").regionless is False
    assert db.resolve_spanish("bank", "noun", 0).lemma == "banco"


def test_translation_label_and_reverse_gloss(tmp_path):
    path = tmp_path / "dictionary.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)"
        )
        english = {
            "pos": "noun",
            "senses": [{"glosses": ["A female person, usually an adult"]}],
            "translations": [
                {
                    "lang_code": "es",
                    "word": "mujer",
                    "sense": "adult female person",
                    "tags": ["feminine"],
                },
                {
                    "lang_code": "es",
                    "word": "jerma",
                    "sense": "adult female person",
                    "tags": ["Peru"],
                },
            ],
        }
        spanish = {
            "pos": "noun",
            "senses": [{"glosses": ["woman"], "tags": ["feminine"]}],
        }
        connection.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?)",
            ("woman", "en", "noun", json.dumps(english)),
        )
        connection.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?)",
            ("mujer", "es", "noun", json.dumps(spanish)),
        )
    assert (
        WiktionaryDictionary(path).resolve_spanish("woman", "noun", 0).lemma == "mujer"
    )


def test_entry_identity_disambiguates_same_index(tmp_path):
    from src.translator.sense_candidates import entry_fingerprint

    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    first = json.loads(
        db.connection.execute("SELECT data FROM entries WHERE word='bank'").fetchone()[
            0
        ]
    )
    other = {"pos": "noun", "senses": [{"glosses": ["A river edge."]}]}
    db.connection.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("bank", "en", "noun", json.dumps(other)),
    )
    with pytest.raises(DictionaryError, match="found 2"):
        db.lookup("bank", "noun", 0)
    entry, sense = db.lookup("bank", "noun", 0, entry_id=entry_fingerprint(first))
    assert entry == first
    assert sense["glosses"] == ["A financial institution accepting deposits"]


def test_translation_label_can_match_without_qualifier(tmp_path):
    db = dictionary(tmp_path, {"banco": "bank", "orilla": "river bank"})
    raw = db.connection.execute(
        "SELECT data FROM entries WHERE word='bank'"
    ).fetchone()[0]
    entry = json.loads(raw)
    entry["translations"][0]["sense"] = "financial institution accepting deposits"
    entry["translations"][1]["sense"] = "land beside a river"
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word='bank'", (json.dumps(entry),)
    )
    assert db.resolve_spanish("bank", "noun", 0).lemma == "banco"


def test_parenthetical_reverse_gloss_uses_sense_label(tmp_path):
    db = dictionary(
        tmp_path,
        {"banco": "bank (financial institution)", "orilla": "bank (side of a river)"},
    )
    raw = db.connection.execute(
        "SELECT data FROM entries WHERE word='bank'"
    ).fetchone()[0]
    entry = json.loads(raw)
    entry["translations"][0]["sense"] = "financial institution"
    entry["translations"][1]["sense"] = "land beside a river"
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word='bank'", (json.dumps(entry),)
    )
    assert db.resolve_spanish("bank", "noun", 0).lemma == "banco"


def test_spanish_noun_gender_and_matching_plural(tmp_path):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    entry = {
        "pos": "noun",
        "senses": [
            {
                "glosses": ["financial institution accepting deposits"],
                "tags": ["masculine"],
            }
        ],
        "forms": [
            {"form": "bancos", "tags": ["plural"]},
            {"form": "bancas", "tags": ["feminine", "plural"]},
        ],
    }
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word = ? AND lang_code = 'es'",
        (json.dumps(entry), "banco"),
    )
    lexeme = db.resolve_spanish("bank", "noun", 0)
    assert lexeme.gender == "masculine"
    assert lexeme.plural == "bancos"


def test_conflicting_gender_is_not_guessed(tmp_path):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    entry = {
        "pos": "noun",
        "senses": [
            {
                "glosses": ["financial institution accepting deposits"],
                "tags": ["masculine"],
            },
            {
                "glosses": ["financial institution accepting deposits"],
                "tags": ["feminine"],
            },
        ],
    }
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word = ? AND lang_code = 'es'",
        (json.dumps(entry), "banco"),
    )
    with pytest.raises(DictionaryError, match="Conflicting Spanish noun gender"):
        db.resolve_spanish("bank", "noun", 0)


def test_sense_qualifiers_resolve_gender_only_when_evidence_is_distinct(tmp_path):
    db = dictionary(tmp_path, {"banco": "bank (fruit)"})
    db.connection.execute("DELETE FROM entries WHERE word='banco' AND lang_code='es'")
    for qualifier, gender in (("fruit", "feminine"), ("color", "masculine")):
        db.connection.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?)",
            (
                "banco",
                "es",
                "noun",
                json.dumps(
                    {
                        "pos": "noun",
                        "senses": [
                            {"glosses": [f"bank ({qualifier})"], "tags": [gender]}
                        ],
                        "forms": [{"form": "bancos", "tags": ["plural"]}],
                    }
                ),
            ),
        )
    with pytest.raises(DictionaryError, match="Conflicting Spanish noun gender"):
        db.spanish_noun_morphology("banco")
    assert db.spanish_noun_morphology(
        "banco",
        english_lemma="bank",
        english_glosses=("A fruit with color; the fruit.",),
    ) == ("feminine", "bancos")
    assert db.spanish_noun_morphology(
        "banco",
        english_lemma="bank",
        english_glosses=("A colour like fruit, a bright colour.",),
    ) == ("masculine", "bancos")
    with pytest.raises(DictionaryError, match="Conflicting Spanish noun gender"):
        db.spanish_noun_morphology(
            "banco", english_lemma="bank", english_glosses=("A fruit color.",)
        )


def test_full_reverse_gloss_and_canonical_form_gender(tmp_path):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    db.connection.execute("DELETE FROM entries WHERE word='banco' AND lang_code='es'")
    for gloss, gender in (
        ("financial institution accepting deposits", "masculine"),
        ("river edge", "feminine"),
    ):
        db.connection.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?)",
            (
                "banco",
                "es",
                "noun",
                json.dumps(
                    {
                        "pos": "noun",
                        "senses": [{"glosses": [gloss]}],
                        "forms": [
                            {"form": "banco", "tags": ["canonical", gender]},
                            {"form": "bancos", "tags": ["plural"]},
                        ],
                    }
                ),
            ),
        )
    assert db.resolve_spanish("bank", "noun", 0).gender == "masculine"


def test_sense_linked_translation_gender_fills_missing_spanish_tag(tmp_path):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    raw = db.connection.execute(
        "SELECT data FROM entries WHERE word='bank'"
    ).fetchone()[0]
    entry = json.loads(raw)
    entry["senses"].append({"glosses": ["The edge of a river."]})
    entry["translations"] = [
        {
            "lang_code": "es",
            "word": "banco",
            "sense": "institution",
            "tags": ["feminine"],
        },
        {
            "lang_code": "es",
            "word": "banco",
            "sense": "river edge",
            "tags": ["masculine"],
        },
    ]
    db.connection.execute(
        "UPDATE entries SET data=? WHERE word='bank'", (json.dumps(entry),)
    )
    assert db.resolve_spanish("bank", "noun", 0).gender == "feminine"


def test_conflicting_translation_and_spanish_gender_are_not_silently_overridden(
    tmp_path,
):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    raw = db.connection.execute(
        "SELECT data FROM entries WHERE word='bank'"
    ).fetchone()[0]
    entry = json.loads(raw)
    entry["translations"][0]["tags"] = ["feminine"]
    db.connection.execute(
        "UPDATE entries SET data=? WHERE word='bank'", (json.dumps(entry),)
    )
    raw = db.connection.execute(
        "SELECT data FROM entries WHERE word='banco'"
    ).fetchone()[0]
    spanish = json.loads(raw)
    spanish["senses"][0]["tags"] = ["masculine"]
    db.connection.execute(
        "UPDATE entries SET data=? WHERE word='banco'", (json.dumps(spanish),)
    )
    with pytest.raises(DictionaryError) as caught:
        db.resolve_spanish("bank", "noun", 0)
    assert caught.value.reason == "gender_sense_conflict"
    assert {option.gender for option in caught.value.alternatives} == {
        "masculine",
        "feminine",
    }


def test_reverse_gloss_context_beats_an_ambiguous_headword(tmp_path):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    db.connection.execute("DELETE FROM entries WHERE word='banco' AND lang_code='es'")
    for gloss, gender in (
        ("doctor (academic)", "masculine"),
        ("physician", "feminine"),
    ):
        db.connection.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?)",
            (
                "banco",
                "es",
                "noun",
                json.dumps(
                    {
                        "pos": "noun",
                        "senses": [{"glosses": [gloss], "tags": [gender]}],
                    }
                ),
            ),
        )
    assert (
        db.spanish_noun_morphology(
            "banco",
            english_lemma="doctor",
            english_glosses=("A physician trained in medicine.",),
        )[0]
        == "feminine"
    )


def test_real_dictionary_common_person_and_inanimate_genders():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "dictionary.db"
    if not path.exists():
        pytest.skip("local dictionary unavailable")
    db = WiktionaryDictionary(path)
    assert (
        db.spanish_noun_morphology(
            "mano", english_lemma="hand", english_glosses=("A hand.",)
        )[0]
        == "feminine"
    )
    assert db.spanish_noun_morphology("problema")[0] == "masculine"
    assert (
        db.spanish_noun_morphology(
            "mar", english_lemma="sea", english_glosses=("A sea.",)
        )[0]
        == "masculine"
    )
    assert (
        db.spanish_noun_morphology(
            "cometa", english_lemma="comet", english_glosses=("A celestial body.",)
        )[0]
        == "masculine"
    )
    assert (
        db.spanish_noun_morphology(
            "cometa", english_lemma="kite", english_glosses=("A flying toy.",)
        )[0]
        == "feminine"
    )
    from src.translator.sense_candidates import get_sense_candidates

    financial = next(
        candidate
        for candidate in get_sense_candidates(db.connection, "capital", "noun")
        if candidate.gloss.startswith("Money and wealth:")
    )
    assert (
        db.resolve_spanish(
            "capital", "noun", financial.sense_index, entry_id=financial.entry_id
        ).gender
        == "masculine"
    )
    with pytest.raises(DictionaryError) as caught:
        db.spanish_noun_morphology(
            "médico", english_lemma="doctor", english_glosses=("A doctor.",)
        )
    assert caught.value.reason == "common_gender"
    assert [
        (option.lemma, option.gender, option.plural)
        for option in caught.value.alternatives
    ] == [("médico", "masculine", "médicos"), ("médica", "feminine", "médicas")]
    assert [
        (option.lemma, option.plural)
        for option in db.spanish_feminine_person_forms(
            "facultativo",
            english_lemma="physician",
            english_glosses=("A medical doctor.",),
        )
    ] == [("facultativa", "facultativas")]
    assert not db.spanish_feminine_person_forms(
        "facultativo", english_lemma="teacher", english_glosses=("A teacher.",)
    )
    with pytest.raises(DictionaryError) as poet:
        db.spanish_noun_morphology(
            "poeta", english_lemma="poet", english_glosses=("A poet.",)
        )
    assert {
        (option.lemma, option.gender, option.plural)
        for option in poet.value.alternatives
    } == {
        ("poeta", "masculine", "poetas"),
        ("poeta", "feminine", "poetas"),
        ("poetisa", "feminine", "poetisas"),
    }


def test_explicit_common_gender_produces_both_options(tmp_path):
    db = dictionary(tmp_path, {"banco": "financial institution accepting deposits"})
    entry = {
        "pos": "noun",
        "senses": [{"tags": ["masculine", "feminine", "by-personal-gender"]}],
        "forms": [{"form": "bancos", "tags": ["plural"]}],
    }
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word = ? AND lang_code = 'es'",
        (json.dumps(entry), "banco"),
    )
    with pytest.raises(DictionaryError) as caught:
        db.spanish_noun_morphology("banco")
    assert caught.value.reason == "common_gender"
    assert [(item.gender, item.plural) for item in caught.value.alternatives] == [
        ("masculine", "bancos"),
        ("feminine", "bancos"),
    ]

    entry["forms"].append({"form": "banca", "tags": ["feminine", "singular"]})
    db.connection.execute(
        "UPDATE entries SET data = ? WHERE word = ? AND lang_code = 'es'",
        (json.dumps(entry), "banco"),
    )
    with pytest.raises(DictionaryError) as caught:
        db.spanish_noun_morphology("banco")
    assert [(option.lemma, option.gender) for option in caught.value.alternatives] == [
        ("banco", "masculine"),
        ("banca", "feminine"),
    ]


def synonym_dictionary(tmp_path, *, reciprocal=True, multi_sense=False):
    path = tmp_path / "synonyms.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)"
        )
        source = {
            "pos": "verb",
            "senses": [{"glosses": ["To hide something from view."]}],
            "synonyms": [{"word": "hide"}],
            "translations": [],
        }
        if multi_sense:
            source["senses"].append({"glosses": ["To cover an unrelated topic."]})
        target_sense = {
            "glosses": ["To put something out of sight."],
            "synonyms": [{"word": "conceal"}] if reciprocal else [],
        }
        target = {
            "pos": "verb",
            "senses": [target_sense],
            "translations": [
                {
                    "lang_code": "es",
                    "word": "ocultar",
                    "sense": "put something out of sight",
                }
            ],
        }
        spanish = {
            "pos": "verb",
            "senses": [{"glosses": ["To put something out of sight."]}],
        }
        for word, lang, entry in (
            ("conceal", "en", source),
            ("hide", "en", target),
            ("ocultar", "es", spanish),
        ):
            connection.execute(
                "INSERT INTO entries VALUES (?, ?, ?, ?)",
                (word, lang, "verb", json.dumps(entry)),
            )
    return WiktionaryDictionary(path)


def test_dictionary_synonym_fallback_requires_reciprocal_sense_link(tmp_path):
    db = synonym_dictionary(tmp_path)
    with pytest.raises(DictionaryError) as exc:
        db.resolve_spanish("conceal", "verb", 0)
    assert exc.value.reason == "missing_spanish_translation"
    evidence = db.reciprocal_synonym_translations("conceal", "verb", 0)
    assert len(evidence) == 1
    assert evidence[0].english_synonym == "hide"
    assert evidence[0].gloss == "To put something out of sight."
    assert [candidate.lemma for candidate in evidence[0].candidates] == ["ocultar"]


def test_unscoped_or_one_way_synonym_is_not_used(tmp_path):
    one_way = tmp_path / "oneway"
    one_way.mkdir()
    db = synonym_dictionary(one_way, reciprocal=False)
    assert db.reciprocal_synonym_translations("conceal", "verb", 0) == []
    multi = tmp_path / "multi"
    multi.mkdir()
    db = synonym_dictionary(multi, multi_sense=True)
    assert db.reciprocal_synonym_translations("conceal", "verb", 0) == []
