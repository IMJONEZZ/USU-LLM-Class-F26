import pytest


@pytest.mark.parametrize("gf_preference,expected", [(True, "before"), (False, "after")])
def test_missing_placement_produces_two_options(
    monkeypatch, capsys, gf_preference, expected
):
    from pathlib import Path
    from types import SimpleNamespace

    from src.translator import cli

    root = Path(__file__).resolve().parents[1]
    if not (root / "data/dictionary.db").exists():
        pytest.skip("local Wiktionary database not available")
    monkeypatch.setattr(
        cli,
        "rgl_preposed_adjectives",
        lambda: {("good", "bueno")} if gf_preference else set(),
    )

    def compile_fixture(requests, *args):
        names = {request: request.spanish.adjective_position for request in requests}
        return (
            SimpleNamespace(
                languages={
                    "DynamicTranslatorSpa": SimpleNamespace(linearize=lambda tree: tree)
                }
            ),
            names,
            True,
        )

    monkeypatch.setattr(cli, "load_or_compile", compile_fixture)
    monkeypatch.setattr(
        cli,
        "build_tree",
        lambda semantic, subject, verb, obj, adverbs, adjectives, object_adjectives: (
            adjectives[0]
        ),
    )
    assert (
        cli.translate(
            "The good girl reads the letter.",
            "unused",
            semantic_json=root / "tests/example_adjective_inferred.json",
        )
        == expected
    )
    output = capsys.readouterr().out
    assert '"adjective_placement"' in output
    assert '"before"' in output
    assert '"after"' in output
    source = "GF LexiconSpa" if gf_preference else "post-noun fallback"
    assert f'"default_source": "{source}"' in output


def test_gf_placement_preferences_are_grounded_in_lexicon_entries():
    from src.translator.lexicon import rgl_preposed_adjectives

    preferences = rgl_preposed_adjectives()
    assert ("good", "bueno") in preferences
    assert ("big", "grande") in preferences
    assert ("new", "nuevo") in preferences
    assert ("old", "viejo") in preferences
    assert ("red", "rojo") not in preferences
    assert ("good", "viejo") not in preferences


def test_explicit_placement_does_not_load_a_model(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from src.translator import cli

    root = Path(__file__).resolve().parents[1]
    if not (root / "data/dictionary.db").exists():
        pytest.skip("local Wiktionary database not available")

    def unexpected_load(*args, **kwargs):
        pytest.fail("Explicit placement should not load the placement model")

    monkeypatch.setattr(
        cli.TransformersConstrainedDecoder, "from_pretrained", unexpected_load
    )
    monkeypatch.setattr(cli, "rgl_preposed_adjectives", unexpected_load)
    language = SimpleNamespace(linearize=lambda tree: "translated")
    monkeypatch.setattr(
        cli,
        "load_or_compile",
        lambda requests, *args: (
            SimpleNamespace(languages={"DynamicTranslatorSpa": language}),
            {request: "fixture" for request in requests},
            True,
        ),
    )
    monkeypatch.setattr(cli, "build_tree", lambda *args: "tree")
    assert (
        cli.translate(
            "The good girl reads the letter.",
            "unused",
            semantic_json=root / "tests/example_adjective_placement.json",
        )
        == "translated"
    )
