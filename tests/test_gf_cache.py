import hashlib
import json
from pathlib import Path

import pytest

from src.translator import gf_cache
from src.translator.dictionary import SpanishLexeme
from src.translator.lexicon import LexicalRequest


def test_irregular_spanish_verb_uses_rgl_paradigm():
    from src.translator.lexicon import linearization

    request = LexicalRequest("read", "verb", 0, SpanishLexeme("leer", "V2"))
    paradigm = linearization(request)
    assert '"leyó"' in paradigm
    assert '"leyeron"' in paradigm


def test_personal_a_uses_gf_dative_preposition():
    from src.translator.lexicon import linearization

    request = LexicalRequest(
        "see", "verb", 0, SpanishLexeme("ver", "V2", personal_a=True)
    )
    assert linearization(request).endswith(" dative")


def test_preposed_bueno_preserves_gf_short_form_paradigm():
    from src.translator.lexicon import linearization

    request = LexicalRequest(
        "good",
        "adjective",
        0,
        SpanishLexeme(
            "bueno",
            "A",
            plural="buenos",
            feminine="buena",
            feminine_plural="buenas",
            adjective_position="before",
        ),
    )
    assert linearization(request) == 'prefixA (mkA "bueno")'


def test_cache_hits_and_failed_build_preserves_previous(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    rgl = tmp_path / "rgl"
    rgl.mkdir()
    (rgl / "GrammarSpa.gfo").write_text("v1")
    # Keep keys filesystem-safe while still changing when the grammar changes.
    monkeypatch.setattr(
        gf_cache,
        "_build_fingerprint",
        lambda a, b, r: hashlib.sha256((a + b).encode()).hexdigest(),
    )
    monkeypatch.setattr(gf_cache.pgf, "readPGF", lambda p: Path(p).read_bytes())
    calls = []

    def compile_test(build, rgl_path):
        calls.append(build)
        (build / "DynamicTranslator.pgf").write_bytes(b"working")

    monkeypatch.setattr(gf_cache, "compile_grammar", compile_test)
    first = LexicalRequest("girl", "noun", 0, SpanishLexeme("niña", "N", "feminine"))
    grammar, names, hit = gf_cache.load_or_compile([first], cache, rgl)
    assert grammar == b"working" and not hit
    assert gf_cache.load_or_compile([first], cache, rgl)[2] is True
    assert len(calls) == 1
    manifest = next(cache.glob("*/manifest.json"))
    assert json.loads(manifest.read_text())["entries"][0]["function"] == names[first]

    def fail(build, rgl_path):
        raise gf_cache.GFError("compile failed")

    monkeypatch.setattr(gf_cache, "compile_grammar", fail)
    another = LexicalRequest(
        "letter", "noun", 0, SpanishLexeme("carta", "N", "feminine")
    )
    with pytest.raises(gf_cache.GFError, match="compile failed"):
        gf_cache.load_or_compile([first, another], cache, rgl)
    assert gf_cache.load_or_compile([first], cache, rgl)[0] == b"working"
    assert not list(cache.glob(".build-*"))


def test_rgl_changes_invalidate_fingerprint(tmp_path, monkeypatch):
    rgl = tmp_path / "rgl"
    rgl.mkdir()
    module = rgl / "GrammarSpa.gfo"
    module.write_text("one")
    compiler = tmp_path / "gf"
    compiler.write_text("compiler")
    monkeypatch.setattr(gf_cache.shutil, "which", lambda _: str(compiler))
    old = gf_cache._build_fingerprint("abstract", "concrete", rgl)
    module.write_text("updated module")
    assert gf_cache._build_fingerprint("abstract", "concrete", rgl) != old


def test_session_reuses_a_grammar_for_different_runtime_nouns(tmp_path, monkeypatch):
    from src.translator.lexicon import render_grammar

    rgl = tmp_path / "rgl"
    rgl.mkdir()
    cache = tmp_path / "cache"
    scans = []
    monkeypatch.setattr(
        gf_cache, "_environment_fingerprint", lambda path: scans.append(path) or "env"
    )
    builds = []

    def compile_test(build, path):
        builds.append(build)
        (build / "DynamicTranslator.pgf").write_bytes(b"grammar")
        return b"grammar"

    monkeypatch.setattr(gf_cache, "compile_grammar", compile_test)
    monkeypatch.setattr(gf_cache.pgf, "readPGF", lambda path: Path(path).read_bytes())
    verb = LexicalRequest("rinse", "verb", 0, SpanishLexeme("enjuagar", "V2"))
    carrot = LexicalRequest(
        "carrot", "noun", 0, SpanishLexeme("zanahoria", "N", "feminine", "zanahorias")
    )
    broccoli = LexicalRequest(
        "broccoli", "noun", 0, SpanishLexeme("brócoli", "N", "masculine", "brócolis")
    )
    names1, abstract1, concrete1 = render_grammar([verb, carrot])
    names2, abstract2, concrete2 = render_grammar([verb, broccoli])
    assert (abstract1, concrete1) == (abstract2, concrete2)
    assert names1[carrot] != names2[broccoli]
    session = gf_cache.GFCacheSession()
    assert (
        gf_cache.load_or_compile([verb, carrot], cache, rgl, session=session)[2]
        is False
    )
    assert (
        gf_cache.load_or_compile([verb, broccoli], cache, rgl, session=session)[2]
        is True
    )
    assert len(builds) == len(scans) == 1
    restarted = gf_cache.GFCacheSession()
    assert gf_cache.load_or_compile([verb, carrot], cache, rgl, session=restarted)[2]
    assert len(builds) == 1 and len(scans) == 2


def test_session_bounds_loaded_grammars():
    session = gf_cache.GFCacheSession(max_loaded=2)
    session.put("a", object())
    session.put("b", object())
    assert session.get("a") is not None
    session.put("c", object())
    assert session.get("b") is None
    assert session.get("a") is not None


def test_runtime_lexicon_only_uses_complete_explicit_forms():
    from src.translator.lexicon import runtime_expression

    noun = LexicalRequest(
        "water", "noun", 0, SpanishLexeme("agua", "N", "feminine", "aguas")
    )
    incomplete = LexicalRequest(
        "water", "noun", 0, SpanishLexeme("agua", "N", "feminine")
    )
    adjective = LexicalRequest(
        "cold",
        "adjective",
        0,
        SpanishLexeme(
            "frío", "A", plural="fríos", feminine="fría", feminine_plural="frías"
        ),
    )
    assert runtime_expression(noun) == '(RuntimeFemN "agua" "aguas")'
    assert runtime_expression(incomplete) is None
    assert runtime_expression(adjective) == '(RuntimeA "frío" "fría" "fríos" "frías")'
