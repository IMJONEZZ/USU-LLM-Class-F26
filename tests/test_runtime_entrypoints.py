"""Exercise worker protocol and command entry points without model downloads."""

import importlib
import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.translator import analyze, cli, constrained_generation, gf_runtime, worker


def test_gf_compilation_runs_with_resource_path_and_loads_output(monkeypatch, tmp_path):
    calls = []
    grammar = tmp_path / "grammar"
    grammar.mkdir()
    rgl = tmp_path / "rgl"
    rgl.mkdir()
    output = grammar / "DynamicTranslator.pgf"
    expected = object()

    def compile_fake(command, **kwargs):
        calls.append((command, kwargs))
        output.write_bytes(b"fixture")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gf_runtime.subprocess, "run", compile_fake)
    monkeypatch.setattr(gf_runtime.pgf, "readPGF", lambda path: expected)
    assert gf_runtime.compile_grammar(grammar, rgl) is expected
    assert calls[0][0] == ["gf", "-make", "DynamicTranslatorSpa.gf"]
    assert calls[0][1]["cwd"] == grammar
    assert calls[0][1]["env"]["GF_LIB_PATH"] == str(rgl.resolve())


@pytest.mark.parametrize(
    "code,expected", [(1, "GF compilation failed"), (0, "no PGF was produced")]
)
def test_gf_compilation_reports_compiler_and_missing_output_errors(
    monkeypatch, tmp_path, code, expected
):
    monkeypatch.setattr(
        gf_runtime.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=code, stdout="compiler out", stderr="compiler error"
        ),
    )
    with pytest.raises(gf_runtime.GFError, match=expected):
        gf_runtime.compile_grammar(tmp_path, tmp_path)


def test_analyze_cli_uses_two_decoders_and_outputs_json(monkeypatch, tmp_path, capsys):
    database = tmp_path / "dictionary.db"
    database.touch()
    loaded = []
    calls = []

    def load(name, *, max_new_tokens):
        loaded.append((name, max_new_tokens))
        return SimpleNamespace(name=name)

    class FakeAnalyzer:
        def __init__(self, connection, decoder, gloss_decoder):
            calls.append((decoder.name, gloss_decoder.name))

        def analyze(self, sentence):
            calls.append(sentence)
            return SimpleNamespace(
                structure=SimpleNamespace(model_dump=lambda: {"text": sentence}),
                senses=(),
            )

    monkeypatch.setattr(analyze.TransformersConstrainedDecoder, "from_pretrained", load)
    monkeypatch.setattr(analyze, "SemanticAnalyzer", FakeAnalyzer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze",
            "The cat eats.",
            "--model",
            "structure",
            "--gloss-model",
            "gloss",
            "--max-new-tokens",
            "80",
            "--dictionary",
            str(database),
        ],
    )
    analyze.main()
    assert loaded == [("structure", 80), ("gloss", 80)]
    assert calls == [("structure", "gloss"), "The cat eats."]
    assert json.loads(capsys.readouterr().out) == {
        "structure": {"text": "The cat eats."},
        "senses": [],
    }


def test_worker_keeps_models_loaded_across_requests_and_returns_partial_failures(
    monkeypatch,
):
    protocol = io.StringIO()
    requests = [
        {"id": "good", "action": "translate", "sentence": "Good."},
        {"id": "bad", "action": "translate", "sentence": "Bad."},
    ]
    loads = []
    seen_decoders = []

    def load(name, *, max_new_tokens):
        loads.append((name, max_new_tokens))
        return SimpleNamespace(model=SimpleNamespace(device="cuda:0"), name=name)

    def fake_translate(
        sentence,
        model,
        semantic,
        maximum,
        gloss,
        timings,
        aspect,
        *,
        loaded_decoders,
        gf_session,
    ):
        seen_decoders.append(loaded_decoders)
        with timings.measure("Structural analysis"):
            timings.publish("Structural analysis", {"sentence": sentence})
        if sentence == "Bad.":
            raise ValueError("bad structure")
        timings.publish("Word trace", {"words": [{"text": "Good"}]})
        return "Bien"

    monkeypatch.setattr(worker, "PROTOCOL_OUT", protocol)
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--model",
            "structure",
            "--gloss-model",
            "gloss",
            "--max-new-tokens",
            "200",
        ],
    )
    monkeypatch.setattr(
        constrained_generation.TransformersConstrainedDecoder, "from_pretrained", load
    )
    monkeypatch.setattr(cli, "_translate", fake_translate)
    assert worker.main() == 0
    events = [json.loads(line) for line in protocol.getvalue().splitlines()]
    assert events[0] == {"event": "ready", "device": "cuda:0"}
    assert loads == [("structure", 200), ("gloss", 200)]
    assert seen_decoders[0][0] is seen_decoders[1][0]
    assert seen_decoders[0][1] is seen_decoders[1][1]
    success = next(
        event
        for event in events
        if event.get("id") == "good" and event.get("ok") is True
    )
    assert success["result"]["translation"] == "Bien"
    assert success["result"]["word_trace"] == [{"text": "Good"}]
    failure = next(
        event
        for event in events
        if event.get("id") == "bad" and event.get("ok") is False
    )
    assert failure["error"] == "bad structure"
    assert failure["stages"]["Structural analysis"] == {"sentence": "Bad."}
    assert any(
        event.get("event") == "progress" and event.get("state") == "finished"
        for event in events
    )


def test_legacy_pythia_analyzer_parses_valid_json_and_uses_greedy_generation(
    monkeypatch,
):
    payload = {
        "text": "The cat eats the fish.",
        "sentence_type": "statement",
        "subject": {
            "text": "The cat",
            "head": {"lemma": "cat", "pos": "noun", "sense_id": 0},
            "determiner": "definite",
            "number": "singular",
        },
        "verb": {
            "text": "eats",
            "head": {"lemma": "eat", "pos": "verb", "sense_id": 0},
            "tense": "present",
            "polarity": "positive",
        },
        "object": {
            "text": "the fish",
            "head": {"lemma": "fish", "pos": "noun", "sense_id": 0},
            "determiner": "definite",
            "number": "singular",
        },
    }

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, *args, **kwargs):
            return Inputs(input_ids=SimpleNamespace(shape=(1, 2)))

        def decode(self, *args, **kwargs):
            return json.dumps(payload)

    tokenizer = Tokenizer()
    calls = []
    model = SimpleNamespace(
        device="cpu",
        eval=lambda: None,
        generate=lambda **kw: calls.append(kw) or [[10, 11, 12]],
    )
    fake_torch = SimpleNamespace(inference_mode=nullcontext)
    fake_transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.delitem(sys.modules, "src.translator.pythia", raising=False)
    module = importlib.import_module("src.translator.pythia")
    result = module.PythiaAnalyzer("fixture").analyze(payload["text"])
    assert result.subject.head.lemma == "cat"
    assert calls[0]["do_sample"] is False
    monkeypatch.delitem(sys.modules, "src.translator.pythia", raising=False)
