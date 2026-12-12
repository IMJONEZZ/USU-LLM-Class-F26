import json

import pytest

from src.translator.constrained_generation import (
    ConstrainedGenerationError,
    TransformersConstrainedDecoder,
)
from src.translator.structural_schema import StructuralSentence


def test_missing_checkpoint_does_not_download(tmp_path):
    with pytest.raises(ConstrainedGenerationError, match="not found"):
        TransformersConstrainedDecoder.from_checkpoint(tmp_path / "missing")


def test_prompt_exceeding_model_context_is_reported(monkeypatch):
    from types import SimpleNamespace

    import torch
    from lmformatenforcer.integrations import transformers as integration

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompt, return_tensors):
            return {"input_ids": torch.tensor([[1, 2]])}

    model = SimpleNamespace(
        device="cpu", config=SimpleNamespace(max_position_embeddings=2)
    )
    decoder = TransformersConstrainedDecoder(model, Tokenizer())
    monkeypatch.setattr(decoder, "_get_tokenizer_data", lambda: None)
    monkeypatch.setattr(
        integration, "build_transformers_prefix_allowed_tokens_fn", lambda *args: None
    )
    with pytest.raises(ConstrainedGenerationError, match="model context"):
        decoder.generate("prompt", {"type": "object", "properties": {}})


def test_decoder_constraints_exclude_invalid_pronoun_person():
    from lmformatenforcer import JsonSchemaParser

    from src.translator.structural_constraints import generation_schema

    schema = generation_schema()["$defs"]["Pronoun"]
    parser = JsonSchemaParser(schema)
    for char in '{"lemma":"he","person":':
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert "3" in parser.get_allowed_characters()
    assert "2" not in parser.get_allowed_characters()


def test_sentence_specific_schema_accepts_valid_pronoun_and_name():
    from lmformatenforcer import JsonSchemaParser

    from src.translator.structural_constraints import generation_schema

    sentence = "I help Laura."
    data = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "I",
            "pronoun": {"lemma": "I", "person": 1, "referent_number": "singular"},
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {
            "head": {"lemma": "help", "pos": "verb"},
            "object": {
                "text": "Laura",
                "proper_name": "Laura",
                "referent_type": "person",
                "determiner": "none",
                "number": "singular",
            },
        },
    }
    parser = JsonSchemaParser(generation_schema(sentence))
    for char in json.dumps(data, separators=(",", ":")):
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert parser.can_end()


def test_schema_parser_enforces_occurrence_gloss_enum():
    from lmformatenforcer import JsonSchemaParser

    glosses = ["A bank.", "A banker."]
    schema = {
        "type": "object",
        "properties": {"gloss": {"type": "string", "enum": glosses}},
        "required": ["gloss"],
        "additionalProperties": False,
    }
    parser = JsonSchemaParser(schema)
    prefix = '{"gloss":"A bank'
    for char in prefix:
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert "." in parser.get_allowed_characters()
    assert "e" in parser.get_allowed_characters()
    assert "x" not in parser.get_allowed_characters()
    for char in '."}':
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert parser.can_end()


def test_schema_parser_accepts_bounded_structural_example():
    from lmformatenforcer import JsonSchemaParser

    data = {
        "text": "She sleeps.",
        "tense": "present",
        "polarity": "positive",
        "subject": {
            "text": "She",
            "proper_name": "She",
            "determiner": "none",
            "number": "singular",
        },
        "predicate": {"head": {"occurrence_id": "v", "lemma": "sleep", "pos": "verb"}},
    }
    output = json.dumps(data, separators=(",", ":"))
    parser = JsonSchemaParser(StructuralSentence.model_json_schema())
    for char in output:
        assert char in parser.get_allowed_characters(), (char, output)
        parser = parser.add_character(char)
    assert parser.can_end()


def test_gloss_constraints_support_escaped_and_unicode_strings():
    from src.translator.constrained_generation import _parser_for_schema

    glosses = ['A "quoted" word.', "niña \\ path", "prefix", "prefix longer"]
    schema = {
        "type": "object",
        "properties": {"gloss": {"type": "string", "enum": glosses}},
        "required": ["gloss"],
        "additionalProperties": False,
    }
    for gloss in glosses:
        parser = _parser_for_schema(schema)
        for char in json.dumps(
            {"gloss": gloss}, ensure_ascii=True, separators=(",", ":")
        ):
            assert char in parser.get_allowed_characters()
            parser = parser.add_character(char)
        assert parser.can_end()


def test_pretrained_loads_requested_huggingface_model(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []
    tokenizer = SimpleNamespace(eos_token_id=1)
    model = SimpleNamespace(
        to=lambda device: calls.append(("to", device)),
        eval=lambda: calls.append("eval"),
    )

    def load_tokenizer(name):
        calls.append(("tokenizer", name))
        return tokenizer

    def load_model(name):
        calls.append(("model", name))
        return model

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    result = TransformersConstrainedDecoder.from_pretrained("EleutherAI/pythia-410m")
    assert result.model is model
    assert calls == [
        ("tokenizer", "EleutherAI/pythia-410m"),
        ("model", "EleutherAI/pythia-410m"),
        ("to", "cpu"),
        "eval",
    ]


def test_structural_schema_constrains_parts_of_speech_by_position():
    from jsonschema import Draft202012Validator

    data = {
        "text": "The girl reads.",
        "tense": "present",
        "polarity": "positive",
        "subject": {
            "text": "the girl",
            "head": {"occurrence_id": "n", "lemma": "girl", "pos": "noun"},
            "determiner": "definite",
            "number": "singular",
        },
        "predicate": {"head": {"occurrence_id": "v", "lemma": "read", "pos": "noun"}},
    }
    validator = Draft202012Validator(StructuralSentence.model_json_schema())
    assert not validator.is_valid(data)
    data["predicate"]["head"]["pos"] = "verb"
    assert validator.is_valid(data)
    data["subject"]["head"]["pos"] = "verb"
    assert not validator.is_valid(data)


def test_generation_schema_enforces_noun_head_choice():
    from jsonschema import Draft202012Validator
    from lmformatenforcer import JsonSchemaParser

    from src.translator.structural_constraints import generation_schema

    schema = generation_schema()
    validator = Draft202012Validator(schema)
    base = {
        "tense": "present",
        "past_aspect": "not_applicable",
        "polarity": "positive",
        "subject": {
            "text": "a girl",
            "head": {"lemma": "girl", "pos": "noun"},
            "determiner": "indefinite",
            "number": "singular",
        },
        "predicate": {"head": {"lemma": "read", "pos": "verb"}},
    }
    assert validator.is_valid(base)
    for change in (
        {},
        {"head": {"lemma": "girl", "pos": "noun"}, "proper_name": "Mary"},
    ):
        altered = dict(base, subject=dict(base["subject"]))
        altered["subject"].pop("head")
        altered["subject"].update(change)
        assert not validator.is_valid(altered)
    output = json.dumps(base, separators=(",", ":"))
    parser = JsonSchemaParser(schema)
    for char in output:
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert parser.can_end()


def test_cuda_load_uses_reduced_precision(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []
    model = SimpleNamespace(
        to=lambda device: calls.append(("device", device)), eval=lambda: None
    )

    def load_model(name, **kwargs):
        calls.append(("options", kwargs))
        return model

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        bfloat16="bf16",
        float16="fp16",
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda name, **kwargs: SimpleNamespace(eos_token_id=1)
        ),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    TransformersConstrainedDecoder.from_pretrained("model")
    assert calls == [("options", {"dtype": "bf16"}), ("device", "cuda")]


def test_tokenizer_data_is_built_once_per_decoder(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []
    sentinel = object()
    fake = SimpleNamespace(
        build_token_enforcer_tokenizer_data=lambda tokenizer: (
            calls.append(tokenizer),
            sentinel,
        )[1]
    )
    monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations.transformers", fake)
    tokenizer = SimpleNamespace(eos_token_id=1)
    decoder = TransformersConstrainedDecoder(object(), tokenizer)
    assert decoder._get_tokenizer_data() is sentinel
    assert decoder._get_tokenizer_data() is sentinel
    assert calls == [tokenizer]


@pytest.mark.parametrize(
    ("response", "generated_tokens", "context_limit", "expected"),
    [
        ('{"gloss":', 1, 20, "stopped before the token limit"),
        ('{"gloss":', 4, 20, "Reached generation limit=4"),
        ('{"gloss":', 2, 3, "Model context was exhausted"),
    ],
)
def test_incomplete_generation_reports_why_it_stopped(
    monkeypatch, response, generated_tokens, context_limit, expected
):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Tensor:
        shape = (1, 1)

        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompt, return_tensors):
            return {"input_ids": Tensor()}

        def decode(self, tokens, skip_special_tokens):
            return response

    model = SimpleNamespace(
        device="cpu",
        config=SimpleNamespace(max_position_embeddings=context_limit),
        generate=lambda **kwargs: [[1] + list(range(generated_tokens))],
    )
    decoder = TransformersConstrainedDecoder(model, Tokenizer(), max_new_tokens=4)
    monkeypatch.setattr(decoder, "_get_tokenizer_data", lambda: None)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "lmformatenforcer.integrations.transformers",
        SimpleNamespace(build_transformers_prefix_allowed_tokens_fn=lambda *args: None),
    )
    with pytest.raises(ConstrainedGenerationError, match=expected):
        decoder.generate("prompt", {"type": "object", "properties": {}})


def test_generation_passes_constraint_callback_and_validates_output(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    calls = []
    callback = lambda *args: [7]

    class Tensor:
        shape = (1, 1)

        def to(self, device):
            assert device == "cuda"
            return self

    class Tokenizer:
        eos_token_id = 3

        def __call__(self, prompt, return_tensors):
            return {"input_ids": Tensor()}

        def decode(self, tokens, skip_special_tokens):
            assert tokens == [7]
            return '{"gloss":"A bird."}'

    model = SimpleNamespace(
        device="cuda",
        config=SimpleNamespace(max_position_embeddings=50),
        generate=lambda **kwargs: calls.append(kwargs) or [[1, 7]],
    )
    decoder = TransformersConstrainedDecoder(model, Tokenizer(), max_new_tokens=5)
    monkeypatch.setattr(decoder, "_get_tokenizer_data", lambda: "tokenizer-data")
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "lmformatenforcer.integrations.transformers",
        SimpleNamespace(
            build_transformers_prefix_allowed_tokens_fn=lambda *args: callback
        ),
    )
    schema = {
        "type": "object",
        "properties": {"gloss": {"type": "string", "enum": ["A bird."]}},
        "required": ["gloss"],
        "additionalProperties": False,
    }
    assert json.loads(decoder.generate("prompt", schema)) == {"gloss": "A bird."}
    assert calls[0]["prefix_allowed_tokens_fn"] is callback
    assert calls[0]["do_sample"] is False
    assert calls[0]["max_new_tokens"] == 5
    assert calls[0]["pad_token_id"] == 3

    # A faulty generator is not trusted even when it returns valid JSON.
    decoder.tokenizer.decode = lambda *args, **kwargs: '{"gloss":"Wrong."}'
    with pytest.raises(
        ConstrainedGenerationError, match="Constrained generation failed"
    ):
        decoder.generate("prompt", schema)
