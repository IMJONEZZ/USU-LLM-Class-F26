"""Tests for Qwen prompt formatting and model-serving methods with fakes."""

import sys
import types
from contextlib import nullcontext

import numpy as np
import pytest

import qwen_inference


def _service_instance():
    """Create the class body instance wrapped by Modal's local class proxy."""
    service_class = qwen_inference.QwenInference._get_user_cls()
    return object.__new__(service_class)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    eos_token = "eos"
    pad_token = None
    padding_side = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        if kwargs.get("tokenize"):
            return FakeTensorDict({"input_ids": np.array([[1, 2]])})
        return "rendered prompt"

    def decode(self, _tokens, **_kwargs):
        return " generated text "


class FakeTensorDict(dict):
    def to(self, _device):
        return self


class FakeModel:
    device = "cpu"
    config = types.SimpleNamespace(use_cache=False)

    def eval(self):
        self.is_eval = True

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return np.array([[1, 2, 3, 4]])


def test_generate_uses_system_and_user_roles_and_decodes_only_completion(monkeypatch):
    torch = types.SimpleNamespace(inference_mode=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", torch)
    service = _service_instance()
    service.tokenizer = FakeTokenizer()
    service.model = FakeModel()
    assert service._generate("prompt", 20) == "generated text"
    assert service.tokenizer.messages == [
        {"role": "system", "content": qwen_inference.SYS_PROMPT},
        {"role": "user", "content": "prompt"},
    ]
    assert service.model.generate_kwargs["max_new_tokens"] == 20


def _fake_guidance(monkeypatch, route):
    captured = {"prompts": []}

    class Selection:
        def __init__(self, values, name=None):
            self.values = values
            self.name = name

    class FakeLM:
        def __init__(self, **_kwargs):
            self.values = {}

        def __iadd__(self, item):
            if isinstance(item, Selection):
                key = item.name or "selection"
                self.values[key] = route if key == "response_route" else item.values[0]
            elif isinstance(item, tuple) and item[0] == "gen":
                self.values[item[1]] = "adequate response"
            else:
                captured["prompts"].append(item)
            return self

        def __getitem__(self, key):
            return self.values[key]

    guidance = types.ModuleType("guidance")
    guidance.select = lambda values, name=None: Selection(values, name)
    guidance.gen = lambda name, max_tokens: ("gen", name, max_tokens)
    guidance.models = types.SimpleNamespace(Transformers=FakeLM)
    monkeypatch.setitem(sys.modules, "guidance", guidance)
    return captured


def test_generate_with_scores_constrains_scores_and_uses_team_names(monkeypatch):
    captured = _fake_guidance(monkeypatch, "football_matchup")
    service = _service_instance()
    service.tokenizer = FakeTokenizer()
    service.model = FakeModel()
    result = service.generate_with_scores(
        "context",
        24,
        20,
        team_1_name="BYU",
        team_2_name="Kansas",
    )
    assert result == (
        "**New Prediction**\n**BYU** (Team1): 24\n"
        "**Kansas** (Team2): 20\n\nadequate response"
    )
    assert any("**BYU** (Team1): " in item for item in captured["prompts"])
    assert any("\n**Kansas** (Team2): " in item for item in captured["prompts"])


def test_generate_with_scores_returns_redirect_for_off_topic(monkeypatch):
    _fake_guidance(monkeypatch, "off_topic")
    service = _service_instance()
    service.tokenizer = FakeTokenizer()
    service.model = FakeModel()
    response = service.generate_with_scores("baking bread", 20, 21)
    assert response == (
        "That's outside the purpose of this chat. I'm here to help predict "
        "American football matchups using teams' offenses and defenses. "
        "Share a football game and any matchup context, and I can help "
        "estimate the score."
    )


def test_load_model_rejects_missing_adapter(monkeypatch, test_workspace):
    monkeypatch.setattr(
        qwen_inference, "ADAPTER_DIR", test_workspace / ".absent_qwen_adapter"
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda _index: "NVIDIA A10",
            ),
            version=types.SimpleNamespace(cuda="12.8"),
        ),
    )
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=object()))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=object(),
            AutoTokenizer=object(),
            BitsAndBytesConfig=object(),
        ),
    )
    service = _service_instance()
    with pytest.raises(FileNotFoundError, match="No fine-tuned adapter"):
        service.load_model()


def test_load_model_checks_gpu_and_loads_adapter(monkeypatch, test_workspace):
    adapter_dir = test_workspace / ".qwen_adapter"
    adapter_dir.mkdir(exist_ok=True)

    tokenizer = FakeTokenizer()
    tokenizer.pad_token_id = None
    base_model = FakeModel()
    adapter_model = FakeModel()

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path):
            assert path == adapter_dir
            return tokenizer

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(model_id, **_kwargs):
            assert model_id == qwen_inference.MODEL_ID
            return base_model

    class BitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class PeftModel:
        @staticmethod
        def from_pretrained(model, path):
            assert model is base_model
            assert path == adapter_dir
            return adapter_model

    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda _index: "NVIDIA A10",
            is_bf16_supported=lambda: False,
        ),
        version=types.SimpleNamespace(cuda="12.8"),
        bfloat16="bfloat16",
        float16="float16",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=PeftModel))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=AutoModelForCausalLM,
            AutoTokenizer=AutoTokenizer,
            BitsAndBytesConfig=BitsAndBytesConfig,
        ),
    )
    monkeypatch.setattr(qwen_inference, "ADAPTER_DIR", adapter_dir)
    service = _service_instance()
    service.load_model()
    assert service.tokenizer is tokenizer
    assert service.tokenizer.pad_token == "eos"
    assert service.tokenizer.padding_side == "left"
    assert service.model is adapter_model
    assert service.model.config.use_cache is True
    assert service.model.is_eval is True


def test_load_model_rejects_missing_gpu(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=object()))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=object(),
            AutoTokenizer=object(),
            BitsAndBytesConfig=object(),
        ),
    )
    with pytest.raises(RuntimeError, match="No CUDA GPU"):
        _service_instance().load_model()


def test_main_one_prompt_and_interactive_loop(monkeypatch, capsys):
    calls = []

    class RemoteMethod:
        @staticmethod
        def remote(prompt, max_tokens):
            calls.append((prompt, max_tokens))
            return "answer"

    class FakeInference:
        generate = RemoteMethod()

    monkeypatch.setattr(qwen_inference, "QwenInference", FakeInference)
    qwen_inference.main("one", 12)
    assert calls == [("one", 12)]

    answers = iter(["", "hello", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    qwen_inference.main(max_new_tokens=5)
    assert calls[-1] == ("hello", 5)
    assert "Model: answer" in capsys.readouterr().out
