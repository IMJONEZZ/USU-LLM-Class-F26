"""Unit tests for the FastAPI server using a deterministic fake runtime."""

from dataclasses import dataclass, field

from fastapi.testclient import TestClient

from src.prompts import SYSTEM_PROMPTS
from src.server import RawGenerationOutput, create_app, format_sampling_method


@dataclass
class FakeRuntime:
    """In-memory stand-in for the Modal GPU runtime."""

    gpu: str = "NVIDIA L4 (24 GB)"
    dtype: str = "bfloat16"
    target_model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    draft_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    fail_with: str | None = None
    calls: list[dict] = field(default_factory=list)

    def generate(
        self,
        *,
        prompt: str,
        system_prompt: str,
        use_speculative: bool,
        k: int | None,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> RawGenerationOutput:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "use_speculative": use_speculative,
                "k": k,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "temperature": temperature,
                "top_p": top_p,
            }
        )
        if self.fail_with is not None:
            raise ValueError(self.fail_with)
        return RawGenerationOutput(
            text="Sample response text.",
            prompt_tokens=25,
            generated_tokens=10,
            latency_seconds=0.2,
            accept_length=2.45 if use_speculative else None,
        )


def test_health_and_generate_auto_routing():
    runtime = FakeRuntime()
    client = TestClient(create_app(runtime))

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["target_model"] == "Qwen/Qwen2.5-3B-Instruct"
    assert "rules" in body["router_policy"]

    # English prompt in auto mode -> speculative EAGLE-3 under P5 SGLang policy
    en_resp = client.post(
        "/generate",
        json={"prompt": "Explain solar panels.", "mode": "auto", "max_new_tokens": 64},
    )
    assert en_resp.status_code == 200
    en_data = en_resp.json()
    assert en_data["routing"]["detected_language"] == "en"
    assert en_data["routing"]["resolved_path"] == "speculative"
    assert en_data["routing"]["k"] == 5
    assert en_data["stats"]["sampling_method"] == "greedy"
    assert en_data["stats"]["accept_length"] == 2.45
    assert runtime.calls[-1]["system_prompt"] == SYSTEM_PROMPTS["en"]

    # Explicit speculative request invokes draft model with pinned k
    spec_resp = client.post(
        "/generate",
        json={"prompt": "Explain solar panels.", "mode": "speculative", "k": 2},
    )
    assert spec_resp.status_code == 200
    spec_data = spec_resp.json()
    assert spec_data["routing"]["resolved_path"] == "speculative"
    assert spec_data["routing"]["k"] == 2
    assert runtime.calls[-1]["use_speculative"] is True
    assert runtime.calls[-1]["k"] == 2

    # Urdu prompt in auto mode -> baseline + sampling override
    ur_resp = client.post(
        "/generate",
        json={
            "prompt": "سولر پینل کیسے کام کرتے ہیں؟",
            "mode": "auto",
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.85,
            "system_prompt": "Custom system prompt.",
        },
    )
    assert ur_resp.status_code == 200
    ur_data = ur_resp.json()
    assert ur_data["routing"]["detected_language"] == "ur"
    assert ur_data["routing"]["resolved_path"] == "baseline"
    assert ur_data["stats"]["sampling_method"] == "nucleus (T=0.6, top_p=0.85)"
    assert runtime.calls[-1]["system_prompt"] == "Custom system prompt."


def test_generate_error_maps_to_http_400():
    runtime = FakeRuntime(fail_with="Prompt exceeds token limit")
    client = TestClient(create_app(runtime))

    resp = client.post("/generate", json={"prompt": "Hello"})
    assert resp.status_code == 400
    assert "Prompt exceeds token limit" in resp.json()["detail"]


def test_format_sampling_method():
    assert format_sampling_method(do_sample=False, temperature=0.7, top_p=0.9) == (
        "greedy"
    )
    assert (
        format_sampling_method(do_sample=True, temperature=0.7, top_p=0.9)
        == "nucleus (T=0.7, top_p=0.9)"
    )
